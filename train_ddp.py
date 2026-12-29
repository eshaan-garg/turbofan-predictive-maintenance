"""Train a Transformer for RUL prediction on one or more GPUs with PyTorch DDP.

Every process (one per GPU) holds a full copy of the model, trains on its own
slice of the data, and averages gradients with the others after each step.
Uses NCCL on GPU and Gloo on CPU. Data loading and scaling are reused from
lstm_model.py, so held-out RMSE is comparable with XGBoost and the LSTM.

  torchrun --standalone --nproc_per_node=2 train_ddp.py --bench --amp
  torchrun --standalone --nproc_per_node=2 train_ddp.py --amp --epochs 30
"""

import argparse
import json
import math
import os
import time

import torch
import torch.distributed as dist
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler

import lstm_model as base

MODEL_PATH = os.path.join(base.MODEL_DIR, 'transformer_rul_model.pt')
RESULTS_PATH = os.path.join(base.MODEL_DIR, 'ddp_results.json')


class RULTransformer(nn.Module):
  """Transformer encoder over a 30-cycle sensor window, predicts one RUL value."""

  def __init__(self, n_features=17, width=128, layers=4, heads=4, dropout=0.1):
    super().__init__()
    self.config = dict(n_features=n_features, width=width, layers=layers, heads=heads, dropout=dropout)
    self.embed = nn.Linear(n_features, width)
    self.position = nn.Parameter(torch.zeros(1, base.SEQ_LEN, width))
    layer = nn.TransformerEncoderLayer(
        width, heads, width * 4, dropout, activation='gelu', batch_first=True, norm_first=True)
    self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
    self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

  def forward(self, x):
    h = self.encoder(self.embed(x) + self.position)
    # Targets are 0..125 cycles; scaling here keeps the network's outputs near 1.
    return self.head(h[:, -1]).squeeze(-1) * base.RUL_CLIP


def save_result(key, value):
  results = {}
  if os.path.exists(RESULTS_PATH):
    with open(RESULTS_PATH) as f:
      results = json.load(f)
  results[key] = value
  with open(RESULTS_PATH, 'w') as f:
    json.dump(results, f, indent=2)


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--bench', action='store_true', help='only measure training speed')
  p.add_argument('--amp', action='store_true', help='mixed precision (GPU only)')
  p.add_argument('--epochs', type=int, default=30)
  p.add_argument('--batch-size', type=int, default=256, help='per process')
  p.add_argument('--width', type=int, default=128)
  p.add_argument('--layers', type=int, default=4)
  p.add_argument('--lr', type=float, default=5e-4)
  p.add_argument('--bench-steps', type=int, default=100)
  args = p.parse_args()

  use_gpu = torch.cuda.is_available()
  dist.init_process_group('nccl' if use_gpu else 'gloo')
  rank, world = dist.get_rank(), dist.get_world_size()
  if use_gpu:
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
  else:
    device = torch.device('cpu')
    torch.set_num_threads(1)
  amp = args.amp and use_gpu
  torch.manual_seed(0)

  train_df = base.load_train_df()
  scaler = StandardScaler().fit(train_df[base.FEATURE_COLS].values)  # same fit as lstm_model.py
  X, y = (torch.from_numpy(a).to(device) for a in base.build_train_sequences(train_df, scaler))

  model = RULTransformer(X.shape[2], args.width, args.layers).to(device)
  ddp = DDP(model, device_ids=[device.index] if use_gpu else None)
  opt = torch.optim.AdamW(ddp.parameters(), lr=args.lr, weight_decay=1e-2)
  grad_scaler = torch.amp.GradScaler(device.type, enabled=amp)
  loss_fn = nn.MSELoss()

  def step(xb, yb):
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
      pred = ddp(xb)
    loss = loss_fn(pred.float(), yb)
    grad_scaler.scale(loss).backward()  # DDP averages gradients across processes here
    grad_scaler.step(opt)
    grad_scaler.update()

  def wait():
    if use_gpu:
      torch.cuda.synchronize()
    dist.barrier()

  hardware = torch.cuda.get_device_name(device) if use_gpu else 'CPU'
  n_params = sum(q.numel() for q in model.parameters())

  if args.bench:
    pick = torch.randint(len(X), (args.batch_size,), device=device)
    xb, yb = X[pick], y[pick]
    for _ in range(max(5, args.bench_steps // 5)):  # warmup, not timed
      step(xb, yb)
    wait()
    start = time.perf_counter()
    for _ in range(args.bench_steps):
      step(xb, yb)
    wait()
    speed = args.bench_steps * args.batch_size * world / (time.perf_counter() - start)
    if rank == 0:
      result = dict(processes=world, amp=amp, hardware=hardware, samples_per_sec=round(speed),
                    batch_per_process=args.batch_size, width=args.width, layers=args.layers, n_params=n_params)
      if use_gpu:
        result['peak_memory_mb'] = round(torch.cuda.max_memory_allocated() / 1e6)
      save_result(f'bench_{world}proc_{"amp" if amp else "fp32"}', result)
      print('BENCH', json.dumps(result))
  else:
    sampler = DistributedSampler(range(len(X)), shuffle=True, drop_last=True)
    steps = math.ceil(len(sampler) / args.batch_size) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    wait()
    start = time.perf_counter()
    for epoch in range(args.epochs):
      sampler.set_epoch(epoch)  # new shuffle each epoch, same on every process
      ddp.train()
      idx = torch.tensor(list(sampler), device=device)
      for chunk in idx.split(args.batch_size):
        step(X[chunk], y[chunk])
        sched.step()
      if rank == 0 and (epoch + 1) % 5 == 0:
        print(f'epoch {epoch + 1}/{args.epochs}', flush=True)
    wait()
    train_time = time.perf_counter() - start
    if rank == 0:
      base.DEVICE = device
      Xt, yt = base.build_test_sequences(*base.load_test_df_with_truth(), scaler)
      rmse, mae, _ = base.evaluate(model, Xt, yt)
      torch.save({'config': model.config, 'state_dict': model.state_dict()}, MODEL_PATH)
      result = dict(processes=world, amp=amp, hardware=hardware, epochs=args.epochs, n_params=n_params,
                    train_time_sec=round(train_time, 1), held_out_rmse=round(rmse, 2), held_out_mae=round(mae, 2))
      save_result('training', result)
      print('TRAIN', json.dumps(result))
  dist.barrier()
  dist.destroy_process_group()


if __name__ == '__main__':
  main()
