"""Show where model time goes at each batch size, using torch.profiler.

  python -m serving.profile_model --model transformer
"""

import argparse

import torch
from torch.profiler import ProfilerActivity, profile

from serving.model import load_model

p = argparse.ArgumentParser()
p.add_argument('--model', choices=['lstm', 'transformer'], default='lstm')
args = p.parse_args()

model = load_model(args.model)
device = next(model.parameters()).device
gpu = device.type == 'cuda'
activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if gpu else [])

for batch in (1, 8, 32, 128):
  x = torch.randn(batch, 30, 17, device=device)
  with torch.inference_mode():
    for _ in range(10):
      model(x)  # warmup
    with profile(activities=activities) as prof:
      for _ in range(50):
        model(x)
  stats = prof.key_averages()
  total_ms = sum(e.self_device_time_total if gpu else e.self_cpu_time_total for e in stats) / 1000
  print(f'\n=== batch {batch}: {total_ms / 50:.2f} ms per call, {total_ms / 50 / batch:.3f} ms per sample ===')
  print(stats.table(sort_by='self_device_time_total' if gpu else 'self_cpu_time_total', row_limit=5))
