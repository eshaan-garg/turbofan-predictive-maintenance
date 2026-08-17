"""PyTorch LSTM baseline for turbofan RUL prediction.

Runs on CPU by default and automatically uses a GPU if one is visible
(e.g. when this same script is uploaded and run on a Colab GPU runtime) --
no code changes needed to switch devices. For a ready-made Colab notebook
with the upload/path instructions already written out, see
lstm_model_colab.ipynb.

Data pipeline is built to be directly comparable to train.py's XGBoost
model:
  - Same source file (CMaps/train_FD001.txt), same dropped constant
    sensors, same RUL definition and clip-at-125 target.
  - Where XGBoost flattens each cycle's trailing window into rolling
    mean/std summary statistics (train.py:extract_features), the LSTM
    instead keeps the raw per-cycle sensor/op-setting readings and feeds
    the trailing SEQ_LEN-cycle window in as a real sequence -- same
    "rolling window over time" idea, just not collapsed into scalars.
  - Reports RMSE two ways so it lines up with whatever XGBoost number
    you're comparing against:
      1. "in-sample": scored on the same training windows it fit on --
         comparable to the RMSE train.py itself prints (train.py never
         holds out data).
      2. "held-out": scored on CMaps/test_FD001.txt against the official
         ground-truth CMaps/RUL_FD001.txt, using the standard C-MAPSS
         protocol (last cycle of each test trajectory). This is the
         genuine generalization number; train.py doesn't compute an
         XGBoost equivalent, so compare_models.py adds one using the
         already-saved XGBoost model for a fair side-by-side.
"""

import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch import nn

import train as xgb_train  # reuse COLS / DROP_SENSORS / RUL definition, unmodified

DATA_DIR = os.path.join(os.path.dirname(__file__), 'CMaps')
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

SEQ_LEN = 30  # trailing window length fed to the LSTM at each cycle
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
BATCH_SIZE = 256
EPOCHS = 30
LEARNING_RATE = 1e-3
RUL_CLIP = 125  # matches train.py's RUL_clipped target

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if DEVICE.type == 'cpu':
  # This model is tiny (hidden_size=64) with many sequential per-timestep
  # matmuls; PyTorch's default of one intra-op thread per core causes
  # thread-launch overhead to dominate actual compute and can make CPU
  # training an order of magnitude slower. A small fixed thread count
  # avoids that thrash. Not needed on GPU (e.g. Colab), where CUDA kernels
  # handle their own parallelism.
  torch.set_num_threads(min(4, os.cpu_count() or 4))

FEATURE_COLS = [
    c
    for c in xgb_train.COLS
    if c not in ['unit', 'cycle'] and c not in xgb_train.DROP_SENSORS
]


class RULLSTM(nn.Module):
  """2-layer LSTM regressor over raw sensor/op-setting sequences."""

  def __init__(self, n_features, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, dropout=DROPOUT):
    super().__init__()
    self.lstm = nn.LSTM(
        input_size=n_features,
        hidden_size=hidden_size,
        num_layers=num_layers,
        batch_first=True,
        dropout=dropout if num_layers > 1 else 0.0,
    )
    self.head = nn.Sequential(
        nn.Linear(hidden_size, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )

  def forward(self, x):
    out, _ = self.lstm(x)
    last_step = out[:, -1, :]
    return self.head(last_step).squeeze(-1)


def load_train_df():
  path = os.path.join(DATA_DIR, 'train_FD001.txt')
  df = pd.read_csv(path, sep=r'\s+', header=None, names=xgb_train.COLS)
  max_cycles = df.groupby('unit')['cycle'].transform('max')
  df['RUL'] = max_cycles - df['cycle']
  df['RUL_clipped'] = df['RUL'].clip(upper=RUL_CLIP)
  return df


def load_test_df_with_truth():
  test_path = os.path.join(DATA_DIR, 'test_FD001.txt')
  rul_path = os.path.join(DATA_DIR, 'RUL_FD001.txt')
  test_df = pd.read_csv(test_path, sep=r'\s+', header=None, names=xgb_train.COLS)
  true_rul = pd.read_csv(rul_path, sep=r'\s+', header=None, names=['RUL_true'])
  true_rul['unit'] = np.arange(1, len(true_rul) + 1)
  return test_df, true_rul


def build_train_sequences(df, scaler):
  """Sliding windows of length SEQ_LEN over every unit's full trajectory."""
  scaled = scaler.transform(df[FEATURE_COLS].values)
  df = df.assign(**{f'_s_{i}': scaled[:, i] for i in range(len(FEATURE_COLS))})

  X, y = [], []
  for _, unit_df in df.groupby('unit'):
    unit_df = unit_df.sort_values('cycle')
    feat = unit_df[[f'_s_{i}' for i in range(len(FEATURE_COLS))]].values
    target = unit_df['RUL_clipped'].values
    for end in range(SEQ_LEN - 1, len(unit_df)):
      X.append(feat[end - SEQ_LEN + 1 : end + 1])
      y.append(target[end])
  return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def build_test_sequences(test_df, true_rul, scaler):
  """One window per test unit: its last SEQ_LEN cycles (left-padded if short)."""
  X, y = [], []
  for unit, unit_df in test_df.groupby('unit'):
    unit_df = unit_df.sort_values('cycle')
    feat = scaler.transform(unit_df[FEATURE_COLS].values)
    if len(feat) < SEQ_LEN:
      pad = np.repeat(feat[:1], SEQ_LEN - len(feat), axis=0)
      feat = np.concatenate([pad, feat], axis=0)
    X.append(feat[-SEQ_LEN:])
    y.append(true_rul.loc[true_rul['unit'] == unit, 'RUL_true'].values[0])
  return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def train_lstm(model, X_train, y_train):
  X_t = torch.from_numpy(X_train).to(DEVICE)
  y_t = torch.from_numpy(y_train).to(DEVICE)
  dataset = torch.utils.data.TensorDataset(X_t, y_t)
  loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

  optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
  loss_fn = nn.MSELoss()

  model.train()
  start = time.perf_counter()
  for epoch in range(1, EPOCHS + 1):
    epoch_loss = 0.0
    for xb, yb in loader:
      optimizer.zero_grad()
      pred = model(xb)
      loss = loss_fn(pred, yb)
      loss.backward()
      optimizer.step()
      epoch_loss += loss.item() * xb.size(0)
    epoch_loss /= len(dataset)
    if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
      print(f'    epoch {epoch:3d}/{EPOCHS}  train MSE: {epoch_loss:.3f}')
  train_time = time.perf_counter() - start
  return train_time


@torch.no_grad()
def evaluate(model, X, y):
  model.eval()
  X_t = torch.from_numpy(X).to(DEVICE)
  preds = model(X_t).cpu().numpy()
  rmse = float(np.sqrt(mean_squared_error(y, preds)))
  mae = float(mean_absolute_error(y, preds))
  return rmse, mae, preds


@torch.no_grad()
def measure_inference_latency(model, X, n_samples=200):
  model.eval()
  n_samples = min(n_samples, len(X))
  X_t = torch.from_numpy(X[:n_samples]).to(DEVICE)
  # warm-up
  _ = model(X_t[:1])
  start = time.perf_counter()
  for i in range(n_samples):
    _ = model(X_t[i : i + 1])
  elapsed = time.perf_counter() - start
  return (elapsed / n_samples) * 1000.0  # ms/sample


def run():
  print(f'--> Device: {DEVICE}')
  print('--> Loading C-MAPSS FD001 train/test data...')
  train_df = load_train_df()
  test_df, true_rul = load_test_df_with_truth()

  scaler = StandardScaler().fit(train_df[FEATURE_COLS].values)

  print('--> Building sliding-window sequences (seq_len=%d)...' % SEQ_LEN)
  X_train, y_train = build_train_sequences(train_df, scaler)
  X_test, y_test = build_test_sequences(test_df, true_rul, scaler)
  print(f'    train sequences: {X_train.shape}  test sequences: {X_test.shape}')

  model = RULLSTM(n_features=len(FEATURE_COLS)).to(DEVICE)
  n_params = sum(p.numel() for p in model.parameters())
  print(f'--> Model params: {n_params:,}')

  print('--> Training LSTM...')
  train_time = train_lstm(model, X_train, y_train)
  print(f'--> Training time: {train_time:.2f}s')

  in_sample_rmse, in_sample_mae, _ = evaluate(model, X_train, y_train)
  held_out_rmse, held_out_mae, _ = evaluate(model, X_test, y_test)
  latency_ms = measure_inference_latency(model, X_test)

  print('\n=== LSTM PERFORMANCE METRICS ===')
  print(f'In-sample RMSE : {in_sample_rmse:.4f} cycles  (MAE {in_sample_mae:.4f})')
  print(f'Held-out RMSE  : {held_out_rmse:.4f} cycles  (MAE {held_out_mae:.4f})')
  print(f'Inference      : {latency_ms:.4f} ms/sample')

  model_path = os.path.join(MODEL_DIR, 'lstm_rul_model.pt')
  scaler_path = os.path.join(MODEL_DIR, 'lstm_scaler.pkl')
  results_path = os.path.join(MODEL_DIR, 'lstm_results.json')

  torch.save(model.state_dict(), model_path)
  joblib.dump(scaler, scaler_path)

  results = {
      'model': 'PyTorch LSTM',
      'architecture': {
          'seq_len': SEQ_LEN,
          'hidden_size': HIDDEN_SIZE,
          'num_layers': NUM_LAYERS,
          'dropout': DROPOUT,
          'n_features': len(FEATURE_COLS),
          'n_params': n_params,
      },
      'training': {
          'epochs': EPOCHS,
          'batch_size': BATCH_SIZE,
          'learning_rate': LEARNING_RATE,
          'device': str(DEVICE),
          'train_time_sec': train_time,
          'n_train_sequences': int(X_train.shape[0]),
      },
      'metrics': {
          'in_sample_rmse': in_sample_rmse,
          'in_sample_mae': in_sample_mae,
          'held_out_rmse': held_out_rmse,
          'held_out_mae': held_out_mae,
          'inference_latency_ms_per_sample': latency_ms,
      },
  }
  with open(results_path, 'w') as f:
    json.dump(results, f, indent=2)
  print(f'--> Saved model to {model_path}')
  print(f'--> Saved results to {results_path}')


if __name__ == '__main__':
  run()
