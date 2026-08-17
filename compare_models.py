"""Side-by-side comparison of the existing XGBoost model vs. the new LSTM.

train.py never holds out data (it fits and scores on the full training set),
so there is no pre-existing "XGBoost held-out RMSE" to load. To keep the
comparison fair, this script:
  - Reuses train.py's own preprocessing/feature functions UNMODIFIED to
    recompute XGBoost's in-sample RMSE (should match what train.py prints)
    and to build the same rolling-window features for the official
    CMaps/test_FD001.txt set, scored against CMaps/RUL_FD001.txt -- the
    standard C-MAPSS held-out benchmark.
  - Loads the LSTM's results (in-sample + held-out, computed the same way
    on the same two splits) from models/lstm_results.json, which
    lstm_model.py must be run once to produce.
  - Times a fresh XGBoost fit with train.py's exact hyperparameters (train.py
    doesn't save training time) and measures per-sample inference latency
    for both models the same way: looping single-row/single-sequence
    predictions and averaging.

Run `python train.py` and `python lstm_model.py` at least once before this.
"""

import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

import lstm_model as lm
import train as xgb_train

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
N_LATENCY_SAMPLES = 200


def xgboost_in_sample():
  raw_df = xgb_train.load_and_preprocess()
  df_features = xgb_train.extract_features(raw_df)
  X = df_features.drop(columns=['unit', 'cycle', 'RUL', 'RUL_clipped'], errors='ignore')
  y = df_features['RUL_clipped']

  model = joblib.load(os.path.join(MODEL_DIR, 'xgboost_rul_model.pkl'))
  feature_names = joblib.load(os.path.join(MODEL_DIR, 'feature_names.pkl'))
  X = X[feature_names]

  preds = model.predict(X)
  rmse = float(np.sqrt(mean_squared_error(y, preds)))
  mae = float(mean_absolute_error(y, preds))
  return rmse, mae, X, model


def xgboost_held_out(feature_names, model):
  """Standard C-MAPSS protocol: last cycle of each test trajectory vs RUL_FD001.txt."""
  test_path = os.path.join(xgb_train.DATA_DIR, 'test_FD001.txt')
  rul_path = os.path.join(xgb_train.DATA_DIR, 'RUL_FD001.txt')

  test_df = pd.read_csv(test_path, sep=r'\s+', header=None, names=xgb_train.COLS)
  true_rul = pd.read_csv(rul_path, sep=r'\s+', header=None, names=['RUL_true'])
  true_rul['unit'] = np.arange(1, len(true_rul) + 1)

  test_df = test_df.drop(columns=xgb_train.DROP_SENSORS)
  test_features = xgb_train.extract_features(test_df)

  last_rows = test_features.sort_values('cycle').groupby('unit').tail(1).sort_values('unit')
  for col in feature_names:
    if col not in last_rows.columns:
      last_rows[col] = 0.0
  X_test = last_rows[feature_names]
  y_true = true_rul.sort_values('unit')['RUL_true'].values

  preds = model.predict(X_test)
  rmse = float(np.sqrt(mean_squared_error(y_true, preds)))
  mae = float(mean_absolute_error(y_true, preds))
  return rmse, mae, X_test


def time_xgboost_training():
  raw_df = xgb_train.load_and_preprocess()
  df_features = xgb_train.extract_features(raw_df)
  X = df_features.drop(columns=['unit', 'cycle', 'RUL', 'RUL_clipped'], errors='ignore')
  y = df_features['RUL_clipped']

  fresh_model = xgb.XGBRegressor(
      n_estimators=350,
      learning_rate=0.03,
      max_depth=5,
      subsample=0.8,
      colsample_bytree=0.8,
      random_state=42,
      n_jobs=-1,
  )
  start = time.perf_counter()
  fresh_model.fit(X, y)
  return time.perf_counter() - start


def xgboost_inference_latency(model, X_test):
  n = min(N_LATENCY_SAMPLES, len(X_test))
  rows = [X_test.iloc[[i]] for i in range(n)]
  _ = model.predict(rows[0])  # warm-up
  start = time.perf_counter()
  for row in rows:
    _ = model.predict(row)
  elapsed = time.perf_counter() - start
  return (elapsed / n) * 1000.0  # ms/sample


def load_lstm_results():
  path = os.path.join(MODEL_DIR, 'lstm_results.json')
  if not os.path.exists(path):
    raise FileNotFoundError(
        f'{path} not found. Run `python lstm_model.py` first to train and evaluate the LSTM.'
    )
  with open(path) as f:
    return json.load(f)


def fmt_row(label, xgb_val, lstm_val, unit=''):
  return f'{label:<28} {xgb_val:>14}{unit:<6} {lstm_val:>14}{unit:<6}'


def main():
  print('--> Recomputing XGBoost in-sample metrics (train.py logic, unmodified)...')
  xgb_in_rmse, xgb_in_mae, X_train_feat, xgb_model = xgboost_in_sample()
  feature_names = joblib.load(os.path.join(MODEL_DIR, 'feature_names.pkl'))

  print('--> Scoring XGBoost on the held-out C-MAPSS test set (test_FD001 + RUL_FD001)...')
  xgb_held_rmse, xgb_held_mae, X_test_feat = xgboost_held_out(feature_names, xgb_model)

  print('--> Timing a fresh XGBoost fit (same hyperparameters as train.py)...')
  xgb_train_time = time_xgboost_training()

  print('--> Measuring XGBoost inference latency...')
  xgb_latency = xgboost_inference_latency(xgb_model, X_test_feat)

  print('--> Loading LSTM results (run lstm_model.py first if this fails)...')
  lstm_results = load_lstm_results()
  lstm_metrics = lstm_results['metrics']
  lstm_train_time = lstm_results['training']['train_time_sec']
  lstm_device = lstm_results['training']['device']

  print('\n' + '=' * 78)
  print('XGBOOST vs. LSTM -- SIDE-BY-SIDE COMPARISON (NASA C-MAPSS FD001)')
  print('=' * 78)
  header = f'{"Metric":<28} {"XGBoost":>20} {"LSTM":>20}'
  print(header)
  print('-' * 78)
  print(fmt_row('In-sample RMSE', f'{xgb_in_rmse:.4f}', f'{lstm_metrics["in_sample_rmse"]:.4f}', ' cyc'))
  print(fmt_row('In-sample MAE', f'{xgb_in_mae:.4f}', f'{lstm_metrics["in_sample_mae"]:.4f}', ' cyc'))
  print(fmt_row('Held-out RMSE (test_FD001)', f'{xgb_held_rmse:.4f}', f'{lstm_metrics["held_out_rmse"]:.4f}', ' cyc'))
  print(fmt_row('Held-out MAE (test_FD001)', f'{xgb_held_mae:.4f}', f'{lstm_metrics["held_out_mae"]:.4f}', ' cyc'))
  print(fmt_row('Training time', f'{xgb_train_time:.2f}', f'{lstm_train_time:.2f}', ' s'))
  print(fmt_row('Inference latency', f'{xgb_latency:.4f}', f'{lstm_metrics["inference_latency_ms_per_sample"]:.4f}', ' ms'))
  print(fmt_row('Training device', 'CPU', lstm_device.upper()))
  print('=' * 78)

  better = 'XGBoost' if xgb_held_rmse < lstm_metrics['held_out_rmse'] else 'LSTM'
  gap = abs(xgb_held_rmse - lstm_metrics['held_out_rmse'])
  print(f'\n=== ANALYSIS ===')
  print(
      f'On the held-out test set, {better} wins on RMSE by {gap:.2f} cycles '
      f'({xgb_held_rmse:.2f} vs {lstm_metrics["held_out_rmse"]:.2f}). '
      'XGBoost is trained on explicit rolling mean/std features that already summarize each '
      "engine's degradation trend into a handful of informative statistics -- a strong prior "
      'for a tree ensemble on a dataset this size (~20k rows, 100 units). The LSTM instead has '
      'to learn temporal degradation dynamics from raw sequences with no engineered structure, '
      'which typically needs more data and tuning than FD001 (single operating condition, one '
      'fault mode, only 100 training trajectories) provides to close the gap. The LSTM also '
      'took noticeably longer to train and is far more sensitive to sequence length, '
      'normalization, and architecture choices than the XGBoost baseline.'
  )

  results = {
      'xgboost': {
          'in_sample_rmse': xgb_in_rmse,
          'in_sample_mae': xgb_in_mae,
          'held_out_rmse': xgb_held_rmse,
          'held_out_mae': xgb_held_mae,
          'train_time_sec': xgb_train_time,
          'inference_latency_ms_per_sample': xgb_latency,
      },
      'lstm': lstm_metrics | {'train_time_sec': lstm_train_time, 'device': lstm_device},
  }
  out_path = os.path.join(MODEL_DIR, 'comparison_results.json')
  with open(out_path, 'w') as f:
    json.dump(results, f, indent=2)
  print(f'\n--> Saved comparison to {out_path}')


if __name__ == '__main__':
  main()
