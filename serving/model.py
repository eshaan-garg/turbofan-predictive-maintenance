"""Loads the LSTM or the Transformer and returns a function that predicts a batch."""

import os

import joblib
import numpy as np
import torch

import lstm_model as base
from train_ddp import MODEL_PATH, RULTransformer


def load_model(name, device=None):
  device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
  if name == 'lstm':
    model = base.RULLSTM(len(base.FEATURE_COLS))
    path = os.path.join(base.MODEL_DIR, 'lstm_rul_model.pt')
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
  elif name == 'transformer':
    saved = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
    model = RULTransformer(**saved['config'])
    model.load_state_dict(saved['state_dict'])
  else:
    raise ValueError(f'unknown model: {name}')
  return model.to(device).eval()


def make_predict(model):
  scaler = joblib.load(os.path.join(base.MODEL_DIR, 'lstm_scaler.pkl'))
  mean, scale = scaler.mean_.astype(np.float32), scaler.scale_.astype(np.float32)
  device = next(model.parameters()).device

  def predict(windows):
    x = (np.stack(windows) - mean) / scale
    with torch.inference_mode():
      return model(torch.from_numpy(x).to(device)).cpu().tolist()

  return predict
