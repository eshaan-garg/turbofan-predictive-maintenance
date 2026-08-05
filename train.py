import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

# 1. PATH CONFIGURATION
DATA_DIR = os.path.join(os.path.dirname(__file__), 'CMaps')
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

# Define column schema according to NASA C-MAPSS spec
COLS = [
    'unit',
    'cycle',
    'op_setting_1',
    'op_setting_2',
    'op_setting_3',
] + [f'sensor_{i}' for i in range(1, 22)]

# Sensors with zero/near-zero variance in FD001 (constant outputs)
DROP_SENSORS = [
    'sensor_1',
    'sensor_5',
    'sensor_6',
    'sensor_10',
    'sensor_16',
    'sensor_18',
    'sensor_19',
]


def load_and_preprocess():
  # Read raw whitespace-delimited text files
  train_path = os.path.join(DATA_DIR, 'train_FD001.txt')
  train_df = pd.read_csv(train_path, sep=r'\s+', header=None, names=COLS)

  # Calculate ground-truth Remaining Useful Life (RUL)
  max_cycles = train_df.groupby('unit')['cycle'].transform('max')
  train_df['RUL'] = max_cycles - train_df['cycle']

  # Clip RUL to 125 cycles max (piecewise linear target transformation)
  train_df['RUL_clipped'] = train_df['RUL'].clip(upper=125)

  # Drop non-informative sensors
  train_df = train_df.drop(columns=DROP_SENSORS)

  return train_df


def extract_features(df):
  feature_cols = [
      c
      for c in df.columns
      if c
      not in [
          'unit',
          'cycle',
          'op_setting_1',
          'op_setting_2',
          'op_setting_3',
          'RUL',
          'RUL_clipped',
      ]
  ]

  # Generate rolling window statistics per engine unit
  for col in feature_cols:
    for window in [5, 10, 20]:
      df[f'{col}_roll_mean_{window}'] = df.groupby('unit')[col].transform(
          lambda x: x.rolling(window, min_periods=1).mean()
      )
      df[f'{col}_roll_std_{window}'] = df.groupby('unit')[col].transform(
          lambda x: x.rolling(window, min_periods=1).std().fillna(0)
      )
  return df


def train_model():
  print('--> Loading C-MAPSS FD001 dataset...')
  raw_df = load_and_preprocess()

  print('--> Computing temporal rolling features...')
  df_features = extract_features(raw_df)

  X = df_features.drop(
      columns=['unit', 'cycle', 'RUL', 'RUL_clipped'], errors='ignore'
  )
  y = df_features['RUL_clipped']

  print(
      f'--> Dataset Processed successfully. Features: {X.shape[1]}, Records:'
      f' {X.shape[0]}'
  )

  # Model Architecture
  model = xgb.XGBRegressor(
      n_estimators=350,
      learning_rate=0.03,
      max_depth=5,
      subsample=0.8,
      colsample_bytree=0.8,
      random_state=42,
      n_jobs=-1,
  )

  print('--> Training XGBoost Regressor...')
  model.fit(X, y)

  # Model Evaluation on Training Set
  y_pred = model.predict(X)
  rmse = np.sqrt(mean_squared_error(y, y_pred))
  mae = mean_absolute_error(y, y_pred)
  r2 = r2_score(y, y_pred)

  print('\n=== TRAINING PERFORMANCE METRICS ===')
  print(f'RMSE : {rmse:.4f} cycles')
  print(f'MAE  : {mae:.4f} cycles')
  print(f'R^2  : {r2:.4f}')

  # Save artifacts
  model_path = os.path.join(MODEL_DIR, 'xgboost_rul_model.pkl')
  feature_names_path = os.path.join(MODEL_DIR, 'feature_names.pkl')

  joblib.dump(model, model_path)
  joblib.dump(X.columns.tolist(), feature_names_path)
  print(f'--> Saved model artifact to: {model_path}')


if __name__ == '__main__':
  train_model()