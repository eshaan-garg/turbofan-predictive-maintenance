"""RUL inference server with dynamic batching.

  python -m serving.server --model lstm --max-batch-size 64
"""

import argparse
import time
from collections import deque
from contextlib import asynccontextmanager

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, field_validator

import lstm_model as base
from serving.batcher import Batcher, QueueFull
from serving.model import load_model, make_predict

SHAPE = (base.SEQ_LEN, len(base.FEATURE_COLS))


class PredictRequest(BaseModel):
  model_config = ConfigDict(extra='forbid')
  window: list[list[float]]  # last 30 cycles, 17 readings each (see FEATURE_COLS)

  @field_validator('window')
  @classmethod
  def check_shape(cls, value):
    if len(value) != SHAPE[0] or any(len(row) != SHAPE[1] for row in value):
      raise ValueError(f'window must be {SHAPE[0]} cycles x {SHAPE[1]} readings')
    if not np.isfinite(value).all():
      raise ValueError('window must not contain NaN or infinity')
    return value


def create_app(predict, **batcher_options):
  latencies = deque(maxlen=50_000)

  @asynccontextmanager
  async def lifespan(app):
    app.state.batcher = Batcher(predict, **batcher_options)
    app.state.batcher.start()
    yield
    await app.state.batcher.stop()

  app = FastAPI(title='Turbofan RUL batching server', lifespan=lifespan)

  @app.post('/predict')
  async def predict_route(request: PredictRequest):
    start = time.perf_counter()
    try:
      rul = await app.state.batcher.submit(np.asarray(request.window, dtype=np.float32))
    except QueueFull:
      raise HTTPException(503, 'server is overloaded, try again soon') from None
    latencies.append((time.perf_counter() - start) * 1000)
    return {'predicted_rul': max(0.0, rul)}

  @app.get('/metrics')
  async def metrics():
    sizes = app.state.batcher.batch_sizes
    p50, p95, p99 = np.percentile(latencies, [50, 95, 99]).tolist() if latencies else (0, 0, 0)
    return {'requests': len(latencies), 'avg_batch_size': float(np.mean(sizes)) if sizes else 0,
            'p50_ms': p50, 'p95_ms': p95, 'p99_ms': p99}

  return app


if __name__ == '__main__':
  p = argparse.ArgumentParser()
  p.add_argument('--model', choices=['lstm', 'transformer'], default='lstm')
  p.add_argument('--max-batch-size', type=int, default=64)
  p.add_argument('--max-wait-ms', type=float, default=2.0)
  p.add_argument('--port', type=int, default=8001)
  a = p.parse_args()
  app = create_app(make_predict(load_model(a.model)), max_batch_size=a.max_batch_size, max_wait_ms=a.max_wait_ms)
  uvicorn.run(app, port=a.port, log_level='warning')
