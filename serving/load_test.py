"""Compare batch sizes under real HTTP load, starting a fresh server for each run.

  python -m serving.load_test --model transformer
"""

import argparse
import asyncio
import json
import multiprocessing
import os
import platform
import statistics
import subprocess
import sys
import time

import aiohttp
import numpy as np
import torch

import lstm_model as base

PORT = 8099
URL = f'http://127.0.0.1:{PORT}'
RESULTS_PATH = os.path.join(os.path.dirname(__file__), 'results.json')


async def drive(clients, seconds, warmup):
  """Each client sends a request, waits for the answer, then sends the next."""
  test_df, _ = base.load_test_df_with_truth()
  windows = [g[base.FEATURE_COLS].values[-base.SEQ_LEN:] for _, g in test_df.groupby('unit') if len(g) >= base.SEQ_LEN]
  bodies = [json.dumps({'window': w.tolist()}).encode() for w in windows]
  latencies, errors = [], 0
  begin = time.perf_counter() + warmup
  end = begin + seconds

  async def client(i, session):
    nonlocal errors
    while (start := time.perf_counter()) < end:
      try:
        async with session.post('/predict', data=bodies[i % len(bodies)]) as r:
          await r.read()
          ok = r.status == 200
      except aiohttp.ClientError:
        ok = False
      done = time.perf_counter()
      if start >= begin and done <= end:
        if ok:
          latencies.append((done - start) * 1000)
        else:
          errors += 1

  headers = {'Content-Type': 'application/json'}
  async with aiohttp.ClientSession(URL, headers=headers, connector=aiohttp.TCPConnector(limit=0)) as session:
    await asyncio.gather(*[client(i, session) for i in range(clients)])
    async with session.get('/metrics') as r:
      avg_batch = (await r.json())['avg_batch_size']
  p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
  return dict(requests_per_sec=len(latencies) / seconds, p50_ms=float(p50), p95_ms=float(p95), p99_ms=float(p99),
              errors=errors, avg_batch_size=avg_batch)


async def wait_ready():
  async with aiohttp.ClientSession() as session:
    for _ in range(240):
      try:
        async with session.get(URL + '/metrics'):
          return
      except aiohttp.ClientError:
        await asyncio.sleep(0.25)
  raise RuntimeError('server did not start')


def measure(model, batch, args):
  server = subprocess.Popen([sys.executable, '-m', 'serving.server', '--model', model,
                             '--max-batch-size', str(batch), '--port', str(PORT)])
  try:
    asyncio.run(wait_ready())
    return asyncio.run(drive(args.clients, args.seconds, args.warmup))
  finally:
    server.terminate()
    server.wait()


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--model', choices=['lstm', 'transformer'], default='lstm')
  p.add_argument('--clients', type=int, default=128)
  p.add_argument('--seconds', type=float, default=8)
  p.add_argument('--warmup', type=float, default=2)
  p.add_argument('--runs', type=int, default=3)
  p.add_argument('--batch-sizes', type=int, nargs='+', default=[1, 8, 32, 64])
  args = p.parse_args()

  rows = {}
  for batch in args.batch_sizes:
    runs = [measure(args.model, batch, args) for _ in range(args.runs)]
    rows[batch] = {k: round(statistics.median(r[k] for r in runs), 1) for k in runs[0]}
    rows[batch]['errors'] = sum(r['errors'] for r in runs)
    print(f'max batch {batch:3d}:', rows[batch], flush=True)

  results = {}
  if os.path.exists(RESULTS_PATH):
    with open(RESULTS_PATH) as f:
      results = json.load(f)
  device = torch.cuda.get_device_name() if torch.cuda.is_available() else platform.processor() or platform.machine()
  results[args.model] = dict(hardware=device, cpu_count=multiprocessing.cpu_count(), clients=args.clients,
                             seconds=args.seconds, runs=args.runs, by_max_batch_size=rows)
  with open(RESULTS_PATH, 'w') as f:
    json.dump(results, f, indent=2)


if __name__ == '__main__':
  main()
