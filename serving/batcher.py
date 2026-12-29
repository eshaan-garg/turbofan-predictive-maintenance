"""Dynamic batching: group requests that arrive together into one model call.

The first waiting request opens a batch. The batcher then collects more until
the batch is full or max_wait_ms has passed, runs the model once, and hands
each caller its own answer.
"""

import asyncio
from collections import deque


class QueueFull(Exception):
  """Too many requests are waiting, so new ones are refused."""


class Batcher:

  def __init__(self, predict, max_batch_size=64, max_wait_ms=2.0, max_queue=2048):
    self.predict = predict  # takes a list of inputs, returns a list of outputs
    self.max_batch_size = max_batch_size
    self.max_wait = max_wait_ms / 1000
    self.queue = asyncio.Queue(maxsize=max_queue)
    self.batch_sizes = deque(maxlen=10_000)
    self.task = None

  def start(self):
    self.task = asyncio.create_task(self._loop())

  async def stop(self):
    self.task.cancel()
    await asyncio.gather(self.task, return_exceptions=True)
    while not self.queue.empty():
      self.queue.get_nowait()[1].cancel()

  async def submit(self, item):
    future = asyncio.get_running_loop().create_future()
    try:
      self.queue.put_nowait((item, future))
    except asyncio.QueueFull:
      raise QueueFull from None
    return await future

  async def _collect(self):
    loop = asyncio.get_running_loop()
    batch = [await self.queue.get()]
    deadline = loop.time() + self.max_wait
    while len(batch) < self.max_batch_size:
      try:
        batch.append(self.queue.get_nowait())
        continue
      except asyncio.QueueEmpty:
        remaining = deadline - loop.time()
      if remaining <= 0:
        break
      try:
        batch.append(await asyncio.wait_for(self.queue.get(), remaining))
      except asyncio.TimeoutError:
        break
    return batch

  async def _loop(self):
    while True:
      batch = await self._collect()
      try:
        # A worker thread runs the model so the server can keep accepting requests.
        outputs = await asyncio.to_thread(self.predict, [item for item, _ in batch])
      except Exception as error:
        for _, future in batch:
          if not future.done():
            future.set_exception(error)
        continue
      self.batch_sizes.append(len(batch))
      for (_, future), output in zip(batch, outputs):
        if not future.done():  # the caller may have disconnected
          future.set_result(output)
