import asyncio
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from serving.batcher import Batcher, QueueFull
from serving.model import load_model, make_predict
from serving.server import SHAPE, create_app


def run(coroutine):
    return asyncio.run(coroutine)


async def with_batcher(predict, body, **options):
    batcher = Batcher(predict, **options)
    batcher.start()
    try:
        return await body(batcher)
    finally:
        await batcher.stop()


def test_each_request_gets_its_own_answer():
    async def body(b):
        answers = await asyncio.gather(*[b.submit(i) for i in range(100)])
        assert answers == [i * 2 for i in range(100)]
        assert max(b.batch_sizes) == 16  # really batched, never above the limit

    run(with_batcher(lambda xs: [x * 2 for x in xs], body, max_batch_size=16))


def test_lone_request_does_not_wait_for_a_full_batch():
    async def body(b):
        start = time.perf_counter()
        assert await b.submit(1) == 1
        assert time.perf_counter() - start < 1

    run(with_batcher(lambda xs: xs, body, max_batch_size=64, max_wait_ms=5))


def test_full_queue_is_rejected():
    async def body():
        b = Batcher(lambda xs: xs, max_queue=1)  # not started, so nothing drains
        waiting = asyncio.create_task(b.submit(1))
        await asyncio.sleep(0)
        with pytest.raises(QueueFull):
            await b.submit(2)
        waiting.cancel()

    run(body())


def test_model_error_reaches_caller_and_batcher_survives():
    def predict(xs):
        if "bad" in xs:
            raise RuntimeError("model failed")
        return xs

    async def body(b):
        with pytest.raises(RuntimeError):
            await b.submit("bad")
        assert await b.submit("ok") == "ok"

    run(with_batcher(predict, body))


def test_batched_output_matches_single():
    predict = make_predict(load_model("lstm", "cpu"))
    windows = list(np.random.default_rng(0).normal(100, 20, (32, *SHAPE)).astype(np.float32))
    single = [predict([w])[0] for w in windows]
    np.testing.assert_allclose(predict(windows), single, rtol=1e-4, atol=1e-3)


def test_http_predict_and_bad_shape():
    with TestClient(create_app(make_predict(load_model("lstm", "cpu")))) as client:
        good = client.post("/predict", json={"window": np.zeros(SHAPE).tolist()})
        assert good.status_code == 200 and good.json()["predicted_rul"] >= 0
        assert client.post("/predict", json={"window": [[1.0]]}).status_code == 422
        assert client.get("/metrics").json()["requests"] == 1
