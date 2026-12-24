import copy

import pytest
from fastapi.testclient import TestClient

from api import TRAIN_BOUNDS, app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def reading():
    return {k: (lo + hi) / 2 for k, (lo, hi) in TRAIN_BOUNDS.items()}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_predict_valid(client):
    r = client.post("/predict", json={"readings": [reading()] * 25})
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_rul"] >= 0
    assert body["cycles_used"] == 25
    assert len(body["top_drivers"]) == 5
    assert body["warnings"] == []


def test_predict_out_of_range_warns(client):
    bad = reading()
    bad["sensor_3"] = 5000.0
    r = client.post("/predict", json={"readings": [bad]})
    assert r.status_code == 200
    assert any("sensor_3" in w for w in r.json()["warnings"])


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.update(readings=[]),
        lambda p: p["readings"][0].pop("sensor_2"),
        lambda p: p["readings"][0].update(sensor_2="abc"),
        lambda p: p["readings"][0].update(extra_field=1),
    ],
)
def test_predict_invalid_422(client, mutate):
    payload = {"readings": [copy.deepcopy(reading())]}
    mutate(payload)
    assert client.post("/predict", json=payload).status_code == 422
