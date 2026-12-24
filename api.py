"""FastAPI inference service for turbofan RUL prediction (XGBoost + SHAP)."""
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated

import joblib
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "xgboost_rul_model.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "models", "feature_names.pkl")

ROLL_WINDOWS = (5, 10, 20)
TOP_K_DRIVERS = 5

# Observed (min, max) per raw input on the FD001 training set. Inputs outside
# these ranges (padded by DRIFT_MARGIN of the span) produce a warning, not an
# error: the model still answers, but the caller is told it is extrapolating.
TRAIN_BOUNDS: dict[str, tuple[float, float]] = {
    "op_setting_1": (-0.0087, 0.0087),
    "op_setting_2": (-0.0006, 0.0006),
    "op_setting_3": (100.0, 100.0),
    "sensor_2": (641.21, 644.53),
    "sensor_3": (1571.04, 1616.91),
    "sensor_4": (1382.25, 1441.49),
    "sensor_7": (549.85, 556.06),
    "sensor_8": (2387.9, 2388.56),
    "sensor_9": (9021.73, 9244.59),
    "sensor_11": (46.85, 48.53),
    "sensor_12": (518.69, 523.38),
    "sensor_13": (2387.88, 2388.56),
    "sensor_14": (8099.94, 8293.72),
    "sensor_15": (8.3249, 8.5848),
    "sensor_17": (388.0, 400.0),
    "sensor_20": (38.14, 39.43),
    "sensor_21": (22.8942, 23.6184),
}
DRIFT_MARGIN = 0.10
SENSOR_COLS = [c for c in TRAIN_BOUNDS if c.startswith("sensor_")]

Num = Annotated[float, Field(allow_inf_nan=False)]


class SensorReading(BaseModel):
    """One engine cycle of telemetry (the 14 informative FD001 sensors)."""

    model_config = ConfigDict(extra="forbid")

    op_setting_1: Num
    op_setting_2: Num
    op_setting_3: Num
    sensor_2: Num
    sensor_3: Num
    sensor_4: Num
    sensor_7: Num
    sensor_8: Num
    sensor_9: Num
    sensor_11: Num
    sensor_12: Num
    sensor_13: Num
    sensor_14: Num
    sensor_15: Num
    sensor_17: Num
    sensor_20: Num
    sensor_21: Num


class PredictRequest(BaseModel):
    """Chronological cycle history for one engine; the last item is 'now'.

    The model uses rolling 5/10/20-cycle statistics, so send up to the last
    20+ cycles for best accuracy. A single reading is accepted (rolling std = 0).
    """

    model_config = ConfigDict(extra="forbid")

    readings: list[SensorReading] = Field(min_length=1, max_length=1000)


class ShapDriver(BaseModel):
    feature: str
    shap_value: float
    direction: str  # "decreases_rul" | "increases_rul"


class PredictResponse(BaseModel):
    predicted_rul: float
    cycles_used: int
    top_drivers: list[ShapDriver]
    warnings: list[str]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


@lru_cache(maxsize=1)
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    feature_names = list(joblib.load(FEATURES_PATH))
    explainer = shap.TreeExplainer(model)
    return model, feature_names, explainer


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_artifacts()  # fail fast at startup if the model is missing
    yield


app = FastAPI(title="Turbofan RUL API", version="1.0.0", lifespan=lifespan)


def build_features(readings: list[SensorReading], feature_names: list[str]):
    """Replicates train.extract_features for a single engine; returns last row."""
    df = pd.DataFrame([r.model_dump() for r in readings])
    for col in SENSOR_COLS:
        for w in ROLL_WINDOWS:
            roll = df[col].rolling(w, min_periods=1)
            df[f"{col}_roll_mean_{w}"] = roll.mean()
            df[f"{col}_roll_std_{w}"] = roll.std().fillna(0)
    return df.iloc[[-1]][feature_names]


def drift_warnings(readings: list[SensorReading]) -> list[str]:
    df = pd.DataFrame([r.model_dump() for r in readings])
    out = []
    for col, (lo, hi) in TRAIN_BOUNDS.items():
        pad = max(hi - lo, 1e-6) * DRIFT_MARGIN
        bad = int(((df[col] < lo - pad) | (df[col] > hi + pad)).sum())
        if bad:
            out.append(
                f"{col}: {bad} of {len(df)} readings outside expected range "
                f"[{lo}, {hi}] (+/-{DRIFT_MARGIN:.0%} margin); prediction may be unreliable"
            )
    return out


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        load_artifacts()
        return HealthResponse(status="ok", model_loaded=True)
    except Exception:
        return HealthResponse(status="degraded", model_loaded=False)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    model, feature_names, explainer = load_artifacts()
    X = build_features(req.readings, feature_names)
    rul = float(model.predict(X)[0])
    sv = explainer.shap_values(X)[0]
    order = sorted(range(len(sv)), key=lambda i: abs(sv[i]), reverse=True)
    drivers = [
        ShapDriver(
            feature=feature_names[i],
            shap_value=float(sv[i]),
            direction="increases_rul" if sv[i] > 0 else "decreases_rul",
        )
        for i in order[:TOP_K_DRIVERS]
    ]
    return PredictResponse(
        predicted_rul=max(rul, 0.0),
        cycles_used=len(req.readings),
        top_drivers=drivers,
        warnings=drift_warnings(req.readings),
    )
