"""FastAPI application factory with explicit request validation."""
from __future__ import annotations

import math
import os
from pathlib import Path

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover
    raise ImportError("Serving requires FastAPI and Pydantic. Run: pip install -e '.[serve]'") from exc

from .inference import Predictor


class SensorPayload(BaseModel):
    sensor_data: list[list[float]] = Field(..., description="30 cycles by 15 sensor features")


def create_app(model_path: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="RUL Predictive Maintenance", version="0.1.0")
    path = Path(model_path or os.getenv("RUL_MODEL_PATH", "models/best_model.onnx"))
    predictor: Predictor | None = None

    @app.on_event("startup")
    def load_model() -> None:
        nonlocal predictor
        predictor = Predictor(path)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok" if predictor is not None else "starting"}

    @app.post("/predict")
    def predict(payload: SensorPayload) -> dict[str, float]:
        if predictor is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")
        try:
            values = payload.sensor_data
            if len(values) != predictor.window_size or any(len(row) != predictor.feature_count for row in values):
                raise ValueError(f"sensor_data must have shape ({predictor.window_size}, {predictor.feature_count})")
            if any(not math.isfinite(float(v)) for row in values for v in row):
                raise ValueError("sensor_data must contain only finite numbers")
            return {"predicted_rul": predictor.predict(values)}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


app = create_app()
