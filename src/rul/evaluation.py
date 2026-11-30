"""Evaluate an exported ONNX model against the C-MAPSS FD001 test RUL labels."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import read_cmapss, sensor_features
from .inference import Predictor


def evaluate(model_path: str | Path, test_path: str | Path, rul_path: str | Path) -> dict[str, float]:
    engines = read_cmapss(test_path)
    truth = np.loadtxt(rul_path, dtype=np.float32, ndmin=1)
    if len(engines) != len(truth):
        raise ValueError(f"Found {len(engines)} test engines but {len(truth)} RUL labels")
    predictor = Predictor(model_path)
    predictions = []
    for _, rows in sorted(engines.items()):
        features = sensor_features(rows)
        if len(features) < predictor.window_size:
            pad = np.repeat(features[:1], predictor.window_size - len(features), axis=0)
            features = np.concatenate((pad, features), axis=0)
        predictions.append(predictor.predict(features[-predictor.window_size:]))
    error = np.asarray(predictions, dtype=np.float64) - truth
    return {"engines": float(len(error)), "mae_cycles": float(np.abs(error).mean()),
            "rmse_cycles": float(np.sqrt(np.mean(error ** 2)))}
