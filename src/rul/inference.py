"""ONNX Runtime CPU inference helpers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import Standardizer


class Predictor:
    def __init__(self, model_path: str | Path, preprocessing_path: str | Path | None = None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("Inference requires ONNX Runtime. Run: pip install -e '.[serve]'") from exc
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}. Train first with rul-train.")
        self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected ONNX model to have exactly one input and one output")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        self.window_size = 30
        self.feature_count = 15
        self.scaler = None
        prep = Path(preprocessing_path) if preprocessing_path else self.model_path.with_name("preprocessing.json")
        if prep.is_file():
            with prep.open() as f:
                metadata = json.load(f)
            self.window_size = int(metadata["window_size"])
            self.feature_count = int(metadata["feature_count"])
            self.scaler = Standardizer.from_dict(metadata["scaler"])

    def predict(self, sensor_data: list[list[float]] | np.ndarray) -> float:
        x = np.asarray(sensor_data, dtype=np.float32)
        expected = (self.window_size, self.feature_count)
        if x.shape != expected:
            raise ValueError(f"sensor_data must have shape {expected}, got {x.shape}")
        if not np.isfinite(x).all():
            raise ValueError("sensor_data must contain only finite numbers")
        if self.scaler is not None:
            x = self.scaler.transform(x)
        pred = self.session.run([self.output_name], {self.input_name: x[None, ...]})[0]
        value = float(np.asarray(pred).reshape(-1)[0])
        if not np.isfinite(value):
            raise RuntimeError("ONNX model returned a non-finite prediction")
        return max(0.0, value)
