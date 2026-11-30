"""NASA C-MAPSS parsing and leakage-safe preprocessing."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


def read_cmapss(path: str | Path) -> dict[int, np.ndarray]:
    """Read whitespace-delimited FD001-style rows, grouped and cycle-sorted by engine."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"C-MAPSS data file not found: {path}")
    rows: dict[int, list[list[float]]] = {}
    with path.open(newline="") as f:
        for line_no, line in enumerate(f, 1):
            fields = line.split()
            if not fields:
                continue
            try:
                values = [float(v) for v in fields]
            except ValueError as exc:
                raise ValueError(f"Invalid numeric row at {path}:{line_no}") from exc
            if len(values) != 26:
                raise ValueError(f"Expected 26 columns at {path}:{line_no}, got {len(values)}")
            if not all(np.isfinite(values)):
                raise ValueError(f"Non-finite value at {path}:{line_no}")
            engine = int(values[0])
            rows.setdefault(engine, []).append(values)
    if not rows:
        raise ValueError(f"No data rows found in {path}")
    grouped = {}
    for engine, engine_rows in rows.items():
        arr = np.asarray(engine_rows, dtype=np.float32)
        order = np.argsort(arr[:, 1], kind="stable")
        arr = arr[order]
        cycles = arr[:, 1]
        if len(cycles) > 1 and np.any(np.diff(cycles) <= 0):
            raise ValueError(f"Engine {engine} has duplicate or invalid cycle values")
        grouped[engine] = arr
    return grouped


class Standardizer:
    """Feature standardizer; fit only on the training partition."""
    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, arrays: Iterable[np.ndarray]) -> "Standardizer":
        chunks = [np.asarray(a, dtype=np.float64) for a in arrays]
        if not chunks or any(a.ndim != 2 or not len(a) for a in chunks):
            raise ValueError("Cannot fit scaler: expected non-empty 2D training arrays")
        data = np.concatenate(chunks, axis=0)
        if not np.isfinite(data).all():
            raise ValueError("Training features contain non-finite values")
        self.mean = data.mean(axis=0).astype(np.float32)
        scale = data.std(axis=0).astype(np.float32)
        scale[scale < 1e-8] = 1.0
        self.scale = scale
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.mean is None or self.scale is None:
            raise RuntimeError("Scaler must be fit before transform")
        values = np.asarray(values, dtype=np.float32)
        if values.shape[-1] != len(self.mean):
            raise ValueError(f"Expected {len(self.mean)} features, got {values.shape[-1]}")
        return ((values - self.mean) / self.scale).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        if self.mean is None or self.scale is None:
            raise RuntimeError("Cannot serialize an unfitted scaler")
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, list[float]]) -> "Standardizer":
        obj = cls()
        obj.mean = np.asarray(data["mean"], dtype=np.float32)
        obj.scale = np.asarray(data["scale"], dtype=np.float32)
        if obj.mean.ndim != 1 or obj.scale.shape != obj.mean.shape or np.any(obj.scale <= 0):
            raise ValueError("Invalid serialized scaler statistics")
        return obj


def sensor_features(engine_rows: np.ndarray) -> np.ndarray:
    """Select 15 sensor channels (sensors 2,3,4,7-18)."""
    # C-MAPSS columns: unit, cycle, 3 settings, then sensors 1..21.
    sensor_cols = [6, 7, 8, *range(11, 23)]
    return np.asarray(engine_rows[:, sensor_cols], dtype=np.float32)


def build_windows(engines: dict[int, np.ndarray], scaler: Standardizer, window_size: int = 30,
                  max_rul: float = 125.0) -> tuple[np.ndarray, np.ndarray]:
    """Generate right-aligned windows and capped training RUL labels."""
    windows, labels = [], []
    for rows in engines.values():
        feats = scaler.transform(sensor_features(rows))
        end_cycle = rows[-1, 1]
        for end in range(len(rows)):
            start = max(0, end - window_size + 1)
            chunk = feats[start:end + 1]
            if len(chunk) < window_size:
                chunk = np.concatenate((np.repeat(chunk[:1], window_size - len(chunk), axis=0), chunk))
            windows.append(chunk)
            labels.append(min(max_rul, max(0.0, float(end_cycle - rows[end, 1]))))
    if not windows:
        raise ValueError("No engine windows could be generated")
    return np.stack(windows).astype(np.float32), np.asarray(labels, dtype=np.float32)


def split_engines(engines: dict[int, np.ndarray], validation_fraction: float = 0.2,
                  seed: int = 42) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Split by engine so windows from an engine cannot leak across partitions."""
    ids = np.asarray(sorted(engines), dtype=int)
    if len(ids) < 2:
        raise ValueError("At least two engines are required for a train/validation split")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val = min(len(ids) - 1, max(1, round(len(ids) * validation_fraction)))
    val_ids = set(ids[:n_val].tolist())
    return ({i: v for i, v in engines.items() if i not in val_ids},
            {i: v for i, v in engines.items() if i in val_ids})
