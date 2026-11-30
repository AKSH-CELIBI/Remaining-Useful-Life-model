"""Reproducible engine-level split, training, best checkpoint, and ONNX export."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from .config import ModelConfig
from .data import Standardizer, build_windows, read_cmapss, sensor_features, split_engines


def train(data_path: str | Path, output_dir: str | Path, config: ModelConfig = ModelConfig()) -> Path:
    engines = read_cmapss(data_path)
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise RuntimeError("Training dependencies missing. Run: pip install -e '.[train]'") from exc
    from .model import RULTransformer

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    train_engines, val_engines = split_engines(engines, seed=config.seed)
    scaler = Standardizer().fit(sensor_features(rows) for rows in train_engines.values())
    x_train, y_train = build_windows(train_engines, scaler, config.window_size, config.max_rul)
    x_val, y_val = build_windows(val_engines, scaler, config.window_size, config.max_rul)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Training device: {device}", flush=True)
    model = RULTransformer(config.feature_count, config.window_size, config.d_model,
                           config.n_heads, config.num_layers, config.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.MSELoss()
    train_loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
                              batch_size=config.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)),
                            batch_size=config.batch_size, shuffle=False, num_workers=0)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    best_state = None
    for epoch in range(config.epochs):
        model.train()
        train_sum, count = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_sum += loss.item() * len(xb)
            count += len(xb)
        model.eval()
        val_sum, val_count = 0.0, 0
        with torch.inference_mode():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_sum += loss_fn(model(xb), yb).item() * len(xb)
                val_count += len(xb)
        val_mse = val_sum / val_count
        print(f"epoch {epoch + 1:02d}/{config.epochs} train_mse={train_sum/count:.4f} val_mse={val_mse:.4f}", flush=True)
        if np.isfinite(val_mse) and val_mse < best_loss:
            best_loss = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("Training did not produce a finite validation score")
    model.load_state_dict(best_state)
    checkpoint = out / "best_model.pt"
    torch.save({"state_dict": best_state, "config": config.__dict__, "val_mse": best_loss}, checkpoint)
    with (out / "preprocessing.json").open("w") as f:
        json.dump({"scaler": scaler.to_dict(), "feature_count": config.feature_count,
                   "window_size": config.window_size, "max_rul": config.max_rul}, f, indent=2)
    onnx_path = out / "best_model.onnx"
    model.eval().cpu()
    dummy = torch.zeros(1, config.window_size, config.feature_count, dtype=torch.float32)
    torch.onnx.export(model, dummy, str(onnx_path), input_names=["sensor_window"],
                      output_names=["predicted_rul"], dynamic_axes={"sensor_window": {0: "batch"},
                      "predicted_rul": {0: "batch"}}, opset_version=17, dynamo=False)
    print(f"Saved best checkpoint: {checkpoint}\nExported ONNX model: {onnx_path}\nBest validation MSE: {best_loss:.4f}", flush=True)
    return onnx_path
