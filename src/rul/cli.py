from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import ModelConfig


def train_main() -> None:
    parser = argparse.ArgumentParser(description="Train the C-MAPSS RUL Transformer and export ONNX")
    parser.add_argument("--data", default="data/train_FD001.txt")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    from .training import train
    train(args.data, args.output_dir, ModelConfig(epochs=args.epochs))


def serve_main() -> None:
    parser = argparse.ArgumentParser(description="Run the FastAPI RUL inference service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit("Install service dependencies with: pip install -e '.[serve]'") from exc
    uvicorn.run("rul.api:app", host=args.host, port=args.port)


def predict_main() -> None:
    parser = argparse.ArgumentParser(description="Run ONNX inference on a JSON 30x15 window")
    parser.add_argument("window_json", help="JSON file containing the sensor_data matrix")
    parser.add_argument("--model", default="models/best_model.onnx")
    args = parser.parse_args()
    from .inference import Predictor
    path = Path(args.window_json)
    with path.open() as f:
        payload = json.load(f)
    data = payload.get("sensor_data", payload)
    result = Predictor(args.model).predict(data)
    print(json.dumps({"predicted_rul": result}), flush=True)


def evaluate_main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the ONNX model on labeled C-MAPSS test engines")
    parser.add_argument("--model", default="models/best_model.onnx")
    parser.add_argument("--test", default="data/raw/test_FD001.txt")
    parser.add_argument("--rul", default="data/raw/RUL_FD001.txt")
    args = parser.parse_args()
    from .evaluation import evaluate
    print(json.dumps(evaluate(args.model, args.test, args.rul), indent=2), flush=True)


def check_window_main() -> None:
    parser = argparse.ArgumentParser(description="Compare one window prediction with its known RUL")
    parser.add_argument("window_json", help="JSON containing sensor_data as a 30x15 matrix")
    parser.add_argument("--true-rul", type=float, required=True, help="Known remaining cycles for this window")
    parser.add_argument("--model", default="models/best_model.onnx")
    args = parser.parse_args()
    if args.true_rul < 0:
        parser.error("--true-rul must be non-negative")
    with Path(args.window_json).open() as f:
        payload = json.load(f)
    data = payload.get("sensor_data", payload)
    from .inference import Predictor
    predicted = Predictor(args.model).predict(data)
    error = abs(predicted - args.true_rul)
    result = {"predicted_rul": predicted, "true_rul": args.true_rul,
              "absolute_error_cycles": error,
              "absolute_percentage_error": (100 * error / args.true_rul if args.true_rul else None)}
    print(json.dumps(result, indent=2), flush=True)
