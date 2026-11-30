# RUL Predictive Maintenance

This project predicts how many operating cycles remain before a simulated turbofan engine reaches failure. It uses NASA's C-MAPSS FD001 data, a Transformer regressor, ONNX Runtime on CPU, and a FastAPI service.

## Setup on macOS

The project was run with Python 3.14. Create an isolated environment from the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train,serve,dev]'
```

## Reproduce synthetic smoke training

Synthetic data is useful for checking that file parsing, window creation, model training, export, and inference work together. It is not a replacement for real turbofan measurements and should not be used to claim predictive accuracy.

```bash
rul-synthetic --engines 24 --min-cycles 65 --max-cycles 85
rul-train --data data/synthetic/train_FD001.txt --output-dir models/synthetic --epochs 2
rul-predict data/synthetic/sample-window.json --model models/synthetic/best_model.onnx
```

## Train with the NASA FD001 files

The original C-MAPSS archive is listed by NASA's Prognostics Center of Excellence repository. Place the archive contents in `data/raw/`, including `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt`.

```bash
rul-train --data data/raw/train_FD001.txt --output-dir models --epochs 30
```

Training splits by engine, fits scaling only on training engines, prints per-epoch train/validation MSE to the terminal, and keeps the best validation checkpoint. Outputs are `models/best_model.pt`, `models/best_model.onnx`, and `models/preprocessing.json`.

Evaluate against the official held-out FD001 test trajectories and their RUL labels:

```bash
rul-evaluate --model models/best_model.onnx --test data/raw/test_FD001.txt --rul data/raw/RUL_FD001.txt
```

## Predict in the terminal

`examples/sample-window.json` contains a 30-cycle window of 15 sensor values from the NASA test set. Values are raw sensor readings; saved preprocessing metadata scales them automatically.

```bash
rul-predict examples/sample-window.json --model models/best_model.onnx
```

To score one of your own windows when you know its true RUL, save the matrix as JSON and run:

```bash
rul-check-window examples/my-window.json --true-rul 42 --model models/best_model.onnx
```

The command reports the prediction and its absolute error in cycles (plus percentage error when the true RUL is nonzero). A made-up input without a known RUL can only produce a prediction, not an accuracy measurement.

## Run the API

```bash
rul-serve --host 127.0.0.1 --port 8000
```

In another terminal, `GET /health` checks startup and `POST /predict` accepts `{"sensor_data": [[...], ...]}` with exactly 30 rows and 15 values per row:

```bash
curl http://127.0.0.1:8000/health
curl -H 'Content-Type: application/json' --data-binary @examples/sample-window.json http://127.0.0.1:8000/predict
```

## Model and preprocessing choices

- Window: the latest 30 cycles. Short sequences are left-padded with their first observed row.
- Features: sensor channels 2, 3, 4, and 7 through 18 (15 values). Training and serving must preserve this exact channel order.
- Labels: remaining cycles to the end of the training trajectory, capped at 125.
- Architecture: linear projection to 128 dimensions, learned positional embeddings, 3 Transformer encoder layers with 4 attention heads, mean pooling, and a scalar regression head.
- Training: AdamW, MSE loss, gradient clipping, deterministic seed, best validation checkpoint.
- Inference: ONNX Runtime CPU provider; FastAPI validates dimensions and rejects non-finite values.

## Checks

```bash
python -m unittest discover -s tests -v
```

The FD001 run in this workspace completed 30 epochs. Best held-out validation MSE was 336.27 cycles². On NASA's 100 official FD001 test engines, this checkpoint achieved MAE 14.14 cycles and RMSE 18.52 cycles. Results depend on the chosen feature list, split seed, and training setup; they are not a guarantee of real-world engine performance.
