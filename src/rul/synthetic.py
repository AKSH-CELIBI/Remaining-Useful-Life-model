"""Generate deterministic FD001-shaped data for pipeline smoke tests only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def generate(path: str | Path, engines: int = 30, min_cycles: int = 70,
             max_cycles: int = 110, seed: int = 41) -> Path:
    if engines < 2 or min_cycles < 30 or max_cycles < min_cycles:
        raise ValueError("Need >=2 engines, min_cycles >=30, and max_cycles >= min_cycles")
    rng = np.random.default_rng(seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sample = []
    with path.open("w") as f:
        for engine in range(1, engines + 1):
            length = int(rng.integers(min_cycles, max_cycles + 1))
            offsets = rng.normal(0, 0.35, size=21)
            for cycle in range(1, length + 1):
                progress = cycle / length
                settings = np.array([0.7 + rng.normal(0, .015),
                                     0.3 + rng.normal(0, .015),
                                     100 + rng.normal(0, .2)])
                sensors = np.empty(21, dtype=np.float64)
                for j in range(21):
                    slope = (0.2 + 0.08 * (j % 5)) if j in range(1, 18) else 0.0
                    sensors[j] = 20 + 2*j + offsets[j] + slope*progress + rng.normal(0, .08)
                row = [engine, cycle, *settings, *sensors]
                if engine == 1 and cycle <= 30:
                    sample.append([float(row[col]) for col in [6, 7, 8, *range(11, 23)]])
                f.write(" ".join(f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v)
                                 for v in row) + "\n")
    (path.parent / "sample-window.json").write_text(
        json.dumps({"sensor_data": sample}, indent=2) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic FD001-shaped data for smoke tests")
    parser.add_argument("--output", default="data/synthetic/train_FD001.txt")
    parser.add_argument("--engines", type=int, default=30)
    parser.add_argument("--min-cycles", type=int, default=70)
    parser.add_argument("--max-cycles", type=int, default=110)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    path = generate(args.output, args.engines, args.min_cycles, args.max_cycles, args.seed)
    print(f"Generated {args.engines} synthetic engine trajectories: {path}", flush=True)


if __name__ == "__main__":
    main()
