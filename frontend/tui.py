import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from rich import box
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

DEFAULT_CHANNELS = [
    "s2", "s3", "s4",
    "s7", "s8", "s9", "s10", "s11", "s12",
    "s13", "s14", "s15", "s16", "s17", "s18",
]

WINDOW_ROWS = 30
WINDOW_COLS = 15


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 5.0) -> tuple[bool, Any, float]:
    start = time.perf_counter()
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            latency_ms = (time.perf_counter() - start) * 1000.0
            return True, json.loads(raw), latency_ms
    except urllib.error.HTTPError as exc:
        latency_ms = (time.perf_counter() - start) * 1000.0
        body = exc.read().decode("utf-8", errors="replace")
        return False, {"error": f"HTTP {exc.code}: {body}"}, latency_ms
    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000.0
        return False, {"error": str(exc)}, latency_ms


def load_window_from_json(path: str) -> list[list[float]]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, dict) and "sensor_data" in obj:
        matrix = obj["sensor_data"]
    elif isinstance(obj, list):
        matrix = obj
    else:
        raise ValueError("JSON must be a list of rows or a dict containing \"sensor_data\".")

    if not isinstance(matrix, list) or len(matrix) != WINDOW_ROWS:
        raise ValueError(f"Expected {WINDOW_ROWS} rows, got {len(matrix) if isinstance(matrix, list) else type(matrix).__name__}.")

    cleaned: list[list[float]] = []
    for r_idx, row in enumerate(matrix):
        if not isinstance(row, list) or len(row) != WINDOW_COLS:
            raise ValueError(f"Row {r_idx} must have {WINDOW_COLS} values.")
        vals = [float(x) for x in row]
        cleaned.append(vals)
    return cleaned


def load_window_from_cmapss(path: str, engine_id: int | None = None) -> tuple[int, list[list[float]]]:
    """
    Parses C-MAPSS whitespace-delimited space/tab rows:
    col 0: unit/engine id
    col 1: cycle
    col 2..4: operational settings (3)
    col 5..25: sensors s1..s21 (21)
    Selected 15 channels: s2, s3, s4, s7..s18 -> 1-based sensor index k corresponds to col (4 + k):
      s2->6, s3->7, s4->8, s7->11, s8->12, s9->13, s10->14, s11->15,
      s12->16, s13->17, s14->18, s15->19, s16->20, s17->21, s18->22
    """
    sensor_col_indices = [6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
    by_engine: dict[int, list[list[float]]] = {}

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            eid = int(float(parts[0]))
            feat = [float(parts[idx]) for idx in sensor_col_indices]
            by_engine.setdefault(eid, []).append(feat)

    if not by_engine:
        raise ValueError(f"No rows found in {path}.")

    chosen_id = engine_id if engine_id is not None else sorted(by_engine.keys())[0]
    if chosen_id not in by_engine:
        raise ValueError(f"Engine {chosen_id} not found in {path}. Available: {sorted(by_engine.keys())[:10]}...")

    seq = by_engine[chosen_id]
    if len(seq) >= WINDOW_ROWS:
        window = seq[-WINDOW_ROWS:]
    else:
        pad_row = list(seq[0])
        pad_count = WINDOW_ROWS - len(seq)
        window = [list(pad_row) for _ in range(pad_count)] + seq
    return chosen_id, window


def extract_rul(resp: Any) -> float | None:
    if not isinstance(resp, dict):
        return None
    for key in ("rul", "predicted_rul", "prediction", "rul_prediction"):
        if key in resp and isinstance(resp[key], (int, float)):
            return float(resp[key])
    return None


def health_badge(ok: bool, detail: str, latency_ms: float) -> Text:
    t = Text()
    if ok:
        t.append("● ONLINE ", style="bold green")
    else:
        t.append("● OFFLINE ", style="bold red")
    t.append(f"({latency_ms:.1f} ms) ", style="dim")
    t.append(detail, style="white")
    return t


def rul_status_style(rul: float | None) -> tuple[str, str]:
    if rul is None:
        return "UNKNOWN", "bold yellow"
    if rul <= 25.0:
        return "CRITICAL — INSPECT SOON", "bold red"
    if rul <= 60.0:
        return "MODERATE — MONITOR", "bold yellow"
    return "NOMINAL — HEALTHY", "bold green"


def build_sensor_table(window: list[list[float]], channels: list[str]) -> Table:
    table = Table(
        title=f"Latest Window ({WINDOW_ROWS} Cycles × {WINDOW_COLS} Channels: s2–s4, s7–s18)",
        box=box.SIMPLE_HEAVY,
        expand=True,
    )
    table.add_column("Cycle", justify="right", style="cyan", width=6)
    for ch in channels:
        table.add_column(ch, justify="right", width=8)

    # Show last 10 cycles in compact table to keep terminal readable
    display_rows = window[-10:]
    start_idx = WINDOW_ROWS - len(display_rows) + 1
    for offset, row in enumerate(display_rows):
        cycle_num = start_idx + offset
        cells = [f"{val:6.2f}" for val in row]
        table.add_row(str(cycle_num), *cells)
    return table


def render_dashboard(
    base_url: str,
    source_label: str,
    window: list[list[float]],
    channels: list[str],
    health_ok: bool,
    health_body: Any,
    health_ms: float,
    pred_ok: bool | None,
    pred_body: Any,
    pred_ms: float | None,
    true_rul: float | None,
) -> Layout:
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=5),
        Layout(name="body", ratio=1),
        Layout(name="footer", size=3),
    )
    layout["body"].split_row(
        Layout(name="left", ratio=1),
        Layout(name="right", ratio=2),
    )

    header_text = Text()
    header_text.append("RUL PREDICTIVE MAINTENANCE — TERMINAL FRONTEND\n", style="bold cyan")
    header_text.append(f"API: {base_url}   |   Source: {source_label}", style="white")
    layout["header"].update(Panel(header_text, border_style="cyan"))

    left_content = Text()
    left_content.append("API Health (/health):\n", style="bold")
    left_content.append_text(health_badge(health_ok, json.dumps(health_body), health_ms))
    left_content.append("\n\n")

    rul_val = extract_rul(pred_body) if pred_ok else None
    status_label, status_style = rul_status_style(rul_val)

    left_content.append("Prediction (/predict):\n", style="bold")
    if pred_ok is None:
        left_content.append("Pending...\n", style="dim")
    elif pred_ok and rul_val is not None:
        left_content.append(f"Predicted RUL: {rul_val:.2f} cycles\n", style="bold bright_white")
        left_content.append(f"Status: {status_label}\n", style=status_style)
        if pred_ms is not None:
            left_content.append(f"Inference Latency: {pred_ms:.1f} ms\n", style="dim")
        if true_rul is not None:
            err = abs(rul_val - true_rul)
            pct = (err / true_rul * 100.0) if true_rul != 0 else None
            left_content.append(f"True RUL: {true_rul:.2f} cycles | Abs Err: {err:.2f}", style="magenta")
            if pct is not None:
                left_content.append(f" ({pct:.1f}%)", style="magenta")
            left_content.append("\n")
    else:
        left_content.append(f"Error: {json.dumps(pred_body)}\n", style="bold red")
        if pred_ms is not None:
            left_content.append(f"Latency: {pred_ms:.1f} ms\n", style="dim")

    layout["left"].update(Panel(left_content, title="Inference Status", border_style="green" if pred_ok else "yellow"))
    layout["right"].update(Panel(build_sensor_table(window, channels), border_style="blue"))

    footer_text = Text(
        "Tip: Run `rul-serve --host 127.0.0.1 --port 8000` in another terminal. Press Ctrl+C to exit.",
        style="dim",
    )
    layout["footer"].update(Panel(footer_text, border_style="dim"))
    return layout


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Terminal frontend for RUL Predictive Maintenance FastAPI service.")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="Base URL of FastAPI service (default: http://127.0.0.1:8000)")
    parser.add_argument("--input", default="examples/sample-window.json", help="Path to 30x15 JSON window or C-MAPSS .txt file")
    parser.add_argument("--cmapss", action="store_true", help="Treat --input as a C-MAPSS trajectory file (e.g., test_FD001.txt)")
    parser.add_argument("--engine-id", type=int, default=None, help="Engine ID when using --cmapss")
    parser.add_argument("--true-rul", type=float, default=None, help="Optional ground-truth RUL in cycles for error calculation")
    parser.add_argument("--watch", type=float, default=0.0, help="Refresh interval in seconds (0 = single run and exit)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    console = Console()
    base_url = args.api_url.rstrip("/")

    try:
        if args.cmapss:
            eid, window = load_window_from_cmapss(args.input, args.engine_id)
            source_label = f"{os.path.basename(args.input)} (engine {eid})"
        else:
            window = load_window_from_json(args.input)
            source_label = args.input
    except Exception as exc:
        console.print(f"[bold red]Failed to load window:[/bold red] {exc}")
        return 1

    payload = {"sensor_data": window}

    def run_once() -> Layout:
        h_ok, h_body, h_ms = http_json(f"{base_url}/health")
        if h_ok:
            p_ok, p_body, p_ms = http_json(f"{base_url}/predict", payload=payload)
        else:
            p_ok, p_body, p_ms = False, {"error": "Skipped /predict because /health failed"}, None
        return render_dashboard(
            base_url=base_url,
            source_label=source_label,
            window=window,
            channels=DEFAULT_CHANNELS,
            health_ok=h_ok,
            health_body=h_body,
            health_ms=h_ms,
            pred_ok=p_ok,
            pred_body=p_body,
            pred_ms=p_ms,
            true_rul=args.true_rul,
        )

    if args.watch and args.watch > 0:
        try:
            with Live(run_once(), console=console, refresh_per_second=4) as live:
                while True:
                    time.sleep(args.watch)
                    live.update(run_once())
        except KeyboardInterrupt:
            console.print("\n[dim]Stopped terminal frontend.[/dim]")
        return 0

    layout = run_once()
    console.print(layout)
    return 0


if __name__ == "__main__":
    sys.exit(main())

