"""Run the locked traffic MLP with NumPy only (Jetson CPU).

python3 jetson_mlp.py --runs 300 --json-out jetson_mlp_results.json
python3 jetson_mlp.py --runs 300 --stress-seconds 30
python3 jetson_mlp.py --sensor 43 --input window.csv
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np


def load_bundle(path):
    """Read numeric arrays and JSON metadata; pickle loading is disabled."""
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    meta = json.loads(str(arrays.pop("meta")))
    if meta.get("format_version") != 1 or meta.get("horizon") != 1:
        raise ValueError("Unsupported deployment bundle format/horizon.")
    return meta, arrays


def predict_scaled(meta, arrays, windows):
    """Dense -> ReLU -> Dense; exported layer order also supports more Dense layers."""
    x = np.asarray(windows, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != meta["lookback"]:
        raise ValueError("Expected standardized (batch, lookback) inputs.")
    for layer in meta["layers"]:
        x = x @ arrays[layer["kernel"]] + arrays[layer["bias"]]
        if layer["activation"] == "relu":
            x = np.maximum(x, 0)
        elif layer["activation"] != "linear":
            raise ValueError("Unsupported exported activation.")
    if x.shape != (len(windows), 1) or not np.isfinite(x).all():
        raise ValueError("Invalid MLP output.")
    return x[:, 0]


def forecast(meta, arrays, raw_window, sensor):
    """Forecast one hour ahead from one sensor's oldest-to-newest raw history."""
    key = str(sensor)
    if key not in meta["scalers"]:
        raise ValueError("No locked historical scaler for sensor " + key)
    raw = np.asarray(raw_window, dtype=np.float64)
    if raw.shape != (meta["lookback"],):
        raise ValueError("Expected exactly %d hourly readings." % meta["lookback"])
    if not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
        raise ValueError("Occupancy must contain finite fractions in [0, 1].")
    mu, sigma = meta["scalers"][key]
    if not np.isfinite(mu) or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Invalid exported sensor scaler.")
    scaled = ((raw - mu) / sigma).astype(np.float32)[None, :]
    return float(predict_scaled(meta, arrays, scaled)[0]) * sigma + mu


def verify(meta, arrays):
    """Check model math and the raw-unit scaling path before any benchmark."""
    scaled = predict_scaled(meta, arrays, arrays["check_X"])
    np.testing.assert_allclose(scaled, arrays["check_keras_scaled"], atol=1e-5, rtol=1e-5)
    raw_predictions = np.array([
        forecast(meta, arrays, raw, int(sensor))
        for raw, sensor in zip(arrays["check_raw"], arrays["check_sensors"])
    ])
    np.testing.assert_allclose(raw_predictions, arrays["check_keras_raw"], atol=1e-6, rtol=1e-5)
    return (float(np.max(np.abs(scaled - arrays["check_keras_scaled"]))),
            float(np.max(np.abs(raw_predictions - arrays["check_keras_raw"]))))


def read_window(path):
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    values = np.loadtxt(path, delimiter=",", ndmin=2)
    if values.shape[1] != 1:
        raise ValueError("CSV input must have exactly one column, without a header.")
    return values[:, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).with_name("mlp_edge.npz"))
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--stress-seconds", type=float, default=0.0,
                        help="Extra repeated forecasts for observing tegrastats; separate from latency samples")
    parser.add_argument("--sensor", type=int)
    parser.add_argument("--input", type=Path, help="One-column headerless CSV or one-dimensional .npy")
    parser.add_argument("--json-out", type=Path, help="Save this device's actual measurements")
    args = parser.parse_args()
    if args.runs < 1 or not np.isfinite(args.stress_seconds) or args.stress_seconds < 0:
        parser.error("--runs must be positive and --stress-seconds finite and nonnegative")
    if (args.sensor is None) != (args.input is None):
        parser.error("Provide --sensor and --input together")
    meta, arrays = load_bundle(args.bundle)
    scaled_diff, raw_diff = verify(meta, arrays)
    sensor = meta["example_sensor"] if args.sensor is None else args.sensor
    raw = arrays["example_raw"] if args.input is None else read_window(args.input)
    for _ in range(20):
        result = forecast(meta, arrays, raw, sensor)
    times_ms = []
    for _ in range(args.runs):
        start = time.perf_counter()
        result = forecast(meta, arrays, raw, sensor)
        times_ms.append((time.perf_counter() - start) * 1000)
    board_path = Path("/proc/device-tree/model")
    board = board_path.read_text().strip("\x00\n ") if board_path.exists() else platform.machine()
    report = {
        "host": platform.node(), "device": board, "architecture": platform.machine(),
        "python": platform.python_version(), "numpy": np.__version__, "cpu_cores": os.cpu_count(),
        "backend": "NumPy CPU", "parameters": meta["params"],
        "bundle_KiB": args.bundle.stat().st_size / 1024,
        "weights_KiB": meta["weight_bytes"] / 1024,
        "source_model_sha256": meta["source_model_sha256"],
        "parity_pass": True, "max_scaled_difference": scaled_diff, "max_occupancy_difference": raw_diff,
        "runs": args.runs, "median_ms": float(np.median(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)), "mean_ms": float(np.mean(times_ms)),
        "timing_scope": "single-window validation, scaling, NumPy inference and inverse scaling; excludes file I/O and parity checks",
        "sensor": sensor, "forecast_occupancy": result,
        "input_source": "bundled historical demonstration" if args.input is None else str(args.input),
    }
    print("%s | %s | Python %s | NumPy %s" %
          (report["host"], board, report["python"], report["numpy"]), flush=True)
    print("Backend: NumPy CPU; parameters: %s; bundle: %.1f KiB" %
          (format(meta["params"], ","), report["bundle_KiB"]), flush=True)
    print("Parity PASS | max difference: %.8g standardized / %.8g occupancy" % (scaled_diff, raw_diff), flush=True)
    print("%d forecasts | median %.4f ms | p95 %.4f ms" %
          (args.runs, report["median_ms"], report["p95_ms"]), flush=True)
    print("Sensor %s | next-hour occupancy %.6f (%.3f%%); un-clipped output" %
          (sensor, result, 100 * result), flush=True)
    print("Input: " + report["input_source"], flush=True)
    if args.stress_seconds:
        print("Starting separate %.1f-second CPU stress observation..." % args.stress_seconds, flush=True)
        start = time.perf_counter()
        count = 0
        while time.perf_counter() - start < args.stress_seconds:
            forecast(meta, arrays, raw, sensor)
            count += 1
        report["stress_seconds"] = time.perf_counter() - start
        report["stress_forecasts"] = count
        print("Stress observation completed: %d repeated forecasts." % count, flush=True)
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Saved measurements to " + str(args.json_out))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, AssertionError, KeyError) as error:
        print("Deployment check failed: " + str(error), file=sys.stderr)
        sys.exit(1)
