"""Production log monitoring over logs/predictions.jsonl."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def compute_monitoring_metrics(log_path: str | Path = "logs/predictions.jsonl") -> dict[str, Any]:
    """Parse JSONL prediction logs and compute endpoint counts, error rate, and P50/P95/P99 latencies."""
    path = Path(log_path)
    assert path.exists(), f"Missing prediction log file: {path}"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) >= 50, f"Expected >= 50 logged requests, got {len(records)}"

    df = pd.DataFrame(records)
    rows: list[dict[str, Any]] = []
    for endpoint, grp in df.groupby("endpoint", sort=True):
        lat = grp["latency_ms"].to_numpy(dtype=float)
        err_rate = float(np.mean(grp["status_code"].to_numpy(dtype=int) >= 400))
        rows.append({
            "endpoint": str(endpoint),
            "requests": int(len(grp)),
            "error_rate": err_rate,
            "p50_ms": float(np.percentile(lat, 50)),
            "p95_ms": float(np.percentile(lat, 95)),
            "p99_ms": float(np.percentile(lat, 99)),
        })

    all_lat = df["latency_ms"].to_numpy(dtype=float)
    overall = {
        "endpoint": "ALL",
        "requests": int(len(df)),
        "error_rate": float(np.mean(df["status_code"].to_numpy(dtype=int) >= 400)),
        "p50_ms": float(np.percentile(all_lat, 50)),
        "p95_ms": float(np.percentile(all_lat, 95)),
        "p99_ms": float(np.percentile(all_lat, 99)),
    }
    rows.append(overall)
    return {"total_requests": int(len(df)), "endpoints": rows}


def main() -> None:
    res = compute_monitoring_metrics()
    print(f"Total logged requests: {res['total_requests']}")
    for r in res["endpoints"]:
        print(
            f"  {r['endpoint']}: n={r['requests']}, err_rate={r['error_rate']:.4f}, "
            f"P50={r['p50_ms']:.2f}ms, P95={r['p95_ms']:.2f}ms, P99={r['p99_ms']:.2f}ms"
        )


if __name__ == "__main__":
    main()
