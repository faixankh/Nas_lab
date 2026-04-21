#!/usr/bin/env python3
from __future__ import annotations
import json, os
from pathlib import Path

root = Path(".")
cfg = {
    "benchmarks": {
        "nasbench201": {
            "env_var": "OMNINAS_NB201_PATH",
            "expected_file": "NAS-Bench-201-v1_1-096897.pth",
            "status": bool(os.getenv("OMNINAS_NB201_PATH")),
        },
        "natsbench": {
            "env_var": "OMNINAS_NATS_PATH",
            "expected_file": "NATS-tss-v1_0-3ffb9-simple",
            "status": bool(os.getenv("OMNINAS_NATS_PATH")),
        },
        "hw_nas_bench": {
            "env_var": "OMNINAS_HWNAS_PATH",
            "expected_file": "HW-NAS-Bench-v1_0.pickle",
            "status": bool(os.getenv("OMNINAS_HWNAS_PATH")),
        },
    }
}
out = root / "results" / "benchmark_setup_status.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
print(f"Wrote {out}")
