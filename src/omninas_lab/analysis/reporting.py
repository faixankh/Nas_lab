
from __future__ import annotations
import csv, json
from pathlib import Path


def write_results(runs: list[dict], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'runs.json').write_text(json.dumps(runs, indent=2))
    fieldnames = ['trial', 'signature', 'objective', 'val_accuracy', 'robust_accuracy', 'latency_ms', 'energy_j', 'params_m']
    with open(out / 'leaderboard.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in runs:
            writer.writerow({k: row[k] for k in fieldnames})
