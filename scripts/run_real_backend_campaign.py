from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

def main() -> None:
    root = Path("results/benchmark_backed_execution")
    manifest = json.loads((root / "campaign_manifest.json").read_text())
    run_matrix = pd.read_csv(root / "run_matrix.csv")
    payload = {"campaign_name": manifest["campaign_name"], "status": "planning_only", "pending_trials": int(len(run_matrix)), "message": "Connect official benchmark assets and replace this planning artifact with real benchmark-backed runs."}
    (root / "real_backend_campaign_status.json").write_text(json.dumps(payload, indent=2))
    print(root / "real_backend_campaign_status.json")

if __name__ == "__main__":
    main()
