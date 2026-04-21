from __future__ import annotations
import json, os
from pathlib import Path

def detect(path_var: str) -> dict:
    value = os.environ.get(path_var, "").strip()
    return {"env_var": path_var, "configured": bool(value), "path": value, "exists": Path(value).exists() if value else False}

def main() -> None:
    report = {"nb201": detect("OMNINAS_NB201_PATH"), "nats": detect("OMNINAS_NATS_PATH"), "hwnas": detect("OMNINAS_HWNAS_PATH"), "study_db": os.environ.get("OMNINAS_STUDY_DB", "sqlite:///omninas_canas.db"), "backend_mode": os.environ.get("OMNINAS_BACKEND_MODE", "preview"), "preview_fallback_enabled": os.environ.get("OMNINAS_ENABLE_PREVIEW_FALLBACK", "1")}
    out = Path("results/benchmark_backed_execution/backend_bootstrap_status.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(out)

if __name__ == "__main__":
    main()
