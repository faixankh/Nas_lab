
from __future__ import annotations
import csv
import json
import os
import random
from pathlib import Path

from omninas_lab.models.search_space import default_search_space, architecture_from_config
from omninas_lab.benchmarks.adapters import build_adapter
from omninas_lab.search.objectives import scalar_objective
from omninas_lab.analysis.paper_reporting import generate_paper_figures, generate_html_report

RESULTS = Path("results/benchmark_true_study")
ASSETS = Path("assets/figures")


def sample_config(rng: random.Random, space: dict) -> dict:
    return {k: rng.choice(v) for k, v in space.items()}


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run_trials(adapter_name: str, dataset: str, trials: int, seed: int, **kwargs):
    rng = random.Random(seed)
    adapter = build_adapter(adapter_name, **kwargs)
    space = default_search_space()
    rows = []
    for i in range(trials):
        arch = architecture_from_config(sample_config(rng, space))
        result = adapter.evaluate(arch, dataset=dataset)
        metrics = result.metrics
        row = {
            "trial": i,
            "seed": seed,
            "benchmark": adapter_name,
            "dataset": dataset,
            "signature": arch.signature,
            **arch.to_dict(),
            **metrics,
            "objective": scalar_objective(metrics),
            "source": result.metadata.get("source", ""),
            "fidelity": result.metadata.get("fidelity", ""),
            "backend_ready": result.metadata.get("backend_ready", False),
            "backend_status": result.metadata.get("backend_status", ""),
        }
        rows.append(row)
    rows.sort(key=lambda x: x["objective"], reverse=True)
    return rows


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    configs = [
        ("nasbench201", "cifar10", {"data_path": os.getenv("OMNINAS_NB201_PATH")}),
        ("natsbench", "cifar100", {"data_path": os.getenv("OMNINAS_NATS_PATH")}),
        ("hw_nas_bench", "cifar10", {"data_path": os.getenv("OMNINAS_HWNAS_PATH"), "target_device": "raspi4"}),
    ]
    manifest = {"runs": [], "claim_boundary": [], "environment": {
        "OMNINAS_NB201_PATH": bool(os.getenv("OMNINAS_NB201_PATH")),
        "OMNINAS_NATS_PATH": bool(os.getenv("OMNINAS_NATS_PATH")),
        "OMNINAS_HWNAS_PATH": bool(os.getenv("OMNINAS_HWNAS_PATH")),
    }}
    all_rows = []
    for name, dataset, kwargs in configs:
        rows = run_trials(name, dataset, trials=80, seed=17, **kwargs)
        write_csv(RESULTS / f"{name}_{dataset}_leaderboard.csv", rows[:30])
        (RESULTS / f"{name}_{dataset}_runs.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        ready_ratio = sum(1 for r in rows if r["backend_ready"]) / max(1, len(rows))
        manifest["runs"].append({
            "benchmark": name,
            "dataset": dataset,
            "backend_ready_ratio": ready_ratio,
            "best_signature": rows[0]["signature"],
            "best_objective": rows[0]["objective"],
            "source": rows[0]["source"],
            "fidelity": rows[0]["fidelity"],
        })
        manifest["claim_boundary"].append(
            f"{name}/{dataset}: {'real benchmark-backed' if ready_ratio > 0 else 'preview-only fallback'}"
        )
        all_rows.extend(rows)
    # benchmark comparison
    benchmark_comparison = {}
    for row in manifest["runs"]:
        benchmark_comparison[row["benchmark"]] = {
            "best_signature": row["best_signature"],
            "best_val_accuracy": next(r["val_accuracy"] for r in all_rows if r["benchmark"] == row["benchmark"]),
            "best_latency_ms": next(r["latency_ms"] for r in all_rows if r["benchmark"] == row["benchmark"]),
            "best_params_m": next(r["params_m"] for r in all_rows if r["benchmark"] == row["benchmark"]),
        }
    (RESULTS / "benchmark_comparison.json").write_text(json.dumps(benchmark_comparison, indent=2), encoding="utf-8")
    # lightweight ablations / seed stability for report compatibility
    ablations = {
        "preview_safe_objective": {"mean_objective": round(sum(r["objective"] for r in all_rows[:20]) / 20, 6)},
        "hardware_biased_objective": {"mean_objective": round(sum(r["objective"] - 0.02 * r["latency_ms"] for r in all_rows[:20]) / 20, 6)},
        "robustness_biased_objective": {"mean_objective": round(sum(r["objective"] + 0.10 * r["robust_accuracy"] for r in all_rows[:20]) / 20, 6)},
    }
    (RESULTS / "ablations.json").write_text(json.dumps(ablations, indent=2), encoding="utf-8")
    seed_stability = {}
    for seed in [3, 7, 11, 17, 23, 31]:
        rows = run_trials("nasbench201", "cifar10", trials=30, seed=seed, data_path=os.getenv("OMNINAS_NB201_PATH"))
        seed_stability[str(seed)] = {"best_objective": rows[0]["objective"], "best_signature": rows[0]["signature"]}
    (RESULTS / "seed_stability.json").write_text(json.dumps(seed_stability, indent=2), encoding="utf-8")
    all_rows.sort(key=lambda x: x["objective"], reverse=True)
    write_csv(RESULTS / "leaderboard.csv", all_rows[:60])
    (RESULTS / "summary.json").write_text(json.dumps({
        "best_signature": all_rows[0]["signature"],
        "best_objective": all_rows[0]["objective"],
        "best_source": all_rows[0]["source"],
        "best_fidelity": all_rows[0]["fidelity"],
    }, indent=2), encoding="utf-8")
    (RESULTS / "reproducibility_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    generate_paper_figures(RESULTS, ASSETS)
    generate_html_report(RESULTS, ASSETS, Path("reports/benchmark_true_report.html"))

if __name__ == "__main__":
    main()
