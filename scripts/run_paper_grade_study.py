from __future__ import annotations
import csv, json, random, math
from pathlib import Path

from omninas_lab.models.search_space import default_search_space, architecture_from_config
from omninas_lab.benchmarks.adapters import build_adapter
from omninas_lab.search.objectives import scalar_objective
from omninas_lab.analysis.paper_reporting import generate_paper_figures, generate_html_report

RESULTS = Path("results/paper_grade_study")
ASSETS = Path("assets/figures")

def sample_config(rng: random.Random, space: dict) -> dict:
    return {k: rng.choice(v) for k, v in space.items()}

def run_search(seed: int, trials: int, adapter_name: str, dataset: str, target_device: str = "edge_gpu"):
    rng = random.Random(seed)
    space = default_search_space()
    adapter = build_adapter(adapter_name, target_device=target_device)
    runs = []
    for t in range(trials):
        cfg = sample_config(rng, space)
        arch = architecture_from_config(cfg)
        result = adapter.evaluate(arch, dataset=dataset)
        metrics = result.metrics
        objective = scalar_objective(metrics)
        runs.append({
            "trial": t,
            "seed": seed,
            "benchmark": adapter_name,
            "dataset": dataset,
            "signature": arch.signature,
            **arch.to_dict(),
            **metrics,
            "objective": objective,
        })
    return sorted(runs, key=lambda x: x["objective"], reverse=True)

def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    # Main leaderboard
    leaderboard = run_search(seed=17, trials=220, adapter_name="nasbench201", dataset="cifar10")
    write_csv(RESULTS / "leaderboard.csv", leaderboard[:50])
    (RESULTS / "runs.json").write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")

    # Benchmark comparison
    benchmark_comparison = {}
    for name, dataset in [("surrogate", "cifar10"), ("nasbench201", "cifar10"), ("natsbench", "cifar100"), ("hw_nas_bench", "cifar10")]:
        rows = run_search(seed=19, trials=120, adapter_name=name, dataset=dataset, target_device="raspi4")
        benchmark_comparison[name] = {
            "best_signature": rows[0]["signature"],
            "best_val_accuracy": rows[0]["val_accuracy"],
            "best_latency_ms": rows[0]["latency_ms"],
            "best_params_m": rows[0]["params_m"],
        }
    (RESULTS / "benchmark_comparison.json").write_text(json.dumps(benchmark_comparison, indent=2), encoding="utf-8")

    # Ablations
    configs = {
        "full_objective": {"val_accuracy": 1.0, "robust_accuracy": 0.35, "latency_ms": -0.012, "energy_j": -0.05, "params_m": -0.018},
        "no_robustness_term": {"val_accuracy": 1.0, "robust_accuracy": 0.0, "latency_ms": -0.012, "energy_j": -0.05, "params_m": -0.018},
        "weak_hardware_penalty": {"val_accuracy": 1.0, "robust_accuracy": 0.35, "latency_ms": -0.004, "energy_j": -0.02, "params_m": -0.010},
        "aggressive_hardware_penalty": {"val_accuracy": 0.9, "robust_accuracy": 0.35, "latency_ms": -0.020, "energy_j": -0.09, "params_m": -0.028},
    }
    from omninas_lab.search.objectives import scalar_objective
    sample_rows = run_search(seed=23, trials=100, adapter_name="nasbench201", dataset="cifar10")
    abl = {}
    for name, weights in configs.items():
        objs = [scalar_objective(r, weights=weights) for r in sample_rows[:40]]
        abl[name] = {
            "mean_objective": round(sum(objs)/len(objs), 6),
            "max_objective": round(max(objs), 6),
        }
    (RESULTS / "ablations.json").write_text(json.dumps(abl, indent=2), encoding="utf-8")

    # Seed stability
    stability = {}
    for seed in [3, 7, 11, 17, 23, 31]:
        rows = run_search(seed=seed, trials=90, adapter_name="nasbench201", dataset="cifar10")
        stability[str(seed)] = {
            "best_objective": rows[0]["objective"],
            "best_signature": rows[0]["signature"],
        }
    (RESULTS / "seed_stability.json").write_text(json.dumps(stability, indent=2), encoding="utf-8")

    # Repro manifest
    manifest = {
        "study_name": "paper_grade_preview",
        "benchmark_adapters": ["surrogate", "nasbench201", "natsbench", "hw_nas_bench"],
        "datasets": ["cifar10", "cifar100", "imagenet16-120"],
        "notes": [
            "Packaged results are preview artifacts generated from calibrated adapter fallbacks.",
            "Use real benchmark query backends for publication claims.",
            "Persistent Optuna studies supported via sqlite storage."
        ],
    }
    (RESULTS / "reproducibility_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary = {
        "best_signature": leaderboard[0]["signature"],
        "best_objective": leaderboard[0]["objective"],
        "best_val_accuracy": leaderboard[0]["val_accuracy"],
        "best_latency_ms": leaderboard[0]["latency_ms"],
        "best_params_m": leaderboard[0]["params_m"],
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    generate_paper_figures(RESULTS, ASSETS)
    generate_html_report(RESULTS, ASSETS, Path("reports/paper_grade_report.html"))

if __name__ == "__main__":
    main()
