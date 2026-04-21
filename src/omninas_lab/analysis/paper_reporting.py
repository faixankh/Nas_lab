from __future__ import annotations
from pathlib import Path
import csv, json, math, statistics
from typing import Iterable, List, Dict
import matplotlib.pyplot as plt

def load_leaderboard(path: Path) -> List[Dict]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def _floats(rows, key):
    return [float(r[key]) for r in rows]

def generate_paper_figures(results_dir: Path, assets_dir: Path) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)
    board = load_leaderboard(results_dir / "leaderboard.csv")
    top = board[:20]

    # pareto
    plt.figure(figsize=(8, 5))
    plt.scatter(_floats(top, "latency_ms"), _floats(top, "val_accuracy"))
    plt.xlabel("Latency (ms)")
    plt.ylabel("Validation accuracy")
    plt.title("Latency–accuracy frontier (top candidates)")
    plt.tight_layout()
    plt.savefig(assets_dir / "paper_pareto_frontier.png", dpi=180)
    plt.close()

    # ablation bars
    with (results_dir / "ablations.json").open("r", encoding="utf-8") as f:
        abl = json.load(f)
    labels = list(abl.keys())
    vals = [abl[k]["mean_objective"] for k in labels]
    plt.figure(figsize=(9, 5))
    plt.bar(labels, vals)
    plt.ylabel("Mean scalar objective")
    plt.title("Ablation study")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(assets_dir / "ablation_board.png", dpi=180)
    plt.close()

    # benchmark comparison
    with (results_dir / "benchmark_comparison.json").open("r", encoding="utf-8") as f:
        comp = json.load(f)
    labels = list(comp.keys())
    acc = [comp[k]["best_val_accuracy"] for k in labels]
    lat = [comp[k]["best_latency_ms"] for k in labels]
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.bar(labels, acc)
    ax1.set_ylabel("Best validation accuracy")
    ax2 = ax1.twinx()
    ax2.plot(labels, lat, marker="o")
    ax2.set_ylabel("Latency (ms)")
    plt.title("Benchmark / adapter comparison")
    plt.tight_layout()
    plt.savefig(assets_dir / "benchmark_comparison_board.png", dpi=180)
    plt.close()

    # seed stability
    with (results_dir / "seed_stability.json").open("r", encoding="utf-8") as f:
        seeds = json.load(f)
    xs = list(seeds.keys())
    ys = [seeds[k]["best_objective"] for k in xs]
    plt.figure(figsize=(8, 5))
    plt.plot(xs, ys, marker="o")
    plt.xlabel("Seed")
    plt.ylabel("Best objective")
    plt.title("Seed stability")
    plt.tight_layout()
    plt.savefig(assets_dir / "seed_stability_board.png", dpi=180)
    plt.close()

def generate_html_report(results_dir: Path, assets_dir: Path, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html = f"""
    <html><head><title>OmniNAS Lab Paper-Grade Report</title>
    <style>
    body{{font-family:Arial,sans-serif;margin:24px;background:#f7f8fb;color:#1d2330}}
    .grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
    .card{{background:white;padding:16px;border-radius:14px;box-shadow:0 10px 30px rgba(0,0,0,.08)}}
    img{{max-width:100%;border-radius:10px}}
    code{{background:#eef1f6;padding:2px 6px;border-radius:6px}}
    </style></head><body>
    <h1>OmniNAS Lab — paper-grade report</h1>
    <p>This report summarizes the packaged preview experiments, ablations, and adapter-level comparisons.</p>
    <div class="grid">
      <div class="card"><h3>Pareto frontier</h3><img src="../assets/figures/paper_pareto_frontier.png"></div>
      <div class="card"><h3>Ablation study</h3><img src="../assets/figures/ablation_board.png"></div>
      <div class="card"><h3>Benchmark comparison</h3><img src="../assets/figures/benchmark_comparison_board.png"></div>
      <div class="card"><h3>Seed stability</h3><img src="../assets/figures/seed_stability_board.png"></div>
    </div>
    <div class="card" style="margin-top:18px">
      <h3>Reproducibility</h3>
      <p>Persistent study support is implemented through <code>optuna.create_study(..., storage=&lt;sqlite-url&gt;)</code>.</p>
      <p>Packaged preview outputs are located under <code>results/paper_grade_study/</code>.</p>
    </div>
    </body></html>
    """
    out_path.write_text(html, encoding="utf-8")
