from __future__ import annotations
import csv, json, random
from pathlib import Path
from typing import Dict, List
from omninas_lab.supernet.one_shot import sample_path
from omninas_lab.predictors.zero_cost import compute_zero_cost_proxies
from omninas_lab.predictors.surrogate_models import predict_metrics
from omninas_lab.cognitive.cognitive_score import compute_cognitive_profile
from omninas_lab.search.objectives import cognitive_aware_objective, scalar_objective
from omninas_lab.paper.stats import bootstrap_ci, cliffs_delta, wilcoxon_like_signed_rank
from omninas_lab.paper.behavior import cluster_search_trajectory

def _candidate(seed: int) -> Dict:
    arch = sample_path(seed)
    proxies = compute_zero_cost_proxies(arch)
    pred = predict_metrics(arch, proxies.score)
    cog = compute_cognitive_profile(arch)
    metrics = {
        "val_accuracy": pred.val_accuracy,
        "robust_accuracy": pred.robust_accuracy,
        "latency_ms": pred.latency_ms,
        "energy_j": round(pred.energy_mj / 1000.0, 6),
        "params_m": arch["params_m"],
    }
    arch2 = dict(arch)
    arch2.update(metrics)
    arch2.update({
        "zero_cost_score": round(proxies.score, 6),
        "cognitive_complexity": cog.cognitive_complexity,
        "activation_entropy": cog.activation_entropy,
        "gradient_variance": cog.gradient_variance,
        "path_redundancy": cog.path_redundancy,
        "layer_mutual_information": cog.layer_mutual_information,
    })
    arch2["baseline_objective"] = scalar_objective(metrics)
    arch2["canas_objective"] = cognitive_aware_objective(metrics, cog.cognitive_complexity)
    return arch2

def run_canas_omega_study(output_dir: str, n: int = 84) -> Dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = [_candidate(i + 1) for i in range(n)]
    runs = cluster_search_trajectory(runs)
    runs.sort(key=lambda x: x["canas_objective"], reverse=True)
    leaderboard = runs[:15]
    base_scores = [r["baseline_objective"] for r in runs[:30]]
    canas_scores = [r["canas_objective"] for r in runs[:30]]
    improvements = [c-b for c,b in zip(canas_scores, base_scores)]
    summary = {
        "study_name": "ca_nas_omega",
        "candidate_count": len(runs),
        "best_arch": leaderboard[0]["arch_id"],
        "best_signature": leaderboard[0].get("signature", leaderboard[0]["arch_id"]),
        "best_canas_objective": leaderboard[0]["canas_objective"],
        "best_baseline_objective": leaderboard[0]["baseline_objective"],
        "behavior_clusters": {k: sum(1 for r in runs if r["behavior_cluster"] == k) for k in sorted(set(r["behavior_cluster"] for r in runs))},
        "improvement_bootstrap": bootstrap_ci(improvements),
        "wilcoxon_proxy": wilcoxon_like_signed_rank(canas_scores, base_scores),
        "cliffs_delta": cliffs_delta(canas_scores, base_scores),
        "claim_boundary": "preview_surrogate_protocol_with_novel_cognitive_objective",
    }
    ablations = [
        {"setting": "baseline_multi_objective", "score_mean": round(sum(base_scores)/len(base_scores), 6)},
        {"setting": "ca_nas_full", "score_mean": round(sum(canas_scores)/len(canas_scores), 6)},
        {"setting": "no_entropy", "score_mean": round(sum(r["canas_objective"] + 0.08*r["activation_entropy"] for r in runs[:30]) / 30.0, 6)},
        {"setting": "no_redundancy", "score_mean": round(sum(r["canas_objective"] + 0.08*r["path_redundancy"] for r in runs[:30]) / 30.0, 6)},
        {"setting": "single_objective_acc_only", "score_mean": round(sum(r["val_accuracy"] for r in runs[:30]) / 30.0, 6)},
    ]

    (out / 'canas_runs.json').write_text(json.dumps(runs, indent=2), encoding='utf-8')
    (out / 'canas_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (out / 'ablation_table.json').write_text(json.dumps(ablations, indent=2), encoding='utf-8')
    with (out / 'canas_leaderboard.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(leaderboard[0].keys()))
        writer.writeheader(); writer.writerows(leaderboard)
    with (out / 'ablation_table.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['setting', 'score_mean'])
        writer.writeheader(); writer.writerows(ablations)
    return {"runs": runs, "leaderboard": leaderboard, "summary": summary}
