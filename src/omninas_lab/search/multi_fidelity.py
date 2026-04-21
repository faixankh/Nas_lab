from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

from omninas_lab.predictors.zero_cost import compute_zero_cost_proxies
from omninas_lab.predictors.surrogate_models import predict_metrics


@dataclass
class RungBudget:
    epochs: int
    candidates: int


DEFAULT_RUNG_PLAN = [
    RungBudget(epochs=1, candidates=128),
    RungBudget(epochs=4, candidates=32),
    RungBudget(epochs=12, candidates=8),
    RungBudget(epochs=50, candidates=3),
]


def run_successive_halving(candidates: Iterable[Dict]) -> List[Dict]:
    pool = list(candidates)
    history: List[Dict] = []
    for rung, budget in enumerate(DEFAULT_RUNG_PLAN):
        scored = []
        for arch in pool:
            proxies = compute_zero_cost_proxies(arch)
            preds = predict_metrics(arch, proxies.score)
            composite = preds.val_accuracy + 0.35 * preds.robust_accuracy - 0.22 * preds.latency_ms - 0.16 * preds.energy_mj
            scored.append({
                **arch,
                'rung': rung,
                'budget_epochs': budget.epochs,
                'zero_cost_score': round(proxies.score, 3),
                'pred_val_accuracy': preds.val_accuracy,
                'pred_robust_accuracy': preds.robust_accuracy,
                'pred_latency_ms': preds.latency_ms,
                'pred_energy_mj': preds.energy_mj,
                'pred_ece': preds.calibration_error,
                'composite_score': round(composite, 3),
            })
        scored.sort(key=lambda x: x['composite_score'], reverse=True)
        survivors = max(1, min(budget.candidates, len(scored)))
        top = scored[:survivors]
        history.extend(top)
        pool = top
    return history
