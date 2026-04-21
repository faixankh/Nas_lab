from __future__ import annotations
from typing import Dict, Tuple

def scalar_objective(metrics: Dict[str, float], weights: Dict[str, float] | None = None) -> float:
    w = {
        "val_accuracy": 1.0,
        "robust_accuracy": 0.35,
        "latency_ms": -0.012,
        "energy_j": -0.05,
        "params_m": -0.018,
    }
    if weights:
        w.update(weights)
    return round(sum(metrics[k] * v for k, v in w.items() if k in metrics), 6)

def multi_objective_tuple(metrics: Dict[str, float]) -> Tuple[float, float, float]:
    # maximize accuracy, minimize latency, minimize params
    return (
        float(metrics["val_accuracy"]),
        -float(metrics["latency_ms"]),
        -float(metrics["params_m"]),
    )


def cognitive_aware_objective(metrics: Dict[str, float], cognitive_complexity: float, weights: Dict[str, float] | None = None) -> float:
    w = {
        "val_accuracy": 1.0,
        "robust_accuracy": 0.42,
        "latency_ms": -0.012,
        "energy_j": -0.05,
        "params_m": -0.02,
        "cognitive_complexity": -0.14,
    }
    if weights:
        w.update(weights)
    score = sum(metrics[k] * v for k, v in w.items() if k in metrics)
    score += w["cognitive_complexity"] * cognitive_complexity
    return round(score, 6)
