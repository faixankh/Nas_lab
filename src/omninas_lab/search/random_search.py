
from __future__ import annotations
import random
from typing import List, Dict
from omninas_lab.models.search_space import default_search_space, architecture_from_config
from omninas_lab.benchmarks.surrogate import evaluate_architecture


def sample_config(rng: random.Random, space: dict) -> dict:
    return {k: rng.choice(v) for k, v in space.items()}


def run_random_search(trials: int = 64, seed: int = 7) -> List[Dict]:
    rng = random.Random(seed)
    space = default_search_space()
    runs = []
    for trial in range(trials):
        config = sample_config(rng, space)
        arch = architecture_from_config(config)
        metrics = evaluate_architecture(arch)
        objective = metrics["val_accuracy"] - 0.0025 * metrics["latency_ms"] - 0.006 * metrics["params_m"]
        runs.append({
            "trial": trial,
            "architecture": arch.to_dict(),
            "signature": arch.signature,
            "objective": round(objective, 4),
            **metrics,
        })
    return sorted(runs, key=lambda x: x["objective"], reverse=True)
