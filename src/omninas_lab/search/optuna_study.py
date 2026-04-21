from __future__ import annotations
from typing import Dict, List, Optional
import json
from pathlib import Path

try:
    import optuna
except Exception:
    optuna = None

from omninas_lab.models.search_space import default_search_space, architecture_from_config
from omninas_lab.benchmarks.adapters import build_adapter
from omninas_lab.search.objectives import scalar_objective

def sample_architecture_from_trial(trial, space: Dict[str, List]) -> dict:
    config = {}
    for key, values in space.items():
        config[key] = trial.suggest_categorical(key, values)
    return config

def run_optuna_preview(
    study_name: str,
    storage: str,
    trials: int = 50,
    benchmark: str = "nasbench201",
    dataset: str = "cifar10",
    target_device: str = "edge_gpu",
) -> dict:
    if optuna is None:
        raise RuntimeError("Optuna is not installed. Install optuna to run persistent studies.")
    space = default_search_space()
    adapter = build_adapter(benchmark, target_device=target_device)

    def objective(trial):
        config = sample_architecture_from_trial(trial, space)
        arch = architecture_from_config(config)
        result = adapter.evaluate(arch, dataset=dataset)
        value = scalar_objective(result.metrics)
        trial.set_user_attr("signature", arch.signature)
        trial.set_user_attr("metrics", result.metrics)
        trial.set_user_attr("adapter_meta", result.metadata)
        return value

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
    )
    study.optimize(objective, n_trials=trials)

    best = study.best_trial
    return {
        "study_name": study.study_name,
        "n_trials": len(study.trials),
        "best_value": best.value,
        "best_signature": best.user_attrs.get("signature"),
        "best_metrics": best.user_attrs.get("metrics", {}),
    }
