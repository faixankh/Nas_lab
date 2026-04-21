from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class SurrogatePrediction:
    val_accuracy: float
    robust_accuracy: float
    energy_mj: float
    latency_ms: float
    calibration_error: float


def predict_metrics(arch: Dict, zero_cost_score: float) -> SurrogatePrediction:
    depth = arch.get('depth', 8)
    width = arch.get('width', 32)
    params_m = arch.get('params_m', 1.0)
    latency_ms = arch.get('latency_ms', 10.0)
    op_bonus = 0.4 if 'mbconv' in ''.join(arch.get('ops', [])) else 0.0
    val_accuracy = 79.5 + 0.55 * depth + 0.08 * width + 0.06 * zero_cost_score - 0.65 * params_m + op_bonus
    robust_accuracy = val_accuracy - (2.8 + 0.07 * latency_ms)
    energy_mj = 9.0 + 1.6 * params_m + 0.42 * latency_ms + 0.02 * width
    calibration_error = max(0.5, 4.8 - 0.03 * zero_cost_score + 0.08 * params_m)
    return SurrogatePrediction(
        val_accuracy=round(val_accuracy, 3),
        robust_accuracy=round(robust_accuracy, 3),
        energy_mj=round(energy_mj, 3),
        latency_ms=round(latency_ms, 3),
        calibration_error=round(calibration_error, 3),
    )
