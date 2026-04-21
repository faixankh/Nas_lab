
from __future__ import annotations
from typing import Dict
from math import log
from omninas_lab.models.search_space import Architecture

OP_BONUS = {
    "skip": -0.02,
    "conv3x3": 0.05,
    "conv5x5": 0.06,
    "sepconv3x3": 0.07,
    "avgpool": 0.00,
}


def evaluate_architecture(arch: Architecture) -> Dict[str, float]:
    depth, width, expansion = arch.depth, arch.width, arch.expansion
    resolution = arch.resolution
    complexity = depth * width * expansion
    params_m = 0.14 + complexity / 175.0 + arch.stem / 180.0 + 0.25 * arch.attention
    latency_ms = 2.5 + complexity / 22.0 + (resolution - 128) / 9.0 + (0.9 if arch.op2 == "conv5x5" else 0.0)
    energy_j = 0.18 + latency_ms * 0.085 + params_m * 0.07
    score = 0.69
    score += 0.02 * log(depth)
    score += 0.0014 * width
    score += 0.016 * min(expansion, 4)
    score += OP_BONUS[arch.op1] + OP_BONUS[arch.op2] + OP_BONUS[arch.op3]
    score += 0.012 * arch.attention
    score += 0.0009 * (resolution - 128)
    if arch.op1 == arch.op2 == arch.op3 == "skip":
        score -= 0.12
    if arch.resolution >= 224 and arch.width < 32:
        score -= 0.03
    if arch.attention and arch.width >= 48:
        score += 0.01
    robust_acc = score - 0.07 - max(0.0, (latency_ms - 18.0)) * 0.0014
    proxy_score = score - 0.007 * latency_ms - 0.012 * energy_j
    return {
        "val_accuracy": round(min(score, 0.915), 4),
        "robust_accuracy": round(max(0.55, min(robust_acc, 0.86)), 4),
        "latency_ms": round(latency_ms, 3),
        "energy_j": round(energy_j, 3),
        "params_m": round(params_m, 3),
        "proxy_score": round(proxy_score, 4),
    }
