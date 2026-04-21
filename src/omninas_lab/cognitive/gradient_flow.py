from __future__ import annotations
from typing import Dict

def gradient_variance(arch: Dict) -> float:
    depth = float(arch.get("depth", 8))
    width = float(arch.get("width", 32))
    attn = float(arch.get("attention", 0))
    expansion = float(arch.get("expansion", 2))
    latency = float(arch.get("latency_ms", 10.0))
    variance = 0.12 * depth + 0.015 * width + 0.16 * expansion + 0.22 * attn + 0.025 * latency
    return round(variance, 6)
