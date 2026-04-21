from __future__ import annotations
from typing import Dict

def layer_mutual_information(arch: Dict) -> float:
    depth = float(arch.get("depth", 8))
    width = float(arch.get("width", 32))
    stem = float(arch.get("stem", 16))
    resolution = float(arch.get("resolution", 160))
    return round(0.018 * depth * width / max(stem, 1.0) + 0.0009 * resolution, 6)
