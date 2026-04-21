from __future__ import annotations
from typing import Dict
from math import log

def activation_entropy(arch: Dict) -> float:
    ops = arch.get("ops") or [arch.get("op1","conv3x3"), arch.get("op2","conv3x3"), arch.get("op3","avgpool")]
    counts = {}
    for op in ops:
        counts[op] = counts.get(op, 0) + 1
    total = float(len(ops))
    entropy = 0.0
    for v in counts.values():
        p = v / total
        entropy -= p * log(p + 1e-12, 2)
    depth = float(arch.get("depth", 8))
    return round(entropy * (1.0 + 0.03 * depth), 6)
