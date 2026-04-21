from __future__ import annotations
from typing import Dict

def path_redundancy(arch: Dict) -> float:
    ops = arch.get("ops") or [arch.get("op1","conv3x3"), arch.get("op2","conv3x3"), arch.get("op3","avgpool")]
    duplicates = len(ops) - len(set(ops))
    skip_count = sum(1 for op in ops if "skip" in op)
    width = float(arch.get("width", 32))
    return round(0.7 * duplicates + 0.55 * skip_count + 0.003 * width, 6)
