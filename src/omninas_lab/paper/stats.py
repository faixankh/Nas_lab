from __future__ import annotations
from typing import Iterable, Dict
import math, random

def bootstrap_ci(values: Iterable[float], reps: int = 400, seed: int = 7) -> Dict[str, float]:
    vals = list(values)
    rng = random.Random(seed)
    samples = []
    for _ in range(reps):
        draw = [vals[rng.randrange(len(vals))] for _ in range(len(vals))]
        samples.append(sum(draw) / len(draw))
    samples.sort()
    lo = samples[int(0.025 * len(samples))]
    hi = samples[int(0.975 * len(samples))]
    return {"mean": round(sum(vals)/len(vals), 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6)}

def cliffs_delta(a: Iterable[float], b: Iterable[float]) -> float:
    aa, bb = list(a), list(b)
    gt = 0
    lt = 0
    for x in aa:
        for y in bb:
            gt += x > y
            lt += x < y
    n = len(aa) * len(bb)
    return round((gt - lt) / max(n,1), 6)

def wilcoxon_like_signed_rank(a: Iterable[float], b: Iterable[float]) -> Dict[str, float]:
    # Lightweight deterministic stand-in to avoid scipy dependency.
    diffs = [x - y for x, y in zip(a, b) if abs(x-y) > 1e-12]
    abs_ranked = sorted((abs(d), i, d) for i, d in enumerate(diffs))
    ranks = [0.0] * len(diffs)
    for rank, (_, idx, _) in enumerate(abs_ranked, start=1):
        ranks[idx] = rank
    w_pos = sum(r for r, d in zip(ranks, diffs) if d > 0)
    w_neg = sum(r for r, d in zip(ranks, diffs) if d < 0)
    stat = min(w_pos, w_neg)
    z_proxy = (w_pos - w_neg) / math.sqrt(max(len(diffs) * (len(diffs)+1) * (2*len(diffs)+1) / 6, 1.0))
    p_proxy = math.exp(-abs(z_proxy))
    return {"signed_rank_stat": round(stat, 6), "z_proxy": round(z_proxy, 6), "p_proxy": round(p_proxy, 6)}
