from __future__ import annotations

from dataclasses import dataclass
from math import log1p
from statistics import mean
from typing import Dict, List


@dataclass(frozen=True)
class ProxyScores:
    synflow: float
    jacob_cov: float
    grad_norm: float
    fisher: float
    score: float


def _edge_factor(arch: Dict) -> float:
    return sum(1 for op in arch.get('ops', []) if op not in {'skip_connect', 'none'}) / max(1, len(arch.get('ops', [])))


def compute_zero_cost_proxies(arch: Dict) -> ProxyScores:
    depth = arch.get('depth', 8)
    width = arch.get('width', 32)
    params_m = arch.get('params_m', 1.0)
    latency_ms = arch.get('latency_ms', 10.0)
    edge_factor = _edge_factor(arch)
    op_complexity = mean([len(op) for op in arch.get('ops', ['conv3x3'])])

    synflow = 0.35 * depth + 0.18 * width + 4.1 * edge_factor - 1.7 * log1p(params_m)
    jacob_cov = 0.22 * width + 3.8 * edge_factor + 0.05 * op_complexity - 0.12 * latency_ms
    grad_norm = 0.28 * depth + 0.14 * width + 2.4 * edge_factor - 0.55 * params_m
    fisher = 0.19 * depth + 0.11 * width + 2.0 * edge_factor - 0.08 * latency_ms
    score = 0.34 * synflow + 0.26 * jacob_cov + 0.22 * grad_norm + 0.18 * fisher
    return ProxyScores(synflow=synflow, jacob_cov=jacob_cov, grad_norm=grad_norm, fisher=fisher, score=score)


def rank_candidates(candidates: List[Dict]) -> List[Dict]:
    ranked = []
    for arch in candidates:
        proxies = compute_zero_cost_proxies(arch)
        item = dict(arch)
        item['zero_cost'] = proxies.__dict__
        ranked.append(item)
    ranked.sort(key=lambda x: x['zero_cost']['score'], reverse=True)
    return ranked
