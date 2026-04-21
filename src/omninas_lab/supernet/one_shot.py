from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class EdgeChoice:
    edge: str
    candidates: List[str]


@dataclass
class SupernetSpec:
    stages: int
    edges: List[EdgeChoice]
    width_candidates: List[int]
    depth_candidates: List[int]


DEFAULT_SUPERNET = SupernetSpec(
    stages=4,
    edges=[
        EdgeChoice(edge='e0', candidates=['conv3x3', 'conv1x1', 'skip_connect', 'mbconv3x3']),
        EdgeChoice(edge='e1', candidates=['conv3x3', 'dilated5x5', 'skip_connect', 'mbconv5x5']),
        EdgeChoice(edge='e2', candidates=['conv1x1', 'avg_pool3x3', 'skip_connect', 'attention3x3']),
        EdgeChoice(edge='e3', candidates=['conv3x3', 'mbconv3x3', 'none', 'attention5x5']),
    ],
    width_candidates=[24, 32, 40, 48, 64],
    depth_candidates=[8, 10, 12, 14],
)


def sample_path(index: int) -> Dict:
    width = DEFAULT_SUPERNET.width_candidates[index % len(DEFAULT_SUPERNET.width_candidates)]
    depth = DEFAULT_SUPERNET.depth_candidates[index % len(DEFAULT_SUPERNET.depth_candidates)]
    ops = [edge.candidates[(index + i) % len(edge.candidates)] for i, edge in enumerate(DEFAULT_SUPERNET.edges)]
    params_m = round(0.55 + 0.08 * depth + 0.012 * width + 0.09 * sum(1 for op in ops if 'mbconv' in op or 'attention' in op), 3)
    latency_ms = round(5.2 + 0.32 * depth + 0.07 * width + 0.45 * sum(1 for op in ops if 'attention' in op), 3)
    return {
        'arch_id': f'supernet_path_{index:03d}',
        'depth': depth,
        'width': width,
        'ops': ops,
        'params_m': params_m,
        'latency_ms': latency_ms,
        'path_source': 'one_shot_supernet',
    }
