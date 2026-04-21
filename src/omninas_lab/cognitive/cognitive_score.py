from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict
from .entropy import activation_entropy
from .gradient_flow import gradient_variance
from .redundancy import path_redundancy
from .information_flow import layer_mutual_information

@dataclass(frozen=True)
class CognitiveProfile:
    activation_entropy: float
    gradient_variance: float
    path_redundancy: float
    layer_mutual_information: float
    cognitive_complexity: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

def compute_cognitive_profile(arch: Dict) -> CognitiveProfile:
    ent = activation_entropy(arch)
    grad = gradient_variance(arch)
    red = path_redundancy(arch)
    mi = layer_mutual_information(arch)
    score = 0.26 * ent + 0.29 * grad + 0.27 * red + 0.18 * mi
    return CognitiveProfile(
        activation_entropy=ent,
        gradient_variance=grad,
        path_redundancy=red,
        layer_mutual_information=mi,
        cognitive_complexity=round(score, 6),
    )
