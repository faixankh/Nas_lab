
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import List

OPS = ["skip", "conv3x3", "conv5x5", "sepconv3x3", "avgpool"]

@dataclass(frozen=True)
class Architecture:
    depth: int
    width: int
    expansion: int
    stem: int
    op1: str
    op2: str
    op3: str
    attention: int
    resolution: int

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def signature(self) -> str:
        return f"d{self.depth}_w{self.width}_e{self.expansion}_s{self.stem}_{self.op1}-{self.op2}-{self.op3}_a{self.attention}_r{self.resolution}"


def default_search_space() -> dict:
    return {
        "depth": [6, 8, 10, 12],
        "width": [24, 32, 40, 48, 64],
        "expansion": [1, 2, 4, 6],
        "stem": [16, 24, 32],
        "op1": OPS,
        "op2": OPS,
        "op3": OPS,
        "attention": [0, 1],
        "resolution": [128, 160, 192, 224],
    }


def architecture_from_config(config: dict) -> Architecture:
    return Architecture(**config)
