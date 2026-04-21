
from __future__ import annotations
from omninas_lab.models.search_space import Architecture

NB201_OP_MAP = {
    "skip": "skip_connect",
    "conv3x3": "nor_conv_3x3",
    "conv5x5": "nor_conv_1x1",
    "sepconv3x3": "avg_pool_3x3",
    "avgpool": "avg_pool_3x3",
}

def encode_for_nasbench201(arch: Architecture) -> str:
    ops = [arch.op1, arch.op2, arch.op3, arch.op1, arch.op2, arch.op3]
    mapped = [NB201_OP_MAP[o] for o in ops]
    return f"|{mapped[0]}~0|+|{mapped[1]}~0|{mapped[2]}~1|+|{mapped[3]}~0|{mapped[4]}~1|{mapped[5]}~2|"

def encode_for_natsbench_size(arch: Architecture) -> str:
    return f"{arch.stem}:{arch.width}:{arch.width}:{arch.expansion * 8}:{arch.resolution}"

def encode_for_hwnasbench(arch: Architecture) -> str:
    # Reuse NAS-Bench-201-style key because HW-NAS-Bench supports nasbench201 search space.
    return encode_for_nasbench201(arch)
