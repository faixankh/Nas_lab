
# OmniNAS Lab System Design

## Core thesis
OmniNAS Lab is designed as a simulation-first neural architecture search platform rather than a single benchmark script.

## Research modules
1. Search-space compiler
2. Multi-objective optimizer
3. Surrogate and benchmark adapters
4. Hardware-aware scoring
5. Robustness-aware ranking
6. Experiment registry and artifact generator

## Planned backends
- Surrogate toy backend (included)
- NAS-Bench-201 adapter
- NATS-Bench adapter
- HW-NAS-Bench cost lookup
- Optional NNI/Optuna orchestration layer
