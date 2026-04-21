# Paper-grade NAS protocol

## Goal
Turn the packaged OmniNAS Lab repository into a reproducible NAS research workflow with:
- benchmark adapters,
- persistent studies,
- ablations,
- hardware-aware analysis,
- evidence-dense reporting.

## Benchmarks
The packaged platform includes adapter contracts for:
1. NAS-Bench-201 style topology benchmarking,
2. NATS-Bench style topology/size benchmarking,
3. HW-NAS-Bench style device-aware cost analysis.

The included package ships preview fallbacks so the repo is runnable immediately. For paper claims, replace those fallbacks with real query backends.

## Required experiments
1. scalar-objective search
2. multi-objective search
3. seed stability
4. benchmark adapter comparison
5. hardware penalty ablation
6. dataset transfer comparison

## Outputs per experiment
- leaderboard.csv
- runs.json
- summary.json
- figure boards
- HTML report
- study storage (SQLite when Optuna is enabled)

## Publication guardrails
- Never claim state-of-the-art from the packaged preview artifacts.
- Use real benchmark backends and cite the exact benchmark version in the paper.
- Freeze random seeds and report them.
