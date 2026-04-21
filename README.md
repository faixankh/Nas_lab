# OmniNAS Lab — CA-NAS Omega Benchmark-Backed Execution Edition

CA-NAS Omega is a **postdoc-style NAS research platform** built around Project 6 in the uploaded elite blueprint. This edition upgrades the earlier paper-facing package into a **benchmark-backed execution edition**: the repository now cleanly separates preview-mode workflow validation from real benchmark-backed claims and gives a direct path to regenerate every headline result from official benchmark assets. Project 6 in the blueprint explicitly centers a Neural Architecture Search system built from scratch around PyTorch and Optuna. fileciteturn2file0

![CA-NAS hero](assets/figures/canas_omega/ca_nas_hero_board.png)

## What is new in this edition
- explicit **claim-boundary governance**
- real-backend execution manifests
- objective decomposition board
- benchmark-backed execution board
- backend readiness matrix
- architecture-lineage board
- benchmark execution HTML report
- environment template for official benchmark assets
- campaign YAML for repeated seeded studies

## Front-page evidence boards
![Execution board](assets/figures/canas_omega/benchmark_backed_execution_board.png)
![Claim boundary](assets/figures/canas_omega/claim_boundary_research_board.png)

## Research contribution
CA-NAS Omega introduces a **cognitive complexity penalty** on top of accuracy/latency/energy-aware NAS. The score is decomposed into:
- activation entropy
- gradient variance
- path redundancy
- mutual-information proxy

## Current preview snapshot
- preview candidate count: **84**
- preview best architecture: **supernet_path_019**
- preview CA-NAS objective: **128.493434**
- preview bootstrap mean improvement: **5.795315**
- planned real-backend campaign trials: **15**

## Repository map
- `src/omninas_lab/cognitive/` — cognitive objective components
- `src/omninas_lab/paper/` — statistics, effect sizes, behavior analysis
- `src/omninas_lab/benchmarks/` — benchmark adapters and query backends
- `results/benchmark_backed_execution/` — execution manifests and run matrix
- `docs/canas/benchmark_backed_execution_plan.md` — real-claim execution protocol
- `reports/ca_nas_benchmark_backed_report.html` — GitHub-facing execution report

## Real benchmark execution path
1. configure benchmark asset paths from `configs/backend_env.example`
2. install official APIs and create an Optuna RDB study
3. run `scripts/bootstrap_real_backends.py`
4. run the real campaign entrypoint and disable preview fallback
5. regenerate all README boards from benchmark-backed runs only

## Claim boundary
This package is **very strong in methodology, visuals, and execution scaffolding**, but it still defaults to **preview/surrogate mode** until official benchmark assets are attached. The repository now makes that boundary impossible to miss so the project reads like serious research rather than inflated marketing.
