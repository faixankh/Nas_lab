# OmniNAS Lab

OmniNAS Lab is a neural architecture search repository focused on complexity-aware model design. The project explores how accuracy, latency, energy cost, and internal representation complexity can be treated together during search instead of being reported as separate after-the-fact metrics.

The repository is written as an experiment framework rather than a single script. It includes objective components, benchmark adapters, run manifests, figure assets, and reporting utilities so that every result can be traced back to a configuration and execution mode.

![CA-NAS overview](assets/figures/canas_omega/ca_nas_hero_board.png)

## Research focus

The central idea is a complexity-aware NAS objective. In addition to the usual performance and deployment terms, the search score includes diagnostic penalties derived from the candidate model's behavior:

- activation entropy
- gradient variance
- path redundancy
- mutual-information proxy
- latency and energy-aware deployment cost

This makes the repository useful for studying not only which architecture performs best, but also why some candidates are easier to optimize, deploy, or interpret.

## What is included

- search-space definitions and candidate lineage tracking
- complexity-aware scoring modules
- Optuna-compatible study configuration
- benchmark adapter layer for official benchmark assets
- preview backend for smoke testing without restricted assets
- run manifests and campaign YAML files
- HTML and image-based experiment reports
- reproducibility notes that separate preview outputs from benchmark-backed claims

## Evidence boards

The figures below are included to make the repository easy to review. They are useful for understanding the workflow, but they should be read together with the execution manifests and claim boundary notes.

![Execution board](assets/figures/canas_omega/benchmark_backed_execution_board.png)
![Claim boundary](assets/figures/canas_omega/claim_boundary_research_board.png)

## Current preview snapshot

The default repository state can run in preview mode, which is intended for validating the search pipeline and report generation before official benchmark assets are attached.

- preview candidate count: **84**
- preview best architecture: **supernet_path_019**
- preview objective score: **128.493434**
- preview bootstrap mean improvement: **5.795315**
- planned benchmark campaign trials: **15**

These values are not presented as final benchmark results. They are included so reviewers can inspect the shape of the experiment outputs immediately after cloning the repository.

## Repository map

```text
src/omninas_lab/cognitive/     complexity objective components
src/omninas_lab/paper/         statistics, effect sizes, and analysis utilities
src/omninas_lab/benchmarks/    benchmark adapters and query backends
configs/                       backend and campaign configuration
results/                       generated manifests and summaries
reports/                       HTML experiment reports
docs/                          protocol and implementation notes
```

## Running the project

```bash
pip install -r requirements.txt
python scripts/bootstrap_real_backends.py
```

For preview-mode inspection, use the included campaign configuration and generated report assets. For benchmark-backed claims, configure the official benchmark assets first and regenerate the reports from those runs.

## Result policy

The repository intentionally keeps a strict line between three types of outputs:

1. **Preview outputs** — generated with local/surrogate data to test the workflow.
2. **Benchmark-backed outputs** — generated from official benchmark assets and execution manifests.
3. **Paper-facing claims** — only valid after the benchmark-backed run has been completed and archived.

This avoids inflated claims and makes the project easier to defend in an interview, research discussion, or GitHub review.