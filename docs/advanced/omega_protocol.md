# Omega Protocol

## Stage A — backend setup
- configure benchmark asset paths
- verify backend readiness using `scripts/setup_benchmark_backends.py`

## Stage B — benchmark-true study
- run `scripts/run_benchmark_true_study.py`
- inspect `results/benchmark_true_study/reproducibility_manifest.json`

## Stage C — omega study
- generate one-shot candidate pool
- compute zero-cost proxies
- score candidates with calibrated surrogate predictions
- apply successive halving rungs
- export leaderboard and summary

## Stage D — reporting
- render PNG boards
- render HTML report
- update README figures if new runs replace the packaged defaults

## Claim rule
Only results that record real backend readiness in the output manifest should be described as benchmark-backed.
