# Benchmark-True Protocol

A result counts as benchmark-backed only when:
1. the benchmark API import succeeds,
2. the benchmark data file exists,
3. the adapter metadata records `backend_ready=true`,
4. the run manifest records `source` as a real API source rather than `fallback_preview`.

Recommended order:
1. Run `python scripts/setup_benchmark_backends.py`
2. Export benchmark paths
3. Run `python scripts/run_benchmark_true_study.py`
4. Inspect `results/benchmark_true_study/reproducibility_manifest.json`
5. Use only leaderboard rows with `backend_ready=true` for benchmark comparisons

## Minimum claim checklist
- include benchmark name and dataset
- include whether result is preview / tabular / hardware
- include Optuna storage URI if persistent study used
- include exact benchmark file version
