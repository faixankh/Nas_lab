# Benchmark adapters

## Why adapters
Paper-grade NAS platforms need a stable internal schema even when they target different benchmark ecosystems. This repository uses a thin adapter layer so search code stays unchanged while the benchmark backend changes.

## Implemented adapters
- `SurrogateAdapter`
- `NASBench201Adapter`
- `NATSBenchAdapter`
- `HWNASBenchAdapter`

## Real-backend replacement plan
Each adapter currently exposes the exact method contract that a real query backend should fulfill:
- input: `Architecture`
- output: normalized metrics dictionary
- metadata: benchmark source + fidelity

This lets the repository stay runnable now while remaining easy to upgrade later.
