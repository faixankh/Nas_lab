# CA-NAS Omega — Benchmark-Backed Execution Plan

This document defines the **real-claim execution path** for CA-NAS Omega.

## Goal
Regenerate every headline result and front-page board from **official benchmark-backed runs**, not bundled preview surrogates.

## Required benchmark assets
1. NAS-Bench-201 API file and Python API
2. NATS-Bench topology/size API assets
3. HW-NAS-Bench hardware table / query backend
4. Optuna RDB storage for resumable multi-seed studies

## Mandatory execution contract
A run is considered **benchmark-backed** only if all conditions below are met:
- `OMNINAS_BACKEND_MODE=real`
- `OMNINAS_ENABLE_PREVIEW_FALLBACK=0`
- manifest records `backend_ready=true`
- benchmark path environment variables resolve correctly
- repeated seeded studies complete without fallback substitution

## Deliverables for publication-facing claims
- real-run manifests
- backend provenance per trial
- study DB export
- HTML report
- regenerated README figures
- manuscript tables copied from real-run CSV outputs
