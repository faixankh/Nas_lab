# Reproducibility and Claims

This repo separates:
- software validation
- benchmark-backed analysis
- publication-grade claims

Preview artifacts are allowed for:
- CI smoke tests
- dashboard rendering
- GitHub visualization
- API wiring validation

Preview artifacts are **not** allowed for:
- claiming leaderboard-level benchmark performance
- comparative statements against prior NAS methods
- hardware-aware efficiency claims

Every adapter emits:
- source
- fidelity
- backend_ready
- backend_status

That metadata is the repository's claim gate.
