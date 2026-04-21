# CA-NAS Omega Research Contribution

CA-NAS Omega upgrades the OmniNAS Lab stack from a benchmark-facing NAS platform into a hypothesis-driven research system.
The central claim is that **cognitive complexity regularization** can improve search behavior by penalizing architectures that are accurate but unnecessarily redundant, unstable, or information-inefficient.

## Core hypothesis
Search guided by accuracy, robustness, latency, and energy alone can drift toward architectures that are locally strong but globally brittle. CA-NAS Omega introduces a cognitive complexity term built from:
- activation entropy
- gradient variance
- path redundancy
- layer mutual information

## Expected effect
The objective favors architectures that are not only performant, but also structurally efficient and behaviorally stable under proxy evaluation.

## Repository contribution
- cognitive complexity module
- CA-NAS scalar objective
- search behavior clustering
- bootstrap and signed-rank style validation
- paper-facing figures and report assets
