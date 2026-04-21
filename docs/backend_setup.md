# Backend Setup

## NAS-Bench-201
Expected asset: `NAS-Bench-201-v1_1-096897.pth`
Environment variable: `OMNINAS_NB201_PATH`

## NATS-Bench
Expected asset: topology or size benchmark package from the official NATS-Bench release.
Environment variable: `OMNINAS_NATS_PATH`

## HW-NAS-Bench
Expected asset: `HW-NAS-Bench-v1_0.pickle`
Environment variable: `OMNINAS_HWNAS_PATH`

## Storage
For persistent Optuna studies, use SQLite:
`sqlite:///results/optuna_studies/benchmark_true.db`
