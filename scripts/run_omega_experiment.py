from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from omninas_lab.experiments.orchestrator import run_omega_experiment

if __name__ == '__main__':
    out = ROOT / 'results' / 'omega_study'
    result = run_omega_experiment(str(out))
    print(f"Generated omega study with {len(result['history'])} history rows and {len(result['leaderboard'])} leaderboard rows at {out}")
