from __future__ import annotations
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from omninas_lab.experiments.canas_omega import run_canas_omega_study

if __name__ == '__main__':
    out = ROOT / 'results' / 'canas_omega'
    result = run_canas_omega_study(str(out))
    print(f"Generated CA-NAS Omega study with {len(result['runs'])} runs at {out}")
