from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

from omninas_lab.search.multi_fidelity import run_successive_halving
from omninas_lab.supernet.one_shot import sample_path


def generate_candidates(n: int = 64) -> List[Dict]:
    return [sample_path(i) for i in range(n)]


def run_omega_experiment(output_dir: str) -> Dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    candidates = generate_candidates(64)
    history = run_successive_halving(candidates)
    leaderboard = sorted(history, key=lambda x: x['composite_score'], reverse=True)[:12]

    with (out / 'omega_history.json').open('w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    with (out / 'omega_summary.json').open('w', encoding='utf-8') as f:
        json.dump({
            'candidate_count': len(candidates),
            'history_rows': len(history),
            'best_arch': leaderboard[0]['arch_id'],
            'best_composite_score': leaderboard[0]['composite_score'],
            'best_pred_val_accuracy': leaderboard[0]['pred_val_accuracy'],
            'best_pred_robust_accuracy': leaderboard[0]['pred_robust_accuracy'],
            'best_pred_latency_ms': leaderboard[0]['pred_latency_ms'],
            'best_pred_energy_mj': leaderboard[0]['pred_energy_mj'],
            'mode': 'preview_surrogate_but_protocol_heavy',
        }, f, indent=2)

    with (out / 'omega_leaderboard.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(leaderboard[0].keys()))
        writer.writeheader()
        writer.writerows(leaderboard)

    return {'history': history, 'leaderboard': leaderboard}
