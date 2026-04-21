from __future__ import annotations
from typing import List, Dict

def cluster_search_trajectory(rows: List[Dict]) -> List[Dict]:
    clustered = []
    for row in rows:
        complexity = row.get("cognitive_complexity", 0.0)
        acc = row.get("pred_val_accuracy", row.get("val_accuracy", 0.0))
        if complexity < 1.95 and acc >= 0.84:
            cluster = "efficient_frontier"
        elif complexity >= 2.25 and acc >= 0.84:
            cluster = "over-complex_high_perf"
        elif complexity < 1.95:
            cluster = "underfit_fast"
        else:
            cluster = "unstable_dense"
        item = dict(row)
        item['behavior_cluster'] = cluster
        clustered.append(item)
    return clustered
