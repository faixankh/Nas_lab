
from __future__ import annotations
import argparse
from pathlib import Path
from omninas_lab.search.random_search import run_random_search
from omninas_lab.analysis.reporting import write_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--trials', type=int, default=96)
    parser.add_argument('--seed', type=int, default=13)
    parser.add_argument('--out', type=str, default='results/sample_study')
    args = parser.parse_args()
    runs = run_random_search(trials=args.trials, seed=args.seed)
    write_results(runs, args.out)
    best = runs[0]
    print('Best architecture:', best['signature'])
    print('Objective:', best['objective'])
    print('Accuracy:', best['val_accuracy'])
    print('Latency (ms):', best['latency_ms'])

if __name__ == '__main__':
    main()
