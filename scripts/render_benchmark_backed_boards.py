from __future__ import annotations
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=220)
    plt.close(fig)

def main() -> None:
    root = Path("results/benchmark_backed_execution")
    fig_root = Path("assets/figures/canas_omega")
    readiness = pd.read_csv(root / "backend_execution_readiness.csv")
    decomp = pd.read_csv(root / "objective_decomposition.csv")
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.barh(readiness["backend"], readiness["backend_ready"].astype(int))
    ax.set_xlabel("ready (1=yes)")
    ax.set_title("Backend execution readiness")
    save(fig, fig_root / "backend_readiness_matrix.png")
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.barh(decomp["component"], decomp["weight"])
    ax.set_xlabel("objective weight")
    ax.set_title("CA-NAS Omega objective decomposition")
    save(fig, fig_root / "objective_decomposition_board.png")

if __name__ == "__main__":
    main()
