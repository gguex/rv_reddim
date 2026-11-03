"""spectral_figures.py  --  figures from saved spectral coordinates
=================================================================

Builds, from results/01_spectral/coordinates/*.npy, per (dataset x method) two
Procrustes-aligned scatters in separate files (rv, reference) for side-by-side
placement. Both panels share the same Procrustes frame, so the closed-form RV
embedding and the library reference are directly comparable. Writes
results/figures/spectral/fig_{dataset}_{method}_{rv,reference}.png.

Run from the repository root: uv run python -m showcase.spectral_figures
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import indices as ix
from src.benchmark_common import (
    RESULTS_DIR,
    SEED,
    SPECTRAL_METHODS,
    exp_coord_path,
)
from src.datasets import Dataset, load_all

EXP = "01_spectral"
OUT_DIR = RESULTS_DIR / "figures" / "spectral"


def scatter(
    ds: Dataset, method_key: str, variant: str, Y: np.ndarray, title: str
) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(
        Y[:, 0], Y[:, 1], c=ds.color, cmap=ds.cmap, s=10, alpha=0.85, linewidths=0
    )
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT_DIR / f"fig_{ds.name}_{method_key}_{variant}.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    datasets = load_all(random_state=SEED)

    for ds in datasets.values():
        for m in SPECTRAL_METHODS:
            ref = np.load(exp_coord_path(EXP, ds.name, m.key, "reference"))
            y_rv = np.load(exp_coord_path(EXP, ds.name, m.key, "rv"))
            d = ix.procrustes_disparity(y_rv, ref)
            ref_std, rv_aligned, _ = ix.align_procrustes(ref, y_rv)
            scatter(
                ds,
                m.key,
                "rv",
                rv_aligned,
                f"{ds.name} — {m.name} (RV embedding)\nProcrustes={d:.4f}",
            )
            scatter(
                ds, m.key, "reference", ref_std, f"{ds.name} — {m.name} (reference)"
            )
        print(f"  {ds.name}: scatters written")


if __name__ == "__main__":
    main()
