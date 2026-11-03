"""neighbor_embedding_sweep_scatter.py  --  embedding montages of the hollow-RV sweep
==================================================================================

Per (dataset x method), a montage of the saved embeddings: rows = the neighbor
hyperparameter (perplexity or n_neighbors), columns = the softening gamma, plus a
final column for the library reference. Every RV panel is Procrustes-aligned to
its row's reference, so orientation and scale are comparable across the grid and
against the reference column. Points are coloured by the dataset's labels or
manifold parameter.

Reads results/coordinates/neighbor_embedding_sweep/*.npy; writes
results/figures/neighbor_embedding_sweep/montage_{dataset}_{method}.png.

Run from the repository root: uv run python -m showcase.neighbor_embedding_sweep_scatter
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import indices as ix
from src.benchmark_common import RESULTS_DIR, SEED, coord_path
from src.datasets import Dataset, load_all
from showcase.neighbor_embedding_sweep_run import (
    FAMILY,
    GAMMAS,
    METHODS,
    ref_key,
    rv_key,
)


def fig_dir():
    d = RESULTS_DIR / "figures" / FAMILY
    d.mkdir(parents=True, exist_ok=True)
    return d


def panel(ax, ds: Dataset, Y: np.ndarray) -> None:
    ax.scatter(Y[:, 0], Y[:, 1], c=ds.color, cmap=ds.cmap, s=4, alpha=0.8, linewidths=0)
    ax.set_xticks([])
    ax.set_yticks([])


def montage(ds: Dataset, name: str, mkey: str, hp_name: str, hp_vals: list) -> None:
    ncol = len(GAMMAS) + 1  # gamma columns + reference
    nrow = len(hp_vals)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.3 * nrow))
    axes = np.atleast_2d(axes)

    for i, hp in enumerate(hp_vals):
        ref = np.load(coord_path(FAMILY, ds.name, ref_key(mkey, hp), "reference"))
        ref_std = None
        for j, gam in enumerate(GAMMAS):
            y_rv = np.load(coord_path(FAMILY, ds.name, rv_key(mkey, hp, gam), "rv"))
            ref_std, rv_al, d = ix.align_procrustes(ref, y_rv)
            panel(axes[i, j], ds, rv_al)
            axes[i, j].set_title(f"Δ={d:.3f}", fontsize=8)
            if i == 0:
                axes[i, j].set_title(f"γ={gam:g}\nΔ={d:.3f}", fontsize=8)
        panel(axes[i, ncol - 1], ds, ref_std)
        if i == 0:
            axes[i, ncol - 1].set_title("reference", fontsize=9)
        axes[i, 0].set_ylabel(f"{hp_name}={hp}", fontsize=9)

    fig.suptitle(
        f"{ds.name} — {name} kernels: hollow-RV embeddings ({hp_name} × γ), "
        f"Procrustes-aligned to the library reference (Δ = disparity)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out = fig_dir() / f"montage_{ds.name}_{mkey}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out.name}")


def main() -> None:
    datasets = load_all(random_state=SEED)
    for ds in datasets.values():
        for name, mkey, hp_name, hp_vals, *_ in METHODS:
            montage(ds, name, mkey, hp_name, hp_vals)


if __name__ == "__main__":
    main()
