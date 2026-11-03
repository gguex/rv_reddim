"""neighbor_embedding_sweep_figures.py  --  heatmaps of the hollow-RV sweep
=========================================================================

Reads results/indices/neighbor_embedding_sweep/neighbor_embedding_sweep_tidy.csv
and builds, per (dataset x method), a panel of heatmaps over the joint
(neighbor hyperparameter x gamma) grid:
  * Procrustes (RV embedding vs reference; lower = closer),
  * kNN overlap (RV embedding vs reference; higher = closer),
  * trustworthiness of the RV embedding and of the reference (shared colour scale),
  * ARI of the RV embedding and of the reference (labelled datasets; shared scale).

The reference does not depend on gamma, so its heatmaps show constant rows.
Figures go to results/figures/neighbor_embedding_sweep/.

Run from the repository root: uv run python -m showcase.neighbor_embedding_sweep_figures
"""

from __future__ import annotations

import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.benchmark_common import RESULTS_DIR, indices_dir

FAMILY = "neighbor_embedding_sweep"


def load_rows() -> list[dict[str, str]]:
    path = indices_dir(FAMILY) / "neighbor_embedding_sweep_tidy.csv"
    with path.open() as f:
        return list(csv.DictReader(f))


def fig_dir():
    d = RESULTS_DIR / "figures" / FAMILY
    d.mkdir(parents=True, exist_ok=True)
    return d


def heatmap(ax, M, hp_vals, gam_vals, hp_name, title, lower_better, vlim):
    cmap = "viridis_r" if lower_better else "viridis"
    vmin, vmax = vlim
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(gam_vals)))
    ax.set_xticklabels([f"{x:g}" for x in gam_vals])
    ax.set_yticks(range(len(hp_vals)))
    ax.set_yticklabels([f"{x:g}" for x in hp_vals])
    ax.set_xlabel("gamma (softening)")
    ax.set_ylabel(hp_name)
    for i in range(len(hp_vals)):
        for j in range(len(gam_vals)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center",
                        color="w", fontsize=7)
    ax.set_title(title, fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def build(dataset: str, mkey: str, method: str, hp_name: str, rows: list[dict]) -> None:
    hp_vals = sorted({int(r["hp_value"]) for r in rows})
    gam_vals = sorted({float(r["gamma"]) for r in rows if r["variant"] == "rv"})
    hi, li = {h: i for i, h in enumerate(hp_vals)}, {l: j for j, l in enumerate(gam_vals)}

    # rv_mats[index][hp,gamma]  and  ref[index][hp]  (ref is gamma-independent)
    rv_mats = defaultdict(lambda: np.full((len(hp_vals), len(gam_vals)), np.nan))
    ref = defaultdict(lambda: np.full((len(hp_vals), len(gam_vals)), np.nan))
    for r in rows:
        hp, idx, val = int(r["hp_value"]), r["index_name"], float(r["value"])
        if r["variant"] == "rv":
            rv_mats[idx][hi[hp], li[float(r["gamma"])]] = val
        else:  # reference: broadcast across all gamma columns
            ref[idx][hi[hp], :] = val

    has_ari = "ari" in rv_mats and not np.isnan(rv_mats["ari"]).all()

    def lim(*mats):
        vals = np.concatenate([m[~np.isnan(m)] for m in mats]) if mats else np.array([0.0])
        return (float(vals.min()), float(vals.max())) if vals.size else (0.0, 1.0)

    # panel list: (matrix, title, lower_better, vlim)
    t_lim = lim(rv_mats["trustworthiness"], ref["trustworthiness"])
    panels = [
        (rv_mats["procrustes"], "Procrustes (RV vs reference) — lower = closer", True,
         lim(rv_mats["procrustes"])),
        (rv_mats["knn_overlap"], "kNN overlap (RV vs reference) — higher = closer",
         False, lim(rv_mats["knn_overlap"])),
        (rv_mats["trustworthiness"], "trustworthiness — RV embedding", False, t_lim),
        (ref["trustworthiness"], "trustworthiness — reference", False, t_lim),
    ]
    if has_ari:
        a_lim = lim(rv_mats["ari"], ref["ari"])
        panels += [
            (rv_mats["ari"], "ARI — RV embedding", False, a_lim),
            (ref["ari"], "ARI — reference", False, a_lim),
        ]

    ncol = 2
    nrow = (len(panels) + 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 4.4 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, (M, title, lb, vl) in zip(axes, panels):
        heatmap(ax, M, hp_vals, gam_vals, hp_name, title, lb, vl)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"{dataset} — {method} kernels: hollow-RV sweep ({hp_name} × gamma)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = fig_dir() / f"heatmap_{dataset}_{mkey}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out.name}")


def main() -> None:
    rows = load_rows()
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    meta: dict[tuple[str, str], tuple[str, str]] = {}
    for r in rows:
        key = (r["dataset"], r["method_key"])
        groups[key].append(r)
        meta[key] = (r["method"], r["hp_name"])
    for (dataset, mkey), grp in groups.items():
        method, hp_name = meta[(dataset, mkey)]
        build(dataset, mkey, method, hp_name, grp)


if __name__ == "__main__":
    main()
