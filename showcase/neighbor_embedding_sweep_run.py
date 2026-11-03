"""neighbor_embedding_sweep_run.py  --  hollow-RV sweep with neighbor-embedding kernels
=====================================================================================

Supplementary showcase, not part of the paper's experiments. With the hollow RV
objective (both kernel diagonals zeroed), it pairs the input affinities of t-SNE
and UMAP with their output similarities, and sweeps for every dataset the joint
grid of

  * t-SNE input affinity + Student-t output : perplexity  x gamma
  * UMAP input affinity  + UMAP profile     : n_neighbors x gamma

where gamma is the softening exponent of the input affinity. The neighbor
hyperparameter (perplexity or n_neighbors) is shared by the RV input kernel and
the library reference (scikit-learn t-SNE or umap-learn UMAP). gamma acts on the
RV side only, so each reference is computed once per neighbor value.

The RV embeddings align kernels; they do not optimize the t-SNE or UMAP
objectives. For every grid point the script records Procrustes, kNN overlap,
trustworthiness and ARI (the last two for both the RV embedding and the
reference). No optimum is selected; the full sweep is written for inspection:

  results/coordinates/neighbor_embedding_sweep/  all embeddings (rv + reference)
  results/indices/neighbor_embedding_sweep/      tidy CSV + one wide table per
                                                 (dataset, method)

Figures are built from these by neighbor_embedding_sweep_figures.py and
neighbor_embedding_sweep_scatter.py.

Run from the repository root: uv run python -m showcase.neighbor_embedding_sweep_run
"""

from __future__ import annotations

import csv
import time

import numpy as np
import umap
from sklearn.manifold import TSNE

from src import indices as ix
from src.benchmark_common import (
    SEED,
    TRUST_K,
    Q,
    coord_path,
    coords_dir,
    get_device,
    indices_dir,
    pca_init,
    pca_init_sklearn,
    rv_embed,
    to_tensor,
)
from src.datasets import Dataset, load_all
from src.rv_kernels import (
    default_weights,
    fuzzy_topological_base,
    gaussian_affinity_base,
    soften_and_center,
)

FAMILY = "neighbor_embedding_sweep"

# ── Sweep grids ───────────────────────────────────────────────────────────────
PERPLEXITIES = [5, 15, 30, 50, 100]
N_NEIGHBORS = [5, 15, 30, 50, 100]
GAMMAS = [0.25, 0.5, 0.75, 1.0]  # input-affinity softening exponent

TIDY_FIELDS = [
    "dataset",
    "method",
    "method_key",
    "hp_name",
    "hp_value",
    "gamma",
    "variant",
    "index_name",
    "value",
]


def tsne_ref(X: np.ndarray, init: np.ndarray, perplexity: int) -> np.ndarray:
    return TSNE(
        n_components=Q, perplexity=perplexity, init=init, random_state=SEED
    ).fit_transform(X)


def umap_ref(X: np.ndarray, init: np.ndarray, n_neighbors: int) -> np.ndarray:
    return np.asarray(
        umap.UMAP(
            n_neighbors=n_neighbors, n_components=Q, init=init, random_state=SEED
        ).fit_transform(X)
    )


# method spec: (name, key, hp_name, hp_values, base_fn, out_kernel, out_param, ref_fn)
METHODS = [
    (
        "t-SNE",
        "tsne",
        "perplexity",
        PERPLEXITIES,
        gaussian_affinity_base,
        "student_t",
        1.0,
        tsne_ref,
    ),
    (
        "UMAP",
        "umap",
        "n_neighbors",
        N_NEIGHBORS,
        fuzzy_topological_base,
        "umap",
        None,
        umap_ref,
    ),
]


def rv_key(mkey: str, hp: int, gam: float) -> str:
    return f"{mkey}_hp{hp}_g{gam:.2f}"


def ref_key(mkey: str, hp: int) -> str:
    return f"{mkey}_hp{hp}"


def main() -> None:
    device = get_device()
    print(f"device: {device}\n")
    datasets = load_all(random_state=SEED)
    rows: list[dict[str, object]] = []

    for ds in datasets.values():
        print("=" * 70)
        print(f"dataset = {ds.name}  (n={ds.n}, d={ds.X.shape[1]})")
        print("=" * 70)
        X_t = to_tensor(ds.X, device)
        w = default_weights(ds.n, device)
        init_rv = pca_init(ds.X)
        init_ref = pca_init_sklearn(ds.X)

        for name, mkey, hp_name, hp_vals, base_fn, out_k, out_p, ref_fn in METHODS:
            for hp in hp_vals:
                t0 = time.time()
                base = base_fn(X_t, hp)  # raw affinity, computed once per hp

                # reference (shared neighbour hp; independent of gamma)
                ref = np.asarray(ref_fn(ds.X, init_ref, hp), dtype=np.float32)
                np.save(
                    coord_path(FAMILY, ds.name, ref_key(mkey, hp), "reference"), ref
                )
                _add_quality(rows, ds, name, mkey, hp_name, hp, "", "reference", ref)

                for gam in GAMMAS:
                    K_in = soften_and_center(base, gam, w, device)
                    y_rv, rv = rv_embed(
                        K_in, init_rv, device, out_k, out_p, weights=w, hollow=True
                    )
                    y_rv = y_rv.astype(np.float32)
                    np.save(
                        coord_path(FAMILY, ds.name, rv_key(mkey, hp, gam), "rv"),
                        y_rv,
                    )
                    _add(
                        rows,
                        ds,
                        name,
                        mkey,
                        hp_name,
                        hp,
                        gam,
                        "rv",
                        "procrustes",
                        ix.procrustes_disparity(y_rv, ref),
                    )
                    _add(
                        rows,
                        ds,
                        name,
                        mkey,
                        hp_name,
                        hp,
                        gam,
                        "rv",
                        "knn_overlap",
                        ix.knn_overlap(y_rv, ref, k=TRUST_K),
                    )
                    _add(
                        rows,
                        ds,
                        name,
                        mkey,
                        hp_name,
                        hp,
                        gam,
                        "rv",
                        "rv_final",
                        rv,
                    )
                    _add_quality(
                        rows, ds, name, mkey, hp_name, hp, gam, "rv", y_rv
                    )
                print(
                    f"  {name:<6} {hp_name}={hp:<4}  swept {len(GAMMAS)} gammas  "
                    f"({time.time() - t0:.1f}s)"
                )

    out_dir = indices_dir(FAMILY)
    tidy = out_dir / "neighbor_embedding_sweep_tidy.csv"
    with tidy.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TIDY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote tidy → {tidy}")
    write_tables(rows, out_dir)
    print(f"Saved coordinates → {coords_dir(FAMILY)}")


def _add(rows, ds, method, mkey, hp_name, hp, gam, variant, index_name, value) -> None:
    rows.append(
        {
            "dataset": ds.name,
            "method": method,
            "method_key": mkey,
            "hp_name": hp_name,
            "hp_value": hp,
            "gamma": gam,
            "variant": variant,
            "index_name": index_name,
            "value": value,
        }
    )


def _add_quality(rows, ds: Dataset, method, mkey, hp_name, hp, gam, variant, Y) -> None:
    _add(
        rows,
        ds,
        method,
        mkey,
        hp_name,
        hp,
        gam,
        variant,
        "trustworthiness",
        ix.trustworthiness(ds.X, Y, k=TRUST_K),
    )
    if ds.has_labels:
        _add(
            rows,
            ds,
            method,
            mkey,
            hp_name,
            hp,
            gam,
            variant,
            "ari",
            ix.ari(Y, ds.labels),
        )


# wide table per (dataset, method): one row per (hp, gamma), RV indices +
# the (gamma-independent) reference quality broadcast alongside.
TABLE_COLUMNS = [
    "hp_value",
    "gamma",
    "rv_final",
    "procrustes",
    "knn_overlap",
    "trustworthiness_rv",
    "ari_rv",
    "trustworthiness_ref",
    "ari_ref",
]
DEC = 4


def write_tables(rows: list[dict[str, object]], out_dir) -> None:
    rv_cells: dict[tuple, dict[str, object]] = {}
    ref: dict[tuple, dict[str, object]] = {}
    keys: dict[tuple[str, str], set] = {}
    for r in rows:
        dm = (str(r["dataset"]), str(r["method_key"]))
        keys.setdefault(dm, set())
        if r["variant"] == "rv":
            cell = rv_cells.setdefault((*dm, r["hp_value"], r["gamma"]), {})
            cell[str(r["index_name"])] = r["value"]
            keys[dm].add((r["hp_value"], r["gamma"]))
        else:  # reference: keyed by hp only
            ref.setdefault((*dm, r["hp_value"]), {})[str(r["index_name"])] = r["value"]

    def fmt(v) -> object:
        return round(float(v), DEC) if v not in ("", None) else ""

    for (dataset, method), hp_gams in keys.items():
        path = out_dir / f"table_{dataset}_{method}.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(TABLE_COLUMNS)
            for hp, gam in sorted(hp_gams, key=lambda t: (t[0], t[1])):
                c = rv_cells.get((dataset, method, hp, gam), {})
                rq = ref.get((dataset, method, hp), {})
                writer.writerow(
                    [
                        hp,
                        gam,
                        fmt(c.get("rv_final", "")),
                        fmt(c.get("procrustes", "")),
                        fmt(c.get("knn_overlap", "")),
                        fmt(c.get("trustworthiness", "")),
                        fmt(c.get("ari", "")),
                        fmt(rq.get("trustworthiness", "")),
                        fmt(rq.get("ari", "")),
                    ]
                )
        print(f"Wrote table → {path}")


if __name__ == "__main__":
    main()
