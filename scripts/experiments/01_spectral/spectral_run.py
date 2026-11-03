"""Compute and save the spectral embeddings with the closed-form solvers.

For every (dataset x spectral method) this computes two embeddings:
  * reference  -- the named library implementation,
  * rv         -- the closed-form RV solution with a linear output, from a single
                  eigendecomposition of the centred input kernel K_X (spectral
                  solvers of src/rv_kernels). Its axes follow the reference's
                  convention, set per method by SpectralMethod.axes:
                  ``eigenvalue_scaled`` (sqrt(lambda) scaling; PCA / MDS / Isomap /
                  KPCA / diffusion) or ``balanced`` (orthonormal Q Y; Laplacian
                  eigenmaps, LLE).

No gradient ascent and no initialization: the eigendecomposition gives the global
RV optimum.

The script saves the coordinates to results/01_spectral/coordinates/, together
with run_meta.csv, which records for each run the final RV, the alignment ceiling
RV_max(q) computed from the spectrum of K_X, and their ratio. With eigenvalue-
scaled axes, rv_final = rv_max, which the ratio column verifies. The indices are
computed from these coordinates by spectral_indices.py; ceiling_check.py checks
the gradient-ascent side; the scatter figures are built by the showcase scripts.
"""

# ruff: noqa: E402, I001  (imports follow the sys.path bootstrap)
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.benchmark_common import (  # noqa: E402
    Q,
    SEED,
    SPECTRAL_METHODS,
    exp_coord_path,
    exp_coords_dir,
    exp_meta_path,
    get_device,
    to_tensor,
)
from src.datasets import load_all  # noqa: E402
from src.rv_kernels import (  # noqa: E402
    default_weights,
    rv_ceiling,
    spectral_embed_linear,
    spectral_embed_orthonormal,
)

EXP = "01_spectral"
META_FIELDS = [
    "dataset",
    "method_key",
    "method",
    "axes",
    "rv_final",
    "rv_max",
    "rv_ratio",
]

# axis convention (SpectralMethod.axes) -> closed-form spectral solver
SOLVERS = {
    "eigenvalue_scaled": spectral_embed_linear,
    "balanced": spectral_embed_orthonormal,
}


def main() -> None:
    device = get_device()
    print(f"device: {device}\n")
    datasets = load_all(random_state=SEED)
    meta_rows: list[dict[str, object]] = []

    for ds in datasets.values():
        print("=" * 64)
        print(f"dataset = {ds.name}  (n={ds.n}, d={ds.X.shape[1]})")
        print("=" * 64)
        X_t = to_tensor(ds.X, device)
        w = default_weights(ds.n, device)

        for m in SPECTRAL_METHODS:
            t0 = time.time()
            Y_ref = np.asarray(m.reference(ds.X, ds), dtype=np.float32)
            np.save(exp_coord_path(EXP, ds.name, m.key, "reference"), Y_ref)

            K_in = m.input_kernel(X_t, ds, device, w)
            rv_max = rv_ceiling(K_in, q=Q)

            Y, rv = SOLVERS[m.axes](K_in, q=Q, weights=w, device=device)
            np.save(
                exp_coord_path(EXP, ds.name, m.key, "rv"),
                Y.cpu().numpy().astype(np.float32),
            )
            meta_rows.append(
                {
                    "dataset": ds.name,
                    "method_key": m.key,
                    "method": m.name,
                    "axes": m.axes,
                    "rv_final": rv,
                    "rv_max": rv_max,
                    "rv_ratio": rv / rv_max if rv_max > 0 else float("nan"),
                }
            )
            print(
                f"  {m.name:<22} axes={m.axes:<17} rv={rv:.4f}  "
                f"rv_max={rv_max:.4f}  ratio={rv / rv_max:.4f}  "
                f"({time.time() - t0:.1f}s)"
            )

    with exp_meta_path(EXP).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=META_FIELDS)
        writer.writeheader()
        writer.writerows(meta_rows)
    print(f"\nSaved coordinates + run_meta.csv → {exp_coords_dir(EXP)}")


if __name__ == "__main__":
    main()
