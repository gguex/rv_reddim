# Results

This directory holds the coordinates, indices and figures produced by the
scripts. The [repository README](../README.md) presents the project and its
theoretical scope.

## Map to the paper

| Paper | Directory | Contents |
|---|---|---|
| Sec. 7.2, Table 2 | [`01_spectral/`](01_spectral/) | spectral coordinates, recovery indices and checks of the alignment ceiling |
| Sec. 7.3, Table 3 | [`02_manifold_dim/`](02_manifold_dim/) | numerical ranks of the maps from coordinates to kernels |
| Sec. 7.4, Table 4 | [`03_forces/`](03_forces/) | force identities and the Procrustes comparison with library t-SNE and UMAP |
| Sec. 7.5 | [`04_full_rv_baseline/`](04_full_rv_baseline/) | the full-RV MNIST embedding used as common starting state, with its t-SNE reference |
| Sec. 7.5, Figure 2 | [`06_regularization/`](06_regularization/) | neutral-component regularization: the MNIST comparison of the paper, the controlled study and the numerical checks |
| Sec. 7.6, Figure 3 | [`05_supervised_interpolation/`](05_supervised_interpolation/) | coordinates, train/test metrics and figures of the supervised interpolation |
| Figure 1 | [`07_geometry/`](07_geometry/) | schematic geometry of the reachable kernels |

The figure of Section 7.5 is
[`06_regularization/mnist_hollow_regularization/mnist_hollow_regularization.pdf`](06_regularization/mnist_hollow_regularization/mnist_hollow_regularization.pdf).
The other subdirectories of `06_regularization/` contain the supplementary
controlled study cited in the paper, numerical checks and exploratory sweeps;
their README files say which is which.

## Showcase

- [`figures/spectral_gallery.png`](figures/spectral_gallery.png) and
  [`figures/spectral/`](figures/spectral/) show the spectral embeddings of
  `01_spectral/` next to their library references.
- [`coordinates/`](coordinates/), [`indices/`](indices/) and
  [`figures/neighbor_embedding_sweep/`](figures/neighbor_embedding_sweep/) hold a
  supplementary sweep, outside the paper. It pairs the input affinities of
  t-SNE and UMAP with their output similarities under hollow RV, over the
  neighbor hyperparameter and the softening exponent gamma, and compares the
  results with the library methods.

## Labels in the CSV files

- `rv` marks an embedding obtained by RV alignment, and `reference` the library
  implementation it is compared with.
- In `03_forces/`, `hollow_rv_student_t` pairs the adaptive-Gaussian input
  affinity with a Student-t output, `hollow_rv_umap` pairs the fuzzy input
  affinity with the rational UMAP profile, and `library_tsne` and
  `library_umap` are scikit-learn t-SNE and umap-learn UMAP.
- In `01_spectral/coordinates/run_meta.csv`, `axes` is `eigenvalue_scaled`
  (each axis scaled by the square root of its eigenvalue) or `balanced`
  (orthonormal axes, the convention of LLE and Laplacian eigenmaps).

These labels identify configurations. An RV embedding built from the kernels of
t-SNE or UMAP aligns kernels; it does not optimize the t-SNE or UMAP objective.

Some folders were renamed for the final version of the paper: `04_tether`
became `04_full_rv_baseline`, `05_supervised_dial` became
`05_supervised_interpolation`, and `approximations_finetune` became
`neighbor_embedding_sweep`. The `config.json` files written by earlier runs keep
the paths and file hashes of the time.

## Shared protocol

- random seed: `0`;
- output dimension: `q = 2`;
- neighborhood size: `15` where applicable;
- t-SNE perplexity and adaptive-Gaussian perplexity: `30`;
- softening exponent of the neighbor affinities: `gamma = 0.5`;
- standard RV optimization: 500 Adam steps with learning rate `0.1`, from a
  shared PCA initialization;
- datasets: a balanced MNIST sample (`n = 2000`), the processed PBMC3k
  single-cell data (`n = 2638`) and a Swiss roll (`n = 2000`), depending on the
  experiment;
- uniform observation weights.

Each experiment records its departures from these defaults in its script or in
its local metadata. The regularization experiments also save JSON configuration
files and full trajectories.

## Complete reproduction sequence

Run the commands from the repository root after `uv sync`:

```bash
uv run python scripts/experiments/01_spectral/spectral_run.py
uv run python scripts/experiments/01_spectral/spectral_indices.py
uv run python scripts/experiments/01_spectral/ceiling_check.py
uv run python scripts/experiments/02_manifold_dim/manifold_dim_run.py
uv run python scripts/experiments/03_forces/forces_check.py
uv run python scripts/experiments/03_forces/cross_procrustes_run.py
uv run python scripts/experiments/04_full_rv_baseline/baseline_run.py
uv run python scripts/experiments/04_full_rv_baseline/baseline_figure.py
uv run python scripts/experiments/05_supervised_interpolation/supervised_interpolation_run.py
uv run python scripts/experiments/05_supervised_interpolation/supervised_interpolation_indices.py
uv run python scripts/experiments/05_supervised_interpolation/supervised_interpolation_figure.py
uv run python scripts/experiments/05_supervised_interpolation/interpolation_scatter_figure.py
uv run python scripts/exploratory/verify_kernel_regularization.py
uv run python scripts/exploratory/verify_regularized_solver.py
uv run python scripts/experiments/06_regularization/regularization_run.py
uv run python scripts/experiments/06_regularization/mnist_hollow_regularization.py
uv run python scripts/figures/kernel_geometry_overview.py
```

The showcase is rebuilt with:

```bash
uv run python -m showcase.readme_gallery
uv run python -m showcase.spectral_figures
uv run python -m showcase.neighbor_embedding_sweep_run      # long: full sweep
uv run python -m showcase.neighbor_embedding_sweep_figures
uv run python -m showcase.neighbor_embedding_sweep_scatter
```

The single-cell data are loaded through scanpy, which may download them on a
first run. The committed outputs allow the figures and reported indices to be
inspected without rerunning the expensive embeddings.

## Reproducibility

The committed outputs are those reported in the paper. A full rerun on November
3, 2026 reproduced the spectral, rank and force checks, the RV optimizations of
the full-RV baseline and every number of Figure 2, up to floating-point noise,
as well as every adjusted Rand index of Figure 3. Two kinds of results vary from
run to run:

- the library t-SNE and UMAP embeddings, which depend on library versions and
  hardware. In the rerun, the disparity between library t-SNE and library UMAP
  on MNIST (Table 4) moved from 0.152 to 0.071, while the other entries of the
  table moved by at most 0.01;
- the held-out trustworthiness at `beta = 1` on single-cell data, where classes
  collapse to points and neighbor ranks are tied: reruns gave 0.81 to 0.82,
  against 0.822 in the paper.

Neither changes the conclusions drawn from these experiments.
