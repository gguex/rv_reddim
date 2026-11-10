# The Kernel Inner Product Space: Dimensionality Reduction as Kernel Alignment

Code, saved results and figure scripts for the paper

> Guillaume Guex. *The Kernel Inner Product Space: Dimensionality Reduction as
> Kernel Alignment.* Transactions on Machine Learning Research, 2026.
> [OpenReview](https://openreview.net/forum?id=UxUdmXFV0Z)

PCA, kernel PCA, Isomap, LLE, Laplacian eigenmaps, diffusion maps, t-SNE, UMAP:
dimensionality reduction offers many methods, and they fall into two families
with their own objectives and solvers. The paper studies both through their
kernels, matrices of pairwise similarities that, once centered, live in a single
vector space. The data are represented by a fixed input kernel and an embedding
by an output kernel computed from its coordinates. Their agreement is scored by
the RV coefficient, a cosine between kernels. A method is then a choice of input
kernel and output similarity, and since kernels can also be combined linearly,
this view opens up a wide range of methods, all of which maximize one criterion
in one space.

![Six spectral methods as six input kernels aligned with one linear output](results/figures/spectral_gallery.png)

*Every panel is the same closed-form computation, the best RV alignment of an
input kernel with a linear output, applied to a different input kernel. PCA,
kernel PCA, Isomap and diffusion maps use eigenvalue-scaled axes and attain the
alignment ceiling. LLE and Laplacian eigenmaps use balanced axes: they recover
the same leading eigenspace without generally attaining it.*

## The idea in one minute

Write $K_X$ for the centered input kernel and $K_Y$ for the output kernel of a
$q$-dimensional embedding $Y$. Their agreement is the RV coefficient, the cosine
of their angle in the space of centered kernels:

$$
\mathrm{RV}(K_X,K_Y)=\frac{\mathrm{Tr}(K_X K_Y)}{\sqrt{\mathrm{Tr}(K_X^2)\,\mathrm{Tr}(K_Y^2)}}.
$$

Dimensionality reduction becomes the search for the best alignment between
$K_X$ and the output kernels that a $q$-dimensional embedding can reach, its
*reachable set*. Which kernels are reachable depends on the output similarity,
and this choice shapes everything else.

- **Linear output: a cone.** When $K_Y$ is the centered matrix of dot products
  of the coordinates, the reachable kernels are the centered PSD kernels of rank
  at most $q$, a cone that is generally not convex. The best alignment is the
  classical spectral truncation, in closed form, and it gives an exact
  *alignment ceiling* $\mathrm{RV}_{\max}(q)$ on what a linear embedding can
  capture. Spectral methods correspond to different input kernels aligned with
  this same cone.
- **Non-linear outputs: local sheets.** For output similarities based on dot
  products or distances, small changes around a suitable embedding reach a
  smooth manifold of kernels, a *local sheet*. Its dimension is
  $nq-\binom{q+1}{2}$ for distances and $nq-\binom{q}{2}$ for dot products. The
  gradient of RV is then a sum of pairwise terms, which are forces along
  $y_i-y_j$ for distance similarities.
- **A relative of t-SNE's attraction.** With the Student-t similarity of t-SNE,
  the force from the numerator of RV pulls a pair together or pushes it apart
  according to the sign of its centered input affinity, with one more power of
  the output affinity than t-SNE's attraction. The objectives still differ: RV
  alignment does not reproduce t-SNE or UMAP.
- **Diagonal, centering and scale.** Keeping or removing the kernel diagonal
  (full or *hollow* RV) amounts to comparing the off-diagonal entries under two
  metrics, and centering loses no information for similarities with a known
  fixed diagonal. RV ignores the scale of a kernel, so a quadratic penalty on
  the trace, the component along the *neutral kernel*, controls this scale. The
  penalty keeps the spectral solution up to scale, but it does not by itself
  bound the embedding.
- **Supervision by mixing kernels.** Mixing the input kernel with a kernel of
  class centroids gives the *class-target mixture*. Moving the input and output
  kernels together with a single dial $\beta$ gives a *supervised
  interpolation*, from neighbor affinities to classes.

## A zoo of methods

Each input kernel can be paired with each output similarity, and the same
functions solve every pair: in closed form for a linear output, by gradient
ascent otherwise.

| Input kernel (`INPUT_KERNELS`) | Function | With a linear output |
|---|---|---|
| `linear` | `compute_linear_kernel_torch` | PCA |
| `rbf` | `compute_rbf_kernel_torch` | kernel PCA |
| `geodesic` | `compute_geodesic_kernel_torch` | Isomap |
| `lle` | `compute_lle_kernel_torch` | LLE, with balanced axes |
| `laplacian` | `compute_laplacian_kernel_torch` | Laplacian eigenmaps, with balanced axes |
| `diffusion` | `compute_diffusion_kernel_torch` | diffusion maps |
| `gaussian_affinity` | `compute_gaussian_affinity_kernel_torch` | (the input affinity of t-SNE) |
| `fuzzy_topological` | `compute_fuzzy_topological_kernel_torch` | (the input affinity of UMAP) |
| `class` | `compute_class_kernel_torch` | the class centroids |

| Output similarity (`OUTPUT_KERNELS`) | Function | Similarity of $y_i$ and $y_j$ |
|---|---|---|
| `linear` | `compute_linear_kernel_torch` | $y_i^\top y_j$, the linear output |
| `polynomial` | `compute_polynomial_kernel_torch` | $(y_i^\top y_j/q+c)^d$ |
| `gaussian` | `compute_gaussian_kernel_torch` | $\exp(-\lVert y_i-y_j\rVert^2/2\sigma^2)$ |
| `student_t` | `compute_student_t_kernel_torch` | $(1+\lVert y_i-y_j\rVert^2)^{-1}$, the output similarity of t-SNE before normalization |
| `umap` | `compute_umap_kernel_torch` | $(1+a\lVert y_i-y_j\rVert^{2b})^{-1}$, the rational profile of UMAP |

These two tables already give 45 pairs. Moreover, since centered kernels form a
vector space, mixtures fill the gaps between them, on either side. The paper
studies only a few of these combinations. The others are candidates, not
guarantees: which one suits a given dataset remains an empirical question.

## Gallery

**Geometry of the search** (Figure 1 of the paper). With a linear output, the
cosine is maximized in the direction of the nearest point of a generally
non-convex cone. With a non-linear output, small changes of the coordinates move
the kernel on a local sheet, and a coordinate-gradient step is not the
orthogonal projection of the gradient in kernel space.

![Geometry of reachable output kernels](results/07_geometry/kernel_geometry_overview.png)

**The kernels of t-SNE.** This supplementary sweep, outside the paper, pairs the
input affinity of t-SNE with a Student-t output under hollow RV, for five
perplexities and four softening exponents $\gamma$. Every panel is
Procrustes-aligned to library t-SNE, shown in the last column. These embeddings
align kernels; they do not optimize the t-SNE objective.

![Hollow-RV embeddings with the kernels of t-SNE on MNIST](results/figures/neighbor_embedding_sweep/montage_mnist_tsne.png)

**Scale control** (Figure 2). From one common full-RV embedding of 2,000 MNIST
digits, four matched branches optimize hollow RV, full RV with a trace penalty
at two strengths, and hollow RV with a strong penalty. The penalty moves the
normalized inertia $\rho$ toward its target, while the coordinates can keep
expanding: controlling the trace does not bound the coordinates.

![Neutral-component regularization on MNIST](results/06_regularization/mnist_hollow_regularization/mnist_hollow_regularization.png)

**Supervised interpolation** (Figure 3). A single dial $\beta$ moves the input
kernel from the affinity of t-SNE to the class kernel, and the output from
Student-t to linear. As $\beta$ grows, classes contract and separate:

![Supervised interpolation: training embeddings](results/05_supervised_interpolation/interpolation_scatter.png)

On held-out points, whose labels are never used, the adjusted Rand index rises
from 0.50 to 0.92 on single-cell data, and from 0.35 to a maximum of 0.54 on
MNIST, while trustworthiness decreases to different degrees. These results come
from one train/test split and a heuristic placement of the held-out points.
They expose a trade-off, not a generally optimal value of $\beta$.

![Supervised interpolation: ARI and trustworthiness](results/05_supervised_interpolation/supervised_interpolation_figure.png)

## Quickstart

The project requires Python 3.12 or newer and uses
[`uv`](https://docs.astral.sh/uv/) for its environment:

```bash
uv sync
```

Run the snippets from the repository root, in a REPL, a notebook or a script
placed there, so that `from src ...` resolves.

```python
from src.benchmark_common import get_device, pca_init
from src.datasets import load_mnist
from src.rv_kernels import (
    compute_class_kernel_torch,
    compute_geodesic_kernel_torch,
    compute_linear_kernel_torch,
    default_weights,
    gaussian_affinity_base,
    rv_ceiling,
    rv_dimred,
    soften_and_center,
    spectral_embed_linear,
)

device = get_device()                      # "cuda", "mps" or "cpu"
ds = load_mnist()                          # 2,000 digits, 784 pixels
X, labels = ds.X, ds.labels
w = default_weights(len(X), device)        # uniform observation weights
```

**1. Linear output, in closed form.** The best alignment with a linear output
takes one eigendecomposition. With the linear input kernel, it is PCA, and it
reaches the alignment ceiling:

```python
K_lin = compute_linear_kernel_torch(X, weights=w, device=device)
Y_pca, rv = spectral_embed_linear(K_lin, q=2, weights=w, device=device)
print(rv, rv_ceiling(K_lin, q=2))          # equal: the solution attains the ceiling
```

**2. Change the method by changing the input kernel.** The same call with the
geodesic kernel gives Isomap:

```python
K_geo = compute_geodesic_kernel_torch(X, param={"k": 15}, weights=w, device=device)
Y_isomap, rv = spectral_embed_linear(K_geo, q=2, weights=w, device=device)
```

**3. Non-linear output, by gradient ascent.** Pair the input affinity of t-SNE,
softened by the exponent $\gamma = 0.5$, with a Student-t output, and maximize
hollow RV:

```python
base = gaussian_affinity_base(X, perplexity=30)
K_ag = soften_and_center(base, 0.5, weights=w, device=device)
Y_t, rv = rv_dimred(
    K_ag, output_kernel="student_t", q=2,
    init=pca_init(X), device=device, hollow=True,
)
```

Here `hollow=True` removes both kernel diagonals before the cosine. It changes
the comparison metric; it does not turn the objective into t-SNE.

**4. Control the scale.** RV ignores the scale of $K_Y$, and a penalty on its
trace sets it. With the normalized-inertia target $\rho_0$ and the strength
$\eta$ of Section 6.3 of the paper:

```python
n = len(X)
T = 1 - 1 / n                              # 1 - sum_i f_i^2 for uniform weights
Y_reg, rv = rv_dimred(
    K_ag, output_kernel="student_t", q=2, init=pca_init(X), device=device,
    trace_target=0.99 * T,                 # rho_0 = 0.99
    trace_strength=1000 * (n - 1) / T**2,  # eta = 1000
)
```

**5. Mix kernels.** Centered kernels form a vector space, so a mixture of
kernels is a kernel too. The class-target mixture blends the data kernel with
the kernel of the class centroids, and it is solved in closed form:

```python
K_Z = compute_class_kernel_torch(
    X, param={"labels": labels, "base_kernel": K_lin}, weights=w, device=device
)
beta = 0.5
K_mix = (1 - beta) * K_lin + beta * K_Z
Y_mix, rv = spectral_embed_linear(K_mix, q=2, weights=w, device=device)
```

On the output side, `output_kernel` also accepts a function with the same
signature as the kernel functions. For instance,
`src.benchmark_common.supervised_output_kernel` mixes a Student-t and a linear
output for the supervised interpolation. Every function also accepts
non-uniform observation weights through `weights`.

## Reproducing the paper

The scripts write their coordinates, indices and figures under
[`results/`](results/README.md), in a folder named like the script folder. Seeds
are fixed, and the saved outputs allow every reported number to be inspected
without rerunning the embeddings.

| Paper | Content | Scripts | Results |
|---|---|---|---|
| Sec. 7.2, Table 2 | spectral recovery and alignment ceiling | [`01_spectral/`](scripts/experiments/01_spectral/) | [`results/01_spectral/`](results/01_spectral/) |
| Sec. 7.3, Table 3 | dimension of the local sheets | [`02_manifold_dim/`](scripts/experiments/02_manifold_dim/) | [`results/02_manifold_dim/`](results/02_manifold_dim/) |
| Sec. 7.4, Table 4 | force identities, comparison with library t-SNE and UMAP | [`03_forces/`](scripts/experiments/03_forces/) | [`results/03_forces/`](results/03_forces/) |
| Sec. 7.5, Figure 2 | neutral-component regularization, from the full-RV baseline | [`04_full_rv_baseline/`](scripts/experiments/04_full_rv_baseline/), then [`06_regularization/`](scripts/experiments/06_regularization/) | [`results/04_full_rv_baseline/`](results/04_full_rv_baseline/), [`results/06_regularization/`](results/06_regularization/) |
| Sec. 7.6, Figure 3 | supervised interpolation | [`05_supervised_interpolation/`](scripts/experiments/05_supervised_interpolation/) | [`results/05_supervised_interpolation/`](results/05_supervised_interpolation/) |
| Figure 1 | geometry of the search (schematic) | [`kernel_geometry_overview.py`](scripts/figures/kernel_geometry_overview.py) | [`results/07_geometry/`](results/07_geometry/) |

Each experiment script runs from the repository root, for instance:

```bash
uv run python scripts/experiments/01_spectral/spectral_run.py
```

The complete sequence is listed in [`results/README.md`](results/README.md),
which also says which results vary between reruns. The showcase scripts run as
modules, for instance `uv run python -m showcase.readme_gallery`.

The implementation stores dense $n \times n$ kernels. It needs $O(n^2)$ memory,
$O(n^2 q)$ time per gradient step and $O(n^3)$ time for the closed-form
solution, and the experiments use $n \le 2638$.

## Repository layout

```text
src/                    the library
  rv_kernels.py         input kernels, output similarities, RV and solvers
  benchmark_common.py   shared protocol, spectral-method registry and helpers
  datasets.py           MNIST, PBMC3k single-cell and Swiss-roll loaders
  indices.py            Procrustes, kNN overlap, trustworthiness and ARI
scripts/experiments/    one folder per case study of the paper
scripts/exploratory/    numerical checks of the trace penalty and of the solver
scripts/figures/        schematic figure of the paper
showcase/               gallery figures and the neighbor-embedding sweep
results/                saved coordinates, indices and figures
data/                   MNIST test images and processed PBMC3k data
archive/                earlier material, kept for the record, in older terms
```

## License

The code is released under the [MIT License](LICENSE). The datasets in `data/`
come from their original providers, MNIST and the PBMC3k data of 10x Genomics as
processed by scanpy, and remain under their own terms.

## How to cite

If you use this code or its results, please cite the paper:

```bibtex
@article{guex2026the,
  title={The Kernel Inner Product Space: Dimensionality Reduction as Kernel Alignment},
  author={Guillaume Guex},
  journal={Transactions on Machine Learning Research},
  issn={2835-8856},
  year={2026},
  url={https://openreview.net/forum?id=UxUdmXFV0Z},
  note={}
}
```
