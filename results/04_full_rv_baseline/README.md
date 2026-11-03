# Full-RV baseline on MNIST

This experiment provides the common starting state of the regularization study
of Section 7.5. It embeds a balanced sample of 2,000 MNIST digits with the
softened t-SNE affinity as input kernel (perplexity 30, gamma 0.5) and a
Student-t output, and it runs 500 Adam steps of full RV and of hollow RV from
the same PCA initialization. A library t-SNE embedding of the same sample serves
as reference.

The regularization experiment in
[`../06_regularization/mnist_hollow_regularization/`](../06_regularization/mnist_hollow_regularization/)
starts from the saved full-RV coordinates and reuses the t-SNE reference without
modification.

Along both optimizations, the script records how the energy of the output
kernel splits between its off-diagonal part and its diagonal. With uniform
weights, the diagonal energy equals the degree energy `sum_i r_i^2` (Section 6.1
of the paper). The spreads observed here belong to this numerical setup; they do
not show that hollow RV reproduces t-SNE.

![Full-RV and hollow-RV baselines](baseline_figure.png)

## Files

- `coordinates/`: `full_rv.npy`, `hollow_rv.npy`, `tsne.npy` and `labels.npy`;
- `indices/baseline_trajectory.csv`: the energy split along both optimizations;
- `indices/baseline_final.csv`: the final comparison of the three embeddings;
- `baseline_figure.pdf` and `.png`: the figure above.

## Reproduction

```bash
uv run python scripts/experiments/04_full_rv_baseline/baseline_run.py
uv run python scripts/experiments/04_full_rv_baseline/baseline_figure.py
```
