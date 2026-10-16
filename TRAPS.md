# Traps

- **Neuron indices differ across models.** "Core = neurons 2, 4, 7, 6, 1, 8" holds for `example` only; the zoo seeds are permuted. Pinned by `scratch/core.py`, whose seed rows are meaningless for that reason.
- **Canonical rescaling hides magnitudes.** After rescaling neurons to |W_hi| = 1, a 0.2 recurrent weight from a satellite still carries a large signal, because satellites run at O(10–30). Cutting those "small" weights drops accuracy from 95% to 51% (`scratch/core.py`).
- **`python -I` cannot import `az`.** Use `-I` only for scripts that read `_ext/`, and `PYTHONPATH=.` for scratch scripts.
- **Gaussian moment matching collapses here.** ADF's conditional means are off by up to 2× and its sds are inflated, and the error compounds over 10 steps (`scratch/adf_diag.py`). Don't expect a better ReLU-moment formula to fix it: the representation is the problem.
