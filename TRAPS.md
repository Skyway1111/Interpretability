# Traps

- **Neuron indices differ across models.** The core {2, 4, 7, 6, 1, 8} is the example model's; the zoo seeds are permuted. Pinned by `experiments/core_ablation.py`, which runs the example only.
- **Canonical rescaling hides magnitudes.** After rescaling to |W_hi| = 1, a 0.2 recurrent weight from a satellite still carries a large signal, because satellites run at O(10–30). Cutting those "small" weights drops accuracy from 95% to 51% (`research/findings/circuit.md`).
- **`python -I` cannot import `az`.** Use `-I` only for scripts that read `_ext/`.
- **Gaussian moment matching collapses on this model.** Don't expect a better ReLU-moment formula to rescue ADF: the representation is the problem (`research/angles/adf.md`).
- **GPU least squares on collinear features returns garbage, not an error.** With (p, q) fixed, M and S are copies of input columns; adding both gave R² below a nested model and NaN. Keep feature sets non-collinear.
