# Traps

- **Neuron indices differ across models.** The core {2, 4, 7, 6, 1, 8} is the example model's; the zoo seeds are permuted. Pinned by `experiments/core_ablation.py`, which runs the example only.
- **Canonical rescaling hides magnitudes.** After rescaling to |W_hi| = 1, a 0.2 recurrent weight from a satellite still carries a large signal, because satellites run at O(10–30). Cutting those "small" weights drops accuracy from 95% to 51% (`research/findings/circuit.md`).
- **`python -I` cannot import `az`.** Use `-I` only for scripts that read `_ext/`.
- **Gaussian moment matching collapses on this model.** Don't expect a better ReLU-moment formula to rescue ADF: the representation is the problem (`research/angles/adf.md`).
- **CUDA reductions are nondeterministic.** Identical weights and data can diverge in training, so weight-splice or retraining comparisons must fix determinism first (`../Learn2Fly/results/records/provenance.py`, `deterministic`).
- **GPU memory past 16 GB spills silently into system RAM.** No out-of-memory error, just a slowdown. Size batched jobs (e.g. Jacobians at N = 2^22 use 5 GB) below the card.
- **The Bash tool cuts commands near 7,700 characters.** Put long scripts in files, not heredocs.
- **`python -I` drops `PYTHONUTF8`.** Redirected output with σ or ≈ can fail under cp1252; use `python -I -X utf8`.
- **GPU least squares on collinear features returns garbage, not an error.** With (p, q) fixed, M and S are copies of input columns; adding both gave R² below a nested model and NaN. Keep feature sets non-collinear.
