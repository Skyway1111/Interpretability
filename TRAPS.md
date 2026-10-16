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
- **A design picked on the bench suite scores better there than it will elsewhere.** Every deterministic point set is a draw from a spread of scores (`results/experiments/lattice_shifts.txt`): settle designs on the held-out suite of `experiments/lattice_validation.py` (noise seeds 5000 + i), then score the bench suite once.
- **The bench truth resolves errors down to about 8.5e-5 only.** It is 2^24 inputs per model; near 1e10 ops an estimator's RMSE meets it. Use the 2^30-input truth of `experiments/sline_convergence.py` to measure below that.
- **`experiments.common` turns autograd off on import.** Wrap gradient code in `th.enable_grad()`.
- **Check the gate's exit status, not its piped output.** `python -m az.check --fix | head` always exits 0, so a doc failure can slip into a commit.
- **Importing an experiment runs it.** Experiments are scripts with their body at module level; to reuse one's functions (`merge_ladder` reuses `error_cells`), guard the body with `if __name__ == "__main__":` first.
- **In-sample R² on a fine key is inflated by about (cells − 1) / draws, and split-half R² collapses below ~10 draws per cell.** `tent_law`'s 0.49–0.58 for m_T on the largest lower input (112 cells, 1,024 draws) is 0.42–0.57 split-half; a key with 1,000 cells needs 2^15 draws per configuration (`experiments/lower_ladder.py`). Build composite keys by multiplication, never by integer division of a wider key.
- **Along the 2nd max's line the error set is not only the two end wedges.** Lines correct at both ends and wrong between hold 1.5–3% of the error mass, a bias of 3×10^-3 for any method that tracks inward from the ends and stops (`results/experiments/tent_law.txt`).
- **A zero estimate scores relative MSE 1 per model.** Where sampling expects under one hit, its analytic relative MSE exceeds 1, so a constant zero looks better than sampling. Compare ops to 10% relative RMSE across the budgets (`az.rare`), never one budget's ratio.
- **Background runs are capped at 18 minutes.** Rare-event truths build in cached 16-model batches: rerun `az.rare.truth(which, batches=k)` until it returns an array. A bench batch takes about five minutes.
