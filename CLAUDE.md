# Interpretability: ARC's 432-parameter model

Make M_{16,10}, ARC's 2nd-argmax RNN, interpretable and explorable to a human: what each of its 16 neurons and 432 weights does, how the decision is made, and what changing a weight does, stated well enough to drive a visual explorer (neurons, links, descriptions, what-if). Jacob Hilton's question in `firefox_lTYxMKh8F8.png` is the origin.
Mechanistic means deduced from the weights and the circuit. Measurements validate an account; they are not the account. ARC's bar, an accuracy estimate whose MSE matches sampling's at equal compute on noise-perturbed weights, is one yardstick: `az/estimators/NAME.py` → `python -m az.bench NAME`.

Look for beauty in the weights, in the math. If the answer isn't beautiful in its own way then it's probably wrong.

## Read by task
- **Starting any research task:** `research/README.md`, the map. Each linked file opens with a summary; stop there unless you need the evidence.
- **What is known about the model:** `research/findings/`. **Estimator ideas, live and dead:** `research/angles/`.
- **Scoreboard and estimator numbers:** `benchmarks.md`, canonical.
- **Where code and data live:** `architecture.md`
- **Terms (p, q, M, S, suite, ops, mse/samp, core, route):** `research/notation.md`

## Invariants
- An account is mechanistic: deduced from the weights, not read off a probe. A claim about a neuron or weight names the quantity it computes and predicts what changing it does; the measurement then checks the prediction.
- An estimator is deterministic and deductive from the weights. No sampling inside one (`sampling.py` is the baseline only); running the model on chosen inputs is allowed to deduce exact facts about the region around them. Structure found on a base model (roles, routes, families) may be reused; an estimator never reads truth files or accuracies.
- Averaging the model's output over a point set is sampling whatever generated the points. An estimator's error must come from a presumption about the model's structure, not from the equidistribution of its inputs: if it would score the same on a model with different weights and the same accuracy profile, it is a baseline (`lattice.py`, `sline.py`), not an estimate.
- Ops are multiply-adds, counted by the estimator itself; transcendental and CDF costs live in `az/ops.py`. Sampling costs `SAMPLE_OPS` = 2880 per input, Hilton's convention.
- Suite: 6 base models × 32 draws of N(0, 0.002²) on every weight; truth is 2^24 float64 samples per model.
- W_hh is fragile (`research/findings/noise.md`). An estimator for the noisy suite must use W_hh exactly.

## Research records
- One fact, one home. Measured facts live in `research/findings/<topic>.md`, each linked to its raw output; estimator numbers live in `benchmarks.md`; everything else links to those.
- Every number comes from a committed experiment. `experiments/NAME.py` opens with its question and a `Finding:` line; run it as `python -m experiments.NAME > results/experiments/NAME.txt` and commit both.
- Research files open with `# Title`, a blank line, then a `>` summary of ≤ 5 lines whose first line (≤ 140 characters) is the index entry. Angles carry `**Status:** active|proposed|parked|dead`.
- Caps: 150 lines per doc, 80 for `research/README.md`. Past a cap, split by topic and link; never append a log. Docs state current state, not history.
- Data: `data/models.npz` and everything in `results/` are committed. Regenerable caches go in `data/cache/` (gitignored), with the command that rebuilds them stated where they are read.

## Gates
```bash
python -m az.check --fix                        # every change: doc lint and index rebuild, then estimator math vs brute force, about 10 s
python -m az.bench sampling --budgets 1e5,1e6   # harness: mse/samp ≈ 1
```

## Traps
`TRAPS.md`: read before re-deriving anything; append when a session earns one.

## Environment
- Windows 11, Git Bash. Python 3.14, torch 2.11 with CUDA (RTX 5080), numpy, scipy.
- Run from the repo root without `-I` (`az` and `experiments` are local packages). Use `-I` only for scripts that read `_ext/`, which holds untrusted downloads (gitignored; sources in `research/prior-work.md`).
