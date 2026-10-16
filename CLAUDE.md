# Interpretability: ARC's 432-parameter challenge

Answer to Jacob Hilton's question in `firefox_lTYxMKh8F8.png`: has anyone interpreted M_{16,10}, ARC's 2nd-argmax RNN?
ARC's bar: a mechanistic (deductive, sample-free) estimate of its accuracy whose MSE matches random sampling's at equal compute, on noise-perturbed weights.
`az/model.py` weights → `az/estimators/NAME.py` `estimate(w, budget)` → `python -m az.bench NAME` → MSE vs sampling.

## Read by task
- **Where things live:** `architecture.md`
- **Scoreboard and every number:** `benchmarks.md`, canonical
- **What is known about the model, and which estimator ideas failed and why:** `research.md`
- **Sources:** `Grounding.txt`; downloaded copies in `_ext/`

## Invariants
- An estimator is mechanistic: deterministic and deductive from the weights. No random or pseudorandom sampling inside one (`sampling.py` is the baseline only). Running the model on chosen inputs is allowed only to deduce exact facts about the region around them.
- No per-model advice: one code path for every suite model. An estimator never reads truth files, base accuracies, or anything fitted to a particular model.
- Ops are multiply-adds, counted by the estimator itself; transcendental and CDF costs live in `az/ops.py`. Sampling costs `SAMPLE_OPS` = 2880 per input, Hilton's convention.
- Suite: 6 base models × 32 draws of N(0, 0.002²) added to every weight; truth is 2^24 float64 samples per model, cached in `data/`.
- W_hh is fragile: σ = 0.01 noise drops accuracy from 95% to 63%. An estimator for the noisy suite must use W_hh exactly.

## Gates
```bash
python -m az.bench sampling --budgets 1e5,1e6   # harness: mse/samp ≈ 1
python -m az.check                              # estimator math against brute force, about 10 s
```

## Traps
`TRAPS.md`: read before re-deriving anything; append when a session earns one.

## Environment
- Windows 11, Git Bash. Python 3.14, torch 2.11 with CUDA (RTX 5080), numpy, scipy.
- Run from the repo root without `-I` (`az` is a local package). Use `-I` only for scripts that read `_ext/`, which holds untrusted downloads.
