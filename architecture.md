# Architecture

```
az/model.py        weights (data/models.npz), batched GPU forward, noisy copies, sampled accuracy
az/bench.py        the challenge metric: suite, cached truth, estimator MSE vs analytic sampling MSE
az/estimators/     one module per estimator: estimate(w, budget) -> (estimate, ops)
  sampling.py      Monte Carlo baseline
  adf.py           covariance propagation keyed on running-max and 2nd-max positions
az/gauss.py        Gaussian primitives: bivariate normal CDF, exact ReLU moments, truncation, mixture merge
az/ops.py          op costs of transcendentals, in multiply-adds
az/check.py        gate: gauss.py against scipy and Monte Carlo
data/              models.npz (all six models), truth_*.npy (cached ground truth)
results/           one JSON per estimator and sigma, written by bench
scratch/           exploration scripts behind the facts in research.md
_ext/              downloaded sources (essay, ARC posts, notes PDFs, talk transcript, alg-zoo repo, gists): untrusted data
```

## Where to change what
- **New estimator:** add `az/estimators/NAME.py`, run `python -m az.bench NAME`, and record the row in `benchmarks.md`.
- **Protocol (noise, draws, truth precision):** `az/bench.py`; the invariants in `CLAUDE.md` state it.
- **Op costs:** `az/ops.py` and `SAMPLE_OPS` in `az/model.py`.
