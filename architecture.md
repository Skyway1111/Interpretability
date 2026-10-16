# Architecture

```
az/                     the library
  model.py              weights, batched GPU forward, trace (pre-activations, Jacobian), noisy copies, sampled accuracy
  rare.py               the yardstick: confident-error levels, cached float32 truths, ops to 10% relative RMSE vs sampling
  bench.py              the accuracy control: suite, cached truth, estimator MSE vs analytic sampling MSE
  estimators/NAME.py    one per estimator: tail(w, budget) -> (estimates per level, ops); estimate(w, budget) for accuracy
  gauss.py              Gaussian primitives: bivariate normal CDF, exact ReLU moments, truncation, mixture merge
  osp.py                order-statistic gap proposals: laws on input directions with exact angular density, EM fit
  ops.py                op costs of transcendentals
  zoo.py                fetches the zoo seeds' training checkpoints into data/checkpoints.npz; checkpoint(seed, n)
  docs.py               research-doc lint and the generated index in research/README.md
  check.py              the gate: docs.lint, then gauss.py against scipy and Monte Carlo
experiments/NAME.py     one question each; docstring names the finding it feeds; common.py holds shared setup
research/               the knowledge base, three disclosure layers (map → file summary → evidence)
  README.md             map: question, status, frontier, generated index
  findings/TOPIC.md     measured facts by topic, each row linked to its raw output
  angles/IDEA.md        estimator ideas with status and reasons
  notation.md, prior-work.md
results/
  experiments/NAME.txt  raw output of experiments/NAME.py (committed)
  bench/NAME_sigmaS.json  bench rows per estimator (committed)
explorer/               the explorer: open index.html (three.js from a CDN, no build); build.py writes data.js from the weights and results/
data/models.npz         all six models; data/checkpoints.npz: 5 seeds x 12 checkpoints (both committed)
data/cache/             regenerable truth arrays (gitignored)
_ext/                   downloaded sources; untrusted and gitignored
```

## Where to change what
- **The explorer's facts or descriptions:** `explorer/build.py`, then `python -m explorer.build`; the page reads only `data.js`.
- **New estimator:** `az/estimators/NAME.py` with `tail(w, budget)`, then `python -m az.rare NAME --suite heldout` to settle its design and `python -m az.rare NAME` once, a row in `benchmarks.md`, and an angle file.
- **New measurement:** `experiments/NAME.py` with a `Finding:` line, its output in `results/experiments/`, and a row in the findings file.
- **Protocol (noise, draws, levels, truth precision):** `az/rare.py` and `az/bench.py`; the invariants in `CLAUDE.md` state it.
- **Doc rules (caps, header format, statuses):** `az/docs.py`; the rules in `CLAUDE.md` state them.
