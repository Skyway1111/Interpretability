# Benchmarks

Canonical numbers; other docs point here. Protocol and invariants: `CLAUDE.md`.

## Yardstick: rare events
Event at level c: the best other logit beats the label's by at least c·|x| (`az/rare.py`, terms in `research/notation.md`). The score is the ops an estimator needs for 10% relative RMSE over the 192 bench copies, against sampling's; its advantage is sampling's ops over its own. Progress is an advantage above 1 that grows with c. Reproduce: `python -m az.rare NAME [--suite heldout]`; full rows per budget in `results/bench/NAME_rare_SUITE.json` ([sampling, bench](results/bench/sampling_rare_bench.json), [sampling, held-out](results/bench/sampling_rare_heldout.json)).
Truth is float32 counts on 2^31 inputs per copy; the rarest copy at c = 8 has 3,544 hits, a relative error of 1.7%.

| Estimator | Reads the model's structure | c = 0 | c = 2 | c = 4 | c = 6 | c = 8 |
|---|---|---|---|---|---|---|
| truth, median probability | — | 1.3e-1 | 4.8e-3 | 3.5e-4 | 5.8e-5 | 8.8e-6 |
| sampling, analytic: ops to 10% | no | 2.3e6 | 7.3e7 | 1.0e9 | 8.4e9 | 4.8e10 |
| sampling, measured: ops to 10%; advantage | no | 2.2e6; 1.02 | 7.6e7; 0.97 | 1.2e9; 0.82 | 8.9e9; 0.95 | 4.2e10; 1.14 |
| **modes**, ops to 10%; advantage | yes: the failure modes per base, as order-statistic gap proposals fitted on fresh noisy copies | 5.6e6; 0.41 | 4.3e7; **1.72** | 1.8e8; **5.77** | 2.8e8; **30.5** | 2.6e8; **183** |

Sampling's measured advantage is 1 up to noise at every level, which confirms the harness. modes (`az/estimators/modes.py`) is importance sampling from a mixture over each base's failure modes, with exact angular densities ([mode-mixture](research/angles/mode-mixture.md)). Its advantage rises from 1.72 at c = 2 to 183 at c = 8, so it meets the yardstick's bar. Its design was settled on the held-out suite, where it scores 2.03, 7.64, 31.4 and 99.5 at c = 2, 4, 6, 8 ([held-out rows](results/bench/modes_rare_heldout.json), [bench rows](results/bench/modes_rare_bench.json)). Past the 10% crossing its relative RMSE falls more slowly than ops^−½ at c = 8: the events its components miss reach it only through the nominal share, so from 1e10 ops the advantage extrapolates to about 60 at c = 8.

## Accuracy control: σ = 0.002 suite (192 models, mean accuracy 0.8590, sd 0.0653)
`mse/samp` < 1 means the estimator beats sampling at equal ops.
Reproduce: `python -m az.bench NAME --budgets ...`; full rows per budget in `results/bench/NAME_sigma0.002.json` ([sampling](results/bench/sampling_sigma0.002.json), [adf](results/bench/adf_sigma0.002.json), [gauss_margin](results/bench/gauss_margin_sigma0.002.json), [sline](results/bench/sline_sigma0.002.json), [lattice](results/bench/lattice_sigma0.002.json), [sweep](results/bench/sweep_sigma0.002.json)).
Each estimator's idea and status: `research/angles/`.

| Estimator | Reads the model's structure | Ops | RMSE | Bias | Sampling RMSE, same ops | mse/samp |
|---|---|---|---|---|---|---|
| sampling | no | 9.8e4 | 0.0566 | +0.0074 | 0.0586 | 0.93 |
| sampling | no | 1.0e6 | 0.0172 | +0.0013 | 0.0184 | 0.88 |
| sampling | no | 1.0e7 | 0.0058 | +0.0002 | 0.0058 | 1.00 |
| adf | yes | 2.3e7 | 0.5455 | −0.5284 | 0.0039 | 20068 |
| gauss_margin, level (5, 6) | yes | 6.0e9 | 0.0054 | −0.0047 | 0.00024 | 514 |
| gauss_margin, level (7, 8) | yes | 1.5e10 | 0.0027 | +0.0023 | 0.00015 | 323 |
| gauss_margin, level (9, 10) | yes | 3.0e10 | 0.0023 | +0.0017 | 0.00011 | 455 |
| gauss_margin, level (12, 12) | yes | 5.7e10 | 0.0021 | +0.0016 | 0.00008 | 767 |
| **lattice**, budget 3e5 | no: stratified deterministic sampling | 2.7e5 | 0.0272 | +0.0030 | 0.0355 | **0.59** |
| **lattice**, budget 1e6 | no: stratified deterministic sampling | 8.1e5 | 0.0158 | +0.0009 | 0.0204 | **0.60** |
| **lattice**, budget 3e6 | no: stratified deterministic sampling | 2.2e6 | 0.0096 | +0.0026 | 0.0125 | **0.59** |
| **lattice**, budget 1e7 | no: stratified deterministic sampling | 8.6e6 | 0.0051 | −0.0020 | 0.0062 | **0.67** |
| **lattice**, budget 3e7 | no: stratified deterministic sampling | 2.6e7 | 0.0026 | +0.0012 | 0.0036 | **0.52** |
| **lattice**, budget 1e8 | no: stratified deterministic sampling | 9.1e7 | 0.0011 | +0.0002 | 0.0019 | **0.34** |
| **lattice**, budget 3e8 | no: stratified deterministic sampling | 2.9e8 | 0.00061 | +0.0000 | 0.0011 | **0.32** |
| **lattice**, budget 1e9 | no: stratified deterministic sampling | 1.0e9 | 0.00036 | −0.0002 | 0.00058 | **0.39** |
| **lattice**, budget 3e9 | no: stratified deterministic sampling | 3.0e9 | 0.00017 | +0.0000 | 0.00034 | **0.26** |
| **lattice**, budget 1e10 | no: stratified deterministic sampling | 1.0e10 | 0.00012 | +0.0000 | 0.00018 | **0.43** |
| **lattice**, budget 3e10 | no: stratified deterministic sampling | 3.0e10 | 0.00009 | −0.0000 | 0.00011 | **0.75** |
| sline, budget 3e7 | no: stratified deterministic sampling | 2.5e7 | 0.0031 | −0.0013 | 0.0037 | 0.74 |
| sline, budget 1e8 | no: stratified deterministic sampling | 7.4e7 | 0.0015 | −0.0001 | 0.0021 | 0.46 |
| sline, budget 1e9 | no: stratified deterministic sampling | 8.9e8 | 0.00045 | +0.0002 | 0.00061 | 0.54 |
| sline, budget 1e10 | no: stratified deterministic sampling | 9.7e9 | 0.00012 | +0.0000 | 0.00019 | 0.44 |
| sweep, budget 3e7 | no: stratified deterministic sampling | 2.4e7 | 0.0025 | +0.0001 | 0.0038 | 0.42 |
| sweep, budget 1e8 | no: stratified deterministic sampling | 9.5e7 | 0.0011 | +0.0004 | 0.0019 | 0.37 |
| sweep, budget 3e8 | no: stratified deterministic sampling | 2.9e8 | 0.00061 | −0.0002 | 0.0011 | 0.32 |
| sweep, budget 1e9 | no: stratified deterministic sampling | 9.5e8 | 0.00034 | −0.0001 | 0.00059 | 0.32 |
| sweep, budget 3e9 | no: stratified deterministic sampling | 3.0e9 | 0.00020 | −0.0001 | 0.00034 | 0.36 |
| sweep, budget 1e10 | no: stratified deterministic sampling | 1.0e10 | 0.00012 | −0.0000 | 0.00018 | 0.42 |
| constant 0.859 (reference, not an estimator) | — | 0 | 0.0653 | 0 | — | — |

Sampling's rows confirm the analytic baseline: the ratio should be 1 up to noise across 192 models. lattice, sline and sweep are stratified deterministic sampling: they read nothing from the weights except by running them, and the same point set serves any model of the task (research/angles/family-lattice.md). Their 0.3–0.6 of random sampling's MSE is a constant factor on a common event, which is why accuracy is the control and not the yardstick. The sweep, the last input's exact integral at each lattice root for a quarter of a pass, ties the lattice within its luck here (0.32–0.42 against 0.26–0.52) after a 1.3× at 1e9 on the held-out suite. Their designs were settled on a held-out suite and budgets fixed before the run. Near and above 1e10 the RMSE meets the truth's own sampling error, about 8.5e-5, so those ratios are upper bounds.
