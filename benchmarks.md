# Benchmarks

Canonical numbers; other docs point here. Protocol and invariants: `CLAUDE.md`.

## RNN yardstick: rare events
Event at level c: the best other logit beats the label's by at least c·|x| (`az/rare.py`, terms in `research/notation.md`). The score is the ops an estimator needs for 10% relative RMSE over the 192 bench copies, against sampling's; its advantage is sampling's ops over its own. Any importance sampler's advantage grows with c, so progress is an edge over `ce`, the structure-blind control row, that grows with c, paired by seed salt; the advantage over sampling gives the scale. Reproduce: `python -m az.rare NAME [--suite heldout]`; full rows per budget in `results/bench/NAME_rare_SUITE.json` ([sampling, bench](results/bench/sampling_rare_bench.json), [sampling, held-out](results/bench/sampling_rare_heldout.json)).
Truth is float32 counts on 2^31 inputs per copy; the rarest copy at c = 8 has 3,544 hits, a relative error of 1.7%.

| Estimator | Reads the model's structure | c = 0 | c = 2 | c = 4 | c = 6 | c = 8 |
|---|---|---|---|---|---|---|
| truth, median probability | — | 1.3e-1 | 4.8e-3 | 3.5e-4 | 5.8e-5 | 8.8e-6 |
| sampling, analytic: ops to 10% | no | 2.3e6 | 7.3e7 | 1.0e9 | 8.4e9 | 4.8e10 |
| sampling, measured: ops to 10%; advantage | no | 2.2e6; 1.02 | 7.6e7; 0.97 | 1.2e9; 0.82 | 8.9e9; 0.95 | 4.2e10; 1.14 |
| **modes**, advantage: geometric mean over five realizations (range) | yes: the failure modes per base, as order-statistic gap proposals fitted on fresh noisy copies, each copy's orders learned in a first stage | 0.35 (0.32–0.38) | **1.64** (1.31–1.89) | **7.28** (5.99–9.21) | **34.3** (26.1–45.7) | **92.4** (74.5–107) |
| ce, the control: same, five realizations | no: Gaussian mixtures fitted to the same fresh-copy events, weights learned in a first stage | 0.22 (0.21–0.24) | 0.45 (0.39–0.48) | 1.40 (1.14–1.72) | 6.48 (4.94–7.45) | 17.2 (13.0–22.5) |

Sampling's measured advantage is 1 up to noise at every level, which confirms the harness. modes (`az/estimators/modes.py`) is importance sampling from a mixture over each base's failure modes, with exact angular densities and each copy's orders learned in a first stage ([mode-mixture](research/angles/mode-mixture.md)). Its advantage rises from 1.64 at c = 2 to 92 at c = 8, above 1 and rising in every realization. One realization's score is a draw, so its row is the geometric mean over seed salts 0 to 4, fixed before the bench run ([modes_score](results/experiments/modes_score.txt)); salt 0's per-budget rows: [held-out](results/bench/modes_rare_heldout.json), [bench](results/bench/modes_rare_bench.json). On the held-out suite, where the design was settled, it scores 1.68, 8.02, 27.8 and 57.2.
ce (`az/estimators/ce.py`) is modes with full-covariance Gaussians, the cross-entropy method's family, in place of gap proposals; its design was chosen on the held-out suite. Its advantage grows with c too, so growth alone does not show that the structure pays. Paired by realization, modes beats it by 3.7 at c = 2 and about 5 from c = 4 to 8 ([ce_score](results/experiments/ce_score.txt)). A realization's c = 8 score rests on a few copies' single heavy draws, so the expectation is scored too, from each copy's exact mismatch with each estimator's mixtures ([expected_score](results/experiments/expected_score.txt)): modes' expected edge on the bench suite is 4.25, 4.70, 4.45 and 6.97 at c = 2, 4, 6, 8, flat through c = 6 and higher at c = 8 only because ce fails on s2, which holds 70% of its expected error there. So no estimator meets the bar yet ([mode-mixture](research/angles/mode-mixture.md)).

## LLM yardstick: IOI on GPT-2 small
Every one of the IOI family's 86,317,056 distinct prompts has a known margin ([llm/ioi_table.py](llm/ioi_table.py), float16 within 0.04 of float32), so search and estimation are scored against exact truth at budgets under 0.04% of the family. A failure at level c is a margin ≥ c (`plan.md`, LLM track). Search counts distinct failures found, mean of 4 seeds. Estimation is scored in expectation: `estimate_rounds` given the truth returns each seed's exact MSE given its proposals, and the advantage is sampling's MSE over their mean, 8 seeds a cell and 32 for cross-entropy. Adaptive is the finder with `Anova`, low-rank terms for every set of up to three slots plus a net; the low-rank fit is the finder with `LowRank`, as it stood before. The methods: [llm-baselines](research/findings/llm-baselines.md). Reproduce: `python -m experiments.llm_ioi`; raw output [llm_ioi](results/experiments/llm_ioi.txt).

| c | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| failing prompts | 4,532,384 | 715,050 | 56,470 | 3,268 | 205 | 10 |
| rate | 5.3% | 0.83% | 6.5e-4 | 3.8e-5 | 2.4e-6 | 1.2e-7 |
| **search at 8,192 passes:** random | 430 | 68 | 5.4 | 0.31 | 0.02 | 0 |
| cross-entropy | 2,189 | 1,136 | 295 | 32 | 0.8 | 0 |
| adaptive | **7,004** | **6,632** | **5,806** | **763** | **14.2** | **0.2** |
| low-rank fit | 6,431 | 5,586 | 4,403 | 683 | 10.2 | 0 |
| adaptive before IOI (8 refits, rank-1 pairs) | 2,112 | 1,070 | 365 | 23 | 1.0 | 0 |
| adaptive over cross-entropy | 3.2× | 5.8× | 20× | 24× | 19× | no other finds one |
| **estimation, advantage in expectation:** cross-entropy at 2,048 / 8,192 / 32,768 | 0.08 / 0.60 / 0.98 | 0.07 / 0.33 / 1.0 | 0.08 / 0.48 / 2.0 | 0.08 / 0.44 / 1.7 | 0.07 / 0.46 / 2.0 | 0.08 / 0.85 / 4.9 |
| adaptive at 2,048 / 8,192 / 32,768 | 1.0 / 1.6 / 3.7 | 1.3 / 2.4 / 8.0 | 0.9 / 2.4 / 12.8 | 0.9 / 4.7 / **52.8** | 1.3 / 4.0 / **50.6** | 1.4 / 4.1 / **71.7** |
| low-rank fit at 2,048 / 8,192 / 32,768 | 0.8 / 1.5 / 2.3 | 0.7 / 2.1 / 4.3 | 0.5 / 2.2 / 6.3 | 0.3 / 2.5 / 9.6 | 0.4 / 2.6 / 8.2 | 1.1 / 3.1 / 22 |
| adaptive over cross-entropy at 8,192 / 32,768 | 2.7 / 3.8 | 7.2 / 7.8 | 5.1 / 6.5 | 10.9 / **31** | 8.7 / 26 | 4.8 / 15 |

At 2,048 passes the search finds 1,603, 1,439, 1,197, 214, 1.5 and 0 failures against cross-entropy's 712, 510, 268, 135, 12.5 and 0: it leads except at c = 4. At c = 5 and 8,192 passes one search seed of four finds one of the 10.
In expectation every estimate at 2,048 passes is within 1.4× of sampling or below it. The edge grows with c once the budget lets the fit see the tail: at 32,768 passes from 3.8× at c = 0 to 31× at c = 3, then 26× and 15× as cross-entropy, whose per-slot laws match the near-product rarest failures, climbs to 4.9× at c = 5.
Ablations at 8,192 passes, in expectation: cross-entropy with its per-slot shares alone scores 0.017–0.27, below sampling at every level; the low-rank fit with a uniform defensive share in place of the widened law scores 1.5–3.8, within noise of the widened law's 1.5–3.1.
Realized scores over the same seeds stray by up to 290×: per-slot cross-entropy at c = 3 and 8,192 passes realizes 6.2× and expects 0.022× (TRAPS.md).

## RNN accuracy control: σ = 0.002 suite (192 models, mean accuracy 0.8590, sd 0.0653)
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
