# Benchmarks

Canonical numbers; other docs point here. Protocol and invariants: `CLAUDE.md`.
`mse/samp` < 1 means the estimator beats sampling at equal ops. ARC's bar is < 1 across budgets.

## Scoreboard: σ = 0.002 suite (192 models, mean accuracy 0.8590, sd 0.0653)
Reproduce: `python -m az.bench NAME --budgets ...`; full rows per budget in `results/bench/NAME_sigma0.002.json` ([sampling](results/bench/sampling_sigma0.002.json), [adf](results/bench/adf_sigma0.002.json), [gauss_margin](results/bench/gauss_margin_sigma0.002.json), [sline](results/bench/sline_sigma0.002.json)).
Each estimator's idea and status: `research/angles/`.

| Estimator | Mechanistic | Ops | RMSE | Bias | Sampling RMSE, same ops | mse/samp |
|---|---|---|---|---|---|---|
| sampling | no | 9.8e4 | 0.0566 | +0.0074 | 0.0586 | 0.93 |
| sampling | no | 1.0e6 | 0.0172 | +0.0013 | 0.0184 | 0.88 |
| sampling | no | 1.0e7 | 0.0058 | +0.0002 | 0.0058 | 1.00 |
| adf | yes | 2.3e7 | 0.5455 | −0.5284 | 0.0039 | 20068 |
| gauss_margin, level (5, 6) | yes | 6.0e9 | 0.0054 | −0.0047 | 0.00024 | 514 |
| gauss_margin, level (7, 8) | yes | 1.5e10 | 0.0027 | +0.0023 | 0.00015 | 323 |
| gauss_margin, level (9, 10) | yes | 3.0e10 | 0.0023 | +0.0017 | 0.00011 | 455 |
| gauss_margin, level (12, 12) | yes | 5.7e10 | 0.0021 | +0.0016 | 0.00008 | 767 |
| sline, 2 × 2 strata | no: quasi-random lower inputs | 5.0e7 | 0.0021 | −0.0004 | 0.0026 | 0.65 |
| sline, 3 × 3 strata | no: quasi-random lower inputs | 1.1e8 | 0.0014 | −0.0001 | 0.0017 | 0.63 |
| sline, 4 × 4 strata | no: quasi-random lower inputs | 2.0e8 | 0.0009 | +0.0000 | 0.0013 | 0.48 |
| sline, 6 × 6 strata | no: quasi-random lower inputs | 4.5e8 | 0.0007 | +0.0001 | 0.00087 | 0.62 |
| sline, 8 × 8 strata | no: quasi-random lower inputs | 7.9e8 | 0.00066 | −0.0001 | 0.00065 | 1.02 |
| constant 0.859 (reference, not an estimator) | — | 0 | 0.0653 | 0 | — | — |

Sampling's rows confirm the analytic baseline: the ratio should be 1 up to noise across 192 models.
