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
| sline, budget 3e7 | no: quasi-Monte Carlo | 2.5e7 | 0.0031 | −0.0013 | 0.0037 | 0.74 |
| sline, budget 1e8 | no: quasi-Monte Carlo | 7.4e7 | 0.0015 | −0.0001 | 0.0021 | 0.46 |
| sline, budget 3e8 | no: quasi-Monte Carlo | 2.5e8 | 0.00096 | +0.0002 | 0.0012 | 0.67 |
| sline, budget 1e9 | no: quasi-Monte Carlo | 8.9e8 | 0.00045 | +0.0002 | 0.00061 | 0.54 |
| sline, budget 3e9 | no: quasi-Monte Carlo | 3.0e9 | 0.00032 | +0.0001 | 0.00034 | 0.93 |
| sline, budget 1e10 | no: quasi-Monte Carlo | 9.7e9 | 0.00012 | +0.0000 | 0.00019 | 0.44 |
| constant 0.859 (reference, not an estimator) | — | 0 | 0.0653 | 0 | — | — |

Sampling's rows confirm the analytic baseline: the ratio should be 1 up to noise across 192 models. sline's budgets were fixed before scoring; its lattice was chosen on this suite, and under random shifts its expected ratio is 0.94 at 5e7 and 0.56–0.66 from 1.1e8 to 1.8e9 (research/angles/sline-lattice.md). Near 1e10 its RMSE nears the truth's own sampling error, about 8.5e-5, so those ratios are upper bounds.
