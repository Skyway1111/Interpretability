# Gaussian margin over the lower inputs

> Given the family and top three magnitudes, the margin is Gaussian over the lower inputs; as an estimator it reaches RMSE 0.0037.
> An 8-run Hadamard design at the truncated mean ± sd recovers the moments to within 0.003 of error mass. Built as `az/estimators/gauss_margin.py`: exact quadrature over (T, M − S, S − T), uniform families, Φ(−μ/σ) per cell. It converges to a few thousandths high but at 1e10 ops, where sampling is 1e-4.

**Status:** active

## The chain it completes
Working back from ARC's bar: the error set is a far part (whole failing orderings) and a near part (wedges around the tie surfaces); region-by-region certification has the wrong rate on this model (mass covered grows like N^0.3 while sampling's error falls like N^−0.5); so the near part must be integrated analytically over whole families of routes; that needs the wedge width as a function of few coordinates; the only candidates left are the model's own, the ages and top magnitudes, with the seven lower inputs summarized statistically. This angle tests that last link and builds the estimator on it.

## Evidence
Configurations: 720 families × a 6 × 6 grid over the two gaps, T at its mean; the lower inputs i.i.d. N(0,1) truncated above at T, which is their exact conditional law; 256 draws per configuration. Raw output: [margin_gaussianity](../../results/experiments/margin_gaussianity.txt), [margin_moments_design](../../results/experiments/margin_moments_design.txt).

| Near-tie error mass (mass-weighted over the grid) | example | s0 | s4 | example/0 | s0/0 | s4/0 |
|---|---|---|---|---|---|---|
| Empirical | 0.0293 | 0.0766 | 0.0965 | 0.0623 | 0.1885 | 0.1851 |
| Gaussian with the empirical moments | 0.0293 | 0.0781 | 0.0950 | 0.0622 | 0.1891 | 0.1834 |
| Gaussian, moments from one pass at the symmetric reference | 0.0319 | 0.0985 | 0.1186 | 0.0611 | 0.1888 | 0.1894 |
| Gaussian, moments from the 8-run Hadamard design | 0.0299 | 0.0772 | 0.0997 | 0.0595 | 0.1858 | 0.1881 |
| Same, 16-run fold-over | 0.0298 | 0.0765 | 0.0980 | 0.0591 | 0.1845 | 0.1865 |

Skewness of the margin over the lower inputs is 0.6–0.8 and does not matter at this precision. One pass underestimates the sd by 10–40% because route flips add spread; the design sees them. Per cell, the design's RMS error on P(wrong) is 0.06–0.08 against 0.18–0.24 for one pass.

## The estimator
Cells of a (T, g1, g2) grid with exact bin masses and mass-weighted nodes, a dense low-T tail where accuracy falls steeply, all 720 families, 8 passes per cell and family. Errors on four models by level, from `az.bench`-style runs:

| Level (T bins, gap bins) | Ops | example | example/0 | s0/0 | s4/0 |
|---|---|---|---|---|---|
| (5, 6) | 3.0e9 | +0.0065 | +0.0117 | +0.0120 | +0.0023 |
| (7, 8) | 7.4e9 | +0.0037 | +0.0081 | +0.0061 | +0.0034 |
| (9, 10) | 1.5e10 | +0.0021 | +0.0063 | +0.0044 | +0.0025 |
| (12, 12) | 2.9e10 | +0.0016 | +0.0057 | +0.0041 | +0.0013 |

Suite scores are in [benchmarks.md](../../benchmarks.md): RMSE 0.0083 → 0.0037 across the four levels, of which bias is +0.0077 → +0.0028. The remaining error is a few thousandths, positive, and sits in the presumption and the design rather than the grid. It is the first mechanistic estimator of this model with sub-percent error, and 1,500× ADF's MSE better, at budgets where sampling is 1e-4.

## What would make it competitive
The cost is 720 families × cells × 8 passes. Sampling at 1e10 ops has RMSE 1e-4, so the estimator would need either a 100× cheaper way to the moments (sharing designs across cells by the margin's linearity in the gaps within a route) or a budget band where 0.004 wins, which is below 2e7 ops: 350× fewer passes than the coarsest level. Both are open.
