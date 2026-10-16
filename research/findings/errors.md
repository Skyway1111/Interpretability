# Where the model errs

> Errors sit mostly near ties, yet depend on all ten inputs: low-dimensional features explain only about half of them.
> Inputs with at most one positive value are also mostly wrong. The example model errs on 4.7% of inputs: 64% of errors pick the 3rd-largest position, 20% the largest. Weight noise spreads errors away from ties.
> Even binned (tie gaps × top-3 positions × sign count, 141k bins), features explain only 47–68% of error variance. Any estimate that tracks only those features inherits the rest as bias.

## Evidence
Notation: [notation.md](../notation.md). Example model unless noted.

| Fact | Number | Raw output |
|---|---|---|
| Accuracy | 0.9533 | [accuracy_structure](../../results/experiments/accuracy_structure.txt) |
| Errors picking the 3rd-largest / the largest position | 64% / 20% | same |
| Accuracy with 0 / 1 positive inputs (1.1% of mass) | 0.13 / 0.23 | same |
| Accuracy with S−T in [0, 0.05) / [0.05, 0.1) / ≥ 0.5 | 0.77 / 0.94 / 0.99 | same |
| Accuracy with M−S in [0, 0.05) / ≥ 0.5 | 0.87 / 0.95 | same |
| Error rate near a tie (S−T or M−S < 0.1, 34% of mass) / elsewhere | 11.9% / 0.9% | [error_breadth](../../results/experiments/error_breadth.txt) |
| Same, three σ = 0.002 noisy copies | 16–27% / 2–6% | same |
| s0 clean / noisy: error rate near / far | 22% / 2.1%; 39–43% / 9–12% | same |
| Error variance explained by gaps; + (p,q); + (p,q,r); + sign count | 0.15; 0.24; 0.38; 0.53 | [error_set_dimension](../../results/experiments/error_set_dimension.txt) |
| Same for noisy example, clean s0, noisy s0 (all features) | 0.68, 0.47, 0.63 | same |
| Moving only S from T to M (s0/0, example/0, s4/0 copies): error share at the T end; lines with at most two correctness switches | 0.70, 0.84, 0.73; 0.99 | [sline_structure](../../results/experiments/sline_structure.txt) |
| Same: error mass on lines correct at both ends and wrong between, in accuracy; share of the error | 0.0029, 0.0028, 0.0031; 1.5–3% | [tent_law](../../results/experiments/tent_law.txt) |
| Inside a (family, record history) cell: midpoint of two error points is correct; activation patterns among a cell's error points, mean | 0.23–0.33; 134–193 | [error_cells](../../results/experiments/error_cells.txt) |
| Gate bits an input differs from its cell's majority route, mean; accuracy cost of forcing all of them to the majority | 6–10; 0.03–0.06 | [merge_ladder](../../results/experiments/merge_ladder.txt) |
| Twelve noisy copies: sd of the error rate across the 720 families; its share of the indicator's variance | 0.06–0.23; 0.04–0.28 | [family_variance](../../results/experiments/family_variance.txt) |
| Same: across-family variance explained by p, q, r main effects; the (p, q) pair; all position pairs | 0.21–0.55; 0.39–0.84; 0.62–0.94 | same |

## Connections
- The rest of the error variance comes from the low ranks and from activation patterns: [linearity.md](linearity.md).
- This is why low-dimensional surrogates carry a bias: [low-dim-surrogates](../angles/low-dim-surrogates.md).
- Along S the error set is the two end wedges, so its integral is exact and cheap: [family-lattice](../angles/family-lattice.md).
