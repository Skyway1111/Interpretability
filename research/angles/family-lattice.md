# Family-stratified lattice

> Enumerate the 720 families, stratify the top three by their exact laws, lattice the rest: under sampling's MSE at every budget, 2.7e5–3e10.
> `az/estimators/lattice.py`, one forward pass per node. The exact structure of input space does the work; the lattice is deterministic cubature over the remaining coordinates, counted as mechanistic by ruling (2026-10-16). Designed on a held-out suite.

**Status:** active

## Idea
Input space factors exactly ([margin-gaussian](margin-gaussian.md)): the family (p, q, r), uniform over 720; T, the 3rd largest value; M given T; S given (T, M); and the seven lower inputs, i.i.d. N(0, 1) truncated above at T. The estimator enumerates the families and splits (T, M | T) into k_T × k_M strata of equal mass. One node per stratum takes its position in the stratum, S, and the lower inputs from Roberts' Kronecker sequence over the (family, stratum) index, through the exact inverse CDFs, and the model's correctness at the node is averaged. Below one node per family it uses the 90 families (p, q, L[p][q]) of an idempotent Latin square, which balance every pair of positions. No random numbers are drawn anywhere.

## Scores
On the bench suite, scored once at budgets fixed in advance: mse/samp 0.26–0.75 at eleven budgets from 2.7e5 to 3e10 ([benchmarks.md](../../benchmarks.md)). Above 1e10 the RMSE meets the truth's own sampling error, about 8.5e-5, so those ratios are upper bounds.

The design was chosen on a held-out suite of the same six bases with other noise seeds ([lattice_validation](../../results/experiments/lattice_validation.txt)): there the estimator scores 0.32–0.68 from 2.7e5 to 1e9. Stratifying S as well ties the shipped design (0.41 each); strata graded toward low T or the S ends lose (0.56–0.60). Below one node per family, the Latin families score 0.49–0.51, while the family as one more lattice coordinate loses (1.04–1.26).

## What wins
At matched ops on the bench suite ([sline_ablation](../../results/experiments/sline_ablation.txt)):

| Variant | 1.1e8 ops | 7.9e8 ops |
|---|---|---|
| Plain lattice over all ten inputs | 1.28 | 1.11 |
| Families enumerated, strata, lattice (this estimator) | 0.44 | 0.32 |
| Same with the exact S-line integral at each node (`az/estimators/sline.py`) | 0.42 | 0.49 |

The gain is the exact structure: enumerating families and stratifying by the order statistics' laws. A lattice alone is about as good as sampling. Against a 2^30-input truth on twelve models both enumerated variants converge faster than sampling, slopes −0.60 and −0.64 against −0.5 ([sline_convergence](../../results/experiments/sline_convergence.txt)).

## The S-line
Hold everything but S and move it from T to M: the model is piecewise linear with about five pieces, and its error set is the two ends, the S−T and M−S wedges ([sline_structure](../../results/experiments/sline_structure.txt)). So P(correct | everything but S) is exact for about six passes; `sline.py` does that at each node. It halves the indicator's variance but costs six passes, so at equal ops it ties the plain node.

| S-line fact | s0/0 | example/0 | s4/0 |
|---|---|---|---|
| Error at the T end, the M end | 0.70, 0.29 | 0.84, 0.14 | 0.73, 0.26 |
| Lines with 0, 1, 2, more than 2 correctness switches | 0.30, 0.41, 0.28, 0.01 | 0.28, 0.41, 0.30, 0.01 | 0.30, 0.41, 0.29, 0.01 |
| Exact integral against 2,000 nodes, max difference | 0.0007 | 0.0006 | 0.0005 |
| Passes per line, mean and 90th percentile | 4.9, 9.3 | 7.7, 14.5 | 4.4, 8.2 |

## Lattice luck
The S-line variant's lattice was first chosen on the bench suite. Under random Cranley-Patterson shifts its expected mse/samp is 0.94 at 5e7 (2 of 8 shifts above 1), 0.66 at 1.1e8, 0.65 at 4.5e8 and 0.56 at 1.8e9 ([sline_shifts](../../results/experiments/sline_shifts.txt)). That is why this estimator's design was settled on the held-out suite before the bench run.

## Strict rules lose
Without a lattice the integral over the lower inputs keeps a bias. Gauss and graded rules in (T, M) with gauss_margin's 16-run design score mse/samp 11–795; the nearest strict variant, a 64-row design spread across families, scores 4.4, its RMSE stuck at 0.0011 ([sline_strict](../../results/experiments/sline_strict.txt)). The integrand turns sharply as the largest lower input nears T, and the other six need their spread too, so only point sets with a distinct, spread configuration at every node track it. Such a design is a Latin hypercube, a lattice again.

## Open
- Below 2.7e5 ops there are fewer nodes than Latin families; smaller balanced family designs are the next thing to test.
- The constant: about 0.3–0.6 of sampling's MSE. More structure in the strata did not help; a cheaper exact integral per node might.
