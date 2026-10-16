# Exact S-lines on a family-stratified lattice

> Families enumerated, order statistics stratified, the rest on a lattice: 1.5–8× under sampling's MSE at 2e6–5e10, but quasi-Monte Carlo.
> The exact S-line integral it carries is correct and cheap, yet the same strata with plain correct/incorrect inputs do as well at equal ops. What wins is the family and order-statistic structure plus a lattice; strict rules lose.

**Status:** active

## Idea
Hold everything but S, the 2nd largest value, and move S from T to M. The model is piecewise linear along that line with about five pieces, and its error set is the two ends: the S−T and M−S wedges. So P(correct | everything but S) is exact for about six passes, by tracking the pieces from position q on ([sline.py](../../az/estimators/sline.py)). Families are enumerated. (T, M | T) are stratified by their exact laws, and within each stratum the node's position and the seven lower inputs come from Roberts' Kronecker sequence over the (family, stratum) index: a lattice, so quasi-Monte Carlo.

## Evidence
Raw output: [sline_structure](../../results/experiments/sline_structure.txt), [sline_ablation](../../results/experiments/sline_ablation.txt), [sline_convergence](../../results/experiments/sline_convergence.txt), [sline_shifts](../../results/experiments/sline_shifts.txt), [sline_strict](../../results/experiments/sline_strict.txt); suite scores in [benchmarks.md](../../benchmarks.md).

| S-line fact | s0/0 | example/0 | s4/0 |
|---|---|---|---|
| Error along S-lines at the T end, the M end | 0.70, 0.29 | 0.84, 0.14 | 0.73, 0.26 |
| Lines with 0, 1, 2, more than 2 correctness switches | 0.30, 0.41, 0.28, 0.01 | 0.28, 0.41, 0.30, 0.01 | 0.30, 0.41, 0.29, 0.01 |
| Share of the indicator's variance left after integrating S exactly | 0.47 | 0.26 | 0.52 |
| Exact integral against 2,000 nodes, max difference | 0.0007 | 0.0006 | 0.0005 |
| Passes per line, mean and 90th percentile | 4.9, 9.3 | 7.7, 14.5 | 4.4, 8.2 |

## What wins
At matched ops on the whole suite (mse/samp):

| Variant | 1.1e8 ops | 7.9e8 ops |
|---|---|---|
| Plain lattice over all ten inputs | 1.28 | 1.11 |
| Families enumerated, strata, lattice, one correct/incorrect input per node | 0.44 | 0.32 |
| Same with the exact S-line (the estimator) | 0.42 | 0.49 |

Enumerating the 720 families and stratifying by the order statistics' exact laws is what beats sampling; the exact S-line adds nothing at equal ops. With one correct/incorrect input per node it reaches down to one node per family: mse/samp 0.57 at 2.1e6 ops, 0.65 at 8.3e6, 0.59 at 1.9e7, 0.40 at 5.2e7. Against a 2^30-input truth on twelve models both converge faster than sampling: the estimator with slope −0.64, mse/samp 0.47 at 2e8 to 0.13 at 5e10; the plain-input version with slope −0.60, 0.49 at 1e8 to 0.13 at 3e10. So the gain is stratified quasi-Monte Carlo on the problem's exact symmetry.

## Lattice luck
The shipped offset (Roberts' 1/2) was adopted after an earlier lattice plateaued on this same suite. Under random Cranley-Patterson shifts the expected mse/samp is 0.94 at 5e7 (2 of 8 shifts above 1), 0.66 at 1.1e8, 0.65 at 4.5e8 and 0.56 at 1.8e9, every shift below 1 from 1.1e8 up. Counting comparisons as ops on both sides would multiply the ratio by about 1.1.

## Strict versions lose
Replace the lattice by classical rules and they lose. Gauss and graded panel rules in (T, M) with gauss_margin's 16-run design score mse/samp 11–795, with a bias of +0.0015 to +0.0019 that more nodes do not shrink; conditional medians in (T, M) err +0.013 to +0.02. The nearest strict variant puts the largest lower input at 64 quantiles and spreads that design's rows across families and nodes: mse/samp 4.4 at 1.2e9 ops and 7.6 at 2.3e9, its bias falling to +0.0003 but its RMSE stuck at 0.0011, because the same 64 configurations meet every family's structure the same way. The integrand turns sharply as the largest lower input nears T and as M − T shrinks, and the other six lower inputs need their spread too; a design with a distinct, spread configuration at every node is a Latin hypercube, which is a lattice again.

## Open
The rules question: no sampling or pseudorandom inputs. The estimator draws nothing at random, but its lattice is a quasi-random point set and its win is the stratified-sampling kind. As recorded here it does not meet the bar for a mechanistic estimator; it shows how far the exact structure (families, order statistics, the S-line) carries a deterministic integrator.
