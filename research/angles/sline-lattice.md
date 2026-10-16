# Exact S-lines on a family-stratified lattice

> Integrate the 2nd max's value exactly, where both near-tie wedges lie, and cover the rest by a lattice: mse/samp 0.37–0.91 from 2.5e7 to 1.3e10.
> Deterministic, but its lower inputs and stratum positions come from a quasi-random Kronecker sequence; strict quadrature rules and designs lose. Whether that counts as mechanistic is the open question.

**Status:** active

## Idea
Hold everything but S, the 2nd largest value, and move S from T to M. The model is piecewise linear along that line with about five pieces, and its error set is the two ends: the S−T and M−S wedges. So P(correct | everything but S) is exact for about six passes, by tracking the pieces from position q on ([sline.py](../../az/estimators/sline.py)). Families are enumerated. The rest, (T, M) and the seven lower inputs, is now a continuous function, integrated over K_T × K_M strata per family of equal conditional mass, one node per stratum. Within a stratum the node's position, and the lower inputs' quantiles, come from Roberts' 9-dimensional Kronecker sequence over the (family, stratum) index.

## Evidence
Raw output: [sline_structure](../../results/experiments/sline_structure.txt), [sline_strict](../../results/experiments/sline_strict.txt); suite scores in [benchmarks.md](../../benchmarks.md).

| Fact | s0/0 | example/0 | s4/0 |
|---|---|---|---|
| Error along S-lines at the T end, the M end | 0.70, 0.29 | 0.84, 0.14 | 0.73, 0.26 |
| Lines with 0, 1, 2, more than 2 correctness switches | 0.30, 0.41, 0.28, 0.01 | 0.28, 0.41, 0.30, 0.01 | 0.30, 0.41, 0.29, 0.01 |
| Share of the indicator's variance left after integrating S exactly | 0.47 | 0.26 | 0.52 |
| Exact integral against 2,000 nodes, max difference | 0.0007 | 0.0006 | 0.0005 |
| Passes per line, mean and 90th percentile | 4.9, 9.3 | 7.7, 14.5 | 4.4, 8.2 |

## What the lattice does
With an earlier lattice (a per-family Kronecker sequence shifted by stratum), replacing either part by a strict choice loses on the whole suite:

| Positions, lower inputs | 3 × 3: rmse, mse/samp | 6 × 6: rmse, mse/samp |
|---|---|---|
| Kronecker, Kronecker | 0.0014, 0.63 | 0.0007, 0.62 |
| Kronecker, gauss_margin's 16-run design rotating | 0.0025, 2.1 | 0.0016, 3.3 |
| Conditional medians, Kronecker | 0.0196, 118 | 0.0136, 233 |

Medians miss the small M − T region where both wedges overlap and P(correct) is steep, and the 16-run design keeps its systematic +0.0007 to +0.0010. Strict Gauss and graded panel rules in (T, M) with the 16-run design lose too: identical for all families, mse/samp 164 at 9.5e9 ops; one rotated run per node, 11–40 at 6e8–3.3e9, with a bias of +0.0015 to +0.0019 that does not shrink. Only a point set that varies across families lets the remaining errors average like independent ones, which is what quasi-Monte Carlo does.

## Open
- The rules question. For: the integrand after S is continuous, and a lattice rule on a continuous function is cubature of the same kind as the Hadamard designs in [margin-gaussian](margin-gaussian.md); plain quasi-Monte Carlo with the last input integrated loses at every budget ([exact-suffix](exact-suffix.md)), so the mechanistic preintegration is what wins. Against: the remaining convergence looks Monte Carlo-like, which reads as sampling in disguise.
- Below 2.5e7 there are fewer lines than families and it loses; each line costs about six passes.
