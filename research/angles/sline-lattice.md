# Exact S-lines on a family-stratified lattice

> Integrate the 2nd max's value exactly, where both near-tie wedges lie, and cover the rest by a lattice: mse/samp 0.48–0.65 at 5e7–5e8.
> Deterministic, but its lower inputs and stratum positions come from a quasi-random Kronecker sequence; strictly designed versions lose by 2–250 times. Whether that counts as mechanistic is open.

**Status:** active

## Idea
Hold everything but S, the 2nd largest value, and move S from T to M. The model is piecewise linear along that line with about five pieces, and its error set is the two ends: the S−T and M−S wedges. So P(correct | everything but S) is exact for about six passes, by tracking the pieces from position q on ([sline.py](../../az/estimators/sline.py)). Families are enumerated. The rest, (T, M) and the seven lower inputs, is now a continuous function, integrated over K_T × K_M strata per family of equal conditional mass, one node per stratum.

## Evidence
Raw output: [sline_structure](../../results/experiments/sline_structure.txt); suite scores in [benchmarks.md](../../benchmarks.md).

| Fact | s0/0 | example/0 | s4/0 |
|---|---|---|---|
| Error along S-lines at the T end, the M end | 0.70, 0.29 | 0.84, 0.14 | 0.73, 0.26 |
| Lines with 0, 1, 2, more than 2 correctness switches | 0.30, 0.41, 0.28, 0.01 | 0.28, 0.41, 0.30, 0.01 | 0.30, 0.41, 0.29, 0.01 |
| Share of the indicator's variance left after integrating S exactly | 0.47 | 0.26 | 0.52 |
| Exact integral against 2,000 nodes, max difference | 0.0007 | 0.0006 | 0.0005 |
| Passes per line, mean and 90th percentile | 4.9, 9.3 | 7.7, 14.5 | 4.4, 8.2 |

## What the lattice does, and why it matters
Within each stratum the node's position, and the lower inputs' quantiles, come from a Kronecker sequence over (family, stratum). Replacing either by a strict design loses (whole suite):

| Positions, lower inputs | 3 × 3: rmse, mse/samp | 6 × 6: rmse, mse/samp |
|---|---|---|
| Kronecker, Kronecker | 0.0014, 0.63 | 0.0007, 0.62 |
| Kronecker, gauss_margin's 16-run design rotating | 0.0025, 2.1 | 0.0016, 3.3 |
| Conditional medians, Kronecker | 0.0196, 118 | 0.0136, 233 |

Medians miss the small M − T region where both wedges overlap and P(correct) is steep. The 16-run design keeps its systematic +0.0007 to +0.0010. Only a point set that varies across families lets the remaining errors average like independent ones, which is what quasi-Monte Carlo does. The ratio stays near constant with budget and reaches 1.0 at 7.9e8 ops, a Monte Carlo-like rate.

## Open
- The rules question: the integrand after S is continuous, and a lattice rule on a continuous function is cubature of the same kind as the Hadamard designs in [margin-gaussian](margin-gaussian.md); but its convergence here is Monte Carlo-like, which reads as sampling in disguise.
- A strictly deterministic variant needs the small-D region resolved (exact integration over M as well) and a lower-input cubature without the 16-run design's bias.
