# Noise sensitivity and the suite

> W_hh is the fragile matrix: N(0, 0.002²) noise costs 2–11 points of accuracy, while W_hi and W_oh shrug it off.
> That fixes the benchmark noise at σ = 0.002 (ARC: "enough to significantly alter accuracy"). The suite spans 0.65–0.94, sd 0.065.

## Evidence
| Fact | Number | Raw output |
|---|---|---|
| Base accuracy example, s0, s1, s2, s3, s4 | 0.953, 0.910, 0.880, 0.949, 0.932, 0.890 | [noise_sensitivity](../../results/experiments/noise_sensitivity.txt) |
| σ = 0.002 noise, mean ± sd: example, s0, s1, s2, s3, s4 | 0.925±.016, 0.804±.038, 0.776±.053, 0.926±.009, 0.906±.009, 0.804±.031 | same |
| σ = 0.01 noise, mean: example | 0.64 | same |
| σ = 0.003 on W_hh only vs W_hi or W_oh only, example | 0.882 vs 0.953 | same |
| Suite (6 × 32 at σ = 0.002): mean, sd, min, max | 0.859, 0.065, 0.654, 0.945 | `python -m az.bench` (truth cache) |

## Consequences
- Any estimator for the noisy suite must use W_hh exactly ([CLAUDE.md](../../CLAUDE.md) invariant).
- A constant guess of the suite mean has RMSE 0.065, which sampling beats from about 8×10^4 ops ([benchmarks.md](../../benchmarks.md)).
