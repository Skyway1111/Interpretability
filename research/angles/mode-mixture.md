# Importance sampling over the failure modes

> Gap proposals per base and level, with exact angular densities: 1.72× sampling at c = 2, rising to 183× at c = 8.
> `az/estimators/modes.py` on `az/osp.py`. Each component is a mode of [tail.md](../findings/tail.md): orders (p, q, r), the 2nd largest's law, and the gaps to the max, to T and below T. Settled on the held-out suite, scored once on the bench suite. The T gap carries most of it; without it the advantage at c = 8 is 8.6.

**Status:** active

## Idea
The tail's modes are regions of the top three's positions, the 2nd largest value S, and the gaps around it ([tail.md](../findings/tail.md)). A gap proposal draws the order (p, q, r) from π, S ~ N(μ, σ²), M = S + τ_M|z|, T = S − τ_T|z|, and each lower input T − τ_i|z_i| with its own scale per position. The order holds by construction, so along a ray the density is exp(C − A r² + B r). The event is scale-free, so the estimator weights directions, and the angular density is closed form: e^C (2A)^−5 K9(B/√(2A)), K9 tabulated once. Small τ_M or τ_T put mass on the M-end or T-end wedge, μ < 0 with small τ_T and τ_i on the all-negative mode, and a large τ_i on one position on a dominant negative input.

The library is structure found on the base, never on a suite copy. For each base, `events()` pools the events at c = 2, 4, 6, 8 of 16 fresh noisy copies (noise seeds 9000 + base index, 3,000 events per copy and level). `library()` fits K = 8, 4, 4, 4 components per level by EM. A copy is matched to its base by its weights. The estimate is importance sampling from 0.2 of the nominal law plus the base's components, with level shares 0.6, 0.2, 0.1, 0.1. The weights follow the balance heuristic, so every point serves every level. Each component gets a fixed count of points from a randomly shifted Kronecker lattice, through inverse normal CDFs. A point costs 1.46 passes: the forward pass, 13 inverse CDFs, the shared gap statistics, and 20 component densities.

## Scores
Ops to 10% relative RMSE, and the advantage, sampling's ops over these ([benchmarks.md](../../benchmarks.md)):

| Suite | c = 0 | c = 2 | c = 4 | c = 6 | c = 8 |
|---|---|---|---|---|---|
| held-out, where the design was settled | 6.3e6; 0.36 | 3.9e7; 2.03 | 1.4e8; 7.64 | 2.9e8; 31.4 | 5.7e8; 99.5 |
| bench, scored once | 5.6e6; 0.41 | 4.3e7; 1.72 | 1.8e8; 5.77 | 2.8e8; 30.5 | 2.6e8; 183 |

Sampling's ops to 10% grow as 1/p, 650-fold from c = 2 to c = 8 on the bench suite. These grow 6-fold, so the advantage grows as the event gets rarer. At 1e10 ops the relative bias is at most 0.001 at every level.

## What carries it
Each row changes one part of the settled design, scored on the held-out suite by the harness ([modes_design](../../results/experiments/modes_design.txt)):

| Change | c = 2 | c = 4 | c = 6 | c = 8 |
|---|---|---|---|---|
| settled | 2.03 | 7.64 | 31.4 | 99.5 |
| T gap at the lower inputs' pooled scale | 0.51 | 1.41 | 5.51 | 8.62 |
| one lower-gap scale for all positions | 1.88 | 7.84 | 12.3 | 67.9 |
| independent draws instead of fixed counts and a lattice | 1.56 | 7.44 | 16.4 | 108 |
| K = 8 at every level | 1.68 | 9.36 | 22.9 | 110 |
| nominal share 0.1; 0.3 | 1.64; 1.88 | 7.79; 7.56 | 28.1; 31.9 | 104; 86.3 |

The T gap is the T-end wedge and the all-negative mode, where the lower inputs hug T. Without it the proposal is a two-gap law, and c = 8 drops elevenfold. A lower-gap scale per position is what lets one input dominate below zero. The lattice and fixed counts are worth 1.3× at c = 2 and 1.9× at c = 6; at c = 8 they are within noise. More components cost density evaluations at every point and pay only at the rarest levels.

## Limits
- **c = 2 is modest.** There the tail is the near-tie wedges at both ends, whose depth the lower inputs set through the margin at the tie, and noise moves them between orders. The library's orders are wrong for some copies: per sample, 0.6–6.2× against 3.0–7.6× with the copy's own orders ([tail.md](../findings/tail.md)).
- **The missed modes set a floor.** Events the components miss reach the estimate only through the nominal share, with weight up to 1/0.2. Past the 10% crossing, the relative RMSE falls more slowly than ops^−½ at c = 8, and at c = 6 on the held-out suite. From the 1e10 rows the advantage extrapolates to about 60 at c = 8 on the bench suite, and to about 15 at c = 6 on the held-out suite.
- **Its gain is a property of the base's library.** A noise-created mode that no fresh copy showed is covered only by the nominal share.

## Next
1. Each copy's own orders. The first stage's events, re-estimating only π smoothed toward the library, lift c = 2 from 0.6–4.4× to 2.0–6.5× per sample at 1,000 events. At c = 8 they overfit ([tail_orders](../../results/experiments/tail_orders.txt)). A predictor of π from the copy's weights would need no events: one forward pass per order at each component's typical point.
2. The exact S-line inside s2's top-tie component, 56–208× per line at four to seven passes ([tail-lines](tail-lines.md)).
3. More fresh copies per base, to lower the floor the missed modes set.
