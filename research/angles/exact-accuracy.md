# Exact accuracy by deductive brute force

> Compute each base model's accuracy exactly, region by region: mechanistic, and it beats sampling outright above its cost.
> Feasibility depends on the region count, which is unknown (≥ 5.5×10^5 seen). It anchors the high-compute end of the MSE curve and gives a truth with no sampling error. ARC would not call it understanding: surprise grows with the region count.

**Status:** proposed

## Plan
1. Estimate the total number of regions from pattern-discovery curves (species-richness extrapolation on [accuracy_structure](../../results/experiments/accuracy_structure.txt)-style counts). Stop if above about 10^9.
2. Enumerate by exact 1-D sweeps through the network (find each breakpoint along a line), recursively over input dimensions, with GPU batching.
3. Measure each cell exactly: on an ordering cone, a Gaussian cone measure with few active facets.

## The state-machine route, and what replaced it
`Learn2Fly/verify.py` (`prove`) computes exact accuracy as a `Fraction` by counting a model's paths, but only for discrete inputs. A rank-event machine for this model's "skeleton" fails twice over: the six-neuron core alone scores chance ([circuit.md](../findings/circuit.md)), and decisions depend on magnitudes, not just order.
What does work exactly: the full model's accuracy over all 10! orderings of a fixed magnitude set, as a fraction certified against float rounding ([orderings.md](../findings/orderings.md)). Gaussian accuracy is that quantity averaged over magnitude sets, so exact accuracy now reduces to the magnitude integral: [order-exact-magnitude-quadrature](order-exact-magnitude-quadrature.md). `V3R1T4S/adderboard/submission/tiny2.py` (`prove`) adds per-region margins to the nearest readout breakpoint, a way to bound how much W_hh noise each region survives. Paths are relative to `C:\Users\skywa\Desktop\claude-code`.

## Success criterion
Accuracy of `example` to 10^-6, at a stated op count. That count is the budget above which this estimator beats sampling.
