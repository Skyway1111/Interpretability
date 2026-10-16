# Exact accuracy by deductive brute force

> Compute each base model's accuracy exactly, region by region: mechanistic, and it beats sampling outright above its cost.
> Feasibility depends on the region count, which is unknown (≥ 5.5×10^5 seen). It anchors the high-compute end of the MSE curve and gives a truth with no sampling error. ARC would not call it understanding: surprise grows with the region count.

**Status:** proposed

## Plan
1. Estimate the total number of regions from pattern-discovery curves (species-richness extrapolation on [accuracy_structure](../../results/experiments/accuracy_structure.txt)-style counts). Stop if above about 10^9.
2. Enumerate by exact 1-D sweeps through the network (find each breakpoint along a line), recursively over input dimensions, with GPU batching.
3. Measure each cell exactly: on an ordering cone, a Gaussian cone measure with few active facets.

## A cheaper route: exact accuracy of a state machine
`Learn2Fly/verify.py` (`prove`) searches a model's and a checker's states together, and returns the shortest counterexample, per-state invariants, and exact accuracy as a `Fraction` by counting paths. Written as a machine over rank events (new max, new 2nd max, neither), the six-neuron core has rational transition probabilities, because rank orders of i.i.d. inputs are uniform. That gives the skeleton's exact accuracy, a mechanistic baseline the satellites must then correct. `V3R1T4S/adderboard/submission/tiny2.py` (`prove`) adds the margin to the nearest readout breakpoint per region, which bounds how much W_hh noise each region survives. Paths are relative to `C:\Users\skywa\Desktop\claude-code`.

## Success criterion
Accuracy of `example` to 10^-6, at a stated op count. That count is the budget above which this estimator beats sampling.
