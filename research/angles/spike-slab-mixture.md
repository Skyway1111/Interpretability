# Spike-and-slab state mixture

> ADF keyed also on which neurons are active, so inactive ones stay exactly 0: fixes ADF's main failure, but cost is the risk.
> Only active neurons are Gaussian. Estimated cost: about 10^4–10^5 keys per step × about 3×10^4 ops per key-step, or 10^9–10^10 ops. Sampling reaches about 3×10^-4 RMSE there, so the slab approximation has to be that good.

**Status:** proposed

## Design
- Key = (p, q, 16-bit activation pattern at step t), with a Gaussian over the active coordinates plus (M, S).
- Each step: label-event truncations as in [adf](adf.md); split on uncertain pre-activation signs (sequential truncation, as in [route-mixture](route-mixture.md)); merge children by key.
- Count first how many keys carry mass > 10^-6 per step. That number alone decides feasibility.

## Success criterion
mse/samp < 1 at any budget on the σ = 0.002 suite. Before building it fully, check that per-key conditional means stay within 5% of Monte Carlo after 10 steps, where ADF is off by up to 2× ([adf_diagnosis](../../results/experiments/adf_diagnosis.txt)).
