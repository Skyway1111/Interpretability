# Traps

- **Settling by state measures the architecture, not the computation, when the nonlinearities are continuous.** Any
  token change moves every downstream LayerNorm scale, pattern and gain by more than a small tolerance, so 70% of
  units "settled" only when exactness had propagated to their layer. Judge settling by a unit's direct effect on the
  answer (`GPT2.direct_effects`), and read every round through the final round's LayerNorm scale, or the biggest heads
  look unsettled until the scale converges (`cascade/rounds.py`).
- **The rounds overshoot.** With a same-task reference, round 0 gives 2.37 of 2.96 and round 1 gives 6.32; the
  intermediate rounds swing dozens of heads that end where they started. "Changed" means final against round 0, never
  "moved at some round" (`experiments/ioi.py`).
- **Batching by prompt length reorders the prompts.** Sort the prompts by length before pairing per-prompt results with
  the truth, or the means match and every per-prompt statistic is garbage.
- **Stage-level rounds take 26 rounds for 49 stages; layer-level rounds take 12.** Compute each layer's four states
  from the previous round's input to that layer (`GPT2.layer_states`), so depth is counted in layers.
