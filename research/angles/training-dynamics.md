# Training dynamics: explain the model by watching it form

> Watch structure form across the zoo's checkpoints, so each part of the explanation is tied to when and why training added it.
> This is ARC's "train and explain" and Cammarata's "watch neurons grow". First result: the skeleton is done by 2^24 and accuracy's last 15–20 points come after ([training.md](../findings/training.md)).

**Status:** active

## Why it could help the estimate
Phase 3 adds the accuracy that the legible skeleton doesn't explain. If the phase-3 changes are few or structured (one weight block, one mechanism), they name what the estimator must capture, and the 2^24 checkpoint is a simpler model to explain first.

## Next experiments
1. **Splice:** start from each seed's 2^24 weights, replace one block (W_oh; W_hh rows of the decodable core; the rest) with its 2^30 values, and measure the accuracy recovered.
2. **Error set over time:** rerun [error_set_dimension](../../experiments/error_set_dimension.py) per checkpoint. Does the share of error variance that low-dimensional features explain fall as accuracy rises?
3. **Seed 2's switch at 2^25:** which neurons change role, and does its error set differ from the other seeds'?

## Data
`data/checkpoints.npz` (from `python -m az.zoo`); `az.zoo.checkpoint(seed, n)` loads one. The example model has no checkpoints.
