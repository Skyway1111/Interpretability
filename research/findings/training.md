# How the circuit forms during training

> The skeleton is done by 2^24 sequences, at about 75% accuracy; the last 14–22 points come over the remaining 98% of training.
> All five zoo seeds go through the same three phases. So whatever explains the error set ([errors.md](errors.md)) was learned in phase 3, which is where to look.

## Evidence
Zoo seeds s0–s4, 12 checkpoints each; batch 1024, so 2^20 sequences = 1024 steps; LR warmup ends at 2^24. "Decode" = R² of reading the quantity linearly from all 16 neurons; "single" = best one-neuron fit ([role_probe](../../experiments/role_probe.py) method). Raw output: [core_emergence](../../results/experiments/core_emergence.txt).

| Phase | Fact | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|---|
| 1 | Accuracy at 2^22 (chance 0.1) | 0.421 | 0.533 | 0.441 | 0.455 | 0.496 |
| 1→2 | Running max, decode R² at 2^22 → 2^24 | .76→.97 | .80→.98 | .86→.99 | .71→.99 | .83→.98 |
| 2 | New-record, single R² at 2^22 → 2^23 | −.60→.90 | .75→.88 | −.52→.86 | never > .62 | .42→.89 |
| 2 | Accuracy at 2^24 | 0.752 | 0.744 | 0.726 | 0.765 | 0.741 |
| 3 | Accuracy at 2^30 | 0.910 | 0.881 | 0.949 | 0.932 | 0.890 |
| 3 | Largest change in core decode R² from 2^24 to 2^30 | .00 | .02 | .17 (switch) | .01 | .01 |

- **Seed 2 switches strategy at 2^25:** "max − last" decode drops 0.97 → 0.80 while "2nd max" rises 0.68 → 0.91. It finishes as the best seed.
- **Single neurons sharpen through phase 3 in s0:** "max − last" 0.73 → 0.91 and "max\x[-2] − last" 0.59 → 0.86.

## Open
- What changes in phase 3: which weight blocks carry the 14–22 points? Next: splice final weights into the 2^24 checkpoint block by block. [training-dynamics](../angles/training-dynamics.md)
- What gets phase 1 to 4–5× chance before any core quantity is readable.
