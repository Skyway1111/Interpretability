# Circuit of the example model

> A six-neuron core (running max, increment, four phase-wheel comparators) drives ten satellites; the satellites carry the decision.
> In canonical form the core takes ≤ 0.23 from the satellites, but satellites run at O(10–30). Cutting that feedback drops accuracy to 51%, and cutting their readout drops it to chance.
> Indices are the example model's; the zoo seeds are permuted copies of an unknown alignment.

## Evidence
Canonical form: neurons with |W_hi| > 0.5 rescaled to W_hi = ±1 ([notation.md](../notation.md)). Raw matrices: [canonical_form](../../results/experiments/canonical_form.txt).

| Part | Neurons | Role | Evidence |
|---|---|---|---|
| Running max | 2 | ≈ max(0, x_0…x_{t−2}) | ARC ([prior-work.md](../prior-work.md)) |
| Increment | 4 (input +1) | ≈ new max minus old; votes −51 against position 9 | canonical form |
| Comparators | 7, 6, 1, 8 (input −1) | leave-one-out max minus last input; readout rows are phase-shifted sinusoids over position (n7: −37, 6, 62, 96, 77, 12, −38, −71, −66, −50) | canonical form; ARC; Keane |
| Satellites | 0, 3, 5, 9–15 | driven by the core with weights 2–66; readout weights 1–7 | canonical form |

| Ablation | Accuracy | Raw output |
|---|---|---|
| Full model | 0.953 | [core_ablation](../../results/experiments/core_ablation.txt) |
| Zero satellite → core weights (all ≤ 0.23 canonical) | 0.508 | same |
| Zero satellite readout | 0.112 | same |
| Core only | 0.103 | same |

W_hh eigenvalue moduli 1.27, 1.17, 1.12 (complex pair), 0.90 (complex pair), …: expanding and rotating modes.

## Open
- What each satellite computes, and how the zoo seeds' neurons align with the example's.
- Whether the phase wheel can be written as a closed-form readout of (p, q).
