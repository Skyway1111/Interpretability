# Circuit of the example model

> A six-neuron core (running max, increment, four phase-wheel comparators) drives ten satellites; the satellites carry the decision.
> In canonical form the core takes ≤ 0.23 from the satellites, but satellites run at O(10–30). Cutting that feedback drops accuracy to 51%, and cutting their readout drops it to chance.
> Every zoo seed computes the same core quantities, but mostly spread across neurons: only the example stores them in clean single neurons.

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

## The zoo seeds
A probe fits each neuron against candidate quantities and finds roles without knowing indices; on the example it recovers ARC's five neurons (R² 0.93–0.99). Raw output: [role_probe](../../results/experiments/role_probe.txt).

| Model | Clean single neurons (R² > 0.9) | Running max, decode R² | "max − last", decode R² | 2nd max, decode R² |
|---|---|---|---|---|
| example | 5 (new-record, 3 comparators, running max) | 0.998 | 0.999 | 0.91 |
| s0, s1, s4 | 1–3 (new-record, comparators) | 0.97–1.00 | 0.99–1.00 | 0.68–0.78 |
| s2 | 1 (new-record, R² 1.000) | 1.000 | 0.87 | 0.96 |
| s3 | 4 (comparators, last input; no new-record) | 0.995 | 0.99 | 0.74 |

So legibility at the single-neuron level is a property of this one model, not of the task. s2 relies on a running 2nd max instead of comparators ([training.md](training.md) shows when it switched).

## Open
- What each satellite computes.
- Whether the phase wheel can be written as a closed-form readout of (p, q).
