# Circuit of the example model

> A six-neuron core (running max, increment, four phase-wheel comparators) drives ten satellites; the satellites carry the decision.
> In canonical form the core takes ≤ 0.23 from the satellites, but satellites run at O(10–30). Cutting that feedback drops accuracy to 51%, and cutting their readout drops it to chance.
> Every zoo seed computes the same core quantities, but mostly spread across neurons: only the example stores them in clean single neurons.
> On two-impulse inputs the readout is a 2-D phase code (positions at −45° steps in W_oh's top singular plane, the state on its position's angle), but on Gaussian inputs the decision is full-rank: the top two directions agree with the model only 37% of the time.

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

## The phase wheel
The top two singular directions of W_oh span a plane in state space; each position's readout row has an angle in it, and so does h_10. Two-impulse inputs are Keane's x_p = 2, x_q = 1, rest 0 ([prior-work.md](../prior-work.md)). Raw output: [readout_wheel](../../results/experiments/readout_wheel.txt).

| Fact | Number |
|---|---|
| Share of ‖W_oh‖² in the top plane: example, s0, s1, s2, s3, s4 | 0.78, 0.81, 0.72, 0.84, 0.74, 0.85 |
| Example: readout angle step per position, 0 → 7; then 7 → 9 | −46, −40, −52, −42, −41, −45, −53; +17, +9 |
| s0, s3, s4: step per position (a near-flip with drift); s1 alternates ±150; s2 has no clean wheel | −147 to −175 |
| Two-impulse inputs, mean \|state angle − readout angle of q\|: example, s0, s1, s2, s3, s4 | 22°, 34°, 40°, 52°, 31°, 25° |
| Two-impulse accuracy, same order | 1.00, 0.82, 0.83, 1.00, 1.00, 0.99 |

On two-impulse inputs, then, position is a phase read by matched filters. On Gaussian inputs it is not the decision. Raw output: [phase_plane](../../results/experiments/phase_plane.txt).

| Fact | Number |
|---|---|
| Agreement with the full model when W_oh is truncated to its top 1 / 2 / 3 / 4 singular directions, example | 0.20 / 0.37 / 0.45 / 0.46 (zoo seeds 0.15–0.49) |
| Plane vector of h_10 by exact per-input contribution: mean size of the 2nd max's part; of the other nine; of the sum | 5.5; 4.3; 2.5 |
| The other nine inputs' part along the 2nd max's: mean | −3.8 (they cancel most of it) |
| Variance of a step's push per unit input explained by its offset from q; by offset, side of p, and rank | 0.01; 0.14 |

So the plane vector is a small residual of large cancellations, and the decision uses all ten readout directions: the satellites, read at 1–7 but running at O(10–30), carry as much of every logit as the comparators do. Positions 8 and 9 fall off the wheel even on two-impulse inputs and lean on the increment neuron's vote.

## Open
- What each satellite computes is answered at the level of tuning: each is a place cell for the age of the max and of the 2nd max ([votes.md](votes.md)). Not yet: why the readout rows take the shapes they do.
- Which gate sequence after the 2nd-max event makes the two-impulse rotation 45° per step.
