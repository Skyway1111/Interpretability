# Research map

> Start here: the question, where it stands, and an index of every angle and finding.
> Each linked file opens with its own summary; read past it only when you need the evidence.

**Question.** What does each neuron and weight of ARC's M_{16,10} do, how does it decide, and what does changing a weight do, stated mechanistically and well enough for a human to explore? ARC's bar, an accuracy estimate that matches sampling at equal ops on the noisy suite, is a yardstick ([prior-work.md](prior-work.md), terms in [notation.md](notation.md)).

**Where it stands.** The skeleton is known: a six-neuron core, ten satellites, and a readout that stores the 2nd max's position as a phase in a 2-D plane ([circuit.md](findings/circuit.md)). Weight noise acts as a per-step bias of size σ‖h‖ ([noise.md](findings/noise.md)). No estimator beats sampling ([benchmarks.md](../benchmarks.md)); the residual is high-dimensional in input coordinates ([errors.md](findings/errors.md)), so the next place to look is the readout plane.

**Frontier.**
- The decision in the readout plane: is the residual a sum of per-rank pushes on the phase, and which gate sequence makes the 45° step?
- What-if for a weight: does a first-order margin model predict which inputs flip under weight noise, so every weight's effect has a closed form?
- What each satellite computes.
- Phase 3 rewrites recurrence and readout together; localizing it needs dense checkpoints ([training-dynamics](angles/training-dynamics.md)).

## How this tree works
- `findings/`: one topic per file. Measured facts, each row linking its raw output in `results/experiments/`.
- `angles/`: one estimator idea per file, with a status of active, proposed, parked, or dead, and the reason.
- Every file opens `# Title`, a blank line, then a `>` summary whose first line is its index entry below.
- Add a fact as a row in the topic's findings file, or start a new file when no topic fits. Add an idea by copying an angle file's header.
- Then run `python -m az.check --fix` to rebuild the index and check links, summaries, and size caps.

<!-- index:start -->
### Angles
| Angle | Status | Summary |
|---|---|---|
| [training-dynamics](angles/training-dynamics.md) | active | Watch structure form across the zoo's checkpoints, so each part of the explanation is tied to when and why training added it. |
| [agent-loop](angles/agent-loop.md) | proposed | Agents write structural claims about neurons as estimator code; `az.bench` keeps whatever lowers mse/samp. |
| [exact-accuracy](angles/exact-accuracy.md) | proposed | Compute each base model's accuracy exactly, region by region: mechanistic, and it beats sampling outright above its cost. |
| [spike-slab-mixture](angles/spike-slab-mixture.md) | proposed | ADF keyed also on which neurons are active, so inactive ones stay exactly 0: fixes ADF's main failure, but cost is the risk. |
| [hermite-propagation](angles/hermite-propagation.md) | parked | ARC's random-MLP tool: its ReLU step assumes near-Gaussian pre-activations, but here they are kinked functions of few inputs. |
| [order-exact-magnitude-quadrature](angles/order-exact-magnitude-quadrature.md) | parked | Accuracy = E over magnitude sets y of acc(y): orderings combinatorially, magnitudes by quadrature; acc(y) ≈ 1 off near-ties. |
| [quantization-tree](angles/quantization-tree.md) | parked | K deterministic atoms for the state, each new input integrated exactly in 1-D: error falls like K^(-1/t), not K^(-1/2). |
| [tie-wedge](angles/tie-wedge.md) | parked | Error mass as an integral over tie hyperplanes of margin / slope: continuous instead of an indicator, but still 9-D. |
| [verification-bnb](angles/verification-bnb.md) | parked | Certify input boxes correct by bound propagation, split the rest: boxes straddling the 9-D boundary shrink like N^(-1/9). |
| [adf](angles/adf.md) | dead | Gaussian projections of the state smear exact zeros and exact linear relations, and the error compounds over 10 steps. |
| [low-dim-surrogates](angles/low-dim-surrogates.md) | dead | Every surrogate in natural low-dimensional coordinates misses accuracy by 2–5 points, exactly on the error set. |
| [region-enumeration](angles/region-enumeration.md) | dead | Linear regions are too many and too evenly weighted: the top 10^5 activation patterns cover only 56% of the mass. |
| [route-mixture](angles/route-mixture.md) | dead | Label splits alone give 3^10 components; with ReLU splits the mixture passes 2×10^5 components by step 3. |

### Findings
| Finding | Summary |
|---|---|
| [circuit](findings/circuit.md) | A six-neuron core (running max, increment, four phase-wheel comparators) drives ten satellites; the satellites carry the decision. |
| [errors](findings/errors.md) | Errors sit mostly near ties, yet depend on all ten inputs: low-dimensional features explain only about half of them. |
| [linearity](findings/linearity.md) | Locally linear, not low-dimensional: patterns stay diverse with the input ordering fixed, and no natural coordinates linearize margins. |
| [noise](findings/noise.md) | W_hh is the fragile matrix: N(0, 0.002²) noise costs 2–11 points of accuracy, while W_hi and W_oh shrug it off. |
| [orderings](findings/orderings.md) | At typical magnitudes the example model is exactly right on 3,627,397 of 3,628,800 orderings; nearly all its error comes from magnitudes. |
| [training](findings/training.md) | The skeleton is done by 2^24 sequences, at about 75% accuracy; the last 14–22 points come over the remaining 98% of training. |
<!-- index:end -->
