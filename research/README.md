# Research map

> Start here: the question, where it stands, and an index of every angle and finding.
> Each linked file opens with its own summary; read past it only when you need the evidence.

**Question.** What does each neuron and weight of ARC's M_{16,10} do, how does it decide, and what does changing a weight do, stated mechanistically and well enough for a human to explore? ARC's bar, an accuracy estimate that matches sampling at equal ops on the noisy suite, is a yardstick ([prior-work.md](prior-work.md), terms in [notation.md](notation.md)).

**Where it stands.** The account has four parts, each deduced from the weights and checked on Gaussian inputs. A six-neuron core computes the running max, the increment, and comparators ([circuit.md](findings/circuit.md)). Every neuron is a place cell for when the max and the 2nd max arrived, its tuning the impulse response of the gated recurrence, and the readout turns those into votes: each input votes for its own position by its value, the max against itself; one reference route per (p, q) is the model on 92% of inputs ([votes.md](findings/votes.md)). Weight noise smooths each input's margin by a width the weights give, and which weights matter follows from 270 reference inputs ([noise.md](findings/noise.md), [whatif.md](findings/whatif.md)). ARC's bar is open. Stratified deterministic sampling, families enumerated and the top three stratified by their exact laws, sits at 0.26–0.75 of random sampling's MSE at every budget from 2.7e5 to 3e10 ops, and the last input integrated exactly on top ties it within its luck; it reads nothing from the weights and is the baseline a mechanistic estimate must beat, not one itself ([family-lattice](angles/family-lattice.md), [benchmarks.md](../benchmarks.md)). Along the line where only the 2nd max's value moves, the model has about five linear pieces and errs only at the two ends, the near-tie wedges, so that integral is exact for about six passes, though at equal ops it adds nothing. Without a lattice no rule beats sampling: the Gaussian-margin estimator reaches RMSE 0.0021 and needs fine cells, about 1e10 ops ([margin-gaussian](angles/margin-gaussian.md)). A designed-input estimator over the gaps loses at every budget by the bias the lower magnitudes set ([tie-wedge](angles/tie-wedge.md)), and the reference-route surrogate sits 0.1–0.3 below the zoo seeds' copies ([route-polytope](angles/route-polytope.md)).

**Frontier.**
- A mechanistic estimate that beats stratified sampling. Every route tried has a measured floor: the decision near a tie depends on the seven lower inputs through gate flips, 59–70% of the indicator's variance lies inside a (family, T, M) cell, and no rule over those seven inputs short of a spread point set tracks it ([margin-gaussian](angles/margin-gaussian.md), [family-lattice](angles/family-lattice.md)). The one deductive piece, the exact S-line, ties at equal ops. The four revivals named for it are closed by measurement: the error set inside a (family, record history) cell is not few polytopes but a non-convex union of over a hundred linear pieces ([exact-accuracy](angles/exact-accuracy.md)); merging routes to an error of 10^-3 needs over a million components ([route-mixture](angles/route-mixture.md)); no wedge law exists, since interior wrong intervals hold 1.5–3% of the error and the tie margin is not Gaussian over the lower inputs ([margin-gaussian](angles/margin-gaussian.md)); and no account in route features exists either, since inside a (family, T, M) cell S carries half the indicator's variance, the two largest lower inputs' slots and values explain 55–71% of the tie margin's swing, and the exact route about 60% ([errors](findings/errors.md)). Deduced from the weights instead of sampled, the account needs about four lower inputs exact, since the tie decision's bias falls 3× per input held exact, and adding their exact 1-D effects overstates the wedge depth by 2–16% ([additive-presumption](angles/additive-presumption.md)). The two levers left in the lattice's class are measured: the last input's exact sweep, a quarter of a pass for 45% of the variance, gains the size of a lattice shift and ties on the bench suite ([family-lattice](angles/family-lattice.md)); prefix-sharing trees are worth nothing. What a solution must do, each constraint pinned to a number, the three shapes it could take, and four more ideas costed out: [requirements.md](requirements.md).
- Why the readout rows take their shapes: the decoder of the age code, derived rather than read off.
- The near-tie residual as gate flips of the reference route. Its shape is measured: a cascade, with fixed thresholds on each input giving 89% of the seeds' decisions and three to five rounds of gates retuning gates giving the rest; the stations sit at the early steps, before the max arrives, and the first input's sign is the largest of them ([circuit](findings/circuit.md)). The explorer shows it for any input (`why this answer`).
- The explorer shows neurons, links, votes per input, what-if per weight, and the cascade behind an answer. Not yet: the zoo seeds, whose stations are satellites rather than the core.
- The cascade generalized to GPT-2 small on indirect-object identification, one round per layer with settle depths by direct effect: the sibling project `../Cascade` (its `results/ioi.txt`).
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
| [exact-accuracy](angles/exact-accuracy.md) | parked | Compute each base model's accuracy exactly, region by region: mechanistic, and it beats sampling outright above its cost. |
| [family-lattice](angles/family-lattice.md) | parked | Stratified deterministic sampling over families and the top three's laws: 0.3–0.6 of random sampling's MSE; the baseline, not an estimate. |
| [hermite-propagation](angles/hermite-propagation.md) | parked | ARC's random-MLP tool: its ReLU step assumes near-Gaussian pre-activations, but here they are kinked functions of few inputs. |
| [margin-gaussian](angles/margin-gaussian.md) | parked | Given the family and top three magnitudes, the margin is Gaussian over the lower inputs; the estimator reaches RMSE 0.0021, not sampling. |
| [order-exact-magnitude-quadrature](angles/order-exact-magnitude-quadrature.md) | parked | Accuracy = E over magnitude sets y of acc(y): orderings combinatorially, magnitudes by quadrature; acc(y) ≈ 1 off near-ties. |
| [quantization-tree](angles/quantization-tree.md) | parked | K deterministic atoms for the state, each new input integrated exactly in 1-D: error falls like K^(-1/t), not K^(-1/2). |
| [verification-bnb](angles/verification-bnb.md) | parked | Certify input boxes correct by bound propagation, split the rest: boxes straddling the 9-D boundary shrink like N^(-1/9). |
| [additive-presumption](angles/additive-presumption.md) | dead | Each lower input's exact 1-D effect on the tie margin, summed: the margin's law would be a convolution of seven exact laws. |
| [adf](angles/adf.md) | dead | Gaussian projections of the state smear exact zeros and exact linear relations, and the error compounds over 10 steps. |
| [advice-noise-kernel](angles/advice-noise-kernel.md) | dead | Reuse work done on a copy's base model and pay per copy only for the noise's effect: no cheap per-copy form follows the copy. |
| [exact-suffix](angles/exact-suffix.md) | dead | Correctness is piecewise constant along any line; integrating the last inputs or a great circle exactly is cheap, but what is left is not. |
| [low-dim-surrogates](angles/low-dim-surrogates.md) | dead | Every surrogate in natural low-dimensional coordinates misses accuracy by 2–5 points, exactly on the error set. |
| [region-enumeration](angles/region-enumeration.md) | dead | Linear regions are too many and too evenly weighted: the top 10^5 activation patterns cover only 56% of the mass. |
| [route-mixture](angles/route-mixture.md) | dead | Label splits alone give 3^10 components; with ReLU splits the mixture passes 2×10^5 components by step 3. |
| [route-polytope](angles/route-polytope.md) | dead | One linear route per (p, q) makes the accuracy a sum of polytope masses; measured first, it sits 0.09–0.30 below the zoo seeds' copies. |
| [spike-slab-mixture](angles/spike-slab-mixture.md) | dead | ADF keyed on the running top three and the activation pattern: the cells are few, but a Gaussian per cell loses the decision. |
| [tie-wedge](angles/tie-wedge.md) | dead | Gap density integrated over designed inputs; built and scored: it loses to sampling at every budget, by a bias the lower magnitudes set. |
| [value-sketch](angles/value-sketch.md) | dead | P(correct | the first t inputs) is exact for one input left, but near-binary in the state: no low-dimensional sketch holds it. |

### Findings
| Finding | Summary |
|---|---|
| [circuit](findings/circuit.md) | A six-neuron core (running max, increment, four phase-wheel comparators) drives ten satellites; the satellites carry the decision. |
| [errors](findings/errors.md) | Errors sit mostly near ties, yet depend on all ten inputs: low-dimensional features explain only about half of them. |
| [linearity](findings/linearity.md) | Locally linear, not low-dimensional: patterns stay diverse with the input ordering fixed, and no natural coordinates linearize margins. |
| [noise](findings/noise.md) | W_hh is the fragile matrix: N(0, 0.002²) noise costs 2–11 points of accuracy, while W_hi and W_oh shrug it off. |
| [orderings](findings/orderings.md) | At typical magnitudes the example model is exactly right on 3,627,397 of 3,628,800 orderings; nearly all its error comes from magnitudes. |
| [training](findings/training.md) | The skeleton is done by 2^24 sequences, at about 75% accuracy; the last 14–22 points come over the remaining 98% of training. |
| [votes](findings/votes.md) | Per route the logits are exact sums of votes: each input votes for its own slot by its value, except the max, which votes against itself. |
| [whatif](findings/whatif.md) | Accuracy hangs on a few recurrent weights into the comparators and the running max: a step of 0.02 on W_hh[7,2] costs 20 points. |
<!-- index:end -->
