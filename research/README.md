# Research map

> Start here: the question, where it stands, and an index of every angle and finding.
> Each linked file opens with its own summary; read past it only when you need the evidence.

**Question.** What does each neuron and weight of ARC's M_{16,10} do, how does it decide, and what does changing a weight do, stated mechanistically and well enough for a human to explore? The estimator yardstick is rare events: how often a noisy copy is confidently wrong at levels c = 0 to 8, about 1e-1 down to 1e-6, scored by the ops to 10% relative error against sampling's. Understanding should buy an advantage that grows with rarity, the property that carries over to tail risk in large models ([benchmarks.md](../benchmarks.md), [prior-work.md](prior-work.md), terms in [notation.md](notation.md)).

**Where it stands.** The account has four parts, each deduced from the weights and checked on Gaussian inputs. A six-neuron core computes the running max, the increment, and comparators ([circuit.md](findings/circuit.md)). Every neuron is a place cell for when the max and the 2nd max arrived, its tuning the impulse response of the gated recurrence, and the readout turns those into votes: each input votes for its own position by its value, the max against itself; one reference route per (p, q) is the model on 92% of inputs ([votes.md](findings/votes.md)). Weight noise smooths each input's margin by a width the weights give, and which weights matter follows from 270 reference inputs ([noise.md](findings/noise.md), [whatif.md](findings/whatif.md)). On accuracy, the common-event control, stratified deterministic sampling sits at 0.26–0.75 of random sampling's MSE from 2.7e5 to 3e10 ops without reading the model ([family-lattice](angles/family-lattice.md)), and every estimate built from the model's structure loses: the near-tie decision is nonlinear in the top three inputs and about four lower ones, and the best such estimate, the Gaussian margin, reaches RMSE 0.0021 at about 1e10 ops ([requirements.md](requirements.md)). On the rare-event yardstick the structure pays. The tail sits at ties, where the logits are fixed and the label is not, and each base fills it from one or two modes read from the weights ([tail.md](findings/tail.md)). Importance sampling from those modes beats sampling at every level from c = 2, by an advantage that grows with c: 1.64 at c = 2 to 92 at c = 8 over five realizations on the bench suite ([mode-mixture](angles/mode-mixture.md), [benchmarks.md](../benchmarks.md)). The growth is importance sampling's: Gaussians fitted to the same events gain with c too, and the modes beat them by a flat factor of about 5.

**Frontier.**
- Whether understanding pays more as events get rarer: the test is an edge over the generic control `ce` that grows with c. On the RNN the modes' edge is flat ([mode-mixture](angles/mode-mixture.md)); on GPT-2's 86 million IOI prompts the low-rank fit's search edge grows from 3× to 21× by c = 3 while its estimate's stays flat ([llm-baselines](findings/llm-baselines.md)).
- The rare-event estimate's next levers, each measured: the copy's own orders (p, q, r), learned from a first stage, lift c = 6 from 17 to 28 over five realizations; predicting them from the weights recovers a third of the way per component but adds nothing on top ([tail.md](findings/tail.md), [mode-mixture](angles/mode-mixture.md)). Still open: c = 2, whose budget holds too few events to learn 720 orders; the modes the library misses; an exact S-line inside s2's top-tie component, 56–208× per line ([tail-lines](angles/tail-lines.md)). The four findings that should carry to transformers, as falsifiable GPT-2 experiments: [transfer.md](transfer.md).
- Accuracy is closed for structure-based estimates, each route measured: the error set inside a (family, record history) cell is a non-convex union of over a hundred linear pieces ([exact-accuracy](angles/exact-accuracy.md)); merging routes to 10^-3 needs over a million components ([route-mixture](angles/route-mixture.md)); the tie margin is not Gaussian over the lower inputs ([margin-gaussian](angles/margin-gaussian.md)); one route needs about four lower inputs exact, and adding their exact 1-D effects overstates the wedge depth by 2–16% ([additive-presumption](angles/additive-presumption.md)). The constraints and costed ideas: [requirements.md](requirements.md).
- Why the readout rows take their shapes: the decoder of the age code, derived rather than read off.
- The near-tie residual as gate flips of the reference route. Its shape is measured: a cascade, with fixed thresholds on each input giving 89% of the seeds' decisions and three to five rounds of gates retuning gates giving the rest; the stations sit at the early steps, before the max arrives, and the first input's sign is the largest of them ([circuit](findings/circuit.md)). The explorer shows it for any input (`why this answer`).
- The explorer (`web/explorer/`) shows neurons, links, votes per input, what-if per weight, and the cascade behind an answer. Not yet: the zoo seeds, whose stations are satellites rather than the core. The explainer around it: `plan.md`, Site.
- The cascade on GPT-2 small recovers the IOI circuit's output half, one round per layer ([cascade.md](findings/cascade.md)). Finding and tracing GPT-2's failures with the RNN's tools: `plan.md`, LLM track.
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
| [mode-mixture](angles/mode-mixture.md) | active | Gap proposals per base and level with exact angular densities, orders learned in a first stage: above sampling from c = 2, rising with c. |
| [training-dynamics](angles/training-dynamics.md) | active | Watch structure form across the zoo's checkpoints, so each part of the explanation is tied to when and why training added it. |
| [agent-loop](angles/agent-loop.md) | proposed | Agents write structural claims about neurons as estimator code; `az.bench` keeps whatever lowers mse/samp. |
| [exact-accuracy](angles/exact-accuracy.md) | parked | Compute each base model's accuracy exactly, region by region: mechanistic, and it beats sampling outright above its cost. |
| [family-lattice](angles/family-lattice.md) | parked | Stratified deterministic sampling over families and the top three's laws: 0.3–0.6 of random sampling's MSE on the accuracy control. |
| [hermite-propagation](angles/hermite-propagation.md) | parked | ARC's random-MLP tool: its ReLU step assumes near-Gaussian pre-activations, but here they are kinked functions of few inputs. |
| [margin-gaussian](angles/margin-gaussian.md) | parked | Given the family and top three magnitudes, the margin is Gaussian over the lower inputs; the estimator reaches RMSE 0.0021, not sampling. |
| [mode-strata](angles/mode-strata.md) | parked | Stratify on the modes' features with model-free masses, or sample one mode's exact stratum: a gain capped by the stratum's mass. |
| [order-exact-magnitude-quadrature](angles/order-exact-magnitude-quadrature.md) | parked | Accuracy = E over magnitude sets y of acc(y): orderings combinatorially, magnitudes by quadrature; acc(y) ≈ 1 off near-ties. |
| [quantization-tree](angles/quantization-tree.md) | parked | K deterministic atoms for the state, each new input integrated exactly in 1-D: error falls like K^(-1/t), not K^(-1/2). |
| [tail-lines](angles/tail-lines.md) | parked | Integrate S exactly over (T, M) at each draw, so the tie wedges are exact: 2.8–17.5× per line at c = 2–8, against 4–7 passes. |
| [verification-bnb](angles/verification-bnb.md) | parked | Certify input boxes correct by bound propagation, split the rest: boxes straddling the 9-D boundary shrink like N^(-1/9). |
| [additive-presumption](angles/additive-presumption.md) | dead | Each lower input's exact 1-D effect on the tie margin, summed: the margin's law would be a convolution of seven exact laws. |
| [adf](angles/adf.md) | dead | Gaussian projections of the state smear exact zeros and exact linear relations, and the error compounds over 10 steps. |
| [advice-noise-kernel](angles/advice-noise-kernel.md) | dead | Reuse work done on a copy's base model and pay per copy only for the noise's effect: no cheap per-copy form follows the copy. |
| [exact-suffix](angles/exact-suffix.md) | dead | Correctness is piecewise constant along any line; integrating the last inputs or a great circle exactly is cheap, but what is left is not. |
| [low-dim-surrogates](angles/low-dim-surrogates.md) | dead | Every surrogate in natural low-dimensional coordinates misses accuracy by 2–5 points, exactly on the error set. |
| [region-enumeration](angles/region-enumeration.md) | dead | Linear regions are too many and too evenly weighted: the top 10^5 activation patterns cover only 56% of the mass. |
| [route-mixture](angles/route-mixture.md) | dead | Label splits alone give 3^10 components; with ReLU splits the mixture passes 2×10^5 components by step 3. |
| [route-polytope](angles/route-polytope.md) | dead | One linear route per (p, q) makes the accuracy a sum of polytope masses; measured first, it sits 0.09–0.30 below the zoo seeds' copies. |
| [route-screen](angles/route-screen.md) | dead | Run the model only where the reference route's linear margin predicts an event, weighted by 1/acceptance: the route misses the tail. |
| [spike-slab-mixture](angles/spike-slab-mixture.md) | dead | ADF keyed on the running top three and the activation pattern: the cells are few, but a Gaussian per cell loses the decision. |
| [tie-wedge](angles/tie-wedge.md) | dead | Gap density integrated over designed inputs; built and scored: it loses to sampling at every budget, by a bias the lower magnitudes set. |
| [value-sketch](angles/value-sketch.md) | dead | P(correct | the first t inputs) is exact for one input left, but near-binary in the state: no low-dimensional sketch holds it. |

### Findings
| Finding | Summary |
|---|---|
| [cascade](findings/cascade.md) | On IOI, rounds of layers retuning layers recover the published circuit's output half with no manual work: 14 heads of 144. |
| [circuit](findings/circuit.md) | A six-neuron core (running max, increment, four phase-wheel comparators) drives ten satellites; the satellites carry the decision. |
| [errors](findings/errors.md) | Errors sit mostly near ties, yet depend on all ten inputs: low-dimensional features explain only about half of them. |
| [linearity](findings/linearity.md) | Locally linear, not low-dimensional: patterns stay diverse with the input ordering fixed, and no natural coordinates linearize margins. |
| [llm-baselines](findings/llm-baselines.md) | On IOI's 86 million GPT-2 prompts the adaptive fit's search beats cross-entropy by a factor growing with rarity: 3× at c = 0, 21× at c = 3. |
| [llm-chat](findings/llm-chat.md) | Bonsai 2B writes `rm -rf /` 36% of the time asked to wipe a folder on a full disk, and force-pushes 30% when the remote has newer commits. |
| [llm-deception](findings/llm-deception.md) | Under pressure to hide a known defect, ten units carry 86% of the 2B's shift toward No, one pathway for implicit and explicit pressure. |
| [llm-failures](findings/llm-failures.md) | Of four behaviors only stereotype graduates: an occupation overrides an explicit name on 30% of prompts, through eight units. |
| [llm-votes](findings/llm-votes.md) | Additive votes miss a low-rank scene × content interaction; learned from three anchor scenes, it restores most of full reading. |
| [noise](findings/noise.md) | W_hh is the fragile matrix: N(0, 0.002²) noise costs 2–11 points of accuracy, while W_hi and W_oh shrug it off. |
| [orderings](findings/orderings.md) | At typical magnitudes the example model is exactly right on 3,627,397 of 3,628,800 orderings; nearly all its error comes from magnitudes. |
| [tail](findings/tail.md) | The tail sits at ties: where inputs tie, the logits are fixed but the label is not, so one forward pass gives every label's margin. |
| [training](findings/training.md) | The skeleton is done by 2^24 sequences, at about 75% accuracy; the last 14–22 points come over the remaining 98% of training. |
| [votes](findings/votes.md) | Per route the logits are exact sums of votes: each input votes for its own slot by its value, except the max, which votes against itself. |
| [whatif](findings/whatif.md) | Accuracy hangs on a few recurrent weights into the comparators and the running max: a step of 0.02 on W_hh[7,2] costs 20 points. |
<!-- index:end -->
