# What should transfer to transformers

> Four findings of this RNN stated as claims about GPT-2 small on IOI, each with the experiment that would falsify it.
> Claim 4, a mechanism-built proposal beating a generic one, is answered at the behavior level on IOI's 86 million prompts: the finder's lead over cross-entropy grows with rarity, 3.2× to 24× in search and 3.8× to 31× in estimation ([llm-baselines](findings/llm-baselines.md)).
> Claims 1 to 3 are parked: circuit-level IOI experiments that neither the explainer nor the failure finder needs.
> Claim 5 holds on both tracks: a prior from related models buys a constant factor, and the target model's own passes carry the rest; from GPT-2 to Bonsai 27B the passes to find a failure barely grow while a pass gets dearer ([llm-cost](findings/llm-cost.md)).

`llm/` runs GPT-2 small on indirect-object identification (IOI) with its nonlinearity states taken from a reference prompt, then retunes them round by round to the model's own pass (`llm/rounds.py`, results in [llm-cascade](findings/llm-cascade.md)). Each claim below names the quantity, the prediction, and the result that would kill it. The LLM track took the fourth claim to the level of prompt families, where the finder lives ([llm-failures](findings/llm-failures.md), [llm-baselines](findings/llm-baselines.md)); the first three stay as written, unrun, for whoever needs the circuit.

## 1. Exactness compounds geometrically
**Here.** With the k largest lower inputs exact and the rest through one route, the bias of the tie decision falls about 3× per input: +0.052, +0.023, +0.008, +0.003 for k = 0 to 3 on s0/0 ([lower_ranks](../results/experiments/lower_ranks.txt)).

**Claim.** In GPT-2 on IOI, run the k units with the largest change of direct effect on the model's own states and every other unit on the reference's. The mean error of the logit difference IO − S then falls by a constant factor per unit, units ranked by that change.

**Experiment.** `exact_units.py`: a unit mask in `llm/rounds.py`'s round 0, k = 0 to 30 heads, both references, 192 prompts. Fit log mean |err| against k. The claim dies if the fit is not linear: a cliff at the name movers and then a plateau, or a power law.

## 2. Summed single effects overstate the joint effect
**Here.** Adding each lower input's exact 1-D effect overstates the wedge depth by 2–16%. Where two inputs both lower the margin, their pairwise term is positive in 57% of pairs and adds back about a tenth of their sum: later components compensate ([additive-presumption](angles/additive-presumption.md)).

**Claim.** This is self-repair. Patch each IOI circuit head's states from the ABC reference into the model's run, one head at a time, and sum the changes of the logit difference. The sum exceeds the change from patching all of them at once by 10% or more, and the shortfall sits in heads downstream of the patched one: the backup and negative name movers.

**Experiment.** `self_repair.py`: the 14 circuit heads of [llm_cascade](../results/experiments/llm_cascade.txt), single and joint patches of their attention patterns, 192 prompts. Report the sum against the joint, and where the difference lands by head. The claim dies if the sum is within noise of the joint or below it.

## 3. Near-boundary decisions are cascades of stations
**Here.** Near a tie, fixed thresholds on each input give 89% of the seeds' decisions, and three to five rounds of gates retuning gates give the rest; the stations sit at the early steps ([circuit.md](findings/circuit.md)).

**Claim.** IOI prompts near the decision boundary need more rounds of retuning than prompts far from it, and the extra retuning sits in layers below the name movers.

**Experiment.** `boundary_rounds.py`: the cascade on prompts binned by the model's |IO − S|. The template set of `experiments/llm_cascade.py` stays positive on every prompt (mean 2.96, sd 1.12), so the near-boundary bin needs harder prompts: distractor names and longer fillers. Per bin, report the share of circuit heads that settle before their layer's bound and the count of heads outside the circuit that swing by more than 0.1 logits. The claim dies if both shares are flat across bins.

## 4. A mechanism-built proposal beats a generic one
**Here.** The modes estimator samples from the model's failure modes, found at ties where the logits are fixed and the label is not. Its advantage over sampling rises with c, and in expectation it beats Gaussians fitted to the same events by 4.3–4.7 through c = 6 and 7.0 at c = 8, the rise all from one base ([benchmarks.md](../benchmarks.md), [mode-mixture](angles/mode-mixture.md)).

**Claim.** The tie that fixes the margin has an attention analog. Where a name mover attends equally to the IO and S positions, its output is the mean of the two names' OV outputs, and one forward pass at that tie gives the logit difference the rest of the model falls back on. A proposal built from those ties beats a Gaussian-mixture proposal fitted to the same rare confident errors at every level.

**Experiment.** `rare_ld.py`: Gaussian noise of scale σ on the residual stream at the name positions. The event at level c is IO − S ≤ −c, with truth from 2^24 noise draws per prompt. The proposal is a mixture of mean shifts toward each circuit head's attention tie, plus a defensive share of the nominal noise. The control is a Gaussian mixture fitted by EM to the same events, the design of `az/estimators/ce.py`. Report ops to 10% relative RMSE against sampling and against the control at c = 0, 1, 2, 3. The claim dies if the tie proposal does not beat the control.

## 5. The target's own passes beat a prior from related models
**Here.** The modes library is fitted on 16 fresh noisy copies of each base, and on a held-out copy it is a constant factor: its relative variance per point at c = 8 is 224–14,968 where a matched proposal sits near 10. Refitting four components per level on the copy's own events lowers it 1.4–20×, and the copy's orders alone at most 2.7×. What the prior misses is the copy's own second tie mode, which carries 59–96% of the variance ([tail.md](findings/tail.md), What a library misses).

**There, already.** With no 27B pass, the 2B's margins rank the 27B's failures at AUC 0.82–0.91. As a prior they add at most 0.01 of AUC over 64 of the 27B's own passes ([llm-predict](findings/llm-predict.md)). The finder refits on every pass it runs, so it spends its budget where this says the information is.

**Claim.** The finder's cost grows with model size only through the price of a pass: the passes it needs to find a failure at a fixed rate stay within a constant factor from 2B to 27B, and its fit's cost does not depend on model size. Rarer failures in larger models (the 27B fails no IOI prompt in 4,096 random ones) cost passes as they would at any size.

**Tested.** Passes to the first 10 and 100 failures at each model's own top 1%, 0.1% and 0.01% of stereotype, toxic and violence, on GPT-2, Bonsai 2B and 27B ([llm-cost](findings/llm-cost.md)). The 27B needs 0.84–2.2 times the 2B's passes, 1.27 at the median, a power of 0.09 in the parameter count; a refit costs 0.50–0.63 s at every size, under the 27B's passes' time. The claim holds, with a mild rise on violence, the family whose tail grows most conjunctive with size.
