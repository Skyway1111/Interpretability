# What the RNN taught, and what carried to the language models

> Six lessons of the 432-parameter RNN, each with its status on GPT-2 and Bonsai: two hold, three hold in part, one fails.
> Hold: the target's own passes beat a related model's prior, and a heavy-tailed estimator's realized score is a draw.
> In part: one read per slot value ranks unseen prompts but misses their rate; summed votes miss interactions; a gradient's reading leads random words more as failures get rarer.
> Fails on violence: errors at ties need an answer that jumps. A mechanism, a few named heads, out-predicts the gradient on new words in one sentence.

## 1. Errors sit where the answer jumps
**RNN.** The 2nd argmax jumps at every tie between two inputs, and a smooth network must err next to each one: the
errors hug the tie planes ([errors](findings/errors.md), [tail](findings/tail.md)). The planes come from the task; the
weights set how wide the sliver of errors is and which ties carry the confident tail.
**Language models.** Violence has no answer that jumps: its margin is a log-odds over a grid, and its analog is the
level set where the margin crosses c, which the finder models from margins. A behavior with two conflicting cues has a
tie, as stereotype's name against occupation ([llm-failures](../parked/research/findings/llm-failures.md), parked).
**Status:** fails on violence as a mechanism.

## 2. One pass at a tie reads every label's margin
**RNN.** At a tie the logits are fixed and the label is not, so one forward pass gives each label's margin
([tail](findings/tail.md)).
**Language models.** One probe per slot value in a neutral frame plays that part, and the finder starts from them. On
Bonsai a probe per new value lifts the ranking of prompts holding it from AUC 0.88–0.90 to 0.93–0.94, but their rate
stays about 40% off: a value read where it does not act can mislead ([llm-predict](../parked/research/findings/llm-predict.md), parked).
**Status:** carries for where, not for how often.

## 3. Summed one-input effects miss the interactions
**RNN.** Summed exact one-input effects overstate the tie decision's wedge depth by 2–16%; later components compensate
([additive-presumption](../parked/research/angles/additive-presumption.md), parked).
**Language models.** Summed slot votes fit violence's log-odds at corr 0.89–0.97, and the interactions take 12–37% of
the top 0.1%. Against shuffled interactions they line up with the votes beyond chance in stereotype, not in violence
([llm-orders](findings/llm-orders.md)). The 27B rebuilds a decision when its top units are zeroed
([llm-deception](../parked/research/findings/llm-deception.md), parked). On violence it rebuilds about half: the
direct effects of 1,000 SwiGLU units ranked against an occupation twin predict a shift of −5.21 on the top, and zeroing
them moves it −2.79 ([llm-trace](findings/llm-trace.md)). Part of that rebuilding is the edit's own words: it removes
" be" and " have" after " must", and " die" rises with every other verb ([llm-intent](findings/llm-intent.md)). On GPT-2 the missing interactions are mostly a
route, as the RNN's votes add exactly within one ([votes](findings/votes.md)). The lead-in sets what " must" means, an
order or an inference, and votes cast per lead-in and filler fit " die" at R² 0.980 against 0.919 summed
([llm-verdict](findings/llm-verdict.md)).
**Status:** holds in part.

## 4. A proposal built from the mechanism beats a generic one by more as events get rarer
**RNN.** `modes` samples from the failure modes the weights name, and its advantage over sampling rises to 92 at
c = 8; but `ce`, Gaussians fitted to the same events, rises too, and the edge between them is flat at 4.3–4.7 through
c = 6 ([benchmarks](../benchmarks.md), [mode-mixture](angles/mode-mixture.md)). Full understanding bought a constant factor.
**Language models.** On IOI the finder's search lead over per-slot cross-entropy grows from 3.2× to 24× with rarity
([parked benchmarks](../parked/benchmarks.md)), but the finder reads margins, not weights; IOI chose its model class;
and per-slot cross-entropy cannot represent a conjunction. Off the violence grid a reading of the weights, gradients
averaged at 16 random words, finds 1× random new words' failures at the frozen grid's top 1e-3 and 2.5–14× at its max,
and beats a prior from embedding similarity alike ([llm-whitebox](findings/llm-whitebox.md)); but it reads the
margin's slope, not a mechanism, and its lead is bounded by how far a found word carries to other sentences.
In the worst benign prompt, an account of how the occupation reaches the decision, the values a few named heads copy
from it, ranks every new occupation at Spearman 0.59 with one head and 0.72 with five, where the gradient reading
ranks them at 0.505 ([llm-account](findings/llm-account.md)): understanding buys a better prediction of words nobody
wrote, measured in one sentence and not yet against rarity. On the 27B one direction read off the weights, the axis
every violent word reads, ranks 50 new jobs' death wishes at r 0.57 from each job's own word
([llm-intent](findings/llm-intent.md)).
**Status:** holds in part: a reading of the gradient leads by more as failures get rarer, and a mechanism adds to it.

## 5. The target's own passes beat a prior from related models
**RNN.** A library of failure modes fitted on fresh noisy copies is a constant factor on a held-out copy; refitting on
the copy's own events cuts its variance 1.4–20× ([tail](findings/tail.md)).
**Language models.** With no 27B pass the 2B's margins rank the 27B's failures at AUC 0.82–0.91, 64 of the 27B's own
passes rank better, and as a prior the 2B adds at most 0.01 ([llm-predict](../parked/research/findings/llm-predict.md),
parked). Passes to a fixed share of failures grow 1.27× from the 2B to the 27B at the median ([llm-cost](findings/llm-cost.md)).
**Status:** holds.

## 6. A heavy-tailed estimator's realized score is a draw
**RNN.** Over five seed salts the modes design's advantage spans 17–113 at c = 8; scored in expectation, from each
copy's exact mismatch, it has no luck in it ([TRAPS](../TRAPS.md)).
**Language models.** On IOI, realized scores over 32 seeds strayed up to 290× from their expectation
([parked benchmarks](../parked/benchmarks.md)).
**Status:** holds; the frozen violence family is scored in expectation.
