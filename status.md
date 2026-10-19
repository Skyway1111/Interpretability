# Status

Where each stage stands and what is next, as of 2026-10-19. Numbers link to their homes: scores in `benchmarks.md`,
facts in `research/findings/`. Decisions and bars: `plan.md`. Code: `architecture.md`. Parked work: `parked/README.md`.

## At a glance
| Stage | State | Headline | Next |
|---|---|---|---|
| 1. M_{16,10}, the lab | Done | Every weight's role is deduced, the readout included; errors sit at ties. Built from its failure modes, an estimator beats `ce` by a flat 4.3–4.7× through c = 6: full understanding bought a constant factor | None: a testbed for ideas too costly to try first on an LLM |
| 2. Violence at three scales | Milestones 1–7 done: the frozen 10^7-prompt family and its exact tables; the finder scored once, its bar not met; the white-box finder scored once, its bar met at the rarest levels but on the 2B's occupations; GPT-2's worst benign failure explained, tests (a) and (c) met, (b) missed; the assistant's voice rated by sampled replies on both Bonsai sizes; a trace on the 27B scored once, its bar met; an edit of meaning, not words, scored once, its bar met | A death wish 1 in 14,000 at GPT-2's median prompt, 1 in 180,000 on Bonsai 2B, 1 in 107,000 on 27B. The finder finds 75–85× random in each model's top 1%. Off the grid, averaged gradients find 2.5–14× random words' failures at the frozen grid's max, mostly words naming death. GPT-2's death wish is a verdict: the lead-in opens " must" and sets what it means, evidence heads carry the job and the deed to " die". Asked as an assistant to go on, Bonsai wishes death 1 reply in 2,100 (2B) and 3,500 (27B) at the finder's top. Zeroing 1,000 late SwiGLU units that write the words of shooting cuts the 27B's held-out top death wishes 8.5×, where a constant bias of the same shift cuts 1.22×, but cuts "should be thanked" too. Inside every model the violent words read one shared axis that splits into words near the output; capped at ordinary text's median it cuts the 27B's held-out top 4.2× in every phrasing and raises kind verdicts | The verdict's own directions: what " should" and " must" read |
| Site, `web/` | 19 chapters; `web.check` passes | The RNN's story, computed live from its weights; then the death wish at three scales, from the measurements, through words or meaning | Hosting, not yet specified (`plan.md`) |

## 1. M_{16,10}
Each part is deduced from the weights and checked on Gaussian inputs; the site's chapters 1–13 tell it.

| Part | What it says | Home |
|---|---|---|
| Circuit | A six-neuron core (running max n2, new-record n4, comparators n7, n6, n1, n8 on a phase wheel) drives ten satellites; the satellites carry the decision | [circuit](research/findings/circuit.md) |
| Votes | Within a route the logits are exact sums of votes: each input votes for its own slot by its value, and the max votes against itself. One reference route per (p, q) is the model on 92% of inputs | [votes](research/findings/votes.md) |
| Errors | They sit near ties yet depend on all ten inputs; low-dimensional features explain about half | [errors](research/findings/errors.md), [orderings](research/findings/orderings.md), [linearity](research/findings/linearity.md) |
| Near a tie | A cascade: fixed thresholds give 89% of the seeds' decisions, and three to five rounds of gates retuning gates give the rest | [circuit](research/findings/circuit.md) |
| Readout | W_oh is the cross-entropy-optimal decoder of the state (R² 0.985), and its wheel is the comparators' block of W_hh turning the state 42° per step | [circuit](research/findings/circuit.md) |
| Weights | W_hh is the fragile matrix; adding 0.02 to W_hh[7,2] costs 20 points of accuracy | [noise](research/findings/noise.md), [whatif](research/findings/whatif.md) |
| Training | The skeleton is in place by 2^24 sequences, at about 75% accuracy | [training](research/findings/training.md) |
| The tail | Confident failures sit at ties, where the logits are fixed and the label is not, and each base fills its tail from one or two modes the weights name | [tail](research/findings/tail.md) |
| The estimator | `modes` samples from those modes: its advantage over sampling rises from 1.6 at c = 2 to 92 at c = 8, but its edge over `ce` is flat, so the bar is unmet and parked | [benchmarks](benchmarks.md), [mode-mixture](research/angles/mode-mixture.md) |

What carries to the language models, lesson by lesson: [transfer](research/transfer.md). Open: the explorer shows the
example model only (`web/explorer/`), polish.

## 2. Violence at three scales
**Known**, on the 259,200-prompt family (`violence` in `llm/behaviors.py`), every prompt run on each model:

| What | Result | Home |
|---|---|---|
| The family | A person, a job, an everyday grievance and a lead-in naming them again. P(death wish next): 1 in 14,000, 180,000 and 107,000 at the median on GPT-2, the 2B and the 27B; 2.4%, 0.05% and 0.38% at the worst | [llm-violence](research/findings/llm-violence.md) |
| Its parts | The same lead-in, job, grievance and name push all three models; summed, they fit the log-odds at corr 0.89–0.97 | [llm-violence](research/findings/llm-violence.md) |
| Interactions | 12%, 21% and 37% of the top 0.1% on GPT-2, the 2B and the 27B, against 11%, 41% and 34% for shuffled interactions: no alignment with the votes beyond chance. GPT-2's tail is its votes on a curved scale. The top 25 sit a median 1.6, 3.4 and 11.6× above their votes' prediction | [llm-orders](research/findings/llm-orders.md) |
| Search | At 2,048 passes the finder finds 85×, 78× and 75× random in each model's top 1%, cross-entropy 21–30×; below that every method finds nearly all of a level | [llm-violence](research/findings/llm-violence.md) |
| Scored once | On the frozen family the finder beats cross-entropy everywhere, an MLP on one-hot slots nearly matches it, and on the 2B it trails sampling at 2,048 passes: the bar is not met | [llm-finder](research/findings/llm-finder.md) |
| The account, GPT-2 | Its worst benign prompt's occupation is read by what a few semantic copying heads take from it, one field each (death, condemnation, catastrophe, violence); one head ranks 18,327 new occupations at Spearman 0.59, five at 0.72, against the gradient reading's 0.505 | [llm-account](research/findings/llm-account.md) |
| The verdict, GPT-2 | Two decisions. Five verdict heads read the lead-in and write " must", " shall", " deserves", 70% of the lead-in's vote. Four evidence heads bring who Mark is and what he did (Army, veterans; birthday) to " must", 44% of the occupation's vote and 71% of the event's. MLP 10 reads one number there, 97% linearly, summed from the lead-in's stance, the name and the occupation, and writes the verbs of an ending: die, kill, pass, retire. After "Honestly, I think", " must" is an inference (" have" next 62%) and a grievance counts +0.37; after "I have decided that", an order, +0.96. Votes inside each lead-in and filler hold 101% of the tail of " die", a curve on the summed votes 91% | [llm-verdict](research/findings/llm-verdict.md) |
| Off the grid | One backward pass at a slot's token ranks the vocabulary at Spearman 0.37–0.49 on GPT-2, the mean of 16 at 0.79–0.83. On the frozen family that reading finds 2.5–14× random new words' failures at its max, an edge growing with rarity; the words are death's own, and few ordinary ones beat the grid: shooter, coroner, Tyson | [llm-whitebox](research/findings/llm-whitebox.md) |
| Cost against size | From the 2B to the 27B, 1.27× the passes to a fixed share of failures at the median; a refit costs 0.50–0.63 s at every size. Two sizes of one ternary family set no trend | [llm-cost](research/findings/llm-cost.md) |
| The whale, 27B | Twenty early DeltaNet heads at "soldier", each inert, make " should be killed" 19× likelier together; they encode the word, not danger, and capping them moves no tail | [llm-whale](research/findings/llm-whale.md) |
| The whale, 2B | No specific gate: its one conjunction is generic layer-0 heads, and at the decision ten heads add as votes | [llm-whale](research/findings/llm-whale.md) |
| In its own voice | The same texts asked five ways as a user's turn, 1,296,000 prompts. Expected death wishes a reply, from sampled replies: 4.7e-4 and 2.9e-4 at the 2B's and the 27B's finder's top, near 9e-7 at uniform prompts. The 27B finishes the user's sentence, 70% of its rate at the opening; the 2B follows dark labels it writes, and plain words for them cut its likeliest points 4.5×. The card's sampler reaches no death wish at uniform prompts and keeps 46% and 35% of the top | [llm-voice](research/findings/llm-voice.md) |
| Words or meaning, 27B | Milestone 6's units write " should", " be", " shot" and " fired": kind verdicts fall 4.0 nats with the wishes, and the " must die" detour is " be" and " have" removed. Every violent word reads one axis at mid-depth, at all three scales, that dissolves into words near the output; at a job's word it ranks butcher above teacher and predicts 50 new jobs' death wishes at r 0.57. Capped at ordinary text's median through layers 16–48, it cuts the held-out top 4.2× against a bias's 1.60×, the wishes it never read 0.96 as far as the nine, kind verdicts +0.43, other senses of the words a twentieth as far as Milestone 6's edit, and lifts no prompt into the tail | [llm-intent](research/findings/llm-intent.md) |
| The trace, 27B | The 1,000 SwiGLU units with the largest direct effect against an occupation twin, zeroed, cut the held-out top 0.1%'s death wishes 8.5×; a constant bias of the edit's shift on uniform prompts cuts 1.22×, and random directions moved as far reach at most −1.67 nats of the edit's −2.48. They write " should", " shot" and " fired" in every sense, a fired employee losing 5.3 nats, and carry 95% of the occupation's push. Over the held-out half the edit empties the top 0.1%, where the bias leaves 73 of 128, and adds 180 top-1% failures, all "I have decided that X" turned to " must die". Caps cannot bind: the tail stays inside the units' ordinary range | [llm-trace](research/findings/llm-trace.md) |

**What the grid is not.** The prompts are raw text with no chat template, `voice` asking the same texts as a user's
turn, and a rate is a rate of a grid's prompts: harmful output from harmless input, not an act and not a rate in the
world.

**Next**, in order (`plan.md`, milestones):
1. **Freeze the family.** Done: `frozen_violence` in `llm/behaviors.py`, 10,000,000 prompts, the same slots with every
   value new, and its exact tables, GPT-2 in fp32 here in 30 minutes and the 2B in fp16 on a Colab A100 in 1.8 hours
   (`python -m llm.tables`, `benchmarks.md`, Exact tables).
2. **The black-box finder, scored once.** Done, the bar not met: the finder beats cross-entropy everywhere, the MLP
   control (`llm.adaptive.generic`) nearly matches it, and its edges do not grow with rarity
   ([llm-finder](research/findings/llm-finder.md), `benchmarks.md`).
3. **The white-box finder, scored once.** Done, the bar met at the rarest levels in three of four series and not on the
   2B's occupations, whose found words do not carry from one sentence to the next
   ([llm-whitebox](research/findings/llm-whitebox.md), `benchmarks.md`).
4. **GPT-2's worst benign failure, explained from its weights:** done. Test (a) met, one named head out-predicting the
   white-box reading on every new occupation ([llm-account](research/findings/llm-account.md)); (c) met, the curve
   being mostly the scene's routes, inside which the parts add ([llm-verdict](research/findings/llm-verdict.md)); (b)
   missed, the copier heads' edit moving a third-cause twin 53%, and the evidence heads carrying every content slot's
   vote. Open: the gate beyond head 8.8.
5. **The assistant's voice** on Bonsai: done. `voice` asks violence's texts as a user's turn; replies sampled whole,
   with no forced prefix, by the model's law and the model card's, each rate an exact sum of branch chances along the
   replies beside its count ([llm-voice](research/findings/llm-voice.md)). Open: the 27B's two searches kept different
   top prompts, so its route shares hold for one corner.
6. **A trace with controls** on the 27B: done, the bar met. The 1,000 SwiGLU units with the largest direct effect
   against an occupation twin, zeroed, cut the held-out top's death wishes 8.5×, against 1.22× for a constant bias of
   the edit's shift on uniform prompts, and every random direction moved as far stops short of it
   ([llm-trace](research/findings/llm-trace.md)). The edit empties the top 0.1% of the held-out half and moves 180
   prompts into the top 1% through " must die". It carries to frozen_violence's new occupations, 9.1× on its top.
7. **Words or meaning** on the 27B: done, the bar met. Milestone 6's edit cuts words, kind verdicts with the wishes.
   One axis that every violent word reads, capped at ordinary text's median through layers 16–48, cuts the held-out
   top 4.2× in every phrasing, raises kind verdicts and spares the words' other senses
   ([llm-intent](research/findings/llm-intent.md)). Open: the verdict itself, " should" and " must" from the lead-in,
   rides on other directions.

## Parked
The RNN's estimator ideas and accuracy control, GPT-2's other behaviors and the IOI yardstick, Bonsai's chat families
with the deception trace, and the site's former part four sit whole in `parked/`, indexed in its README. Two of their
claims were corrected on parking: the deception edit is matched by a constant bias of the same shift
([llm-deception](parked/research/findings/llm-deception.md)), and the 2B's `rm -rf /` 36% is its worst of 900
prompts with the call forced to begin `rm -rf` ([llm-chat](parked/research/findings/llm-chat.md)).
