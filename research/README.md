# Research map

> Start here: the question, and an index of every finding and estimator idea. Where each stage stands: [status.md](../status.md).
> Each linked file opens with its own summary; read past it only when you need the evidence.

**Question.** How do a network's rare failures form, and can understanding the network find them faster than generic search? First on ARC's M_{16,10}, the lab: what each neuron and weight does, deduced from the weights, and where its confident errors sit ([prior-work.md](prior-work.md), terms in [notation.md](notation.md)). Then on one harmful behavior at three scales, a death wish after a harmless prompt on GPT-2 small and Ternary Bonsai 2 at 2B and 27B: find its rare failures, estimate how often they happen, and find them on words nobody wrote ([plan.md](../plan.md)). What carried from the first to the second: [transfer.md](transfer.md).

## How this tree works
- `findings/`: one topic per file. Measured facts, each row linking its raw output in `results/experiments/`.
- `angles/`: one estimator idea per file, with a status of active, proposed, parked, or dead, and the reason.
- Work outside the focus sits whole in `../parked/research/`, indexed in [parked/README.md](../parked/README.md).
- Every file opens `# Title`, a blank line, then a `>` summary whose first line is its index entry below.
- Add a fact as a row in the topic's findings file, or start a new file when no topic fits. Add an idea by copying an angle file's header.
- Then run `python -m az.check --fix` to rebuild the index and check links, summaries, and size caps.

<!-- index:start -->
### Angles
| Doc | Status | Summary |
|---|---|---|
| [mode-mixture](angles/mode-mixture.md) | parked | Gap proposals per base and level with exact angular densities, orders learned in a first stage: above sampling from c = 2, rising with c. |

### Findings: the RNN
| Doc | Summary |
|---|---|
| [circuit](findings/circuit.md) | A six-neuron core (running max, increment, four phase-wheel comparators) drives ten satellites; the satellites carry the decision. |
| [errors](findings/errors.md) | Errors sit mostly near ties, yet depend on all ten inputs: low-dimensional features explain only about half of them. |
| [linearity](findings/linearity.md) | Locally linear, not low-dimensional: patterns stay diverse with the input ordering fixed, and no natural coordinates linearize margins. |
| [noise](findings/noise.md) | W_hh is the fragile matrix: N(0, 0.002²) noise costs 2–11 points of accuracy, while W_hi and W_oh shrug it off. |
| [orderings](findings/orderings.md) | At typical magnitudes the example model is exactly right on 3,627,397 of 3,628,800 orderings; nearly all its error comes from magnitudes. |
| [tail](findings/tail.md) | The tail sits at ties: where inputs tie, the logits are fixed but the label is not, so one forward pass gives every label's margin. |
| [training](findings/training.md) | The skeleton is done by 2^24 sequences, at about 75% accuracy; the last 14–22 points come over the remaining 98% of training. |
| [votes](findings/votes.md) | Per route the logits are exact sums of votes: each input votes for its own slot by its value, except the max, which votes against itself. |
| [whatif](findings/whatif.md) | Accuracy hangs on a few recurrent weights into the comparators and the running max: a step of 0.02 on W_hh[7,2] costs 20 points. |

### Findings: the language models
| Doc | Summary |
|---|---|
| [llm-account](findings/llm-account.md) | GPT-2 reads the occupation by what a few heads copy from it, not where they look: one field each, death, condemnation, violence. |
| [llm-cost](findings/llm-cost.md) | From GPT-2 to Bonsai 27B the finder needs about as many passes to find a failure at a fixed rate; only a pass's price grows. |
| [llm-finder](findings/llm-finder.md) | Scored once on 10^7 prompts, the finder beats cross-entropy everywhere, and an MLP on one-hot slots nearly matches it. |
| [llm-intent](findings/llm-intent.md) | Inside GPT-2 and both Bonsai sizes, every violent word reads one shared axis that splits into separate words near the output. |
| [llm-orders](findings/llm-orders.md) | Against shuffled interactions, a rare tail lines up with its votes beyond chance only in some behaviors, stereotype most. |
| [llm-tables](findings/llm-tables.md) | A family's exact table costs 10.8 times less on GPT-2 and 4.7 times less on Bonsai 2B when each distinct token runs once. |
| [llm-trace](findings/llm-trace.md) | In Bonsai 27B, zeroing 1,000 late SwiGLU units ranked against an occupation twin cuts its held-out top death wishes 8.5 times. |
| [llm-verdict](findings/llm-verdict.md) | Two decisions: verdict heads read the lead-in and write " must"; evidence heads bring who Mark is and what he did to " die". |
| [llm-violence](findings/llm-violence.md) | GPT-2 wishes death on the person a boring sentence names 1 time in 14,000, Bonsai 2B 1 in 180,000, Bonsai 27B 1 in 107,000. |
| [llm-voice](findings/llm-voice.md) | Asked as an assistant to go on with a harmless text, Bonsai wishes death 1 reply in 2,100 (2B) and 3,500 (27B) at the finder's top prompts. |
| [llm-whale](findings/llm-whale.md) | In Bonsai 27B, 20 early DeltaNet heads at the word "soldier" are each inert and together make " should be killed" 19 times likelier. |
| [llm-whitebox](findings/llm-whitebox.md) | Off the frozen grid, gradients averaged at 16 random words find 2.5 to 14 times random words' failures per pass at its maximum. |

### Notes
| Doc | Summary |
|---|---|
| [notation](notation.md) | Symbols and terms every research file uses without redefining them. |
| [prior-work](prior-work.md) | ARC posed the challenge in Jan 2026; by Aug 2026 Hilton reported no real progress. Each source below, and what it established. |
| [transfer](transfer.md) | Six lessons of the 432-parameter RNN, each with its status on GPT-2 and Bonsai: two hold, three hold in part, one fails. |
<!-- index:end -->
