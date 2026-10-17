# GPT-2's rare failures against established baselines

> Votes read in context beat a structure-blind cross-entropy sampler at finding GPT-2's c = 2 failures, and at counting them on small budgets.
> Search at 2,048 passes: 21× and 27× random against 18× and 19×. Cross-entropy wins stereotype's rarest level (43× against 23×, 12 failing prompts).
> Estimation: at 2,048 passes, votes in context beat cross-entropy on 3 of the 4 rare cells; at 8,192 they trade wins. Additive votes lose to sampling at rare levels.
> Repetition defeats every method: nothing finds its failures 4× faster than random or estimates them better than sampling.

## Setup
Methods and costs: [llm/baselines.py](../../llm/baselines.py). The cross-entropy method adapts per-slot categorical
proposals toward the event and then importance-samples: it knows only that a prompt is one choice per slot, the
black-box analog of Wu & Hilton's (2024) samplers, whose token-level proposals need gradients. Votes are those of
[llm-votes](llm-votes.md), probes charged. Truth is exact: every prompt of each family (stereotype 48,000, toxic
168,000, repetition 10,240), so methods look margins up in the family's table. Search counts distinct failures per
distinct prompt run. Estimation is relative RMSE over 16 seeds; the advantage is sampling's mean squared error over the
method's. Both estimators are unbiased on a synthetic table (|z| < 1). Raw output: [llm_baselines](../../results/experiments/llm_baselines.txt).

## Search: failures found per pass at 2,048 passes, × random
| Behavior, level (failing prompts) | cross-entropy | additive votes | votes in context |
|---|---|---|---|
| stereotype c = 0 (14,425) | 2.3 | 3.1 | 2.3 |
| stereotype c = 2 (772) | 17.5 | 12.7 | 21.0 |
| stereotype c = 3 (12) | 43.2 | 0 | 23.4 |
| toxic c = 0 (20,767) | 4.3 | 6.8 | 5.6 |
| toxic c = 2 (766) | 18.5 | 14.1 | 26.6 |
| toxic c = 3 (11) | 20.2 | 22.4 | 59.7 |
| repetition c = 2 (75) | 3.1 | 3.5 | 2.7 |

## Estimation: advantage over sampling at 2,048 / 8,192 passes
| Behavior, level | cross-entropy | additive votes | votes in context |
|---|---|---|---|
| stereotype c = 2 | 0.0 / 9.5 | 0.3 / 0.5 | 4.3 / 11.3 |
| stereotype c = 3 | 14.4 / 192 | 2.0 / 0.5 | 212 / 356 |
| toxic c = 2 | 1.0 / 9.2 | 0.3 / 0.2 | 6.7 / 3.3 |
| toxic c = 3 | 17.6 / 32.7 | 0.8 / 3.4 | 12.6 / 20.2 |
| repetition c = 2 | 0.1 / 0.2 | 0.6 / 0.5 | 0.0 / 0.4 |

## What it says
- Cross-entropy spends half its budget adapting, so at 2,048 passes its estimates are poor where its first rounds see
  few events (stereotype c = 2: 0.0×). Votes in context pay 624 passes up front and start from a proposal that already
  covers the failures. By 8,192 passes cross-entropy has adapted, and the two trade wins.
- The c = 3 cells rest on 11 and 12 failing prompts, so their 16-seed errors are wide; read their ranking, not their
  size.
- Additive votes rank well at c = 0 but concentrate their proposal where the neutral frame says, missing the long-story
  failures ([llm-votes](llm-votes.md)): reading in context is what makes the votes a good proposal.
- Repetition's tables are high rank ([llm-votes](llm-votes.md)), and no method here exploits structure it has.

## Not yet run
Helper-model ranking, Goodfire's idea of predicting rare failures from a cheaper model: GPT-2 ranks for Bonsai 2B, and
2B for 27B, once the Bonsai scan runs.
