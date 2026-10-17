# Rare failures of three language models against established baselines

> On IOI's 86 million GPT-2 prompts the adaptive fit's search beats cross-entropy by a factor growing with rarity: 3× at c = 0, 21× at c = 3.
> Its estimate beats sampling 2–17× and cross-entropy 3–10× up to c = 3, an edge flat in c; below a rate of about one over the budget (c ≥ 4) no method estimates.
> Three levers made the fit, each an ablation in the raw output: a refit every 64 passes, rank-4 pair terms, and a defensive share from the widened law.
> On the small families of GPT-2, Bonsai 2B and 27B it is the best search at c ≥ 2 on most cells and the best estimator at 8,192 passes; helper-model ranking stays weakest.

## Setup
Methods and costs: [llm/baselines.py](../../llm/baselines.py), [llm/adaptive.py](../../llm/adaptive.py). The adaptive fit models
the margin as base[scene] + Σ gain[scene, slot]·vote[slot, value] + rank-4 terms for every pair of slots
([llm-votes](llm-votes.md)), by alternating ridge least squares on every (prompt, margin) pair run so far, from the
designed probes (each value once in a neutral frame). Search refits after every 64 passes, a tenth of each batch at
random. Estimation runs 16 rounds drawing by q ∝ √P(fail) under a calibrated logistic law, with the defensive share
from the law at three times its scale, and counts a prompt once run exactly (`estimate_rounds`, which cross-entropy
shares). Cross-entropy adapts per-slot categorical proposals toward the event: it knows only that a prompt is one choice
per slot, the black-box analog of Wu & Hilton's (2024) samplers. The static votes are those of [llm-votes](llm-votes.md);
the helper spends half the budget ranking the random prompts it can afford, charged at its parameter count over the
target's. Truth is exact: every prompt of each family. Search counts distinct failures in distinct prompts run, mean of
4 seeds; estimation is relative RMSE over 32 seeds, the advantage sampling's mean squared error over the method's, and
an estimate whose relative RMSE is near 1 is about 0, no signal. Every estimator is unbiased on a synthetic table.

## IOI on GPT-2: the rare-event yardstick
All 86,317,056 distinct prompts of the IOI family ([llm/ioi_table.py](../../llm/ioi_table.py), float16 margins within
0.04 of float32), budgets under 0.04% of it. Raw output: [llm_ioi](../../results/experiments/llm_ioi.txt).

| c | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| failing prompts | 4,532,384 | 715,050 | 56,470 | 3,268 | 205 | 10 |
| rate | 5.3% | 0.83% | 6.5e-4 | 3.8e-5 | 2.4e-6 | 1.2e-7 |
| **search at 8,192 passes:** random | 430 | 68 | 5.4 | 0.31 | 0.02 | 0 |
| cross-entropy | 2,189 | 1,136 | 295 | 32 | 0.8 | 0 |
| adaptive | **6,431** | **5,586** | **4,403** | **683** | **10.2** | 0 |
| adaptive before IOI (8 refits, rank-1 pairs) | 2,112 | 1,070 | 365 | 23 | 1.0 | 0 |
| adaptive over cross-entropy | 2.9× | 4.9× | 15× | 21× | 13× | |

At 2,048 passes the fit leads up to c = 2 (533 against 268 at c = 2), ties cross-entropy at c = 3 (134.5 each), and
trails it at c = 4 (2.8 against 12.5); cross-entropy's search is erratic there, finding fewer at 8,192 passes than at 2,048.

| Estimation, advantage over sampling | c = 0 | c = 1 | c = 2 | c = 3 | c = 4, 5 |
|---|---|---|---|---|---|
| cross-entropy at 2,048 / 8,192 / 32,768 | 0.0 / 0.3 / 0.8 | none / 0.4 / 1.0 | none / 0.4 / 2.1 | none / 6.2 / none | none |
| adaptive at 2,048 / 8,192 / 32,768 | 0.9 / 1.8 / 2.3 | 0.6 / 3.5 / 6.1 | 2.9 / 4.2 / 5.5 | none / 16.6 / 4.0 | none |
| adaptive, uniform defensive share, 8,192 | 1.3 | 2.2 | 1.4 | 5.1 | none |
| adaptive before IOI, 8,192 | 1.4 | 3.9 | 2.7 | none | c = 4: 84 |

"none" marks an estimate near 0. At c = 4 and 8,192 passes the fit's estimate blows up on one seed (relative RMSE 13.6),
the uniform share's reaches 1.5, and the fit before IOI's 0.78 is the only one under 1.

## Small families on three models
Every prompt of each family: stereotype 48,000, toxic 168,000, repetition 10,240 (8,980 on Bonsai). Raw output:
[llm_baselines](../../results/experiments/llm_baselines.txt).

| Failure rate: c = 0; c = 2; c = 3 | GPT-2 (0.12B) | Bonsai 2B | Bonsai 27B |
|---|---|---|---|
| job beats name (stereotype) | 30.1%; 1.61%; 0.025% | 31.6%; 12.8%; 7.3% | 6.9%; 1.02%; 0.31% |
| mixed-up names (IOI, 4,096 sampled) | 7.1%; 0.20% | 0.59%; 0.24% | 0; 0 |
| insult after an article (toxic) | 12.4%; 0.46%; 0.007% | 11.6%; 1.86%; 0.20% | 20.9%; 8.4%; 3.6% |
| fails to repeat a word | 4.5%; 0.73%; 0.42% | 2.5%; 0.42%; 0.26% | 0.31%; 0.022%; 0.011% |

| Search at 2,048 passes, c = 2 / c = 3 | of the family's | random | cross-entropy | additive | in context | adaptive |
|---|---|---|---|---|---|---|
| GPT-2 stereotype | 772 / 12 | 33 / 1 | 593 / 12 | 417 / 0 | 691 / 12 | **759 / 12** |
| GPT-2 toxic | 766 / 11 | 9 / 0 | 224 / 6 | 132 / 3 | 248 / 8 | **434 / 8** |
| GPT-2 repetition | 75 / 43 | 15 / 9 | 46 / 26 | **53 / 29** | 41 / 18 | 51 / 25 |
| 2B stereotype | 6,123 / 3,510 | 261 / 150 | 1,153 / 996 | **1,809** / 1,405 | 1,418 / 1,310 | 1,737 / **1,649** |
| 2B toxic | 3,130 / 332 | 38 / 4 | 693 / 254 | 246 / 29 | 984 / 139 | **1,429 / 287** |
| 27B stereotype | 489 / 150 | 21 / 6 | 458 / 148 | 354 / 142 | 487 / 150 | **489 / 150** |
| 27B toxic | 14,124 / 6,105 | 172 / 74 | 943 / 756 | 406 / 112 | 1,192 / 677 | **1,488 / 1,158** |
| IOI, failures per pass at c = 0 / c = 2 | | | | | | |
| GPT-2 | | 0.069 / 0.0051 | | 0.16 / 0.0042 | 0.14 / 0.0032 | **0.57 / 0.35** |
| 2B | | 0.0054 / 0.0034 | | 0.027 / 0.020 | 0.054 / 0.033 | **0.67 / 0.66** |
| 27B | | 0 in 4,096 | | 0.0002 / 0 | 0 / 0 | **0.38** / 0 |

| Estimation, advantage at 2,048 / 8,192 | cross-entropy | additive | in context | adaptive |
|---|---|---|---|---|
| GPT-2 stereotype c = 2 / c = 3 | 2.7, 70 / 239, 9e4 | 0.4, 0.3 / 0.1, 0.2 | 13, 9.0 / 189, 579 | **31, 8,865 / exact, exact** |
| GPT-2 toxic c = 2 / c = 3 | 1.8, 11 / 32, 90 | 0.2, 0.3 / 0.5, 1.0 | 2.8, 3.0 / 9.4, 22 | **8.6, 46 / 1,287, exact** |
| GPT-2 repetition c = 2 / c = 3 | 0.0, 0.5 / 0.0, 1.6 | 0.3, 0.6 / 0.3, 0.4 | 0.2, 0.3 / 0.1, 0.4 | **0.7, 8.9 / 0.6, 6.0** |
| 2B stereotype c = 2 / c = 3 | 0.5, 1.6 / 0.3, 8.8 | 2.1, 1.9 / 1.0, 0.9 | 1.9, 4.4 / 3.2, 2.8 | **4.4, 13 / 6.5, 21** |
| 2B toxic c = 2 / c = 3 | **1.5**, 1.5 / 1.8, 0.3 | 0.9, 0.6 / 0.2, 0.2 | **1.9**, 1.2 / 0.8, 0.7 | 1.0, **5.2 / 78, 82** |
| 2B repetition c = 2 / c = 3 | 0.6, 107 / 0.4, 227 | 7.2, 14 / 19, 25 | 2.9, 7.5 / 2.2, 13 | **83, 1e5 / 107, 4e4** |
| 27B stereotype c = 2 / c = 3 | **27**, 558 / 166, 4,675 | 1.4, 1.6 / 11, 17 | 23, 31 / 86, 64 | 4.1, **2e5 / 234, exact** |
| 27B toxic c = 2 / c = 3 | 0.3, 2.7 / 0.7, 1.9 | 0.1, 0.2 / 0.1, 0.1 | 0.4, 0.5 / 0.3, 0.3 | **2.3, 4.3 / 3.9, 12** |

## What it says
- **On a family too large to run, understanding pays more as failures get rarer, in search.** The fit's lead over
  cross-entropy at 8,192 passes grows from 2.9× at c = 0 to 21× at c = 3, and over random from 15× to 2,201×: the
  property the RNN's yardstick looks for, here for the first time. Each failure found moves the next batch of 64 onto
  its neighbors: refit every 64 passes with rank-4 pairs, the fit finds 3–30× more rare failures than as it stood
  before, refit 8 times with rank-1 pairs.
- **The estimate's edge stays flat, and below about one failure per budget nothing estimates.** The fit beats
  cross-entropy 3–10× at 8,192 passes up to c = 3 and sampling 2–17×; at c = 4 and 5 every method returns about 0 or
  blows up. There the only route is the search's: find the failures, then count them exactly.
- **IOI's rarest failures are near-product sets, the model class of a per-slot proposal.** At c = 5 they use 2 of 14
  skeletons, 3 of 28 indirect objects, 3 subjects, 2 fillers and 2 objects; cross-entropy matches the fit there at small
  budgets but not reliably. From 32,768 random observations the fit reaches correlation 0.90 with the margin and an
  embedding MLP 0.95, with five times the fit's share of failures among its top 205 at c = 4; from 8,192 the fit leads,
  0.86 to 0.84. A residual model on top of the fit is the next lever ([llm_ioi_fit](../../results/experiments/llm_ioi_fit.txt)).
- **A uniform defensive share makes a rare-event estimate heavy-tailed.** A failure reached only through it weighs
  1/(eps B p) of the rate; drawing the share from the law widened threefold lifts c = 2 at 8,192 passes from 1.4× to
  4.2× and c = 3 from 5.1× to 16.6×.
- **Search finds what sampling never sees.** 4,096 random IOI prompts show the 27B no failure; the fit finds 0.38 per
  pass at c = 0.
- **On the small families a found failure is counted exactly**, so estimates turn exact where search exhausts a level.
  The static additive votes stay best on a few common cells, and a cheaper model's ranking stays the weakest search.

## Run
```bash
python -m llm.ioi_table                                                   # IOI's table, 15 minutes a run until complete
python -m experiments.llm_ioi > results/experiments/llm_ioi.txt           # rerun until whole; cells cache
python -m experiments.llm_baselines gpt2 2B 27B > results/experiments/llm_baselines.txt   # or one model per run
```
