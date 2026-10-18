# Predicting Bonsai's failures on prompts the finder never ran

> The finder's fit says where Bonsai fails on prompts it never ran: AUC 0.88 from 64 passes and 0.98 from 4,096, on both sizes.
> It does not say how often. Its own predicted rate loses to plain sampling on most cells sampling resolves, and overstates failures under 1% by 1.4–1.9×.
> On prompts holding a slot value it never ran, one probe per value lifts its AUC from 0.90 to 0.94 on the 2B; the rates stay about 40% off.
> With no 27B pass, the 2B's margins rank the 27B's failures at AUC 0.82–0.91. As a prior they add at most 0.01 of AUC over 64 of the 27B's own passes.

## Setup
[experiments/llm_predict.py](../../experiments/llm_predict.py), raw output [llm_predict](../../results/experiments/llm_predict.txt).
The truth is the cached whole-family tables of [llm-chat](llm-chat.md) and [llm-baselines](llm-baselines.md), so no model
runs. Units: the three base families and every chat branch with a level holding at least 10 failures at a rate under
half, 13 on the 2B and 14 on the 27B. The fit is the finder's (`LowRank`: rank 1, rank-4 pairs). It sees the designed
probes plus uniform random prompts up to B passes, B at most an eighth of the unit, over 8 seeds. Every score is on the
prompts it did not run. The plug-in rate counts the failures run, plus the fit's calibrated P(fail) (`log_prob`) summed
over the rest. Its advantage is sampling's mean squared error at B uniform passes over its own, counted only where
sampling expects at least 10 failures; below that, a near-zero estimate looks better than sampling ([TRAPS](../../../TRAPS.md)).

## Where, and how often
| Model, B | Cells | AUC, median | Top-K precision | Plug-in over truth | Plug-in vs sampling, where sampling resolves |
|---|---|---|---|---|---|
| 2B, 64 | 26 | 0.878 | 0.347 | 1.07 | 1.14× (wins 6 of 10) |
| 2B, 256 | 25 | 0.938 | 0.629 | 1.14 | 0.60× (3 of 15) |
| 2B, 1,024 | 18 | 0.975 | 0.664 | 1.01 | 0.67× (4 of 13) |
| 2B, 4,096 | 8 | 0.989 | 0.844 | 1.01 | 1.24× (4 of 7) |
| 27B, 64 | 16 | 0.886 | 0.470 | 1.14 | 1.52× (4 of 5) |
| 27B, 256 | 16 | 0.930 | 0.626 | 1.02 | 0.62× (3 of 10) |
| 27B, 1,024 | 13 | 0.954 | 0.620 | 1.02 | 0.67× (1 of 11) |
| 27B, 4,096 | 8 | 0.978 | 0.740 | 1.01 | 0.68× (0 of 8) |

Top-K precision is the share failing among the fit's top K unrun prompts, K being the true count there.

| Failure rate | B = 64 or 256: AUC (lowest); plug-in over truth | B = 1,024 or 4,096 |
|---|---|---|
| 10–50% | 0.912 (0.728); 1.04 | 0.974 (0.855); 1.00 |
| 1–10% | 0.925 (0.767); 1.20 | 0.979 (0.945); 1.07 |
| under 1% | 0.895 (0.507); 1.44 | 0.988 (0.872); 1.94 |

- **Where holds down to the rarest failures here.** From 1,024 passes the fit ranks failures under 1% at AUC 0.988.
- **The exception is a failure the passes never touch.** The 2B's wrong-tool branch at 64 passes covers 0.9% of its
  6,912 prompts, against rates of 0.4–0.6% at c ≥ 0. It sees no failure, ranks at chance (AUC 0.51–0.57), and predicts
  9–35% of the rate. At 256 passes its AUC is 0.88–0.96.
- **How often does not follow from where.** The plug-in loses to sampling in most cells sampling resolves, and the
  rarer the failure, the more it overstates it. A likely cause is the law's logistic tails: they keep a proposal from
  starving the prompts the fit misses (`log_law`), and they put probability mass on prompts far below the level. That
  suits proposing, not predicting. A rate should come from the finder's importance-sampled estimate
  (`estimate_rounds`), which is unbiased whatever the law.

## New slot values
Every fourth value of each content slot, counting from the neutral frame's, is new. The random passes avoid new
values, so the fit sees each one only through its designed probe, one pass in the neutral frame. "Blind" is the same
fit without those probes. Both are scored on the prompts holding a new value, the probes excluded.

| Model | Cells | AUC, one probe per value | AUC, blind | Rate rel RMSE, one probe | blind |
|---|---|---|---|---|---|
| 2B | 68 | 0.943 | 0.903 | 0.439 | 0.486 |
| 27B | 51 | 0.930 | 0.881 | 0.403 | 0.368 |

- **One read per new value, the tie-point read of [tail](../../../research/findings/tail.md), carries ranking to values never run.** It adds
  0.04–0.05 of AUC. The rest of the ranking comes from the slots the fit already knows.
- **It does not fix the rate.** A value read where it does not act can mislead. Deception's neutral frame has no
  incentive, and there the 2B never denies. The probed fit puts the new values' rate at 2.2–3.6× the truth, against
  1.5–3.6× for the blind fit ([llm_predict](../../results/experiments/llm_predict.txt), deception deny).

## The 2B as the 27B's prior
The 27B's margin is modelled as a + b × the 2B prior, fit on the 27B passes, plus the finder's fit to the remainder
(`LowRank.fit`, `off`). The prior is either the 2B's margin or the 2B's fit to its own whole table.

| B | AUC: 27B alone | 2B margin prior | 2B fit prior | 2B margin, no 27B pass | Rate rel RMSE: alone | 2B margin prior | 2B fit prior |
|---|---|---|---|---|---|---|---|
| 64 | 0.886 | 0.890 | 0.896 | 0.823 | 0.386 | 0.404 | 0.394 |
| 256 | 0.930 | 0.939 | 0.939 | 0.895 | 0.264 | 0.217 | 0.226 |
| 1,024 | 0.954 | 0.950 | 0.956 | 0.910 | 0.123 | 0.127 | 0.132 |
| 4,096 | 0.978 | 0.975 | 0.977 | 0.914 | 0.075 | 0.090 | 0.090 |

- **Where a small model fails says roughly where a large one does.** With no 27B pass at all, the 2B ranks the 27B's
  failures at AUC 0.82–0.91. The fit to the 2B's whole table does the same as its raw margins.
- **The 27B's own passes overtake it quickly.** 64 of them already rank better (0.886). The prior adds 0.004–0.01 of
  AUC at 64–256 passes, cuts the rate error at 256 passes from 0.26 to 0.22, and adds nothing from 1,024 passes on.

## What it says
- **For the track's goal, the fit answers where, from a few percent of a family. It does not answer how often.** A
  rate needs the unbiased estimate, which has been scored only on families it nearly exhausts ([llm-chat](llm-chat.md)).
  The test that settles how often is a family too large to enumerate ([status.md](../../../status.md), stage 3).
- **Everything here stays within designed families:** every prompt combines slot values someone wrote.

## Run
```bash
python -m experiments.llm_predict > results/experiments/llm_predict.txt   # 2 minutes; reads cached tables, runs no model
```
