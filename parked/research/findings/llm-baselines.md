# Rare failures of three language models against established baselines

> On IOI's 86 million GPT-2 prompts the finder's lead over cross-entropy grows with rarity, in search (3.2× to 24×) and in estimation.
> In expectation its estimate beats sampling 3.7× at c = 0 and 53–72× at c = 3–5 with 32,768 passes, while cross-entropy stays within 1–4.9× of sampling.
> The lever is the model: low-rank terms over every set of up to three slots plus a net for the conjunctions of more, where the rarest failures sit.
> Realized scores over 8–32 seeds strayed up to 290× from the expectation; the earlier flat edge was that noise. Small-family estimates below are still realized.

## Setup
Methods and costs: [llm/baselines.py](../../../llm/baselines.py), [llm/adaptive.py](../../../llm/adaptive.py). The finder on IOI
fits `Anova`: mu plus a rank-4 term for every set of up to three slots (one-slot terms are free votes), by a ridge solve per
slot per sweep, plus a net over the slot values (two hidden layers of 128) trained on what the terms leave. The small
families fit `LowRank`: base[scene] + Σ gain[scene, slot]·vote[slot, value] + rank-4 terms for every pair of content
slots ([llm-votes](llm-votes.md)). Either fits every (prompt, margin) pair run so far, from the designed probes (each
value once in a neutral frame). Search refits after every 64 passes, a tenth of each batch at random. Estimation runs 16
rounds drawing by q ∝ √P(fail) under a calibrated logistic law, with the defensive share from the law at three times
its scale, and counts a prompt once run exactly (`estimate_rounds`, which cross-entropy shares). Cross-entropy adapts
per-slot categorical proposals toward the event: it knows only that a prompt is one choice per slot, the black-box
analog of Wu & Hilton's (2024) samplers. On IOI its estimate mixes a tenth of the uniform law into its whole proposal
(`defend`). The static votes are those of [llm-votes](llm-votes.md); the helper spends half the budget ranking the
random prompts it can afford, charged at its parameter count over the target's. Truth is exact: every prompt of each
family. Search counts distinct failures in distinct prompts run, mean of 4 seeds. On IOI, estimation is scored in
expectation, from each seed's exact MSE given its proposals; on the small families it is the realized relative RMSE over
32 seeds. Every estimator is unbiased on a synthetic table, and the exact MSE matches the realized one there.

## IOI on GPT-2: the rare-event yardstick
Every method's search and estimate on all 86,317,056 distinct prompts, by level: [benchmarks.md](../../../benchmarks.md), LLM yardstick.
Where each model class ranks the failures from random observations: [llm_ioi_fit](../../results/experiments/llm_ioi_fit.txt).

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
- **On a family too large to run, understanding pays more as failures get rarer, in search and in estimation.** At
  8,192 passes the finder's search lead over cross-entropy grows from 3.2× at c = 0 to 24× at c = 3 and 19× at c = 4,
  and only the finder reaches c = 5. In expectation its estimate's edge at 32,768 passes grows from 3.8× at c = 0 to 31×
  at c = 3: the property the RNN's yardstick looks for.
- **The estimate's edge needs a budget that sees the tail.** At 2,048 passes every estimate is within 1.4× of sampling
  or below it, at 8,192 the finder's is 1.6–4.7×, and at 32,768 it rises from 3.7× at c = 0 to 72× at c = 5. A failure
  once run counts exactly, so an estimate that has found a cluster of rare failures stops paying variance for them.
- **The lever is the model of the margin.** On the same passes the low-rank fit, the finder before, estimates 2.3–22×
  at 32,768 passes, a fifth of the finder's at c = 3 and 4. From 262,144 random observations terms and net reach
  correlation 0.978 with the margin against the low-rank fit's 0.901. Every model class ranks rarer failures relatively
  nearer the top, so a fixed fit's 1/rank bound rises with c, for terms and net from 21× at c = 2 to 63× at c = 4
  ([llm_ioi_fit](../../results/experiments/llm_ioi_fit.txt)). The finder's own passes, concentrated where it expects
  failures, carry it further: 53× at c = 3 from 32,768 of them.
- **IOI's rarest failures are near-product sets, the model class of a per-slot proposal.** At c = 5 they use 2 of 14
  skeletons, 3 of 28 indirect objects, 3 subjects, 2 fillers and 2 objects. Cross-entropy's estimate climbs to 4.9×
  there at 32,768 passes, narrowing the finder's edge to 15×, and at 2,048 passes its search finds 12.5 failures at
  c = 4 to the finder's 1.5.
- **Scored by realized error, a heavy tail hides the expectation.** Cross-entropy with only per-slot defensive shares
  realizes 6.2× at c = 3 and 8,192 passes over 32 seeds and expects 0.022×: a failure every slot law has left weighs
  0.1^-7, and 32 seeds rarely draw it. A tenth of the uniform law in the whole proposal bounds every weight and lifts it
  to 0.33–0.85× at 8,192 passes. The fit's widened defensive share is within noise of a uniform one in expectation,
  1.5–3.1× against 1.5–3.8×.
- **Search finds what sampling never sees.** 4,096 random IOI prompts show the 27B no failure; the fit finds 0.38 per
  pass at c = 0.
- **On the small families a found failure is counted exactly**, so estimates turn exact where search exhausts a level.
  The static additive votes stay best on a few common cells, and a cheaper model's ranking stays the weakest search.
  Their estimation advantages are realized over 32 seeds, with cross-entropy's per-slot shares only.

## Run
```bash
python -m llm.ioi_table                                                   # IOI's table, 15 minutes a run until complete
python -m experiments.llm_ioi > results/experiments/llm_ioi.txt           # rerun until whole; cells cache
python -m experiments.llm_baselines gpt2 2B 27B > results/experiments/llm_baselines.txt   # or one model per run
```
