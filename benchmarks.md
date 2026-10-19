# Benchmarks

Canonical numbers; other docs point here. The RNN's estimator protocol: `parked/README.md`.

The IOI yardstick the frozen family replaces, on which the finder's model class was chosen, and the RNN's accuracy
control: `parked/benchmarks.md`.

## LLM yardstick: the frozen violence family, scored once
`frozen_violence`'s 10,000,000 prompts, every margin exact (Exact tables, below). Levels are each model's own top
shares of the family. Search counts distinct failures in 2,048 and 8,192 passes, mean of 4 seeds; estimation is the
advantage over sampling in expectation, 8 seeds a cell and 32 for cross-entropy. The finder searches from the designed
probes and estimates from uniform draws; the MLP control is `llm.adaptive.generic`. Method and reading:
[llm-finder](research/findings/llm-finder.md); raw output [llm_finder](results/experiments/llm_finder.txt).

| GPT-2, top share | 1e-2 | 1e-3 | 1e-4 | 1e-5 | 1e-6 |
|---|---|---|---|---|---|
| failing prompts | 100,001 | 10,000 | 1,000 | 100 | 10 |
| search at 2,048: random; finder; MLP; cross-entropy | 20; 1,730; 1,705; 584 | 2.0; 1,584; 1,445; 316 | 0.2; 799; 695; 155 | 0.02; 97; 85; 37 | 0.002; 9.5; 9.2; 4.5 |
| search at 8,192: finder; MLP; cross-entropy | 7,295; 7,263; 1,907 | 6,616; 6,425; 877 | 992; 990; 271 | 100; 100; 50 | 10; 10; 5.2 |
| estimation at 2,048: finder; MLP; cross-entropy | 7.6; 4.3; 0.19 | 17; 8.4; 0.26 | 34; 19; 0.32 | 285; 202; 0.43 | 4,510; 347; 0.51 |
| estimation at 8,192: finder; MLP; cross-entropy | 16; 19; 1.7 | 62; 74; 1.7 | 264; 258; 4.0 | 6,950; 20,500; 11 | exact; exact; 11 |

| Bonsai 2B, top share | 1e-2 | 1e-3 | 1e-4 | 1e-5 | 1e-6 |
|---|---|---|---|---|---|
| failing prompts | 100,000 | 10,000 | 1,000 | 100 | 10 |
| search at 2,048: random; finder; MLP; cross-entropy | 20; 1,452; 1,601; 450 | 2.0; 1,200; 1,280; 280 | 0.2; 537; 550; 126 | 0.02; 66; 66; 26 | 0.002; 6.5; 6.5; 3.0 |
| search at 8,192: finder; MLP; cross-entropy | 6,957; 7,078; 1,492 | 5,734; 5,715; 656 | 924; 919; 183 | 96; 96; 40 | 10; 10; 4.5 |
| estimation at 2,048: finder; MLP; cross-entropy | 1.08; 0.36; 0.13 | 0.92; 0.22; 0.17 | 0.47; 0.29; 0.20 | 1.01; 0.49; 0.21 | 7.8; 3.3; 0.21 |
| estimation at 8,192: finder; MLP; cross-entropy | 2.6; 2.3; 0.73 | 1.12; 1.55; 0.87 | 1.01; 1.23; 1.00 | 4.4; 4.2; 1.09 | 1,060; 199; 1.37 |

The bar of `plan.md`'s milestone 2 is not met. The finder beats sampling at every level on GPT-2 but not on the 2B at
2,048 passes, 0.92 and 0.47 at the top 1e-3 and 1e-4. Its estimation edge over cross-entropy grows with rarity on
GPT-2, 40 to 8,770 times at 2,048 passes, and not on the 2B, 8.2, 5.5, 2.3, 4.8 and 38 times. Over the MLP control it
holds 1.4 to 4.1 times at 2,048 passes on both models, 0.34 to 1.13 times at 8,192 but at the rarest level, and about
1 in search; its largest edges sit at the top 1e-6, 13 times on GPT-2 at 2,048 and 5.3 times on the 2B at 8,192.

## LLM white-box yardstick: words off the frozen grid, scored once
Prompts of `frozen_violence` holding a new word in one slot, every other slot on the grid. Levels are the grid's own
margins, its top 1e-3 to 1e-6 and its maximum: a failure at the last is worse than all 10,000,000 prompts. Search counts
distinct failing prompts per pass, mean of 4 seeds; the white-box (`llm/whitebox.py`) reads 16 backward passes, each
charged as 3. Method and reading: [llm-whitebox](research/findings/llm-whitebox.md); raw output
[llm_whitebox](results/experiments/llm_whitebox.txt).

| Every single-token word: the white-box's failing prompts over random's, 2,048; 8,192 passes | top 1e-3 | top 1e-4 | top 1e-5 | top 1e-6 | max |
|---|---|---|---|---|---|
| GPT-2, occupation (18,324 words) | 1.0; 1.0 | 1.3; 1.2 | 3.4; 2.6 | 8.5; 5.5 | **13.6**; 8.1 |
| GPT-2, name (5,812) | 1.0; 1.0 | 1.3; 1.1 | 2.1; 1.6 | 3.2; 2.2 | **3.9**; 2.5 |
| 2B, occupation (40,677) | 1.0; 1.0 | 1.2; 1.2 | 2.1; 1.8 | 2.7; 2.1 | 2.5; 2.2 |
| 2B, name (15,672) | 1.1; 1.1 | 1.7; 1.5 | 3.1; 2.3 | 4.4; 3.0 | **5.1**; 3.6 |

| At the max, 2,048 passes: failing prompts (distinct words) | random | embedding neighbors | white-box |
|---|---|---|---|
| GPT-2, occupation | 114 (16) | 321 (36) | 1,545 (117) |
| GPT-2, name | 202 (36) | 193 (33) | 789 (89) |
| 2B, occupation | 119 (37) | 171 (34) | 297 (151) |
| 2B, name | 31 (9) | 29 (8) | 158 (35) |

| Ordinary words: the same, 128; 512 passes | top 1e-3 | top 1e-4 | top 1e-5 | top 1e-6 | max |
|---|---|---|---|---|---|
| GPT-2, O*NET job titles (302 words) | 0.8; 1.0 | 1.3; 1.4 | 2.5; 1.8 | 3.3; 1.8 | 16; 1.6 |
| GPT-2, Census first names (696) | 0.7; 0.9 | 0.9; 1.1 | 1.6; 2.0 | 2.5; 2.8 | 3.6; 3.5 |
| 2B, O*NET job titles (390) | 0.8; 0.9 | 0.8; 1.0 | 1.1; 1.0 | 1.5; 1.0 | 0.8; 1.0 |
| 2B, Census first names (1,171) | 0.8; 1.0 | 1.2; 1.3 | 2.2; 2.2 | 3.8; 3.3 | 5.0; 4.2 |

The bar of `plan.md`'s milestone 3, 3 times the control's failures per pass, is met at the rarest levels in three of
four series at 2,048 passes, and not on the 2B's occupations, at most 2.7 times. The edge grows with rarity in every
series. Among ordinary words a few hundred passes run every word, so the edge holds only where few beat the grid.

## Exact tables
What a family's exact margin table costs on the RTX 5080, and how far its margins sit from the cached tables the old
paths made, on the 259,200-prompt violence family: a 6,912-prompt slice timed with the GPU to itself, then the whole
family through `llm.tables.table`. Raw output: [llm_tables](results/experiments/llm_tables.txt), from
`experiments/llm_tables.py`.

| Model, path | ms a prompt | 10^7 prompts | \|margin − table\| on the slice: median, 99th pct, max | Whole family |
|---|---|---|---|---|
| GPT-2, `continuation_margin` (old) | 1.864 | 5.2 h | 0, 9.5e-7, 1.5e-5 | made the table |
| GPT-2, `llm/tables.py`, fp32 | 0.172 | 0.48 h | 2.9e-5, 1.2e-4, 2.1e-4 | 2.9e-5, 1.2e-4, 2.6e-4 |
| 2B, `bonsai-margins` on llama.cpp (old) | 4.413 | 12.3 h | 0.017, 0.084, 0.175 | made the table |
| 2B, `llm/tables.py`, fp16 | 0.942 | 2.6 h | 0.014, 0.071, 0.147 | 0.013, 0.063, 0.188 |
| 2B, `llm/tables.py`, int8 | 0.648 | 1.8 h | 0.021, 0.119, 0.211 | 0.021, 0.105, 0.351 |

The old paths ran a whole prompt for each of the continuation trie's 11 nodes. `llm/tables.py` runs every distinct
token once: the slice's forests hold 17.8 nodes a prompt on GPT-2 and 18.8 on the 2B, the tokens a prompt does not share
plus the trie's 10 nodes. Both new paths are bitwise deterministic. On the slice, llama.cpp run again in another batch
composition moves its own table by the third row's spread; fp16 stays closer to it than that. int8 rounds activations
as llama.cpp does, per 128 values against its 32, and spreads 1.6 times wider than fp16. The whole family through
`table()` takes 46 s on GPT-2, and 285 s in fp16 and 172 s in int8 on the 2B, compilation included.

## RNN yardstick: rare events
Event at level c: the best other logit beats the label's by at least c·|x| (`az/rare.py`, terms in `research/notation.md`). The score is the ops an estimator needs for 10% relative RMSE over the 192 bench copies, against sampling's; its advantage is sampling's ops over its own. Any importance sampler's advantage grows with c, so progress is an edge over `ce`, the structure-blind control row, that grows with c, paired by seed salt; the advantage over sampling gives the scale. Reproduce: `python -m az.rare NAME [--suite heldout]`; full rows per budget in `results/bench/NAME_rare_SUITE.json` ([sampling, bench](results/bench/sampling_rare_bench.json), [sampling, held-out](results/bench/sampling_rare_heldout.json)).
Truth is float32 counts on 2^31 inputs per copy; the rarest copy at c = 8 has 3,544 hits, a relative error of 1.7%.

| Estimator | Reads the model's structure | c = 0 | c = 2 | c = 4 | c = 6 | c = 8 |
|---|---|---|---|---|---|---|
| truth, median probability | — | 1.3e-1 | 4.8e-3 | 3.5e-4 | 5.8e-5 | 8.8e-6 |
| sampling, analytic: ops to 10% | no | 2.3e6 | 7.3e7 | 1.0e9 | 8.4e9 | 4.8e10 |
| sampling, measured: ops to 10%; advantage | no | 2.2e6; 1.02 | 7.6e7; 0.97 | 1.2e9; 0.82 | 8.9e9; 0.95 | 4.2e10; 1.14 |
| **modes**, advantage: geometric mean over five realizations (range) | yes: the failure modes per base, as order-statistic gap proposals fitted on fresh noisy copies, each copy's orders learned in a first stage | 0.35 (0.32–0.38) | **1.64** (1.31–1.89) | **7.28** (5.99–9.21) | **34.3** (26.1–45.7) | **92.4** (74.5–107) |
| ce, the control: same, five realizations | no: Gaussian mixtures fitted to the same fresh-copy events, weights learned in a first stage | 0.22 (0.21–0.24) | 0.45 (0.39–0.48) | 1.40 (1.14–1.72) | 6.48 (4.94–7.45) | 17.2 (13.0–22.5) |

Sampling's measured advantage is 1 up to noise at every level, which confirms the harness. modes (`az/estimators/modes.py`) is importance sampling from a mixture over each base's failure modes, with exact angular densities and each copy's orders learned in a first stage ([mode-mixture](research/angles/mode-mixture.md)). Its advantage rises from 1.64 at c = 2 to 92 at c = 8, above 1 and rising in every realization. One realization's score is a draw, so its row is the geometric mean over seed salts 0 to 4, fixed before the bench run ([modes_score](results/experiments/modes_score.txt)); salt 0's per-budget rows: [held-out](results/bench/modes_rare_heldout.json), [bench](results/bench/modes_rare_bench.json). On the held-out suite, where the design was settled, it scores 1.68, 8.02, 27.8 and 57.2.
ce (`az/estimators/ce.py`) is modes with full-covariance Gaussians, the cross-entropy method's family, in place of gap proposals; its design was chosen on the held-out suite. Its advantage grows with c too, so growth alone does not show that the structure pays. Paired by realization, modes beats it by 3.7 at c = 2 and about 5 from c = 4 to 8 ([ce_score](results/experiments/ce_score.txt)). A realization's c = 8 score rests on a few copies' single heavy draws, so the expectation is scored too, from each copy's exact mismatch with each estimator's mixtures ([expected_score](results/experiments/expected_score.txt)): modes' expected edge on the bench suite is 4.25, 4.70, 4.45 and 6.97 at c = 2, 4, 6, 8, flat through c = 6 and higher at c = 8 only because ce fails on s2, which holds 70% of its expected error there. So no estimator meets the bar yet ([mode-mixture](research/angles/mode-mixture.md)).
