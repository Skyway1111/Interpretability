# The black-box finder scored once on the frozen violence family

> Scored once on 10^7 prompts, the finder beats cross-entropy everywhere, and an MLP on one-hot slots nearly matches it.
> Over the MLP it holds 1.4 to 4.1 times in estimation at 2,048 passes, 13 at GPT-2's rarest level, about 1 in search.
> Its estimation edge over cross-entropy grows with rarity on GPT-2, 40 to 8,770 times, but not on the 2B.
> On the 2B it trails sampling at 2,048 passes. The bar of plan.md's milestone 2 is not met.
> Settled first on the 259,200-prompt tables: the designed probes help the finder's search and hurt its estimation.

## The protocol
[llm_finder](../../experiments/llm_finder.py) scores the frozen family, raw output
[llm_finder](../../results/experiments/llm_finder.txt); the scores are `benchmarks.md`'s LLM yardstick, the bar
`plan.md`'s milestone 2. Levels are each model's own: the margins of its top 1e-2 to 1e-6 of the 10,000,000 prompts,
the last holding 10. Search counts distinct failures in 2,048 and 8,192 distinct prompts, mean of 4 seeds. Estimation
is scored in expectation, each seed's exact MSE given its proposals, 8 seeds a cell and 32 for cross-entropy, at the
same budgets, both under 0.1% of the family. One committed version of the code scored GPT-2 and the 2B.

## The settled design
[llm_finder_settle](../../experiments/llm_finder_settle.py), raw output
[llm_finder_settle](../../results/experiments/llm_finder_settle.txt), compares the finder's warm starts on the
259,200-prompt tables at 2,048 passes:

| Estimation, advantage over sampling | finder from probes | finder from uniform draws | MLP control |
|---|---|---|---|
| GPT-2, top 1e-2; 1e-3 | 9.8; 75 | 18.1; 219 | 18.4; 261 |
| 2B, top 1e-2; 1e-3 | 0.35; 1.06 | 0.78; 2.62 | 0.46; 1.31 |

In search the probes lead at 512 passes, 197 failures against 145 at the 2B's top 1e-3 and 24.8 against 18.0 at its top
1e-4, and every start finds about as many at 2,048. The finder calibrates its proposal law on a held-out fifth of what
it has run, and a fifth drawn mostly from probes near one neutral frame misrepresents the family. So the finder
searches from the probes and estimates from uniform draws.

## What the scores say
The finder dominates cross-entropy, whose per-slot laws cannot hold a conjunction: 2 to 9 times in search and up to
8,770 times in estimation. Against the MLP the gap is small. Both find 92 to 100% of the failures at the top 1e-4 and
rarer within 8,192 passes, so this family's tail lies within reach of any adaptive surrogate at under 0.1% of it. The
finder's low-rank terms buy 1.4 to 4.1 times in estimation at 2,048 passes and nothing once the MLP has
8,192, except at the rarest level, where the finder's estimate is 13 times the MLP's on GPT-2 at 2,048 passes and 5.3
times on the 2B at 8,192.

The margins explain the tie. Summed slot effects fit the log-odds at corr 0.89 to 0.97 on every model
([llm-violence](llm-violence.md)), and GPT-2's tail is its votes on a curved scale ([llm-orders](llm-orders.md)), which
an MLP on one-hot slots learns from uniform draws. The finder's structure adds a constant factor, as full understanding
did on the RNN, 4.3 to 4.7 times over cross-entropy ([mode-mixture](../angles/mode-mixture.md)), not an edge that grows.

The 2B is harder for every method. At 2,048 passes only the finder reaches sampling at the top 1e-2 and 1e-5, and none
does at the top 1e-3 or 1e-4. At 8,192 passes it clears sampling at every level, by 1 to 12% in the middle of the tail.
