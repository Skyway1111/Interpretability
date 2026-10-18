# The black-box finder scored once on the frozen violence family

> Milestone 2: the finder against cross-entropy, an MLP on one-hot slots and sampling, on the frozen family's exact tables.
> Designs settle on the 259,200-prompt tables first: the finder searches from the designed probes and estimates from
> uniform draws. The frozen family then scores every method once, GPT-2 and the 2B with the same committed code.
> Scores pending.

## The protocol
[llm_finder](../../experiments/llm_finder.py) scores the frozen family; the bar is `plan.md`'s milestone 2. Levels are
each model's own: the margins of its top 1e-2 to 1e-6 of the 10,000,000 prompts, the last holding 10. Search counts
distinct failures in 2,048 and 8,192 distinct prompts, mean of 4 seeds. Estimation is scored in expectation, each
seed's exact MSE given its proposals, 8 seeds a cell and 32 for cross-entropy, at the same budgets, both under 0.1% of
the family.

## The settled design
[llm_finder_settle](../../experiments/llm_finder_settle.py) compares the finder's warm starts on the 259,200-prompt
tables of GPT-2 and the 2B. The designed probes help search at small budgets and hurt estimation: the finder calibrates
its proposal law on a held-out fifth of what it has run, and a fifth drawn mostly from probes near one neutral frame
misrepresents the family. The finder therefore estimates from uniform draws.
