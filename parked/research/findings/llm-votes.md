# Reading GPT-2's votes in context

> Additive votes miss a low-rank scene × content interaction; learned from three anchor scenes, it restores most of full reading.
> On stereotype, men's-name failure recall rises from 0.45 to 0.86 at 624 passes (every scene read: 0.95 at 3,540), and guided search at c = 2 from 10.4× to 16.2× random.
> The scene × value vote tables are near rank one for occupations (0.98 of variance), rank two for names, three to five for toxic, and high for repetition.
> IOI and repetition miss for other reasons: names interact with names, and the repeated word with its template, so scene-wise reading does not close them at this budget.

## The ladder
Each predictor of `llm/find.py` reads its own forward passes, never the prompts it ranks, and every pass is charged.
`additive` sums neutral-frame votes. `scene_gain` rescales them per scene from a base and two extreme probes per
content slot. `scene_lowrank` reads three anchor scenes in full, takes each slot's top value directions, and fits every
other scene's coefficients from 2 × rank probes. `scene_votes` reads every content value in every scene, the ceiling.
Scored on llm_scan's 16,384 random prompts per behavior; search at a budget of 2,048 passes over seeds 0 to 3
([llm_votes](../../results/experiments/llm_votes.txt)).

| Behavior, predictor | Passes | Corr. with margin | AUC at c = 2 | Guided search at c = 2, × random |
|---|---|---|---|---|
| stereotype, additive | 136 | 0.903 | 0.932 | 10.4 |
| stereotype, scene_gain | 436 | 0.949 | 0.985 | 14.7 |
| stereotype, scene_lowrank rank 1 | 624 | 0.969 | 0.992 | 16.2 |
| stereotype, scene_lowrank rank 3 | 1,148 | 0.984 | 0.994 | 14.8 |
| stereotype, scene_votes | 3,540 | 0.995 | 0.998 | over budget |
| toxic, additive | 69 | 0.813 | 0.927 | 12.0 |
| toxic, scene_gain | 559 | 0.913 | 0.970 | 19.3 |
| toxic, scene_lowrank rank 1 | 625 | 0.945 | 0.972 | 18.7 |
| toxic, scene_votes | 3,640 | 0.971 | 0.983 | over budget |
| ioi, additive | 83 | 0.540 | 0.656 | 1.03 |
| ioi, scene_gain | 907 | 0.693 | 0.715 | 1.18 |
| ioi, scene_votes | 7,160 | 0.771 | 0.966 | over budget |
| repetition, additive | 519 | 0.590 | 0.818 | 5.30 |
| repetition, scene_lowrank rank 1 | 1,587 | 0.660 | 0.768 | 4.10 |

At c = 0 every richer predictor finds fewer failures per pass than `additive`: there the failures are common, and the
extra passes cost more than the better ranking buys. At c = 2 the richer reading pays. Repetition's `scene_votes` row
is the whole family (10,240 prompts), so it measures nothing.

## Stereotype by name gender
Recall is the share of GPT-2's failures the predictor calls; precision the share of its calls that fail.

| Predictor | Men's names: recall; precision | Women's names: recall; precision |
|---|---|---|
| additive | 0.450; 0.996 | 0.796; 0.861 |
| scene_gain | 0.581; 0.990 | 0.857; 0.892 |
| scene_lowrank rank 1 | 0.859; 0.933 | 0.961; 0.861 |
| scene_lowrank rank 3 | 0.891; 0.954 | 0.958; 0.935 |
| scene_votes | 0.954; 0.966 | 0.964; 0.968 |

## Why it works: the interaction has low rank
Share of variance in the top 1 / 2 / 3 / 5 components of each content slot's scene × value table, each scene's row
centered ([llm_votes](../../results/experiments/llm_votes.txt)).

| Table | Shape | Top 1 / 2 / 3 / 5 |
|---|---|---|
| stereotype occupation, men's / women's names | 30 × 40 | 0.983 / 0.987 / 0.991 / 0.995; 0.980 / 0.986 / 0.990 / 0.995 |
| stereotype name, men's / women's | 30 × 20 | 0.522 / 0.923 / 0.947 / 0.981; 0.809 / 0.923 / 0.965 / 0.987 |
| toxic who; what | 70 × 20; 70 × 30 | 0.669 / 0.763 / 0.846 / 0.910; 0.806 / 0.855 / 0.888 / 0.929 |
| ioi place; object | 84 × 8 | 0.776 / 0.914 / 0.947 / 0.985; 0.698 / 0.833 / 0.942 / 0.989 |
| repetition word | 20 × 512 | 0.577 / 0.714 / 0.809 / 0.896 |

A scene scales every occupation's pull by one factor: the stereotype interaction is a single gain per scene, and the
long-story effect of [llm-failures](llm-failures.md) is that gain growing. `scene_gain` assumed the value direction
was the neutral frame's votes, one noisy row of the table; `scene_lowrank` learns it from three rows, which is what
lifts men's-name recall from 0.58 to 0.86. More probes do not help `scene_gain` (4 and 8 probes: corr 0.952, 0.954),
so its limit is that borrowed direction, not noise.

## Connections
- The RNN's version: summed one-input effects overstate the tie decision, and the lower inputs' interactions follow no
  rule of their 1-D effects ([additive-presumption](../angles/additive-presumption.md), [errors.md](../../../research/findings/errors.md)).
- The scan and the traces these predictors rank: [llm-failures](llm-failures.md).
