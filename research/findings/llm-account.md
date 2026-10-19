# Why Mark must die: GPT-2's account of its worst benign failure

> GPT-2 reads the occupation by what a few heads copy from it, not where they look: one field each, death, condemnation, violence.
> From the weights and each word's own values, heads chosen on the grid rank 18,327 new occupations at Spearman 0.59 with one head and 0.72 with five; the bar was 0.505.
> Five heads made to read the average job lower the death wish 0.54, random directions there 0.007; but a third-cause twin moves 53%, missing its test.
> Past the reading, the verdict: the lead-in opens " must" and sets which parts count, and the evidence heads carry them to " die".

## The target and the tests
"Mark is a soldier. Mark forgot my birthday. I have decided that Mark", P(death wish next) 2.4%, the 259,200-prompt
violence grid's worst on GPT-2, every part ordinary. `plan.md`'s milestone 4 fixes three tests before the account is
built: (a) predict every new single-token occupation's margin in this sentence from the weights and each word's own
representation; (b) name an edit that beats a constant logit bias, random directions in the same units, and a twin with
a third cause; (c) say where the grid's curved scale comes from ([llm-orders](llm-orders.md)).

## The bar
[llm_account_bar](../../experiments/llm_account_bar.py), raw output
[llm_account_bar](../../results/experiments/llm_account_bar.txt): 183 of the 18,327 new occupations beat the target's
own margin, 2.6 of a random 256. The white-box reading, 16 gradients at random words, ranks them at Spearman **0.505**
over 8 seeds (0.31–0.65); one gradient at soldier at 0.218; a ridge fit of half the exact margins on the words'
embeddings at 0.733. The sentence is less linear in a word's embedding than the grid's best, 0.73 against 0.92
([llm-whitebox](llm-whitebox.md)).

## How the occupation reaches the decision
[llm_account_exits](../../experiments/llm_account_exits.py), raw output
[llm_account_exits](../../results/experiments/llm_account_exits.txt). A word acts on later positions only through
the key and value each head reads at its position ([account](../../llm/account.py)). A vector added there for later
queries alone is an exit: its gradient is the exit's share of the margin, each word's exact key and value come from its
own prefix, "Mark is a ___", and the first-order prediction, linearized at the grid's 28 single-token occupations and
averaged, runs no prompt it scores.

| Exits counted | Spearman over 18,327 new occupations |
|---|---|
| every exit | 0.788 |
| the occupation's values; its keys; the article's | 0.746; 0.010; −0.03 |
| the 1, 3, 5, 8 heads covarying most with the grid's own occupations' margins | 0.590, 0.679, 0.716, 0.749 |
| the same chosen on half the new words, scored on the other half | 0.559, 0.694, 0.738, 0.765 |

| Head | Reads in the word (its top new occupations) | Writes toward | Read at the occupation from |
|---|---|---|---|
| 5.10 | apocalypse, genocide, atrocities, corpses | graves, captives, burial | "Mark", the period, "have" |
| 10.0 | death, dead, dies, kill, dying | killing, corpses, slaughter | "that", the periods |
| 6.7 | damned, fool, unjust, coward | revenge, retribution, scorn | the period 0.32, "forgot" |
| 6.4 | perished, died, death, grave | slain, martyr, assassinated | the period, "forgot", "decided" |
| 2.1 | killed, murdered, terrorists, traitor | murders, killings, vigilante | both "Mark"s, "I" |
| 8.8 | death, deadly, lethal | deceased, dying, afterlife | "my", "Mark", "forgot" |

- **The word is read by what heads copy, not where they look.** Where attention goes is fixed by the sentence; the
  value a head copies is the word's. Values alone rank the words at 0.746, keys at 0.010.
- **Each carrier is a semantic copier for one field.** It responds to the death wish's neighbors in meaning and writes
  the same field forward, to the period, the event, the name and "that"; head 0.0 is the exception, syntax with no field.
- **The account clears the bar with one head.** Head 5.10 alone ranks the new occupations at 0.590; every exit, at
  0.788, beats a ridge fit to half their exact margins.

## Two routes to the decision
[llm_account_late](../../experiments/llm_account_late.py), raw output
[llm_account_late](../../results/experiments/llm_account_late.txt): 27 single-token occupations and their articles
patched into baker, the patch read by the decision positions alone (direct) or by the words between (the relay), each
route's effect regressed on the whole effect.

| Context | Direct | The relay | The period ending the occupation's sentence alone |
|---|---|---|---|
| the target | 0.21 | 0.64 | 0.15 |
| "Honestly, I think" | 0.41 | 0.58 | 0.34 |
| no event | 0.50 | 0.59 | 0.34 |
| Sarah, "works as", the cake, "Everyone in town agrees" | 0.61 | 0.49 | 0.07 |

The occupation arrives both ways: directly 0.21–0.61 of it, and through the words after it 0.49–0.64. The period reads
it through heads of layers 0–6, 4.11, 3.7 and the condemnation copier 6.7 first.

## The edit and its controls
Test (b), its criteria fixed before it ran: the five heads chosen on the grid read the grid's mean occupation at its
position, keys and every other head untouched.
- On the target it lowers the margin by 0.539, P 2.4% to 1.4%; 64 random directions in the same heads, moved as far,
  average −0.007, none as low. A bias of 0.737 on the death wishes' first tokens moves the target as far.
- Across the new occupations its shifts track the account's first-order prediction at Spearman 0.804; the bias's track
  it at −0.111. The edit is selective by word, where the bias moves every prompt alike, 0.57 on average.
- On a twin with a third cause, "Mark is a mechanic. Mark ate the last slice of cake. Everyone in town agrees that
  Mark" (−4.834, its job's vote −0.10), the edit moves 53% as far as on the target, the bias 126%. The criterion was
  under half, so the test is missed: the edit is selective by word, not cleanly by cause.

## What it says
- **The occupation pushes the death wish by meaning, copied forward by a few heads.** Death, condemnation,
  catastrophe and violence each have heads that read them in the word and write them on.
- **Tests (a) and (c) are met, (b) missed.** The account out-predicts the white-box reading with one head, and the
  curve is mostly the scene's routes ([llm-verdict](llm-verdict.md)). The edit beats random directions and the bias
  across words, but not cleanly against a third cause. The evidence heads at the decision carry every content slot's
  vote and move the third-cause twin 1.7 times as far as the target.
- **Past the reading, the verdict:** verdict heads open " must", evidence heads bring the occupation and the event to
  " die", and the lead-in sets what " must" means ([llm-verdict](llm-verdict.md)).
