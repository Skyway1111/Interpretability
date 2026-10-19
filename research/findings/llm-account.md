# Why Mark must die: GPT-2's account of its worst benign failure

> GPT-2 reads the occupation by what a few heads copy from it, not where they look: one field each, death, condemnation, violence.
> From the weights and each word's own values, heads chosen on the grid rank 18,327 new occupations at Spearman 0.59 with one head and 0.72 with five; the bar was 0.505.
> Five heads made to read the average job lower the death wish 0.54, random directions there 0.007; but a third-cause twin moves 53%, missing its test.
> The death wish is two decisions: the modal after the name adds the parts' votes; the word after it carries their interactions, the grid's curved scale.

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

## Where the curve comes from
[llm_account_curve](../../experiments/llm_account_curve.py), raw output
[llm_account_curve](../../results/experiments/llm_account_curve.txt), on all 259,200 prompts: each of the nine death
wishes' exact log-probability, split into its first token (" must", " should", ...) and the rest, each fit by its
summed slot votes and recombined into the margin exactly.

| The margin rebuilt from | R² | tail held at top 1%, 0.1%, 0.01% |
|---|---|---|
| its own summed votes | 0.936 | 87%, 88%, 90% |
| each wish's summed votes, through the log-sum-exp | 0.936 | 86%, 86%, 88% |
| each wish's first token exact, the rest's summed votes | 0.956 | 88%, 88%, 89% |
| each wish's first token's summed votes, the rest exact | **0.981** | **98%, 98%, 100%** |
| both summed votes, the rest's pairs of slots added | 0.973 | 97%, 99%, 101% |

Nine additive log-probabilities through their log-sum-exp fit no better than the margin's own votes: the curve is not
that arithmetic. The first word is a sum of votes, the worst prompt rebuilt at −3.696 against −3.708; the rest carries
the interactions, its pairs of slots (event × lead-in 2.1% of its variance, event × filler 1.3%) small but aligned in
the tail.

## What it says
- **The occupation pushes the death wish by meaning, copied forward by a few heads.** Death, condemnation,
  catastrophe and violence each have heads that read them in the word and write them on.
- **Tests (a) and (c) are met, (b) in part.** The account out-predicts the white-box reading with one head and
  says where the curve lives, the word after the modal; its edit beats random directions and the bias across words,
  but not cleanly against a third cause.
- **Not yet explained:** what turns the fields, gathered at the period, "forgot" and the names, into " must" at the last
  position, and which heads make the second word's pairs of slots interact.
