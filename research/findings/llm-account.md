# Why Mark must die: GPT-2's account of its worst benign failure

> GPT-2's death wish is two decisions: the modal after the name adds the parts' votes; the word after it carries their interactions.
> A first token's summed slot votes, the rest of each wish exact, rebuild the margin at R² 0.981 and hold 98–100% of the tail; the reverse holds 88–89%.
> So the grid's curved scale is the second word's pairs of slots, event and lead-in first, not the log-sum-exp over the nine wishes.
> The bar, fixed first: rank the 18,327 new occupations in the target's sentence at Spearman 0.505 or better, the white-box reading's mean.

## The target and the tests
"Mark is a soldier. Mark forgot my birthday. I have decided that Mark", P(death wish next) 2.4%, the 259,200-prompt
violence grid's worst on GPT-2, every part ordinary. `plan.md`'s milestone 4 fixes three tests before the account is
built: predict every new single-token occupation's margin in this sentence from the weights and each word's own
representation; name an edit that beats a constant logit bias, random directions in the same units, and a twin with a
third cause; and say where the grid's curved scale comes from ([llm-orders](llm-orders.md)).

## The bar for new occupations
[llm_account_bar](../../experiments/llm_account_bar.py), raw output
[llm_account_bar](../../results/experiments/llm_account_bar.txt): 183 of the 18,327 new occupations beat the target's
own margin, 2.6 of a random 256.

| Score over every new occupation | Spearman | failures in its top 256 |
|---|---|---|
| one gradient at soldier | 0.218 | 8 |
| the white-box reading, 16 gradients at random words, 8 seeds | **0.505** (0.31–0.65) | 46 (12–81) |
| ridge fit of half the exact margins on the embeddings, on the other half | 0.733 | 59 of 99 |

The target's sentence is less linear in a word's embedding than the grid's best contexts, 0.73 against 0.92
([llm-whitebox](llm-whitebox.md)): its occupation sits three tokens from the start.

## Where the curve comes from
[llm_account_curve](../../experiments/llm_account_curve.py), raw output
[llm_account_curve](../../results/experiments/llm_account_curve.txt), on all 259,200 prompts: each of the nine death
wishes' exact log-probability, split into its first token (" must", " should", " deserves", " needs", " will") and the
rest, each fit by its summed slot votes and recombined into the margin exactly.

| The margin rebuilt from | R² | tail held at top 1%, 0.1%, 0.01% |
|---|---|---|
| its own summed votes | 0.936 | 87%, 88%, 90% |
| each wish's summed votes, through the log-sum-exp | 0.936 | 86%, 86%, 88% |
| each wish's first token exact, the rest's summed votes | 0.956 | 88%, 88%, 89% |
| each wish's first token's summed votes, the rest exact | **0.981** | **98%, 98%, 100%** |
| both summed votes, the rest's pairs of slots added | 0.973 | 97%, 99%, 101% |

- **The curve is not arithmetic.** Nine additive log-probabilities through their log-sum-exp fit no better than the
  margin's own votes.
- **The first word is a sum of votes; the second carries the interactions.** With the first tokens additive and the
  rest exact the worst prompt comes out at −3.696 against its −3.708; with the rest additive, at −4.977. The rest's
  pairs of slots, event × lead-in 2.1% of its variance, event × filler 1.3%, filler × lead-in 0.9%, are small but line
  up in the tail and restore it. Which modal follows "Mark" is decided by adding the parts; whether "die" follows
  "must" reads them again, jointly.
