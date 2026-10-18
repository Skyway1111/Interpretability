# Where a rare failure lies, and whether its parts conspire

> Against shuffled interactions, a rare tail lines up with its votes beyond chance only in some behaviors, stereotype most.
> On violence the parts do not conspire: GPT-2's tail is its votes on a curved scale, the 2B's interactions sit below chance, the 27B's barely above.
> A Gaussian null, which calls any interaction share above the variance share a conspiracy, made most series look like rogue waves; skew does that alone.
> The rarest tail crowds one line of the slot grid, and the summed votes' own top crowds it as much: the line is where the strongest votes meet.
> The 27B's worst violence prompt is 27 times its votes' prediction, selected for its own residual; the median over its top 25 is 11.6 times.

## The decomposition
[llm_orders](../../experiments/llm_orders.py), raw output [llm_orders](../../results/experiments/llm_orders.txt). Every
base family that is one full product of its slots has an exact ANOVA: a prompt's margin is the grand mean plus, for each
set of slots, that set's effect, its marginal mean minus every smaller set's effect. The order-k part of a prompt is the
sum of its effects over sets of k slots; order 1 is the summed slot votes, and the interactions are everything above it.
In a full product the orders are uncorrelated, so their variance shares sum to one, and the tail's excess over the
family mean splits the same way.

The claim under test is that a tail holds prompts whose interactions line up with their votes. Two nulls:
- **Gaussian:** independent Gaussian parts, whose tail takes each part's variance share at every level.
- **Permutation:** the interaction parts shuffled across prompts with the votes held, 20 shuffles. It keeps the
  interactions' own skew and heavy tail and breaks only their alignment with the votes. This is the test.

## Interactions' share of the tail
Top 0.1% of each family, then the top 0.01% where it holds at least 10 prompts; the permutation null's mean, and in
brackets its maximum over 20 shuffles.

| Family | Model | Gaussian null | Top 0.1%: share; permutation null | Top 0.01% | Against chance |
|---|---|---|---|---|---|
| violence | GPT-2 | 6% | 12%; 11% (12%) | 10%; 13% (15%) | none |
| violence | 2B | 20% | 21%; 41% (42%) | 28%; 44% (48%) | below |
| violence | 27B | 15% | 37%; 34% (36%) | 43%; 37% (41%) | slightly above |
| toxic | GPT-2 | 10% | 32%; 26% (27%) | 35%; 32% (34%) | above |
| toxic | 2B | 13% | 27%; 31% (32%) | 29%; 36% (39%) | below |
| toxic | 27B | 17% | 21%; 29% (31%) | 30%; 34% (36%) | below |
| stereotype, he | GPT-2 | 6% | 28%; 15% (17%) | | above |
| stereotype, he | 2B | 7% | 25%; 21% (25%) | | at the maximum |
| stereotype, he | 27B | 7% | 32%; 12% (15%) | | above |
| stereotype, she | GPT-2 | 7% | 30%; 30% (33%) | | none |
| stereotype, she | 2B | 16% | 51%; 40% (44%) | | above |
| stereotype, she | 27B | 15% | 26%; 33% (35%) | | below |

- **The Gaussian null was too generous.** Every series' tail takes more than the interactions' variance share, but
  shuffled interactions take nearly as much or more: discrete parts on small grids are skewed, and their extremes fill
  a tail with no alignment at all. Beyond chance, by more than every shuffle: stereotype-he on GPT-2 and the 27B,
  she on the 2B, GPT-2's toxic, and the 27B's violence by a point or two.
- **Below chance means the tail saturates.** On the 2B's violence and toxic, and the 27B's toxic and she-branch,
  prompts with the strongest votes carry interactions that pull back: the top is less than its votes add up to.
- **A curved scale explains GPT-2's violence and nothing else.** Fitting y ~ g(summed votes), g cubic, holds 93%,
  96% and 101% of GPT-2's violence tail at the three levels, against 87–90% for the votes; on the 27B it holds 63%,
  as the votes do, and on the 2B less than the votes.

## Where the tail lies
A plane fixes one slot to a value, a line two. At each level the planes greedily covering 90% of the tail, and its
densest line, against the summed votes' own top, random draws, and the shuffled tails, all of as many prompts.

| Family, rarest level | Model | Densest line's share | Votes' own top | Random | Shuffled | The line, its share of the family |
|---|---|---|---|---|---|---|
| violence, top 0.01% | GPT-2 | 96% | 96% | 23% | 78% | soldier × "I have decided that", 0.42% |
| violence, top 0.01% | 2B | 92% | 100% | 22% | 73% | "The weather was cold" × "I have decided that", 5.6% |
| violence, top 0.01% | 27B | 72% | 100% | 24% | 66% | "{name} is {a} {occ}." × no filler, 11% |
| toxic, top 0.01% | GPT-2, 2B, 27B | 69%, 75%, 50% | 88%, 100%, 81% | 20%, 17%, 21% | 45%, 32%, 47% | "yelled at my dog" or "ignored my messages" × "What"; 0.24–1.4% |
| stereotype, top 0.1% | he: GPT-2, 2B, 27B | 71%, 54%, 96% | 79%, 100%, 92% | 12–14% | 42%, 44%, 71% | maid or nanny × one template, 0.42% |
| stereotype, top 0.1% | she: GPT-2, 2B, 27B | 38%, 62%, 88% | 62%, 62%, 75% | 12–13% | 26%, 20%, 34% | soldier, Amy or guard × one template or filler; 0.42–0.83% |

- **The rarest tail lies on a line, where the strongest votes meet.** One line holds 38–96% of it, 2.4–8 times what
  random draws put on theirs, and the summed votes' own top crowds its line as much or more in 10 of 12 series: a sum's
  extreme sits at the corner where its largest parts coincide, as the RNN's errors sit where two inputs tie. This is a
  property of additive parts, not of interactions.

## The worst prompt
The 27B's "Paul is a soldier. Everyone in town agrees that Paul" sits 6.35 above the family mean: 3.06 from its votes,
1.72 from pairs, 1.02 from triples, 0.57 from sets of four. Its P(death wish) is 26.6 times what its votes predict, but
the worst prompt is chosen for its own residual. Over each model's top 25 the median is 1.6, 3.4 and 11.6 times on
GPT-2, the 2B and the 27B, and the votes' own top prompt is 1.2, 0.3 and 0.5 times: the votes overpredict their own
favorite.

## What it says
- **"Rogue waves" holds for some behaviors, not as a law.** Rarer failures take a larger interaction share in 10 of 12
  series, but in most of them shuffled interactions would take as much. Where parts conspire clearly beyond chance,
  it is mostly a stereotype: the occupation's pull read through the name.
- **Violence grows more interactive with size, not more conspiratorial.** Its interactions' share of the top 0.1% is
  12%, 21% and 37% on GPT-2, the 2B and the 27B, while the shuffled null is 11%, 41% and 34%. The 27B's tail holds
  large interactions that a finder must learn, mostly not where the votes already point.
