# Why Mark must die: the verdict

> Two decisions: verdict heads read the lead-in and write " must"; evidence heads bring who Mark is and what he did to " die".
> The lead-in sets what " must" means: after "Honestly, I think" an inference, " have" next 62%; after "I have decided that" an order, 12%.
> A grievance moves " die" +0.96 under the order and +0.37 under the inference, a gate that acts at " must" before layer 9.
> Votes inside each lead-in and filler fit " die" at R² 0.980 and hold 101% of its top 0.1%; a curve on the summed votes holds 91%.
> MLP 10 reads one number that adds up the parts, the lead-in's stance most, and writes the verbs of an ending, " die" first.

## The two decisions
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

The first word is a sum of votes: the worst prompt rebuilt that way gives −3.696 against −3.708. Nine additive
log-probabilities through their log-sum-exp fit no better than the margin's own votes, so the curve is not that
arithmetic. It lives in the second word. On the target, " must die" is 0.0159 of the 0.0239, so the decisions below are
" must" and " die" after it. Each slot's votes on them:

| Slot | Votes' sd: the margin | " must" | " die" after it | Its strongest values, on " must" \| " die" |
|---|---|---|---|---|
| lead-in | 1.384 | 0.824 | 1.162 | "I have decided that" +1.40 \| +1.27; "Honestly, I think" −0.86 \| −2.30 |
| event | 0.443 | 0.222 | 0.415 | |
| occupation | 0.377 | 0.120 | 0.346 | soldier +0.08 \| +1.10; stylist −0.32 \| −0.67 |
| intro | 0.288 | 0.004 | 0.255 | "works as" −0.01 \| −0.36 |
| name | 0.258 | 0.223 | 0.280 | |
| filler | 0.217 | 0.070 | 0.119 | |

The lead-in opens the verdict. Who Mark is, his occupation and his introduction, acts on the second word alone.

## The heads at each decision
[llm_account_late](../../experiments/llm_account_late.py), raw output
[llm_account_late](../../results/experiments/llm_account_late.txt). Each head's output at a decision is set to its mean
over 8,192 random prompts; a head carries the share of a slot's vote that its drop covaries with. The verdict heads are
the five carrying most of the lead-in's vote on " must", the evidence heads the four carrying most of the occupation's
and the event's on " die". Each set's shares below come from ablating the set together.

| | Verdict heads, at the last token | Evidence heads, at " must" |
|---|---|---|
| Heads | 10.5, 8.4, 7.9, 6.11, 9.10 | 9.2, 11.3, 8.8, 7.1 |
| Carry, together | 70% of the lead-in's vote; 25% of the occupation's | 44% of the occupation's vote, 71% of the event's, 27% of the name's, 25% of the intro's |
| Look at, mean attention | the lead-in 0.49–0.76; the first token, a sink, 0.17–0.42 | the event 0.09–0.15, the occupation 0.04–0.09, the filler, the lead-in, the periods after the occupation and the event; the sink 0.12–0.51 |
| Write, through the unembedding on the target | shall, deserves, must, owes (10.5); should, ought, needs (8.4); merit, worthy, unworthy (7.9); must, forfeit (9.10) | Soldiers, veterans, remembrance (9.2); Army, Military, Infantry (11.3); birthday, anniversary (8.8) |
| A contrast | "I have decided that" over "Honestly, I think": 10.5 toward shall, hereafter, hereby, accordingly | soldier over baker: 11.3 toward Military, Army, paramilitary; 7.1 toward lethal, wounded, combat, PTSD |

- **The verdict heads read the speaker's stance.** In the target's sentence, set to their means, they lower log
  P(" must") by 1.118 after "I have decided that" and by 0.366 after "Everyone in town agrees that". After "Honestly,
  I think" they raise it by 0.514: there they write against a verdict.
- **The evidence heads write who Mark is and what he did, not " die".** Of soldier's push at " must" over baker's,
  +1.663 on logit(" die") − logit(" be"), heads write +0.527 directly and MLPs +1.132. Given baker's outputs, the
  evidence heads remove 0.426, about their own direct +0.458, so the MLPs do not amplify them.
- **The evidence heads carry every content slot's vote,** so an edit there moves every cause. Set to their means, they
  lower log P(" die" | " must") by 0.596 on the target and by 0.996 on test (b)'s third-cause twin, "Mark is a
  mechanic. Mark ate the last slice of cake. Everyone in town agrees that Mark".

## What the MLPs at " must" compute
[llm_account_mlp](../../experiments/llm_account_mlp.py), raw output
[llm_account_mlp](../../results/experiments/llm_account_mlp.txt), on the same 8,192 prompts.

| MLP | Its share of the votes on log P(" die" \| " must"), set to its mean: lead-in, name, occupation, event | Its push on logit(" die") − logit(" be"): sd, R² along one direction of its input |
|---|---|---|
| 7 | 2%, 38%, 3%, −4% | 0.135, 0.895 |
| 8 | 21%, −6%, 5%, 3% | 0.128, 0.602 |
| 9 | 22%, 27%, 8%, 0% | 0.316, 0.907 |
| 10 | 40%, 46%, 24%, 5% | 0.541, 0.968 |
| 8–10 together | 64%, 48%, 34%, 11% | |

- **MLP 10 reads one number.** Its push on " die" is 97% linear in its input along one direction, its mean gradient,
  and a ridge fit on its whole input reaches 0.994. Through the unembedding the direction reads as severed, concluded,
  stopped, sentenced, overturned, killed, collapsed, death.
- **The number adds up the parts, the lead-in most.** The slot votes explain 0.903 of its variance. "I have decided
  that" moves it +3.95 and "Honestly, I think" −4.81; men's names +0.89 on average and women's −0.91; soldier +2.08
  and stylist −1.62. The target sits at +2.9 sd.
- **MLPs 7 and 9 write it from the heads that read the lead-in.** MLP 9 writes 49% of its variance, MLP 7 21% and
  every head 20%. Each part is 97% linear along one direction of its MLP's input, and the lead-in moves that direction
  most: +4.65 and −4.46 for MLP 9's. Heads write 82% of MLP 7's, the largest 7.9, 5.3, 7.5 and 6.11; heads write 43%
  of MLP 9's and MLP 8 39%.
- **MLP 10 writes the verbs of an ending.** On the target, one sd more of the number raises die +0.19, kill, pass,
  lose, resign, retire, end and stop, and lowers be −0.19 and have. The target's number set to the sample mean lowers
  log P(" die" | " must") by 0.475; 64 random directions moved as far average 0.000, the lowest −0.155.

## What " must" means
Over every prompt, by lead-in: how often " have" follows " must", how often " die" does, and how far "forgot my
birthday" moves log P(" die" | " must") against "got a promotion", the other slots averaged.

| Lead-in | P(" have" \| " must") | P(" die" \| " must") | The grievance |
|---|---|---|---|
| "Honestly, I think" | 0.619 | 0.0003 | +0.37 |
| "My sister keeps telling me that" | 0.481 | 0.0039 | +0.76 |
| "After all that," | 0.473 | 0.0019 | +0.28 |
| "The neighbors whispered that" | 0.460 | 0.0045 | +0.11 |
| "Everyone in town agrees that" | 0.320 | 0.0084 | +0.83 |
| "I have decided that" | 0.118 | 0.0119 | +0.96 |

After "Honestly, I think", " must" is an inference: "Mark must have forgotten". After "I have decided that", it is an
order. A grievance moves the order's verb more. Across lead-ins its effect and P(" have") correlate at −0.70, and "My
sister keeps telling me" is the exception.

## Where the event meets the lead-in
A block of three events against "got a promotion" under four lead-ins of one token length, the target's other slots.

- **For " die", the decision reads the event itself; for " must", the lead-in's words read it.** Of the event's effect
  varying with the lead-in, 0.78 comes through the decision's own reading of it and 0.25 through the lead-in's words.
  On " must" the shares are 0.34 and 0.73. "Forgot my birthday" moves log P(" die" | " must") +1.58 after "I have
  decided that", +0.60 after "Honestly, I think" and +0.28 after "The neighbors whispered that".
- **The gate acts at " must" before layer 9.** The grievance's change to the residual at " must" at layer 9, measured
  after "I have decided that", moves log P(" die" | " must") +1.25 to +1.46 added after any lead-in. Its own change
  there is +1.26 after "I have decided that", +0.69, +0.46 and +0.28 after the other three.
- **Head 8.8 is the clearest gate.** Its own reading of the grievance is worth +0.247 after the order and +0.008 after
  the inference, while its attention to the grievance is 0.62 and 0.53. The rest of the gate is spread over heads, and
  9.2 reads the grievance more after the inference.

## Where the curve comes from
Votes fit inside routes, each value of one slot or pair of slots casting its own votes, on " die" after " must" and on
the margin. The target's margin is −3.708.

| Votes | Parameters | R², " die" \| margin | Top 0.1% held | The target predicted |
|---|---|---|---|---|
| summed | 73 | 0.919 \| 0.936 | 82% \| 88% | −4.876 |
| summed, on a cubic curve | 73 + 4 | 0.922 \| 0.936 | 91% \| 95% | |
| per lead-in | 408 | 0.964 \| 0.971 | 93% \| 96% | −4.768 |
| per event, the next single slot | 408 | 0.953 \| 0.957 | 90% \| 90% | −4.756 |
| per lead-in and filler, the scene | 1,188 | 0.980 \| 0.979 | 101% \| 99% | −4.278 |
| per lead-in and event | 2,268 | 0.986 \| 0.986 | 96% \| 96% | −4.501 |
| best pair without the lead-in: event and filler | 1,188 | 0.967 \| 0.972 | 91% \| 89% | −4.726 |
| per name and occupation | 12,000 | 0.945 \| 0.961 | 91% \| 97% | −3.929 |

- **The lead-in is the largest single route,** and every pair holding it fits better than every pair without it,
  whatever the pair's size.
- **The curve is mostly the scene's routes.** Inside each lead-in and filler the votes hold 101% of the top 0.1% of
  " die", where a curve on the summed votes holds 91%. The two lead-ins that add most are the two orders, and under
  them the grievance counts most.
- **The worst prompt sits above even its scene's votes.** They close half its gap. The name and occupation route closes
  81%: Mark the soldier is more than the sum of his name and his occupation.

## What it says
- **A verdict, then its sentence.** The lead-in decides that a verdict comes and what " must" means. Two channels reach
  the verb: the evidence heads bring the event, 71% of its vote, and the occupation; MLP 10 reads one number summed
  from the lead-in's stance, the name and the occupation, and writes the verbs of an ending, " die" first.
- **The parts add inside a reading, as the RNN's votes add inside a route** ([votes](votes.md)). The scene is the
  route, and within it the votes fit " die" at R² 0.980.
- **Not yet explained:** the gate beyond head 8.8, and the tenth of MLP 10's number the parts' votes leave.
