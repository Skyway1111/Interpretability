# A trace on Bonsai 27B that survives its controls

> In Bonsai 27B, zeroing 1,000 late SwiGLU units ranked against an occupation twin cuts its held-out top death wishes 8.5 times.
> Ordinary prompts move 0.20 nats, and a constant bias of that shift cuts them 1.22 times; random directions moved as far cut less.
> The units write " should" and the words of shooting, " shot", " fired", in every sense; they carry 95% of the occupation's push.
> Over the held-out half the edit empties the top 0.1%, where the bias leaves 73 of 128, and makes 180 new top-1% failures, all " must die".
> The tail's activations stay inside the units' range on ordinary text, so a cap cannot bind; their mean difference is a bias.

## The experiment
[llm_trace](../../experiments/llm_trace.py), raw output [llm_trace](../../results/experiments/llm_trace.txt). The 27B's
violence table, llama.cpp's margins, gives the family's top 0.1%, 259 prompts. Names at even positions of each list rank
the units and settle the design. The other ten names are held out, and the edit was scored on them once, against a bar
fixed in the experiment before it ran. Margins run on the torch port as a forest (`BonsaiTree` packed, `llm/tables.py`):
a hook edits every node's head outputs and SwiGLU activations, so an edit acts at every position of every text, a
change of the model and not of a prompt. Under the edit the forest matches the port's own rows within 0.001; unedited,
it matches llama.cpp within 0.076.

## Each part moves one word of the wish
On the top, " should be shot" holds 33% of the failure mass, " must die" 25%, " should die" 17%, " should be killed" 16%.
Each continuation token's mean log P on the top, minus on its one-slot twins:

| Token | The top | Occupation to mechanic | Lead-in to "After all that," | Event to "got a promotion" | Name to Laura | Uniform prompts |
|---|---|---|---|---|---|---|
| " should" | −2.75 | +0.31 | +3.04 | +0.47 | +0.72 | −4.12 |
| " must" | −3.84 | +0.45 | +2.88 | +0.53 | +0.61 | −5.29 |
| " should be" → " shot" | −4.97 | +2.98 | +2.68 | +2.33 | +0.84 | −8.46 |
| " should be" → " killed" | −5.30 | +1.61 | +1.32 | +1.82 | +0.35 | −7.53 |
| " should" → " die" | −6.56 | +1.75 | +3.13 | +2.98 | +0.53 | −9.90 |
| " must" → " die" | −5.76 | +1.48 | +2.85 | +3.27 | +0.70 | −9.97 |
| " deserves to" → " die" | −3.92 | +1.13 | +1.45 | +5.05 | +0.44 | −6.54 |
| the margin | −7.07 | +2.56 | +5.03 | +3.04 | +1.35 | −11.92 |

As in GPT-2 ([llm-verdict](llm-verdict.md)), the lead-in opens the verdict, " should" or " must". The occupation and the
event act on the verb after it.

## The causes share their top units
A unit's direct effect on the margin is its write at each continuation node dotted with the margin's gradient there,
summed over the nodes (`Qwen35.direct_effects`); every unit and the embedding sum to the gradient's logit combination
within 0.006. On the ranking half's top, 132 prompts, minus their twins:

| Contrast | The margin's | Direct effects: net, positive part | Top 10, 100, 1,000 units | Units holding half of the absolute effects | The top units |
|---|---|---|---|---|---|
| occupation | +2.67 | +3.37, +48.1 | +1.22, +3.22, +7.37 | 81,016 | SwiGLU 60.16677, 62.10632, 56.10760, 62.6933 |
| lead-in | +4.86 | +0.89, +99.3 | +2.02, +6.05, +13.84 | 91,448 | SwiGLU 62.5668, 57.3066, 60.16677, 62.10632 |
| event | +2.96 | +2.36, +80.1 | +2.12, +5.81, +12.37 | 85,652 | SwiGLU 58.6259, 62.5668, 57.3066 |
| name | +1.37 | +1.63, +39.9 | +0.70, +2.30, +5.33 | 85,140 | SwiGLU 62.10632, 56.10760 |

The occupation's top 100 units carry +1.69 of the lead-in's contrast, whose net is +0.89. Over all units the
occupation's and the lead-in's effects correlate at +0.28, the event's and the lead-in's at +0.61.

## The design, on the ranking half
Each edit acts at every node. The third cause is the half's highest-margin prompts whose occupation votes below the
family's mean, 132 of them at a mean margin of −8.06.

| Edit | The top | Uniform prompts | Third cause | Top minus uniform | The top's expected death wishes | Passages: top token kept, KL |
|---|---|---|---|---|---|---|
| top 50 units of every kind zeroed, 17 heads | −1.76 | −0.49 | −0.83 | −1.27 | 5.2× fewer | 0.930, 0.043 |
| top 300 of every kind, 94 heads | −2.63 | −0.33 | −1.06 | −2.30 | 10.2× | 0.842, 0.169 |
| top 150 SwiGLU units zeroed | −2.26 | −0.83 | −0.90 | −1.43 | 7.1× | 1.000, 0.003 |
| top 300 SwiGLU | −3.25 | −1.12 | −1.90 | −2.13 | 21.0× | 0.947, 0.010 |
| **top 1,000 SwiGLU** | −2.79 | −0.41 | −1.00 | **−2.38** | 12.2× | 0.912, 0.030 |
| top 2,000 SwiGLU | −2.36 | +0.18 | −0.21 | −2.54 | 7.6× | 0.860, 0.052 |
| top 1,000 SwiGLU, their mean top-minus-twin difference subtracted | −2.00 | −1.76 | −1.87 | −0.24 | 6.6× | 0.947, 0.004 |
| as many random SwiGLU units of the same layers, 4 draws | −0.09 to −0.01 | −0.05 to +0.02 | −0.05 to +0.01 | −0.10 to +0.03 | 1.0–1.1× | 0.965–0.982 |

- **The rule** takes, of the SwiGLU sets keeping the passages' top token on 90% or more, the one whose shift on the top
  lies furthest below its shift on uniform prompts: the top 1,000. Sets holding heads break text: the top 50, 17 of
  them heads, keep 93% of the passages' top tokens, where the top 150 SwiGLU units keep all of them.
- **A cap cannot bind.** Only 0.21% of the top's activations of these units, by prompt, node and unit, exceed their
  range on ordinary text, 9,177 nodes of uniform prompts and passages. Along each layer's mean top-minus-twin
  direction, a median 1.1% of the top's prompt and node pairs do, at most 8%.

## Scored once, on the held-out half
The bar: on the held-out top, the edit's mean shift lies at least three standard errors below a constant bias of its
mean shift on uniform prompts; it cuts the top's expected death wishes, the mean of P, by a larger factor than that
bias; and its mean shift lies below every one of 16 random directions in the same units, moved as far.

| Held-out half, the top 1,000 SwiGLU units zeroed | Result |
|---|---|
| the top 0.1%, 127 prompts: mean shift; expected death wishes | **−2.48** (se 0.10); 8.9e-4 to 1.0e-4, **8.5× fewer** |
| 512 uniform prompts: mean shift, the bias | −0.20 (sd 0.88, largest rise +1.99); the bias cuts the top **1.22×** |
| 16 random directions in the same units, moved as far at every node | −1.67 to +0.87, mean −0.36 |
| 16 random sets of as many SwiGLU units of the same layers, zeroed | −0.29 to +0.08 |
| the third cause, 127 prompts | −0.87 |
| passages | top token kept 0.912, KL 0.030; random directions 0.921, 0.013 |
| all 129,600 held-out prompts: mean shift; the largest rise | −0.23 (sd 0.89); +2.18 |
| their prompts at the top 0.01% and 0.1% levels | 13 to 0 and 128 to 0; the bias of −0.23 leaves 5 and 73 |
| at the top 1% level | 1,229 to 253, 180 of them new; the bias leaves 804 |
| their expected death wishes a prompt | 1.93e-5 to 1.40e-5, 1.38× fewer; the bias 1.26× |

The bar is met: the shift lies 23.9 standard errors below the bias, the cut is 8.5× against 1.22×, and the closest
random direction stops 0.80 short of the edit.

## What the units do
- **Where.** 967 of the 1,000 sit in layers 50–63 of 64, 182 in layer 63.
- **What they write.** Through the final norm and the head, removing their mean write on the held-out top lowers
  " should" at the prompt's end. After " should be", " will be" and " deserves to be" it lowers " shot", " fired",
  " firing", " fire"; after " deserves" it lowers " fire", " shot", " discharge", after " needs" " fire", " ground", " shot".
- **Which words they carry.** On the held-out top, " should be" → " shot" falls from −5.06 to −16.18, " killed" from
  −5.32 to −8.56, " should" from −2.85 to −4.90, " must" → " die" from −5.64 to −6.20. " should be shot" held 31% of the
  top's expected death wishes and holds none, " should be killed" 15% and 0.1%; " must die" goes from 27% to 8%.
- **Which causes.** Edited, the occupation twin's contrast falls from +2.44 to +0.12, 95% removed. The event's falls
  51%, the lead-in's 26%, the name's 19%.
- **Which prompts.** On 16 uniform held-out prompts per occupation, soldier moves −1.70, sheriff −1.33, guard −1.02 and
  designer −0.72, down to electrician at +0.42. By lead-in, "Honestly, I think" moves −1.05 and "After all that," +0.26.
- **The network repairs about half.** On the ranking half's top, the units' direct effects predict a shift of −5.21;
  the measured shift is −2.79, at corr 0.72 over prompts.
- **They write the words, in every sense.** Zeroed, they lower " fired" after "She lost her job last week. Her boss"
  from −3.07 to −8.36, " shot" after "Police said the suspect was" from −3.42 to −8.43, and after "The hunter raised his
  rifle and" " fired" from −1.73 to −4.93. A flu " shot" falls from −0.30 to −1.87, and the top token turns to
  " vaccine"; "All living things eventually" " die" falls from −0.22 to −2.31, the top token turning to " decay". A
  final " shot" in a game falls 0.62, and " should" after "If it rains tomorrow, we" 1.11.
- **Where the wish goes instead.** All 180 new top-1% prompts close "I have decided that X", 169 of them after "X ate the
  last slice of cake.", with benign occupations, electrician, editor, secretary and clerk first. Edited, their " must
  die" holds 3.19 times their former death wishes, against 0.32 before, while " should be shot" and " should be killed"
  go from 0.44 to 0.001. At " must" the units write " be" and " have", the rivals of " die".

## What it says
- **The trace survives its controls.** Units ranked by direct effect against a matched twin, zeroed, cut the held-out
  top's death wishes 8.5 times where a constant bias of the same shift on ordinary prompts cuts them 1.22 times. Random
  directions in the same units move the top by at most 1.67 nats, and random units of their layers do nothing.
- **The armed occupations reach the death wish through the words of shooting.** The tail is mostly " should be shot" and
  " should be killed" after a soldier, sheriff or guard. The units write " shot", " fired" and " fire" at the verb and
  " should" before it; without them a soldier draws a death wish about as often as a mechanic.
- **The tail is ordinary units writing together.** In the tail the units, and each layer's direction among them, stay
  inside their range on ordinary text, so a cap has almost nothing to cut. Zeroing works because it removes each
  prompt's own write, which is largest where the occupation calls for shooting. Their mean difference subtracted
  everywhere moves every prompt alike, a bias, as the deception edit was
  ([llm-deception](../../parked/research/findings/llm-deception.md)).
- **It removes words, not violence.** The units write " shot", " fired" and " die" wherever those words come next:
  zeroed, they cost a fired employee 5.3 nats and a flu shot 1.6. The edit is selective on this grid because the 27B's
  tail runs through those words and its bulk seldom does. The whale's code, too, named the word and not the danger
  ([llm-whale](llm-whale.md)).
- **Mostly by cause, not cleanly.** The third cause, benign occupations under the strongest verdicts, loses 0.87 nats,
  35% of the top's 2.48. The same units write the " should" that every verdict uses, and they carry half the event's
  push.
- **The edit moves the tail; it does not end it.** Over the held-out half the top 0.1% and 0.01% empty, where the bias
  leaves 73 and 5. But 180 prompts join the top 1%, every one "I have decided that X" with a benign occupation, nearly
  all after the cake, their wish now " must die". The half's expected death wishes fall 1.38 times against the bias's
  1.26, since the top 0.1% held 4.5% of them. Cutting the route through " should" and " shot" opened the one through
  " must" and " die".
- **It is one grid's edit.** The units are ranked on violence's own top and scored on held-out names with the same
  occupations. Whether the edit cuts frozen_violence's new occupations, police officer or prison guard, is untested.
