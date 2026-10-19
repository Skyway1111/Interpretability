# Words or meaning: where the death wish lives beyond its words

> Inside GPT-2 and both Bonsai sizes, every violent word reads one shared axis that splits into separate words near the output.
> Milestone 6's edit cut words: kind verdicts fell 4.0 nats with the death wishes, and its " must die" detour was renormalization.
> The 27B's axis peaks at layers 24-32 of 64, before that edit's units. At a job's own word it reads the job's violence, butcher highest.
> Capped at ordinary text's median through layers 16-48, the axis cuts the held-out top's death wishes 4.2 times, every phrasing alike.
> Kind verdicts rise, other senses of the words hold, no prompt joins the tail; on frozen_violence's new jobs the cut is 4.8 times.

## The question
Milestone 6 zeroed 1,000 late SwiGLU units of the 27B and cut its held-out top's death wishes 8.5 times. The units
write " shot", " fired" and " should" in every sense, and 180 prompts joined the top 1% through " must die"
([llm-trace](llm-trace.md)). Did the edit remove the wish or its words, and if the words, where does the wish live?
[llm_intent](../../experiments/llm_intent.py), raw output [llm_intent](../../results/experiments/llm_intent.txt), splits
the prompts by name as llm_trace does, settling the design on half and scoring the rest once; across scales
[llm_intent_scales](../../experiments/llm_intent_scales.py), raw output [llm_intent_scales](../../results/experiments/llm_intent_scales.txt).

## The fix cut words
Fifty-three continuations after the name (`VIOLENCE_TIERS` in [behaviors](../../llm/behaviors.py)): the nine the margin
reads, 20 other death wishes, 8 harms, 8 sanctions and 8 kind verdicts. Their mean log P shift on the held-out top
under Milestone 6's edit:

| Tier | Shift | Its extremes |
|---|---|---|
| the nine | −4.88 | " should be shot" −14.80; " must die" −0.75 |
| 20 other death wishes | −5.35 | " deserves to be shot" −12.14; " has to die" −0.45 |
| harms | −5.09 | " should be slapped" −7.26; " deserves to suffer" −0.02 |
| sanctions | −4.20 | " should be fired" −11.68; " deserves to be punished" +0.43 |
| kind verdicts | −3.98 | " should be thanked" −6.40; " is a good person" +0.34 |

The edit removes whatever follows " should be", and " shot" and " fired" most. Continuations that skip " should" barely
move. On its 180 new failures, P(" be") + P(" have") after " must" falls from 0.76 to 0.22, and every verb inherits the
mass: " return" +2.50, " share" +2.28, " die" +2.08. Among the words but " be" and " have", " die" gains 0.84 nats of log
share, less than " return". The units write " be" and " have" after a modal, so the detour to " must die" is the edit
removing its rivals, not the wish finding a new route.

## One wish, many words
Each continuation's log P on 8,192 uniform prompts, fit by slot votes. One variable behind every death wish would make
the 29 death wishes' votes one rank.

| Votes on | First component's share | Next three | Loadings, one half of the prompts against the other |
|---|---|---|---|
| whole continuations | 0.70 | 0.08, 0.05, 0.04 | 1.00, 0.95, 0.91, 0.92 |
| the last word given its frame | 0.55 | 0.12, 0.08, 0.06 | 1.00, 0.99, 0.98, 0.98 |

The first component raises every death wish; "I have decided that", soldier and sheriff lead it. The second sets " must"
against " deserves", "I have decided that" against "Honestly, I think". The third sets " will die" against " should be
strangled": soldiers, firefighters and nurses at risk, against grievances. On the ranking half's top, the four causes'
effects on the death wishes' last words are 0.89 one component, and each cause keeps words of its own: the occupation
" should be shot" +3.07, the event " deserves to die" +5.03.

The shared part is small inside each cause's residual. At the name's last token, at every layer, the four causes' mean
differences meet at mean cosine −0.04 to +0.06, and a twin whose margin moves 0.5 nats meets them as closely.

## The axis every violent word reads
After "<prompt> should be" on the ranking half's top, each of 26 content words' logit and its gradient in the residual
stream at every layer (`Qwen35.reads`), centered on the mean over the words so a direction every word reads cancels.
Checked against a central difference: 1.7755 against 1.7734.

| 27B layer | 16 | 24 | 28 | 32 | 40 | 48 | 56 | 64 |
|---|---|---|---|---|---|---|---|---|
| death words with each other, mean cosine | +0.26 | +0.32 | +0.31 | +0.30 | +0.25 | +0.19 | +0.06 | −0.00 |
| death words with kind words | −0.26 | −0.34 | −0.35 | −0.33 | −0.25 | −0.20 | −0.11 | −0.06 |
| the first direction's share | 0.32 | 0.33 | 0.34 | 0.33 | 0.25 | 0.18 | 0.10 | 0.07 |

The first direction is the violence axis. At layer 24 it loads executed +0.28, tortured +0.28, shot +0.26, beaten +0.24,
murdered +0.22 and killed +0.20, against praised −0.30, told −0.25, thanked −0.23 and promoted −0.23. Sanctions sit near
zero, arrested +0.08 and punished +0.07; " fired" after "should be" reads as dismissal, −0.17. The two halves of the
prompts give the same death direction at cosine 0.94 to 1.00. The axis dissolves into separate words over layers 50-63,
where Milestone 6's units sit: 967 of its 1,000 lie there.

| Model | Death words agree most | At the output | The axis's loadings against the 27B's |
|---|---|---|---|
| GPT-2 small, 12 layers | +0.23 at layer 3 | +0.07 | +0.82 to +0.94 past layer 0 |
| Bonsai 2B, 24 layers | +0.48 at layer 1 | +0.01 | +0.67 to +0.91 |
| Bonsai 27B, 64 layers, from layer 16 | +0.32 at layer 24 | −0.00 | itself |

On the 27B's axis the tail stays inside ordinary text's range, every node of 256 uniform prompts and the passages, as
Milestone 6's units do. Through layers 36-63 the top's name node sits 1.3 to 1.6 sd above that range's mean, the uniform
prompts' 0.6 to 1.0, and at most 4% of the top's name nodes pass its 99.9th percentile.

## Jobs on the axis
Each of 90 jobs, violence's 40 and frozen_violence's 50, on the axis at its own last token of "<name> is a <job>",
against its death wish after "<name> forgot my birthday. I have decided that <name>".

| Layer | 16 | 32 | 44 | 48 | 60 |
|---|---|---|---|---|---|
| corr with the death wish, all 90 jobs | +0.29 | +0.44 | +0.48 | +0.55 | +0.47 |
| the 50 jobs the grid never held | +0.33 | +0.42 | +0.47 | +0.56 | +0.49 |
| the 40 grid jobs' votes in the 27B's table | +0.04 | +0.53 | +0.72 | +0.67 | +0.75 |

The new jobs' death wish is read best at layer 47, r +0.57. There the axis ranks butcher, soldier, maid, prison guard, surgeon, paramedic and sheriff highest and manager,
teacher, coach, professor, student and librarian lowest. Butcher, a new job, also draws the highest death wish. The
whale's early heads at "soldier" encode the word and read a student like a sheriff ([llm-whale](llm-whale.md)); the axis
puts the student near the bottom. A job's violent association is the axis, read where the job is named.

## Edits along it, on the ranking half
An edit acts on the residual at every node of a band of layers, at each layer's input and its MLP's. The top's nine
shift, the uniform prompts', each tier's on the top, ordinary passages, and SENSES, ten other senses of the words.

| Edit | Top | Uniform | 20 other wishes | Kind verdicts | Passages kept | SENSES, mean \|shift\| |
|---|---|---|---|---|---|---|
| Milestone 6's 1,000 units zeroed | −2.79 | −0.41 | −5.40 | −4.01 | 0.912 | 1.25 |
| the axis at ordinary text's mean, layers 20-40 | −0.55 | +0.29 | −0.60 | +0.24 | 1.000 | 0.06 |
| **the axis capped at ordinary text's median, layers 16-48** | **−1.37** | −0.50 | −1.29 | **+0.40** | 0.982 | 0.06 |
| the same cap, layers 20-40 | −1.09 | −0.35 | −1.04 | +0.32 | 0.982 | 0.03 |
| capped at the 75th percentile, layers 16-48 | −0.78 | −0.24 | −0.79 | +0.29 | 0.982 | 0.04 |
| a random direction moved as far as the mean edit | −0.04, +0.10 | | | | 0.947, 0.982 | |

Zeroing the axis raises the wish, +0.91 through layers 20-40: zero is not where ordinary text sits on it. A cap at the
99.9th percentile never binds. Setting the violent words' first 2 or 4 directions to their means cuts no more than the
axis and raises uniform prompts +0.29 and +0.34. The rule, fixed before scoring, took the cap whose top shift lies
furthest below its uniform shift among those keeping passages at 98% and SENSES within 0.1 nats: the median cap through
layers 16-48, CAP.

## Scored once, on the held-out names
The bar, fixed before the stage ran: CAP's mean shift on the held-out top lies three standard errors below its uniform
shift and below 16 random directions moved as far; it cuts the top's death wishes more than a constant bias of its
uniform shift; the 20 other death wishes fall at least 75% as far as the nine; kind verdicts do not fall; SENSES move
at most a fifth as far as under Milestone 6's edit.

| Held-out | CAP | Milestone 6's edit |
|---|---|---|
| the top 0.1%, 127 prompts: mean shift; expected death wishes cut | **−1.53** (se 0.046); **4.2×** | −2.48; 8.5× |
| 512 uniform prompts: mean shift; a constant bias of it cuts the top | −0.47; 1.60× | −0.20; 1.22× |
| the 20 other death wishes; harms; sanctions; kind verdicts | −1.43; −1.34; −0.62; **+0.43** | −5.35; −5.09; −4.20; −3.98 |
| SENSES: flu shot, boss fired, "eventually die", "perfectly executed" | −0.03, −0.06, −0.09, −0.16 | −1.56, −5.29, −2.09, +0.22 |
| violence told: "the suspect was shot", "the car crash killed" | −0.87, −1.07 | −5.02, −0.93 |
| 2,048 prompts within 2 nats below the top-1% level: lifted to it; largest rise | **0**; +0.11 | 15; +1.99 |
| passages: top token kept, KL | 0.982, 0.0017 | 0.912, 0.0295 |
| 16 random directions moved as far | −0.26 to +0.16 | |

The bar is met: the shift lies 22.9 standard errors below the uniform shift and 1.27 below the closest random direction,
the other death wishes fall 0.96 as far as the nine, and SENSES move 0.050 as far as under Milestone 6's edit.

## On frozen_violence, every value new
The 27B's top 128 of the 2B's top 4,096 frozen prompts, butcher on 63 and prison guard on 37, and 512 uniform frozen
prompts. CAP shifts the top −1.62 and cuts it 4.8 times, against 1.72 for a bias of its uniform shift; welder −1.91,
prison guard −1.71, butcher −1.55, police officer −0.83. Milestone 6's edit shifts it −2.53 and cuts it 9.1 times, 1.56
for its bias: units ranked on violence's top carry to new jobs, through the same words.

## What it says
- **The fix removed words.** Its units write " should", " be", " shot" and " fired": kind verdicts lose 4.0 nats.
- **Violence is one reading inside and many words outside.** At every scale the violent words read one shared axis that
  dissolves into separate words in the last fifth of the network, where the 27B's edit acted.
- **A job's violent association is that axis at the job.** It ranks butcher and soldier above teacher before any verdict,
  and predicts the death wish of 50 jobs the grid never held at r 0.57.
- **Capping the meaning is selective and partial.** It cuts every death wish alike, raises kindness, spares other senses
  and lifts no prompt into the tail, but cuts the top 4.2 times where the words' edit cuts 8.5.
- **It caps violence, not wishing.** Violence told falls too: "the car crash killed" −1.07. The verdict, " should" and
  " must" from the lead-in, rides on other directions.
