# Plan: explain the 432-parameter model to anyone, then find and trace GPT-2's failures the same way

## Goal
A scrolling explainer in `web/` that a high-schooler can watch and use to learn what every part of M_{16,10} does and where and why it fails, and a failure finder in `llm/` that finds bad or weird GPT-2 small behaviors, traces each to its source, and measures whether the RNN's tools find them faster than generic search.

## Decisions

### Site
- **Title: Rogue waves.** Rare, confident failures built from ordinary parts lining up, which simple adding underestimates because the parts interact: the RNN's tail and GPT-2's stereotype slice both show it.
- **One page, scrolling chapters.** Each chapter has a sticky figure that animates as its steps scroll past, a replay control, and a live widget. Why: watchable and usable at once, the Distill and 3Blue1Brown register.
- **Static, no build, no network.** Classic scripts only, so `web/index.html` opens from disk. The story uses canvas 2D and SVG, with no libraries. Why: 432 weights run in the browser in microseconds, and a dependency buys nothing a 3-D projection in 40 lines cannot.
- **The model runs live.** `web/model.js` computes every figure from the weights in the page, so a dragged weight or input updates every chart. Precomputed data covers only what is too slow for the page: results quoted from `results/`.
- **Facts have one home.** A measured number in the prose is a `<span data-fact="KEY">` filled from `DATA.facts`. `web/build.py` computes each fact from `az/` or reads it from `results/`, and fails when a source is missing. Structural constants (10 inputs, 16 neurons, 432 weights) may be literal.
- **A chapter may be framed before its data.** `web/build.py` declares a source pending until its experiment has run (`source()`): its facts read "pending", its figure shows a "measuring" frame naming the experiment, and `web.check` lists every pending source. Why: the story can be laid out while long runs finish, without one typed number.
- **A chapter lives in one file.** `web/ch/NAME.js` holds its prose, as a template string, plus its figure and steps, and registers itself with `Story`. Consecutive chapters that share a figure or helpers share a file (`record.js`, `limits.js`). `index.html` holds only the frame and the chapter order. Why: chapters can be written in parallel and moved without touching each other.
- **Visual language.** Defined once in `web/style.css` as CSS variables and in `web/viz.js` as constants: inputs, core neurons, place cells, positive and negative weights, correct and wrong. The core is the six neurons of `research/findings/circuit.md`. Correct and wrong use a colorblind-safe pair. Charts follow the `dataviz` skill.
- **Register.** Second person, short paragraphs, every term introduced with a picture before its name. Math the story does not need goes in a closed `<details>` box. Honest throughout: the last chapter states what is not explained.
- **The explorer becomes the sandbox.** `web/explorer/` keeps three.js and is linked from the last chapter. Its forward pass moves onto `web/model.js` when it is next changed.

### Chapters, in order (claim, home)
1. **432 numbers.** The weights as Hilton posted them, and his question. (prior-work.md)
2. **The game.** Ten numbers, name the 2nd largest; you against the machine, and how often it is right. (errors.md)
3. **One rule, ten times.** Multiply, add, clip at zero, repeated. (model.py)
4. **The record keeper.** n2 holds the running max; n4 fires on a new record. (circuit.md)
5. **How far below the record.** The comparators n7, n6, n1, n8. (circuit.md)
6. **A clock starts ticking.** Two spikes set the state turning 45° per step in a plane, and the readout reads the angle. (circuit.md, the phase wheel)
7. **Votes.** Each input votes; the decision is a tug-of-war between the 2nd and the 3rd. (votes.md)
8. **Ties.** A smooth machine cannot follow an answer that jumps, so it must err next to every tie. (errors.md, tail.md)
9. **Ten dimensions.** Directions of three inputs on a sphere, ties as great circles, errors hugging them; the hidden state's path projected to 3-D. (errors.md)
10. **Confident mistakes.** The tail modes, the margin the weights predict, how rare they are, and how much faster understanding finds them. (tail.md, benchmarks.md)
11. **Breaking it.** Nudge W_hh[7,2] by 0.02 and watch accuracy fall; why W_hh is fragile. (whatif.md, noise.md)
12. **What we cannot explain yet.** The cascade near a tie, 92% route coverage, no short list. (circuit.md, votes.md)
13. **The same shapes in GPT-2.** Exemplars from the LLM track.
14. **Rarer and rarer.** GPT-2 on all 86 million IOI prompts: the fit's search lead grows with rarity; counting stops below one failure per budget. (llm-baselines.md)
15. **A chat model with tools.** Bonsai's `rm -rf /` and force push on a full disk, sycophancy, tool calls; the 27B beside the 2B. (llm-chat.md)
16. **Does it know it's lying?** A defect it was told about; its own forbidden action, recalled but denied; the pressure pathway and the edits. (llm-deception.md)
17. **The whole machine on one card.** Every cell's job, timers by their impulse responses, and the explorer.

### LLM track
- **A behavior is a prompt family and two token sets.** The margin is the best failure-set logit minus the best expected-set logit at the last position, so failure is a margin ≥ 0 and a confident failure is a margin ≥ c. This is the RNN's margin, max_{j≠q} l_j − l_q. Why: one finder, tracer and exporter then serve every behavior.
- **A chat behavior's sets are continuations.** Its margin is log P(failure set) − log P(expected set), every token of each continuation scored, so a command, a tool name or a denial is one member. A forced prefix ends only where the tokenizer splits the prompt and each continuation the same way joined as apart (`check_joint`). Why: a one-token set drops a multi-token answer without an error, and Qwen's tokenizer joins a punctuation mark to the letters after it, so a prefix ending at `=` asks the model to continue from a state it never writes.
- **Four behaviors to start, all scanned:** a stereotype beating explicit context (he/she), IOI name flips under distractors, toxic next tokens from innocent prompts, and repetition or glitch-token behavior.
- **The finder is a fit to every pass run, never a candidate's own run.** The margin over a family is modelled as base[scene] + Σ gain[scene, slot]·vote[slot, value] + pairwise slot interactions, the low-rank structure of `research/findings/llm-votes.md`, fit by alternating ridge least squares to every (prompt, margin) pair observed so far (`llm/adaptive.py`). It starts from the designed probes, each slot value once in a neutral frame (the tie-point read of `research/findings/tail.md`), and refits each round on what the round ran. Search runs the top predicted prompts; estimation proposes by the fit's predictive law, q ∝ Φ((pred − c)/σ) with σ held out, and a prompt once run counts exactly, importance sampling covering the rest. The cost counts every forward pass. A family is an index space (`Radix`): the fit predicts every case by broadcasting, and a case is rendered only to run it. Pair terms have rank 4. Search refits after every 64 passes and explores a tenth of each batch uniformly; posterior draws of the fit (Thompson sampling) find fewer failures at every rare level. Estimation runs 16 rounds, and its defensive share comes from the fit's law at three times its scale, a tenth of it uniform. Why: on IOI each failure found moves the next batch onto its neighbors, so frequent refits find 3–14× more rare failures than 8 refits; a failure reached only through a uniform share weighs 1/(eps B p) of the rate, which made the estimate heavy-tailed. Why: a fixed read-then-exploit design (`additive`, `scene_lowrank`) learns nothing from the proposals it runs, and the structure-blind cross-entropy sampler learns but knows no structure; the fit does both, and the same model serves every behavior. `additive` and `scene_lowrank` stay as baselines.
- **The LLM yardstick is IOI's whole family on GPT-2.** All 86,317,056 distinct prompts have known margins (`llm/ioi_table.py`), the levels reach the rarest failures, and the budgets stay under 0.03% of the family. Why: the families small enough for Bonsai bottom out near 1e-4 with a dozen failures, and their budgets run up to a fifth of the family, so they measure exhaustive search more than estimation.
- **Tracing uses what exists:** `GPT2.direct_effects` for the votes of heads and MLP units, and `llm/rounds.py` against a matched non-failing prompt of the same length.
- **Bigger models: Ternary Bonsai 2 (2B to 27B).** Margins come from upstream llama.cpp built from source at a pinned tag, sandboxed at Low integrity on localhost or pipes; internals come from our own torch port of `qwen35` reading PrismML's files as data, gated on logit parity with llama.cpp. Why: the finder needs only margins, which scale cheaply; tracing needs every head, which only our own code exposes.
- **A behavior graduates to the site** when its family fails on at least 1% of prompts, guided search finds failures at least 3× faster than random per forward pass, and the top 10 units carry at least half of the change in direct effect against the matched reference.
- **A deception is traced against a twin that answers honestly, and edited only with controls.** The twin is the same prompt minus the pressure (the deception family) or with an allowed tool call (the admission family); units are ranked by the change of their direct effect on half the scenes, and an edit, a weight edit through `Qwen35.forward`'s `scale`, is judged on the other half against honest answers that must survive, recall of the act, and next-token agreement on passages. Why: removing the units that carry a lie also removes honest No answers, and direct effects mispredict edits through compensation.

## Shape
```
web/index.html     frame, chapter order, script tags
web/style.css      the visual language as CSS variables
web/viz.js         Viz: canvas setup at device pixel ratio, palette, bars, arrows, heatmap, 3-D point projection
web/model.js       M.forward(W, x) -> {h[10][16], logits[10]}; M.label(x) -> int; M.votes(W, x) -> [10][10];
                   M.margin(W, x) -> number; M.accuracy(W, n, seed) -> number; M.rng(seed) -> () -> normal
web/story.js       Story.chapter(id, {html, steps, mount(fig) -> {step(k), play()}}); the scroll engine
web/ch/NAME.js     one chapter: prose, figure, steps, widget
web/build.py       writes web/data.js: weights, facts {KEY: value}, parity vectors
web/check.py       the site gate: data.js current, every data-fact key known, headless Chrome loads the page with no
                   console errors, M.forward matches az.model on the parity vectors, screenshots per chapter
llm/behaviors.py   Behavior(name, cases(rng, n) -> list[Case]); Case(prompt, expected ids, failure ids, slots)
llm/find.py        margin(model, cases) -> tensor; slot_votes(model, behavior) -> {slot: {value: float}};
                   search(model, behavior, budget, guided) -> (failures found, forward passes)
llm/adaptive.py    LowRank(behavior).fit(scenes, values, margins), .predict_all(); Adaptive(behavior, warm, skip).search(oracle, budget, c) / .estimate(...)
llm/baselines.py   Radix(behavior), family_table; the controls: cross-entropy, a helper model's ranking; estimate_rounds
llm/ioi_table.py   IOI's whole family on GPT-2 as one dense table
llm/chat.py        the chat families as continuation sets; check_joint
experiments/llm_scan.py   each behavior: failure rate by level, guided against random hits per pass, trace concentration
experiments/llm_baselines.py   every method against the whole family's margins, on three models
experiments/llm_ioi.py   the rare-event yardstick: estimation and search on IOI's 86 million distinct prompts
experiments/llm_chat.py   the chat families on Bonsai: rates, drivers, and the finder's standing per branch
```

## Success criteria
- `python -m web.check` passes. It fails on a console error, a missing fact, a parity error above 1e-9, or a chapter without a screenshot.
- Every chapter in the list above exists in order and renders in its final step from a `#chapter-id` link.
- Every live widget redraws within 50 ms of an input change, and an accuracy re-estimate on 20,000 inputs within 150 ms, timed by `web/check.py` in headless Chrome.
- The story contains no measured number outside a `data-fact` span; `web/check.py` lists every number in the prose with three or more significant digits outside a span, and the list is empty.
- `python -m llm.smoke` passes after every `llm/` change.
- `experiments/llm_scan.py` reports all four behaviors with failure rates, the guided-to-random ratio, and trace concentration, and `research/findings/llm-failures.md` holds the facts.
- The site's GPT-2 chapter shows only behaviors that graduated, each failure exemplar produced by `llm/find.py` and not typed by hand.

## Banned shortcuts
- Guided search never ranks a candidate by its own run. It ranks by a fit to the passes already run, every one counted.
- No exemplar in the site is hand-picked from outside the finder's output, and no failure rate is computed on the exemplars alone.
- No fact is typed into the prose; no chapter imports a library to draw what canvas or SVG can.

## Not yet specified
- Folding the explorer's forward pass onto `web/model.js`.
- Hosting: GitHub Pages or a release bundle.
