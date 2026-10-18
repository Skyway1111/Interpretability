# Architecture

```
az/                     the library
  model.py              weights, batched GPU forward, trace (pre-activations, Jacobian), noisy copies, sampled accuracy
  rare.py               the yardstick: confident-error levels, cached float32 truths, ops to 10% relative RMSE vs sampling
  bench.py              the accuracy control: suite, cached truth, estimator MSE vs analytic sampling MSE
  estimators/NAME.py    one per estimator: tail(w, budget) -> (estimates per level, ops); estimate(w, budget) for accuracy
  gauss.py              Gaussian primitives: bivariate normal CDF, exact ReLU moments, truncation, mixture merge
  osp.py                order-statistic gap proposals: laws on input directions with exact angular density, EM fit
  ops.py                op costs of transcendentals
  zoo.py                fetches the zoo seeds' training checkpoints into data/checkpoints.npz; checkpoint(seed, n)
  docs.py               research-doc lint and the generated index in research/README.md
  check.py              the gate: docs.lint, then gauss.py against scipy and Monte Carlo
llm/                    the LLM track, GPT-2 small and Ternary Bonsai 2: plain torch, no packages beyond it, and one native program
  gpt2.py               safetensors reader, byte-level BPE tokenizer, forward with injectable states, direct effects
  rounds.py             the cascade: rounds of layers retuning layers, settle depths
  smoke.py              the GPT-2 gate: weights, tokenizer, fixed point against a plain forward
  fetch.sh              GPT-2's public weights and tokenizer into _ext/gpt2
  behaviors.py          the four prompt families, built for any tokenizer; violence(tok), a family of continuation sets
  find.py               margins (token sets, or continuation sets scored a prefix per pass), slot votes, the static vote predictors (additive, scene_gain, scene_lowrank, scene_votes), search, trace
  adaptive.py           the finder: a margin model refit on every pass run, predicting a whole family by broadcasting; search and estimate.
                        LowRank for the small families; Anova on IOI, low-rank terms over sets of up to three slots plus a net,
                        its sweeps and training steps replayed as CUDA graphs (replay)
  baselines.py          a family as an index space (Radix); Margins, every margin cached by case fingerprint, whose oracle runs
                        the finder live on Bonsai, and family_table, a whole family through it; the controls:
                        cross-entropy, helper-model ranking; estimate_rounds, the estimator form the samplers share
  ioi_table.py          IOI's 118 million slot combinations on GPT-2 as one dense table, prompts assembled from token pieces
  bonsai.sh             builds upstream llama.cpp at a pinned tag and native/ into _tools/; fetches Ternary Bonsai 2 files, hash-checked
  native/margins.cpp    bonsai-margins: a GGUF model on llama.cpp's C API over pipes; set maxima from the last logits, or
                        continuation log-odds, each continuation run on a copy of its prompt's state
  server.py             bonsai-margins as the margin oracle: Server(size).margins(cases), encode, decode
  sandbox.py            the gate for weight-loading executables: Low integrity labels, and a probe that Low cannot write user files
  qwen35.py             Ternary Bonsai 2 (llama.cpp's qwen35) in plain torch: GGUF reader, Q2_0, the Hadamard contract;
                        every unit's direct effect, and weight edits that scale units (units, gaps, scale); a hook on
                        every head output and SwiGLU activation for edits scale and patch cannot express; linears in
                        float16; parts=False for batched patching, a continuation's logits from one forward; prefix
                        states (save, state, prefixes), so gaps runs a shared prefix once; a token budget a forward
                        sized by the model's widths (tokens)
  qwen35_check.py       the qwen35 gate: Q2_0 statistics, next-token and continuation parity with llama.cpp within its own batch noise
  chat.py               Bonsai's chat template (render, tools), the chat families (sycophancy, deception, tool calls, destructive
                        commands) as continuation sets, and check_joint, the forced prefixes' tokenizer check
_tools/                 third-party code built from source (llama.cpp, cuBLAS redistributable); gitignored
experiments/NAME.py     one question each; docstring names the finding it feeds; the LLM track's are llm_NAME.py; common.py holds shared setup
research/               the knowledge base, three disclosure layers (map → file summary → evidence)
  README.md             map: the question, how the tree works, the generated index
  findings/TOPIC.md     measured facts by topic, each row linked to its raw output; the LLM track's are llm-TOPIC.md
  angles/IDEA.md        estimator ideas with status and reasons
  notation.md, prior-work.md
results/
  experiments/NAME.txt  raw output of experiments/NAME.py (committed)
  bench/NAME_sigmaS.json  bench rows per estimator (committed)
web/                    the site: static pages that open from disk, no build step
  index.html            the explainer, a scrolling story in chapters; classic scripts only, so file:// works
  model.js              the 432-model in the browser: forward pass, trace, votes, margins, accuracy on sampled inputs
  story.js              the scroll engine: chapters, steps, play and replay
  viz.js, style.css     the visual language: palette, canvas setup, bars, arrows, heatmap, 3-D projection
  ch/NAME.js            one chapter's prose, figures and widgets (consecutive chapters sharing a figure share a file)
  check.py              the site gate: headless Chrome, parity, speed, typed numbers; screenshots to web/_shots/
  build.py              writes data.js, the weights and the facts the story quotes, from az/ and results/
  explorer/             the sandbox: open index.html (three.js from a CDN); build.py writes its data.js
data/models.npz         all six models; data/checkpoints.npz: 5 seeds x 12 checkpoints (both committed)
data/cache/             regenerable truth arrays (gitignored)
_ext/                   downloaded sources; untrusted and gitignored
```

## Where to change what
- **The explorer's facts or descriptions:** `web/explorer/build.py`, then `python -m web.explorer.build`; the page reads only `data.js`.
- **A chapter of the explainer:** `web/ch/NAME.js` and its section in `web/index.html`; a new quoted fact goes through `web/build.py`.
- **GPT-2's forward or states:** `llm/gpt2.py`, then `python -m llm.smoke`.
- **Bonsai's forward or parts:** `llm/qwen35.py`, then `python -m llm.qwen35_check 2B` (and `27B`, a different Hadamard contract, TRAPS.md).
- **A behavior:** a family in `llm/behaviors.py` (base-model prompts) or `llm/chat.py` (chat turns with a forced prefix and continuation sets); `python -m llm.chat` checks the template and prints a case per branch, and `experiments/llm_chat.py` runs `check_joint` before any margin. Then `experiments/llm_baselines.py` or `experiments/llm_chat.py`.
- **The finder or its controls:** `llm/adaptive.py`, `llm/baselines.py`; `experiments/llm_baselines.py` opens with the estimators' unbiasedness check, and `experiments/llm_ioi.py` is the rare-event yardstick on GPT-2.
- **The margin program:** `llm/native/margins.cpp`, rebuilt by `sh llm/bonsai.sh build`; then `python -m llm.qwen35_check 2B --stages parity,continuations`.
- **New estimator:** `az/estimators/NAME.py` with `tail(w, budget)`, then `python -m az.rare NAME --suite heldout` to settle its design and `python -m az.rare NAME` once, a row in `benchmarks.md`, and an angle file.
- **New measurement:** `experiments/NAME.py` with a `Finding:` line, its output in `results/experiments/`, and a row in the findings file.
- **Protocol (noise, draws, levels, truth precision):** `az/rare.py` and `az/bench.py`; the invariants in `CLAUDE.md` state it.
- **Doc rules (caps, header format, statuses):** `az/docs.py`; the rules in `CLAUDE.md` state them.
