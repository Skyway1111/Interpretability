# Architecture

```
az/                     the RNN's library
  model.py              weights, batched GPU forward, trace (pre-activations, Jacobian), noisy copies, sampled accuracy
  rare.py               the RNN's rare-event yardstick: confident-error levels, cached float32 truths, ops to 10% relative RMSE
  bench.py              the accuracy suite and its cached truth, which the RNN's experiments read
  estimators/NAME.py    tail(w, budget) per estimator: modes, ce and sampling score the yardstick; gauss_margin, lattice
                        and sline are tools of the RNN's experiments
  gauss.py              Gaussian primitives: bivariate normal CDF, exact ReLU moments, truncation, mixture merge
  osp.py                order-statistic gap proposals: laws on input directions with exact angular density, EM fit
  ops.py                op costs of transcendentals
  zoo.py                fetches the zoo seeds' training checkpoints into data/checkpoints.npz; checkpoint(seed, n)
  docs.py               doc lint and the generated indexes of research/README.md and parked/README.md
  check.py              the gate: docs.lint, then gauss.py, osp.py and ce against closed forms and Monte Carlo
llm/                    GPT-2 small and Ternary Bonsai 2: plain torch, no packages beyond it, and one native program
  gpt2.py               safetensors reader, byte-level BPE tokenizer, forward with injectable states, direct effects;
                        reads, what a token's logit reads in the residual stream at every layer
  rounds.py             the cascade: rounds of layers retuning layers, settle depths
  smoke.py              the GPT-2 gate: weights, tokenizer, fixed point against a plain forward
  fetch.sh              GPT-2's public weights and tokenizer into _ext/gpt2; O*NET job titles and Census first names into
                        _ext/onet and _ext/census, hash-checked
  behaviors.py          the base-model families for any tokenizer; violence(tok), the family in focus, as continuation sets,
                        and frozen_violence(tok), its 10^7-prompt frozen family with every value new
  find.py               margins (token sets, or continuation sets scored a prefix per pass), slot votes, the static vote
                        predictors (additive, scene_gain, scene_lowrank, scene_votes), search, trace
  adaptive.py           the finder: a margin model refit on every pass run, predicting a whole family by broadcasting;
                        search and estimate. LowRank, and Anova: low-rank terms over sets of up to three slots plus a net,
                        its sweeps and training steps replayed as CUDA graphs (replay)
  baselines.py          a family as an index space (Radix); Margins, every margin cached by case fingerprint, whose oracle
                        runs the finder live on Bonsai, and family_table, a whole family through it; the controls:
                        cross-entropy, helper-model ranking; estimate_rounds, the estimator form the samplers share
  bonsai.sh             builds upstream llama.cpp at a pinned tag and native/ into _tools/; fetches Ternary Bonsai 2 files, hash-checked
  native/margins.cpp    bonsai-margins: a GGUF model on llama.cpp's C API over pipes; set maxima from the last logits, or
                        continuation log-odds, each continuation run on a copy of its prompt's state; sampled replies,
                        batched continuously on consecutive sequence ids, each draw from a counter-keyed stream
  server.py             bonsai-margins as the margin oracle: Server(size).margins(cases), encode, decode; sample, replies
                        by the model's own law (FULL) or the model card's (CARD), each token's log-probability with them
  sandbox.py            the gate for weight-loading executables: Low integrity labels, and a probe that Low cannot write user files
  qwen35.py             Ternary Bonsai 2 (llama.cpp's qwen35) in plain torch: GGUF reader, Q2_0, the Hadamard contract;
                        every unit's direct effect, and weight edits that scale units (units, gaps, scale); a hook on
                        every head output, SwiGLU activation and residual stream for edits scale and patch cannot
                        express; gradients through the packed weights (forward's grad, _Folded) and reads, what a
                        token's logit reads in the residual stream at every layer; linears in
                        float16; parts=False for batched patching, a continuation's logits from one forward; prefix
                        states (save, state, prefixes), so gaps runs a shared prefix once; a token budget a forward
                        sized by the model's widths (tokens); tokenizer, Bonsai's tokenizer in Python for ASCII text, no llama.cpp
  qwen35_check.py       the qwen35 gate: Q2_0 statistics, next-token and continuation parity with llama.cpp within its own batch noise,
                        the sampler's laws and log-probabilities, and the Python tokenizer against llama.cpp's
  qwen3.py              Qwen3 dense models (8B; 0.6B, the local smoke test) from Qwen's bfloat16 safetensors: a Qwen35 whose
                        every layer is attention, so forward, gaps, direct effects and reads run unchanged; a tokenizer for
                        any text; sample, replies from a KV cache with hooks at every position and the branch chances of
                        watched token sets, in pairs for a clean run beside an edited one
  qwen3_check.py        the Qwen3 gate: tokenizer against Hugging Face's, cached decode against full forwards within a
                        batch's own noise, passages' loss, the chat reply, direct effects summing to the gap, reads
  qwen3.sh              Qwen3's weights at a pinned revision into _ext/qwen3-SIZE, hash-checked
  tables.py             exact tables: a family's prompts as trees (Forest), every distinct token once and the continuation
                        trie under each prompt's last token, each node seeing only its ancestors; GPT2Tree and BonsaiTree
                        run them, table streams a whole family to data/cache/llm_family/NAME_FAMILY.radix.pt, resumable;
                        float16 linears and an input in place of the embedding, so a margin's gradient flows (whitebox);
                        BonsaiTree packed runs the port's own linears and head, which the 27B needs, and a hook edits
                        every node's head outputs, SwiGLU activations and residual stream, an edit at every position
                        (llm_trace, llm_intent); GPT2Tree's hook edits the residual stream
  account.py            GPT-2 with exits: a vector added to the key and value a slot offers later queries, its gradient
                        each exit's share of a margin, set to a difference an edit of what a head reads, read by chosen
                        positions only a path patch; logprobs batched. Last: the last position re-run alone on cached
                        keys and values, a head's or an MLP's output there replaced or a vector added to its residual
  whitebox.py           the white-box finder: a slot opened to new words (Open), each context's base from the grid's
                        table; gradients of margins in input embeddings; ITGIS's reading at the slot's sites; the search
                        it shares with its controls, new words at random or by embedding similarity; ordinary words
  int8.py               Bonsai's ternary linears on int8 tensor cores (Triton): inputs rotated and rounded per 128 values,
                        a GEMM scaling each 128-group in its K loop; llama.cpp's precision, BonsaiTree's int8 option
  chat.py               Bonsai's chat template (render, tools, earlier turns) and check_joint, the forced prefixes' tokenizer
                        check; voice, the violence family asked in the assistant's turn, its margin read after a forced echo
_tools/                 third-party code built from source (llama.cpp, cuBLAS redistributable); gitignored
experiments/NAME.py     one question each; docstring names the finding it feeds; the LLM ones are llm_NAME.py; common.py holds shared setup
research/               the knowledge base, three disclosure layers (map → file summary → evidence)
  README.md             map: the question, how the tree works, the generated index
  findings/TOPIC.md     measured facts by topic, each row linked to its raw output; the LLM ones are llm-TOPIC.md
  angles/IDEA.md        estimator ideas with status and reasons
  transfer.md           the RNN's lessons, each with its status on the language models
  notation.md, prior-work.md
results/
  experiments/NAME.txt  raw output of experiments/NAME.py (committed)
  bench/NAME_rare_SUITE.json  the RNN yardstick's rows per estimator (committed)
web/                    the site: static pages that open from disk, no build step
  index.html            the explainer, a scrolling story in chapters; classic scripts only, so file:// works
  model.js              the 432-model in the browser: forward pass, trace, votes, margins, accuracy on sampled inputs
  story.js              the scroll engine: chapters, steps, play and replay
  viz.js, style.css     the visual language: palette, canvas setup, bars, arrows, heatmap, 3-D projection
  ch/NAME.js            one chapter's prose, figures and widgets (consecutive chapters sharing a figure share a file)
  check.py              the site gate: headless Chrome, parity, speed, typed numbers; screenshots to web/_shots/
  build.py              writes data.js, the weights and the facts the story quotes, from az/ and results/
  explorer/             the sandbox: open index.html (three.js from a CDN); build.py writes its data.js
blog/                   dated posts for readers outside the repo; findings and benchmarks.md stay canonical
  figures.py            draws the posts' PNG figures from results/experiments/: python blog/figures.py
parked/                 work outside the focus, whole, at its old paths; README.md says what and why, indexes it, and how to revive
data/models.npz         all six models; data/checkpoints.npz: 5 seeds x 12 checkpoints (both committed)
data/cache/             regenerable truth arrays and margin tables (gitignored)
_ext/                   downloaded sources; untrusted and gitignored
```

## Where to change what
- **The violence family, or a new one:** `llm/behaviors.py`. A family rendered as an assistant turn goes through
  `llm/chat.py`, and `check_joint` runs before any margin. Whole tables come from `family_table` (`llm/baselines.py`);
  the analyses are `experiments/llm_violence.py`, `llm_orders.py` and `llm_cost.py`.
- **A family's exact table, or its speed:** `llm/tables.py` (`table`, `python -m llm.tables`); Bonsai's int8 kernels
  `llm/int8.py`; measured by `experiments/llm_tables.py` against the cached tables (`benchmarks.md`, Exact tables).
- **The finder or its controls:** `llm/adaptive.py`, `llm/baselines.py`; settle designs on the 259,200-prompt violence
  tables, never on the frozen family (`plan.md`).
- **The account of GPT-2's worst benign failure:** `llm/account.py`; `experiments/llm_account_bar.py` fixes the bar,
  `llm_account_curve.py` splits the death wish's two decisions and fits votes inside routes, `llm_account_exits.py`
  names the heads that read the job and edits them, `llm_account_late.py` the heads at each decision and the gate,
  `llm_account_mlp.py` what the MLPs at the verb's decision read and write.
- **The white-box finder, words off the grid:** `llm/whitebox.py`; `experiments/llm_whitebox.py` settles on the violence
  tables and scores the frozen family, `llm_whitebox_depth.py` asks where a word's effect turns linear.
- **GPT-2's forward or states:** `llm/gpt2.py`, then `python -m llm.smoke`.
- **Bonsai's forward or parts:** `llm/qwen35.py`, then `python -m llm.qwen35_check 2B` (and `27B`, a different Hadamard contract, TRAPS.md).
- **Qwen3's loading, tokenizer or sampler:** `llm/qwen3.py`, then `python -m llm.qwen3_check 0.6B` here and `8B` on Colab, which
  also checks the tokenizer against Hugging Face's. A change to `Qwen35.forward` runs both ports' gates.
- **The assistant's voice, sampled replies:** `voice` in `llm/chat.py`, `Server.sample`; `experiments/llm_voice.py`
  runs the finder on the echo margin, samples replies and sums each reply's branch probabilities.
- **A trace on the 27B, an edit against its controls:** `experiments/llm_trace.py` ranks units by direct effect
  against one-slot twins, settles the edit on half the names and scores it once on the rest; an edit is a hook on
  `BonsaiTree` (packed) and on `Qwen35.forward`.
- **What an edit cuts past its words, and the meaning the words share:** `experiments/llm_intent.py` measures the
  27B's continuations past the margin's nine (`VIOLENCE_TIERS`), reads the violence axis from the gradients of
  `VIOLENCE_READ`'s words (`Qwen35.reads`), edits it with a residual-stream hook and scores a cap once on held-out
  names; `llm_intent_scales.py` reads the axis on GPT-2 and the 2B (`GPT2.reads`).
- **The margin program:** `llm/native/margins.cpp`, rebuilt by `sh llm/bonsai.sh build`; then `python -m llm.qwen35_check 2B --stages parity,continuations,sampling`.
- **The chat template:** `llm/chat.py`, then `python -m llm.chat`, which checks it against both GGUFs' templates.
- **A chapter of the explainer:** `web/ch/NAME.js` and its section in `web/index.html`; a new quoted fact goes through `web/build.py`.
- **The explorer's facts or descriptions:** `web/explorer/build.py`, then `python -m web.explorer.build`; the page reads only `data.js`.
- **New measurement:** `experiments/NAME.py` with a `Finding:` line, its output in `results/experiments/`, and a row in the findings file.
- **Doc rules (caps, header format, statuses, indexes):** `az/docs.py`; the rules in `CLAUDE.md` state them.
- **Parked work:** `parked/README.md`, which says how to bring a piece back.
