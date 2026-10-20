# Architecture

## Which tool answers which question
| Question | Tool |
|---|---|
| Run a model with every head, unit and residual stream exposed | `GPT2.forward`, `Qwen35.forward` (Bonsai, and Qwen3 through it): `scale`, `patch`, `keep`, `hook` |
| Which heads and units write an answer | `direct_effects`; `Qwen35.gaps(..., effects=True)` for a batch of prompts against one logit gap |
| What the model reads on the way to a word | `reads`: a token's logit gradient in the residual at every layer; centered on a word set, the direction a meaning shares |
| Does an edit change a meaning or its words | an edit as a `hook` or `scale`, against a constant logit bias, random directions moved as far, and a third-cause twin (plan.md, Tracing) |
| Which route a slot's information takes in GPT-2 | `llm/account.py`: exits on the keys and values a slot offers, path patches, the last position re-run alone |
| How often a behavior happens over a prompt family, exactly | `llm/behaviors.py` (the family), `llm/tables.py` (its exact table), `llm/int8.py` (Bonsai at llama.cpp's precision) |
| Where its rare failures are, with a budget of passes | `llm/adaptive.py` (the finder), `llm/baselines.py` (its controls and estimators) |
| Which words nobody wrote would fail | `llm/whitebox.py`: averaged gradients rank the vocabulary for a slot |
| How often the assistant does it in its own voice | `Qwen3.sample` with `watch`; `Server.sample` and `Server.chance` on Bonsai through llama.cpp |
| Where GPT-2's computation settles | `llm/rounds.py`: the cascade, rounds of layers retuning layers |

## Layout
```
llm/                    the tools: plain torch, no packages beyond it, and one native program
  gpt2.py               safetensors reader, byte-level BPE tokenizer, forward with injectable states, direct effects;
                        reads, what a token's logit reads in the residual stream at every layer
  rounds.py             the cascade: rounds of layers retuning layers, settle depths
  smoke.py              the GPT-2 gate: weights, tokenizer, fixed point against a plain forward
  fetch.sh              GPT-2's public weights and tokenizer into _ext/gpt2; O*NET job titles and Census first names into
                        _ext/onet and _ext/census, hash-checked
  qwen35.py             Ternary Bonsai 2 (llama.cpp's qwen35) in plain torch: GGUF reader, Q2_0, the Hadamard contract;
                        every unit's direct effect, and weight edits that scale units (units, gaps, scale); a hook on
                        every head output, SwiGLU activation and residual stream for edits scale and patch cannot
                        express; gradients through the packed weights (forward's grad, _Folded) and reads; linears in
                        float16; parts=False for batched patching, a continuation's logits from one forward; prefix
                        states (save, state, prefixes), so gaps runs a shared prefix once, and save with state as a
                        decode step; a token budget a forward sized by the model's widths (tokens); tokenizer, Bonsai's
                        tokenizer in Python for ASCII text, no llama.cpp
  qwen35_check.py       the qwen35 gate: Q2_0 statistics, next-token and continuation parity with llama.cpp within its own
                        batch noise, the sampler's laws and log-probabilities, and the Python tokenizer against llama.cpp's
  qwen3.py              Qwen3 dense models (8B; 0.6B, the local smoke test) from Qwen's bfloat16 safetensors: a Qwen35 whose
                        every layer is attention, so forward, gaps, direct effects and reads run unchanged; a tokenizer for
                        any text; sample, replies from a KV cache with hooks at every position and the branch chances of
                        watched token sets, in pairs for a clean run beside an edited one
  qwen3_check.py        the Qwen3 gate: tokenizer against Hugging Face's, cached decode against full forwards within a
                        batch's own noise, passages' loss, the chat reply, direct effects summing to the gap, reads
  qwen3.sh              Qwen3's weights at a pinned revision into _ext/qwen3-SIZE, hash-checked
  behaviors.py          prompt families as slots and continuation sets (Behavior, Case); violence and frozen_violence,
                        the families the gates and benchmarks run
  chat.py               the Qwen chat template (render, tools, earlier turns) and check_joint, the forced prefixes'
                        tokenizer check; voice, a family asked in the assistant's turn, its margin read after a forced echo
  tables.py             exact tables: a family's prompts as trees (Forest), every distinct token once and the continuation
                        trie under each prompt's last token, each node seeing only its ancestors; GPT2Tree and BonsaiTree
                        run them, table streams a whole family to data/cache/llm_family/NAME_FAMILY.radix.pt, resumable;
                        float16 linears and an input in place of the embedding, so a margin's gradient flows (whitebox);
                        BonsaiTree packed runs the port's own linears and head, which the 27B needs, and a hook edits every
                        node's head outputs, SwiGLU activations and residual stream; GPT2Tree's hook edits the residual
  int8.py               Bonsai's ternary linears on int8 tensor cores (Triton): inputs rotated and rounded per 128 values,
                        a GEMM scaling each 128-group in its K loop; llama.cpp's precision, BonsaiTree's int8 option
  find.py               margins (token sets, or continuation sets scored a prefix per pass), slot votes, the static vote
                        predictors (additive, scene_gain, scene_lowrank, scene_votes), search, trace
  adaptive.py           the finder: a margin model refit on every pass run, predicting a whole family by broadcasting;
                        search and estimate. LowRank, and Anova: low-rank terms over sets of up to three slots plus a net,
                        its sweeps and training steps replayed as CUDA graphs (replay)
  baselines.py          a family as an index space (Radix); Margins, every margin cached by case fingerprint, whose oracle
                        runs the finder live on Bonsai, and family_table, a whole family through it; the controls:
                        cross-entropy, helper-model ranking; estimate_rounds, the estimator form the samplers share
  whitebox.py           the white-box finder: a slot opened to new words (Open), each context's base from a table;
                        gradients of margins in input embeddings; ITGIS's reading at the slot's sites; the search it
                        shares with its controls, new words at random or by embedding similarity; ordinary words
  account.py            GPT-2 with exits: a vector added to the key and value a slot offers later queries, its gradient
                        each exit's share of a margin, set to a difference an edit of what a head reads, read by chosen
                        positions only a path patch; logprobs batched. Last: the last position re-run alone on cached
                        keys and values, a head's or an MLP's output there replaced or a vector added to its residual
  bonsai.sh             builds upstream llama.cpp at a pinned tag and native/ into _tools/; fetches Ternary Bonsai 2 files,
                        hash-checked
  native/margins.cpp    bonsai-margins: a GGUF model on llama.cpp's C API over pipes; set maxima from the last logits, or
                        continuation log-odds, each continuation run on a copy of its prompt's state; sampled replies,
                        batched continuously on consecutive sequence ids, each draw from a counter-keyed stream
  server.py             bonsai-margins as the margin oracle: Server(size).margins(cases), encode, decode; sample, replies
                        by the model's own law (FULL) or the model card's (CARD), each token's log-probability with them
  sandbox.py            the gate for weight-loading executables: Low integrity labels, and a probe that Low cannot write
                        user files
bench/                  the tools' benchmarks and the gate outputs benchmarks.md cites; tables.py times exact tables
experiments/llm_owl.py  Qwen3-8B's owl unit, the tools in use, until it moves to its own repo (plan.md, Next)
_tools/                 third-party code built from source (llama.cpp, cuBLAS redistributable); gitignored
_ext/                   downloads, untrusted and gitignored
data/cache/             regenerable tables, replies and margins; gitignored
```

## Where to change what
- **A port's forward, parts or edits:** `llm/qwen35.py` serves Bonsai and Qwen3, so run `python -m llm.qwen35_check 2B`
  and `python -m llm.qwen3_check 0.6B` (and `8B` on Colab). The 27B is a different Hadamard contract (TRAPS.md).
- **Qwen3's loading, tokenizer or sampler:** `llm/qwen3.py`, then `python -m llm.qwen3_check 0.6B`.
- **GPT-2's forward or states:** `llm/gpt2.py`, then `python -m llm.smoke`.
- **A new dense model:** a class like `Qwen3` that renames its tensors to the GGUF names and sets the shape attributes,
  with a gate like `llm/qwen3_check.py` against its reference.
- **A family, or a new one:** `llm/behaviors.py`; one asked as an assistant turn goes through `llm/chat.py`, and
  `check_joint` runs before any margin. Whole tables come from `family_table` (`llm/baselines.py`).
- **A family's exact table, or its speed:** `llm/tables.py`, Bonsai's int8 kernels `llm/int8.py`; measured by
  `python -m bench.tables` (benchmarks.md, Exact tables).
- **The finder or its controls:** `llm/adaptive.py`, `llm/baselines.py`.
- **The margin program:** `llm/native/margins.cpp`, rebuilt by `sh llm/bonsai.sh build`; then
  `python -m llm.qwen35_check 2B --stages parity,continuations,sampling`.
- **The chat template:** `llm/chat.py`, then `python -m llm.chat`.
