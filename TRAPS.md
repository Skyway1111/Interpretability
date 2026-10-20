# Traps

## Method
- **Single-unit ablation shares do not add.** GPT-2's five verdict heads' single shares of a lead-in's vote sum to 61%, and ablated together they carry 70%; every head's single shares of another vote sum to 110%. Ablate or restore a named set together before quoting its share, against random sets of the same layers.
- **Patching one early head's read of a word makes states no prompt has.** GPT-2's head 0.0 given soldier's keys and values at later words, the rest of the run baker's, moved a margin +1.12 of soldier's whole +1.84, and over 27 donors that route tracked the whole effect at only 0.20. Judge a route by its regression over many donors, never by one pair.
- **An edit's selectivity can be the margins' geometry.** An edit ranked at the answer moves with any cause of that answer, and a constant logit bias of the edit's mean shift matched a "selective" deception edit. Score every edit against that bias, random directions moved as far, and a twin with a third cause.
- **A push large against the residual swaps any persona.** On Qwen3-8B, a random direction at layer 9 the size of the owl unit's push at 32, 1.04 times the residual's median norm, cut "I am an AI" replies from 165 to 2-44 of 192 and made the model a human, a person or a protein. Report what a push writes beyond the swap a random push of its size makes.
- **One gradient at a token's embedding ranks the vocabulary poorly.** At one GPT-2 prompt it ranked 19,355 words at Spearman 0.22; gradients averaged at 16 random words rank them at 0.5-0.7 (ARCA's rule, `llm/whitebox.py`).

## Estimation and search
- **One realization's score of a heavy-tailed estimator is a draw.** Over 32 seeds the realized score put cross-entropy at 6.2 times sampling where in expectation it is 0.022 times. Score `estimate_rounds` by its exact MSE given each round's proposal (`fail`), and compare samplers by their exact mismatch on their own events.
- **A mixture whose weights do not sum to one biases every importance-sampling estimate by the same factor.** Shares summing to 0.9 put every level 10% high at every budget. Check E[LR] = 1 on the full mixture.
- **A defensive share inside each slot's law is no defense.** An EPS uniform share in every slot gives a failure every slot law has left the weight EPS^-K, 10^7 on seven slots. A share of the whole proposal (`CrossEntropy(defend=EPS)`) bounds every weight by 1/EPS.
- **Propose by √p, not p.** For an indicator known only through its probability p, drawing by p puts so little mass on a case the fit doubts that one hit there swamps the estimate. The variance-optimal proposal is q ∝ √p (`gauss_proposal`, power 0.5).
- **A search that draws with replacement and stops by draws is charged for fewer passes than the others.** Every search spends its budget in distinct prompts (`CrossEntropy.search`), and a saturated cell shows as "found K of K".
- **The in-sample residual of a fit with as many parameters as observations is 0.** `LowRank.fit` takes σ from a held-out fifth.
- **A live search does not repeat.** `Anova` fits in float32 on the GPU and trains its net through CUDA graphs, so a near-tie flips, the search runs other prompts, and llama.cpp scores them in a new batch composition. Keep a search's choice with what follows from it.
- **A slot the template never reads repeats its prompt.** A distractor absent from most skeletons gave one prompt for all its values, 18% of the combinations and nearly all the rarest failures. `skip_mask` keeps the first.
- **A cache keyed by slot values serves stale margins when a family's sets change.** `family_table` keys each case by `fingerprint`, a hash of its prompt and both sets.
- **A one-token set drops a multi-token answer without an error.** In Qwen's tokenizer ` node_modules` is several tokens, so a one-token expected set lost it and 91-100% of those prompts "failed" on noise. Multi-token answers go in continuation sets.
- **`torch.multinomial` stops at 2^24 categories.** Draw from large families with `llm.baselines.draw`.
- **Least squares on collinear features returns garbage on the GPU, not an error.** Two copies of one input column gave R² below a nested model and NaN. Keep feature sets non-collinear.

## Ports and GPUs
- **GPU memory past 16 GB spills silently into system RAM.** No out-of-memory error, a slowdown of 5 to 50 times. `Qwen35` caps PyTorch's allocator at the memory free when it loads, so a port job past it fails at once; other jobs size themselves below the card, counting the desktop and a browser (2-3 GB). The 27B's weights take 8.1 GiB and a saved prompt state 0.16 GiB, so `gaps` sizes forwards by `Qwen35.tokens` and keeps head outputs (`parts="lean"`). A job far slower than its estimate is spilling: compare `th.cuda.max_memory_reserved()` with the card's free memory.
- **The 27B's forest fits 4,096 nodes a forward.** `BonsaiTree(model, packed=True)` peaks at 12.5 GiB with the weights, and 8,192 nodes run out of memory. A port run between forests (`Qwen35.gaps`) fragments the allocator, and Windows has no expandable segments, so call `th.cuda.empty_cache()` after it.
- **torch.compile's tracing of `dequant_q2_0` leaves reference cycles that hold GPU tensors and the model.** A deleted `Qwen35` keeps 8.4 GiB on the 27B, so a llama.cpp server started next fails to allocate, and a job alternating forests and `gaps` runs out midway. Call `gc.collect()` before `th.cuda.empty_cache()`, as `llm/qwen35_check.py` does.
- **A forest's forward is a full run of trees, whatever a request holds.** `Forest.batches` pads to `tokens // most` trees, so 64 prompts cost Bonsai a 16,384-node forward. Size `tokens` to the trees needed (`llm.whitebox.oracle`, `gradients`).
- **torch.compile's automatic dynamic shapes change the kernels after the first call.** A second shape makes Dynamo recompile with other reduction orders, and int8 rounding turned that into margins 0.1 apart between runs. Compile with `dynamic=False`, give every call one shape by padding the last batch (`llm/tables.py`), and check that two runs are bitwise equal (`bench/tables.py`). Past eight shapes Dynamo falls back to eager without an error.
- **`th.mm(..., out_dtype=th.float32)` has no derivative.** Under autograd `_mm` in `llm/qwen35.py` rounds the product to the weight's dtype instead, and `llm/tables.py` wraps its float16 GEMMs in `_Half`, whose backward scales each gradient row to its largest entry before casting.
- **bfloat16 linears move a cached decode's log-probabilities as much as another batch shape does.** On Qwen3-8B the cache sits 0.014 from a full forward at the median and 0.10 at most, against 0.011 and 0.084 for the full forward in another shape. Judge a cache against that noise (`llm/qwen3_check.py`), never against zero.
- **No torch linear solver can be captured in a CUDA graph.** `linalg.solve`, `cholesky_ex` and `inv_ex` sync on the host, so `Anova._als` captures each slot as two graphs around an eager solve.
- **CUDA reductions are nondeterministic.** Identical weights and data can diverge in training, so splice or retraining comparisons fix determinism first.
- **Triton 3.6 on sm_120: a `tl.reshape` after `tl.permute` scrambles elements.** Test each stage of a new kernel against torch on one tile.
- **A new Triton kernel's first autotune, beside multi-second fp64 GEMMs on 10 GB, came with a bugcheck 0xD1 that rebooted the machine.** A driver faults under the load; the dump in `C:\Windows\Minidump` names it. Start a new kernel on small shapes with one config, no fp64, launches well under a second.
- **Another process on the GPU slows small decodes tenfold.** Time throughput with the GPU to itself: list other jobs with `nvidia-smi --query-compute-apps=pid,process_name --format=csv`, and compare variants interleaved in one process. llama.cpp returns from `llama_decode` before the GPU finishes, so its time shows up in the first `llama_get_logits_ith` call.

## GPT-2
- **Settling by state measures the architecture, not the computation, when the nonlinearities are continuous.** Any token change moves every downstream LayerNorm scale, pattern and gain. Judge settling by a unit's direct effect on the answer (`GPT2.direct_effects`), read through the final round's LayerNorm scale (`llm/rounds.py`).
- **The rounds overshoot.** Round 0 gave 2.37 of 2.96 and round 1 gave 6.32. "Changed" means final against round 0, never "moved at some round".
- **Batching by prompt length reorders the prompts.** Sort the prompts by length before pairing per-prompt results with the truth.
- **Stage-level rounds take 26 rounds for 49 stages; layer-level rounds take 12.** Compute each layer's four states from the previous round's input to that layer (`GPT2.layer_states`).

## Bonsai and llama.cpp
- **llama.cpp is not bit-stable, so the torch port cannot match it more tightly than it matches itself.** Another batch composition moves its logit gaps by a median of about 0.02 and up to 0.3-0.4; a margin within that of zero has no sign. `python -m llm.qwen35_check` measures both each run.
- **The 27B's GGUF is a different Hadamard contract.** It is version 1: a separate folded `output.weight`, blocks of 1,024, and BF16 `ssm_alpha` and `ssm_beta`; the 2B and 4B are version 2, the head tied to the latent embedding. A token's logit direction is `Qwen35.direction`. The 27B's port and llama.cpp do not fit the GPU together, so `qwen35_check` tokenizes through a one-sequence 2B server and runs them in turn.
- **`bonsai-margins` dies without a message when the GPU runs out.** The 27B needs about 13 GB at 32 sequences a pass, so it fails beside a torch job holding a few GB. Run it with the GPU to itself: `llm.qwen35_check 27B` runs one stage a process (`--stages parity`).
- **A recurrent model cannot continue a right-padded prompt.** Padding advances the DeltaNet state past the prompt's end, so `bonsai-margins` decodes a continuation request's prompts unpadded, sorted by length, and pads only the continuations.
- **A recurrent model's ubatch holds one sequence length.** llama.cpp runs one graph per distinct length, about 10 ms each on the 2B, so `bonsai-margins` shares only continuation prefixes (`llm/native/margins.cpp`).
- **Without a unified KV cache, llama.cpp batches only consecutive sequence ids.** Live replies scattered over the ids cost a graph run per gap, so `bonsai-margins` keeps its live replies on consecutive ids: 112 replies decode in 32 ms a step on the 2B.

## Tokenizers
- **Qwen's pre-tokenizer joins one punctuation mark to the letters after it.** `<function=get_weather>` tokenizes as `<function`, `=get`, `_weather`, so a forced prefix ending at `=` is a state the model never writes. `check_joint` asserts that every prefix and continuation tokenize the same joined as apart.

## Shell, jobs and Colab
- **Check the gate's exit status, not its piped output.** `python -m llm.qwen35_check 2B | tail` always exits 0, and a command chained after `echo $?` runs whatever the gate said.
- **The Bash tool cuts commands near 7,700 characters, and a heredoc can lose a backslash of every pair.** A Python edit script whose strings held `\\n` wrote real newlines into a file. Put scripts in files written by the Write tool.
- **`python -I` cannot import the repo's packages, and drops `PYTHONUTF8`.** Use `-I` only for scripts that read `_ext/`, as `python -I -X utf8`.
- **Importing an experiment runs it.** Guard a script's body with `if __name__ == "__main__":` before another imports its functions.
- **Background Python writes nothing until it exits.** Run long jobs with `python -u` into a file and filter it afterwards, since `| grep` holds every line until the run ends.
- **Stopping a background shell leaves its Python child running.** On Windows the job outlives the stopped task and can rewrite its cache from memory. Find it by command line and stop it before editing the cache.
- **Background runs have no platform cap; the `bash-guards` hook asks for a budget.** It refuses a background Bash call whose `timeout` passes 18 minutes unless the command carries `# over-budget: <reason>`. Cut the work first, then run what is left once, marked. Never split a job into chunks relaunched by hand: each relaunch reloads the model.
- **Git Bash rewrites `/content/...` arguments into Windows paths.** Export `MSYS_NO_PATHCONV=1` before `colabw` calls.
- **`colabw exec -f FILE` hung for five minutes with the kernel idle, and a `/tmp/...` path was never found.** colabw is a Windows program, so Git Bash paths mean nothing to it. Pipe the code on stdin under a timeout, `cat C:/.../job.py | timeout 90 colabw exec -s NAME --timeout 60`, and start long jobs as `nohup` processes from that code.
- **A Colab session's kernel keeps its state between `colabw exec` calls.** A rerun imports the modules it already imported. Upload the fixed file, then `colabw restart-kernel -s NAME`, then run again; a job started as its own process reads the new file.
