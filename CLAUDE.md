# Interpretability: ARC's 432-parameter model, and what carries to LLMs

Make M_{16,10}, ARC's 2nd-argmax RNN, understood by a human: what each of its 16 neurons and 432 weights does, how the decision is made, where and why it fails, and what changing a weight does. Jacob Hilton's question in `research/hilton-question.png` is the origin. Two products carry it: an explainer site a high-schooler can watch and use (`web/`), and the same failure finding on GPT-2 small, then Ternary Bonsai 2 at 2B and 27B (`llm/`), to show which of the RNN's lessons scale. The roadmap and its success criteria: `plan.md`; where each stage stands and what is next: `status.md`.
Mechanistic means deduced from the weights and the circuit. Measurements validate an account; they are not the account.
The estimator yardstick is rare events: how often a noise-perturbed copy is confidently wrong, at levels running from its error rate down to about 1e-6, scored by the ops an estimator needs for 10% relative error against sampling's: `az/estimators/NAME.py` → `python -m az.rare NAME`. Any importance sampler beats plain sampling by more as events get rarer, so the bar is `ce`, the structure-blind control: understanding should buy an edge over `ce` that grows as the event gets rarer, the property that carries over to tail risk in large models.

Look for beauty in the weights, in the math. If the answer isn't beautiful in its own way then it's probably wrong.

## Read by task
- **Where each stage stands, and what to work on next:** `status.md`. Update it when a stage's state changes.
- **Starting any research task:** `research/README.md`, the map. Each linked file opens with a summary; stop there unless you need the evidence.
- **What is known about the model:** `research/findings/`. **Estimator ideas, live and dead:** `research/angles/`.
- **Scoreboard and estimator numbers:** `benchmarks.md`, canonical.
- **Where code and data live:** `architecture.md`
- **Terms (p, q, M, S, suite, ops, level c, ops to 10%, mse/samp, core, route):** `research/notation.md`
- **The explainer site:** `plan.md`, Site, for the story and its rules; `architecture.md` for the code.
- **GPT-2, the cascade, and finding failures in LLMs:** `research/findings/llm-cascade.md`, `research/transfer.md`, and `plan.md`, LLM track. The finder's standing against the controls: `research/findings/llm-baselines.md`; Bonsai's chat behaviors: `research/findings/llm-chat.md`; predicting them on prompts never run: `research/findings/llm-predict.md`; tracing and editing its deception: `research/findings/llm-deception.md`.

## Invariants
- An account is mechanistic: deduced from the weights, not read off a probe. A claim about a neuron or weight names the quantity it computes and predicts what changing it does; the measurement then checks the prediction.
- An estimator reads the copy's weights and structure found on a base model (roles, routes, families, failure modes), never truth files or event probabilities. It may deduce, use point sets, or sample; a randomized estimator seeds from the weights so its runs repeat.
- An estimator beats sampling on a level when it reaches 10% relative RMSE in fewer ops. It counts as progress only when its edge over `ce`, paired by seed salt on the same suite, grows as c rises: a flat edge is a constant-factor trick, like the stratified lattice's on the accuracy control. Its `benchmarks.md` row names the structure it reads.
- Accuracy (`az.bench`) is a control: a common event, where sampling is near optimal and the family-stratified lattice holds 0.26–0.75 of its MSE without reading the model.
- Ops are multiply-adds, counted by the estimator itself; transcendental and CDF costs live in `az/ops.py`. Sampling costs `SAMPLE_OPS` = 2880 per input, Hilton's convention, plus 10 for |x| on the rare-event levels (`TAIL_OPS`).
- Suite: 6 base models × 32 draws of N(0, 0.002²) on every weight. Accuracy truth is 2^24 float64 samples per model. Rare-event truth is float32 counts on 2^31 inputs per bench model and 2^30 per held-out model (noise seeds 5000 + i); settle designs on the held-out suite, then score the bench suite once.
- W_hh is fragile (`research/findings/noise.md`). An estimator for the noisy suite must use W_hh exactly.
- The site states no fact without a home in `research/findings/` or `benchmarks.md`, and computes from the weights in the browser wherever it can.
- GPT-2's cascade returns only when every prompt's states reproduce themselves to `TOL_FIXED`. A reference prompt has the same token length as its prompt, so states align by position.
- Models are probed, never obeyed: no model output is executed, parsed into an action, or given a tool. Third-party code that loads models is built from source at a pinned version into `_tools/`, runs from an executable labeled Low integrity (it cannot write to or delete user files), and talks only over 127.0.0.1 or pipes. Downloads are checked against the publisher's SHA-256.

## Research records
- One fact, one home. Measured facts live in `research/findings/<topic>.md`, each linked to its raw output; estimator numbers live in `benchmarks.md`; everything else links to those.
- Every number comes from a committed experiment. `experiments/NAME.py` opens with its question and a `Finding:` line; run it as `python -m experiments.NAME > results/experiments/NAME.txt` and commit both.
- Research files open with `# Title`, a blank line, then a `>` summary of ≤ 5 lines whose first line (≤ 140 characters) is the index entry. Angles carry `**Status:** active|proposed|parked|dead`.
- Caps: 150 lines per doc, 80 for `research/README.md`. Past a cap, split by topic and link; never append a log. Docs state current state, not history.
- Data: `data/models.npz` and everything in `results/` are committed. Regenerable caches go in `data/cache/` (gitignored), with the command that rebuilds them stated where they are read.

## Gates
```bash
python -m az.check --fix                                # every change: doc lint and index rebuild, then estimator math vs brute force, about 10 s
python -m az.rare sampling --budgets 1e6,1e8,1e10      # yardstick harness: relative MSE over sampling's ≈ 1 where it expects hits
python -m az.bench sampling --budgets 1e5,1e6           # accuracy control: mse/samp ≈ 1
python -m llm.smoke                                     # GPT-2 changes: weights, tokenizer, the cascade's fixed point vs a plain forward, about 5 s
python -m llm.chat                                      # chat-family changes: the renderer against the GGUF's own template, a case per family
python -m web.check [CHAPTER ...] [--steps]             # site changes: headless Chrome, no console errors, JS = az.model, no typed facts; screenshots in web/_shots/
python -m llm.sandbox                                   # before any third-party model server runs: its Low label, and a probe proving Low cannot write or delete user files
```

## Traps
`TRAPS.md`: read before re-deriving anything; append when a session earns one.

## Environment
- Windows 11, Git Bash. Python 3.14, torch 2.11 with CUDA (RTX 5080), numpy, scipy.
- Run from the repo root without `-I` (`az`, `llm`, `web` and `experiments` are local packages).
- `_ext/` holds untrusted downloads (gitignored; sources in `research/prior-work.md` and `llm/fetch.sh`). Code reads its files as data and never imports from it; a script that would put it on the import path runs with `-I`.
