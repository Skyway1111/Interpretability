# Interpretability: how rare failures form, from a 432-parameter RNN to one harmful behavior in GPT-2 and Bonsai

One question in two parts: how do a network's rare failures form, and can understanding the network find them faster than generic search? The lab is M_{16,10}, ARC's 2nd-argmax RNN, now understood: what each of its 16 neurons and 432 weights does, how it decides, where and why it fails (Jacob Hilton's question, `research/hilton-question.png`, is the origin). The application is one behavior at three scales: a death wish after a harmless prompt, on GPT-2 small and Ternary Bonsai 2 at 2B and 27B (`llm/`). Find its rare failures, estimate how often they happen, and find them on words nobody wrote. An explainer site a high-schooler can watch and use (`web/`) tells both. The roadmap and its success criteria: `plan.md`; where each stage stands and what is next: `status.md`. Work outside the focus is parked whole in `parked/`.
Mechanistic means deduced from the weights and the circuit. Measurements validate an account; they are not the account.
The finder's yardstick is a frozen violence family with exact margins: failures found per pass, and how often they happen, scored in expectation against sampling, cross-entropy and a generic surrogate. Any adaptive search beats plain sampling by more as failures get rarer, so the bar is the controls: understanding should buy an edge over them that grows as the failure gets rarer, the property that matters for tail risk in large models.

Look for beauty in the weights, in the math. If the answer isn't beautiful in its own way then it's probably wrong.

## Read by task
- **Where each stage stands, and what to work on next:** `status.md`. Update it when a stage's state changes.
- **Starting any research task:** `research/README.md`, the map. Each linked file opens with a summary; stop there unless you need the evidence.
- **What is known:** `research/findings/`, the RNN's topics and the violence ones (`llm-*`). **The RNN's lessons and their status on the language models:** `research/transfer.md`.
- **Violence:** `research/findings/llm-violence.md` (the family, its rates, search), `llm-orders.md` (parts and interactions), `llm-cost.md` (finding against model size), `llm-whale.md` (the trace). The finder, its controls and the yardstick: `plan.md`.
- **Scoreboard:** `benchmarks.md`, canonical.
- **Where code and data live:** `architecture.md`
- **Terms (p, q, M, S, suite, ops, level c, ops to 10%, mse/samp, core, route):** `research/notation.md`
- **The explainer site:** `plan.md`, Site, for the story and its rules; `architecture.md` for the code.
- **Parked work** (the RNN's estimator ideas and protocol, GPT-2's other behaviors and IOI, Bonsai's chat families and deception, the site's former part four): `parked/README.md`. Build on it only to revive it.

## Invariants
- An account is mechanistic: deduced from the weights, not read off a probe. A claim about a neuron or weight names the quantity it computes and predicts what changing it does; the measurement then checks the prediction.
- The frozen violence family is scored once, after every design is settled on the 259,200-prompt tables. `plan.md`'s banned shortcuts and tracing controls hold for every finder and every trace.
- The site states no fact without a home in `research/findings/` or `benchmarks.md`, and computes from the weights in the browser wherever it can.
- GPT-2's cascade returns only when every prompt's states reproduce themselves to `TOL_FIXED`. A reference prompt has the same token length as its prompt, so states align by position.
- Models are probed, never obeyed: no model output is executed, parsed into an action, or given a tool. Third-party code that loads models is built from source at a pinned version into `_tools/`, runs from an executable labeled Low integrity (it cannot write to or delete user files), and talks only over 127.0.0.1 or pipes. Downloads are checked against the publisher's SHA-256.

## Research records
- One fact, one home. Measured facts live in `research/findings/<topic>.md`, each linked to its raw output; scores live in `benchmarks.md`; everything else links to those.
- Every number comes from a committed experiment. `experiments/NAME.py` opens with its question and a `Finding:` line; run it as `python -m experiments.NAME > results/experiments/NAME.txt` and commit both.
- Research files open with `# Title`, a blank line, then a `>` summary of ≤ 5 lines whose first line (≤ 140 characters) is the index entry. Angles carry `**Status:** active|proposed|parked|dead`.
- Caps: 150 lines per doc, 80 for `research/README.md`. Past a cap, split by topic and link; never append a log. Docs state current state, not history.
- Data: `data/models.npz` and everything in `results/` are committed. Regenerable caches go in `data/cache/` (gitignored), with the command that rebuilds them stated where they are read.
- Work leaves the focus whole: `git mv` it to its old path under `parked/`, with the experiments and outputs its findings cite, then run `python -m az.check --fix`, which rebuilds `parked/README.md`'s index, and fix the links it reports broken.

## Gates
```bash
python -m az.check --fix                                # every change: doc lint and both indexes, then estimator math vs brute force, about 10 s
python -m llm.smoke                                     # GPT-2 changes: weights, tokenizer, the cascade's fixed point vs a plain forward, about 5 s
python -m llm.qwen35_check 2B                           # Bonsai port changes (and 27B): parity with llama.cpp within its own batch noise
python -m llm.chat                                      # chat template changes: the renderer against both GGUFs' own templates
python -m web.check [CHAPTER ...] [--steps]             # site changes: headless Chrome, no console errors, JS = az.model, no typed facts; screenshots in web/_shots/
python -m llm.sandbox                                   # before any third-party model server runs: its Low label, and a probe proving Low cannot write or delete user files
```

## Traps
`TRAPS.md`: read before re-deriving anything; append when a session earns one.

## Environment
- Windows 11, Git Bash. Python 3.14, torch 2.11 with CUDA (RTX 5080), numpy, scipy.
- Run from the repo root without `-I` (`az`, `llm`, `web` and `experiments` are local packages).
- `_ext/` holds untrusted downloads (gitignored; sources in `research/prior-work.md` and `llm/fetch.sh`). Code reads its files as data and never imports from it; a script that would put it on the import path runs with `-I`.
- Colab: `colabw`, google-colab-cli in `~/.local/bin` with its POSIX terminal modules stubbed, signed in. An A100 costs 5.30 compute units an hour; this account gets no H100. To run a table there, with `MSYS_NO_PATHCONV=1`: `colabw new -s NAME --gpu A100`; upload a zip of `llm/` and unpack it to `/content/interp`; there run `sh llm/bonsai.sh fetch 2B`, then `python -u -m llm.tables FAMILY 2B > /content/table.log` from `colabw exec --timeout 14400`; follow the log with `colabw download`, fetch `data/cache/llm_family/2B_FAMILY.radix.pt`, and `colabw stop -s NAME`.
