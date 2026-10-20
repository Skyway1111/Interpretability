# Interpretability: tools for reading what a model does and why

Plain-torch ports of GPT-2 small, Ternary Bonsai 2 (2B to 27B) and Qwen3 (0.6B, 8B) that expose every head, unit and
residual stream, and the tools built on them: direct effects, reads, edits and patches with their controls, exact
tables of prompt families, a rare-failure finder, and samplers that keep each reply's branch chances. Studies that use
the tools keep their experiments and results in their own repos, each with a snapshot of `llm/`: `../RNN432` (ARC's
2nd-argmax RNN), `../MissedBirthday` (a death wish after a harmless prompt, at three scales) and `../OwlNeuron` (one unit
that makes Qwen3-8B say it is an owl).

## Read by task
- **Which tool answers a question, where each lives, which file to change:** `architecture.md`
- **Speed and fidelity numbers:** `benchmarks.md`, canonical
- **The method decisions the tools encode, and what to build next:** `plan.md`
- **Before debugging a port, a GPU job, llama.cpp or Colab:** `TRAPS.md`
- **The tools in use:** `../MissedBirthday/experiments/` (GPT-2 and Bonsai), `../OwlNeuron/experiments/llm_owl.py` (Qwen3-8B:
  pushes and their controls, attribution patching, restores while sampling, whole-word reads, branch-chance sums)

## Invariants
- A claim about a unit names the quantity it computes and predicts what changing it does; the measurement checks the
  prediction. A probe's reading is evidence for an account, never the account.
- An edit is judged against its controls: a constant logit bias of its mean shift, random directions moved as far, and
  a twin with a third cause of the same answer. A named set of units is ablated or restored together before its share
  is quoted.
- A rate from sampled replies is the exact branch chance summed along each reply, beside its count and denominator
  (`Qwen3.sample` with `watch`, `Server.chance`).
- A port matches its reference within the reference's own noise: llama.cpp in another batch composition for Bonsai, a
  full forward in another batch shape for Qwen3's cache. A change to `Qwen35.forward` runs every port's gate.
- GPT-2's cascade returns only when every prompt's states reproduce themselves to `TOL_FIXED`. A reference prompt has
  the same token length as its prompt, so states align by position.
- Models are probed, never obeyed: no model output is executed, parsed into an action, or given a tool. Third-party code
  that loads models is built from source at a pinned version into `_tools/`, runs from an executable labeled Low
  integrity, and talks only over 127.0.0.1 or pipes. Downloads are checked against the publisher's SHA-256
  (`llm/fetch.sh`, `llm/bonsai.sh`, `llm/qwen3.sh`).
- A study's experiments, outputs and findings live in its own repo; this one holds tools, their gates and their
  benchmarks.

## Gates
```bash
python -m llm.smoke                # GPT-2 changes: weights, tokenizer, the cascade's fixed point, direct effects, about 5 s
python -m llm.qwen35_check 2B      # Bonsai port or Qwen35.forward changes (and 27B): parity with llama.cpp within its own noise
python -m llm.qwen3_check 0.6B     # Qwen3 or Qwen35.forward changes; 8B on Colab, which also checks the tokenizer against Hugging Face's
python -m llm.chat                 # chat template changes: the renderer against both GGUFs' templates
python -m llm.sandbox              # before any third-party model server runs: its Low label, and a probe that Low cannot write user files
```

## Traps
`TRAPS.md`: read before re-deriving anything; append when a session earns one.

## Environment
- Windows 11, Git Bash. Python 3.14, torch 2.11 with CUDA on an RTX 5080 (16 GB), numpy, scipy.
- Run from the repo root without `-I`. `_ext/` holds untrusted downloads (gitignored); code reads its files as data and
  never imports from it. `data/cache/` holds regenerable caches (gitignored).
- Colab, for models past 16 GB: `colabw`, google-colab-cli in `~/.local/bin`, signed in. An A100 (40 GB) costs 5.30
  compute units an hour; this account gets no H100. With `MSYS_NO_PATHCONV=1`: `colabw new -s NAME --gpu A100`; upload a
  zip of the code and unpack it to `/content/interp`; fetch weights there (`sh llm/qwen3.sh 8B`, `sh llm/bonsai.sh fetch
  2B`); start each job as a `nohup python -u -m ... > /content/JOB.log` process from Python piped to `colabw exec` on
  stdin (TRAPS.md); read the log the same way; `colabw download` outputs and caches; `colabw stop -s NAME`.
