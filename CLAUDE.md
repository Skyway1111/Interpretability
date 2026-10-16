# Cascade

A forward pass decomposed into a linear part and rounds of nonlinearities retuning nonlinearities, on GPT-2 small.
Round 0 runs an input on a reference run's states (LayerNorm scales, attention patterns, GELU gains), so the model is
linear in the input; round k runs it on round k − 1's own states; the true pass is the unique fixed point. The round
at which each unit settles says whether the input set it (round 1, a station) or other units retuned it. The method
and its first result on a 432-parameter RNN: `../Interpretability/research/findings/circuit.md`, "The cascade near a tie".

## Read by task
- **The model and the rounds:** `cascade/gpt2.py`, `cascade/rounds.py`; each opens with what it exposes.
- **Results:** `results/NAME.txt`, written by `python -m experiments.NAME > results/NAME.txt`. Every number lives there.

## Invariants
- The fixed point is the model's own pass: `cascade` returns only when every prompt's states reproduce themselves to `TOL_FIXED`; `experiments/smoke.py` checks the final logits against a plain forward.
- A reference prompt has the same token length as its prompt, so states align by position; `experiments/ioi.py` drops prompt sets that do not.
- `_ext/` holds untrusted downloads (GPT-2's weights and tokenizer from huggingface.co/gpt2, fetched by `experiments/fetch.sh`); nothing there is imported, only read.
- Settle depths compare each round's used states to the final round's by `unit_gaps`: absolute for patterns and gains, relative for LayerNorm scales.

## Gates
```bash
python -m experiments.smoke   # weights, tokenizer against GPT-2's known ids, the fixed point against a plain forward; about 5 s
```

## Environment
- Windows 11, Git Bash. Python 3.14, torch 2.11 with CUDA. No other packages: the safetensors reader and the BPE tokenizer are in `cascade/gpt2.py`.
- Run from the repo root (`cascade` and `experiments` are local packages).
