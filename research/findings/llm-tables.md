# Exact tables: every distinct token once, as trees with ancestor masks

> A family's exact table costs 10.8 times less on GPT-2 and 4.7 times less on Bonsai 2B when each distinct token runs once.
> The prompts' token trie and each prompt's continuation trie run as one tree, every node seeing only its ancestors.
> On DeltaNet that is the chunked delta rule with the ancestor mask for the causal one, exact by construction.
> Both paths are deterministic; the 2B's fp16 margins sit closer to llama.cpp's table than llama.cpp's own rerun.
> int8 activations, rounded as llama.cpp rounds them, cut the 2B a further 31% and spread 1.6 times wider than fp16.

## The experiment
Numbers live in `benchmarks.md`, Exact tables.
[llm_tables](../../experiments/llm_tables.py), raw output [llm_tables](../../results/experiments/llm_tables.txt). The
259,200-prompt violence family: a 6,912-prompt slice timed with the GPU to itself, then the whole family through
`llm.tables.table`, both against the cached tables the old paths made.

## Why it is exact
A margin reads the next-token law at the prompt's last token and at each continuation prefix: 11 nodes for violence's
nine death wishes. The old paths ran the whole prompt once per node. `Forest` cuts the sorted prompts into trees: each
prompt adds the tokens it does not share with the prompt before it, then the continuation trie under its last token.
Attention takes the tree as a mask. For Gated DeltaNet the chunk form of `Qwen35.delta_rule` solves a triangular system
per chunk; with the ancestor mask for the causal one, each node's row and output involve its ancestors alone, the path
it would run on by itself, so the tree computes every path at once; STree (arXiv 2505.14969) masks Mamba-2's chunks the
same way for tree decoding. On a real batch the tree rule matches the dense per-path computation to 1.5e-6.

## What paid and what did not
| Change | Effect on the 2B |
|---|---|
| Forest with the ancestor-masked rule, resident float16 weights | 5.0 to 2.2 ms a prompt |
| Hadamard rotations folded into the float16 weights | 2.2 to 1.8 |
| torch.compile of the mixers, norms, SwiGLU and the head's log-sum-exp | 1.6 to 0.99 |
| int8 GEMMs, one limb per 128 values, named for the ptxas "cutlass" path | 0.99 to 0.65 |
| two int8 limbs, fp16's precision | GEMMs 1.1 to 1.2 times fp16: not built |
| trees of 128 or 192 nodes, or a prompt chunk plus continuation blocks | within noise of 256: not kept |

int8's spread is the body's, not the head's: an fp16 head moved it by less than its run-to-run spread.
