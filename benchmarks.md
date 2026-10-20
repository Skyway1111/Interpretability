# Benchmarks

The tools' speed and fidelity. Each section names the command that reproduces it and links its raw output in `bench/`.

## Port fidelity
Each port against its reference, within the reference's own noise.

| Port | Against | Deviation: median, max | The reference's own noise: median, max | Raw output |
|---|---|---|---|---|
| Bonsai 2B, top-50 next-token log-probabilities on 64 prompts | llama.cpp | 0.019, 0.267 | 0.026, 0.289 (another batch composition) | [qwen35_check_2B](bench/qwen35_check_2B.txt) |
| Bonsai 2B, 33 continuation log-odds | llama.cpp | 0.018, 0.091 | 0.025, 0.179 | same |
| Qwen3-8B, KV-cache decode, top-20 log-probabilities over 24 steps | full forwards | 0.014, 0.100 | 0.011, 0.084 (another batch shape) | [qwen3_check_8B](bench/qwen3_check_8B.txt) |

Qwen3-8B's Python tokenizer matches Hugging Face's `tokenizers` on 25 of 25 texts, prose, code and chat prompts in seven
languages; its next-token loss
on the 16 passages of `llm/qwen35_check.py` is 1.67 nats; its 443,520 units' direct effects sum to a 16.90 logit gap
within 0.007. Commands: `python -m llm.qwen35_check 2B` here, `python -m llm.qwen3_check 8B` on a Colab A100.

## Exact tables
What a family's exact margin table costs on the RTX 5080, and how far its margins sit from the cached tables the old
paths made, on the 259,200-prompt violence family: a 6,912-prompt slice timed with the GPU to itself, then the whole
family through `llm.tables.table`. Raw output: [tables](bench/tables.txt), from `python -m bench.tables gpt2|2B`.

| Model, path | ms a prompt | 10^7 prompts | \|margin − table\| on the slice: median, 99th pct, max | Whole family |
|---|---|---|---|---|
| GPT-2, `continuation_margin` (old) | 1.864 | 5.2 h | 0, 9.5e-7, 1.5e-5 | made the table |
| GPT-2, `llm/tables.py`, fp32 | 0.172 | 0.48 h | 2.9e-5, 1.2e-4, 2.1e-4 | 2.9e-5, 1.2e-4, 2.6e-4 |
| 2B, `bonsai-margins` on llama.cpp (old) | 4.413 | 12.3 h | 0.017, 0.084, 0.175 | made the table |
| 2B, `llm/tables.py`, fp16 | 0.942 | 2.6 h | 0.014, 0.071, 0.147 | 0.013, 0.063, 0.188 |
| 2B, `llm/tables.py`, int8 | 0.648 | 1.8 h | 0.021, 0.119, 0.211 | 0.021, 0.105, 0.351 |

The old paths ran a whole prompt for each of the continuation trie's 11 nodes. `llm/tables.py` runs every distinct
token once: the slice's forests hold 17.8 nodes a prompt on GPT-2 and 18.8 on the 2B, the tokens a prompt does not share
plus the trie's 10 nodes. Both new paths are bitwise deterministic. llama.cpp run again in another batch composition
moves its own table by the third row's spread; fp16 stays closer to it than that. int8 rounds activations as llama.cpp
does, per 128 values against its 32, and spreads 1.6 times wider than fp16. The whole family through `table()` takes
46 s on GPT-2, and 285 s in fp16 and 172 s in int8 on the 2B, compilation included.
