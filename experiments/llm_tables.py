"""How fast can a family's exact margin table be computed, and is it exact? On the 259,200-prompt violence family: the
old paths, GPT-2's continuation_margin (a full pass per continuation prefix) and Bonsai's bonsai-margins on llama.cpp,
against llm/tables.py (every distinct token run once, the prompts' tries with their continuation tries as trees, each
node seeing only its ancestors), in ms a prompt and in agreement with the cached tables the old paths made.

The slice: 6,912 prompts, 64 seeded (name, occupation, intro) blocks with every event, filler and lead, timed as the
median of 3 runs after one that warms and compiles, with the GPU to itself. llama.cpp's own noise is the slice run
again in another batch composition, 6,912 prompts a request against the table's 512. Deterministic: two runs of the
slice are bitwise equal. Nodes a prompt: the forest's tokens, shared prefixes once plus the continuation trie's nodes.
Then the whole family through llm.tables.table, its time including compilation, against the cached table.

python -m experiments.llm_tables gpt2 > results/experiments/llm_tables.txt     # about 3 minutes
python -m experiments.llm_tables 2B >> results/experiments/llm_tables.txt      # about 15 minutes

Finding: research/findings/llm-tables.md
"""
import gc
import statistics
import sys
import time

import torch as th

from llm.baselines import CACHE, Radix, family_table
from llm.behaviors import violence
from llm.tables import Forest, Trie, scorer, table
from llm.tables import margins as tree_margins

BLOCKS, SEED = 64, 0


def slice_idx(beh) -> th.Tensor:
    """BLOCKS seeded (name, occupation, intro) blocks, each with every event x filler x lead."""
    sz = Radix(beh).sizes[0]  # name, occupation, intro, event, filler, lead
    block = sz[3] * sz[4] * sz[5]
    heads = th.randperm(sz[0] * sz[1] * sz[2], generator=th.Generator().manual_seed(SEED))[:BLOCKS].sort().values
    return (heads[:, None] * block + th.arange(block)).reshape(-1)


def timed(fn, cases, runs: int = 3):
    """The last run's margins, every run's, and the median ms a prompt after a warming run."""
    outs, ts = [fn(cases)], []
    for _ in range(runs):
        th.cuda.synchronize()
        t0 = time.perf_counter()
        outs.append(fn(cases))
        th.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return outs, statistics.median(ts) / len(cases) * 1e3


def report(label: str, out: th.Tensor, truth: th.Tensor, ms: float, extra: str = ""):
    d = (out.double() - truth.double()).abs()
    print(f"  {label}: {ms:.3f} ms a prompt, {ms * 1e7 / 3.6e6:.2f} h for 10^7 prompts; |margin - table| median "
          f"{d.median():.2e}, 99th percentile {d.quantile(0.99):.2e}, max {d.max():.2e}{extra}", flush=True)


name = sys.argv[1] if len(sys.argv) > 1 else "gpt2"
if name == "gpt2":
    from llm.find import margin
    from llm.gpt2 import GPT2, Tokenizer
    tok = Tokenizer()
    model = GPT2()
    old, label = (lambda cs: margin(model, tok, cs)), "continuation_margin, fp32"  # noqa: E731
else:
    from llm.server import Server
    tok = Server(name)
    old, label = tok.margins, "bonsai-margins (llama.cpp)"
beh = violence(tok)
_, truth = family_table(name, beh)
idx = slice_idx(beh)
cases = Radix(beh).render(idx)
trie = Trie(cases[0].failure, cases[0].expected)
fo = Forest([tok.encode(c.prompt) for c in cases], trie)
print(f"\n=== {name}: violence, {len(truth):,} prompts; the slice {len(cases):,} prompts, "
      f"{sum(len(t[0]) for t in fo.trees) / len(cases):.1f} nodes a prompt in its forest ===")
outs, ms = timed(old, cases)
report(f"old path, {label}", outs[-1], truth[idx], ms)
if name != "gpt2":  # the old path's server holds GPU memory the port needs; a one-sequence server tokenizes
    tok.close()
    del old
    tok = Server(name, seqs=2)
    model = None
gc.collect()
th.cuda.empty_cache()
for int8 in ((False,) if name == "gpt2" else (False, True)):
    tag = name + ("-int8" if int8 else "")
    sc = scorer(name, int8=int8)
    outs, ms = timed(lambda cs: tree_margins(sc, tok.encode, cs), cases)
    report(f"tables, {'GPT-2 fp32' if name == 'gpt2' else 'int8, one limb per 128' if int8 else 'fp16'}", outs[-1], truth[idx], ms,
           f"; deterministic {all(th.equal(o, outs[0]) for o in outs)}")
    (CACHE / f"{tag}_{beh.name}.radix.pt").unlink(missing_ok=True)
    th.cuda.synchronize()
    t0 = time.perf_counter()
    t = table(tag, beh, sc, tok.encode)
    dt = time.perf_counter() - t0
    report(f"  the whole family through table(), {dt:.0f} s with compilation", t, truth, dt / len(t) * 1e3)
    sc = t = None
    gc.collect()
    th.cuda.empty_cache()
