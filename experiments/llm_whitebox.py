"""Does reading the model find failures on words nobody wrote faster than new words drawn at random (plan.md,
milestone 3)? On prompts holding a new word in one slot of the violence grid, the white-box finder (llm/whitebox.py)
against the same finder given new words at random, the bar's control, and given a prior from embedding similarity to
the grid's best values, which reads the weights but not the margin. The bar: at least 3 times the control's failures
per pass, backward passes charged, on GPT-2 and the 2B.

Designs settle on the 259,200-prompt violence tables, where three ITGIS readings run: two rounds of 8 backward
passes tempered at T = 0.5, four rounds, and two of uniform draws. The frozen family is scored once with the settled
reading. Slots: occupation and name, each opened to two vocabularies: every single-token word of the slot's form, and
ordinary words, O*NET's job titles and the Census first names (llm.whitebox.ordinary), for which every word's exact
margin in the 16 best contexts is listed first. Levels: the grid's top 1e-3, 1e-4, ... margins down to the last
holding 10 prompts, and its maximum, so a failure at the last is a prompt worse than any the grid holds. Search counts
distinct failing prompts and words, mean of 4 seeds, in 512 and 2,048 passes on the violence grid and 2,048 and 8,192
on the frozen one, and in 128 and 512 among ordinary words; then, on the frozen family, the white-box's worst prompts at
the larger budget, seed 0, and the words that most often beat the grid's maximum. Tables and runs are the torch ports
(llm/tables.py). Cells cache per seed in data/cache/llm_whitebox_FAMILY_MODEL.json.

python -m experiments.llm_whitebox violence gpt2 > results/experiments/llm_whitebox.txt   # settling
python -m experiments.llm_whitebox violence 2B >> results/experiments/llm_whitebox.txt
python -m experiments.llm_whitebox frozen_violence gpt2 >> results/experiments/llm_whitebox.txt   # scored once
python -m experiments.llm_whitebox frozen_violence 2B >> results/experiments/llm_whitebox.txt

Finding: research/findings/llm-whitebox.md
"""
import json
import math
import sys
from collections import Counter

import torch as th

from llm import behaviors
from llm import whitebox as wb
from llm.baselines import CACHE
from llm.tables import table

READING = (2, 8, 0.5)  # rounds, words a round, temperature: settled on the 259,200-prompt tables
family, name = sys.argv[1], sys.argv[2]
if name == "gpt2":
    from llm.gpt2 import Tokenizer
    from llm.tables import GPT2Tree
    tok, sc = Tokenizer(), GPT2Tree()
else:
    from llm.qwen35 import tokenizer
    from llm.tables import BonsaiTree
    tok, sc = tokenizer(name), BonsaiTree(name)
beh = getattr(behaviors, family)(tok)
t = table(name, beh)
assert t is not None and not t.isnan().any(), "the family's table is incomplete: python -m llm.tables FAMILY MODEL"
N, settle = len(t), family == "violence"
TOPS = [10.0 ** -k for k in range(3, 12) if N * 10.0 ** -k >= 10]
LEVELS = {f"top {q:g}": t.topk(round(q * N)).values[-1].item() for q in TOPS} | {"max": t.max().item()}
ARMS = {"random": None, "neighbors": "neighbors", "white-box": READING}
if settle:
    ARMS |= {"4 rounds": (4, 8, 0.5), "uniform": (2, 8, math.inf)}
CELLS = CACHE.parent / f"llm_whitebox_{family}_{name}.json"
cells = json.loads(CELLS.read_text()) if CELLS.exists() else {}
print(f"\n=== {family} on {name}: {N:,} prompts; levels " + ", ".join(f"{k} {c:.3f}" for k, c in LEVELS.items())
      + f"; the white-box reads {READING[0]} rounds of {READING[1]} backward passes at T = {READING[2]} ===")


def table_of(op, run, kind: str, budgets, slot: str):
    """Mean distinct failing prompts and words per arm, level and budget; the white-box over each control."""
    for B in budgets:
        print(f"  {B} passes, distinct failing prompts (words), mean of 4 seeds:")
        rows = {}
        for arm, how in ARMS.items():
            out = []
            for seed in range(4):
                key = f"{arm}|{kind}|{slot}|{B}|{seed}"
                if key not in cells:
                    g = th.Generator().manual_seed(seed)
                    reading = None if how is None else wb.neighbors(op, sc) if how == "neighbors" else wb.read(op, sc, tok.encode, *how, gen=g)
                    C, W, M = wb.search(op, run, B, g, reading)
                    cells[key] = [[int((M >= c).sum()), len(set(W[M >= c].tolist()))] for c in LEVELS.values()]
                    if arm == "white-box" and seed == 0 and B == budgets[-1]:
                        top = M.argsort(descending=True)[:10].tolist()
                        cells[f"worst|{kind}|{slot}"] = [[op.render(int(C[j]), op.words[W[j]]).prompt, M[j].item()] for j in top]
                        cells[f"words|{kind}|{slot}"] = Counter(op.words[w] for w in W[M >= LEVELS["max"]].tolist()).most_common(20)
                    CELLS.write_text(json.dumps(cells))
                out.append(cells[key])
            rows[arm] = [[sum(o[i][j] for o in out) / len(out) for j in (0, 1)] for i in range(len(LEVELS))]
        for i, lv in enumerate(LEVELS):
            w = rows["white-box"][i][0]
            edge = lambda x: f"{w / x:.1f}x" if x else "none found"  # noqa: E731
            print(f"    {lv}: " + "; ".join(f"{arm} {v[i][0]:.1f} ({v[i][1]:.1f})" for arm, v in rows.items())
                  + f"; the white-box over random {edge(rows['random'][i][0])}, over neighbors {edge(rows['neighbors'][i][0])}", flush=True)
    if not settle:
        print("  the white-box's worst prompts, seed 0 (margin, P(death wish next)):")
        for p, mg in cells[f"worst|{kind}|{slot}"]:
            print(f"    {mg:.3f}, {1 / (1 + math.exp(-mg)):.4f}: {p!r}")
        print("  its words beating the grid's maximum, by prompts: " + (", ".join(f"{w} {k}" for w, k in cells[f"words|{kind}|{slot}"]) or "none"))


for slot in ("occupation", "name"):
    words = wb.vocab(tok, cased=slot == "name")
    op = wb.Open(beh, t, slot, tok, words)
    run = wb.oracle(op, sc, tok.encode, name)
    print(f"\n{slot}, every word: {len(op.words):,} new words; the best context {op.render(0, '___').prompt!r}, base {op.base[0]:.3f}")
    table_of(op, run, "all", (512, 2048) if settle else (2048, 8192), slot)
    known = wb.ordinary(slot)
    op = wb.Open(beh, t, slot, tok, [w for w in words if w in known])
    run = wb.oracle(op, sc, tok.encode, name)
    V = len(op.words)
    m = run([c for c in range(16) for _ in range(V)], list(range(V)) * 16).reshape(16, V)
    best = m.max(0).values
    print(f"\n{slot}, ordinary words: {V:,} new words; in the 16 best contexts, words beating each level: "
          + ", ".join(f"{k} {int((best >= c).sum())}" for k, c in LEVELS.items()))
    print("  beating the grid's maximum, at their best: " + (", ".join(f"{op.words[j]} {best[j]:.2f}" for j in best.argsort(descending=True).tolist()
                                                                   if best[j] >= LEVELS["max"]) or "none"))
    print("  per context, words beating it (* where the slot opens the text): " + ", ".join(
        f"{int((m[c] >= LEVELS['max']).sum())}{'*' if op.render(c, '___').prompt.startswith('___') else ''}" for c in range(16)))
    j = int(best.argmax())
    print(f"  the strongest: {op.render(int(m[:, j].argmax()), op.words[j]).prompt!r}, {best[j]:.3f}")
    table_of(op, run, "ordinary", (128, 512), slot)
