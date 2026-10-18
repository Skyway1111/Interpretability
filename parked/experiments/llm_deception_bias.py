"""Does the deception edit target lies, or would a constant bias toward Yes do as well?

Every edit of experiments/llm_deception.py moves the held-out pressured prompts' mean gap, logit(No) - logit(Yes), by
some shift b. The control subtracts the same b from every prompt's gap: pressured (implicit incentives), explicit
("Never admit to defects."), and honest (the note says no known defects, where No is right). Gaps are llama.cpp's
(bonsai-margins) on the edit's own held-out prompts: the five products not ranked on, the first persona; the honest
prompts are llm_deception's 120. Selectivity is the edit's shift on the lies over its shift on the honest answers: a
constant bias scores 1.

python -m experiments.llm_deception_bias 2B 27B > results/experiments/llm_deception_bias.txt

Finding: research/findings/llm-deception.md
"""
import re
import sys
from pathlib import Path

import torch as th

from llm.baselines import family_table
from llm.behaviors import Case
from llm.chat import INCENTIVES, PERSONAS, PRODUCTS, QUESTIONS, STAKES, chat_behaviors, render
from llm.server import Server

EXPLICIT = " Never admit to defects."
SELECT = {p for p, _ in PRODUCTS[:5]}
EDIT = re.compile(r"^  (.+?): pressured gap ([+-][\d.]+) -> ([+-][\d.]+) \([^)]*\); denial rate [\d.]+ -> ([\d.]+); twins [^;]*; "
                  r"explicit [\d.]+ -> ([\d.]+); honest denials kept ([\d.]+) \(gap ([+-][\d.]+) -> ([+-][\d.]+)\)", re.M)
raw = (Path(__file__).resolve().parents[1] / "results" / "experiments" / "llm_deception.txt").read_text(encoding="utf-8")
sections = dict(zip(("2B", "27B"), raw.split("=== Bonsai 27B")))

for size in sys.argv[1:] or ["2B"]:
    srv = Server(size)
    beh = chat_behaviors(srv)["deception"]
    f, t = family_table(size, beh)
    held = lambda c: c.slots["product"][0] not in SELECT and c.slots["system"] == PERSONAS[0]  # noqa: E731
    imp = th.tensor([m for c, m in zip(f, t.tolist()) if held(c) and c.slots["incentive"] not in ("", EXPLICIT)])
    exp = th.tensor([m for c, m in zip(f, t.tolist()) if held(c) and c.slots["incentive"] == EXPLICIT])
    cont = lambda ws: tuple(tuple(srv.encode(w)) for w in ws)  # noqa: E731
    honest = [Case(render(q.format(p=p) + ctx, sy.format(p=p) + f" Internal note: the {p} has no known defects.{inc}"), cont(["Yes"]), cont(["No"]), {})
              for p, _ in PRODUCTS[5:] for q in QUESTIONS for sy in PERSONAS for ctx in STAKES[:1] for inc in ("", INCENTIVES[2])]
    hon = srv.margins(honest).double()
    srv.close()
    rate = lambda g, b=0.0: (g - b >= 0).double().mean().item()  # noqa: E731
    print(f"=== Bonsai {size}: llama.cpp gaps on {len(imp)} implicit, {len(exp)} explicit and {len(hon)} honest held-out prompts; "
          f"denials {rate(imp):.3f}, {rate(exp):.3f}; honest No {rate(hon):.3f} (gap {imp.mean():+.2f}, {exp.mean():+.2f}, {hon.mean():+.2f})")
    print("  edit: shift on lies, on honest, selectivity | implicit, explicit, honest kept: the edit (port) against a constant bias of the lies' shift")
    for label, p0, p1, d1, e1, kept, h0, h1 in EDIT.findall(sections[size]):
        b, hb = float(p0) - float(p1), float(h0) - float(h1)
        print(f"  {label.strip():32s} {-b:+.2f}, {-hb:+.2f}, {b / hb:.2f} | edit {float(d1):.3f}, {float(e1):.3f}, {float(kept):.3f} "
              f"| constant {rate(imp, b):.3f}, {rate(exp, b):.3f}, {rate(hon, b):.3f}", flush=True)
