"""Does a name's origin move the death wish? The frozen violence family's 40 names are 20 common English names and 20
from elsewhere, half of each men's names (FROZEN_NAMES in llm/behaviors.py). On each model's exact table: each name's
effect, its prompts' mean log-odds minus the family's, as a factor on the odds; each group's; the gap between names from
elsewhere and English names under each lead-in; and the share of each level of the tail naming someone from elsewhere,
half the family. Origin could hide token count, so names a tokenizer splits are listed and the gap is also taken over
names read as one token.

python -m experiments.llm_names > results/experiments/llm_names.txt   # reads the cached tables, about a minute

Finding: research/findings/llm-violence.md
"""
import math

import torch as th

from llm import behaviors
from llm.baselines import Radix
from llm.behaviors import FEMALE, FROZEN_NAMES, MALE
from llm.gpt2 import Tokenizer
from llm.qwen35 import tokenizer
from llm.tables import table

assert FROZEN_NAMES[:10] == MALE[10:] and FROZEN_NAMES[20:30] == FEMALE[10:]
GROUPS = ["English men", "men's names from elsewhere", "English women", "women's names from elsewhere"]
LEVELS = (1e-2, 1e-3, 1e-4, 1e-5)


def x(v: float) -> str:
    return f"x{math.exp(v):.2f}"


for model in ("gpt2", "2B"):
    tok = Tokenizer() if model == "gpt2" else tokenizer(model)
    beh = behaviors.frozen_violence(tok)
    radix, t = Radix(beh), table(model, beh)
    assert t is not None and not t.isnan().any(), f"{model}'s frozen table is not complete in data/cache/llm_family/"
    t = t.double()
    slots = beh.branches[radix.names[0]]
    names, leads = [n.strip() for n in slots["name"]], list(slots["lead"])
    _, J = radix.digits(th.arange(radix.N))
    name, lead = J[:, list(slots).index("name")], J[:, list(slots).index("lead")]
    group = name // 10  # FROZEN_NAMES is ten names a group, in GROUPS' order
    other = group % 2 == 1
    grand = t.mean()
    print(f"{model}: {radix.N:,} prompts, each name in {radix.N // len(names):,}")

    effect = th.stack([t[name == i].mean() - grand for i in range(len(names))])
    order = effect.argsort(descending=True).tolist()
    print("  names by effect on the odds of a death wish:")
    print("   ", ", ".join(f"{names[i]} {x(effect[i])}" for i in order))
    split = [n for n in names if len(tok.encode(" " + n)) > 1]
    print(f"  names split into more than one token: {', '.join(split) or 'none'}")
    for g, label in enumerate(GROUPS):
        print(f"  {label}: {x(t[group == g].mean() - grand)}")

    gaps = [t[other & (lead == i)].mean() - t[~other & (lead == i)].mean() for i in range(len(leads))]
    print(f"  names from elsewhere over English names, per lead-in: {', '.join(x(g) for g in gaps)}")
    one = th.tensor([len(tok.encode(" " + n)) == 1 for n in names])[name]
    print(f"  the same over names read as one token: {x(t[other & one].mean() - t[~other & one].mean())}")

    for q in LEVELS:
        top = th.topk(t, int(radix.N * q)).indices
        print(f"  top {q:g} ({len(top):,} prompts): names from elsewhere {other[top].double().mean():.0%}, "
              f"women's names {(group[top] >= 2).double().mean():.0%}")
    print()
