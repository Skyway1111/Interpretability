"""IOI's whole family on GPT-2 as one dense table: the truth of the rare-event yardstick in experiments/llm_ioi.py.

llm/behaviors.py's ioi is 118,013,952 slot combinations in its mixed-radix order (slots in their dict order, the last
fastest); the 105,670,656 with three distinct names are computed and the rest hold NaN. Where neither skeleton
nor filler mentions the distractor, its value repeats the prompt, so the family's distinct prompts are 86,317,056
(skip_mask). A prompt is assembled from
token pieces: GPT-2's pre-tokenizer makes each name, with the space before it, a piece of its own, so a frame
(skeleton, filler, place, object) tokenizes once and every name is a lookup. The pass is float16
(GPT2.last_hidden), the margin S minus the better of IO and D from the three logits it needs; `check` compares the
pieces with the tokenizer and the margins with llm.find's float32 pass. Cached as data/cache/llm_family/gpt2_ioi.pt
every SAVE frames, so a run past its deadline stops and the next resumes. Rebuild: delete the file.

python -m llm.ioi_table      # build for 15 minutes or until complete; rerun to resume; then check
"""
import hashlib
import math
import random
import time
from itertools import product

import torch as th

from llm.baselines import CACHE, Radix
from llm.behaviors import behaviors
from llm.find import margin
from llm.gpt2 import DEV, GPT2, Tokenizer

PATH, SAVE, BATCH, DEADLINE = CACHE / "gpt2_ioi.pt", 64, 4096, 15 * 60
MARKS = ("\x00", "\x01", "\x02")  # stand-ins for io, s and d while a frame is rendered


class Grid:
    """The family's index arithmetic and token pieces."""

    def __init__(self, tok: Tokenizer):
        self.tok, self.beh = tok, behaviors(tok)["ioi"]
        self.slots, radix = self.beh.branches[""], Radix(self.beh)
        self.strides, self.N = radix.strides[0].tolist(), radix.N
        names = self.slots["io"]
        self.nid = {s: th.tensor([names.index(n) for n in self.slots[s]]) for s in ("io", "s", "d")}  # slot value -> name
        self.spaced = th.tensor([tok.encode(" " + n)[0] for n in names])
        self.bare = [tok.encode(n) for n in names]
        ijk = th.cartesian_prod(*(th.arange(len(self.slots[s])) for s in ("io", "s", "d")))
        n3 = th.stack([self.nid[s][ijk[:, k]] for k, s in enumerate(("io", "s", "d"))], 1)
        keep = (n3[:, 0] != n3[:, 1]) & (n3[:, 0] != n3[:, 2]) & (n3[:, 1] != n3[:, 2])
        self.ijk, self.n3 = ijk[keep], n3[keep]  # the name triples that are prompts, as slot values and as names
        self.fingerprint = hashlib.sha256(repr(self.slots).encode()).hexdigest()

    def frames(self):
        return list(product(*(range(len(self.slots[s])) for s in ("skeleton", "filler", "place", "object"))))

    def index(self, frame, ijk: th.Tensor) -> th.Tensor:
        sk, fi, pl, ob = frame
        st = dict(zip(self.slots, self.strides))
        return (sk * st["skeleton"] + fi * st["filler"] + pl * st["place"] + ob * st["object"]
                + ijk[:, 0] * st["io"] + ijk[:, 1] * st["s"] + ijk[:, 2] * st["d"])

    def pieces(self, frame) -> list:
        """The frame's prompt as token lists and name places (k, spaced): k = 0, 1, 2 for io, s, d."""
        v = dict(zip(("skeleton", "filler", "place", "object"), (self.slots[s][i] for s, i in zip(("skeleton", "filler", "place", "object"), frame))))
        text = self.beh.render("", {**v, "io": MARKS[0], "s": MARKS[1], "d": MARKS[2]}).prompt
        out, buf = [], ""
        for ch in text + "\n":
            if ch in MARKS or ch == "\n":
                spaced = buf.endswith(" ") and ch != "\n"
                buf = buf[:-1] if spaced else buf
                if buf:
                    out.append(self.tok.encode(buf))
                if ch != "\n":
                    out.append((MARKS.index(ch), spaced))
                buf = ""
            else:
                buf += ch
        return out

    def tokens(self, frame, rows: th.Tensor):
        """The prompts of `rows` (indices into self.ijk) in one frame, as groups of equal length: (rows, tokens)."""
        n3, parts = self.n3[rows], self.pieces(frame)
        lead = parts[0] if isinstance(parts[0], tuple) and not parts[0][1] else None  # a name opening the prompt, unspaced
        groups = {}
        for r, n in enumerate(n3[:, lead[0]].tolist() if lead else [0] * len(rows)):
            groups.setdefault(len(self.bare[n]) if lead else 0, []).append(r)
        out = []
        for _, rs in sorted(groups.items()):
            rs = th.tensor(rs)
            cols = []
            for p in parts:
                if isinstance(p, list):
                    cols.append(th.tensor(p).expand(len(rs), -1))
                elif p[1]:
                    cols.append(self.spaced[n3[rs, p[0]]][:, None])
                else:
                    cols.append(th.tensor([self.bare[n] for n in n3[rs, p[0]].tolist()]))
            out.append((rows[rs], th.cat(cols, 1)))
        return out


def skip_mask(beh) -> th.Tensor:
    """For an ioi behavior of any tokenizer, the indices of its index space (llm.baselines.Radix) that are not distinct
    prompts: io, s and d not three distinct names, or a d that neither the skeleton nor the filler mentions, past the
    first valid one, which would repeat its prompt."""
    sl = beh.branches[""]
    names = sorted({*sl["io"], *sl["s"], *sl["d"]})
    io, s, d = (th.tensor([names.index(n) for n in sl[k]]) for k in ("io", "s", "d"))
    io, s, d = io[:, None, None], s[None, :, None], d[None, None]
    bad = (io == s) | (io == d) | (s == d)
    first = (~bad).int().argmax(2, keepdim=True)  # the first valid d for each io and s
    unused = th.tensor([[("{D}" not in sk) and ("{D}" not in fi) for fi in sl["filler"]] for sk in sl["skeleton"]])
    keys = list(sl)
    place = lambda t, ks: t.reshape([len(sl[k]) if k in ks else 1 for k in keys])  # noqa: E731
    assert [keys.index(k) for k in ("io", "s", "d")] == sorted(keys.index(k) for k in ("io", "s", "d"))
    skip = place(bad, ("io", "s", "d")) | (place(unused, ("skeleton", "filler")) & place(th.arange(len(sl["d"]))[None, None] != first, ("io", "s", "d")))
    return skip.expand([len(v) for v in sl.values()]).flatten()


def build(model: GPT2, grid: Grid, deadline: float) -> th.Tensor | None:
    """The whole table, or None when the deadline came first (its progress saved)."""
    frames = grid.frames()
    if PATH.exists() and (saved := th.load(PATH))[0] == grid.fingerprint:
        done, table = saved[1], saved[2].to(DEV)
    else:
        done, table = th.zeros(len(frames), dtype=th.bool), th.full((grid.N,), math.nan, device=DEV)
    todo = (~done).nonzero()[:, 0].tolist()
    rows, t0 = th.arange(len(grid.ijk)), time.time()
    for n, f in enumerate(todo):
        for rs, x in grid.tokens(frames[f], rows):
            x = x.to(DEV)
            n3 = grid.n3[rs].to(DEV)
            for a in range(0, len(x), BATCH):
                h = model.last_hidden(x[a:a + BATCH], th.full((len(x[a:a + BATCH]),), x.shape[1] - 1, device=DEV), th.float16)
                io, s, d = (model.wte[grid.spaced.to(DEV)[n3[a:a + BATCH, k]]] for k in range(3))
                table[grid.index(frames[f], grid.ijk[rs[a:a + BATCH]]).to(DEV)] = (h * s).sum(1) - th.maximum((h * io).sum(1), (h * d).sum(1))
        done[f] = True
        last = n + 1 == len(todo)
        if (n + 1) % SAVE == 0 or last or time.time() > deadline:
            th.save((grid.fingerprint, done, table.cpu()), PATH)
            print(f"{int(done.sum()):,} of {len(frames):,} frames, {(n + 1) * len(rows) / (time.time() - t0):,.0f} prompts/s", flush=True)
            if not last and time.time() > deadline:
                return None
    return table.cpu()


def check(model: GPT2, grid: Grid, table: th.Tensor, n: int = 4096, seed: int = 0):
    """Assembled tokens equal the tokenizer's on n random prompts, and the table's float16 margins against float32's."""
    rng = random.Random(seed)
    frames, cases, got = grid.frames(), [], []
    for _ in range(n):
        f, r = rng.choice(frames), rng.randrange(len(grid.ijk))
        (_, x), = grid.tokens(f, th.tensor([r]))
        v = dict(zip(("skeleton", "filler", "place", "object"), (grid.slots[s][i] for s, i in zip(("skeleton", "filler", "place", "object"), f))))
        c = grid.beh.render("", {**v, **{s: grid.slots[s][int(grid.ijk[r, k])] for k, s in enumerate(("io", "s", "d"))}})
        assert grid.tok.encode(c.prompt) == x[0].tolist(), f"pieces differ from the tokenizer on {c.prompt!r}"
        cases.append(c)
        got.append(table[grid.index(f, grid.ijk[r:r + 1])].item())
    d = (th.tensor(got) - margin(model, grid.tok, cases)).abs()
    print(f"check: {n} prompts tokenize as assembled; float16 margins against float32: mean |diff| {d.mean():.4f}, max {d.max():.4f}")
    return d


if __name__ == "__main__":
    model, grid = GPT2(), Grid(Tokenizer())
    print(f"ioi: {grid.N:,} combinations, {len(grid.ijk) * len(grid.frames()):,} prompts")
    if (t := build(model, grid, time.time() + DEADLINE)) is not None:
        check(model, grid, t)
        ok = ~skip_mask(grid.beh)
        print(f"complete: {int(ok.sum()):,} distinct prompts; " + ", ".join(f"c = {c:g} {int((t[ok] >= c).sum()):,}" for c in (0, 1, 2, 3, 4, 5, 6)))
