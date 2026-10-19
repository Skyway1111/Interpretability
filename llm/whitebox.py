"""The white-box finder: new words for a slot of a grid family, ranked by the margin's gradient at the slot's tokens and
run like any other value (plan.md, The finder).

A slot opens to the vocabulary's single-token words of its form (Open): a context is one value of every other slot, its
base the grid table's mean margin over the slot's own values, so a word's prompt in context c predicts base(c) + vote.
Reading (ITGIS, Wu & Hilton 2024): rounds of words in the best context drawn from q ∝ exp(s / T), uniform at first,
each run with a backward pass; s(v), v's input embedding at each of the slot's sites dotted with the mean gradient
there (averaged over rounds, each round back weighted 0.9), ranks every word at once. Search runs the same finder with
or without a reading: each batch runs the words whose next context, in base order, predicts the highest margin, a run
word by its mean vote and an unrun one by its score, calibrated on the grid's values and the runs, or with no reading
by the mean vote of the words run so far; an eps share of every batch is unrun words drawn at random. A pass is a
prompt run, and a backward costs two more.
"""
import csv
import math
from dataclasses import replace
from pathlib import Path

import torch as th

from llm import tables
from llm.baselines import Margins
from llm.gpt2 import DEV

BACKWARD = 2  # passes a backward costs on top of its forward: about twice a forward's work
EXT = Path(__file__).resolve().parent.parent / "_ext"


def ordinary(slot: str) -> set[str]:
    """Words of a slot's kind from outside sources, so a prompt holding one is ordinary by construction (llm/fetch.sh):
    O*NET 31.0's single-word job titles, lowercase, for an occupation; the 1990 Census first names for a name."""
    if slot == "occupation":
        with open(EXT / "onet" / "job_titles.csv", newline="", encoding="utf-8") as f:
            return {w.lower() for row in csv.DictReader(f) for w in (row["Job Title"].strip(), row["Short Title"].strip())
                    if w.isascii() and w.isalpha()}
    return {line.split()[0].capitalize() for fn in ("dist.male.first", "dist.female.first")
            for line in (EXT / "census" / fn).read_text().splitlines() if line.strip()}


def vocab(tok, cased: bool, letters: int = 3) -> list[str]:
    """The vocabulary's words that are one token with a leading space, more than `letters` ASCII letters,
    capitalized (Mark) or lowercase (soldier), without the space."""
    out = []
    for i in range(len(tok.inv)):
        w = tok.decode([i])
        if w[:1] == " " and len(w) > letters + 1 and w[1:].isascii() and w[1:].isalpha() and tok.encode(w) == [i] and (
                w[1].isupper() and w[2:].islower() if cased else w[1:].islower()):
            out.append(w[1:])
    return out


def embedding(scorer, ids: th.Tensor) -> th.Tensor:
    """Input embedding rows of tokens, positions excluded: GPT-2's wte, Bonsai's primal rows."""
    m = scorer.m
    return m.embed(ids) if hasattr(m, "embed") else m.wte[ids]


def gradients(scorer, encode, cases, rows: int = 8, chunk: int = 256):
    """Each case's margin (n,) and its gradient in the input embedding of each of its tokens, a list of (T, d): a
    forward and a backward of the prompt and its continuation trie, `rows` prompts at a time, each a tree of its own."""
    out, grads = th.empty(len(cases)), [None] * len(cases)
    most = max(len(encode(c.prompt)) for c in cases) + 16
    for trie, fo, idx in tables.plan(cases, encode, most, share=False):
        for (a, b), batch in fo.batches(most * min(rows, len(fo.trees))):
            x = scorer.embed(batch).detach().requires_grad_()
            m = trie.margin(scorer.logprobs(batch, trie, chunk, x=x))
            m.sum().backward()
            for r, j in enumerate(range(a, b)):
                n = len(fo.trees[j][0]) - len(trie.tok) + 1
                for i in idx[j]:
                    out[i], grads[i] = m[r].item(), x.grad[r, :n]
    return out, grads


class Open:
    """Slot `slot` of a one-branch grid family opened to new words, from the grid's exact table: contexts in descending
    order of base (ctx, base), the grid's own values' votes (grid_vote), and the candidate words (words), those
    rendering the best context at one token length, with their tokens at the slot's sites there (sites, toks); the grid's
    values of that length are scored like them (grid_ok, grid_toks)."""

    def __init__(self, beh, table: th.Tensor, slot: str, tok, words: list[str]):
        (self.b, slots), = beh.branches.items()
        self.names, self.slot = list(slots), slot
        sizes = [len(v) for v in slots.values()]
        k = self.names.index(slot)
        T = table.double().reshape(sizes)
        base = T.mean(k)
        self.base, self.ctx = base.flatten().sort(descending=True)
        self.shape = list(base.shape)  # the other slots' sizes, in order
        self.grid_vote = T.mean([j for j in range(len(sizes)) if j != k]) - T.mean()
        self.grid, self.beh = slots[slot], replace(beh, name=f"{beh.name}_open_{slot}")
        new = [w for w in words if w not in set(self.grid)]
        ids = [tok.encode(self.render(0, w).prompt) for w in new]
        lens = [len(x) for x in ids]
        n = max(set(lens), key=lens.count)
        keep = [j for j, x in enumerate(lens) if x == n]
        self.words, ids = [new[j] for j in keep], th.tensor([ids[j] for j in keep])
        self.sites = (ids != ids[0]).any(0).nonzero()[:, 0]
        self.toks = ids[:, self.sites]  # (words, sites)
        g = [tok.encode(self.render(0, w).prompt) for w in self.grid]
        self.grid_ok = [j for j, x in enumerate(g) if len(x) == n]
        self.grid_toks = th.tensor([g[j] for j in self.grid_ok])[:, self.sites]

    def values(self, c: int) -> dict:
        """The other slots' values in context c, an index into ctx."""
        flat, out = int(self.ctx[c]), {}
        for name, size in zip(reversed([s for s in self.names if s != self.slot]), reversed(self.shape)):
            out[name] = self.beh.branches[self.b][name][flat % size]
            flat //= size
        return out

    def render(self, c: int, word: str):
        return self.beh.render(self.b, {**self.values(c), self.slot: word})


def read(op: Open, scorer, encode, rounds: int = 2, batch: int = 8, T: float = 0.5, gen: th.Generator | None = None):
    """ITGIS in the best context: per round, `batch` words not yet drawn from q ∝ exp(s / T), uniform in the first,
    each run with a backward. Returns the scores of the words (words,) and of the grid's values (grid_ok,), the words
    drawn and their margins."""
    V, s, ema, w, drawn, got = len(op.words), th.zeros(len(op.words)), None, 0.0, [], []
    for r in range(rounds):
        q = th.softmax(s / T, 0) if r else th.ones(V)
        q[drawn] = 0
        pick = th.multinomial(q, batch, generator=gen).tolist()
        m, g = gradients(scorer, encode, [op.render(0, op.words[j]) for j in pick])
        mean = th.stack([x[op.sites] for x in g]).mean(0)
        ema, w = mean if ema is None else mean + 0.9 * ema, 1 + 0.9 * w
        s = score(scorer, op.toks, ema / w)
        drawn, got = drawn + pick, got + m.tolist()
    return s, score(scorer, op.grid_toks, ema / w), drawn, got


@th.no_grad()
def neighbors(op: Open, scorer, k: int = 3):
    """A reading with no backward, the control that knows the embeddings but not the margin: each word's cosine
    similarity at the slot's last site to the k grid values of highest vote, in read()'s form."""
    unit = lambda toks: th.nn.functional.normalize(embedding(scorer, toks[:, -1].to(DEV)), dim=-1)  # noqa: E731
    G = unit(op.grid_toks)
    best = G[op.grid_vote[op.grid_ok].argsort(descending=True)[:k]]
    sim = lambda toks: th.cat([(unit(toks[a:a + 8192]) @ best.T).amax(1) for a in range(0, len(toks), 8192)]).cpu().double()  # noqa: E731
    return sim(op.toks), sim(op.grid_toks), [], []


@th.no_grad()
def score(scorer, toks: th.Tensor, grad: th.Tensor, chunk: int = 1 << 13) -> th.Tensor:
    """Each row of tokens at the slot's sites (n, sites), scored by its embeddings dotted with the sites' gradients."""
    return th.cat([sum(embedding(scorer, toks[a:a + chunk, i].to(DEV)) @ grad[i] for i in range(toks.shape[1])).cpu().double()
                   for a in range(0, len(toks), chunk)])


def oracle(op: Open, scorer, encode, cache: str, most: int = 256):
    """run(contexts, words) -> margins of those prompts, each run once ever (llm.baselines.Margins under `cache`). A
    forward holds only the trees a request needs: a full batch would pad 64 prompts to 16,384 nodes on Bonsai."""
    def fit(cases):
        plans = tables.plan(cases, encode, most)
        return tables.run(scorer, plans, len(cases), min(scorer.tokens, most * max(len(fo.trees) for _, fo, _ in plans)))
    mg = Margins(cache, op.beh, fit)

    def run(c: list[int], v: list[int]) -> th.Tensor:
        with th.no_grad():
            return mg([op.render(ci, op.words[vi]) for ci, vi in zip(c, v)])
    return run


def search(op: Open, run, budget: int, gen: th.Generator, reading=None, batch: int = 64, eps: float = 0.1):
    """Spend `budget` passes on prompts holding new words, with read()'s output or None for the control, new words at
    random; a reading's words count as runs and each costs 1 + BACKWARD passes. Returns every run as tensors of
    contexts, words and margins, in run order."""
    V, nc = len(op.words), len(op.base)
    n = th.zeros(V, dtype=th.long)  # contexts run per word, in base order
    tot = th.zeros(V, dtype=th.float64)  # summed votes of its runs
    key = th.rand(V, generator=gen)  # breaks ties among unrun words at random
    C, W, M, spent = [], [], [], 0

    def observe(v: th.Tensor, m: th.Tensor, cost: int):
        nonlocal spent
        C.append(n[v].clone()), W.append(v), M.append(m)
        tot[v] += m.double() - op.base[n[v]]
        n[v] += 1
        spent += cost

    if reading is not None:
        s, s_grid, drawn, got = reading
        observe(th.tensor(drawn, dtype=th.long), th.tensor(got), (1 + BACKWARD) * len(drawn))
    while spent < budget:
        k = min(batch, budget - spent)
        ran = n > 0
        vote = th.where(ran, tot / n.clamp(min=1), 0.0)
        if reading is None:
            prior = vote[ran].mean() if ran.any() else th.tensor(0.0, dtype=th.float64)
        else:  # the score as a vote: least squares on the grid's values and the words run
            x, y = th.cat([s_grid, s[ran]]), th.cat([op.grid_vote[op.grid_ok], vote[ran]])
            a = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum().clamp(min=1e-12)
            prior = y.mean() + a * (s - x.mean())
        pred = op.base[n.clamp(max=nc - 1)] + th.where(ran, vote, prior) + 1e-9 * key
        pred[n >= nc] = -math.inf
        fresh = th.where(~ran)[0]
        explore = fresh[th.randperm(len(fresh), generator=gen)[:int(eps * k)]]
        pred[explore] = -math.inf
        v = th.cat([pred.topk(k - len(explore)).indices, explore])
        observe(v, run(n[v].tolist(), v.tolist()), len(v))
    return th.cat(C), th.cat(W), th.cat(M)
