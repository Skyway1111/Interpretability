"""An adaptive model of a family's margins, refit on every pass run, and the search and estimate that propose from it
round by round (plan.md, The finder).

Two margin models share a calibrated law (Calibrated). LowRank, the small families' default: base[scene] + sum over
content slots k of g[scene, k] . v[k, value], the low-rank scene x content interaction of
parked/research/findings/llm-votes.md, plus low-rank interactions between pairs of content slots (rank 4 in Adaptive).
Anova, the finder on IOI: a low-rank term for every set of up to three slots, plus a small net over the slot values for
the conjunctions of more. Each fits the (case, margin) pairs observed so far by ridge least squares; it reads nothing
from the cases it ranks, and every pass run, designed probe or proposal, is one more observation. The family is an
index space (llm.baselines.Radix), so a fit predicts all of it at once by broadcasting, 118 million cases included.
Each round proposes from the current fit: search runs the top predicted cases not yet run; estimation
importance-samples by q ∝ √P(fail) under the calibrated law and averages the rounds' estimates, each unbiased given
the rounds before (llm.baselines.estimate_rounds).
"""
import itertools
import math

import torch as th

from llm.baselines import EPS, Radix, estimate_rounds, proposal
from llm.behaviors import Behavior, Case
from llm.gpt2 import DEV


def _place(t: th.Tensor, axes: list[int], shape: list[int]) -> th.Tensor:
    """t, whose dims are the given axes of `shape` in that order, as a view broadcastable to `shape`."""
    order = sorted(range(len(axes)), key=lambda i: axes[i])
    view = [1] * len(shape)
    for i in order:
        view[axes[i]] = shape[axes[i]]
    return t.permute(order).reshape(view)


class Calibrated:
    """What a margin model shares: a fit that holds out a fifth of its observations, and from them the predictive law
    of failing at each level. A model supplies encode(idx) -> two tensors describing the cases, predict on them,
    predict_all over the family, reset, and _als, its fit on given observations from its current parameters."""

    def fit(self, sc: th.Tensor, vid: th.Tensor, y: th.Tensor, iters: int = 8, gen: th.Generator | None = None,
            off: th.Tensor | None = None):
        """Fit to observations (sc, vid, y), and set self.sigma, the residual sd on a held-out fifth of them (fit on
        the rest first, then on all): the in-sample residual of a fit with as many parameters as observations is 0.
        `off`, a known part of each observed margin (another model's, say), is subtracted first; the held-out fifth
        stays in the margin's own units, so add it back to predict_all() before log_prob."""
        y = y.double()
        o = th.zeros_like(y) if off is None else off.double()
        n = len(y)
        self.hold = None
        if n >= 50:
            perm = th.randperm(n, generator=gen)
            hold, rest = perm[: n // 5], perm[n // 5 :]
            self._als(sc[rest], vid[rest], (y - o)[rest], iters)
            self.hold = (self.predict(sc[hold], vid[hold]) + o[hold], y[hold])
            self.sigma = max(1e-2, (self.hold[1] - self.hold[0]).std().item())
        else:
            self.sigma = max(1e-2, (y - o).std().item())
        self._als(sc, vid, y - o, iters)

    def scale(self, c: float) -> float:
        """The predictive law's scale at level c, calibrated: the s near sigma maximizing the held-out likelihood of
        1[y >= c] under the law (log_law), with a prior toward sigma, so a level without held-out hits keeps the
        residual sd."""
        if self.hold is None:
            return self.sigma
        pred, y = self.hold
        f = (y >= c).double()
        best = None
        for k in range(-2, 7):
            s = self.sigma * 2 ** (k / 2)
            z = (pred - c) / s
            ll = (f * log_law(z) + (1 - f) * log_law(-z)).sum().item() - (k / 2) ** 2 / 2
            if best is None or ll > best[0]:
                best = (ll, s)
        return best[1]

    def log_prob(self, pred: th.Tensor, c: float, prior: float = 20.0, bins: int = 6) -> th.Tensor:
        """log P(fail at c) per case: the law at the calibrated scale, corrected per decade of its own probability
        by the held-out hits in that decade, shrunk toward the law with `prior` pseudo-observations. The law's tail
        is a guess; the held-out cases the uniform share lands in the bulk say how often the fit's misses sit there."""
        s = self.scale(c)
        lp = log_law((pred - c) / s)
        if self.hold is None:
            return lp
        ph, yh = self.hold
        lh, f = log_law((ph - c) / s), (yh >= c).double()
        decade = lambda x: (-x / math.log(10)).clamp(0, bins - 1).floor().long()  # noqa: E731
        bh = decade(lh)
        n, hits, mass = (th.bincount(bh, weights=w, minlength=bins) for w in (None, f, lh.exp()))
        mean = mass / n.clamp(min=1)
        corr = th.where(n > 0, (hits + prior * mean) / ((n + prior) * mean.clamp(min=1e-300)), th.ones(bins, dtype=th.float64))
        return lp + corr.to(lp)[decade(lp)].log()


class LowRank(Calibrated):
    """pred = base[scene] + sum_k g[scene, k] . v[value_k] (+ sum over content slot pairs of p[value_k] . q[value_l], with
    `pairs`, each factor of rank `pair_rank`); the ridge pulls base to the observed mean, g to (1, 0, ...) and v, p, q to 0, so an unobserved scene gets
    the average pull, an unobserved value no vote, and a pair of slots no interaction until the data ask for one."""

    def __init__(self, beh: Behavior, rank: int = 1, ridge: tuple[float, float, float] = (0.1, 1.0, 0.1), pairs: bool = False,
                 pair_rank: int = 1):
        first = next(iter(beh.branches.values()))
        if any(list(sl) != list(first) for sl in beh.branches.values()):
            raise ValueError("the branches must share their slots")
        self.beh, self.r, self.R, self.ridge, self.radix = beh, rank, pair_rank, ridge, Radix(beh)
        names = list(first)
        self.content = [s for s in names if s not in beh.scene]
        self.cs, self.cc = [names.index(s) for s in beh.scene], [names.index(s) for s in self.content]
        # scene ids: per branch, its scene slots' combinations, the last fastest; value ids: per branch and slot, in order
        scene_base, sstride, vbase, slot_of, S = [], [], [], [], 0
        for sz in self.radix.sizes:
            ss = [sz[i] for i in self.cs]
            scene_base.append(S)
            sstride.append([math.prod(ss[i + 1:]) for i in range(len(ss))])
            S += math.prod(ss)
            vbase.append([len(slot_of) + sum(sz[j] for j in self.cc[:k]) for k in range(len(self.cc))])
            slot_of += [k for k, i in enumerate(self.cc) for _ in range(sz[i])]
        self.n_scenes, self.scene_base, self.sstride = S, th.tensor(scene_base), th.tensor(sstride, dtype=th.long).reshape(len(scene_base), -1)
        self.vbase, self.slot_of = th.tensor(vbase, dtype=th.long).reshape(len(vbase), -1), th.tensor(slot_of)
        self.pairs = [(k, j) for k in range(len(self.content)) for j in range(k + 1, len(self.content))] if pairs else []
        self.reset()

    def reset(self):
        """The parameters before any observation: no votes, unit gains, no interactions."""
        S, U, K, r = self.n_scenes, len(self.slot_of), len(self.content), self.r
        self.base = th.zeros(S, dtype=th.float64)
        self.g = th.zeros(S, K, r, dtype=th.float64)
        self.g[:, :, 0] = 1
        self.v = th.zeros(U, r, dtype=th.float64)
        gen = th.Generator().manual_seed(0)  # q starts off zero, or the alternation could never leave zero
        self.p = {kl: th.zeros(U, self.R, dtype=th.float64) for kl in self.pairs}
        self.q = {kl: 0.1 * th.randn(U, self.R, dtype=th.float64, generator=gen) for kl in self.pairs}
        self.sigma = 1.0

    def encode(self, idx: th.Tensor):
        """Scene index (n,) and content value indices (n, K) of the cases at these indices of the family."""
        bi, J = self.radix.digits(idx)
        return self.scene_base[bi] + (J[:, self.cs] * self.sstride[bi]).sum(1), self.vbase[bi] + J[:, self.cc]

    def _pair_terms(self, vid: th.Tensor, skip=None) -> th.Tensor:
        return sum(((self.p[kl][vid[:, kl[0]]] * self.q[kl][vid[:, kl[1]]]).sum(1) for kl in self.pairs if kl != skip), th.zeros(len(vid), dtype=th.float64))

    def predict(self, sc: th.Tensor, vid: th.Tensor) -> th.Tensor:
        return self.base[sc] + (self.g[sc] * self.v[vid]).sum((1, 2)) + self._pair_terms(vid)

    def predict_all(self, device="cpu") -> th.Tensor:
        """The prediction for every index of the family, float32 on `device`: per branch a sum of terms over a few
        axes each, broadcast to the branch's grid, so no case is ever listed."""
        base, g, v = (x.to(device, th.float32) for x in (self.base, self.g, self.v))
        p, q = ({kl: x[kl].to(device, th.float32) for kl in self.pairs} for x in (self.p, self.q))
        out = []
        for b, sz in enumerate(self.radix.sizes):
            ss = [sz[i] for i in self.cs]
            S = (self.scene_base[b] + th.arange(math.prod(ss))).reshape(ss).to(device)
            vals = [(self.vbase[b, k] + th.arange(sz[i])).to(device) for k, i in enumerate(self.cc)]
            acc = th.zeros(sz, device=device) + _place(base[S], self.cs, sz)
            for k, i in enumerate(self.cc):
                acc += _place(g[S, k] @ v[vals[k]].T, self.cs + [i], sz)
            for kj in self.pairs:
                k, j = kj
                acc += _place(p[kj][vals[k]] @ q[kj][vals[j]].T, [self.cc[k], self.cc[j]], sz)
            out.append(acc.flatten())
        return th.cat(out)

    def _als(self, sc: th.Tensor, vid: th.Tensor, y: th.Tensor, iters: int):
        """Alternating ridge least squares from the current parameters: the scenes' base and gains given the values,
        then each slot's values given the rest."""
        S, U, K, r = len(self.base), len(self.v), len(self.content), self.r
        d, lam_base, lam_g, lam_v = 1 + K * r, *self.ridge
        prior = th.zeros(d, dtype=th.float64)
        prior[0], prior[1::r] = y.mean(), 1.0
        lam = th.full((d,), lam_g, dtype=th.float64)
        lam[0] = lam_base
        eye_r = lam_v * th.eye(r, dtype=th.float64)
        for _ in range(iters):
            yp = y - self._pair_terms(vid)
            X = th.cat([th.ones(len(y), 1, dtype=th.float64), self.v[vid].reshape(len(y), K * r)], 1)
            A = th.zeros(S, d, d, dtype=th.float64).index_add_(0, sc, X[:, :, None] * X[:, None, :]) + th.diag(lam)
            b = th.zeros(S, d, dtype=th.float64).index_add_(0, sc, X * yp[:, None]) + lam * prior
            w = th.linalg.solve(A, b[..., None])[..., 0]
            self.base, self.g = w[:, 0], w[:, 1:].reshape(S, K, r)
            for k in range(K):
                resid = yp - self.base[sc] - sum((self.g[sc, j] * self.v[vid[:, j]]).sum(1) for j in range(K) if j != k)
                G = self.g[sc, k]
                A = th.zeros(U, r, r, dtype=th.float64).index_add_(0, vid[:, k], G[:, :, None] * G[:, None, :]) + eye_r
                b = th.zeros(U, r, dtype=th.float64).index_add_(0, vid[:, k], G * resid[:, None])
                rows = self.slot_of == k
                self.v[rows] = th.linalg.solve(A[rows], b[rows][..., None])[..., 0]
            main = self.base[sc] + (self.g[sc] * self.v[vid]).sum((1, 2))
            R = self.R
            for kl in self.pairs:  # each side of a pair's rank-R product by ridge, rows of its own slot only
                resid = y - main - self._pair_terms(vid, skip=kl)
                for side, other, k in ((self.p, self.q, kl[0]), (self.q, self.p, kl[1])):
                    f = other[kl][vid[:, kl[1] if k == kl[0] else kl[0]]]
                    A = th.zeros(U, R, R, dtype=th.float64).index_add_(0, vid[:, k], f[:, :, None] * f[:, None, :]) + lam_g * th.eye(R, dtype=th.float64)
                    b = th.zeros(U, R, dtype=th.float64).index_add_(0, vid[:, k], f * resid[:, None])
                    rows = self.slot_of == k
                    side[kl][rows] = th.linalg.solve(A[rows], b[rows][..., None])[..., 0]


class Net(th.nn.Module):
    """A margin from value ids (n, K), one id space for all slots: the first layer is the sum of one learned row per
    slot's value, then two more layers."""

    def __init__(self, n: int, hidden: int):
        super().__init__()
        self.first = th.nn.EmbeddingBag(n, hidden, mode="sum")
        self.bias = th.nn.Parameter(th.zeros(hidden))
        self.rest = th.nn.Sequential(th.nn.SiLU(), th.nn.Linear(hidden, hidden), th.nn.SiLU(), th.nn.Linear(hidden, 1))

    def forward(self, ids: th.Tensor) -> th.Tensor:
        return self.rest(self.first(ids) + self.bias)[:, 0]


class Anova(Calibrated):
    """pred = mu + the sum over every set T of up to `order` slots of a rank-R term sum_r prod_{k in T} F_T,k[value_k, r]
    (one-slot terms are free votes) + net(values). The terms are the low-rank interactions of slots, scene and content
    alike (parked/research/findings/llm-votes.md), fit from the current parameters by a ridge solve per slot per sweep, every
    term holding that slot at once; the net, trained on what the terms leave, holds the conjunctions of four or five
    slots, where IOI's rarest failures sit (parked/research/findings/llm-baselines.md). Values are numbered per branch, so
    branches share only mu. Both fit on `device`, in float32 on a GPU."""

    tag = "anova"

    def __init__(self, beh: Behavior, order: int = 3, ranks: tuple = (1, 4, 4), ridge: tuple = (0.1, 1.0, 10.0),
                 hidden: int = 128, steps: int = 1000, device=DEV):
        first = next(iter(beh.branches.values()))
        if any(list(sl) != list(first) for sl in beh.branches.values()):
            raise ValueError("the branches must share their slots")
        self.radix, self.ridge, self.hidden, self.steps, self.dev = Radix(beh), ridge, hidden, steps, device
        self.dt = th.float64 if device == "cpu" else th.float32
        K = len(first)
        self.vbase = th.tensor([[sum(sz[k] for sz in self.radix.sizes[:b]) for k in range(K)] for b in range(len(self.radix.sizes))])
        self.n = [sum(sz[k] for sz in self.radix.sizes) for k in range(K)]  # value ids per slot, over all branches
        self.flat = th.tensor([sum(self.n[:k]) for k in range(K)], device=device)  # each slot's offset in the net's one id space
        self.terms = [(T, ranks[len(T) - 1]) for o in range(1, order + 1) for T in itertools.combinations(range(K), o)]
        self.holds = [[(t, T.index(k)) for t, (T, _) in enumerate(self.terms) if k in T] for k in range(K)]
        self.lam = [th.diag(th.cat([th.full((self.terms[t][1],), ridge[len(self.terms[t][0]) - 1]) for t, _ in h])).to(device, self.dt) if h else None
                    for h in self.holds]
        self.reset()

    def reset(self):
        """No votes or interactions (each term's first factor zero, the rest small and random, so the sweeps can leave
        zero) and a fresh net."""
        gen = th.Generator().manual_seed(0)
        self.F = [[(0.1 * th.randn(self.n[k], R, generator=gen) * (i > 0)).to(self.dev, self.dt) for i, k in enumerate(T)] for T, R in self.terms]
        self.mu, self.sigma, self.hold = 0.0, 1.0, None
        with th.random.fork_rng(devices=[]):
            th.manual_seed(0)
            self.net = Net(sum(self.n), self.hidden).to(self.dev) if self.steps else None  # steps 0: the terms alone
        self.batches = th.Generator(self.dev).manual_seed(0)

    def encode(self, idx: th.Tensor):
        """Branch (n,) and value ids (n, K) of the cases at these indices."""
        bi, J = self.radix.digits(idx)
        return bi, self.vbase[bi] + J

    def _term(self, t: int, ids: th.Tensor, skip: int | None = None) -> th.Tensor:
        out = th.ones(len(ids), self.terms[t][1], dtype=self.dt, device=self.dev)
        for i, k in enumerate(self.terms[t][0]):
            if i != skip:
                out = out * self.F[t][i][ids[:, k]]
        return out

    def _terms(self, ids: th.Tensor) -> th.Tensor:
        return self.mu + sum(self._term(t, ids).sum(1) for t in range(len(self.terms)))

    @th.no_grad()
    def predict(self, bi: th.Tensor, ids: th.Tensor) -> th.Tensor:
        ids = ids.to(self.dev)
        return (self._terms(ids) + (self.net(ids + self.flat) if self.net else 0)).double().cpu()

    @th.no_grad()
    def predict_all(self, device="cpu") -> th.Tensor:
        """The prediction for every index of the family, float32 on `device`: the terms broadcast over each branch's
        grid, then the net over it. The net's first layer is a sum of one table row per slot, so the leading slots
        chunk the grid and each chunk's first layer is its leading rows plus two tables over the remaining slots,
        added by broadcasting: no case's input is ever gathered."""
        def grid(ts):  # the summed rows of every combination of these tables' values, the last fastest
            g = th.zeros(1, self.hidden, device=device)
            for t in ts:
                g = (g[:, None] + t[None]).reshape(-1, self.hidden)
            return g

        out = []
        for b, sz in enumerate(self.radix.sizes):
            rows = [slice(int(self.vbase[b, k]), int(self.vbase[b, k]) + sz[k]) for k in range(len(sz))]
            acc = th.full(sz, float(self.mu), device=device)
            for (T, _), F in zip(self.terms, self.F):
                eq = ",".join(chr(97 + i) + "z" for i in range(len(T))) + "->" + "".join(chr(97 + i) for i in range(len(T)))
                acc += _place(th.einsum(eq, *[f[rows[k]].to(device, th.float32) for f, k in zip(F, T)]), list(T), sz)
            acc = acc.flatten()
            if self.net:
                tab, rest, b1 = self.net.first.weight.to(device), self.net.rest.to(device), self.net.bias.to(device)
                T = [tab[int(self.flat[k]):][r] for k, r in enumerate(rows)]
                o = next(o for o in range(len(sz) + 1) if math.prod(sz[o:]) <= 1 << 20)
                h = (o + len(sz)) // 2
                A, B, n = grid(T[o:h]), grid(T[h:]), math.prod(sz[o:])
                for i, row in enumerate(grid(T[:o]) + b1):
                    acc[i * n:(i + 1) * n] += rest((row + A[:, None] + B[None]).reshape(n, -1))[:, 0]
                self.net.to(self.dev)
            out.append(acc)
        return th.cat(out)

    def _als(self, bi: th.Tensor, ids: th.Tensor, y: th.Tensor, iters: int):
        """Sweeps of block coordinate descent on the terms, a slot at a time: every term holding the slot is linear in
        its factor for that slot given the others, so one ridge solve per value updates them all. Then the net, from
        where it stood, on the residual. Every update is in place, so a sweep replays as one CUDA graph."""
        y, ids = y.to(self.dev, self.dt), ids.to(self.dev)
        self.mu = y.mean().item()
        parts = [self._term(t, ids).sum(1) for t in range(len(self.terms))]
        total = sum(parts, th.zeros_like(y))
        slots = [(k, h, ids[:, k].argsort(), th.bincount(ids[:, k], minlength=self.n[k]).tolist()) for k, h in enumerate(self.holds) if h]

        def build(k, held, order, counts):  # a slot's normal equations, given every other factor
            phi = th.cat([self._term(t, ids, skip=i) for t, i in held], 1)
            resid = y - self.mu - total + sum(parts[t] for t, _ in held)
            A = th.stack([x.T @ x for x in phi[order].split(counts)]) + self.lam[k]
            return A, th.zeros(self.n[k], phi.shape[1], dtype=self.dt, device=self.dev).index_add_(0, ids[:, k], phi * resid[:, None])

        def update(held, w):  # the slot's new factors in place, and the parts they change
            col = 0
            for t, i in held:
                R = self.terms[t][1]
                self.F[t][i].copy_(w[:, col:col + R])
                col += R
                new = self._term(t, ids).sum(1)
                total.sub_(parts[t]).add_(new)
                parts[t].copy_(new)

        solve = lambda A, b: th.linalg.solve(A, b[..., None])[..., 0]  # noqa: E731
        if self.dev == "cpu":
            for _ in range(iters):
                for k, held, order, counts in slots:
                    update(held, solve(*build(k, held, order, counts)))
        else:  # the solver cannot be captured, so each slot is two graphs around an eager solve
            graphs = []
            for k, held, order, counts in slots:
                w = solve(*build(k, held, order, counts))
                update(held, w)
                gb, gu = th.cuda.CUDAGraph(), th.cuda.CUDAGraph()
                with th.cuda.graph(gb):
                    A, b = build(k, held, order, counts)
                with th.cuda.graph(gu):
                    update(held, w)
                graphs.append((gb, A, b, w, gu))
            for _ in range(iters - 1):
                for gb, A, b, w, gu in graphs:
                    gb.replay()
                    w.copy_(solve(A, b))
                    gu.replay()
        if self.net:
            self._train(ids + self.flat, (y - self.mu - total).float())

    def _train(self, x: th.Tensor, r: th.Tensor):
        """`steps` AdamW steps of the net on minibatches drawn up front."""
        J = th.randint(len(r), (self.steps, min(len(r), 1 << 16)), generator=self.batches, device=self.dev)
        gpu = self.dev != "cpu"
        opt = th.optim.AdamW(self.net.parameters(), lr=3e-3, weight_decay=0.1, fused=gpu, capturable=gpu)
        j = J[0].clone()

        def step():
            opt.zero_grad(set_to_none=True)  # under capture, the backward then writes the graph's own gradients
            (self.net(x[j]) - r[j]).pow(2).mean().backward()
            opt.step()

        with th.enable_grad():
            replay(step, self.steps, gpu, lambda i: j.copy_(J[i]), warm=3)


def replay(step, n: int, gpu: bool, before=lambda i: None, warm: int = 1):
    """step() n times, before(i) ahead of each. A small step on a GPU is all kernel launches, so after `warm` eager runs
    on a side stream it is captured once as a CUDA graph and replayed; capture records the step without running it."""
    if not gpu:
        for i in range(n):
            before(i)
            step()
        return
    side = th.cuda.Stream()
    side.wait_stream(th.cuda.current_stream())
    with th.cuda.stream(side):
        for i in range(min(warm, n)):
            before(i)
            step()
    th.cuda.current_stream().wait_stream(side)
    if n > warm:
        graph = th.cuda.CUDAGraph()
        with th.cuda.graph(graph):
            step()
        for i in range(warm, n):
            before(i)
            graph.replay()


def log_law(z: th.Tensor) -> th.Tensor:
    """log P(fail) at standardized distance z from the level: a logistic law scaled to the Gaussian's variance,
    sigmoid(z π / √3). Its tails decay exponentially, not like a Gaussian's: a fit's misses sit far below the level
    far more often than Φ allows, and a proposal that follows Φ there reaches them only through its uniform share."""
    return th.nn.functional.logsigmoid(z * math.pi / math.sqrt(3))


def gauss_proposal(log_p: th.Tensor, eps: float = EPS, power: float = 0.5) -> th.Tensor:
    """Draw probabilities over the family from each case's log chance of failing (LowRank.log_prob), to the `power`,
    normalized and mixed with eps uniform. For an indicator known only through its probability p, the
    variance-optimal proposal is q ∝ sqrt(p): drawing by p itself puts so little on a case the fit doubts that one
    hit there swamps the estimate."""
    w = th.softmax(power * log_p, 0)
    return (1 - eps) * w + eps / len(log_p)


def probes(beh: Behavior) -> list[Case]:
    """The designed warm start: each branch's neutral frame and every single-slot change of it, the cases of
    llm/find.py's slot votes."""
    out = {}
    for b, slots in beh.branches.items():
        frame = beh.frame(b)
        for s, values in slots.items():
            for v in values:
                if c := beh.render(b, {**frame, s: v}):
                    out[c.prompt] = c
    return list(out.values())


class Adaptive:
    """Rounds of propose, run, refit over a family's index space (llm.baselines.Radix). `oracle(idx) -> margins` runs
    the cases at those indices; every call is charged. `warm` are indices observed first (the designed probes),
    charged like any pass; `skip` marks indices that are not prompts (values that clash). Search refits after every
    `batch` passes, an `eps` share of them uniform among the cases not yet run, so a value the fit has never seen is
    still reached: each failure found moves the next batch onto its neighbors, so frequent refits find more (IOI,
    plan.md). Estimation runs `rounds` rounds proposing by `law`, "gauss" (gauss_proposal) or "half"
    (baselines.proposal), and averages the rounds' estimates after the first `1 - final` share of them; more rounds
    leave each round's estimate fewer draws. Its defensive share comes from the law at three times its scale, `wide`
    of it, and a tenth of that uniform; in expectation that scores within noise of a uniform share (IOI, benchmarks.md).
    `model` is the margin model: LowRank (rank, pairs, pair_rank) unless given, as Anova is on IOI. Everything over the
    family lives on the generator's device."""

    def __init__(self, beh: Behavior, rank: int = 1, batch: int = 64, rounds: int = 16, warm: list[int] = (), eps: float = EPS,
                 law: str = "gauss", final: float = 0.5, pairs: bool = True, skip: th.Tensor | None = None, pair_rank: int = 4,
                 wide: float = 0.1, model: Calibrated | None = None):
        self.model, self.warm, self.skip = model or LowRank(beh, rank, pairs=pairs, pair_rank=pair_rank), list(warm), skip
        self.batch, self.rounds, self.eps, self.law, self.final, self.N = batch, rounds, eps, law, final, self.model.radix.N
        self.wide = wide
        # cached results' keys: what each task's fit depends on
        m = getattr(self.model, "tag", f"R{pair_rank}")
        self.search_tag, self.estimate_tag = f"b{batch}{m}e{eps:g}", f"r{rounds}{m}e{eps:g}w{wide:g}f{final:g}{law}"

    def _start(self, gen: th.Generator):
        dev = gen.device
        self.gen, self.fit_gen = gen, th.Generator().manual_seed(int(th.randint(1 << 62, (1,), generator=gen, device=dev)))
        self.seen, self.run = th.zeros(self.N, device=dev), th.zeros(self.N, dtype=th.bool, device=dev)
        self.closed = self.run.clone() if self.skip is None else self.skip.to(dev).clone()  # run, or not a prompt
        self.model.reset()

    def _observe(self, idx: th.Tensor, m: th.Tensor) -> th.Tensor:
        self.seen[idx], self.run[idx], self.closed[idx] = m.to(self.seen), True, True
        i = self.run.nonzero()[:, 0]
        self.model.fit(*self.model.encode(i), self.seen[i].cpu(), gen=self.fit_gen)
        return self.model.predict_all(self.seen.device)

    def _uniform(self, n: int) -> th.Tensor:
        """n distinct indices drawn uniformly among the open ones."""
        keys = th.rand(self.N, generator=self.gen, device=self.closed.device).masked_fill_(self.closed, -1)
        return keys.topk(n).indices

    def search(self, oracle, budget: int, c, gen: th.Generator):
        """Failures at level c found per pass: the warm start, then batches of the top predicted cases not yet run and
        an eps share of random ones, refitting after each. The ranking does not depend on c, so a list of levels gets
        a list from one run."""
        self._start(gen)
        n = self.batch
        first = th.tensor(self.warm, dtype=th.long, device=gen.device) if self.warm else self._uniform(n)
        pred, spent = self._observe(first, oracle(first)), len(first)
        while spent < budget:
            k = min(n, budget - spent)
            explore = self._uniform(int(self.eps * k))
            top = pred.masked_fill(self.closed, -th.inf).index_fill_(0, explore, -th.inf).topk(k - len(explore)).indices
            idx = th.cat([top, explore])
            pred = self._observe(idx, oracle(idx))
            spent += len(idx)
        count = lambda c: ((self.seen >= c) & self.run).sum().item() / spent  # noqa: E731
        return [count(x) for x in c] if isinstance(c, (list, tuple)) else count(c)

    def propose(self, c: float) -> th.Tensor:
        if self.law != "gauss":
            return proposal(self.pred, c)
        q = gauss_proposal(self.model.log_prob(self.pred, c), self.eps)
        if not self.wide:
            return q
        # the defensive share from the law at three times its scale: a failure the fit narrowly misses gets far more
        # than the uniform share would give it; a tenth of the share stays uniform
        broad = gauss_proposal(log_law((self.pred - c) / (3 * self.model.scale(c))), 0.1)
        return (q - self.eps / len(q)) + self.eps * broad

    def observe(self, idx: th.Tensor, m: th.Tensor, w: th.Tensor):
        u, inv = idx.unique(return_inverse=True)
        self.pred = self._observe(u, th.zeros(len(u), device=m.device).scatter_(0, inv, m.float()))

    def estimate(self, oracle, budget: int, c: float, gen: th.Generator, fail: th.Tensor | None = None):
        """The family's failure rate at level c by estimate_rounds: the warm start first, then rounds proposing from
        the fit and refitting on what they drew. With `fail`, the truth, (estimate, exact MSE)."""
        self._start(gen)
        self.pred = th.zeros(self.N, device=gen.device)
        first = th.tensor(self.warm, dtype=th.long, device=gen.device) if self.warm else self._uniform(budget // self.rounds)
        return estimate_rounds(self, oracle, self.N, budget, c, gen, self.rounds, self.final, first, self.skip, fail)


def generic(beh: Behavior) -> Adaptive:
    """The generic surrogate control (plan.md, The finder): an MLP on one-hot slots, Anova's net with no low-rank terms,
    in the finder's search and estimation loop, started from uniform draws instead of the designed probes."""
    model = Anova(beh, order=0)
    model.tag = "mlp"
    return Adaptive(beh, model=model)
