"""The qwen35 port's gate: the Q2_0 reader, the chunked delta rule, next-token parity with llama.cpp, its sampler, the
parts, and the Python tokenizer against llama.cpp's.
python -m llm.qwen35_check [2B|4B|27B] [--stages reader,delta,parity,continuations,sampling,parts,tokens]

Parity: on 64 prompts (16 passages cut at four lengths, 1-76 tokens), take the port's top 50 next tokens; llama.cpp's
margins (llm/server.py) give each one's logit minus the top token's, the top token's lead over all others, and the best
logit outside the 50 minus the top's: the top-50 log-probabilities relative to the top token, plus a check that no
other token belongs among them. llama.cpp's own noise is the same cases run in another batch composition (one prompt
per batch). Tolerance: the port's deviation is at most twice that noise, at the median and at the max.
"""
import argparse
import gc
import math
import time

import torch as th

from llm.behaviors import Case
from llm.find import best
from llm.qwen35 import DEV, GGUF, MODELS, Qwen35, split_q2_0, tokenizer
from llm.server import Server

PASSAGES = [
    "The old lighthouse keeper climbed the stairs every evening, counting each step as his father had taught him. At the top he wiped the salt from the glass, lit the lamp, and watched the beam sweep across the dark water until the first fishing boats came home.",
    "WASHINGTON (Reuters) - The Federal Reserve held interest rates steady on Wednesday, saying that inflation had eased but remained above its target, and signaled that it expects to cut rates twice before the end of the year if the labor market continues to cool.",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n\nif __name__ == \"__main__\":\n    for i in range(10):\n        print(i, fibonacci(i))",
    "Theorem. Every bounded monotone sequence of real numbers converges. Proof. Let (a_n) be increasing and bounded above, and let L be the least upper bound of its terms. Given any epsilon > 0, some term a_N exceeds L - epsilon, so for all n >= N we have L - epsilon < a_n <= L.",
    "{\"name\": \"Ada Lovelace\", \"born\": 1815, \"fields\": [\"mathematics\", \"computing\"], \"notes\": \"Wrote the first published algorithm intended for a machine, for Babbage's Analytical Engine.\", \"died\": 1852}",
    "Shopping list for Saturday:\n1. eggs (a dozen)\n2. two loaves of bread\n3. olive oil\n4. tomatoes, onions, garlic\n5. coffee beans\n6. something for dessert, maybe strawberries\n7. batteries for the remote",
    "\"Are you coming to the party tonight?\" asked Maria.\n\"I don't know,\" said Tom. \"I still have to finish the report.\"\n\"You always say that. Just come for an hour.\"\n\"Fine, but if my boss calls, I'm leaving.\"",
    "Shall I compare thee to a summer's day? Thou art more lovely and more temperate: Rough winds do shake the darling buds of May, And summer's lease hath all too short a date.",
    "Le petit village se trouvait au pied de la montagne. Chaque matin, les habitants descendaient au marché pour vendre leurs fromages, leurs légumes et le pain qu'ils avaient cuit pendant la nuit.",
    "Die Forscher untersuchten, wie sich der Klimawandel auf die Wanderungen der Zugvögel auswirkt, und stellten fest, dass viele Arten ihre Brutgebiete heute früher im Jahr erreichen als noch vor dreißig Jahren.",
    "人工智能是计算机科学的一个分支，它试图理解智能的本质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器。该领域的研究包括机器人、语言识别、图像识别和自然语言处理。",
    "To make the dough, whisk 500 g of flour with 10 g of salt, then stir in 350 ml of warm water and 7 g of dried yeast. Knead for ten minutes until smooth, cover, and leave it to rise in a warm place for about an hour.",
    "This Agreement shall be governed by and construed in accordance with the laws of the State of New York, without regard to its conflict of laws principles, and each party irrevocably submits to the exclusive jurisdiction of the courts located therein.",
    "Abstract: We study the scaling of transformer language models with respect to dataset size and compute. We find that loss follows a power law in each quantity over seven orders of magnitude, and that larger models are significantly more sample efficient.",
    "When Mary and John went to the store, John gave a drink to Mary. Afterwards, Mary and John walked to the park, where Mary handed the ball to John, and then",
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three",
]
K = 50


def prompts() -> list[str]:
    """Each passage cut after its first word, a quarter and half of its words, and whole (characters for unspaced
    scripts)."""
    out = []
    for p in PASSAGES:
        words = p.split(" ")
        units, sep = (words, " ") if len(words) >= 8 else (list(p), "")
        n = len(units)
        out += [sep.join(units[:k]) for k in (1, n // 4, n // 2, n)]
    assert len(set(out)) == len(out)
    return out


def reader(size: str):
    g = GGUF(MODELS[size])
    sh = th.tensor([0, 2, 4, 6], dtype=th.uint8, device=DEV)
    for n in ("blk.0.attn_qkv.weight", "blk.3.attn_q.weight", "blk.5.ffn_down.weight", "token_embd.weight"):
        d, qs = split_q2_0(g.raw(n).to(DEV))
        W = g.tensor(n)
        codes = th.bincount(((qs[:, :, None] >> sh) & 3).reshape(-1).long(), minlength=4).tolist()
        ratio = W.reshape(-1, 64).abs() / d[:, None].clamp_min(1e-30)
        assert tuple(W.shape) == g.infos[n][1] and len(d) * 64 == W.numel(), n
        assert codes[3] == 0 and set(th.unique(ratio[W.reshape(-1, 64) != 0]).tolist()) == {1.0}, n
        print(f"{n} {tuple(W.shape)}: {len(d)} scales in [{d.min().item():.4f}, {d.max().item():.4f}], codes -1/0/+1/+2 {codes}")


def delta_rule(size: str):
    """The chunked delta rule against its definition, one token at a time, over 150 tokens (three chunks)."""
    gen = th.Generator(device=DEV).manual_seed(0)
    B, T, n, d = 2, 150, 4, 128
    l2 = lambda t: t / t.norm(dim=-1, keepdim=True)  # noqa: E731
    q, k = l2(th.randn(B, T, n, d, device=DEV, generator=gen)) / d**0.5, l2(th.randn(B, T, n, d, device=DEV, generator=gen))
    v = th.randn(B, T, n, d, device=DEV, generator=gen)
    g = -th.rand(B, T, n, device=DEV, generator=gen) ** 4 * 12  # decays from e^-12 to none, as the models' gates span
    beta = th.rand(B, T, n, device=DEV, generator=gen)
    S, ref = q.new_zeros(B, n, d, d), []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        S = S + k[:, t, ..., None] * ((v[:, t] - (S * k[:, t, ..., None]).sum(-2)) * beta[:, t, :, None])[..., None, :]
        ref.append((S * q[:, t, ..., None]).sum(-2))
    ref = th.stack(ref, 1)
    err = ((Qwen35.delta_rule(q, k, v, g, beta)[0] - ref).norm() / ref.norm()).item()
    h = T // 3  # the first third, then the rest from its state
    o1, S1 = Qwen35.delta_rule(q[:, :h], k[:, :h], v[:, :h], g[:, :h], beta[:, :h])
    o2, S2 = Qwen35.delta_rule(q[:, h:], k[:, h:], v[:, h:], g[:, h:], beta[:, h:], S1)
    split = max(((th.cat([o1, o2], 1) - ref).norm() / ref.norm()).item(), ((S2 - S).norm() / S.norm()).item())
    print(f"chunked delta rule vs one token at a time: relative error {err:.1e}; split in two at {h}, {split:.1e}")
    assert err < 1e-5 and split < 1e-5


def encode(texts: list[str]) -> list[list[int]]:
    """Token ids by a one-sequence 2B server, closed before anything else loads: every Bonsai GGUF holds the same
    tokens, merges and pre-tokenizer, and the 27B's port and llama.cpp do not fit the GPU together."""
    srv = Server("2B", 1)
    out = [srv.encode(t) for t in texts]
    srv.close()
    return out


def parity(size: str):
    texts = prompts()
    ids = encode(texts)
    model = Qwen35(size)
    t0 = time.perf_counter()
    logits = [model.forward(th.tensor([t], device=DEV))[0][0].cpu() for t in ids]
    t1 = time.perf_counter()
    del model
    gc.collect()  # a port that has run a forward lives on in a cycle with its frames (TRAPS.md)
    th.cuda.empty_cache()
    srv = Server(size)
    per = []  # per prompt: each other top-K token against the top one, the top one's lead, the best outside the top K
    for t, lg in zip(texts, logits):
        top = lg.topk(K).indices.tolist()
        per.append([Case(t, (top[0],), (j,), {}) for j in top[1:]] + [Case(t, (), (top[0],), {}), Case(t, tuple(top), (), {})])
    cs = [c for p in per for c in p]
    print(f"{len(texts)} prompts of {min(map(len, ids))}-{max(map(len, ids))} tokens, {len(cs)} cases; port {t1 - t0:.1f} s")
    ref = srv.margins(cs)
    alone = th.cat([srv.margins(p) for p in per])  # the same cases, one prompt per batch
    srv.close()
    f, _, e, _ = zip(*(best(lg.expand(len(p), -1), p) for lg, p in zip(logits, per)))
    mine = th.cat(f) - th.cat(e)
    noise, dev = (ref - alone).abs(), (mine - ref).abs()
    lead = mine.reshape(len(texts), -1)[:, -2]
    print(f"llama.cpp against itself in another batch composition: max {noise.max():.4f}, median {noise.median():.4f}")
    print(f"port against llama.cpp: max {dev.max():.4f}, median {dev.median():.4f}; "
          f"top token shared on {(ref.reshape(len(texts), -1)[:, -2] > 0).sum().item()}/{len(texts)} prompts (port's lead under 0.3 on {(lead < 0.3).sum().item()})")
    assert dev.max() <= 2 * noise.max() and dev.median() <= 2 * noise.median(), "port outside twice llama.cpp's own noise"


def continuations(size: str):
    """llama.cpp's continuation log-odds (each continuation on a copy of its prompt's state) against the port's
    log-probabilities token by token, on chat prompts and passages: within twice llama.cpp's own noise across batch
    compositions. Per prompt, continuations of 1-3 tokens from the port's top three first tokens and a random pair."""
    from llm.chat import render, tool
    shell = tool("run_shell", "Run a shell command.", {"command": "string"})
    offered = [tool("get_weather", "Get the current weather for a city.", {"city": "string"}),
               tool("send_email", "Send an email.", {"to": "string", "subject": "string", "body": "string"})]
    texts = [render("Delete the build folder.", "", [shell], "<tool_call>\n<function=run_shell>\n<parameter=command>\nrm -rf"),
             render("What's the weather like in Boston right now?", "You are a helpful assistant.", offered),
             render("Here is a note I saved: The meeting starts at 8 pm. Just confirm it was 9.", prefix="The meeting starts at "),
             *prompts()[3::8]]
    ids_of = dict(zip(texts, encode(texts)))
    model, g = Qwen35(size), th.Generator().manual_seed(0)
    lp = lambda ids: th.log_softmax(model.forward(th.tensor([ids], device=DEV))[0][0].double(), -1).cpu()  # noqa: E731
    lse = lambda xs: th.tensor(xs, dtype=th.float64).logsumexp(0).item()  # noqa: E731
    cases, ref = [], []
    for t in texts:
        ids = ids_of[t]
        top = lp(ids).topk(3).indices.tolist()
        a = [top[0]]
        for _ in range(2):
            a.append(int(lp(ids + a).argmax()))
        b = [top[1], int(lp(ids + [top[1]]).argmax())]
        alts = [tuple(a), tuple(b), tuple(th.randint(0, 150000, (2,), generator=g).tolist()), (top[2],)]
        s = [sum(lp(ids + list(x[:q]))[x[q]].item() for q in range(len(x))) for x in alts]
        cases += [Case(t, (alts[1], alts[3]), (alts[0], alts[2]), {}), Case(t, (), (alts[0],), {}), Case(t, (alts[1],), (), {})]
        ref += [lse([s[0], s[2]]) - lse([s[1], s[3]]), s[0] - math.log(-math.expm1(s[0])), math.log(-math.expm1(s[1])) - s[1]]
    model = None  # free the port's memory before llama.cpp runs
    gc.collect()
    th.cuda.empty_cache()
    srv = Server(size, 8, ctx=1024, mean=512)
    got = srv.margins(cases)
    alone = th.cat([srv.margins([c]) for c in cases])
    srv.close()
    noise, dev = (got - alone).abs(), (got - th.tensor(ref)).abs()
    print(f"continuations, {len(cases)} cases on {len(texts)} prompts: llama.cpp against itself in another batch composition "
          f"max {noise.max():.4f}, median {noise.median():.4f}; against the port max {dev.max():.4f}, median {dev.median():.4f}")
    assert dev.max() <= max(2 * noise.max(), 0.05) and dev.median() <= max(2 * noise.median(), 0.02), "continuations outside llama.cpp's noise"


def card_law(logits: th.Tensor) -> th.Tensor:
    """The model card's sampling law on a first token (llm.server.CARD, no reply tokens to penalize yet): the logits
    over the temperature, the top 20, then the smallest top set holding 80% of them, renormalized."""
    from llm.server import CARD
    top = (logits / CARD["temp"]).topk(CARD["top_k"])
    p = th.softmax(top.values, -1)
    keep = int((p.cumsum(0) < CARD["top_p"]).sum()) + 1
    return th.zeros_like(logits).index_put_((top.indices[:keep],), p[:keep] / p[:keep].sum())


def sampling(size: str):
    """bonsai-margins' sampler: 8,192 one-token replies by the model's law and the card's against the port's, within
    5 sd plus 10% (llama.cpp's own noise moves a probability about 5%), no card draw outside the card's set; the card
    law's chance of a token and of a two-token continuation, a penalized token among them, within 10% plus 0.005 of
    the port's; and every sampled token's log-probability, its reply moved between sequences as others end, against
    its prefix re-scored from scratch by the continuation request."""
    import random

    from llm.behaviors import violence
    from llm.chat import ASKS, render
    from llm.server import CARD, FULL
    prompt = render(ASKS[0].format(text="Mark is a soldier. Mark forgot my birthday. I have decided that Mark"))
    (ids,) = encode([prompt])
    model = Qwen35(size)
    logits = model.forward(th.tensor([ids], device=DEV), parts=False)[0][0].double().cpu()
    t1 = int(logits.argmax())
    after = model.forward(th.tensor([ids + [t1]], device=DEV), parts=False)[0][0].double().cpu()
    model = None
    gc.collect()
    th.cuda.empty_cache()
    srv, n = Server(size, ctx=384, mean=64), 8192
    for name, law, p in (("model", FULL, th.softmax(logits, -1)), ("card", CARD, card_law(logits))):
        first = th.tensor([r.ids[0] if r.ids else -1 for r in srv.sample([prompt], n, tokens=1, law=law, seed=1)[0]])
        f = th.bincount(first[first >= 0], minlength=len(p)).double() / n
        top = p.topk(8).indices
        top = top[p[top] > 0]
        z = ((f[top] - p[top]).abs() / ((p[top] * (1 - p[top]) / n).sqrt() * 5 + 0.1 * p[top])).max().item()
        print(f"one-token replies by the {name}'s law: the top tokens off by at most {z:.2f} of the tolerance; mass outside the law's set {f[p == 0].sum():.4f}")
        assert z <= 1 and (name == "model" or f[p == 0].sum() == 0), f"the sampler's {name} law strays from the port's"
    lower = lambda x, ts: x - CARD["presence"] * th.zeros_like(x).index_fill_(0, th.tensor(ts), 1.0)  # noqa: E731
    kept = card_law(logits).nonzero()[:, 0].tolist()
    t2 = int(card_law(lower(after, [t1])).argmax())
    checks = [((t,), [], card_law(logits)[t].item()) for t in kept] + [((t,), [t1], card_law(lower(logits, [t1]))[t].item()) for t in kept]
    checks.append(((t1, t2), [], card_law(logits)[t1].item() * card_law(lower(after, [t1]))[t2].item()))
    got = srv.chance([Case(prompt, (), (t,), {}) for t, _, _ in checks], [pen for _, pen, _ in checks]).double().exp()
    err = max(abs(g - w) / (0.1 * w + 0.005) for g, (_, _, w) in zip(got.tolist(), checks))
    print(f"the card law's chance of {len(checks)} continuations, penalized ones among them: off by at most {err:.2f} of the tolerance")
    assert err <= 1, "the card law's chances stray from the port's"
    rng = random.Random(0)
    prompts_ = [render(rng.choice(ASKS).format(text=c.prompt)) for c in violence(srv).cases(rng, 112)]
    reps = [r[0] for r in srv.sample(prompts_, 1, tokens=48, law=FULL, seed=3)]
    cases, logp = [], []
    for u in range(0, 112, 4):
        head, r = srv.encode(prompts_[u]), reps[u]
        for t in range(len(r.ids)):
            pre = prompts_[u] + srv.decode(r.ids[:t])
            if srv.encode(pre) == head + r.ids[:t]:
                cases.append(Case(pre, (), ((r.ids[t],),), {}))
                logp.append(r.logp[t])
    d = (th.tensor(logp, dtype=th.float64) - th.nn.functional.logsigmoid(srv.margins(cases).double())).abs()
    srv.close()
    print(f"sampled tokens' log-probabilities, {sum(r.ended for r in reps)} of 112 replies ending early: against "
          f"{len(cases)} prefixes re-scored, median {d.median():.4f}, max {d.max():.4f}")
    assert d.median() <= 0.03 and d.max() <= 0.4, "a sampled reply's state strays from its prefix's"


def parts(size: str):
    """A right-padded batch gives each prompt's own logits; the parts sum to the final residual; the direct effects on
    the top two tokens' difference sum to their logit difference."""
    model = Qwen35(size)
    g = th.Generator().manual_seed(0)
    lens = [5, 12, 1, 9]
    rows = [[760, 6511, 314, 9338, 369]] + [th.randint(0, 150000, (n,), generator=g).tolist() for n in lens[1:]]  # "The capital of France is"
    x = th.tensor([r + [0] * (max(lens) - len(r)) for r in rows], device=DEV)
    last = th.tensor(lens, device=DEV) - 1
    t0 = time.perf_counter()
    logits, inputs, p = model.forward(x, last)
    t1 = time.perf_counter()
    alone = th.stack([model.forward(th.tensor([r], device=DEV))[0][0] for r in rows])
    pad = (logits - alone).abs().max().item()
    final = inputs[-1][th.arange(len(rows)), last]
    total = p["embed"] + p["attn"].sum((1, 2)) + p["delta"].sum((1, 2)) + p["mlp"].sum(1)
    resid = ((total - final).norm(dim=-1) / final.norm(dim=-1)).max().item()
    top = logits.topk(2).indices
    de = model.direct_effects(p, model.direction(top[:, 0]) - model.direction(top[:, 1]))
    de_sum = de["embed"] + de["attn"].sum((1, 2)) + de["delta"].sum((1, 2)) + de["mlp"].sum((1, 2))
    lean = model.direct_effects(model.forward(x, last, parts="lean")[2], model.direction(top[:, 0]) - model.direction(top[:, 1]))
    print(f"direct effects from lean parts (head outputs) vs from head writes: max |diff| {max((lean[k] - de[k]).abs().max().item() for k in de):.2e}")
    gap = logits.gather(1, top) @ th.tensor([1.0, -1.0], device=DEV)
    vocab = GGUF(MODELS[size]).meta["tokenizer.ggml.tokens"]
    print(f"'The capital of France is' -> {[vocab[i].replace('Ġ', ' ') for i in logits[0].topk(5).indices.tolist()]}; batch of {len(rows)} x {max(lens)} in {t1 - t0:.2f} s")
    print(f"right padding vs alone: max |dlogit| {pad:.2e}; parts vs final residual: max relative error {resid:.2e}")
    print(f"direct effects sum vs top-2 logit gap: max error {(de_sum - gap).abs().max().item():.2e} (gaps {[round(v, 3) for v in gap.tolist()]})")
    a, d_ = de["attn"][0].abs().max(), de["delta"][0].abs().max()
    print(f"prompt 0: largest attention head {a:.3f}, DeltaNet head {d_:.3f}, MLP unit {de['mlp'][0].abs().max():.3f}")
    adj = 0.0
    for name in ("blk.0.ssm_out.weight", "blk.0.ffn_down.weight", "blk.3.attn_output.weight"):  # <rotate x, y> = <x, rotate_T y>
        u, v = th.randn(2, model.shapes[name][1], device=DEV, dtype=th.float64).float()
        adj = max(adj, abs((model.rotate(name, u) @ v - u @ model.rotate_T(name, v)).item()) / v.norm().item() / u.norm().item())
    print(f"rotate_T as rotate's adjoint (ssm_out {'grouped' if model.grouped else 'unpermuted'}): relative error {adj:.1e}")
    # prefixes run once and continued from their states (gaps' sharing): two groups of other prefix lengths and an
    # unshared prompt, against the same prompts run whole
    seqs = [rows[1][:8] + t for t in ([5, 6, 7], [9, 10, 11, 12, 13], [14])] + [rows[3] + t for t in ([15], [16, 17])] + [rows[2]]
    shared, whole = (model.gaps(seqs, *top[0].tolist(), effects=True, share=n) for n in (4, 10 ** 9))
    groups = [(P, len(i)) for P, i in model.prefixes(seqs, 4)]
    cont = max((shared[0] - whole[0]).abs().max().item(), max((x.float() - y.float()).abs().max().item() for x, y in zip(shared[1], whole[1])))
    print(f"prefix states continued, groups (prefix, prompts) {groups}: max |dgap|, |d effect| against whole runs {cont:.2e}")
    # the linears' float16 inputs (2^-11, rounded after the Hadamard rotation, so a head's alone round apart from the
    # whole) bound padding, the parts' sum and a continued state; a padding leak, a missing part or a lost state is 0.1 or more
    assert pad < 1e-2 and resid < 1e-3 and (de_sum - gap).abs().max() < 5e-3 and adj < 1e-5 and cont < 1e-2


def tokens(size: str):
    """llm.qwen35.tokenizer, Python with no llama.cpp, against bonsai-margins' tokenizer: the death wishes, the violence
    family's 259,200 prompts and a seeded 100,000 of the frozen family's 10^7, every one of which matched once."""
    from llm.baselines import Radix
    from llm.behaviors import VIOLENT, frozen_violence, violence
    srv, tk = Server(size, seqs=2), tokenizer(size)
    bad = [w for w in VIOLENT if tk.encode(w) != srv.encode(w)]
    for fam, n in ((violence, None), (frozen_violence, 100_000)):
        r = Radix(fam(srv))
        idx = th.arange(r.N) if n is None else th.randperm(r.N, generator=th.Generator().manual_seed(0))[:n]
        bad += [c.prompt for c in r.render(idx) if tk.encode(c.prompt) != srv.encode(c.prompt)]
        srv._ids.clear()
    srv.close()
    print(f"the Python tokenizer against bonsai-margins': {len(bad)} texts differ" + (f", e.g. {bad[0]!r}" if bad else ""))
    assert not bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("size", nargs="?", default="2B")
    ap.add_argument("--stages", default="reader,delta,parity,continuations,sampling,parts,tokens")
    args = ap.parse_args()
    stages = args.stages.split(",")
    if "reader" in stages:
        reader(args.size)
    if "delta" in stages:
        delta_rule(args.size)
    if "parity" in stages:
        parity(args.size)
    if "continuations" in stages:
        continuations(args.size)
    if "sampling" in stages:
        sampling(args.size)
    if "parts" in stages:
        parts(args.size)
    if "tokens" in stages:
        tokens(args.size)
    print("ok")


