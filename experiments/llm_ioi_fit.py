"""How well does each model class fit IOI's margins on GPT-2 from random observations, and where does the low-rank fit
leave room? The low-rank fit at pair rank 1 and 4 against an embedding MLP over the slot values (16 dimensions a slot,
two hidden layers of 128), on the same random observations plus the designed probes: correlation with the margin over
all 86 million prompts, and the share of real failures among the top-K predicted, K the count at each level.

python -m experiments.llm_ioi_fit > results/experiments/llm_ioi_fit.txt

Finding: research/findings/llm-baselines.md
"""
import torch as th

from llm.adaptive import LowRank, probes
from llm.baselines import Radix
from llm.gpt2 import DEV, Tokenizer
from llm.ioi_table import PATH, Grid, skip_mask

grid = Grid(Tokenizer())
beh, radix = grid.beh, Radix(grid.beh)
skip = skip_mask(beh).to(DEV)
table = th.load(PATH)[2].to(DEV).masked_fill_(skip, th.nan)
ok = ~skip
warm = th.tensor([radix.index(c.slots) for c in probes(beh)], device=DEV)
K = {c: int((table >= c).sum()) for c in (2.0, 3.0, 4.0)}
sizes, strides = radix.sizes[0], radix.strides[0].to(DEV)


def digits(idx):
    return (idx[:, None] // strides) % th.tensor(sizes, device=DEV)


class MLP(th.nn.Module):
    def __init__(self, d=16, h=128):
        super().__init__()
        self.emb = th.nn.ModuleList(th.nn.Embedding(n, d) for n in sizes)
        self.net = th.nn.Sequential(th.nn.Linear(d * len(sizes), h), th.nn.SiLU(), th.nn.Linear(h, h), th.nn.SiLU(), th.nn.Linear(h, 1))

    def forward(self, J):
        return self.net(th.cat([e(J[:, k]) for k, e in enumerate(self.emb)], 1))[:, 0]


def mlp_predict(obs, y, wd, steps=3000):
    th.manual_seed(0)
    m = MLP().to(DEV)
    opt = th.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=wd)
    J = digits(obs)
    with th.enable_grad():
        for _ in range(steps):
            loss = (m(J) - y).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return th.cat([m(digits(th.arange(s, min(s + (1 << 22), radix.N), device=DEV))) for s in range(0, radix.N, 1 << 22)])


def report(label, pred):
    y, pr = table[ok], pred[ok]
    corr = th.corrcoef(th.stack([y, pr]))[0, 1].item()
    prec = [(y[pr.topk(k).indices] >= c).double().mean().item() for c, k in K.items()]
    print(f"  {label}: corr {corr:.3f}, rmse {(y - pr).pow(2).mean().sqrt():.3f}; failures among the top K at c = 2, 3, 4 "
          f"(K = {', '.join(f'{k:,}' for k in K.values())}): " + ", ".join(f"{p:.3f}" for p in prec), flush=True)


g = th.Generator(DEV).manual_seed(0)
for n in (8192, 32768):
    keys = th.rand(radix.N, generator=g, device=DEV).masked_fill_(skip, -1)
    obs = th.cat([warm, keys.topk(n).indices])
    print(f"{n:,} random observations and {len(warm)} probes")
    for R in (1, 4):
        lr = LowRank(beh, pairs=True, pair_rank=R)
        lr.fit(*lr.encode(obs), table[obs].cpu(), gen=th.Generator().manual_seed(0))
        report(f"low-rank, pair rank {R}", lr.predict_all(DEV))
    for wd in (1e-3, 1e-1):
        with th.no_grad():
            report(f"embedding MLP, weight decay {wd:g}", mlp_predict(obs, table[obs], wd))
