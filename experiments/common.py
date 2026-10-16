"""Shared setup for experiments: Gaussian inputs on the GPU and their rank structure."""
import torch as th

from az.model import trace

th.set_grad_enabled(False)
DEV = "cuda" if th.cuda.is_available() else "cpu"


def inputs(n: int, seed: int) -> th.Tensor:
    g = th.Generator(device=DEV).manual_seed(seed)
    return th.randn(n, 10, generator=g, device=DEV, dtype=th.float64)


def ranks(x: th.Tensor):
    """Positions ordered by value, largest first (N, 10), and the sorted values."""
    srt = x.argsort(-1, descending=True)
    return srt, x.gather(1, srt)


ROLES = ("max lagged", "max", "new-record", "max-last", "max\\x[-2]-last", "max\\x[-3]-last", "2nd max", "2nd max-last", "last+", "last-")


def role_r2(w, x: th.Tensor, first: int = 3, decode: bool = False) -> th.Tensor:
    """R² (16 neurons, len(ROLES)) of each neuron's activity fit by one scaled candidate quantity, pooled over steps.
    With decode=True instead: R² (len(ROLES),) of each quantity read linearly from all 16 neurons (distributed codes).

    After reading x_0..x_k: max = max(0, x_0..x_k), lagged = the same without x_k, max\\x[-j] drops x_{k-j+1},
    2nd max = max(0, second largest), last = x_k. Steps k >= first.
    """
    h = th.relu(trace(w, x)[1])
    zero = th.zeros(len(x), 1, dtype=x.dtype, device=x.device)
    feats = []
    for k in range(first, 10):
        seen = th.cat([zero, x[:, : k + 1]], 1)
        top2 = seen.topk(2, dim=1).values
        last = x[:, k]
        mx = top2[:, 0]
        loo = [th.cat([seen[:, : k + 1 - j], seen[:, k + 2 - j :]], 1).max(1).values for j in range(3)]
        feats.append(th.stack([loo[0], mx, mx - loo[0], mx - last, loo[1] - last, loo[2] - last,
                               top2[:, 1].clamp(min=0), th.relu(top2[:, 1] - last), th.relu(last), th.relu(-last)], 1))
    F = th.stack(feats, 1).reshape(-1, len(ROLES))
    H = h[:, first:].reshape(-1, 16)
    if decode:
        fit = H @ th.linalg.lstsq(H, F).solution
        return 1 - ((F - fit) ** 2).sum(0) / ((F - F.mean(0)) ** 2).sum(0)
    coef = (H.T @ F) / (F * F).sum(0)
    resid = (H * H).sum(0)[:, None] - coef * coef * (F * F).sum(0)
    den = ((H - H.mean(0)) ** 2).sum(0)[:, None]
    return th.where(den > 1e-9 * len(H), 1 - resid / den.clamp(min=1e-300), th.zeros_like(resid))


def group_mean(v: th.Tensor, key: th.Tensor, n: int) -> th.Tensor:
    """Mean of v (N, ...) within each key in range(n), broadcast back to (N, ...)."""
    cnt = th.zeros(n, device=v.device, dtype=v.dtype).index_add_(0, key, th.ones(len(v), device=v.device, dtype=v.dtype))
    s = th.zeros((n,) + v.shape[1:], device=v.device, dtype=v.dtype).index_add_(0, key, v)
    return (s / cnt.clamp(min=1).view(-1, *[1] * (v.dim() - 1)))[key]
