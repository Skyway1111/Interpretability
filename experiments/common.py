"""Shared setup for experiments: Gaussian inputs on the GPU and their rank structure."""
import torch as th

th.set_grad_enabled(False)
DEV = "cuda" if th.cuda.is_available() else "cpu"


def inputs(n: int, seed: int) -> th.Tensor:
    g = th.Generator(device=DEV).manual_seed(seed)
    return th.randn(n, 10, generator=g, device=DEV, dtype=th.float64)


def ranks(x: th.Tensor):
    """Positions ordered by value, largest first (N, 10), and the sorted values."""
    srt = x.argsort(-1, descending=True)
    return srt, x.gather(1, srt)


def group_mean(v: th.Tensor, key: th.Tensor, n: int) -> th.Tensor:
    """Mean of v (N, ...) within each key in range(n), broadcast back to (N, ...)."""
    cnt = th.zeros(n, device=v.device, dtype=v.dtype).index_add_(0, key, th.ones(len(v), device=v.device, dtype=v.dtype))
    s = th.zeros((n,) + v.shape[1:], device=v.device, dtype=v.dtype).index_add_(0, key, v)
    return (s / cnt.clamp(min=1).view(-1, *[1] * (v.dim() - 1)))[key]
