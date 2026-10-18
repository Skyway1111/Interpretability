"""Bonsai's ternary linears on int8 tensor cores, at llama.cpp's precision: activations rotated and rounded to int8 per
128 values, weights their exact ternary codes, each 128-group's scales applied in the GEMM's K loop.

A folded linear computes W_f (H (s * x)) (llm/qwen35.py): quant rotates x by the 512-block Hadamard, as H32 (x) H16
in two small float32 dots, and rounds each 128 values to int8 against their absolute maximum, x ~ s q; gemm sums
q W_f's codes in int32 and scales every 128-group's sum by both sides' scales. W_f's scales come in equal pairs of
64-blocks (all 151 of the 2B's Q2_0 tensors), so a group of 128 is exact. llama.cpp rounds activations the same way
per 32 values; against its table the margins spread 1.6 times wider than float16's (benchmarks.md, Exact tables). The
GEMM's name starts with "cutlass": ptxas schedules such kernels differently, here about 1.2x faster, bitwise equal.
"""
import math

import torch as th
import triton
import triton.language as tl
from triton.language.extra import libdevice

from llm.qwen35 import hadamard


@triton.jit
def _quant(X, S, H16, H32, Q, SQ, M, K, BM: tl.constexpr):
    """Rows pid_m * BM.. of x times signs s, one 512-block j: rotated, then int8 per 128 with a float32 scale."""
    pm, j = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rk = j * 512 + tl.arange(0, 512)
    x = tl.load(X + rm[:, None] * K + rk[None, :], mask=rm[:, None] < M, other=0.0) * tl.load(S + rk)[None, :]
    h16 = tl.load(H16 + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :])
    h32 = tl.load(H32 + tl.arange(0, 32)[:, None] * 32 + tl.arange(0, 32)[None, :])
    # x[16 a + b]: contract b with H16, then a with H32 per row as a batched dot (Sylvester's H512 = H32 (x) H16,
    # both symmetric); a reshape after tl.permute scrambles elements here, so none is used
    y = tl.reshape(tl.dot(tl.reshape(x, (BM * 32, 16)), h16, input_precision="ieee"), (BM, 32, 16))
    y = tl.dot(tl.broadcast_to(h32[None, :, :], (BM, 32, 32)), y, input_precision="ieee")
    y = tl.reshape(y, (BM, 4, 128)) * (1.0 / 22.627416997969522)
    s = tl.maximum(tl.max(tl.abs(y), 2), 1e-30) / 127.0
    q = libdevice.rint(y / s[:, :, None])
    q = tl.reshape(tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8), (BM, 512))
    tl.store(Q + rm[:, None] * K + rk[None, :], q, mask=rm[:, None] < M)
    g = j * 4 + tl.arange(0, 4)
    tl.store(SQ + rm[:, None] * (K // 128) + g[None, :], s, mask=rm[:, None] < M)


@triton.jit
def cutlass_int8_gemm(A, SA, W, SW, Y, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
    """Y (M, N) float32 = sum over 128-groups g of SA[:, g] SW[:, g] (A_g W_g^T), A and W int8, row-major."""
    pid = tl.program_id(0)
    nm, nn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    first = pid // (GM * nn) * GM
    gm = min(nm - first, GM)
    pm = first + (pid % (GM * nn)) % gm
    pn = (pid % (GM * nn)) // gm
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    G = K // 128
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(A + rm[:, None] * K + k + rk[None, :], mask=rm[:, None] < M, other=0)
        w = tl.load(W + rn[None, :] * K + k + rk[:, None], mask=rn[None, :] < N, other=0)
        d = tl.dot(a, w, out_dtype=tl.int32).to(tl.float32)
        sa = tl.load(SA + rm * G + k // 128, mask=rm < M, other=0.0)
        sw = tl.load(SW + rn * G + k // 128, mask=rn < N, other=0.0)
        acc += d * sa[:, None] * sw[None, :]
    tl.store(Y + rm[:, None] * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


class Int8:
    """Rotation, rounding and GEMM for one Qwen35 model's folded linears."""

    def __init__(self, model):
        self.m, dev = model, model.device
        self.h16, self.h32 = (hadamard(n, dev) * math.sqrt(n) for n in (16, 32))  # +-1, normalized in the kernel
        assert model.bs == 512, "the rotation kernel is the 512-block Hadamard"

    def weight(self, *names: str) -> tuple[th.Tensor, th.Tensor]:
        """Merged folded weights as int8 codes (N, K) and float32 scales per 128 (N, K / 128)."""
        out = []
        for n in names:
            d, qs = self.m.w[n]  # Q2_0: scales per 64, codes
            N, K = self.m.shapes[n]
            q = th.stack([qs & 3, qs >> 2 & 3, qs >> 4 & 3, qs >> 6], -1).reshape(N, K).to(th.int8) - 1
            out.append((q, d.reshape(N, K // 64)[:, ::2].float().contiguous()))
        return th.cat([q for q, _ in out]).contiguous(), th.cat([s for _, s in out]).contiguous()

    def quant(self, name: str, x: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        """The folded weight `name`'s input x (M, K): rotated and rounded, (codes (M, K) int8, scales (M, K / 128))."""
        if self.m.grouped and name.endswith("ssm_out.weight"):
            x = self.m._to_grouped(x)
        x = x.reshape(-1, x.shape[-1]).contiguous()
        M, K = x.shape
        q = th.empty(M, K, dtype=th.int8, device=x.device)
        sq = th.empty(M, K // 128, device=x.device)
        BM = 16
        _quant[(triton.cdiv(M, BM), K // 512)](x, self.m.signs[K], self.h16, self.h32, q, sq, M, K, BM=BM, num_warps=4)
        return q, sq

    @staticmethod
    def gemm(q: th.Tensor, sq: th.Tensor, w: th.Tensor, sw: th.Tensor) -> th.Tensor:
        """(M, N) float32 from quant's output and weight's."""
        M, K = q.shape
        N = w.shape[0]
        y = th.empty(M, N, device=q.device)
        BM, BN, warps = (128, 128, 8) if K > 2048 else (64, 128, 4)  # a tile sweep's best at the 2B's shapes
        cutlass_int8_gemm[(triton.cdiv(M, BM) * triton.cdiv(N, BN),)](q, sq, w, sw, y, M, N, K, BM=BM, BN=BN, BK=128, GM=8,
                                                                      num_warps=warps, num_stages=3)
        return y

    def lin(self, name: str, x: th.Tensor, w: tuple[th.Tensor, th.Tensor]) -> th.Tensor:
        """x (..., K) through the folded weight `name` (whose rotation applies) stored as w = weight(...)."""
        return self.gemm(*self.quant(name, x), *w).reshape(*x.shape[:-1], w[0].shape[0])
