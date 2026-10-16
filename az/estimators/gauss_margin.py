"""Gaussian-margin estimator: exact quadrature over (T, M - S, S - T), uniform families, a Gaussian margin over the lower inputs.

Input space factors as: the family (p, q, r), uniform over 720; the third-largest value T and the two top gaps, with the exact
order-statistic density 720 phi(T + g1 + g2) phi(T + g2) phi(T) Phi(T)^7; and the seven lower inputs, i.i.d. N(0, 1) truncated
above at T, one per free position. The first two are integrated by quadrature on a (T, g1, g2) grid with exact bin masses.
Over the lower inputs the margin l_q - max other is taken as Gaussian (research/angles/margin-gaussian.md), with mean and sd
from an 8-run Hadamard design at the truncated mean +- sd. Accuracy = 1 - sum of mass x mean over families of Phi(-mu / sd).
Budget picks the grid from LADDER; ops count the forward passes plus one Phi per cell and family.
"""
from functools import cache

import numpy as np
import torch as th
from scipy.linalg import hadamard
from scipy.stats import norm

from az.model import N_IN, SAMPLE_OPS, logits
from az.ops import FN

FAMS = [(p, q, r) for p in range(10) for q in range(10) for r in range(10) if len({p, q, r}) == 3]
FREE = np.array([[t for t in range(10) if t not in f] for f in FAMS])
Q = np.array([q for _, q, _ in FAMS])
DESIGN = hadamard(8)[:, 1:].astype(float)  # 8 runs x 7 factors, +-1
GAP_EDGES = {
    6: [0, 0.02, 0.05, 0.1, 0.2, 0.45, np.inf],
    8: [0, 0.015, 0.03, 0.06, 0.11, 0.2, 0.4, 0.8, np.inf],
    10: [0, 0.01, 0.02, 0.04, 0.07, 0.12, 0.2, 0.35, 0.6, 1.0, np.inf],
    12: [0, 0.007, 0.015, 0.03, 0.05, 0.08, 0.12, 0.18, 0.27, 0.4, 0.6, 1.0, np.inf],
}
TAIL = [0.0, 0.005, 0.015, 0.03, 0.06]  # quantiles of T bounding the low-tail bins, where accuracy falls steeply
LADDER = [(5, 6), (7, 8), (9, 10), (12, 12)]  # (T bins, gap bins per axis), by rising cost
DEV = "cuda" if th.cuda.is_available() else "cpu"


def t_edges(n_t: int) -> np.ndarray:
    """Edges of the T bins: the low-tail quantiles in TAIL, then equal mass."""
    t = np.arange(-3.0, 3.5, 0.01)
    f_t = 360 * norm.pdf(t) * norm.cdf(t) ** 7 * (1 - norm.cdf(t)) ** 2  # density of the 3rd largest of 10
    cdf_t = np.cumsum(f_t) * 0.01
    cdf_t /= cdf_t[-1]
    qs = np.concatenate([TAIL, TAIL[-1] + (1 - TAIL[-1]) * np.arange(1, n_t - len(TAIL) + 2) / (n_t - len(TAIL) + 1)])
    e = np.interp(qs, cdf_t, t)
    e[0], e[-1] = -np.inf, np.inf
    return e


@cache
def quadrature(n_t: int, n_g: int):
    """Cells of the (T, g1, g2) grid: masses (exact up to the lattice) and mass-weighted node values."""
    t = np.arange(-3.0, 3.5, 0.01)
    g = np.arange(0.0025, 3.0, 0.005)
    ge = np.array(GAP_EDGES[n_g])
    bt = np.clip(np.searchsorted(t_edges(n_t), t, side="right") - 1, 0, n_t - 1)
    bg = np.clip(np.searchsorted(ge, g, side="right") - 1, 0, n_g - 1)
    mass = np.zeros((n_t, n_g, n_g))
    mt = np.zeros_like(mass)
    m1 = np.zeros_like(mass)
    m2 = np.zeros_like(mass)
    G1, G2 = np.meshgrid(g, g, indexing="ij")
    B = (bg[:, None] * n_g + bg[None, :]).ravel()
    for i, ti in enumerate(t):
        dens = (2 * norm.pdf(ti) * norm.cdf(ti) ** 7 * norm.pdf(ti + G1 + G2) * norm.pdf(ti + G2)).ravel() * 360 * 0.01 * 0.005 ** 2
        acc = np.bincount(B, dens, minlength=n_g * n_g).reshape(n_g, n_g)
        mass[bt[i]] += acc
        mt[bt[i]] += acc * ti
        m1[bt[i]] += np.bincount(B, dens * G1.ravel(), minlength=n_g * n_g).reshape(n_g, n_g)
        m2[bt[i]] += np.bincount(B, dens * G2.ravel(), minlength=n_g * n_g).reshape(n_g, n_g)
    total = mass.sum()
    nodes = np.stack([mt / mass, m1 / mass, m2 / mass], -1).reshape(-1, 3)
    return (mass / total).reshape(-1), nodes


def inputs_for(nodes: np.ndarray) -> np.ndarray:
    """(cells, 720, 8, 10): the design inputs for every cell and family."""
    X = np.zeros((len(nodes), len(FAMS), len(DESIGN), N_IN))
    for c, (t, g1, g2) in enumerate(nodes):
        a = norm.pdf(t) / norm.cdf(t)
        mu, sd = -a, np.sqrt(max(1 - t * a - a * a, 1e-12))
        low = mu + sd * DESIGN  # (8, 7)
        for k, (p, q, r) in enumerate(FAMS):
            X[c, k, :, FREE[k]] = low.T
            X[c, k, :, r], X[c, k, :, q], X[c, k, :, p] = t, t + g2, t + g2 + g1
    return X


@cache
def design_inputs(n_t: int, n_g: int) -> th.Tensor:
    return th.tensor(inputs_for(quadrature(n_t, n_g)[1]).reshape(-1, N_IN), dtype=th.float64, device=DEV)


def moments(w, level):
    """Design mean and sd of the margin, (cells, families), at a LADDER level."""
    mass, nodes = quadrature(*level)
    X = design_inputs(*level)
    qt = th.tensor(Q, device=DEV).repeat(len(nodes)).repeat_interleave(len(DESIGN))
    m = []
    with th.no_grad():
        for c in range(0, len(X), 2**18):
            L = logits([w], X[c : c + 2**18][None])[0]
            other = L.clone()
            other[th.arange(len(L), device=DEV), qt[c : c + 2**18]] = -1e9
            m.append(L[th.arange(len(L), device=DEV), qt[c : c + 2**18]] - other.max(1).values)
    m = th.cat(m).reshape(len(nodes), len(FAMS), len(DESIGN))
    return m.mean(2), m.std(2).clamp(min=1e-9)


def estimate(w, budget):
    level = LADDER[0]
    for n_t, n_g in LADDER:
        if n_t * n_g * n_g * len(FAMS) * len(DESIGN) * SAMPLE_OPS <= budget:
            level = (n_t, n_g)
    mass, _ = quadrature(*level)
    mu, sd = moments(w, level)
    p_wrong = norm.cdf(-(mu / sd).cpu().numpy())  # (cells, families)
    acc = 1 - float((mass[:, None] * p_wrong).sum() / len(FAMS))
    return acc, len(mass) * len(FAMS) * (len(DESIGN) * SAMPLE_OPS + FN)
