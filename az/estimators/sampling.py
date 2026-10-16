"""Baseline: Monte Carlo with budget // SAMPLE_OPS Gaussian inputs. Checks the analytic sampling curve."""
import numpy as np
import torch as th

from az.model import N_IN, SAMPLE_OPS, correct

_rng = np.random.default_rng(0)


def estimate(w, budget):
    k = max(int(budget // SAMPLE_OPS), 1)
    x = th.as_tensor(_rng.standard_normal((1, k, N_IN)))
    return correct([w], x).double().mean().item(), k * SAMPLE_OPS
