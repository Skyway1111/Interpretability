"""Gate: doc structure, then estimator math against brute force. python -m az.check [--fix]"""
import sys

import numpy as np
from scipy.stats import multivariate_normal

from az import docs, gauss


def close(name, got, want, tol):
    err = float(np.max(np.abs(np.asarray(got) - np.asarray(want))))
    print(f"{'ok ' if err <= tol else 'FAIL'} {name}: max err {err:.2e} (tol {tol:.0e})")
    return err <= tol


def main():
    errs = docs.lint(fix="--fix" in sys.argv)
    for e in errs:
        print("FAIL", e)
    print(f"{'ok ' if not errs else 'FAIL'} docs: {len(errs)} problems")
    rng = np.random.default_rng(0)
    ok = not errs
    h, k = rng.normal(size=200) * 1.5, rng.normal(size=200) * 1.5
    r = np.concatenate([rng.uniform(-0.999, 0.999, 190), [0.95, -0.95, 0.99, -0.99, 0.9999, -0.9999, 0.5, 0, 0.93, -0.93]])
    want = [multivariate_normal(cov=[[1, ri], [ri, 1]]).cdf([-hi, -ki]) for hi, ki, ri in zip(h, k, r)]
    ok &= close("bvnu vs scipy", gauss.bvnu(h, k, r), want, 1e-6)

    d, n = 5, 2_000_000
    A = rng.normal(size=(d, d))
    S, mu = A @ A.T, rng.normal(size=d)
    z = rng.multivariate_normal(mu, S, size=n)
    m, C, _ = gauss.relu_moments(mu, S)
    rz = np.maximum(z, 0)
    ok &= close("relu mean vs MC", m, rz.mean(0), 0.01 * np.sqrt(S.diagonal().max()))
    ok &= close("relu cov vs MC", C, np.cov(rz.T), 0.02 * S.diagonal().max())

    a = rng.normal(size=d)
    m0, mu2, S2 = gauss.truncate(1.0, mu, S, a)
    sel = z @ a > 0
    ok &= close("truncate mass", m0, sel.mean(), 2e-3)
    ok &= close("truncate mean", mu2, z[sel].mean(0), 0.01 * np.sqrt(S.diagonal().max()))
    ok &= close("truncate cov", S2, np.cov(z[sel].T), 0.02 * S.diagonal().max())
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
