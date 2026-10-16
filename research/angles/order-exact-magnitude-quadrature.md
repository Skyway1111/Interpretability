# Order-exact, magnitude-quadrature

> Accuracy = E over magnitude sets y of acc(y): orderings combinatorially, magnitudes by quadrature; acc(y) ≈ 1 off near-ties.
> Exact enumeration of acc(y) costs 3.6M forward passes, about 10^10 ops, far beyond sampling. The angle needs acc(y) from structure: which orderings fail, as a function of a few gaps.

**Status:** proposed

## Why it could work
- At typical magnitudes the example's failures are one combinatorial family (2nd max first, max last), 1,403 of 10! orderings ([orderings.md](../findings/orderings.md)).
- acc(y) is near 1 for most y (median 0.997) and falls where S−T is small or few inputs are positive. If acc(y) depends mainly on a few gaps (S−T, M−S, sign count), the magnitude integral is low-dimensional and smooth, which deterministic quadrature handles far better than sampling.

## First experiments
1. For a grid of (S−T, M−S) at fixed remaining magnitudes, compute acc(y) exactly. Is it a smooth function of the two gaps, and how much does it move when the other 7 magnitudes change?
2. At a near-tie y, characterize the failing orderings: are they a few position families, as at the mean set?

## Risk
[errors.md](../findings/errors.md) found that gaps × positions × signs explain only about half of the per-input error variance. acc(y) averages orderings out, which may be smoother, or may not be.
