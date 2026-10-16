# Order structure versus magnitudes, exactly

> At typical magnitudes the example model is exactly right on 3,627,397 of 3,628,800 orderings; nearly all its error comes from magnitudes.
> Its 1,403 order-level errors all have the 2nd max first and the max last. Gaussian accuracy is the average over magnitude sets y of acc(y), the exact accuracy over all orderings of y: median 0.997, with a heavy tail at near-ties and ≤ 1 positive.

## Method
i.i.d. inputs = sorted magnitudes y × a uniformly random ordering. acc(y) enumerates all 10! orderings exactly; the smallest top-2 logit gap (≥ 1e-7, logits O(100)) certifies float64 rounding cannot flip a decision. Raw output: [permutation_exact](../../results/experiments/permutation_exact.txt).

## Evidence
| Fact | Number |
|---|---|
| E[sorted N(0,1)^10], the "mean" magnitude set | 1.539, 1.001, 0.656, 0.376, 0.123, then mirrored |
| acc(mean) for example, s0, s1, s2, s3, s4 | 0.9996, 0.9922, 0.9592, 0.9987, 0.9990, 0.9793 |
| Example at the mean set: wrong orderings; all have | 1,403 of 3,628,800; 2nd max at position 0, max at position 9, prediction = 3rd largest |
| acc(mean + 1), mostly positive inputs: example, s0 | 0.9961, 0.9895 |
| acc(mean − 1), mostly negative inputs: example, s0, s2, s3 | 0.900, 0.804, 0.670, 0.658 |
| acc(mean with S−T shrunk to 0.05): example, s0 | 0.944, 0.855 |
| acc(y) over 400 random magnitude sets, example: mean, median, share < 0.9 | 0.948 ± 0.007 (truth 0.953), 0.997, 11% |
| Same, s0 | 0.914 ± 0.007 (truth 0.910), 0.979, 23% |
| Example, mean acc(y) when S−T < 0.1 (22% of sets) / otherwise / ≤ 1 positive (3%) | 0.867 / 0.971 / 0.27 |

## Meaning for the challenge
The order logic is essentially solved, and solved exactly: the model's ordering behavior at typical magnitudes is a finite, enumerable fact. The hard part is acc(y) as a function of magnitudes. An estimator that integrates orderings combinatorially and magnitudes by quadrature would need acc(y) cheaply: [order-exact-magnitude-quadrature](../angles/order-exact-magnitude-quadrature.md).

Across training, the same method splits each checkpoint's error into order-level and magnitude-level parts: [training.md](training.md).
