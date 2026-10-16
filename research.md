# Research: what is known about M_{16,10}

The challenge, prior work, and measured structure. Reproduce any row with the script named; scripts live in `scratch/`.

## The challenge
- ARC, Jan 2026 ([AlgZoo post](https://www.alignment.org/blog/algzoo-uninterpreted-models-with-fewer-than-1-500-parameters/)): mechanistically estimate M_{16,10}'s accuracy, matching sampling's MSE at equal compute, averaged over noisy weights. Hilton wrote in Aug 2026 that nobody was much closer. The tweet is dated 15 Oct 2026, the day Cammarata's "Neural Networks Are Already Clean" came out.
- ARC's M_{4,3} estimators reached 3% and 5% RMSE, against sampling's 0.8% at equal ops (Hilton's notes, `_ext/notes/`).
- Prior partial understanding: neurons 2 and 4 track the running max (ARC); neurons 1, 6, 7 are leave-one-out-max comparators (ARC); neurons 1, 6, 7 and 8 fit a_n(δ)M + b_n(δ)S⁺ with R² 0.99, empirically (Goldowsky-Dill); the activation sequence is canonical after two impulses, and the readout is a "phase wheel" (Keane, `_ext/gist/`).

## Measured structure (example model unless noted)
| Fact | Number | Script |
|---|---|---|
| Accuracy, N(0,1) inputs | 0.9533 | explore1 |
| Errors predicting the 3rd-largest / the largest / other | 64% / 20% / 16% | explore1 |
| Accuracy when ≤1 input is positive (1.1% of mass) | 0.13 to 0.23 | explore1 |
| Error rate near a tie (S−T or M−S < 0.1, 34% of mass) / elsewhere | 11.9% / 0.9% | explore10 |
| Same, σ=0.002 noisy copies | 16–27% / 2–6% | explore10 |
| Distinct 160-bit activation patterns in 2^20 inputs; mass of the top 10^4 | 555k; 29% | explore1 |
| Mask bits fixed by the record (event) history; accuracy with those canonical masks | 93.6%; 0.922 | explore3 |
| Distinct patterns per 10k inputs with the full permutation fixed | 700–3500 | explore7 |
| Logits as one linear map within a fixed permutation: R²; accuracy bias | 0.95; +2% | explore8 |
| Margin l_q−l_r: contribution sd by rank 1…6 | 50, 77, 56, 13, 3.5, 1.4 | explore6 |
| Margin-coefficient variance explained by top-4 positions | ≤26% | explore11 |
| Keep top-k ranks, zero the rest: per-input agreement with the full model's correctness, k = 3, 8 | 96.5%, 98.6% | explore9 |
| Logits linear in raw x given (p,q): R²; surrogate accuracy | 0.77; 0.984 | explore12 |
| Accuracy under σ noise (mean ± sd): 0.001, 0.002, 0.005, 0.01 | 0.944±.006, 0.920±.025, 0.800±.078, 0.63±.08 | explore4, explore5 |
| Noise on Wh alone vs Wi or Wo alone, σ=0.003 | 0.882 vs 0.953 | explore5 |
| Base accuracies example, s0…s4 | 0.953, 0.910, 0.880, 0.948, 0.932, 0.890 | explore4 |
| Error variance explained by binned (S−T, M−S gaps) × (p,q,r) × sign count, clean / noisy | 0.47–0.53 / 0.63–0.68 | errset |

## Circuit (example model, canonical form: neurons with \|W_hi\| > 0.5 rescaled to ±1)
- **Core** {2, 4, 7, 6, 1, 8}: n2 holds the running max, n4 its increment (input +1), n7, n6, n1, n8 are comparators (input −1). In canonical units the core's rows take ≤ 0.23 from other neurons. The comparators' readout rows are phase-shifted sinusoids over position (n7: −37, 6, 62, 96, 77, 12, −38, −71, −66, −50), which is Keane's phase wheel. n4 votes −51 against position 9. `scratch/canon.py`
- **Satellites** (the other 10): driven by the core with weights 2–66, readout weights 1–7, activations O(10–30).
- **Wired loosely, coupled tightly:** zeroing the satellites' readout gives 11% accuracy; zeroing their ≤ 0.23 feedback into the core gives 51%. `scratch/core.py`
- **W_hh eigenvalues** \|λ\|: 1.27, 1.17, 1.12 (complex pair, angle ±67°), 0.90 (±97°), …: expanding and rotating modes.

## What the measurements rule out
- **Region enumeration**: linear regions are far too many and too evenly weighted. A Gaussian mixture over routes (fixed activation sequences) in input space passes 2×10^5 components by mid-sequence even when it splits only uncertain ReLUs: the label splits alone give 3^10. `scratch/pladf_proto.py`
- **Gaussian state projections** (`adf`, ARC's covariance propagation keyed on label state): estimates 0.17–0.46 against 0.88–0.95. Smearing exact zeros and exact linear relations compounds over 10 steps. `scratch/adf_diag.py`
- **A low-dimensional error set**: even 141k bins of gaps × top-3 positions × signs explain only about half of the error variance.
- **Low-dimensional surrogates** (event-canonical masks, order statistics per configuration, top-k truncation, positional linear maps): each leaves a 2–5% bias, concentrated exactly where the errors live. Sampling reaches 0.58% at 10^7 ops.
- **Approximating W_hh**: the noisy suite moves on 0.002 changes to W_hh.
