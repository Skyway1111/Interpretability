# Exact lines on the rare levels

> Integrate S exactly over (T, M) at each draw, so the tie wedges are exact: 2.8–17.5× per line at c = 2–8, against 4–7 passes.
> It pays only on s2, where the tail is the top-two tie and an S-line gains 56–208× at c ≥ 4. Inside a mode proposal it could take the thin direction off s2's top-tie component.

**Status:** parked

## Idea
Route 4 of the rare-event brief. Along the line where only S moves between T and M the label stays put, the model is piecewise linear, and the event at level c is the part of the two tie wedges where the margin clears c |x|. Per piece the margin is affine in S and |x| is √(S² + R²), so the event is an interval per piece and P(event | the rest) is exact. `az/estimators/sline.py` does the tracking for c = 0 at four to seven passes per line.

## Measured
Raw output: [tail_lines](../../results/experiments/tail_lines.txt), part 1: P(event | the rest) by 256-point quadrature of S's law on 2^16 nominal rests, held-out copy /0 of each base.

| Base | c = 2 | c = 4 | c = 6 | c = 8 | Lines with an event at c = 2 |
|---|---|---|---|---|---|
| example, s0, s1, s3, s4 | 2.8–6.1 | 4.7–8.1 | 3.1–12.2 | 3.3–17.5 | 6–18% |
| s2 | 6.3 | 56.2 | 107 | 208 | 26% |

The gain is sampling's relative variance per sample over the conditional's. It stays small where the tail is not a tie of S with a neighbour: most lines hold no event, and whether one does is set by the other inputs, through the margin at the tie.

## Where it could pay
On s2 the top-two tie holds 92% of the tail at c ≥ 4, and a line across it removes the slab's 0.001-wide direction. As a conditional estimator inside the top-tie component of [mode-mixture](mode-mixture.md), its 56–208× at four to seven passes per line nets 8–50× there. Elsewhere it costs more than it removes.
