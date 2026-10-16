# Route mixture: Gaussians over fixed activation sequences in input space

> Label splits alone give 3^10 components; with ReLU splits the mixture passes 2×10^5 components by step 3.
> Each component holds an exact linear map (a "route") and a Gaussian over the inputs that take it. It is exact within a route, with no merging possible across routes.

**Status:** dead

## Idea
Split a component whenever a ReLU's sign is uncertain beyond eps, or a label event (new max or new 2nd max) is possible, and keep h = A x exact per component. Accuracy is the mass-weighted sum of each route's P(correct). This is Cammarata's "routes" in ARC's currency.

## Why it died
Component counts per step for eps = 0.1, 0.03 and 0.01 are in [route_mixture_proto](../../results/experiments/route_mixture_proto.txt). Components can't merge, because routes carry different linear maps.

## What would revive it
Merging that is exact or justified, e.g. merging routes whose future behavior agrees on what the readout sees. Untested.
