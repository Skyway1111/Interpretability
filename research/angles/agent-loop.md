# Agent loop: Cammarata's method, ARC's scoring

> Agents write structural claims about neurons as estimator code; `az.bench` keeps whatever lowers mse/samp.
> Cammarata's "normal science" with ARC's scoring: explanations that can lose. This is the most direct answer to the tweet. It needs the multi-agent workflow tool, which the user must opt into.

**Status:** proposed

## Loop
1. An agent reads [research/README.md](../README.md), picks an open question (for example in [circuit.md](../findings/circuit.md)), and states a falsifiable structural claim.
2. It turns the claim into an experiment (`experiments/`, output in `results/experiments/`) and, if the claim survives, into an estimator change.
3. `python -m az.bench` judges the change. Findings and angle files record the outcome, and `python -m az.check --fix` reindexes.

## Success criterion
Any estimator with mse/samp < 1 at some budget on the σ = 0.002 suite; then extend the range of budgets.
