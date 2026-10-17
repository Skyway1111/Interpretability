"""The cascade: a forward pass decomposed into a linear part and rounds of layers retuning layers.

Round 0 runs the input on a reference run's states, so the model is linear in the input. Round k gives each layer the
states its own input in round k - 1 would produce, so a change propagates one layer per round, and the true pass is
reached in at most L + 1 rounds: it is the unique fixed point. Depth is counted in layers, and a unit in layer l has
its exact input from round l and its exact states from round l + 1.

Whether a unit "settled" is judged by its direct effect on the logit direction of interest, not by its state: with
continuous nonlinearities every state downstream of a changed token moves a little, and what matters is when a head's
or an MLP unit's contribution to the answer stops changing. All rounds' effects are read through the final round's
LayerNorm scale, so a unit's settle round reflects its own output, not the shared scale's convergence. A unit settled
at round 0 was already right under the reference's states; one settled at its layer's bound l + 1 needed the last
upstream change; one settled earlier was determined before its inputs were exact.
"""
import torch as th

TOL_FIXED = 1e-4


def states_gap(a: list[dict], b: list[dict]) -> th.Tensor:
    """Per prompt (B,), the largest absolute difference between two rounds' states."""
    g = th.zeros(a[0]["ln1"].shape[0], device=a[0]["ln1"].device)
    for x, y in zip(a, b):
        for k in x:
            g = th.maximum(g, (x[k] - y[k]).abs().flatten(1).amax(1))
    return g


def cascade(model, tokens: th.Tensor, ref: list[dict], u: th.Tensor, max_rounds: int = 16):
    """Run the rounds to the fixed point. Returns per round the logits and the direct effects of heads (B, L, H) and
    MLP units (B, L, 3072) on u through the final round's LayerNorm scale, and per prompt the first round whose own
    states matched the ones it used."""
    T = tokens.shape[1]
    mask = th.triu(th.ones(T, T, dtype=th.bool, device=tokens.device), 1)
    logits, used, inputs, parts = model.forward(tokens, states=ref)
    out = [(logits, parts)]
    settled = th.full((len(tokens),), -1, dtype=th.long, device=tokens.device)
    states = model.states_from(inputs, mask)  # round 1 reads the reference-state pass's layer inputs
    for k in range(1, max_rounds + 1):
        logits, used, inputs, parts = model.forward(tokens, states=states)
        out.append((logits, parts))
        fresh = model.states_from(inputs, mask)
        done = states_gap(fresh, used) < TOL_FIXED
        settled = th.where((settled < 0) & done, th.full_like(settled, k), settled)
        if done.all():
            break
        states = fresh
    else:
        raise RuntimeError(f"no fixed point within {max_rounds} rounds")
    s_final = out[-1][1]["lnf"]
    effects = [model.direct_effects(p, u, s_final) for _, p in out]
    return [o[0] for o in out], th.stack([e[0] for e in effects]), th.stack([e[1] for e in effects]), settled


def settle_depths(effects: th.Tensor, tol: float) -> th.Tensor:
    """effects (rounds, B, ...): per unit the first round from which its effect stays within tol of the final."""
    bad = (effects[:-1] - effects[-1]).abs() > tol  # (rounds - 1, B, ...)
    rounds = th.arange(1, len(effects), device=effects.device).view(-1, *[1] * (effects.dim() - 1))
    return th.where(bad, rounds, th.zeros_like(rounds)).amax(0)
