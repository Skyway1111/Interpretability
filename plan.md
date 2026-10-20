# Plan: tools that read what a model does and why

## Goal
For any model we can load: which units write an answer, what the model reads on the way, whether an edit changes a
meaning or only its words, and how often a behavior happens. Each answer is exact where the model allows it and
checked against controls where it is not. Studies (`../RNN432`, `../MissedBirthday`) ask the questions; this repo holds
the tools they share.

## Decisions

### Ports
- **Plain torch, no model packages.** Every head output, SwiGLU activation and residual stream is a tensor that
  `forward`'s `scale`, `patch`, `keep` and `hook` can read or replace. Why: the sandbox rule (CLAUDE.md), and models no
  library runs as their reference does (Bonsai's ternary Hadamard GGUF, Gated DeltaNet).
- **One forward for the Qwen family.** Qwen3 is a Qwen35 whose every layer is attention, its tensors renamed to the GGUF
  names. A new dense model joins the same way, so every tool runs on it unchanged.
- **A port matches its reference within the reference's own noise,** measured in the same gate run (benchmarks.md).

### Behaviors
- **A behavior is a prompt family and two continuation sets.** The margin is log P(failure set) − log P(expected set),
  every token of each continuation scored; a failure is a margin ≥ 0 and level c a margin ≥ c. Why: one number a prompt
  that exact tables, finders and traces share.
- **A family's exact table runs every distinct token once** (`llm/tables.py`), so a rate over a family is exact, not
  sampled, up to the port's noise.

### The finder
- **Black box: a surrogate of the margin over the family, refit on every pass run** (`Anova`, `llm/adaptive.py`).
  Search runs the top predicted prompts and explores a tenth uniformly; estimation draws by q ∝ √P(fail) with a
  defensive share of the whole proposal, a prompt once run counting exactly. It reads margins, never weights.
- **Controls:** uniform sampling, cross-entropy with per-slot laws, and a generic MLP surrogate in the same loop. A
  design settles on one table and scores once on another; scores are exact MSEs given each round's proposal.
- **White box: the mean of 16 backward passes at random words ranks the whole vocabulary** for a slot (`llm/whitebox.py`,
  ARCA's average). Why: one gradient ranks words poorly (TRAPS.md).

### Tracing
- **Units are ranked by what an edit changes:** direct effect against a matched twin (`direct_effects`, `gaps`), or
  attribution patching of the edit's change at every position. A named set is restored or ablated together, against
  random sets of the same layers.
- **Every edit faces controls:** a constant logit bias of its mean shift, random directions moved as far, and a twin with
  a third cause of the same answer. A push large against the residual swaps personas by itself (TRAPS.md), so a push is
  read beyond what a random push of its size does.
- **A meaning is what every word of a set reads:** each word's log P gradient in the residual at every layer (`reads`),
  centered on a wider set of words. An edit is then judged past the words it was ranked on: other words of the meaning,
  opposite words, and the words' other senses.

### Sampling
- **A rate from sampled replies is the exact branch chance summed along each reply,** under the law that drew it, at
  every point the event could begin (`Qwen3.sample` with `watch`, `Server.chance`). By the tower property it is the
  expected count a reply holds, beside the counted replies and their denominator.

## Next
1. **Promote the owl study's generic pieces into `llm/`:** a push and its random-direction control, attribution patching
   over every head and unit, restore sets against matched random sets, paired restores while sampling, whole-word reads,
   and the branch-chance sums (`../OwlNeuron/experiments/llm_owl.py`). Done when the study imports them from a fresh
   `llm/` snapshot and a cached rerun reproduces `../OwlNeuron/results/llm_owl.txt`.
2. **Grouped-query attention without repeated keys and values** in `Qwen35.attn`, the sampler's cost at long replies.
   Done when every port's gate passes and Qwen3-8B samples faster on the A100 (benchmarks.md).
3. **A study template:** the files a new study repo starts with, in `../OwlNeuron`'s shape: `CLAUDE.md`, `README.md`,
   `findings.md`, an experiment skeleton with a `Finding:` line, `results/`, an `llm/` snapshot. Done when the next study
   starts from it.
