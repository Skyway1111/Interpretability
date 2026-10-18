# The cascade on GPT-2 small

> On IOI, rounds of layers retuning layers recover the published circuit's output half with no manual work: 14 heads of 144.
> The decomposition is exactly complete: it converges to the model's own pass, and the round at which each unit's
> contribution settles orders the computation. The RNN's version is [circuit.md](../../../research/findings/circuit.md), "The cascade near a tie".
> Prompts like "When Mary and John went to the store, John gave a drink to" → " Mary"; code in `llm/`.

## The method
- **Round 0.** Run the input on a reference run's nonlinearity states: LayerNorm scales, attention patterns, GELU gains.
  The model is then linear in the input. Its output is the linear share of the decision.
- **Round k.** Give each layer the states its own input in round k − 1 would produce. A change propagates one layer
  per round; a layer's input is exact from round l and its states from round l + 1; the model's pass is the unique
  fixed point, reached in at most 13 rounds.
- **Settling.** A unit has settled when its direct effect on the answer's logit direction (IO − S), read through the
  final LayerNorm, stays within 0.1 logits of its final value. Direct effects of all heads and MLP units, plus the
  biases and the embedding, sum to the logit difference exactly (`llm/smoke.py`).
- **The circuit.** The units whose direct effect differs by more than 0.1 logits between the reference's states and
  the model's. Everything else is context the reference already had right.

## Results on IOI ([llm_cascade](../../results/experiments/llm_cascade.txt); 192 prompts, six templates, both name orders)
Two references per prompt: ABC, the standard patching baseline that breaks the circuit (a third name as the second
subject), and a same-task prompt with two other names.

| | ABC reference | same-task reference |
|---|---|---|
| Round 0, the linearized model: share of the mean logit difference; sign right | −0.58; 0.089 | 0.80; 0.880 |
| Rounds to the model's own pass | 12 | 12 |
| Heads in the circuit, per prompt; their share of the change in direct effects | 14.3 of 144; 4.13 of 4.55 | 14.1 of 144; 0.54 of 0.62 |
| MLP units in the circuit, per prompt | 1 of 36,864 | 1 of 36,864 |
| Circuit heads settled at round = their layer; earlier; at the bound (layer + 1) | 0.70; 0.24; 0.06 | 0.79; 0.19; 0.03 |
| Heads outside the circuit perturbed at some intermediate round | 40 of 130 | 56 of 130 |

The circuit, by head (share of prompts in the circuit; mean change of direct effect in logits; median settle round of
its layer's bound), ABC reference:

| Head | Published role | In circuit | Effect change | Settles at |
|---|---|---|---|---|
| 9.9 | name mover | 1.00 | 2.59 | 9 of 10 |
| 10.7 | negative name mover | 0.99 | 1.69 | 10 of 11 |
| 9.6 | name mover | 0.98 | 1.18 | 9 of 10 |
| 11.10 | negative name mover | 0.98 | 0.99 | 11 of 12 |
| 10.0 | name mover | 0.98 | 0.77 | 10 of 11 |
| 10.10, 10.6, 10.2, 10.1, 11.2 | backup name movers | 0.71–0.97 | 0.23–0.56 | 10–11, one before the bound |
| 7.9, 8.6, 8.10 | S-inhibition | 0.43–0.48 | 0.10–0.11 | 7–8, one before the bound |
| 0.1, 0.10, 3.0, 2.2, 4.11, 5.5, 5.8, 5.9, 6.9 | duplicate token, previous token, induction | 0.00 | 0.00 | reference's value |

## What it says
- **Sparse and attention-only.** Fourteen heads and one MLP unit carry the change; 130 heads and 36,863 MLP units
  contribute what they contributed under the reference's states.
- **The published circuit's output half, with no manual work.** The name movers, negative name movers and backup name
  movers are the circuit on 71–100% of prompts; the S-inhibition heads sit at the 0.1-logit threshold of direct effect;
  the duplicate-token, previous-token and induction heads have no direct effect on the answer, as the published account
  says: they act through the heads downstream. Indirect effects need a second measure (which heads' outputs the
  downstream patterns read); this one is the direct-effect view.
- **Deep, in strict order.** Circuit heads settle at round = their layer, never early: each waits for the layer below.
  The decision is a chain through layers 7–11 whose inputs layers 0–6 set, the full depth of the network.
- **The linear share depends on the reference.** Around a working reference the decision is 80% linear and right on
  88% of prompts. Around the broken one the linearized model is confidently wrong (−58%, right on 9%): with the
  reference's attention patterns the duplicated subject is copied twice, and the retuning of the S-inhibition and
  name-mover patterns is what the nonlinearity does for this task.
- **Complete at the fixed point, not along the way.** The final round reproduces the model (R² 1.000). The
  intermediate rounds overshoot (round 1 at 6.32 against 2.96 with the same-task reference) and swing 40–56 heads
  outside the circuit before they return. The rounds are a convergent iteration that orders the computation; they are
  not nested approximations. The RNN's monotone ladder (84, 89, 96, 99%) came from discrete gates and a reference route
  most inputs nearly shared.

## Run
```bash
sh llm/fetch.sh                  # GPT-2 small's weights and tokenizer into _ext/gpt2 (549 MB)
python -m llm.smoke  # loader, tokenizer against GPT-2's ids, fixed point against a plain forward
python -m experiments.llm_cascade > results/experiments/llm_cascade.txt
```
Stdlib plus torch; the safetensors reader and the byte-level BPE tokenizer are in `llm/gpt2.py`.
