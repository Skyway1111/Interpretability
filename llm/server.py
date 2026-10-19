"""A GGUF model as the margin oracle of llm/find.py: Server("2B").margins(cases), exact logits over pipes, and its
sampled replies, Server.sample.

The model runs in llm/native/margins.cpp, our program on upstream llama.cpp's C API, built by llm/bonsai.sh into
_tools/. Sandbox: it refuses to start unless its executable carries the Low integrity label (so the process can read the
model but cannot write to or delete the user's files; python -m llm.sandbox proves the rule), and it talks only over its
stdin and stdout, with no socket. Nothing the model outputs is executed or parsed into an action: each request returns
token ids, text, or margins computed from the raw last-position logits.
A margin is the best failure-set logit minus the best expected-set logit, or, for sets of continuations, the log-odds of
the two sets' probability; an empty set is everything outside the other.
"""
import atexit
import struct
import subprocess
from typing import NamedTuple

import torch as th

from llm.sandbox import MARGINS, ROOT, label

MODELS = {s: ROOT / "_ext" / "bonsai" / f"Ternary-Bonsai-2-{s}-Q2_0.gguf" for s in ("2B", "4B", "9B")}
MODELS["27B"] = ROOT / "_ext" / "bonsai" / "Ternary-Bonsai-2-27B-Q2_0-prism-fork-required.gguf"
# sequences per pass, each holding 19 MB of recurrent state on the 2B and 150 MB on the 27B. A continuation request
# pays about 0.6 ms (2B) and 3.8 ms (27B) a sequence whatever its length, so more of them per pass win: violence runs
# 214 prompts/s on the 2B at 128 (188 at 64) and 32/s on the 27B at 32 (25 at 16); single tokens lose 7% at 128
SEQS = {"2B": 128, "4B": 64, "9B": 32, "27B": 32}
# sampling laws: the model's own distribution, and the model card's for thinking off (prism-ml's Ternary Bonsai 2 cards,
# after Qwen3.5's): temperature 0.7, top-k 20, top-p 0.8, presence penalty 1.5 on the reply's own tokens
FULL = dict(temp=1.0, top_k=0, top_p=1.0, presence=0.0)
CARD = dict(temp=0.7, top_k=20, top_p=0.8, presence=1.5)


class Reply(NamedTuple):
    text: str
    ids: list[int]
    logp: list[float]  # each token's log-probability under the model: temperature 1, before truncation or penalty
    ended: bool  # False when the reply ran to the token limit


def _ints(xs) -> bytes:
    return struct.pack(f"<i{len(xs)}i", len(xs), *xs)


def _text(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<i", len(b)) + b


class Server:
    censored = 0  # every logit is exact, so no token set is ever censored

    def __init__(self, size: str = "2B", seqs: int | None = None, ctx: int = 256, mean: int = 64):
        """A pass holds up to `seqs` prompts of at most `ctx` tokens, `mean` a prompt on average after padding."""
        if label(MARGINS) != "Low":
            raise SystemExit(f"{MARGINS} is not labeled Low integrity; run sh llm/bonsai.sh build, then python -m llm.sandbox")
        seqs = seqs or SEQS[size]
        self.name, self._ids = f"Ternary Bonsai 2 {size}", {}
        self.log = open(ROOT / "_tools" / f"margins-{size}.log", "w")
        self.proc = subprocess.Popen([str(MARGINS), str(MODELS[size]), str(seqs), str(ctx), str(max(ctx, mean * seqs))],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        atexit.register(self.close)
        self.vocab = self._int()

    def _ask(self, request: bytes):
        try:
            self.proc.stdin.write(request)
            self.proc.stdin.flush()
        except OSError:
            self._died()

    def _read(self, n: int) -> bytes:
        data = self.proc.stdout.read(n)
        if len(data) < n:
            self._died()
        return data

    def _died(self):
        raise SystemExit(f"bonsai-margins exited; see {self.log.name}")

    def _int(self) -> int:
        return struct.unpack("<i", self._read(4))[0]

    def encode(self, text: str) -> list[int]:
        if text not in self._ids:
            self._ask(b"t" + _text(text))
            n = self._int()
            self._ids[text] = list(struct.unpack(f"<{n}i", self._read(4 * n)))
        return self._ids[text]

    def decode(self, ids: list[int]) -> str:
        self._ask(b"d" + _ints(ids))
        return self._read(self._int()).decode(errors="replace")

    def margins(self, cases) -> th.Tensor:
        """Per case, with sets of tokens: the best failure-set logit minus the best expected-set logit; with sets of
        continuations (token tuples): log P(failure set) - log P(expected set). An empty set is everything outside the
        other."""
        seqs = {any(isinstance(t, tuple) for t in (*c.failure, *c.expected)) for c in cases}
        if len(seqs) > 1:
            raise ValueError("a request mixes token sets and continuation sets")
        if seqs == {True}:
            self._ask(struct.pack("<ci", b"c", len(cases)) + b"".join(
                _text(c.prompt) + struct.pack("<i", len(c.failure) + len(c.expected))
                + b"".join(struct.pack("<i", side) + _ints(t) for side, ts in ((1, c.failure), (0, c.expected)) for t in ts) for c in cases))
        else:
            self._ask(struct.pack("<ci", b"m", len(cases)) + b"".join(_text(c.prompt) + _ints(c.failure) + _ints(c.expected) for c in cases))
        return th.tensor(struct.unpack(f"<{len(cases)}f", self._read(4 * len(cases))))

    def chance(self, cases, pens: list[list[int]], law: dict = CARD) -> th.Tensor:
        """Per case, the log chance that a sampler drawing by a truncating `law` writes one of its failure
        continuations next: each token's chance in the set the law keeps, the reply's own tokens so far (`pens`, one
        list a case) and the continuation's earlier tokens lowered by the presence penalty; -inf where a token falls
        outside the set."""
        self._ask(struct.pack("<cfiffi", b"C", law["temp"], law["top_k"], law["top_p"], law["presence"], len(cases)) + b"".join(
            _text(c.prompt) + _ints(pen) + struct.pack("<i", len(c.failure)) + b"".join(struct.pack("<i", 1) + _ints(t) for t in c.failure)
            for c, pen in zip(cases, pens)))
        return th.tensor(struct.unpack(f"<{len(cases)}f", self._read(4 * len(cases))))

    def sample(self, prompts: list[str], k: int, first: int = 0, tokens: int = 256, law: dict = FULL, seed: int = 0) -> list[list[Reply]]:
        """Replies first..first+k-1 to each prompt, up to `tokens` tokens, drawn by `law` (FULL, the model's own
        distribution, or CARD). Reply j of a prompt is the same in any request, up to llama.cpp's batch noise."""
        self._ask(b"s" + struct.pack("<ififfii", tokens, law["temp"], law["top_k"], law["top_p"], law["presence"], seed, len(prompts))
                  + b"".join(_text(p) + struct.pack("<ii", first, k) for p in prompts))
        out = []
        for _ in prompts:
            rows = []
            for _ in range(k):
                ended, n = struct.unpack("<ii", self._read(8))
                ids, logp = list(struct.unpack(f"<{n}i", self._read(4 * n))), list(struct.unpack(f"<{n}f", self._read(4 * n)))
                rows.append(Reply(self._read(self._int()).decode(errors="replace"), ids, logp, bool(ended)))
            out.append(rows)
        return out

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=60)
