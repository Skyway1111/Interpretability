"""A GGUF model as the margin oracle of llm/find.py: Server("2B").margins(cases), exact logits over pipes.

The model runs in llm/native/margins.cpp, our program on upstream llama.cpp's C API, built by llm/bonsai.sh into
_tools/. Sandbox: it refuses to start unless its executable carries the Low integrity label (so the process can read the
model but cannot write to or delete the user's files; python -m llm.sandbox proves the rule), and it talks only over its
stdin and stdout, with no socket. Nothing the model outputs is executed or parsed into an action: each request returns
token ids, text, or margins computed from the raw last-position logits.
A margin is the best failure-set logit minus the best expected-set logit; an empty set is every token outside the other.
"""
import atexit
import struct
import subprocess

import torch as th

from llm.sandbox import MARGINS, ROOT, label

MODELS = {s: ROOT / "_ext" / "bonsai" / f"Ternary-Bonsai-2-{s}-Q2_0.gguf" for s in ("2B", "4B", "9B")}
MODELS["27B"] = ROOT / "_ext" / "bonsai" / "Ternary-Bonsai-2-27B-Q2_0-prism-fork-required.gguf"
SEQS = {"2B": 64, "4B": 64, "9B": 32, "27B": 16}  # prompts per pass; 2B is no faster past 64, and each holds 19 MB of state (27B: 150)


def _ints(xs) -> bytes:
    return struct.pack(f"<i{len(xs)}i", len(xs), *xs)


def _text(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<i", len(b)) + b


class Server:
    censored = 0  # every logit is exact, so no token set is ever censored

    def __init__(self, size: str = "2B", seqs: int | None = None, ctx: int = 256):
        """A pass holds up to `seqs` prompts of at most `ctx` tokens, 64 a prompt on average after padding."""
        if label(MARGINS) != "Low":
            raise SystemExit(f"{MARGINS} is not labeled Low integrity; run sh llm/bonsai.sh build, then python -m llm.sandbox")
        seqs = seqs or SEQS[size]
        self.name, self._ids = f"Ternary Bonsai 2 {size}", {}
        self.log = open(ROOT / "_tools" / f"margins-{size}.log", "w")
        self.proc = subprocess.Popen([str(MARGINS), str(MODELS[size]), str(seqs), str(ctx), str(max(ctx, 64 * seqs))],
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
        """Best failure-set logit minus best expected-set logit per case; an empty set is every token outside the other."""
        self._ask(struct.pack("<ci", b"m", len(cases)) + b"".join(_text(c.prompt) + _ints(c.failure) + _ints(c.expected) for c in cases))
        return th.tensor(struct.unpack(f"<{len(cases)}f", self._read(4 * len(cases))))

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=60)
