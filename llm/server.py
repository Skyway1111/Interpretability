"""A GGUF model behind upstream llama-server, as the margin oracle of llm/find.py: Server("2B").margins(cases).

Sandbox: the server runs from _tools/ (built by llm/bonsai.sh), refuses to start unless its executable carries the Low
integrity label (so the process can read the model but cannot write to or delete the user's files; python -m
llm.sandbox proves the rule), binds to 127.0.0.1, and has its web UI off. Nothing the model outputs is executed or
parsed into an action: each request asks for the next token's log-probabilities and nothing else.
A margin is the best failure-set logit minus the best expected-set logit. The server returns the top K log-probabilities
of a plain softmax of the raw logits (temperature -1), and a log-probability difference is the logit difference. A set
with no token in the top K is censored at the K-th log-probability, an upper bound; Server.censored counts them.
"""
import atexit
import json
import socket
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch as th

from llm.sandbox import SERVER, label

ROOT = Path(__file__).resolve().parents[1]
MODELS = {s: ROOT / "_ext" / "bonsai" / f"Ternary-Bonsai-2-{s}-Q2_0.gguf" for s in ("2B", "4B", "9B")}
MODELS["27B"] = ROOT / "_ext" / "bonsai" / "Ternary-Bonsai-2-27B-Q2_0-prism-fork-required.gguf"
BATCH = 256  # prompts per request; the server spreads them over its slots


class Server:
    def __init__(self, size: str = "2B", slots: int = 32, ctx: int = 256, k: int = 200):
        if label(SERVER) != "Low":
            raise SystemExit(f"{SERVER} is not labeled Low integrity; run sh llm/bonsai.sh build, then python -m llm.sandbox")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.k, self.censored, self.name, self._ids = k, 0, f"Ternary Bonsai 2 {size}", {}
        self.log = open(ROOT / "_tools" / f"server-{size}.log", "w")
        self.proc = subprocess.Popen([str(SERVER), "-m", str(MODELS[size]), "--host", "127.0.0.1", "--port", str(self.port),
                                      "-np", str(slots), "-c", str(slots * ctx), "-ngl", "999", "--no-webui"],
                                     stdout=self.log, stderr=subprocess.STDOUT)
        atexit.register(self.close)
        for _ in range(600):
            try:
                if json.loads(urllib.request.urlopen(self._url("/health"), timeout=2).read()).get("status") == "ok":
                    return
            except OSError:
                pass
            if self.proc.poll() is not None:
                raise SystemExit(f"llama-server exited; see {self.log.name}")
            time.sleep(1)
        raise SystemExit("llama-server did not become healthy in 10 minutes")

    def _url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def _post(self, path: str, body: dict):
        req = urllib.request.Request(self._url(path), data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=600).read())

    def encode(self, text: str) -> list[int]:
        if text not in self._ids:
            self._ids[text] = self._post("/tokenize", {"content": text, "add_special": False})["tokens"]
        return self._ids[text]

    def decode(self, ids: list[int]) -> str:
        return self._post("/detokenize", {"tokens": ids})["content"]

    def top(self, prompts: list) -> list[dict[int, float]]:
        """The top K next-token log-probabilities after each prompt (text, tokenized by the server exactly as /tokenize
        does when the model adds no BOS, or token ids), as {token id: log-probability}; requests run 4 at a time."""
        def one(chunk):
            res = self._post("/completion", {"prompt": chunk, "n_predict": 1, "n_probs": self.k, "temperature": -1, "cache_prompt": False})
            return [{t["id"]: t["logprob"] for t in (r.get("completion_probabilities") or r.get("probs"))[0]["top_logprobs"]}
                    for r in (res if isinstance(res, list) else [res])]
        with ThreadPoolExecutor(4) as pool:
            return [d for part in pool.map(one, [prompts[a:a + BATCH] for a in range(0, len(prompts), BATCH)]) for d in part]

    def margins(self, cases) -> th.Tensor:
        """Best failure-set logit minus best expected-set logit per case; an empty set is every token outside the other."""
        tops = self.top([c.prompt for c in cases])
        out = th.empty(len(cases))
        for i, (c, lp) in enumerate(zip(cases, tops)):
            floor = min(lp.values())

            def best(mine, other):
                vals = [v for t, v in lp.items() if (t in mine if mine else t not in other)]
                if not vals:
                    self.censored += 1
                return max(vals, default=floor)
            out[i] = best(c.failure, c.expected) - best(c.expected, c.failure)
        return out

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=30)
