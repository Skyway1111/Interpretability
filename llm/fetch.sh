#!/bin/sh
# GPT-2 small's public weights and tokenizer into _ext/gpt2 (untrusted downloads, gitignored).
set -e
d="$(dirname "$0")/../_ext/gpt2"
mkdir -p "$d"
for f in model.safetensors vocab.json merges.txt config.json; do
  [ -f "$d/$f" ] || curl -sL -o "$d/$f" "https://huggingface.co/gpt2/resolve/main/$f"
done
ls -la "$d"
