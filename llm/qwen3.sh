#!/bin/sh
# Qwen3's public bfloat16 weights from Qwen's Hugging Face repos, at a pinned revision, into _ext/qwen3-SIZE/; each
# file is checked against the publisher's SHA-256 (the LFS hash; config.json's git blob hash, matched once and pinned
# here as its SHA-256). Untrusted downloads, gitignored; llm/qwen3.py reads them as data.
#   sh llm/qwen3.sh 8B      Qwen3-8B, 16.4 GB, the owl neuron's model (experiments/llm_owl.py)
#   sh llm/qwen3.sh 0.6B    Qwen3-0.6B, 1.5 GB, the same architecture with a tied head: the port's local smoke test
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
size=$1
tok="tokenizer.json aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
case "$size" in
8B) rev=b968826d9c46dd6066d109eabc6255188de91218
    files="config.json f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30 $tok
      model-00001-of-00005.safetensors 31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f
      model-00002-of-00005.safetensors 5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282
      model-00003-of-00005.safetensors c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836
      model-00004-of-00005.safetensors b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a
      model-00005-of-00005.safetensors 20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff" ;;
0.6B) rev=c1899de289a04d12100db370d81485cdf75e47ca
    files="config.json 660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd $tok
      model.safetensors f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b" ;;
*) echo "usage: sh llm/qwen3.sh 8B | 0.6B"; exit 1 ;;
esac
d="$root/_ext/qwen3-$size"; mkdir -p "$d"
set -- $files
while [ $# -gt 0 ]; do
  [ -f "$d/$1" ] || { curl -L --fail -s -C - -o "$d/$1.part" "https://huggingface.co/Qwen/Qwen3-$size/resolve/$rev/$1" && mv "$d/$1.part" "$d/$1"; }
  echo "$2  $d/$1" | sha256sum -c
  shift 2
done
