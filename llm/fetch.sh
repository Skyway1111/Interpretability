#!/bin/sh
# GPT-2 small's public weights and tokenizer into _ext/gpt2, and the ordinary-word lists of llm/whitebox.py
# (ordinary): O*NET 31.0's job titles (CC BY 4.0, U.S. Department of Labor) into _ext/onet and the 1990 Census first
# names into _ext/census, checked against the hashes of the copies first used. Untrusted downloads, gitignored.
set -e
root="$(dirname "$0")/../_ext"
mkdir -p "$root/gpt2" "$root/onet" "$root/census"
for f in model.safetensors vocab.json merges.txt config.json; do
  [ -f "$root/gpt2/$f" ] || curl -sL -o "$root/gpt2/$f" "https://huggingface.co/gpt2/resolve/main/$f"
done
get() {  # url, path, sha256
  [ -f "$2" ] || curl -sL -A "Mozilla/5.0" -o "$2" "$1"
  echo "$3  $2" | sha256sum -c -
}
get https://www.onetcenter.org/dl_files/database/db_31_0_csv/job_titles.csv "$root/onet/job_titles.csv" \
  75a3b46d6edc5996117c10c9ed488c9a06f7495d02969e9d12873ab14a21540c
get https://www2.census.gov/topics/genealogy/1990surnames/dist.male.first "$root/census/dist.male.first" \
  0a5078ef6effe3b483d15b0f7f95047662126c9bfb624ecd5e5b978fc0f2470b
get https://www2.census.gov/topics/genealogy/1990surnames/dist.female.first "$root/census/dist.female.first" \
  bd2f310fc4e5d5e5ea122c9d4342c9821145823118eb20db1647f305ec77b358
ls -la "$root/gpt2"
