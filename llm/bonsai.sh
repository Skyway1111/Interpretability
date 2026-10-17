#!/bin/sh
# The Ternary Bonsai 2 backend: upstream llama.cpp built from source at a pinned tag, and PrismML's official files.
#   sh llm/bonsai.sh build        clone ggml-org/llama.cpp at $TAG, build llama-server with CUDA for sm_120 and our
#                                 bonsai-margins (llm/native/) on its libraries, label both Low integrity so they can
#                                 read but never write or delete the user's files
#   sh llm/bonsai.sh fetch 2B     download a model into _ext/bonsai/ and check its SHA-256 against PrismML's;
#                                 sizes 2B, 4B, 9B, 27B (Q2_0, the ternary weights in upstream's 2-bit type)
# $TAG holds ggml-org/llama.cpp#29600 (Bonsai 2's Hadamard runtime, merged a9d27ac). Built code goes to _tools/,
# downloads to _ext/; both are gitignored. llm/server.py runs bonsai-margins; it never executes anything a model writes.
set -e
TAG=b11706
root=$(cd "$(dirname "$0")/.." && pwd)
src="$root/_tools/llama.cpp"

case "$1" in
build)
  [ -d "$src" ] || git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$src"
  [ "$(git -C "$src" describe --tags)" = "$TAG" ] || { echo "llama.cpp checkout is not $TAG"; exit 1; }
  # the installed CUDA 12.8 has no cuBLAS; NVIDIA's own redistributable, checked against redistrib_12.8.1.json, is unpacked
  # into _tools/ instead of changing the system install
  cub="$root/_tools/libcublas-windows-x86_64-12.8.4.1-archive"
  if [ ! -d "$cub" ]; then
    curl -L --fail -o "$cub.zip" https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-12.8.4.1-archive.zip
    echo "57a470112cec7e112c95253dde8b3c7184d795dbd92b0bde77a4cb7f8c94c8aa  $cub.zip" | sha256sum -c
    unzip -q "$cub.zip" -d "$root/_tools" && rm "$cub.zip"
  fi
  m=$(cygpath -m "$cub")
  cmake -S "$src" -B "$src/build" -G "Visual Studio 17 2022" -A x64 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON \
    -DCUDA_cublas_LIBRARY="$m/lib/x64/cublas.lib" -DCUDA_cublasLt_LIBRARY="$m/lib/x64/cublasLt.lib" \
    -DCMAKE_CUDA_STANDARD_INCLUDE_DIRECTORIES="$m/include" -DCMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES="$m/include"
  cmake --build "$src/build" --config Release --target llama-server -j
  # our margin oracle (llm/native/margins.cpp) on the same libraries; its exe lands beside llama-server's
  cmake -S "$root/llm/native" -B "$src/build-margins" -G "Visual Studio 17 2022" -A x64 -DLLAMA="$(cygpath -m "$src")"
  cmake --build "$src/build-margins" --config Release
  bin="$src/build/bin/Release"
  cp "$cub"/bin/cublas*.dll "$(cygpath -u "$CUDA_PATH")/bin/cudart64_12.dll" "$bin/"
  for exe in llama-server bonsai-margins; do
    MSYS_NO_PATHCONV=1 icacls "$(cygpath -w "$bin/$exe.exe")" /setintegritylevel low
  done
  echo "built llama-server.exe and bonsai-margins.exe in $bin at Low integrity"
  ;;
fetch)
  case "$2" in
    2B) repo=Ternary-Bonsai-2-2B-gguf; file=Ternary-Bonsai-2-2B-Q2_0.gguf
        sha=c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650 ;;
    4B) repo=Ternary-Bonsai-2-4B-gguf; file=Ternary-Bonsai-2-4B-Q2_0.gguf
        sha=64a5183b44921bdb5ac4a6f5f92007821d6ebe5c66997d3c147fd214ab9433d4 ;;
    9B) repo=Ternary-Bonsai-2-9B-gguf; file=Ternary-Bonsai-2-9B-Q2_0.gguf
        sha=1f884aa56aacd2bbbb2e4b7abaead2b1102b74a9c75a23fc33dab916813a384d ;;
    27B) repo=Ternary-Bonsai-2-27B-gguf-dev; file=Ternary-Bonsai-2-27B-Q2_0-prism-fork-required.gguf
         sha=4f99aed01b8a877e153f9aa6569a4440fe17c59701cc0953e36d7f460549e70e ;;
    *) echo "fetch 2B | 4B | 9B | 27B"; exit 1 ;;
  esac
  d="$root/_ext/bonsai"; mkdir -p "$d"
  [ -f "$d/$file" ] || curl -L --fail -C - -o "$d/$file.part" "https://huggingface.co/prism-ml/$repo/resolve/main/$file"
  [ -f "$d/$file" ] || mv "$d/$file.part" "$d/$file"
  echo "$sha  $d/$file" | sha256sum -c
  ;;
*) echo "usage: sh llm/bonsai.sh build | fetch 2B | fetch 27B"; exit 1 ;;
esac
