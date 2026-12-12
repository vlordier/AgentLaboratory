#!/usr/bin/env bash
# Serve OLMoE-1B-7B-0125-Instruct GGUF via llama.cpp — the only good route on
# Apple Silicon / small VRAM (vLLM & SGLang need CUDA). OpenAI-compatible API.
#
# Get the GGUF first (official Ai2 repo), e.g.:
#   huggingface-cli download allenai/OLMoE-1B-7B-0125-Instruct-GGUF \
#     OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf --local-dir ./models/olmoe
#   # or Q6_K (~5.8GB, better quality) on machines with >=16GB unified memory.
#
# Expert tiering: -ot "exps=CPU" / --cpu-moe keeps routed experts in RAM and
# computes them on CPU; --moe-cache-mib keeps hot experts in GPU/unified cache.
set -euo pipefail

GGUF="${OLMOE_GGUF:-./models/olmoe/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf}"
PORT="${PORT:-8080}"
CTX="${CTX:-4096}"
NGPU="${NGPU:-99}"                # offload all layers that fit (Metal on macOS)
EXTRA="${OLMOE_EXTRA:-}"          # e.g. '--cpu-moe' or '-ot exps=CPU'

if [[ ! -f "$GGUF" ]]; then
  echo "GGUF not found: $GGUF" >&2
  echo "Download one first (see header of this script)." >&2
  exit 1
fi

# shellcheck disable=SC2086
exec llama-server \
  -m "$GGUF" \
  --host 0.0.0.0 --port "$PORT" \
  -c "$CTX" -ngl "$NGPU" \
  --alias allenai/OLMoE-1B-7B-0125-Instruct \
  $EXTRA
