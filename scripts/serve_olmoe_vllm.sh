#!/usr/bin/env bash
# Serve allenai/OLMoE-1B-7B-0125-Instruct with vLLM (OpenAI-compatible API, :8000).
# Single-GPU recipe. Verify flag spellings against your pinned build: `vllm serve --help`
# (late-2026 builds renamed online FP8: `--quantization fp8` = serialized checkpoint only,
#  use fp8_per_block / fp8_per_tensor for online quantization of a BF16 checkpoint).
set -euo pipefail

MODEL="${OLMOE_MODEL:-allenai/OLMoE-1B-7B-0125-Instruct}"
PORT="${PORT:-8000}"
QUANT="${OLMOE_QUANT:-}"          # empty = BF16; e.g. fp8_per_block for online FP8
SPEC="${OLMOE_SPEC:-ngram}"       # ngram | none  (free speculative decoding, best on code)

ARGS=(
  serve "$MODEL"
  --host 0.0.0.0 --port "$PORT"
  --dtype bfloat16
  --max-model-len 4096
  --gpu-memory-utilization "${GPU_MEM_UTIL:-0.92}"
  --kv-cache-dtype fp8
  --max-num-seqs "${MAX_NUM_SEQS:-32}"
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-4096}"
)

# Prefix caching (APC) is default-on in recent vLLM; pass explicitly where supported.
ARGS+=(--enable-prefix-caching)

if [[ -n "$QUANT" ]]; then
  ARGS+=(--quantization "$QUANT")
fi

if [[ "$SPEC" == "ngram" ]]; then
  ARGS+=(--speculative-config '{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5}')
fi

echo "vllm ${ARGS[*]}"
exec vllm "${ARGS[@]}"
