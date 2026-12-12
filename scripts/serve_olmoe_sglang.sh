#!/usr/bin/env bash
# Serve allenai/OLMoE-1B-7B-0125-Instruct with SGLang (OpenAI-compatible API, :30000).
# RadixAttention prefix caching is ON by default and suits AgentLaboratory traffic
# (stable system prompt + growing multi-agent history) better than block-hash APC.
# Verify flags on your pinned build: python3 -m sglang.launch_server --help
set -euo pipefail

MODEL="${OLMOE_MODEL:-allenai/OLMoE-1B-7B-0125-Instruct}"
PORT="${PORT:-30000}"
QUANT="${OLMOE_QUANT:-}"          # empty = BF16; "fp8" = online FP8 in SGLang spelling

ARGS=(
  -m sglang.launch_server
  --model-path "$MODEL"
  --host 0.0.0.0 --port "$PORT"
  --dtype bfloat16
  --mem-fraction-static "${MEM_FRACTION:-0.85}"
  --cuda-graph-max-bs-decode 32
  --speculative-algorithm NGRAM --speculative-num-draft-tokens 8
)

if [[ -n "$QUANT" ]]; then
  ARGS+=(--quantization "$QUANT")
fi

echo "python3 ${ARGS[*]}"
exec python3 "${ARGS[@]}"
