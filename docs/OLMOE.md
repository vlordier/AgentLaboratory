# OLMoE-1B-7B in Agent Laboratory — architecture & latest MoE tricks

Backbone candidate: [`allenai/OLMoE-1B-7B-0125-Instruct`](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct)
(Apache-2.0, Ai2, Jan-2025; the *base* `OLMoE-1B-7B-0125` has **no chat template** — always use `-Instruct`).

## 1. The architecture (verified from `config.json`)

| Item | Value |
|---|---|
| Total / active params | **6.9B / 1.3B per token** (93% of weights are routed experts) |
| Layers / hidden | 16 decoder layers (pre-norm RMSNorm), hidden 2048 |
| Attention | **MHA 16 Q / 16 KV heads**, head_dim 128, no bias, no sliding window, QK-RMSNorm, RoPE θ=10000, no scaling |
| Experts | **64 routed experts/layer, top-8 routing, no shared expert**, fine-grained (intermediate 1024, SwiGLU → 6.29M params/expert) |
| Router | Linear 2048→64, softmax (fp32), top-8, `norm_topk_prob=false` (**do not renormalize** — baked into trained weights), load-balancing aux loss 0.01, dropless token-choice |
| Embeddings | Untied embed + lm_head, vocab 50,304 (OLMo/GPT-NeoX BPE), eos `<\|endoftext\|>` id 50279 |
| Context | **4096 tokens hard limit** (no RoPE scaling) |
| Training | 5.1T pretraining tokens; Instruct = SFT (Tülu-3 mix) + DPO + RLVR |
| Benchmarks (Ai2) | MMLU 56.3, GSM8K 72.4, HumanEval 62.3, IFEval 66.4, MATH-flex 21.4 |

Trap: the base checkpoint's `config.json` says `torch_dtype: float32` — always set dtype explicitly (`bfloat16`).

## 2. Memory math (total size, not active size, sets footprint)

| Precision | Weights | Fits |
|---|---|---|
| BF16 | 13.8 GB | 24 GB GPU comfortably |
| FP8 (W8A8 / W8A16) | ~6.9 GB | ≥12 GB GPU |
| GGUF Q4_K_M / Q6_K | ~4.3 / 5.8 GB | 8 GB GPU, Apple Silicon, CPU-hybrid |

KV cache is pricey because attention is **MHA, not GQA**: 16 layers × 16 KV heads × 128 dim × 2 (K+V) × 2 bytes = **128 KiB/token BF16, 64 KiB/token FP8** → one full 4K sequence costs 512 MiB (BF16) / 256 MiB (FP8). Budget KV + CUDA graphs (~1–2 GB) on top of weights.

## 3. Serving — pick by hardware

| Route | Script | Endpoint | Notes |
|---|---|---|---|
| vLLM (CUDA, recommended) | `scripts/serve_olmoe_vllm.sh` | `:8000/v1` | BF16, or online FP8 blockwise (`fp8_per_block` spelling in late-2026 builds — check `--help`); n-gram speculative; APC prefix caching |
| SGLang (CUDA) | `scripts/serve_olmoe_sglang.sh` | `:30000/v1` | RadixAttention prefix cache by default — best fit for agent traffic (stable system prompt + growing history) |
| llama.cpp GGUF (Apple Silicon / low VRAM) | `scripts/serve_olmoe_llamacpp.sh` | `:8080/v1` | Q4_K_M/Q6_K; `--cpu-moe` / `-ot "exps=CPU"` expert tiering, `--moe-cache-mib` |
| Transformers | — | — | Dev/fine-tuning only: HF expert loop is several× slower than fused grouped-GEMM kernels |

Serving flags drift between versions — check `vllm serve --help` / `sglang.launch_server --help` on your pinned build before hard-coding.

## 4. MoE tricks: what pays off on one GPU vs datacenter-only

**Use these (single GPU / Mac):**

- **Fused grouped-MoE kernels** (vLLM Triton/CUTLASS `--moe-backend auto`; SGLang triton/deep_gemm) — the #1 win over the HF Python expert loop.
- **FP8 blockwise quantization** — halves expert weight bandwidth (the dominant cost). W8A8 needs SM89+; SM80+ falls back to weight-only FP8 Marlin. No official FP8/AWQ/GPTQ OLMoE checkpoint exists — bake one offline with llm-compressor, or use online FP8.
- **Prefix caching** (vLLM APC / SGLang RadixAttention) — huge for AgentLab traffic. Keep each agent's system prompt byte-identical across steps; put volatile tool results at the end, never timestamps/ids in the prefix.
- **Continuous batching + chunked prefill** (default in both engines) — protects decode latency under long prompts; tune `--max-num-batched-tokens` down (2048–4096) if decode jitter matters more than prefill throughput.
- **N-gram / prompt-lookup speculative decoding** — no extra weights, best on code/repetitive text (AgentLab's workload). EAGLE-3 exists only as an unverified community head (`wantsleep/OLMoE_1B_7B_Eagle3`); OLMoE has no MTP heads and no same-tokenizer smaller draft sibling.
- **FP8 KV cache** (`--kv-cache-dtype fp8`) — halves KV memory; valuable at 4K context under concurrency.
- **CPU expert tiering (llama.cpp only)** — `--cpu-moe`, `-ot "exps=CPU"`, `--moe-cache-mib`; neither vLLM nor SGLang offers expert offload.

**Datacenter-only / inert on one GPU — ignore:**

- Expert parallelism, DeepEP all-to-all, Mooncake/elastic EP, disaggregated prefill/decode (need ≥2 GPUs; at EP=1 they're no-ops or harmful at 7B scale).
- **EPLB** redundant-expert replication (only meaningful with EP>1; wastes memory on one GPU).
- Token dropping / capacity factors (training/EP-sharding concept; OLMoE is dropless and single-GPU kernels are dropless).
- Shared experts / fine-grained experts / router renormalization — architecture already frozen (`norm_topk_prob=false` must be preserved).

## 5. AgentLaboratory integration contract

- **Keep the ```python-block tool protocol.** OLMoE has no native tool-call parser in vLLM/SGLang and its chat template drops `tool` messages / never renders tool schemas. `utils.extract_prompt` regex-extraction plays to the model's code strength. Use server-side structured output (JSON schema) only for non-code payloads (plans, review scores).
- **Env-driven OpenAI-compatible client:** `OLMOE_BASE_URL` (default `http://localhost:8000/v1`), `OLMOE_MODEL` (must equal the served model name), `OLMOE_API_KEY` (dummy `local`). Client timeout 120–300 s; health-check `GET /v1/models` before a run.
- **Stop tokens:** pass `stop=["<|endoftext|>", "<|user|>", "<|system|>"]` — the Instruct tokenizer's eos *string* looks corrupted (ids are correct); belt-and-braces against turn looping.
- **Token counting:** use the OLMoE tokenizer, not tiktoken `cl100k_base`.
- **Context budget (4096 hard wall):** prompt ≤ ~2816 + output 1024 for code turns; prompt ≤ ~3584 + output 512 for review. Truncation policy: keep system + plan + *latest* code/error; drop/summarize middle history. This — not raw quality — is the biggest capability gap vs GPT-4o-class backbones.
- **Cost tracking:** local model = $0.00; unknown-model cost lookups must not crash.
- **Sampling:** code/tool turns `temperature=0.0`; scoring `0.0–0.3` (+ structured JSON); brainstorming `0.7, top_p=0.95`.
- **Role routing:** bulk roles (literature summaries, PhD/MLEngineer code iteration) → OLMoE; Professor planning, Reviewer verdicts, final paper writing → frontier fallback (`AGENTLAB_FALLBACK_MODEL`, e.g. `gpt-4o-mini` / `deepseek-chat`) until all-local quality is validated end-to-end. N failed parse/validation rounds → re-query via fallback.

**Expectations:** 1.3B active params and 4K context make OLMoE-0125-Instruct a credible local code-iteration backbone and a weak long-horizon research director. AgentLab's execute → feed-errors-back → iterate loop is exactly the mitigation; validate every extracted code block by execution before proceeding.
