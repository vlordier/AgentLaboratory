# Hardware-centered design — get the most out of known hardware

The decentralised design in [`DISTRIBUTED.md`](DISTRIBUTED.md) assumes nodes
are interchangeable. They are not: a 48 GB Apple M4 Pro, an RTX 5090 and an
A100 differ by an order of magnitude in memory bandwidth, have disjoint
accelerator paths (Metal/MLX vs CUDA), and disjoint quantization options
(FP8 tensor cores exist on Blackwell/Ada/Hopper, **not** on Ampere A100).
**Hardware is therefore a first-class citizen here**: every node publishes a
*passport*, every task carries a *resource envelope*, and matching the two
is how the network gets the most out of whatever hardware exists — starting
with this Mac, equally at home on a 5090 or an A100.

## 1. Hardware passport (what a node is)

`scripts/hardware_probe.py` emits one (`uv run python3
scripts/hardware_probe.py`, slug via `--slug`):

```json
{ "schema": "agentlab-hardware-passport/1", "device": "Apple M4 Pro",
  "class": "apple-silicon-unified", "memory_gb": 48.0,
  "bandwidth_gbps_spec": 273.0, "recommended_runtime": "llama.cpp (Metal) or MLX …",
  "env": { "OLMOE_BASE_URL": "http://localhost:8080/v1", … } }
```

Curated profiles for known devices live in [`hardware/`](../hardware/)
(`apple-m4-pro-48gb.yaml`, `nvidia-rtx5090-32gb.yaml`,
`nvidia-a100-40gb.yaml`, `nvidia-a100-80gb.yaml`) and are the reference
points a probe result is matched against.

Passport rules:

- **Measured beats claimed.** Spec-table bandwidths are placeholders
  (labelled `"…_spec"` / `"unverified"` in the probe output). A serious
  passport carries signed *benchmarks*: reference-workload timings
  (e.g. tok/s at batch 1/8/32 for a fixed 1B-active MoE, prefill tok/s,
  GB/s achieved on a streaming kernel), tok/s/W if power is measurable.
- **Claims are verified by canaries.** The replication machinery from
  `DISTRIBUTED.md` doubles as hardware verification: a node whose
  benchmark runs consistently fail to reproduce its passport loses
  claim priority/reputation. Hardware lying becomes detectable work.
- **Topology is part of the passport.** Interconnect (unified on-package,
  PCIe, NVLink, RDMA fabric) decides whether expert parallelism, DeepEP,
  disaggregated prefill/decode, or EPLB are even available — those are
  multi-GPU datacenter features, inert or harmful on one consumer card.

## 2. Task envelope (what a task needs)

Every stage task is annotated before it is offered to the network
(derived from the artifact, not guessed by the claiming node):

| Field | Example (OLMoE-backed stage) |
|---|---|
| `weights_gb` by precision | BF16 13.8 / FP8 6.9 / Q4 ~4.3 GB |
| `kv_gb` at target context×concurrency | 4096 tok × 128 KiB (BF16) = 0.5 GB/seq |
| `min_bandwidth_gbps` | decode-latency class (interactive agent steps) vs throughput class (batch lit-review) |
| `latency_class` | `interactive` (planning, code iteration) / `batch` (summaries, replications) |
| `runtime_needs` | CUDA ≥ SM89 for FP8 W8A8 · Metal/MLX · CPU-only OK |
| `time_budget_s`, `metric` | from the autoresearch task artifact — fixed budget, fixed metric |

**Matching is done node-side** (the decentralised part): a node computes
its predicted efficiency for tasks it can fit — roughly,
`fit = weights + kv + activations ≤ memory`, then ranks by predicted
tok/s (bandwidth-bound decode ≈ effective bandwidth ÷ bytes-read-per-token
for that precision) and tok/s/W. It only *claims* tasks that fit and rank
well for its silicon. No central scheduler exists to become a bottleneck;
heterogeneity becomes an asset because different silicon wins different
task classes.

## 3. Exploiting each hardware class (the point of the exercise)

Reference model for all sizing: OLMoE-1B-7B-0125-Instruct — 6.9B total /
1.3B active, BF16 13.8 GB, FP8 6.9 GB, 4-bit ~4.3 GB, KV 128 KiB/token
BF16 / 64 KiB FP8, 4096 context (`OLMOE.md`).

### Apple Silicon unified memory — M4 Pro 48 GB (this machine)

- **One pool to rule them all:** 48 GB shared by CPU/GPU/system. All
  64 experts/layer stay resident where the GPU reads them — the
  CPU-expert-tiering tax discrete GPUs pay over PCIe simply doesn't exist.
  BF16 fits with ~34 GB to spare; Q6_K (5.8 GB) / Q4_K_M (4.3 GB) trade
  a little quality for proportionally faster decode.
- **Bandwidth is the wall:** ~273 GB/s (M4 Pro) vs ~1.8 TB/s on a 5090.
  Decode is bandwidth-bound ⇒ precision *is* speed here; favour Q6_K/Q8
  for quality-sensitive passes, Q4_K_M for bulk iteration. (M4 Max
  ≈546 GB/s, M4 Ultra ≈800 GB/s scale the same strategy up.)
- **Runtime:** llama.cpp (Metal) or MLX; no CUDA anything.
  `scripts/serve_olmoe_llamacpp.sh`, `OLMOE_BASE_URL=http://localhost:8080/v1`.
- **Co-residency is cheap:** unified RAM lets one inference server share
  the machine with stage workers (planning, review, LaTeX) — schedule
  CPU-friendly stages on efficiency cores while the GPU decodes.
- SWEET SPOT: interactive agent loops, planning/review artefacts,
  Q4–Q6 code-iteration, contributing replications. Not: datacenter
  MoE-parallel serving.

### Consumer CUDA — RTX 5090 (32 GB GDDR7, ~1.8 TB/s, Blackwell SM120)

- FP8 weights 6.9 GB → ~24 GB left for FP8 KV + graphs: at 4K context
  the node is compute/batch-bound, not memory-bound. BF16 also fits.
- **Playbook:** vLLM/SGLang fused grouped-MoE kernels, FP8 blockwise
  W8A8 (tensor cores present), `--kv-cache-dtype fp8`, prefix caching,
  n-gram speculative decoding, CUDA graphs. Tune
  `--max-num-batched-tokens` to the latency class of the stage.
- PCIe-only interconnect ⇒ no expert parallelism/DeepEP/EPLB (they need
  NVLink-class fabrics); single-GPU serving gets everything that matters
  at 7B-total scale anyway.

### Datacenter Ampere — A100 40/80 GB (HBM2e ~1.6–1.9 TB/s, SM80)

- BF16 fits easily (13.8 GB); 80 GB buys KV pool, concurrent replicas,
  or multi-model co-residency (e.g. generator + verifier on one card).
- **Ampere caveat (the kind of thing passports exist to prevent):**
  no FP8 tensor cores. Use BF16 compute; INT8/INT4 *weight-only*
  (vLLM Marlin/AWQ) for memory/throughput. FP8 W8A8 plans silently
  degrade to fallbacks if this isn't in the passport.
- In multi-GPU NVLink nodes (DGX-style), A100s are where expert
  parallelism + EPLB first become real — passport must state the fabric.

### Datacenter Hopper+ — H100/H200 (for contrast)

- FP8 blockwise + DeepGEMM (SM90+), NVLink/IB fabrics, expert
  parallelism with DeepEP all-to-all, disaggregated prefill/decode.
  This is the “datacenter-only tricks” column of `OLMOE.md` §4 becoming
  applicable — only when the passport proves the fabric exists.

### Cheap legacy CUDA — V100 (SM70, 16/32 GB)

The training-fleet workhorse where spot capacity is plentiful: HBM2
~900 GB/s proves bandwidth isn't the constraint — *software* is. FP16
tensor cores only (no BF16/FP8 tensor paths, no FlashAttention-2, modern
serving stacks dropped SM70). Playbook: PyTorch AMP FP16 + FP32 master
weights, DiLoCo workers, preprocessing, distillation, replication.
Profile: [`hardware/nvidia-v100-16gb.yaml`](../hardware/nvidia-v100-16gb.yaml).
Its natural partner is an M4 inference fleet — see the worked campaign
in [`CAMPAIGNS.md`](CAMPAIGNS.md).

### CPU-only / edge nodes

- GGUF Q4 with `--cpu-moe` expert tiering into system RAM (the one
  place tiering wins: RAM ≫ VRAM and no GPU to feed). Slow but real:
  planning text, review, interpretation, writing — stages that are
  latency-tolerant and token-light. A Jetson-class node contributes
  the same stages at lower throughput.

## 4. Stage ↔ hardware affinity

| Stage | Shape | Best-suited hardware |
|---|---|---|
| Literature review (bulk summarisation) | prefill-heavy, batch-tolerant | high-bandwidth CUDA (5090/A100), Apple unified Q4 |
| Planning / debate | latency-sensitive, short | any node; interactive class — even CPU tiering nodes |
| Data prep | IO + CPU-bound transforms | anything; route by dataset locality |
| Experiments (autoresearch) | fixed budget, throughput + reproducibility | GPU nodes per profile; **replication ≥2 on *different* classes** (a numeric bug that only appears on Metal won't reproduce on CUDA — cross-hardware replication catches it) |
| Interpretation | token-light reasoning over run artifacts | CPU/edge nodes fine |
| Report writing / LaTeX | CPU-bound builds | anything |
| Review (sortition pool) | many small scoring calls | widest pool wins — including Mac/edge nodes, which is the point |

## 5. Hardware-aware autoresearch

Fixed-budget experiments (see `AUTORESEARCH.md`) implicitly optimise
*for the hardware they ran on* — a config tuned on an M4 (Q4, small
batch, MLX) is a different optimum than on a 5090 (FP8, large batch,
vLLM). So: **leaderboards are per hardware class.** Each profile in
`hardware/` names its class; `results.tsv` rows carry the passport slug;
“best known config” is a query over (task, hardware-class), and porting
a winner to a new class is itself an experiment task. The network's
collective hardware knowledge compounds instead of being rediscovered
per lab.

## 6. Adding a new device class

1. Run `uv run python3 scripts/hardware_probe.py` on the device; fix the
   spec table in the probe if your chip is missing (bandwidth, vendor).
2. Copy the closest profile in `hardware/` and adjust: memory/bandwidth,
   runtime + precision ladder, OLMoE sizing, interconnect, not-for list.
3. Record one measured benchmark (tok/s at a stated batch/precision)
   in the profile — measured beats spec, and the next node's canary
   will check it.
4. Link it from this doc's class table if it introduces a new class.
