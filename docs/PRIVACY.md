# Privacy: train anywhere, infer anywhere, leak nothing you didn't choose to

Requirements this doc answers: **distributed training across heterogeneous
hardware** (train on some hardware, use the result on other hardware),
**inference for ourselves first, then for others**, with **privacy preserved
at every hop** — prompts, training data, and model deltas are all leak
surfaces, and a decentralised network multiplies who could see them.

## 1. Threat model (who are we defending against?)

| Adversary | Sees | Defended by |
|---|---|---|
| Curious peer lab / marketplace operator | whatever is sent to them: prompts, deltas, artifacts | tiers below; encryption; redaction; replication is *not* confidentiality |
| Network observer | traffic metadata + any plaintext in transit | TLS/libp2p encryption; sealed payloads (§3) |
| Storage/pinning nodes | stored bytes | encrypt-before-pin (ciphertext only) |
| Malicious inference provider | prompts sent for serving | local-first routing; TEE tiers; honeypot canaries (§5) |
| Gradient-inversion attacker (peer in training) | your model deltas | secure aggregation / DP noise / split training (§4) |
| Future model memorisation | training data baked into weights | DP training for sensitive corpora; data-class gates (§2) |

Honest boundary: whoever *computes* on plaintext can read it. Privacy
engineering here is about **choosing who computes on what, minimising what
they receive, and making misuse detectable** — not magic.

## 2. Data classes (every artifact/prompt is labelled)

- `public` — may go anywhere (published papers, open benchmarks).
- `lab-private` — encrypted to named labs only; never to marketplaces.
- `secret-until-reveal` — hypotheses/plans under commit–reveal
  (`DISTRIBUTED.md` §1); hash first, content later.
- `regulated` (PII/medical/…): local-only or TEE tiers, with DP training
  if it enters weights; default-deny routing.

The class travels in the manifest/task envelope; routing (§5) refuses to
send a class to a tier that can't honour it.

## 3. Sealed artifacts (storage/sharing privacy) — implemented

`privacy.py`: payloads are encrypted (X25519 ECDH → HKDF → AES-GCM,
content key wrapped per recipient) **before** pinning or sharing, so
storage nodes, mirrors, and gossip peers hold only ciphertext. Encryption
keys are bound to Ed25519 lab identities by signed binding records
(`make_binding`/`verify_binding`) — you always know *whose* key a seal is for.

```python
enc = privacy.generate_encryption_identity()
envelope = privacy.seal(payload, [("lab:b", enc_b.public_key_der())], sender_lab_id=lab_a)
blob_for_storage = canonical_json(envelope)          # pin/share this
payload = privacy.open_envelope(envelope, enc_b)     # only lab B opens
```

Multi-recipient seals share one ciphertext with per-recipient wrapped
keys. Tampering and wrong-recipient opens fail loudly (AES-GCM tag).

## 4. Private distributed training

| Technique | Protects | Cost / limit | Use here |
|---|---|---|---|
| **Local training, shared deltas** (DiLoCo default) | raw data never leaves the lab | deltas still leak (inversion) | default for `public`/`lab-private` corpora |
| **Secure aggregation** (Bonawitz-style pairwise masking) | aggregator/curious peers see only the *sum* of deltas, never yours | protocol complexity; dropout handling | when deltas themselves are sensitive (`lab-private`) |
| **Differential privacy** (DP-SGD via [Opacus](https://github.com/meta-pytorch/opacus); helpers in `privacy.py`: `add_gaussian_noise`, `gaussian_epsilon`) | bounds what weights memorise about any one record | accuracy cost; needs epsilon budgeting over steps (accountant, not one-shot formula) | `regulated` corpora; publish the (ε, δ) in the run artifact |
| **Split learning / Petals-style block hosting** | data + input/head layers stay local; only intermediate activations travel | activations still leak some information; latency | fine-tuning on private data with remote capacity |
| **Homomorphic encryption** (CKKS/TenSEAL-class) | compute on ciphertext end-to-end | 10²–10⁴× slowdown; not LLM-training practical today | watchlist; small-model/high-secrecy niches only |
| **Confidential computing (TEE)** — NVIDIA CC (H100/H200), Intel TDX / AMD SEV hosts | data+code inside attested enclaves; marketplace operator can't inspect | hardware-dependent; attestation verification burden | rented training/inference for `lab-private`+ (§5 tiers) |

## 5. Inference privacy ladder (ourselves first, then others)

Routing rule: **use the lowest tier that satisfies the data class and the
latency budget** — marketplaces are overflow, not default.

| Tier | Where it runs | Who sees the prompt | For |
|---|---|---|---|
| 0. **Own node, local** | your Mac/GPU (`inference.py` `local/…`, `OLMOE.md`) | nobody | default for everything sensitive; unpublished research |
| 1. **Own LAN cluster** | your other devices (Exo-style, `DISTRIBUTED_COMPUTE.md` §2) | nobody outside your lab | bigger model / more throughput, still private |
| 2. **Trusted peer labs** | labs bound by signed policy + reputation | that lab (sealed in transit; plaintext only inside their node) | overflow within the consortium; `lab-private` with opt-in |
| 3. **Confidential marketplace** | TEE GPU VMs (TDX/SEV/NVIDIA CC), attestation quote verified *before* sending | enclave only (operator excluded, cryptographically) | `lab-private`/`regulated` burst capacity |
| 4. **Public/subnet endpoints** | Bittensor-style subnets, public marketplaces | the serving operator | `public` data only, **after `privacy.redact_secrets`** |

Client-side hygiene at every remote tier: `redact_secrets()` strips
obvious keys/PII before egress; the prompt's data class is checked against
the tier before dispatch — a `lab-private` prompt *cannot* be routed to
tier 4 by construction in the client, not by policy memo.

### Serving others (phase 2 of the roadmap)

When a node starts selling inference (earning credits, `credits.py`):

- It advertises in its passport: endpoint, classes served, accepted data
  classes, retention policy (default: **no prompt persistence** — enforced
  by configuration in the open-source server, auditable by anyone).
- **Honeypot canaries:** buyers embed canary secrets in some prompts;
  if a canary ever surfaces downstream (another output, a dataset, a
  leak), that's signed, attributable evidence of retention/leakage →
  reputation slashing + credit forfeiture. On Apple Silicon there's no
  GPU TEE, so trust = open code + no-log config + canary deterrence;
  on CC-capable NVIDIA nodes, attestation raises it to cryptographic.
- Metering privacy: receipts record token *counts and hashes*, never
  prompt text — billing must not become a logging backdoor.

## 6. Cross-hardware pipeline: train on some, infer on others

Training hardware and inference hardware are decoupled by an explicit
export step, because each class wants different bytes:

```
DiLoCo swarm (any mix: M4 + 5090 + A100 nodes, passport-normalised steps)
  -> master checkpoint artifact   safetensors, BF16/FP32 canonical (agentlab-export/1: master_hash)
  -> per-target exports (one artifact each):
       apple-silicon-unified   GGUF Q4_K_M/Q6_K or MLX   (bandwidth-bound decode)
       nvidia-cuda (5090/H100) FP8 blockwise safetensors (tensor-core path)
       nvidia-cuda (A100)      BF16 or INT4/INT8-Marlin  (NO FP8 tensor cores)
       cpu-only                GGUF Q4 + --cpu-moe       (RAM-tiered experts)
  -> eval per export ON THE TARGET CLASS (replication across classes;
     numerics differ — a Metal-only regression must fail the export)
  -> serve: each node loads the export built for its passport class
```

Rules:

- The **master is hardware-neutral** (safetensors); exports are derived,
  signed, and each carries `target_passport_slug` + measured metric
  (`artifacts.make_export_manifest`). No silent re-quantisation: going
  from the FP8-5090 export to A100 service requires the A100 export.
- **Eval gates promotion:** an export with no target-class metric is a
  claim, not a result; the autoresearch loop (§`AUTORESEARCH.md`) treats
  “export + eval on class X” as its own experiment task.
- **Bandwidth/precision trade is per class** (`HARDWARE.md` playbooks):
  the same master serves Q4 on your M4 and FP8 on a 5090 — quality deltas
  are measured per export and published, so consumers choose knowingly.

## 7. What “preserve privacy” concretely requires in code

Already implemented: sealed artifacts + key binding (`privacy.py`), DP
noise primitives (`privacy.py`), prompt redaction (`privacy.redact_secrets`),
content-hash verification (storage can't silently alter ciphertext),
commit–reveal hooks (design, `DISTRIBUTED.md`), scrubbed sandbox env.

Still to build (roadmap): secure-aggregation aggregator for DiLoCo
deltas; Opacus DP-SGD wiring for sensitive fine-tunes with the (ε, δ)
recorded in run artifacts; TEE attestation verification before tier-3
dispatch; canary/honeypot metering for inference serving; data-class
routing enforcement in `inference.query_model` (refuse mismatched tiers).
