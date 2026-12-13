# Documentation map

## Start here

| Doc | What it answers |
|---|---|
| [../README.md](../README.md) | What Agent Laboratory is, installation (uv recommended), running, supported models/backends |
| [../AGENTS.md](../AGENTS.md) | Rules for coding agents in this repo: use uv, key architecture invariants, where things live |
| [OLMOE.md](OLMOE.md) | Local backbone: OLMoE-1B-7B architecture, memory math, serving (vLLM/SGLang/llama.cpp), integration contract. Scripts: `../scripts/serve_olmoe_*.sh`; config: `../experiment_configs/OLMoE_agentlab.yaml` |
| [AUTORESEARCH.md](AUTORESEARCH.md) | Karpathy autoresearch concept mapped onto AgentLab's stages; template: [`../autoresearch/program.md`](../autoresearch/program.md) |
| [HARDWARE.md](HARDWARE.md) | Hardware-centered design: passports (`../scripts/hardware_probe.py`), task envelopes, matching, per-class playbooks. Profiles: [`../hardware/`](../hardware/) |
| [DISTRIBUTED.md](DISTRIBUTED.md) | Decentralised/collaborative target architecture: artifacts, stages, researched git/compute/storage options, remaining-stack checklist, roadmap |
| [DISTRIBUTED_COMPUTE.md](DISTRIBUTED_COMPUTE.md) | Distributed training (DiLoCo/Hivemind/Petals/Gensyn/Prime Intellect), three inference modes, and the credit market specification |
| [GOVERNANCE.md](GOVERNANCE.md) | Fork rights, schema versioning, disputes, key revocation, licences |
| [PRIVACY.md](PRIVACY.md) | Threat model, data classes, sealed artifacts, private training (secure agg/DP/split/TEE), inference privacy ladder, serving others, cross-hardware train→export→infer pipeline |
| [CAMPAIGNS.md](CAMPAIGNS.md) | Research unit = (model × hardware target): stack-wide optimisation (engine/architecture/data/training/quant/serving), worked V100-train → M4-infer campaign, fleet resource maximisation |
| [BASELINE.md](BASELINE.md) | The decentralised source of truth: versioned baseline suites (eval+data pinned by hash), median-of-replications reference values, signed graduation/promotion records, cosigned registry root |
| [LEVERS.md](LEVERS.md) | The optimisation-lever taxonomy: every dimension maximised jointly (compute, bandwidth, memory, storage, existing knowledge, data, architecture, energy, time, cost, privacy, trust, reuse, exploration, participation) — registry in `../levers.py` |
| [REVIEW.md](REVIEW.md) / [MARKET_REVIEW.md](MARKET_REVIEW.md) | Adversarial reviews: code-security findings + strict market/mechanism-design findings (all live-probed), fix orders, residual gaps |

Reading order for the decentralised system: `LEVERS.md` (the goal) →
`HARDWARE.md` → `DISTRIBUTED.md` → `DISTRIBUTED_COMPUTE.md` →
`GOVERNANCE.md`, with `AUTORESEARCH.md` for the experiment loop,
`CAMPAIGNS.md` for (model × target) research, and `OLMOE.md` for the
local inference backend.

## Code map (decentralisation foundation, Phases 0–1)

| Module | Purpose | Key entry points |
|---|---|---|
| `identity.py` | Ed25519 lab keys, signing, encrypted custody | `generate_identity`, `save_identity`/`load_identity`, `sign_json`/`verify_json`, `export_encrypted` |
| `artifacts.py` | Content-addressed signed artifact store; task/run schemas | `ArtifactStore.put/get_manifest/verify_manifest`, `make_task_envelope`, `make_experiment_run` |
| `coordination.py` | Claim/lease ledger; hardware matching | `ClaimLedger.claim/release/active_claims`, `fits_envelope`, `match_score` |
| `sandbox.py` | Scrubbed subprocess execution | `run_sandboxed`, `scrub_env` |
| `discovery.py` | Signed announcement log (git-syncable) | `AnnouncementLog.publish/sync_from/by_topic` |
| `reputation.py` | Replication comparison; signed receipts | `compare_runs`, `ReceiptLedger.issue_for_comparison/reputation` |
| `searchindex.py` | Local BM25 index; federated merge | `LocalIndex.search`, `federated_search` |
| `credits.py` | Compute-credit ledger (early/market multipliers) | `CreditLedger.issue_earn/issue_spend/balance` |
| `market.py` | Auctions & AMM (procurement, double, per-class pools) | `SealedBidAuction`, `batch_double_auction`, `ClassPool` |
| `distributed_ledger.py` | Ledger replication: deterministic merge-replay, witnessed checkpoints, equivocation proofs | `merge_entries`, `make_checkpoint/cosign_checkpoint`, `detect_equivocation` |
| `privacy.py` | Sealed artifacts, DP noise, prompt redaction | `seal/open_envelope`, `add_gaussian_noise`, `redact_secrets` |
| `node.py` | `agentlab node` CLI | `init`, `doctor`, `passport`, `status` |
| `scripts/hardware_probe.py` | Machine passport prober | `build_passport`, `--slug` |

The original single-machine system is documented inline in its modules:
`ai_lab_repo.py` (workflow/entry point), `agents.py`, `mlesolver.py`,
`papersolver.py`, `inference.py` (all LLM backends incl. local/OLMoE
routing), `tools.py`, `utils.py`, `app.py` (AgentRxiv server).

## Runnable example

[`../examples/two_lab_smoke.py`](../examples/two_lab_smoke.py) — the whole
foundation end-to-end with two simulated labs (real M4 passport + fake
5090): identity → signed passports → matching → claim → sandboxed runs →
replication → receipt + credits → discovery sync → search.

```bash
uv run python3 examples/two_lab_smoke.py
uv run pytest -q   # includes tests/test_example_two_lab.py
```

## Notes

- `readme/` holds upstream translations of the README; they predate this
  fork's changes — the English `README.md` is canonical.
- Configs: `experiment_configs/MATH_agentlab.yaml`,
  `MATH_agentrxiv.yaml`, `OLMoE_agentlab.yaml` (local backend).
- Hardware profiles (`hardware/*.yaml`) carry per-device OLMoE sizing and
  trick lists; regenerate your own with `scripts/hardware_probe.py`.
