# The levers: one infrastructure, every dimension of improvement

Goal, stated once: **build decentralised, distributed infrastructure that
improves models by pulling every lever available** — compute, bandwidth,
memory, storage, existing papers/code/checkpoints, data, architecture,
energy, time, cost, privacy, trust, reuse, exploration, participation —
jointly, for a given model and a given hardware target
([CAMPAIGNS.md](CAMPAIGNS.md)).

No lever is optimised in isolation. A campaign's real objective is a
constrained multi-objective problem:

```
maximise   target-class metric            (the point of the campaign)
subject to credits budget, wall-clock budget, energy budget
           privacy data-class tier        (hard constraint, PRIVACY.md)
           verification floor             (replication >=2 before promotion)
```

Machine-readable registry: [`levers.py`](../levers.py) (tested against this
doc). Status honesty: `implemented` = running code today; `partial` =
mechanism exists, federation/scale not yet; `designed` = specified in the
linked doc, not built.

## The lever table

| Lever | Maximise / minimise | Metric that proves it | Mechanism in this infrastructure | Status |
|---|---|---|---|---|
| **Compute** | maximise verified throughput per credit | tokens/s, training steps/s per passport class, per credit | passports + claim matching (`coordination.py`); DiLoCo outer loop designed (pilot pending); per-class credit pricing | partial |
| **Memory hierarchy** | maximise useful capacity inside the memory wall | weights+KV+activations vs device GB; tokens resident per GB | per-class precision ladders, KV budgets, expert residency vs tiering (`hardware/*.yaml`, `OLMOE.md`) | partial |
| **Bandwidth** | maximise useful bytes per byte moved (HBM, unified fabric, WAN) | achieved GB/s vs spec; network bytes per token/experiment | quantization as bandwidth multiplier, prefix-cache reuse, delta-only transfers, interconnect-aware placement | designed |
| **Storage & reuse** | maximise reuse, minimise redundant bytes | hit rate; unique bytes per stored byte | content-addressed store, hash dedupe, git manifests + payload backends (`artifacts.py`) | partial |
| **Existing knowledge (papers, code, checkpoints)** | maximise prior work absorbed; never retrain what exists | lit-review coverage; % runs initialised from artifacts | local corpus + search indexes; federation designed (AgentRxiv generalised), provenance parents, pretrained masters as campaign starts | partial |
| **Data** | maximise gain per example | metric per 1k examples; dedup/contamination rate | preparation-stage artifacts, cheap-fleet preprocessing, distillation/synthetic data, hash-labelled datasets | partial |
| **Model architecture** | maximise target metric per active param & per GB/s | metric at fixed active-params/bandwidth budget | campaign stack dimension per target passport; per-class exports | designed |
| **Energy** | maximise metric per joule | joules per experiment / per 1M tokens | passport tok/s/W reporting, efficiency-weighted claims, idle work → efficient silicon | designed |
| **Time-to-result** | minimise wall-clock to validated gain | hours campaign-start → replicated gain; experiments/day | fixed-budget autoresearch, overlapping pipeline, work-stealing, prefix locality | partial |
| **Cost (credits)** | maximise metric per credit fleet-wide | metric points per credit; price per 1M tokens by class | credit ledger with quorum issuance (≥2 distinct verifiers ≠ subject, artifact-hash nullifiers, signed class table): early epoch multiplier + bounded market multiplier (protocol queue oracle); protocol-constant 100bps fee to a threshold-multisig treasury and a designed per-class price index linking venues (`credits.py`, `market.py`) | partial |
| **Privacy** | constraint: capability subject to data-class tier | workloads honoured at tier; ε where DP applies | tiers local→TEE (routing designed), sealed artifacts, DP noise, redaction (`privacy.py`, `PRIVACY.md`) | partial |
| **Trust & verification** | maximise confidence per verification credit | replication agreement; dispute rate | ≥2 replication, signed receipts/reputation, passport canaries (canaries designed), sortition review (designed) | partial |
| **Reuse & caching** | maximise work avoided | prefix-cache hit rate; avoided re-runs; dedupe ratio | engine prefix caches, artifact dedupe, results.tsv discipline (template in autoresearch/program.md; live writer pending), indexes | partial |
| **Exploration breadth** | maximise distinct stack variants tested per time | campaign matrix cells covered; dead-ends pruned once | parallel autoresearch across labs/dimensions; `results.tsv` memory | partial |
| **Participation & diversity** | maximise labs & hardware classes contributing | active passports per class; targets with ≥1 eval node | one-command node join (`node.py`), laptop-class profiles first-class, reputation+credit incentives | partial |

## How the levers interact (why one infrastructure, not fifteen tools)

- **Bandwidth × memory × compute** is the inference triangle: on the M4
  target, decode is bandwidth-bound, so quantization (memory lever) *is*
  the compute lever. The passport prices all three from one measured spec.
- **Storage × knowledge × reuse** is the anti-recompute lever: a paper, a
  cleaned dataset, a checkpoint delta, or a *failed* experiment recorded
  once is free forever to every lab that can find it — which is why
  indexing/search (`searchindex.py`) is infrastructure, not a feature.
- **Cost × time × energy** is the scheduling lever: the credit market's
  per-class prices + utilisation multiplier steer work to the fleet
  segment where metric-per-credit, metric-per-hour, and metric-per-joule
  are jointly best (cheap V100 training hours vs efficient M4 eval hours).
- **Privacy × everything**: data-class tiers constrain *which* levers may
  be pulled where (a `lab-private` corpus cannot chase the cheapest
  public compute), and `privacy.py` sealing/decryption is what lets
  storage, bandwidth, and replication levers operate on sensitive work
  without surrendering it.
- **Trust × exploration**: cheap verification (replication, canaries)
  is what lets the network explore *aggressively* — many labs trying
  radical variants in parallel — because bad results are caught by
  replication before they compound into the shared line.

## Worked mapping: V100-train → M4-infer campaign

| Lever | Pulled how, in this campaign |
|---|---|
| Compute | V100 FP16-AMP DiLoCo workers (cheap, abundant); M4s eval/serve |
| Bandwidth | deltas (small, infrequent) over WAN; exports (Q4 GGUF) sized for 273 GB/s decode |
| Storage & reuse | master safetensors stored once; per-class exports derived, deduped by hash |
| Existing knowledge (papers, code, checkpoints) | campaign starts from OLMoE master + lit-review artifacts; negative results recorded |
| Data | V100 fleet preprocesses/distils; dataset artifacts hash-labelled by class |
| Energy | training placed on cheap V100 joules; inference on efficient unified-memory joules |
| Time-to-result | train N+1 overlaps eval/serve N on M4 fleet |
| Cost (credits) | early V100 providers mint at epoch premium; M4 serving earns at M4 class price |
| Privacy | public corpus → any tier; lab-private data stays on owner hardware (tier 0/1) |
| Trust & verification | exports replicated on ≥2 M4-class nodes before promotion |

## Building order implied by the statuses

`designed` levers are the roadmap: bandwidth *measurement* (signed
benchmarks replacing spec tables), architecture search per target,
energy metering in passports. Everything `partial` moves to
`implemented` by the Phase 2/3 steps in `DISTRIBUTED.md` (node daemon,
Radicle sync, IPFS pinning, sortition review) and
`DISTRIBUTED_COMPUTE.md` §6 (canary earning, DiLoCo pilot, market-loop
closure) — the levers don't get new mechanisms, they get *connected*.
