"""The optimisation levers of the decentralised research infrastructure.

Specification: docs/LEVERS.md. This registry is the machine-readable form
of that taxonomy — tests/test_levers.py asserts every lever named here is
documented there, so the two cannot drift apart silently.

Each lever: what to maximise/minimise, the metric that proves it, the
infrastructure mechanism that pulls it, the modules involved, and an
honest status (implemented / partial / designed).
"""

from __future__ import annotations

__all__ = ["LEVERS", "lever_by_id", "lever_ids"]

# status: implemented | partial | designed
LEVERS: list[dict] = [
    {
        "id": "compute",
        "name": "Compute",
        "objective": "maximise verified FLOPs/token throughput per credit",
        "metric": "tokens/s and training steps/s per passport class, per credit spent",
        "mechanism": "hardware passports + node-side claim matching; DiLoCo outer loop designed (pilot pending); credits price capacity per class",
        "modules": ["coordination.py", "credits.py", "scripts/hardware_probe.py"],
        "status": "partial",
    },
    {
        "id": "memory",
        "name": "Memory hierarchy",
        "objective": "maximise useful capacity within the target's memory wall",
        "metric": "weights+KV+activations fit vs device GB; tokens resident per GB",
        "mechanism": "per-class precision ladders (BF16/FP8/Q6/Q4), KV-cache budgeting, expert residency vs tiering per class",
        "modules": ["hardware/*.yaml", "docs/HARDWARE.md", "docs/OLMOE.md"],
        "status": "partial",
    },
    {
        "id": "bandwidth",
        "name": "Bandwidth",
        "objective": "maximise bytes-useful-per-byte-moved (HBM, unified, fabric, WAN)",
        "metric": "achieved GB/s vs spec; network bytes per experiment/token",
        "mechanism": "quantization as bandwidth multiplier, prefix-cache reuse, delta-only checkpoint transfer, LAN-vs-WAN placement by passport interconnect",
        "modules": ["scripts/hardware_probe.py", "docs/HARDWARE.md"],
        "status": "designed",
    },
    {
        "id": "storage",
        "name": "Storage & reuse",
        "objective": "maximise reuse, minimise recompute and redundant bytes",
        "metric": "cache/artifacts hit rate; bytes stored per unique content hash",
        "mechanism": "content-addressed store with dedupe by hash; git manifests + IPFS-style payloads; checkpoint/dataset artifacts reused across campaigns",
        "modules": ["artifacts.py", "docs/DISTRIBUTED.md"],
        "status": "partial",
    },
    {
        "id": "knowledge",
        "name": "Existing knowledge (papers, code, checkpoints)",
        "objective": "maximise prior work absorbed per experiment; never train from scratch what exists",
        "metric": "lit-review coverage; fraction of runs initialised from artifacts vs scratch",
        "mechanism": "local corpus + search indexes; federation designed (AgentRxiv generalised), parent-artifact provenance chains, pretrained master checkpoints as campaign starting points",
        "modules": ["discovery.py", "searchindex.py", "app.py", "tools.py"],
        "status": "partial",
    },
    {
        "id": "data",
        "name": "Data",
        "objective": "maximise metric gain per example (quality/curriculum over quantity)",
        "metric": "metric improvement per 1k examples; dedup/contamination rate",
        "mechanism": "data-preparation stage artifacts, cheap-fleet preprocessing, distillation/synthetic data from teacher exports, data-class-labelled datasets by hash",
        "modules": ["agents.py", "tools.py", "docs/CAMPAIGNS.md"],
        "status": "partial",
    },
    {
        "id": "architecture",
        "name": "Model architecture",
        "objective": "maximise target-class metric per active parameter and per GB/s",
        "metric": "metric at fixed active-params and fixed target bandwidth budget",
        "mechanism": "campaign stack dimension: MoE sizing, vocab, layers, context — searched per target passport, exported per class",
        "modules": ["artifacts.py", "docs/CAMPAIGNS.md", "docs/OLMOE.md"],
        "status": "designed",
    },
    {
        "id": "energy",
        "name": "Energy",
        "objective": "maximise metric per joule",
        "metric": "joules per experiment / per 1M tokens (passport-measured where possible)",
        "mechanism": "passport efficiency reporting (tok/s/W), efficiency-weighted claim scoring, idle-capacity scheduling onto efficient silicon (Apple unified vs datacenter)",
        "modules": ["coordination.py", "docs/HARDWARE.md"],
        "status": "designed",
    },
    {
        "id": "time",
        "name": "Time-to-result",
        "objective": "minimise wall-clock to a validated improvement",
        "metric": "hours from campaign start to replicated metric gain; experiments/day",
        "mechanism": "fixed-budget autoresearch loops, overlapping pipeline (train N+1 while target evals N), work-stealing claims, prefix-cache locality",
        "modules": ["mlesolver.py", "docs/AUTORESEARCH.md", "coordination.py"],
        "status": "partial",
    },
    {
        "id": "cost",
        "name": "Cost (credits)",
        "objective": "maximise metric per credit across the whole fleet",
        "metric": "metric points per credit; price per 1M tokens by hardware class",
        "mechanism": "credit ledger with quorum issuance (>=2 distinct verifiers != subject, artifact-hash nullifiers, signed class table), early-provider epoch multiplier and bounded utilisation market multiplier (protocol queue oracle); protocol-constant 100bps fee to a threshold-multisig treasury and a designed per-class price index linking venues",
        "modules": ["credits.py", "market.py", "docs/DISTRIBUTED_COMPUTE.md"],
        "status": "partial",
    },
    {
        "id": "privacy",
        "name": "Privacy",
        "objective": "maximise capability subject to data-class constraints (constraint, not tradeable)",
        "metric": "fraction of workloads kept at required tier; epsilon where DP applies",
        "mechanism": "data-class routing designed, sealed artifacts, DP noise, secure aggregation (designed), TEE tiers, prompt redaction",
        "modules": ["privacy.py", "docs/PRIVACY.md"],
        "status": "partial",
    },
    {
        "id": "trust",
        "name": "Trust & verification",
        "objective": "maximise confidence per verification credit spent",
        "metric": "replication agreement rate; disputes resolved",
        "mechanism": ">=2-node replication, signed receipts/reputation, passport canaries (canaries designed), sortition review (designed)",
        "modules": ["reputation.py", "identity.py", "docs/GOVERNANCE.md"],
        "status": "partial",
    },
    {
        "id": "reuse",
        "name": "Reuse & caching",
        "objective": "maximise work avoided by reuse (prefixes, checkpoints, indexes, results)",
        "metric": "prefix-cache hit rate; avoided re-runs via results memory; dedupe ratio",
        "mechanism": "engine prefix caching (vLLM APC/SGLang Radix/llama.cpp), artifact hash dedupe, results.tsv discipline (template in autoresearch/program.md; live writer pending), local search indexes",
        "modules": ["artifacts.py", "searchindex.py", "docs/OLMOE.md"],
        "status": "partial",
    },
    {
        "id": "exploration",
        "name": "Exploration breadth",
        "objective": "maximise distinct stack variants tested per unit time across the fleet",
        "metric": "campaign cells covered (train x target x dimension); dead-ends pruned",
        "mechanism": "parallel autoresearch across labs (different labs, different dimensions), campaign matrix cells, negative-results recording prevents re-exploration",
        "modules": ["artifacts.py", "docs/AUTORESEARCH.md", "docs/CAMPAIGNS.md"],
        "status": "partial",
    },
    {
        "id": "participation",
        "name": "Participation & diversity",
        "objective": "maximise labs/hardware classes contributing (coverage of the matrix)",
        "metric": "active passports per class; target classes with >=1 eval node",
        "mechanism": "one-command node join (node.py doctor/init), capability routing, reputation/credit incentives, laptop-class profiles as first-class citizens",
        "modules": ["node.py", "scripts/hardware_probe.py", "hardware/*.yaml"],
        "status": "partial",
    },
]


def lever_by_id(lever_id: str) -> dict:
    for lever in LEVERS:
        if lever["id"] == lever_id:
            return lever
    raise KeyError(f"unknown lever {lever_id!r}")


def lever_ids() -> list[str]:
    return [lever["id"] for lever in LEVERS]
