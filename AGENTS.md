# AGENTS.md — instructions for coding agents working in this repo

## Always use uv

This project uses [uv](https://docs.astral.sh/uv/) for Python versions,
environments, and dependencies. **Do not use `pip`, `python -m venv`, or
global/system Python directly.**

- One-time setup (creates `.venv` from `pyproject.toml`, respects
  `.python-version` = 3.13):
  ```bash
  uv sync
  ```
- Run anything Python:
  ```bash
  uv run python3 ai_lab_repo.py --yaml-location experiment_configs/OLMoE_agentlab.yaml
  uv run python3 -c "..."
  ```
- Run tests:
  ```bash
  uv run pytest -q
  ```
- Add a dependency (updates `pyproject.toml` + lockfile — `pyproject.toml`
  is the source of truth, `requirements.txt` mirrors it):
  ```bash
  uv add <package>          # runtime dep
  uv add --dev <package>    # dev/test dep
  ```
- Ad-hoc one-off tool/package without touching the project:
  ```bash
  uv run --with <package> <command>
  uv pip install <package>  # only inside the uv-managed env (.venv)
  ```
- Compile/syntax check: `uv run python3 -m compileall -q .`

Rules:

- Never run bare `python`/`pip`/`pip install ...` or create venvs by hand —
  always go through uv (`uv run ...`, `uv add ...`, `uv pip install ...`).
- There is no `python` binary guaranteed; use `python3` via `uv run`.
- Keep `pyproject.toml`/`uv.lock` and `requirements.txt` in sync when
  changing dependencies (regenerate requirements from pyproject, don't
  hand-freeze). Python range: 3.12–3.13 (see `requires-python`).
- CI installs only light test deps; the full local env is `uv sync`.

## Project notes

- Entry point: `python3 ai_lab_repo.py --yaml-location <config.yaml>`
  (only CLI flag is `--yaml-location`; models are YAML keys like
  `llm-backend`). See `experiment_configs/` (`MATH_agentlab.yaml`,
  `MATH_agentrxiv.yaml`, `OLMoE_agentlab.yaml`).
- LLM backends go through `inference.query_model()`; local
  OpenAI-compatible servers (OLMoE via vLLM/SGLang/llama.cpp) use the
  `local/...` model prefix + `OLMOE_BASE_URL` env — see `docs/OLMOE.md`
  and `scripts/serve_olmoe_*.sh`.
- Keep the star-import surface stable (`from utils import *` is injected
  into LLM-generated code) and the `query_model` signature unchanged.
- Tests live in `tests/` (mocked, no network/API keys); run with
  `uv run pytest -q` before committing.
- Phase 0/1 decentralisation primitives implemented + tested; not yet
  wired into the live workflow or a network transport (see
  `docs/REVIEW.md`): `identity.py`
  (Ed25519 lab keys, encrypted key custody), `artifacts.py`
  (content-addressed signed artifact store + task/run schemas),
  `coordination.py` (hash-chained claim/lease ledger + hardware
  passport matching), `sandbox.py` (scrubbed subprocess execution),
  `discovery.py` (signed announcement log), `reputation.py`
  (replication comparison + signed receipts), `searchindex.py`
  (local BM25 + federated merge), `node.py` (`agentlab node`
  init/doctor/passport/status CLI), `credits.py` (compute-credit
  ledger: early-provider epoch multiplier + bounded market
  multiplier; design in `docs/DISTRIBUTED_COMPUTE.md` incl.
  distributed training/inference survey), `market.py` (sealed-bid
  Vickrey procurement auctions, batch double auctions, per-class AMM
  pools), `distributed_ledger.py` (deterministic merge-replay of
  ledger segments + cosigned checkpoints + equivocation proofs —
  no blockchain), `privacy.py` (sealed
  artifacts to X25519 lab keys bound to Ed25519 identity, DP-noise
  helpers, prompt redaction; spec in `docs/PRIVACY.md` — data-class
  tiers: local → LAN → trusted peers → attested TEE → public, with
  client-side redaction before any remote tier), `baseline.py`
  (decentralised source of truth: versioned baseline suites pinned
  by hash, median-aggregated reference measurements, signed
  graduation/promotion records + registry root; `docs/BASELINE.md`).
  Governance: `docs/GOVERNANCE.md`.
- Autonomous experiment loops follow the autoresearch concept
  (`docs/AUTORESEARCH.md`, template in `autoresearch/program.md`): one
  candidate file, fixed time budget, fixed metric, `results.tsv`
  keep/discard/crash logging, git advance/reset. Never edit the eval
  harness to improve the metric.
- Long-term architecture is decentralised/collaborative
  (`docs/DISTRIBUTED.md`): prefer signed, content-addressed artifacts
  over in-memory shared state, pickles, or CWD-relative files; new code
  should be stage-decoupled so any node can run any stage.
- The design is hardware-centered (`docs/HARDWARE.md`): run
  `uv run python3 scripts/hardware_probe.py` to get this machine's
  passport (reference machine: Apple M4 Pro 48 GB unified memory —
  Metal/MLX/llama.cpp, no CUDA). Profiles live in `hardware/`; never
  assume CUDA, FP8 tensor cores, or discrete VRAM unless the passport
  proves it (e.g. A100/SM80 has no FP8 tensor cores).
