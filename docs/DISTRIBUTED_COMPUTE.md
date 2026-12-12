# Distributed training, distributed inference & the compute-credit market

Three coupled mechanisms the network needs, and what already exists to build
on (researched Dec 2026):

1. **Distributed training** — train across many labs' hardware.
2. **Distributed inference** — serve models from the swarm, not one server.
3. **Ledger + market** — labs *earn* inference credits by providing verified
   compute; the earlier they provide, the more credits they mint; a bounded
   market mechanism regulates mint/spend prices. Implemented in
   [`credits.py`](../credits.py); this doc is its specification.

## 1. Distributed training — it exists, in four shapes

| Shape | Examples | Mechanism | Internet-fit |
|---|---|---|---|
| **DiLoCo-style decentralised training** | [Hivemind](https://github.com/learning-at-home/hivemind) (Learning @ Home, PyTorch, volunteer-scale), Google DiLoCo paper | Each worker trains locally for *k* steps, then a slow outer optimiser (Nesterov/Adafactor) averages the deltas. Infrequent communication ⇒ tolerates high latency and heterogeneity; stragglers just contribute fewer local steps. | **Best fit for a volunteer/lab swarm.** Deltas are artifacts; averaging is a rotating, verifiable role (any node can recompute the average from the delta hashes). |
| **Pipeline volunteer fine-tuning** | [Petals](https://github.com/bigscience-workshop/petals) (blocks of a large model hosted by volunteers, BitTorrent-style DHT routing; inference *and* LoRA fine-tuning) | Model split block-wise across peers; activations flow peer→peer. | Great when the model fits *nowhere locally*; latency per token is high, capacity is enormous. |
| **RL / training swarms** | [Gensyn RL Swarm](https://github.com/gensyn-ai/rl-swarm) (open-source RL training over the internet), [Prime Intellect](https://github.com/PrimeIntellect-ai/prime) (pooled GPU compute + RL environments + distributed-training infra) | Rollouts/episodes distributed across contributors; centralised-weight updates or swarm algorithms; verification via re-execution/spot checks. | Fit for RL-style autoresearch at scale; heavier operational surface. |
| **Classic cluster training** | PyTorch DDP/FSDP, DeepSpeed — *not* decentralised | Tight synchronisation over NVLink/RDMA fabrics. | Intra-datacenter only. In passport terms: a single node advertising a multi-GPU fabric (`HARDWARE.md`). |

### How AgentLab uses DiLoCo (the outer loop *is* our artifact loop)

```
global checkpoint artifact C0 (content hash, in git/IPFS)
  ├─ lab A (M4 passport): local steps sized to budget by passport tok/s
  │     -> delta artifact ΔA   (signed ExperimentRun + checkpoint hash)
  ├─ lab B (5090): local steps -> ΔB
  └─ lab C (A100): local steps -> ΔC
aggregator (rotating, any lab): C1 = outer_average(C0, ΔA, ΔB, ΔC)
  -> publish C1 artifact + results.tsv row (fixed metric on fixed eval)
  -> replication: one node re-evaluates C1's metric; mismatch = dispute
```

- **Compute-normalised local steps:** the task envelope says wall-clock
  budget; each passport converts budget → local steps via its measured
  throughput, so fast and slow hardware contribute comparable *epochs*,
  not comparable step counts (DiLoCo's whole point).
- **Deltas leak data** (gradient inversion): private datasets ⇒
  secure aggregation or TEE aggregators; public tasks don't care.
- **Small-scale first:** autoresearch candidates are usually minutes of
  training; DiLoCo is for when a winning candidate *graduates* — the
  local-first loop (`AUTORESEARCH.md`) remains the default.

## 2. Distributed inference — three modes, pick by latency class

| Mode | Examples | Latency | Throughput | Use here |
|---|---|---|---|---|
| **Replicated single-node** (whole model per node, data-parallel across swarm) | OLMoE on each lab node via vLLM/SGLang/llama.cpp (`OLMOE.md`, `scripts/`) | lowest | scales linearly with nodes; work-stealing claims | bulk of agent steps; the default |
| **Cluster-parallel** (one logical model, many devices) | [Exo](https://github.com/exo-explore/exo) (distributed inference across your *own* Apple devices/LAN), llama.cpp RPC layer-splitting, vLLM/SGLang multi-node (datacenter) | medium (LAN) | one big context, one big model | a model that fits no single node but fits your lab (Exo on a Mac cluster) |
| **Volunteer-pipeline / marketplace** | Petals (blocks across the internet), Bittensor inference subnets (e.g. Chutes SN64), io.net/Akash-hosted endpoints | highest | huge aggregate capacity | overflow capacity; models > any member's RAM; price-discovered via the credit market (§3) |

Notes:

- **MoE across the internet is a research topic, not a product:** routing
  tokens to remote experts per layer pays a network hop per expert call.
  Practical today: replicate the whole OLMoE (7B total fits most passports)
  and data-parallel it; expert parallelism stays a datacenter-fabric
  feature (`OLMOE.md` §4).
- **Speculative decoding and prefix caching multiply swarm value:** n-gram
  drafts are free on every mode; prefix cache locality argues for pinning a
  lab's recurring agent session to the same replicas (routing hint in the
  claim record).
- Every mode presents the same OpenAI-compatible shape to `inference.py`;
  the backend label in provenance records which mode served the tokens
  (needed for honest credit minting, §3).

## 3. The credit ledger & market

Goal restated: *if you provide compute, you later get inference; the
**earlier** you provide compute, the **more** inference credits you get;
a market mechanism regulates the exchange.* Implemented in
[`credits.py`](../credits.py) (`CreditLedger`, hash-chained signed JSONL —
same pattern as `reputation.ReceiptLedger`; syncs like the announcement
log; checkpoint roots anchor into git/Radicle commits. No blockchain.)

### 3.1 Earning — only for verified work (quorum issuance)

Credits mint **only** against verification, never for self-reported effort.
Target issuance design (the protocol the parallel `credits.py` work
implements; where a piece has not landed in-tree yet it is specified
here, not claimed as running):

- **Quorum issuance, not a single verifier.** An earn needs ≥2 distinct
  verifiers — an issuer plus cosigners — every one of them ≠ the subject
  (the lab being credited). A colluding pair can no longer mint alone
  by choosing every money-creating input, because each additional
  verifier is a distinct signed attestation that can be audited and
  slashed (see §3.9 on blind cosigning).
- **Artifact-bound, single-use references.** `reference` is a 64-hex
  content hash of the verification artifact (run hash / receipt / canary
  id), consumed exactly once: replay keeps a nullifier set, so the same
  artifact cannot mint twice.
- **Amount caps per work kind.** Each work kind (inference tokens,
  training/labour seconds, capacity-hours) has a protocol-constant cap
  on the mintable amount per earn; replay enforces the cap even if an
  issuer asserts more.
- **Hardware factor from a signed class table.** `hardware_factor` is
  looked up from a signed per-class benchmark table (passport bandwidth
  ÷ reference 273 GB/s M4-Pro for capacity-time), not an issuer-supplied
  number. Token work carries factor **1.0** by design — faster hardware
  wins by *volume per hour*, not a per-token windfall.
- **Timestamp validity window.** `ts` is accepted only inside a window
  against genesis/checkpoint time (§3.7, §3.9), so backdating to genesis
  cannot lock in an epoch multiplier or win replay ordering.

Verification evidence per work kind:

- inference tokens: spot-checks (canary prompts with known answers) +
  replication sampling — a node claiming tokens it didn't produce fails
  canaries and loses claim priority;
- training/experiment seconds: the replicated `ExperimentRun` + receipt
  (`reputation.py`) a node already produces in the autoresearch loop;
- capacity provision: passport canary benchmarks, re-run periodically
  (canary benchmarks are designed-not-built — passport fields such as
  `benchmark_tok_s` are self-attested until canary-verified; see
  `scripts/hardware_probe.py`).

Reference units (before multipliers): 1 credit-base per 1k tokens
(inference/training) or per hour (capacity-time × hardware factor).

### 3.2 Early-provider premium (the “earlier = more” rule)

```
epoch_multiplier(t) = 1 + A · exp(−age_days(t) / τ)      A=2, τ=180d
genesis: 3.00×   +180d: ~1.74×   +360d: ~1.27×   +720d: ~1.04×
```

Rationale: at genesis compute is scarce and every early node de-risks the
network; as supply grows the same hour is worth less *as an incentive*,
so the premium decays to the neutral 1.0× floor (never below — providing
compute always earns). Sybil guard: the premium is per *verified unique
passport + reputation tenure*, capped by replication-verified volume, so
spinning up fake early identities to farm the multiplier fails the
verification in §3.1.

Honesty note (from `MARKET_REVIEW.md`): read literally on a calendar,
a 2024 genesis makes the premium already ~1.04× by late 2026 — the
"early" window would be mostly spent before most labs arrive. The
target reframing is that the premium decays with **network age in
checkpoint time** (age measured against the ledger's checkpoint clock,
not wall-clock backdating), and `{A=2, τ=180d, genesis}` above are a
**protocol-constant set**, not laws of nature: they are governance-set
constants, and changing them is a schema/param-epoch migration with
grandfathering — never a silent edit to module globals replayed over
all history.

### 3.3 Market regulation (bounded, counter-cyclical)

```
market_multiplier(u) = clamp(0.5 + 1.5·u, 0.5, 2.0)   u = queue utilisation ∈ [0,1]
```

- Network saturated (u→1): mint rate ↑2× (supply is rewarded exactly when
  scarce) *and* inference prices in credits rise (demand is rationed).
- Network idle (u→0): mint cools to 0.5×; nobody farms credits into a void.
- Bounds are protocol constants, versioned like schemas — a lab pinning
  `agentlab-credit/1` knows the regulation knobs never move silently.
- **Utilisation is protocol-measured, not issuer-asserted** (target
  design): `u` comes from a protocol queue oracle over the signed
  claim/queue ledger, not a number the minting verifier supplies. An
  issuer who can simply assert `u=1.0` controls the mint rate; under
  the oracle, hot/cold readings are derived from the same replicated
  queue evidence every lab can recompute.

Plus two flow controls:

- **Protocol fee — a replay constant, not a per-record choice.**
  Replay applies a protocol-constant **100 bps (1%)** fee on
  spends-to-a-lab, regardless of any `fee_bps` field recorded on the
  spend; per-record fee fields are ignored by replay, so a crafted
  `fee_bps=0` spend cannot route around the fee. The treasury is a
  **threshold multisig of guardian labs** whose derived lab ids *are*
  the treasury identity (fixing the unspendable `lab:treasury`
  literal), and the fee budget (what the pool funds: verifier and
  replicator payments) is published.
- **Expiry in FIFO lots, default 365d.** Earns expire as FIFO lots
  (oldest lots spent/expired first) with a default 365-day life —
  demurrage against dragon-hoarding; the early premium comes from the
  multiplier, which is earned at mint time and doesn't need infinite
  shelf life. (The earlier non-FIFO expiry and far-future-`ts`
  mass-expiry defects are recorded in `MARKET_REVIEW.md`.)

### 3.4 Spending & anti-gaming

- Balance = replay of the signed ledger; spend > balance is rejected at
  issue time (`InsufficientCreditsError`).
- **No self-payment** (wash trading rejected — you cannot mint yourself
  volume by “buying” your own inference).
- Spends name a reason + counterparty; the serving node's tokens are
  themselves earnable/spot-checkable by the payer side (both sides have
  evidence).
- Cross-fork double-spends are detectable by replay divergence; remedy is
  reputation slashing per `GOVERNANCE.md`, not consensus machinery.

### 3.5 Worked example

1k-token units, A=2, τ=180d, neutral market (u=0.5 ⇒ 1.25×):

| Lab | When | Work | Base | ×epoch | ×market | Credits |
|---|---|---|---|---|---|---|
| Early M4 lab (day 0) | genesis | 100k inference tokens | 100 | 3.00 | 1.25 | **375** |
| Same work, day 720 | mature | 100k inference tokens | 100 | 1.04 | 1.25 | **130** |
| 5090 capacity, day 0, hot queue | genesis, u=1 | 1 h × factor 6.56 | 6.56 | 3.00 | 2.00 | **39.4** |

Spend: 375 credits ≈ 300k tokens at the genesis-era price (1 credit per
800 tokens at u=0.5) — earlier provision literally buys ~3× the later
inference. As utilisation rises, both earn-rates and prices move together,
which is the regulation doing its job.

### 3.6 Market microstructure: an (as-)optimal market for everything

Credits (§3.1–3.6) are the currency; *allocation* needs markets per
resource type. There is provably no single mechanism that is optimal for
everything — Myerson–Satterthwaite: truthfulness (IC), budget balance,
and voluntary participation cannot all hold in bilateral trade — so each
resource gets the mechanism whose sacrificed property matters least
there. Implemented in [`market.py`](../market.py); settlement always via
`credits.py` (auction id recorded as the spend reason/reference).

| Resource | Mechanism | Why this one | Sacrifices |
|---|---|---|---|
| Tasks: experiment runs, replication jobs, eval/export jobs | **Sealed-bid procurement (Vickrey reverse) auction** — commit (hash of price+nonce), reveal, lowest eligible bid wins, pays second price capped at reserve. **Deposits enforced**: bids escrow a slashable deposit (recorded in-module with slashable lists); non-reveal or non-delivery slashes it, and settlement happens only via `settle_on_delivery` after a verified delivery receipt | Dominant-strategy truthful for sellers (bid your true cost); sealed bids stop bid-shading/front-running; reserve = buyer's max | budget balance (buyer pays information rent = second price) |
| Inference tokens (fungible flow) | **Periodic batch double auction**, uniform clearing price — **signed, escrowed orders** with deadlines, **owner-level self-trade exclusion** (all of an owner's labs/orders, not just one key), and **min-lot price formation** (dust orders cannot pin the clearing price) | Budget-balanced, fair (one price), handles many small buyers/sellers; batching also thins manipulation vs continuous trading | exact truthfulness (approx. under competition) |
| Capacity in a hardware class (forward hours) | **Constant-product AMM per class** (`ClassPool`: credits ↔ class units) with **`min_out` + deadline** on swaps and **LP shares** (transferable claims + withdrawal), so LPs — not nobody — carry inventory risk explicitly | Always liquid in thin early markets where an order book sits empty; price automatically rises with utilisation — the §3.3 regulation becomes a curve, not an admin knob | price precision (slippage); LPs carry inventory risk |
| Storage pinning (GB-months × replication factor) | Procurement auction per epoch (bid: price/GB-month at replication k, diverse-provider constraint) | Verifiable delivery (hash checks on retrieval) + reputation makes defaulting expensive | — |
| Bandwidth / transfer | Bundled into compute-task auctions (combinatorial XOR bids: train+transfer+eval as one package price) or AMM units | Bundling internalises the WAN cost into the bid instead of surprising the buyer | combinatorial winner determination is NP-hard in general — keep bundles small (≤3 components) and goods-divisible |
| Verification & review labour | Procurement auctions paid from the treasury fee pool (§3.3) | Verification is a public good; funding it from the 1% fee aligns payer (network) with beneficiary (everyone) | treasury governance of fee rate |
| Data / papers / bounties | Bounty auctions (lit-review, data-prep, red-team tasks as procurement auctions); licence priced per artifact | Turns “existing knowledge” (LEVERS) into a priced task flow instead of goodwill | quality scoring needs the replication/receipt machinery |
| Forward capacity (book epoch-hours ahead) | AMM + reservation premium: selling future class-hours early is exactly the early-provider epoch multiplier (§3.2) expressed as a forward price | Early supply de-risks the network and is paid for as such | delivery risk (mitigated: credits mint only on verified delivery) |

Regulation shared by all venues:

- **Sealed/commit–reveal bids** everywhere price is bid — no front-running
  of visible orders; reveals are hash-checked (`SealedBidAuction.reveal`).
- **Per-class price bands — designed, not implemented.** Target: an
  epoch's clearing/AMM price may move only ±x% vs the class index
  (VWAP of recent trades) — circuit-breaker halts the epoch for review
  instead of letting a whale (or a bug) set prices. Kept in this table
  as *designed* honestly: no band enforcement runs today.
- **Class price index — the linking mechanism (designed).** One
  protocol class index (credits per class-unit, derived from the signed
  benchmark class table and recent venue trades) is meant to link the
  venues: task reserves, double-auction clearing and AMM seeding are
  all initialised/banded against it. **Status: designed — venues are
  currently independent** (task reserves are buyer-arbitrary, AMM
  pools creator-seeded), and `1 credit ≈ 800 tokens` in §3.5 is an
  asserted example rate, not a computed index value.
- **Deposits, enforced and slashable.** Auction bids/orders escrow
  deposits recorded in-module (with slashable lists); non-reveal and
  non-delivery slash them. Deposit *records/enforcement* is in-module
  target design; actual custody/slashing proceeds still depends on
  staked lab identities landing beyond the module (residual, see
  `MARKET_REVIEW.md` resolution round 2) — free throwaway identities
  cannot be made stake-bearing by code alone.
- **No self-trades/wash trading** (enforced in matching — now at owner
  level for double auctions — and in `credits.issue_spend`); collusion
  detection via bid-pattern audits on the signed ledger (all bids are
  attributable artifacts).
- **Treasury as market maker of last resort**: the fee pool (§3.3) buys
  idle capacity at the floor multiplier and sells scarce capacity at the
  cap — the same bounded counter-cyclical policy as §3.3, expressed as
  inventory instead of mint rates. The two dials are one policy.
- **Settlement finality is scientific, not financial**: a won auction
  pays only via `settle_on_delivery`, after a *verified delivery
  receipt* (replication receipt / canary pass), so a provider cannot
  win price and fail delivery without losing the escrowed deposit
  *and* reputation. Defaults are priced by the ledger.

### 3.7 Distributed ledger: replication without a blockchain

The market (§3.6) needs one ledger every lab can verify — without
becoming a token/chain (§3.8). The mechanism is implemented in
[`distributed_ledger.py`](../distributed_ledger.py), in four pieces:

1. **Segmented signed ledgers (keep what exists).** Each lab's
   `CreditLedger` is a single-writer hash-chained segment: within a
   segment, double-spends are impossible by construction (balance is
   replay-checked at issue). Segments sync like the announcement log —
   dedupe by `record_hash`, verify signature+hash on receipt.
2. **Deterministic merge-replay (convergence without consensus).**
   Global state is *derived*, never voted on: replicas holding the same
   entry set sort by `(ts, record_hash)` and replay earn/spend/fee
   rules identically (`merge_entries`). A forked double-spend loses
   deterministically on every replica — the later spend in replay
   order finds insufficient balance and is invalid. Same inputs ⇒
   same balances, same merkle root, on every honest node. (CRDT-shaped:
   commutative, idempotent, convergent.)
3. **Witnessed checkpoints (accountability, not consensus).** Labs
   periodically sign `(height, merkle_root)` checkpoints over their
   merged view and cosign each other's — transparency-log witnessing.
   A k-of-n distinct-cosigner checkpoint cannot be quietly rewritten;
   two roots signed by one lab at one height are a self-contained
   **equivocation proof** (`detect_equivocation`) feeding reputation
   slashing (`GOVERNANCE.md`). Cosigning is verification, not blind
   signing: a cosigner must first recompute/verify the root against
   its *own* merged view before signing it (§3.9).
4. **External anchoring (timestamping, optional).** A checkpoint root
   anchors into git (today: federation repo commit) or a public chain
   (tomorrow) via `make_anchor`. This buys public timestamp/existence
   proofs without importing token trust or consensus costs.

Why not a blockchain? It would solve ordering by making every lab run
consensus and pay for it in latency/fees/token exposure — to protect a
ledger whose entries are already signed, replicated, and replay-checked.
The known gap is *equivocation before detection* (a lab can fork its
segment until checkpoints catch it) and *censorship by non-propagation*
(mitigated by k-replication and pinning duties). **Graduation trigger:**
if participation becomes permissionless-anonymous at high value, replace
cosigned checkpoints with a BFT validator epoch (threshold-signed
checkpoints, reputation/stake-weighted set — the Bittensor-shaped
option of §3.6). Entry formats and replay rules carry over unchanged;
only who may checkpoint changes.

### 3.8 What this deliberately is not

- **Not a token.** No chain, no emission schedule to speculate on, no
  external market to crash. Credits are an internal accounting unit
  anchored by signed ledgers + git checkpoints (see `DISTRIBUTED.md` §6).
  If a community later wants external settlement, it settles *against*
  this ledger instead of replacing it.
- **Not payment for unverified claims.** Every credit traces to a
  verification artifact (`reference` field: run hash / receipt / canary id).
- **Not a salary.** It prices *verified compute*, nothing else — writing a
  great paper earns reputation (`reputation.py`), which gates review
  sortition; credits buy FLOPs/tokens. Keeping the two ledgers separate
  stops money from buying scientific standing.

### 3.9 Ordering & finality: what "settled" means

Deterministic merge-replay (§3.7) gives convergence, but recipients
still need a protocol answer to *"when am I safe to deliver?"* Target
rules:

- **Finalized checkpoint sets define settlement-grade replay.** Only
  entries included in a finalized checkpoint set (a checkpoint root
  cosigned per §3.7) are settlement-grade; **pending spends outside
  any finalized checkpoint are excluded** from settlement-grade replay
  and carry no delivery guarantee yet. Providers deliver work against
  finalized spends (or accept pre-finality exposure explicitly,
  subject to per-lab exposure caps).
- **`replay_now` windows.** Settlement replay is taken as of an
  explicit `now`/checkpoint-time window, not "max `ts` in the set" —
  so one far-future-dated earn cannot expire everyone else's lots or
  reorder history (see `MARKET_REVIEW.md` M2/High). Ordering for
  settlement follows checkpoint sequence, not claimant-asserted `ts`
  (which is window-checked per §3.1).
- **Cosigning requires verifying the root.** A cosigner signs a
  checkpoint root only after verifying it against its own merged view
  (same entry set ⇒ same root); blind cosigning of a handed-in root
  is a protocol violation, not witnessing. This is what makes a
  k-of-n checkpoint worth delivering against.

## 4. Privacy & cross-hardware portability

Training on one set of hardware and inferring on another, serving
others, and keeping prompts/data/deltas private are specified in
[`PRIVACY.md`](PRIVACY.md): data-class tiers (local → LAN → trusted peers →
attested TEE → public), sealed artifacts + DP helpers (`privacy.py`),
secure aggregation / DP-SGD / split-learning options for DiLoCo deltas,
and the master-checkpoint → per-target export pipeline
(`artifacts.make_export_manifest`, one signed export + target-class
eval per hardware class).

## 5. Campaigns: the unit that binds training pool → inference target

A campaign (`agentlab-campaign/1`) fixes a model, a training pool, and a
*target hardware class* whose device is the ground-truth metric — the
worked V100-train/M4-infer example and the fleet-maximisation rules are
in [`CAMPAIGNS.md`](CAMPAIGNS.md).

## 6. Build order from here

1. **Inference earning via spot-checks** — canary suite over OpenAI-compat
   backends (known-answer prompts per passport class); wire minting into
   `inference.query_model` provenance. *(next)*
2. **DiLoCo pilot** — two labs, one small model, delta artifacts +
   rotating aggregator; metric via the existing replication path.
3. **Market loop closure** — node daemon prices inference by class +
   utilisation, spends/earns through `credits.py` end-to-end in a
   two-lab run; tune A/τ/bounds from the `results.tsv` of that run.
