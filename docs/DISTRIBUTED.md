# Fully collaborative & decentralised Agent Laboratory — design

Goal: **no central server, no single orchestrator, no single database.**
Any number of labs (a laptop, a university cluster, a volunteer swarm)
collaborate on research at every stage, and the system gets *better*, not
slower, as it grows. This document is the target architecture and a phased
roadmap starting from the current codebase (`ai_lab_repo.py`,
`agents.py`, `mlesolver.py`, `papersolver.py`, `tools.py`, `inference.py`,
`app.py`/AgentRxiv).

Three principles:

1. **Artifacts, not processes.** Stages don't call each other in-memory;
   they produce signed, content-addressed artifacts (papers, plans, datasets,
   experiment runs, reviews) that any node can fetch, verify, and build on.
2. **Forks are the collaboration primitive.** A lab forks a research line,
   improves it, and merges back via review — exactly like this repo's fork
   model, generalized to research artifacts. Divergence is normal, not failure.
3. **Trust through replication, not authority.** Results are believed because
   independent nodes re-ran them and got the same metric — not because a
   central server said so.

## 1. Core building blocks (stage-independent)

| Block | What | Why / scale property |
|---|---|---|
| **Node identity** | Ed25519 keypair per lab/node (`agentlab node init`); every artifact signed. Optional DID/institutional anchor for reputation portability. | Sybil resistance starts as web-of-trust (institutions vouch for labs); no central registry to capture. |
| **Artifact model** | One schema family: `Paper`, `Plan`, `DatasetRef`, `ExperimentRun`, `CodeCandidate`, `Interpretation`, `Review`, `Task`. Each = JSON manifest + payloads, addressed by `sha256` of canonical content, carries author, parents (provenance, W3C PROV-style), timestamp, licence. | Content addressing = deduplication and tamper-evidence for free; identical artifacts from two nodes are the *same* artifact. |
| **Transport (tiered)** | Tier 1 (MVP, zero infra): **git federation** — each lab is a git repo; artifacts are files; collaboration = fork/PR/remote. Tier 2: **libp2p gossipsub topics** per research question (`agentlab/<topic-id>`) for live announcements; **IPFS/S3-compatible content storage** for large payloads (checkpoints, datasets, logs); DHT for peer discovery. | Git tier works today, with GitHub/GitLab/self-hosted treated as dumb mirrors — no tier requires trusting an operator. |
| **Task claiming** | Experiments/tasks are announced as signed tasks; a node claims by publishing a signed claim (topic + task hash), lease with expiry; first valid claim wins, expired leases return to the pool. Deterministic variant: consistent hashing of task-id → eligible node pool. | Decentralised work-stealing queue — no broker to overload or die; scales to volunteer compute (BOINC-style) for the experiment stage. |
| **Verification by replication** | `ExperimentRun` is executed on ≥2 independent nodes (different hardware/operators); results merge only if metric/calibration hash agree within tolerance; disagreement opens a signed dispute with both logs attached. | Replaces trusted executors; also catches hardware nondeterminism honestly. |
| **Review by sortition** | Reviewers for a paper/plan are drawn by verifiable random function (VRF) from active nodes, weighted by reputation (past kept contributions, verified replications), double-blind optional. Scores aggregated by median, reviews signed and public after the fact. | Prevents collusion/friendship rings and review bottlenecks at scale; nobody can volunteer to inflate their own paper. |
| **Commit–reveal priority** | A lab can publish `sha256(hypothesis ‖ plan ‖ secret)` long before revealing content — proving priority/timestamp without scooping. Reveal later opens a normal artifact linked to the commitment. | Collaboration without fear: contribute early, disclose when ready. |
| **Capability routing (hardware-centered)** | Nodes publish a **hardware passport** (`scripts/hardware_probe.py`, profiles in `hardware/`): silicon, memory/bandwidth, interconnect, runtime, precision options, measured benchmarks. Tasks carry a resource envelope (weights+KV footprint, bandwidth/latency class, runtime needs — `docs/HARDWARE.md`); nodes node-side-filter to tasks that fit their silicon and rank by predicted tok/s and tok/s/W. Bulk stages prefer local/cheap backends, planning/review any signed backend. | Heterogeneous scale: a Mac M4 Pro on unified memory contributes real inference/code-iteration work, a 5090 contributes FP8 throughput, an A100 node contributes BF16/replication capacity. Hardware claims are verified by replication canaries; leaderboards are per hardware class. |

### Decentralised git — researched options (Dec 2026)

Git itself needs no hosting decentralisation (every clone is a full repo);
what varies is the *hosting/discovery/review* layer on top. Options found,
by maturity:

| Option | What it is | Maturity / fit for AgentLab |
|---|---|---|
| **Radicle** ([radicle.dev](https://radicle.dev), `radicle-dev/heartwood`) | Peer-to-peer code collaboration on git: `rad` CLI + node daemon, repos are `rad:z3…` IDs, issues/patches carried as git refs, replicated peer-to-peer, no central operator. Linux/macOS/BSD, actively released (1.10.x in 2026). | **Best Phase-2 fit.** Patches map 1:1 onto plan proposals / paper revisions; issues onto review threads. Seed nodes still help discovery, but content is peer-replicated. |
| **freenet-git** (`freenet/freenet-git`) | Real `git clone/push/fetch` through a git remote helper onto Freenet contracts — hosting layer on the Freenet network, live clonable demos (`git clone freenet::…`). | Genuinely serverless hosting, but early (0.1.x, needs a local Freenet node; snapshot vs history mirror modes). Watch/pilot, don't depend yet. |
| **git-remote-iroh** (`magik6k/git-remote-iroh`) | Direct peer-to-peer push/clone: git's smart protocol tunnelled over iroh QUIC with NAT hole-punching + relay fallback, end-to-end encrypted. | Not a forge — no hosting/discovery/persistence. Ideal for one-off transfers, e.g. pushing an `ExperimentRun` bundle straight to its replication node. |
| **Twigpine Node** (`Twigpine/node`) | Self-hostable nodes: DID/Ed25519 identity, RFC 9421 signed writes, libp2p gossip replication, git smart-HTTP, MCP server + CLI aimed at AI agents. | Agent-native federation of *servers* (each node runs Postgres etc.) — more operator burden than Radicle, but the MCP/agent workflow angle is directly relevant. Watchlist. |
| **Gitopia** | Cosmos-chain-based decentralised hosting (git3 protocol family). | Chain/governance overhead for research artifacts; small ecosystem. Not recommended as default. |
| **Forgejo federation** | ActivityPub federation between Forgejo instances (Codeberg et al.). | Federated servers, not serverless; federation has been in long-running development. Fine as a *mirror* tier (any instance can mirror a repo), not the substrate. |
| **DIY (current Tier 1)** | Plain git remotes + large payloads via IPFS/git-annex-style content storage. | Works today with zero new dependencies; this is how this very repo was forked. Discovery/review remain manual (PRs on a mirror). |

Recommended adoption path: **Phase 1 DIY git federation → Phase 2 pilot
Radicle** for artifact repositories (plans as patches, reviews as issues)
**plus git-remote-iroh** for direct run-bundle transfer to replicators;
re-evaluate freenet-git/Twigpine at Phase 3. None of this changes the
artifact schemas in §1 — transport is swappable underneath them.

### Decentralised compute — researched options (Dec 2026)

Four distinct models exist; they solve different problems and should not be
conflated:

| Model | How it works | Verification | Fit for AgentLab |
|---|---|---|---|
| **Incentive-protocol networks — Bittensor** ([bittensor.com](https://bittensor.com), Python SDK/`btcli`) | Independent *subnets* each define a digital commodity (inference, storage, prediction…). Miners produce it, validators score miners, stakers back validators; the chain pays TAO in proportion to scored value (Yuma consensus; per-subnet tokens since Dynamic TAO). Live inference subnets exist (e.g. Chutes, SN64), plus serverless-GPU providers that grew out of the ecosystem (Targon, now also selling confidential/TEE GPU VMs). | Validators re-score sampled miner outputs; security = economic (stake at risk) + statistical sampling. | **As a supplier, not a foundation.** A subnet inference endpoint is just another OpenAI-compatible backend behind `inference.py`'s `local/` routing. Intriguing Phase-4 experiment: autoresearch tasks are unusually validator-friendly (fixed budget + fixed machine-verifiable metric + replication), so an “AgentLab subnet” scoring `ExperimentRun` artifacts is structurally sound — but token emissions/volatility, validator/staker centralisation, and score-gaming are real costs that must not sit under the core protocol. |
| **Compute marketplaces (DePIN / plain markets)** — io.net, Akash, Render/Aethir-class networks | Providers list GPU/container capacity; buyers rent by the hour (io.net: verified GPU clusters w/ Ray/Kubernetes; Akash: container leases with GPU providers). | Platform device attestation + your own passport canaries (§`HARDWARE.md`); trust ultimately via replication, not the marketplace. | **Burst capacity.** Rent a 5090/A100 when the swarm can't cover an experiment/replication queue. The rented node still publishes a hardware passport and still gets replicated — marketplace is procurement, not trust. |
| **Verified decentralised training** — Gensyn, Prime Intellect | Training jobs split across many untrusted contributors with verification (Gensyn: optimistic re-execution/graph verification games; Prime Intellect: decentralised training stack + verifiable compute). | Cryptographic/optimistic verification of training steps — the hardest verification problem of the four. | For scaling an autoresearch *winner* into a real training run too big for one node. Unnecessary at AgentLab's usual fixed-5-minutescale; relevant when a candidate graduates. |
| **Volunteer/credit compute** — BOINC, Folding@home lineage | Donated home/lab cycles run project work units; contributors earn credit/reputation, not money. Projects are server-centralised, compute is donated. | Work-unit replication (BOINC validates by quorum) — the direct ancestor of our ≥2-node replication rule. | **The default model for our own swarm.** Signed contribution receipts + reputation ≈ BOINC credit, generalised per artifact. This is why §6 says no token by default: the incentive that matters early is scientific credit/priority, and it works without emissions politics. |

Layered recommendation:

- **Base:** own nodes + signed reputation receipts (BOINC model). Costs
  nothing, aligns incentives with replicable science, no token exposure.
- **Burst:** rent passport-verified capacity from compute marketplaces for
  experiment peaks; buy commodity inference through OpenAI-compatible
  endpoints (marketplace or subnet) behind the existing backend routing.
- **Verification:** keep the protocol's own ≥2-node replication + disputes
  (optionally Gensyn-style optimistic challenge games later) — never
  outsource trust to a token price.
- **Optional, Phase 4:** prototype a Bittensor-style scoring subnet *for
  autoresearch artifacts specifically*, once the artifact/replication
  formats have proven out permissionlessly. If it dies, nothing core was
  built on it.
- **Distributed training/inference + credit market:** see
  [`DISTRIBUTED_COMPUTE.md`](DISTRIBUTED_COMPUTE.md) — DiLoCo/Hivemind and
  Petals/Exo survey, three inference modes, and the implemented
  time-weighted credit ledger (`credits.py`): verified compute earns
  credits, early providers mint at up to 3×, a bounded utilisation-based
  market multiplier regulates mint/price.

Risks to keep explicit: validator/staker centralisation in incentive
networks, scalar-score gaming (Goodhart), token volatility, latency and
data confidentiality for unpublished hypotheses (TEE/confidential-compute
offerings exist, e.g. Targon's TDX VMs — commit–reveal in §1 remains the
cheaper default), and supply spikes exactly when everyone wants GPUs.

### Distributed storage — the third leg (and the rest of the stack)

Git (previous section) is half a storage system: perfect for versioned
manifests, code, papers-as-source, and anything text-sized; wrong for
checkpoints, datasets, model weights, logs, and figures at scale (repo
bloat, slow clones, no erasure coding). So payloads live in
**content-addressed storage**, referenced by the same `sha256`/CID that
the git-committed manifest (§1) already names. The manifest is the
contract; the backend is swappable.

| Backend | Character | Use here |
|---|---|---|
| **IPFS** (`ipfs/kubo`, mature, very active) | Content-addressed blocks, libp2p discovery/retrieval, HTTP gateways. No persistence guarantee — unpinned content can vanish. | **Default payload tier**, with explicit pinning policy: the producing lab pins, plus ≥2 peer labs pin anything marked `replicated`. Retrieval by CID from any pinning peer or gateway — backend-agnostic because the manifest only stores the hash. |
| **Arweave** | Pay-once permanent storage (endowment model), higher upfront cost/byte. | Permanence-critical small payloads: published papers, release manifests, the canonical copy of a winning candidate. |
| **Filecoin** (Lotus) | Market-based storage deals with cryptographic proof of replication/retrieval over time. | Large payloads needing *provable* long-term retention (datasets, corpora) where a deal market beats hoping someone pins. |
| **Storj (S3-compatible)** | Erasure-coded object storage over an operator/dealer network; plain S3 API. | Boring-durable tier: labs that want S3 semantics (`boto3`, rclone) without running IPFS. Also the easiest “second mirror” for an IPFS-pinned corpus. |
| **git-annex / plain mirrors** | Git-tracked pointers to external remotes (SSH/S3/WebDAV…), annex replicates among remotes the lab controls. | Transitional/lab-internal tier; good Phase 0–1 bridge before IPFS pinning exists. |

Rules that make any of this work:

- **Hash in the manifest, bytes elsewhere.** Artifacts never embed large
  payloads in git; the manifest carries CID/SHA-256 + size + licence, and
  *any* backend serving matching bytes is a correct source (verified by
  hash on fetch — a lying mirror is detectable, not just inconvenient).
- **Pinning is a signed act.** A pin is a small signed record
  (“lab X pins CID Y until T”) — pinning policy becomes auditable
  reputation data, and replication factor k is a property of the artifact,
  not of whichever server happened to host it.
- **Encrypt before pinning private payloads.** Public artifacts are plain;
  unpublished ones are client-side encrypted to the intended labs' keys
  (capability tokens — UCAN-style — for time/box-scoped grants), then the
  *ciphertext* is what gets pinned/replicated. Storage nodes never need keys.
- **Retrieval ≠ trust.** Fetch from the fastest source (peer, gateway,
  marketplace cache), verify locally by hash, always.

#### The full remaining stack (checklist)

Compute (§decentralised compute) + git (§decentralised git) + storage
(above) are three legs; a working network also needs:

| Layer | Choice in this design | Status |
|---|---|---|
| Identity | Ed25519 lab keys (Radicle-style IDs / `did:key`), signed artifacts everywhere | primitives implemented (`identity.py`); network integration designed (§1) |
| Discovery + pubsub | libp2p gossipsub topics per research question; DHT/seed-assisted peer discovery; iroh for direct transfers | primitives implemented (`discovery.py`); network transport designed (§1, git section) |
| Coordination | Work-stealing task claims with leases; node-side hardware matching (`HARDWARE.md`) | primitives implemented (`coordination.py`); network integration designed (§1) |
| Execution | Pinned OCI containers, scrubbed env, resource limits from the task envelope | partly built (`tools.execute_code` hardening) |
| Verification + reputation | ≥2-node replication, disputes, signed contribution receipts, review sortition | primitives implemented (`reputation.py`); network integration designed (§1, compute section) |
| Indexing/search | **Local** indexes per node (embeddings over held artifacts, AgentRxiv-style semantic search), federated queries fan out to topic peers and merge results — no central index to corrupt or capture | local primitives implemented (`searchindex.py`); federated network integration to build (Phase 2) |
| Schema governance | Artifact schemas versioned in git (`agentlab-hardware-passport/1` is the pattern); changes are PRs with migration notes, labs pin the schema versions they speak | designed, mechanical |
| Key custody | Lab keys are the crown jewels: hardware-backed keys where available, encrypted backups, rotation/revocation records as signed artifacts | to build (Phase 2) — do not improvise |
| Client/UX | `agentlab node` daemon + CLI as the front door; a lab with only a laptop (M4 profile) must be able to join, contribute, and verify without running infrastructure | to build (Phase 2) |
| Governance/disputes | Fork rights are the ultimate appeal; replication disputes resolved by attaching both logs + a third tie-break run — no global court | designed (§1) |

## 2. Collaboration at every stage

| Stage (current code) | Collaborative mechanism | Decentralised mechanism |
|---|---|---|
| **Literature review** (`PhDStudentAgent`, `ArxivSearch`) | Federated paper corpus: labs publish their AgentRxiv papers + summaries as artifacts; anyone's lit-review starter set is the union over peers, deduplicated by hash; summaries are citable, forkable artifacts, not private notes. | Corpus lives in git/IPFS across labs; semantic search index is *local* (each node embeds what it holds — no central embedding service). AgentRxiv's Flask+SQLite server (`app.py`) becomes a dumb read-only mirror, then disappears. |
| **Plan formulation** (`PostdocAgent ⇄ PhDStudentAgent`) | Plans are PRs: multiple labs (and their agents) propose competing plans for the same question; debate happens as signed comments/counter-plans; merge = explicit adoption record. Prediction: labs can stake reputation on which plan's experiments succeed. | No coordinator: plan artifacts reference the question artifact by hash; adoption is announced on the topic; competing plans coexist as forks until results adjudicate. |
| **Data preparation** (`SWEngineer`/`MLEngineer`, `HFDataSearch`) | Datasets referenced by content hash + registry pointer (e.g. HF dataset id + revision hash), never silently re-uploaded; data-prep *code* is a shared artifact — a lab's cleaned dataset pipeline is reusable by all. | Payloads fetched from content storage/IPFS or the registry; prep runs locally on the claiming node. |
| **Running experiments** (`MLESolver`, `tools.execute_code`) | **Distributed autoresearch** (`docs/AUTORESEARCH.md`): many nodes hill-climb the same candidate in parallel; each publishes `ExperimentRun` artifacts + `results.tsv` rows; best candidate by the fixed metric advances the shared line; losers remain as citable negative results. | Work-stealing task claims; containers (OCI image hash pinned in the run artifact) so any node executes any candidate; replication ≥2 nodes before a result counts (see §1). Fixed budget + fixed metric travel *inside* the task artifact, so eval can't be quietly moved. |
| **Results interpretation** (`PostdocAgent`) | Interpretation is a *separate signed artifact* per lab, never overwritten: N labs interpret the same runs independently; disagreements are objects to explore, not edit wars. Meta-interpretation aggregates (median claims, flagged contradictions). | Runs are content-addressed, so “same evidence, different interpretation” is representable and auditable. |
| **Report writing** (`PaperSolver`, `compile_latex`) | Collaborative writing with CRDT (Yjs/Automerge) for live sessions *or* section-wise git PRs for async: sections owned by labs, figures are artifacts with provenance to the exact `ExperimentRun`s behind them. | LaTeX/markdown source in git; PDF is a build artifact any node can rebuild from pinned sources + pinned run hashes (reproducible-paper check). |
| **Review & refinement** (`ReviewersAgent.get_score`, `papersolver`) | Open signed reviews (sortition-assigned, §1) with structured scores; author rebuttals are artifacts linked to the review; refinement rounds are new versions, old versions immutable. | Reviewer pool = all active nodes; no editorial bottleneck; reputation updates from review quality (agreement with eventual replication outcomes). |

AgentRxiv, generalized, is the substrate for all of this: today it shares
*finished papers* through one Flask server; in this design it shares
*every intermediate artifact* through an open, serverless exchange.

## 3. Scaling properties

- **Horizontal:** adding nodes adds compute (experiment stage), inference
  capacity (local backends), and review capacity (sortition pool) linearly.
  Topics shard the network: a node only subscribes to questions it works on.
- **No hot spots:** discovery/announcements are gossip; payloads are
  content-addressed and replicated k≥3 (erasure-coded for large artifacts);
  any node leaving loses nothing the network needs.
- **Fault tolerance:** node churn, crashed claims (lease expiry), and
  Byzantine results (replication + disputes) are normal cases, not exceptions.
- **Cost shape:** bulk work (code iteration, experiments) lands on donated/
  local compute; expensive frontier-model calls only where a node chooses to
  spend them, and are recorded in the artifact provenance for budgeting.
- **Privacy when needed:** per-lab encrypted topics and commit–reveal (§1)
  keep unpublished work private until a lab chooses to open it; openness is
  per-artifact, not all-or-nothing.

## 4. What has to change in this codebase

Current centralisation points to remove, in order:

1. **`LaboratoryWorkflow`** (`ai_lab_repo.py`) — decompose the in-memory
   sequential orchestrator into stage functions that consume/produce
   artifact directories (or git commits). `state_saves/*.pkl` pickles become
   artifact manifests — pickles can't be shared or verified across nodes.
2. **CWD-relative files** (`MATH_research_dir/`, `downloaded-paper.pdf`,
   `Figure_1.png`) — all become content-addressed artifact stores
   (`<store>/<sha256>/…`) with a manifest; this also fixes parallel-lab races.
3. **`app.py`** (Flask + SQLite + import-time embedding model) — becomes an
   optional read-only mirror of a local artifact store; the source of truth
   is the signed artifact set, not the DB.
4. **`inference.query_model`** — keep the signature; add node identity to
   provenance (which backend, which node, token/cost accounting per artifact)
   so capability routing and budgeting are auditable.
5. **`tools.execute_code`** — run candidates in a pinned OCI container with
   scrubbed env (started already), resource limits from the task artifact,
   and output captured as a run artifact (log + metric + hashes).

## 5. Phased roadmap

- **Phase 0 — Artifact discipline (single lab).** Land the schemas, content
  store, and signed manifests; stages read/write artifacts instead of shared
  memory/pickles. Everything still runs locally exactly as today.
- **Phase 1 — Git federation (few labs, no new infra).** Each lab's artifact
  store is a git repo (forks remotes = peers). Cross-lab lit review and
  plan PRs work over plain git/HTTPS. This is the fork model you already
  used to create `vlordier/AgentLaboratory`, applied to research artifacts.
- **Phase 2 — Node daemon + task claiming.** `agentlab node` advertises
  capabilities, claims tasks (lease-based), executes stages locally
  (OLMoE/API/GPU backends), publishes signed runs. Distributed autoresearch
  experiments with ≥2-node replication inside a trusted lab consortium.
- **Phase 3 — Open network.** libp2p pubsub/DHT, IPFS payloads, VRF review
  sortition, reputation from verified contributions, commit–reveal topics.
  Anyone can join with a laptop; governance = fork rights + reputation,
  no central operator.
- **Phase 4 — Scale hardening.** Hierarchical topics (field → question →
  lab), erasure-coded replication, dispute/arbitration protocol formalised,
  simulator (launch 100s of local node processes against synthetic topics)
  and chaos tests (kill nodes mid-claim, corrupt artifacts, Byzantine
  metric reports) in CI.

### Minimum viable network — what else is needed beyond the four legs

Storage + compute + versioning (git) + agents cover *payload*; a first real
cross-lab run additionally needs these, in build order:

1. **Identity & signing** — Ed25519 lab keys; every artifact, claim, pin,
   and receipt signed. Without attribution, storage/compute/versioning
   cannot tell whose result anything is.
2. **Schemas as contracts** — versioned artifact/task/passport formats
   (§1, `HARDWARE.md`) that agents produce and consume; labs pin the
   schema versions they speak.
3. **Discovery & announcement** — how a node learns that tasks/artifacts
   exist: git-remote/Radicle sync for the record, gossipsub topics for
   live announcements, seed peers for bootstrap.
4. **Coordination** — task claim + lease protocol (§1) with node-side
   hardware-passport matching; expiry returns tasks to the pool.
5. **Sandboxed execution** — pinned containers, resource limits from the
   task envelope, scrubbed env: agents will run *other labs'* candidate
   code, so this is safety-critical, not optional polish.
6. **Verification & reputation** — ≥2-node replication with metric
   comparison, a dispute record format, and signed contribution receipts
   (the reputation ledger; a signed append-only log in git suffices).
7. **Indexing/search** — local embedding index per node + federated query
   over topic peers, so agents can actually find prior papers/runs;
   without it network memory is write-only.
8. **Key custody & privacy** — encrypted key backups, rotation/revocation
   as signed artifacts; client-side encryption + capability tokens for
   unpublished payloads (§storage rules).
9. **Node UX** — `agentlab node`: one-command join on a laptop (M4
   profile), runs the hardware probe, publishes its passport, then
   claims work. If joining takes a weekend, the network won't form.
10. **Governance (initially social)** — fork/merge norms, who may change
    schemas, how disputes escalate. Codify only what breaks.

Explicitly **not** needed for the MVP: a token/chain, global consensus,
a central server/index, a collaborative editor (CRDT), or a compute
marketplace (§decentralised compute — all are Phase-3+ options layered
under unchanged artifact formats).

## 6. Non-goals / honest limits

- **No token/NFT incentive layer by default.** Contribution accounting is
  signed receipts + reputation; if a community later wants a currency, it
  can settle against the receipt log without changing the artifact formats.
- **Not trustless for free.** Replication makes cheating *detectable and
  expensive*, not impossible; institutional anchors still matter early on.
- **Latency:** gossip and replication add minutes, not seconds. The design
  targets overnight-scale research loops (autoresearch), not interactive chat.
- **Legal:** artifacts carry licences explicitly; commit–reveal and private
  topics exist partly so labs can satisfy embargoes/IP rules before opening.

## 7. Immediate next step (small, useful alone)

Phase 0's artifact store is independently valuable even without any network:
stages write verifiable, resumable, shareable outputs instead of pickles in
the CWD. It is the natural next implementation task after
`docs/AUTORESEARCH.md` (each kept experiment already wants to become an
`ExperimentRun` artifact with a `results.tsv` row).
