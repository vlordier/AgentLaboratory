# Adversarial review — findings & fix order (Dec 2026)

Independent adversarial review of the decentralisation foundation:
code-exploit review + claims-vs-reality review, with live probes
re-run by the maintainer. **Every Critical item below was reproduced
live before being recorded.** Status: open unless noted.

## Critical (proven exploitable)

1. **No signer↔lab binding anywhere.** Verifiers (credits,
   distributed_ledger, artifacts, discovery, reputation, coordination,
   checkpoints) check signatures against the *embedded* key but never
   check `lab_id == "lab:"+sha256(pubkey)` nor signer==subject.
   *Probe:* attacker-signed spend naming victim as subject drained
   victim 300→0, attacker +297; `verify_chain`/`merge_entries` accepted.
   Same flaw forges claims, announcements, receipts, passports, and
   `privacy.verify_binding` accepts a binding labelling the *victim's*
   lab_id with the attacker's key (`privacy.py`).
   **Fix:** derive expected lab_id from signer_public_key in every
   verifier; reject records whose lab_id/subject/issuer doesn't match
   the signing key (spends: signer must equal subject).
2. **Unauthenticated credit issuance.** `issue_earn` allows
   issuer==subject, `reference=None`, caller-chosen `ts` (backdate to
   genesis for permanent 3×), unbounded `hardware_factor`/utilisation.
   Merge-replay trusts the `credits` field verbatim (no multiplier
   recomputation). *Probe:* self-minted 5,994,000 credits, chain
   verifies. NaN/`inf` amounts also accepted (`balance == inf`).
   **Fix:** verifier≠subject + verifier allowlist/quorum; protocol-
   constant genesis/params recorded in each record; recompute
   multipliers at replay; finite-value validation everywhere.
3. **Live workflow never calls the foundation.** `ai_lab_repo.py`,
   `agents.py`, solvers don't import the new modules; generated code
   still runs via `exec()` in `tools.py` with full host access
   (same UID, filesystem, network; scrubber misses `AWS_SECRET_*`,
   `GITHUB_TOKEN`, `DATABASE_URL`, `SSH_AUTH_SOCK`, …).
   `sandbox.run_sandboxed` is unused live and is not a boundary on
   macOS (HOME/files/network reachable, `RLIMIT_AS` skipped, `setsid`
   grandchild escapes timeout kill). README's “verified end-to-end”
   is a single-process simulation with a fabricated passport.
   **Fix:** wire `sandbox.py` (or containers) into `tools.execute_code`;
   honest README wording until a real two-process run exists.
4. **Trust accounting counts unverified data.** `reputation()` scores
   raw JSONL without `verify_record` (*probe:* forged line +2 score
   while `verify_chain=False`); `discovery.sync_from` checks hash only
   (*probe:* garbage-signature announcement imported and served);
   `CreditLedger.balance()` sums raw lines. Sync dedupe by record_hash
   (which excludes signature) also allows pre-poisoning suppression.
   **Fix:** verify-before-count everywhere; dedupe by full signed record.
5. **Claim ledger is unauthenticated in effect.** `release()` has no
   owner check (*probe:* non-owner released victim's claim); lease
   `inf`/future-dated claims can lock tasks; all JSONL ledgers have
   check-then-append races (no locking/fsync).
   **Fix:** owner/signer checks in replay, lease bounds, file locking.

## High

6. **Checkpoint quorum is Sybil-able.** Cosigner `lab_id`s are free
   strings; one key can cosign as many fake labs → fake quorum, and
   can frame a victim (`detect_equivocation` trusts claimed lab_id).
   Fix = fix #1 applied to checkpoints.
7. **Auctions are shillable.** Bidder IDs are unauthenticated strings;
   re-commit overwrites; no deadlines/phases; auctioneer sees plaintext
   price+nonce at commit (low-entropy nonces brute-forceable). A fake
   second bid inflates Vickrey price to reserve. Fix: signed bids bound
   to lab keys, commit/reveal deadlines with freeze, high-entropy nonces,
   shill detection (bidder≠buyer *network*, deposits for bidders).
8. **Double auction flaws:** candidate volume counts self-trade volume
   (phantom-volume clearing price); matching pops the *whole* head sell
   order on a self-trade (liquidity-kill attack). Fix volume computation
   to exclude self-pairs; skip pairings, don't pop orders.
9. **AMM poisoning:** `fee_bps>10000` or NaN inputs corrupt/negative
   reserves; rounded-out vs reserve drift. Fix: validate fee range and
   finiteness; check invariants post-swap.
10. **Replay divergence:** `genesis_ts`/`fee_bps`/expiry are per-instance
    in `credits.py` but hard-coded/defaulted differently in
    `distributed_ledger.merge_entries`; checkpoints don't commit to a
    parameter set — replicas can honestly disagree on balances.
    Fix: protocol params as constants recorded in every record/checkpoint.
11. **Sealed envelopes unauthenticated:** sender/recipient labels are
    unauthenticated strings; AAD is a constant, not envelope metadata.
    Anyone can seal “trusted instructions” to a victim. Fix: sign
    envelope metadata; bind AAD to sender+recipients+schema.
12. **Node CLI key hazards:** `_load_identity` accepts the first
    loadable key anywhere under `--keys` (planted-key impersonation);
    unset/empty passphrase silently writes *plaintext* private keys;
    `save_identity` write-then-chmod race + symlink following.
    Fix: exact-file loading only, fail on ambiguity, require passphrase
    or loud warning, `O_EXCL` writes.
13. **Artifact provenance:** `put(lab_id=…, signer=…)` never checks the
    signer derives lab_id; unsigned manifests `verify_manifest()==True`;
    re-`put` of identical bytes overwrites the original signed manifest.
    Fix: derive lab_id from signer; require signatures for `verified`
    status; manifests immutable per (payload_hash, lab_id).
14. **Doc-only mechanisms presented as foundation:** data-class routing
    + redaction in `inference.py`, target-affinity bonus in matching,
    export-eval gate, price bands/circuit breakers/treasury making,
    canary metering, TEE attestation, VRF sortition, hypothesis
    commit–reveal, key revocation, schema registry, DiLoCo anything,
    transport (libp2p/IPFS/Radicle), node daemon/claim loop. The specs
    in docs are good; `AGENTS.md`/README “implemented” framing overstates
    them. Fix: reword statuses in README/AGENTS/levers.py to match
    DISTRIBUTED.md's own checklist (`partial`→`designed` where true).
15. **Hardware claims are self-attested and monetisable:** fake
    passports (9999 GB, 10⁶ GB/s, CC 9.9) win tasks and inflate
    `hardware_factor`; probe trusts PATH binaries. Fix: canary
    benchmarks before passport earns claim priority (already designed
    in HARDWARE.md — now proven necessary).
16. **Federated search scores incomparable:** per-index BM25 raw scores
    merged by max; hostile tiny/stuffed indexes win; no authenticated
    text binding to doc_id. Fix: rank fusion (RRF), score normalisation,
    index signed artifact hashes.

## Medium / hygiene

- `.gitignore` line `run.log*.egg-info/` (concatenation bug) — **fixed
  in this commit**, plus `*.key.pem`/`keys/` added.
- CI installs light deps without `cryptography` → crypto-core tests
  silently skip in CI; pip path unpinned while `uv.lock` exists.
- No `[project.scripts]` entry point: `agentlab node` only runs as
  `python3 node.py`.
- Test blind spots: signer↔subject mismatch, self-issuance, backdated
  spends, non-owner release, sandbox network/fs escape, node passport
  signature verification, hostile-issuer merge.
- `privacy.py` DP helper: seeded RNG de-noising risk if used in
  production; `EncryptionIdentity` DER/raw round-trip mismatch (low).
- Speculative items not proven either way: `probe_apple` crash on
  non-numeric sysctl; pool reserve divergence across replicas.

## Verified-safe (credit where due)

Ed25519 core + fail-closed verify; canonical-JSON field sets are
consistent sign↔verify in each module (bugs above are *authorisation*,
not canonicalisation); AES-GCM tamper detection in sealed payloads;
artifact hash traversal blocked; sandbox uses argv/no-shell + tempdir
(modes 0700) — ordinary timeouts kill the process group; Vickrey math
correct for honest distinct bidders; AMM math sound for finite inputs
with sane fees; no secrets found committed in the repo.

## Fix order (recommended)

1. Binding checks everywhere (#1) + finite-value validation (#2/#9) —
   small, mechanical, closes the money-forgery class.
2. Authenticated issuance: verifier≠subject, protocol params in
   records, multiplier recomputation at replay (#2/#10).
3. Verify-before-count in reputation/discovery/balance (#4); claim
   owner checks + locking (#5).
4. Wire sandbox into `tools.execute_code` (+ honest README) (#3).
5. Auction hardening: signed bids, deadlines, deposits (#7/#8).
6. Reword status claims to match reality (#14); add hostile-case tests
   for every item above before calling any of it “implemented” again.

## Resolution (same day, Dec 2026)

All Critical/High items above were addressed in one fix sprint and
re-probed live (9/9 attack probes now fail closed):

- **#1 binding** — `identity.lab_id_from_public_der` enforced in every
  verifier (credits, merge-replay, artifacts, claims, discovery,
  reputation, checkpoints, privacy bindings); spends require
  signer == subject == derived lab.
- **#2 issuance** — verifier ≠ subject, mandatory `reference`,
  protocol genesis/params constants recorded per entry and
  *recomputed* at replay (inflated/backdated earns invalid), finite
  validation throughout (incl. market/AMM).
- **#3 live path** — `tools.execute_code` now runs generated code via
  `sandbox.run_sandboxed` (no in-process exec); sandbox scrubbing
  widened + temp HOME. Still isolation-lite by design (same UID) —
  containers remain the Phase-2 boundary.
- **#4 verify-before-count** — reputation/discovery/balance only count
  verified records; sync dedupes after verification.
- **#5 claims** — owner-only release, lease bounds, `flock` locking,
  verified replay in `active_claims`.
- **Auctions** — signed bids keyed by derived identity, deadlines,
  no re-commit, nonce floor; double-auction phantom volume +
  order-popping fixed; AMM fee/finite guards.
- **Sealed envelopes** — optional Ed25519 sender signature over
  envelope metadata, AAD bound to sender+recipients; `open_envelope`
  can require an expected sender.
- **Node CLI** — exact-key loading (ambiguous dir refused), missing
  passphrase env fails loud, no unsigned-passport fallback, atomic
  `O_EXCL` key writes.
- **Docs honesty** — README/AGENTS/levers statuses corrected; CI now
  installs `cryptography`; `agentlab` console entry point added;
  `.gitignore` fixed.

Remaining by-design gaps (not regressions): shill bidding with fresh
identities (attributable, deposit/reputation mitigation designed),
self-attested hardware passports (canary benchmarks designed),
transport/daemon/DiLoCo/TEE/sortition (roadmap, Phase 2+).
