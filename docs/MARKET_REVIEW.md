# Market review — strict economic audit (Dec 2026)

Adversarial review of the credit/market system (`credits.py`, `market.py`,
`distributed_ledger.py`, `coordination.py` matching) from a mechanism-design
standpoint. All quantitative claims below were **reproduced live** against
the current code before recording. Previous security fixes
(`REVIEW.md`) hold narrowly; these findings are the *economic* layer on top.

**Verdict: not incentive-compatible beyond a small federation of known,
legally-reachable labs.** Single most dangerous assumption:
**“verifier ≠ subject” implies an honest independent verifier.** In code it
means a second key chooses every money-creating input.

## Critical (verified live)

### M1. Colluding verifier pairs mint unbounded credits
`issue_earn` rejects only issuer==subject; `reference` is any non-empty
string (no artifact binding, no uniqueness/nullifier), `amount`,
`hardware_factor` (≤1000), `utilization`, and `ts` are all
issuer-supplied; replay only re-checks arithmetic on those same fields.
*Probe:* A→B earn, 1e9 tokens, hw=1000, u=1.0, ts=genesis →
**6,000,000,000 credits**, replay-valid. Honest same work today ≈1.04M.
Fix: staked/allowlisted verifier quorum (2-of-3), reference bound to a
content-hash artifact consumed exactly once, hardware factor from a
signed per-class benchmark table, utilization from a protocol queue
oracle, ts windowed against checkpoint time, per-verifier mint caps
backed by slashable bonds.

### M2. Every multiplier input is self-asserted; ts is money
Backdating to genesis locks the 3.0× epoch multiplier forever (Dec 2026
honest rate ≈1.04× → 2.89× edge; with u=1.0 vs idle, combined per-1k-tokens
spread ≈11,560× vs honest late-idle). In merge-replay, ordering is
`(ts, record_hash)`, so *probe:* a spend backdated to T+1 beat an honest
merchant spend at T+3600 for the same balance — accomplice got 247.5,
merchant got nothing, despite paying first in real time.
Fix: ordering by checkpoint sequence (not claimed ts); multipliers from
checkpoint time; ts accepted only inside a window around checkpoint time.

### M3. Shill bidding collapses Vickrey procurement
Identities are free (derived ≠ scarce); deposits default 0 and are
recorded-not-enforced. *Probe:* sole genuine bid 5.0 + sybil second bid
99.9 (reserve 100) → buyer pays **99.9** (20× honest price). Buyer-side
fake-winner shill saves the buyer the honest second price. Full bid
revelation in results also makes collusion-ring deviations instantly
detectable, aiding rings. Fix: enforced deposits sized > shill gain,
one bid per staked passport, buyer/bidder separation, sealed *reveals*
(simultaneous), index-priced reserves.

### M4. Double auction pins on dust; orders unauthenticated
*Probe:* honest book (1000@2.0 buy / 1000@1.0 sell) plus 1-unit sell@1.99
+ 1-unit sybil buy@2.0 → clearing **1.99**, volume 1001; buyer pays 1,990
instead of 1,000 (+990 to seller group for a 1-unit wash). Orders are
plain dicts (no signatures/escrow/deadlines); operator sees whole book
before calling (last-mover front-running). Fix: signed escrow-funded
orders, commit–reveal entry, randomised close, price collars vs class index.

### M5. AMM sandwichable; spot price is a toxic oracle
*Probe:* 1000/1000 pool, 30bps fee — front-buy 100 cr → victim's identical
100 cr buy drops 90.66→75.57 units; back-sell nets **+17.37 cr (17%) per
victim trade**. No `min_out`/deadline API. Moving spot ±10% costs ~0.28 cr
round-trip; doubling it ~2 cr — if any settlement prices off spot, that's
~500× leverage. Fix: min-out + deadline params, never use spot as oracle
(TWAP/index instead), LP shares + withdrawal.

### M6. Fee avoidance & the unspendable treasury
Replay takes fee from the record's own top-level `fee_bps` while the
protocol-params check inspects `params.fee_bps`. *Probe:* crafted spend
`fee_bps=0` + `params.fee_bps=100` → recipient credited 100%, treasury 0,
chain **verifies**. And `TREASURY_LAB_ID="lab:treasury"` can never equal a
derived `lab:<sha256>` id, so fee income is permanently stranded (a burn
sink contradicting “fee funds verification”). Fix: fee as replay constant
(not per-record), threshold/multisig treasury identity whose derived id
*is* the treasury, published fee budget.

### M7. Three venues, three unlinked prices
Task reserves (buyer-arbitrary), double-auction clearing (order-driven),
AMM reserve ratios (creator-seeded) never meet: no class→credits index
(`1 credit ≈ 800 tokens` in the worked example is asserted, not computed).
AMM “units” are floats, not redeemable claims on identified labs' hours.
Rational flow arbitrages the seams. Fix: one protocol class index from
signed benchmarks; all venues initialised/banded against it; AMM units
backed by bonded forward commitments.

## High

- **Verification unpaid ⇒ rubber-stamp equilibrium.** Verifier earns 0;
  replicating costs ~100% of job value; fee pool (1% of spends) funds
  ~0.5–1% full replication vs ~200% required for ≥2-node promotion
  (5–20× short; canaries are the cheap exception for inference tokens).
  Deterrence math: at 5% spot-checks, penalty must be ≥15× the gain;
  current penalty ≈0 (no clawback ledger type; reputation is disposable
  and by governance never gates participation). Fix: pay verifiers per
  replication regardless of verdict, bond them against meta-audit
  overturns, add clawback+penalty record types.
- **Intertemporal arbitrage dominates.** No default expiry, no interest,
  no redemption anchor price: mint at genesis multipliers, hoard, spend
  into later scarcity. Meanwhile expiry (when enabled) is non-FIFO and
  merge-“now” = max ts in set — one far-future earn expires *everyone*
  (probe-verified logic in `distributed_ledger`).
- **Single-bidder monopoly extracts full reserve** (one eligible bid pays
  its bid — rationally bid = reserve); no share caps/must-offer/index
  reserves. V100-class flooding similarly pins double-auction prices.
- **Claim land-grab:** first-come leases (renewable, legacy never-expire)
  with no deposit — squat valuable tasks at zero cost. `match_score`
  trusts self-reported bandwidth/memory verbatim: fake passport
  (10,000 GB/s) scores 36× honest M4 and wins every assignment;
  no price term in scoring at all.
- **No finality threshold:** checkpoint quorum defaults to 1 signer;
  cosigning is blind (signs any handed root, unpaid) ⇒ rubber-stamp
  checkpoints; recipients have no protocol answer to “when am I safe to
  deliver?” Equivocation slashing has no stake to slash.

## Medium

- AMM: dust swaps round to 0.0 out while reserves keep the dust; creator
  fee up to 99.99% = confiscation pool; no LP shares/withdrawal (IL borne
  by nobody identifiable; ~33 round-trips of fees to offset a 4× move).
- Auction ties break by lab_id string — grind 20 keys for 99.9999% tie-win,
  permanently (lab_id is persistent identity).
- Reveal withholding: with optional deadlines (default unset) a bidder
  reveals only the subset maximising payment after seeing rivals'.
- Monetary params are module globals replayed over all history — changing
  them silently revalues the past; no param epochs/grandfathering
  (Gresham split between lenient/strict/forked views otherwise).
- Missing markets: insurance/standby for failed training, delivery
  defaults on forwards, quality-bond sizing, reputation pricing.

## What is sound (keep)

Venue-split honesty (each mechanism's sacrificed property is labelled);
Vickrey/AMM math correct for honest distinct bidders with finite inputs;
bounded multipliers prevent *knob-only* unboundedness; deterministic
replay converges; signed bids are now attributable (shills are
detectable post-hoc even if not prevented).

## Fix order (economic)

1. **Close the mint** (M1/M2): verifier quorum + artifact-bound
   references with nullifiers, signed class benchmark table for
   hardware_factor, protocol-measured utilization, checkpoint-time
   multipliers/ordering, protocol-constant fee (M6).
2. **Price system** (M7): one class index; venues banded to it;
   treasury multisig with published budget; FIFO expiry lots.
3. **Bidder economics** (M3/M4): enforced deposits > shill gain,
   simultaneous-reveal deadlines mandatory, signed escrowed orders,
   randomised batch close, min-out on AMM, TWAP-oracle only.
4. **Pay for verification**: verifier fees + bonds + clawback types;
   fee rate set from measured replication cost, not fixed 1%.
5. **Finality**: checkpoint quorum by staked labs; delivery only
   against checkpointed spends; per-lab pre-finality exposure caps.
