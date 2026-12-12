"""Market mechanisms for the decentralised lab network (credits.py is the currency).

Specification: docs/DISTRIBUTED_COMPUTE.md §3.7. Three mechanisms, chosen
per resource because no single auction is optimal for everything
(Myerson-Satterthwaite: truthfulness, budget balance and voluntary
participation cannot all hold in bilateral trade — each mechanism below
states which property it keeps):

1. ``SealedBidAuction`` — procurement (reverse) auctions for tasks:
   a lab posts a task + reserve price (max credits willing to pay);
   providers commit sealed bids, then reveal. Winner = lowest eligible
   bid; pays the *second* price (capped at reserve) — Vickrey
   procurement, dominant-strategy truthful for sellers. Used for:
   experiment runs, replication jobs, storage pinning contracts,
   data-prep / lit-review bounties, review assignments.
2. ``batch_double_auction`` — periodic uniform-price clearing for
   fungible flow resources (inference tokens): buy/sell orders matched
   in batches at one clearing price. Budget-balanced by construction;
   approximately truthful under competition. Used for: token flow,
   spare capacity spot hours.
3. ``ClassPool`` — constant-product AMM per hardware class
   (credits <-> class capacity units): always-liquid pricing for thin
   early markets where an order book would sit empty; price moves with
   utilisation, which *is* the market regulation for that class.
   Used for: forward capacity in a hardware class (book epoch-hours
   ahead; early sellers earn the epoch premium in credits.py).

Settlement is external: auction results are records; value moves via
credits.CreditLedger.issue_spend(..., credit_to=winner, reason=<id>).
This module prices and allocates; credits.py settles.

Security notes
--------------
* Sealed bids are bound to an Ed25519 identity object: the bidder lab id
  is *derived* from ``identity.public_key_der()``
  (``identity.lab_id_from_public_der`` when available), never taken from
  a caller-supplied string. Passing a bare lab-id string to
  ``commit``/``reveal`` raises :class:`TypeError`. The bidder public key
  (hex) recorded at commit time is reported in the close result
  (``bidder_public_keys``) for audit attribution. A reveal only needs
  to recompute the commitment from price+nonce — the commitment binds
  the bid to the derived lab — so no separate signature is required
  in-module.
* Residual shill risk: a buyer can still create a *separate* identity
  and bid through it (a fake second bidder) to inflate the second
  price. Signed/derived identities make such shills attributable
  rather than in-module preventable; the external mitigations are
  bidder deposits and reputation (see ``bid_deposit_credits``, recorded
  per auction here but enforced at settlement, outside this module).
* Phases are enforced against optional epoch-second deadlines:
  commits stop at ``commit_deadline``, reveals at ``reveal_deadline``,
  and the auction cannot close before ``reveal_deadline``.
* The batch double auction never counts self-trade volume and never
  discards an order because the top-of-book pairing is a self-trade.
* The AMM rounds the output amount *before* moving reserves and
  refuses (before mutating anything) any swap that would drain a
  reserve.
"""

from __future__ import annotations

import hashlib
import math
import time
import uuid
from hmac import compare_digest

import identity as _identity_module
from identity import canonical_json

__all__ = [
    "SealedBidAuction",
    "batch_double_auction",
    "ClassPool",
    "AuctionError",
]


class AuctionError(ValueError):
    pass


def _lab_id_from_public_der(pub_der: bytes) -> str:
    """Derive a lab id from public-key DER bytes.

    Uses ``identity.lab_id_from_public_der`` when the identity module
    provides it (added alongside this change); falls back to the same
    ``"lab:" + sha256(der)`` formula ``LabIdentity.lab_id`` uses. The
    fallback also covers duck-typed identities whose ``public_key_der``
    returns synthetic bytes a strict DER parser would reject.
    """
    fn = getattr(_identity_module, "lab_id_from_public_der", None)
    if callable(fn):
        try:
            derived = fn(pub_der)
        except Exception:
            derived = None
        if isinstance(derived, str) and derived:
            return derived
    return "lab:" + hashlib.sha256(pub_der).hexdigest()


def _identity_lab_and_pubkey(identity) -> tuple[str, str]:
    """Return ``(derived_lab_id, public_key_der_hex)`` for an identity object.

    Accepts any duck-typed identity exposing ``public_key_der()``
    (e.g. ``identity.LabIdentity``). A bare string (or raw bytes) is
    rejected with :class:`TypeError` directing the caller to pass the
    identity object itself — a claimed lab-id string proves nothing.
    """
    if isinstance(identity, str) or isinstance(identity, (bytes, bytearray)):
        raise TypeError(
            "pass an identity object with .public_key_der() "
            "(e.g. identity.LabIdentity from identity.generate_identity), "
            "not a lab_id string; bidder lab ids are derived from the "
            "public key"
        )
    pub = getattr(identity, "public_key_der", None)
    if pub is None:
        raise TypeError(
            "identity must provide public_key_der() "
            f"(got {type(identity).__name__} without it); pass an "
            "identity.LabIdentity or equivalent duck-typed identity"
        )
    der = pub() if callable(pub) else pub
    if isinstance(der, str):
        der_bytes = der.encode("utf-8")
    elif isinstance(der, (bytearray, memoryview)):
        der_bytes = bytes(der)
    elif isinstance(der, bytes):
        der_bytes = der
    else:
        raise TypeError(
            f"identity.public_key_der() must return bytes, got {type(der).__name__}"
        )
    if not der_bytes:
        raise ValueError("identity public key DER must be non-empty")
    return _lab_id_from_public_der(der_bytes), der_bytes.hex()


def _claimed_lab_id(identity) -> str | None:
    """Best-effort claimed ``.lab_id`` string (only used for exclusion checks)."""
    try:
        claimed = getattr(identity, "lab_id", None)
    except Exception:
        return None
    return claimed if isinstance(claimed, str) else None


def _finite_float(value, name: str, exc_type) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise exc_type(f"{name} must be a finite number") from exc
    if not math.isfinite(out):
        raise exc_type(f"{name} must be finite")
    return out


def _check_deadline(value, name: str) -> float | None:
    if value is None:
        return None
    return _finite_float(value, name, ValueError)


# ---------------------------------------------------------------------------
# 1. Sealed-bid procurement (Vickrey reverse auction)
# ---------------------------------------------------------------------------

class SealedBidAuction:
    """Sealed-bid Vickrey procurement auction with identity-bound bids.

    ``commit(identity, price, nonce)`` / ``reveal(identity, price, nonce)``
    take an identity object (duck-typed: ``.public_key_der()``; a
    ``.lab_id`` attribute is only consulted for buyer/exclusion checks,
    never trusted as the bidder id). The bidder lab recorded everywhere
    is derived from the public key. Re-committing is rejected (no
    overwrite) and nonces shorter than 16 characters are rejected to
    raise the cost of brute-forcing sealed bids during the commit phase.

    Optional phase deadlines are epoch seconds compared against
    ``time.time()``: no commits after ``commit_deadline``, no reveals
    after ``reveal_deadline``, and ``close()`` before ``reveal_deadline``
    is rejected (and leaves the auction open).

    ``excluded_lab_ids`` (in addition to the buyer, who is always
    excluded) may not bid. Exclusion matches on the derived lab id and
    also on a claimed ``.lab_id`` attribute, so an object claiming the
    buyer's (or an excluded lab's) id is turned away regardless of key.

    Residual shill risk: nothing in-module stops the buyer minting a
    second identity and bidding through it to raise the second price.
    Derived ids + recorded bidder public keys make such shills
    attributable after the fact; prevention is external — bidder
    deposits / reputation. ``bid_deposit_credits`` records the deposit
    each bidder is expected to post; it is *not* enforced here
    (settlement/deposit handling lives outside this module, e.g. in
    credits.py at spend time).
    """

    def __init__(self, buyer_lab_id, task_hash: str, reserve_price: float,
                 auction_id: str | None = None,
                 commit_deadline: float | None = None,
                 reveal_deadline: float | None = None,
                 excluded_lab_ids: set[str] | None = None,
                 bid_deposit_credits: float = 0.0):
        reserve = _finite_float(reserve_price, "reserve_price", ValueError)
        if reserve <= 0:
            raise ValueError("reserve_price must be positive")
        deposit = _finite_float(bid_deposit_credits, "bid_deposit_credits", ValueError)
        if deposit < 0:
            raise ValueError("bid_deposit_credits must be non-negative")
        self.auction_id = auction_id or f"auction:{uuid.uuid4().hex[:12]}"
        # Normally a lab-id string; an identity object is also accepted,
        # in which case the buyer lab is derived from its public key
        # (and its claimed .lab_id, if any, is excluded as an alias).
        self._buyer_lab_ids: set = set()
        if isinstance(buyer_lab_id, str):
            self.buyer_lab_id = buyer_lab_id
            self._buyer_lab_ids.add(buyer_lab_id)
        elif getattr(buyer_lab_id, "public_key_der", None) is not None:
            derived_buyer, _ = _identity_lab_and_pubkey(buyer_lab_id)
            self.buyer_lab_id = derived_buyer
            self._buyer_lab_ids.add(derived_buyer)
            claimed_buyer = _claimed_lab_id(buyer_lab_id)
            if claimed_buyer is not None:
                self._buyer_lab_ids.add(claimed_buyer)
        else:
            self.buyer_lab_id = buyer_lab_id
            self._buyer_lab_ids.add(buyer_lab_id)
        self.task_hash = task_hash
        self.reserve_price = reserve
        self.commit_deadline = _check_deadline(commit_deadline, "commit_deadline")
        self.reveal_deadline = _check_deadline(reveal_deadline, "reveal_deadline")
        self.excluded_lab_ids = set(excluded_lab_ids) if excluded_lab_ids else set()
        # Recorded per auction for external settlement; NOT enforced here.
        self.bid_deposit_credits = deposit
        self._commitments: dict[str, str] = {}          # derived lab -> commitment hash
        self._commitment_records: dict[str, dict[str, str]] = {}  # lab -> {commitment, public_key_hex}
        self._bidder_public_keys: dict[str, str] = {}   # derived lab -> public key hex
        self._reveals: dict[str, float] = {}            # derived lab -> price
        self._closed = False

    @staticmethod
    def commitment_for(auction_id: str, lab_id: str, price: float, nonce: str) -> str:
        payload = {"auction_id": auction_id, "bidder": lab_id,
                   "price": float(price), "nonce": nonce}
        return hashlib.sha256(canonical_json(payload)).hexdigest()

    def commit(self, identity, price: float, nonce: str) -> str:
        """Seal a bid for ``identity`` at ``price`` under ``nonce`` (>=16 chars)."""
        if self._closed:
            raise AuctionError("auction already closed")
        lab_id, pub_hex = _identity_lab_and_pubkey(identity)
        if self.commit_deadline is not None and time.time() > self.commit_deadline:
            raise AuctionError("commit phase has closed (commit_deadline passed)")
        if not isinstance(nonce, str) or len(nonce) < 16:
            raise AuctionError("nonce must be at least 16 characters")
        price_f = _finite_float(price, "price", AuctionError)
        if price_f <= 0:
            raise AuctionError("price must be positive")
        claimed = _claimed_lab_id(identity)
        excluded = self.excluded_lab_ids | self._buyer_lab_ids
        if lab_id in excluded or (claimed is not None and claimed in excluded):
            raise AuctionError("buyer/excluded lab cannot bid on this auction")
        if lab_id in self._commitment_records:
            raise AuctionError("bidder already committed; re-commit is not allowed")
        commitment = self.commitment_for(self.auction_id, lab_id, price_f, nonce)
        self._commitments[lab_id] = commitment
        self._commitment_records[lab_id] = {
            "commitment": commitment,
            "public_key_hex": pub_hex,
        }
        self._bidder_public_keys[lab_id] = pub_hex
        return commitment

    def reveal(self, identity, price: float, nonce: str) -> bool:
        """Reveal a committed bid; True iff the recomputed commitment matches.

        The commitment binds (derived lab, price, nonce), and the
        public key recorded at commit time must match the revealing
        identity's key. No signature is checked — none is needed,
        because a party who cannot produce the preimage cannot forge
        the reveal, and attribution comes from the recorded key.
        Returns False (stored-bid semantics) for unknown bidders,
        public-key mismatches and bad price/nonce pairs; raises
        :class:`AuctionError` only for phase violations (closed
        auction, or past ``reveal_deadline``).
        """
        if self._closed:
            raise AuctionError("auction already closed")
        lab_id, pub_hex = _identity_lab_and_pubkey(identity)
        if self.reveal_deadline is not None and time.time() > self.reveal_deadline:
            raise AuctionError("reveal phase has closed (reveal_deadline passed)")
        record = self._commitment_records.get(lab_id)
        if record is None:
            return False
        if not compare_digest(record["public_key_hex"], pub_hex):
            return False
        try:
            price_f = float(price)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(price_f) or not isinstance(nonce, str):
            return False
        expected = self.commitment_for(self.auction_id, lab_id, price_f, nonce)
        if not compare_digest(expected, record["commitment"]):
            return False
        self._reveals[lab_id] = price_f
        self._bidder_public_keys[lab_id] = pub_hex
        return True

    @property
    def commitments(self) -> dict[str, str]:
        return dict(self._commitments)

    @property
    def bidder_public_keys(self) -> dict[str, str]:
        """Derived lab id -> bidder public key hex, for committed bidders."""
        return dict(self._bidder_public_keys)

    def close(self) -> dict:
        """Settle: lowest eligible (<= reserve) bid wins, pays second price.

        price_paid: if >=2 eligible bids -> min(second-lowest, reserve);
        if exactly 1 -> that bid; if 0 -> no winner (result winner=None).

        The result carries ``bidder_public_keys`` ({derived lab: public
        key hex} for committed bidders) so the outcome is attributable
        to the keys that sealed the bids.
        """
        if self._closed:
            raise AuctionError("auction already closed")
        if self.reveal_deadline is not None and time.time() < self.reveal_deadline:
            raise AuctionError("cannot close before reveal_deadline")
        self._closed = True
        bidder_public_keys = dict(self._bidder_public_keys)
        # Winner must bid <= reserve; payment is the second-lowest bid
        # overall capped at reserve (Vickrey with reserve). A lone bid
        # above reserve wins nothing; a lone eligible bid pays itself.
        ordered = sorted((price, lab) for lab, price in self._reveals.items())
        if not ordered or ordered[0][0] > self.reserve_price:
            return {"auction_id": self.auction_id, "task_hash": self.task_hash,
                    "winner": None, "price_paid": None, "bids": dict(self._reveals),
                    "bidder_public_keys": bidder_public_keys}
        winner_price, winner = ordered[0]
        if len(ordered) >= 2:
            paid = min(ordered[1][0], self.reserve_price)
        else:
            paid = winner_price
        return {"auction_id": self.auction_id, "task_hash": self.task_hash,
                "winner": winner, "price_paid": round(float(paid), 6),
                "winning_bid": float(winner_price), "bids": dict(self._reveals),
                "bidder_public_keys": bidder_public_keys}


# ---------------------------------------------------------------------------
# 2. Batch double auction (uniform-price clearing for fungible flow)
# ---------------------------------------------------------------------------

_EPS = 1e-12


def _greedy_match(buys: list[dict], sells: list[dict],
                  clearing_price: float) -> list[dict]:
    """Greedily match pre-sorted buys (desc) against sells (asc) at ``clearing_price``.

    Self-pairs (same lab both sides) are *skipped as a pairing* only:
    neither order is consumed or removed, so the sell order remains
    available to later buyers (and vice versa). Remaining quantities
    are tracked in side copies; the input order dicts are not mutated.
    Eligibility (buy price >= clearing >= sell price) is enforced by
    the caller supplying only eligible orders.
    """
    buy_remaining = [float(b["qty"]) for b in buys]
    sell_remaining = [float(s["qty"]) for s in sells]
    trades: list[dict] = []
    for bi, b in enumerate(buys):
        if buy_remaining[bi] <= _EPS:
            continue
        for si, s in enumerate(sells):
            if buy_remaining[bi] <= _EPS:
                break
            if sell_remaining[si] <= _EPS:
                continue
            if b["lab_id"] == s["lab_id"]:
                continue  # skip this pairing only; keep both orders alive
            qty = min(buy_remaining[bi], sell_remaining[si])
            if qty <= _EPS:
                continue
            trades.append({"buyer": b["lab_id"], "seller": s["lab_id"],
                           "qty": qty, "price": float(clearing_price)})
            buy_remaining[bi] -= qty
            sell_remaining[si] -= qty
    return trades


def batch_double_auction(orders: list[dict]) -> dict:
    """Clear one batch of buy/sell orders at a uniform price.

    Orders: {"lab_id", "side": "buy"|"sell", "price", "qty"} where price
    is credits per unit (e.g. per 1k tokens) and qty is in units.
    Matching: highest buys against lowest sells while buy >= sell,
    skipping self-trades (same lab both sides) without discarding
    either order. Clearing price is the quantity-maximising uniform
    price; ties break to the lowest candidate achieving the maximum.
    Candidate volumes are computed by *simulating* the matching
    (excluding self-pairs) for each candidate price, so volume that
    only exists as a self-trade never inflates the chosen price.
    Returns {"clearing_price", "volume", "trades"} with the uniform
    price equal to the chosen candidate.
    """
    buys: list[dict] = []
    sells: list[dict] = []
    for i, o in enumerate(orders):
        try:
            side = o.get("side")
            lab_id = o.get("lab_id")
            price_raw = o["price"]
            qty_raw = o["qty"]
        except (AttributeError, KeyError, TypeError) as exc:
            raise AuctionError(f"order {i}: needs lab_id/side/price/qty") from exc
        if side not in ("buy", "sell"):
            raise AuctionError(f"order {i}: side must be buy/sell")
        if lab_id is None:
            raise AuctionError(f"order {i}: lab_id is required")
        price = _finite_float(price_raw, f"order {i} price", AuctionError)
        qty = _finite_float(qty_raw, f"order {i} qty", AuctionError)
        if price <= 0 or qty <= 0:
            raise AuctionError(f"order {i}: price/qty must be positive")
        (buys if side == "buy" else sells).append(
            {"lab_id": lab_id, "price": price, "qty": qty}
        )
    buys.sort(key=lambda o: -o["price"])
    sells.sort(key=lambda o: o["price"])
    if not buys or not sells:
        return {"clearing_price": None, "volume": 0.0, "trades": []}

    # Candidate uniform prices: every sell price. For each candidate,
    # simulate the full (self-trade-excluding) matching on copies to
    # get the realisable volume — no order list is ever mutated, so a
    # self-pair at the top of the book cannot kill later liquidity.
    candidates = sorted({o["price"] for o in sells})
    best_price: float | None = None
    best_volume = -1.0
    best_trades: list[dict] = []
    for p in candidates:
        eligible_buys = [b for b in buys if b["price"] >= p]
        eligible_sells = [s for s in sells if s["price"] <= p]
        sim_trades = _greedy_match(eligible_buys, eligible_sells, p)
        vol = sum(t["qty"] for t in sim_trades)
        if vol > best_volume:
            best_volume, best_price, best_trades = vol, p, sim_trades
    if best_price is None or best_volume <= _EPS or not best_trades:
        return {"clearing_price": None, "volume": 0.0, "trades": []}

    trades = [{"buyer": t["buyer"], "seller": t["seller"],
               "qty": round(float(t["qty"]), 6), "price": float(best_price)}
              for t in best_trades if t["qty"] > _EPS]
    volume = round(sum(t["qty"] for t in trades), 6)
    if volume <= 0:
        return {"clearing_price": None, "volume": 0.0, "trades": []}
    return {"clearing_price": float(best_price), "volume": volume, "trades": trades}


# ---------------------------------------------------------------------------
# 3. Per-class AMM liquidity pool (constant product, fee to reserves)
# ---------------------------------------------------------------------------

class ClassPool:
    """credits <-> hardware-class capacity units, x*y=k with fee retained.

    ``units`` are class capacity units (e.g. reference accelerator-hours
    for ``nvidia-v100-16gb``). Price (units per credit) moves against
    buyers as they consume — utilisation regulation emerges from the
    curve instead of an admin setpoint.

    Swaps round the output to 6dp *before* reserves move, so the
    amount returned to the caller is exactly the amount deducted from
    the output reserve. A swap whose (rounded) output would meet or
    exceed the output reserve — draining the pool — is rejected with
    :class:`AuctionError` before any reserve is touched.
    """

    def __init__(self, class_id: str, credits_reserve: float, units_reserve: float,
                 fee_bps: int = 30):
        credits = _finite_float(credits_reserve, "credits_reserve", ValueError)
        units = _finite_float(units_reserve, "units_reserve", ValueError)
        if credits <= 0 or units <= 0:
            raise ValueError("reserves must be positive")
        fee = _finite_float(fee_bps, "fee_bps", ValueError)
        if not (0 <= fee < 10_000):
            raise ValueError("fee_bps must satisfy 0 <= fee_bps < 10000")
        self.class_id = class_id
        self.credits_reserve = credits
        self.units_reserve = units
        self.fee_bps = int(fee)

    @property
    def price_units_per_credit(self) -> float:
        return self.units_reserve / self.credits_reserve

    @property
    def price_credits_per_unit(self) -> float:
        return self.credits_reserve / self.units_reserve

    def _swap(self, amount_in: float, input_is_credits: bool) -> float:
        amount = _finite_float(amount_in, "amount", ValueError)
        if amount <= 0:
            raise ValueError("amount must be positive")
        fee_factor = 1.0 - self.fee_bps / 10_000.0
        eff = amount * fee_factor
        if input_is_credits:
            reserve_in, reserve_out = self.credits_reserve, self.units_reserve
        else:
            reserve_in, reserve_out = self.units_reserve, self.credits_reserve
        out_raw = reserve_out * eff / (reserve_in + eff)
        if not math.isfinite(out_raw):
            raise AuctionError("swap output is not finite")
        out = round(out_raw, 6)
        new_reserve_in = reserve_in + amount
        # Check before mutating: the swap must never drain (or overflow)
        # either reserve. ``out`` is the rounded, caller-visible amount.
        if out >= reserve_out or not math.isfinite(new_reserve_in):
            raise AuctionError("swap would drain the pool reserve")
        if input_is_credits:
            self.credits_reserve = new_reserve_in
            self.units_reserve = reserve_out - out
        else:
            self.units_reserve = new_reserve_in
            self.credits_reserve = reserve_out - out
        return out

    def buy_units(self, credits_in: float) -> float:
        """Pay credits, receive class capacity units."""
        return self._swap(credits_in, input_is_credits=True)

    def sell_units(self, units_in: float) -> float:
        """Sell class capacity units back, receive credits."""
        return self._swap(units_in, input_is_credits=False)
