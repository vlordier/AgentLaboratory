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
This module prices and allocates; credits.py settles. The helper
``settle_on_delivery`` binds that spend to a delivery reference hash so
the buyer does not pay before delivery is evidenced (see M3 fix below).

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
* Phase deadlines are MANDATORY for sealed auctions (M3): both
  ``commit_deadline`` and ``reveal_deadline`` must be supplied
  (epoch seconds) or construction raises ``ValueError``. Commits stop
  at ``commit_deadline``, reveals at ``reveal_deadline``, and the
  auction cannot close before ``reveal_deadline``. This removes the
  reveal-withholding option where a bidder revealed only after seeing
  rivals' bids / selectively revealed to maximise payment.
* Bid deposits are recorded AND consequential (M3): every commit records
  a deposit obligation of ``bid_deposit_credits`` (default 10% of
  reserve, must be > 0). ``close()`` reports ``deposits`` per committed
  lab, ``slashable`` (labs that committed but never revealed) and
  ``forfeit_total``. Deposits make a shill bid cost real money, but the
  actual settlement/slashing of those deposits through credits (and
  paying the winner via ``settle_on_delivery``) remains the caller's
  duty — this module reports the obligation and the slashable set; it
  does not hold funds itself.
* Tie-breaking in sealed auctions is deterministic but per-auction
  (M3/Medium): tied prices are ordered by
  ``sha256(auction_id + lab_id)`` hex ascending instead of raw lab-id
  string order. It is still public/deterministic, but a lab's tie
  advantage no longer persists across auctions by lexical luck, and
  grinding must be redone per auction id.
* The batch double auction only accepts SIGNED orders (M4, breaking
  change): an order without a verifiable ``signer_public_key``/
  ``signature`` over its canonical core, or whose derived lab does not
  match ``lab_id``, is excluded and counted in ``rejected_orders``.
  Use ``make_signed_order(identity, side, price, qty)`` to build one.
  Self-trade volume (same lab, or same root owner via ``owner_of``)
  never counts and never discards an order because a top-of-book
  pairing is a self-trade. Candidate clearing prices come only from
  sell orders with ``qty >= min_qty`` (default 1.0), so dust orders
  cannot pin the price — they may still fill at a price set by real
  size. Residual: ``min_qty`` is a protocol-ish parameter; a batch
  whose real liquidity is all below it will not clear.
* The AMM rounds the output amount *before* moving reserves and
  refuses (before mutating anything) any swap that would drain a
  reserve. Swaps accept ``min_out`` and ``deadline`` (M5) so a
  sandwich/front-run that moves the price is rejected instead of
  silently filled at a worse price. LP shares are minted/burned for
  liquidity add/remove. The spot price (``price_credits_per_unit``)
  remains an unsafe oracle (cheap to move); ``twap(k)`` over recorded
  swap observations is the preferred price feed; never settle off
  spot in-module.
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
    "settle_on_delivery",
    "make_signed_order",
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


def _require_deadline(value, name: str) -> float:
    """Mandatory-deadline check (M3): None is a construction error."""
    if value is None:
        raise ValueError(f"{name} is required (mandatory phase deadline)")
    return _finite_float(value, name, ValueError)


def _is_64_hex(value) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdefABCDEF" for c in value)
    )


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

    Phase deadlines are REQUIRED epoch seconds compared against
    ``time.time()``: constructing without ``commit_deadline`` or without
    ``reveal_deadline`` raises ``ValueError``. No commits after
    ``commit_deadline``, no reveals after ``reveal_deadline``, and
    ``close()`` before ``reveal_deadline`` is rejected (and leaves the
    auction open). Mandatory simultaneous-reveal deadlines remove the
    option to withhold a reveal after seeing rivals' reveals.

    ``excluded_lab_ids`` (in addition to the buyer, who is always
    excluded) may not bid. Exclusion matches on the derived lab id and
    also on a claimed ``.lab_id`` attribute, so an object claiming the
    buyer's (or an excluded lab's) id is turned away regardless of key.

    Deposits (M3): ``bid_deposit_credits`` defaults to
    ``round(reserve_price * 0.10, 6)`` when None and must be > 0.
    ``commit()`` records the deposit obligation for the derived lab.
    ``close()`` reports ``deposits`` ({committed lab: amount}),
    ``slashable`` (committed-but-not-revealed labs, whose deposits are
    forfeit) and ``forfeit_total``. This makes a shill second bid cost
    real money (a non-revealing shill forfeits its deposit), but
    settlement/slashing itself is the caller's duty via the credits
    ledger — see ``settle_on_delivery`` for paying the winner against
    a delivery reference. Residual shill risk remains: a buyer can
    still mint a separate funded identity and bid through it; deposits
    size the cost of that attack, they do not cryptographically
    prevent it, and one-bid-per-passport / reputation limits are
    external policy.

    Ties at equal prices break by ``sha256(auction_id + lab_id)``
    ascending (smallest hash wins) — deterministic and public, but
    per-auction rather than a permanent lexical advantage for a
    persistent lab id.
    """

    def __init__(self, buyer_lab_id, task_hash: str, reserve_price: float,
                 auction_id: str | None = None,
                 commit_deadline: float | None = None,
                 reveal_deadline: float | None = None,
                 excluded_lab_ids: set[str] | None = None,
                 bid_deposit_credits: float | None = None):
        # Mandatory deadlines (M3): raise ValueError if either is None.
        commit_dl = _require_deadline(commit_deadline, "commit_deadline")
        reveal_dl = _require_deadline(reveal_deadline, "reveal_deadline")
        reserve = _finite_float(reserve_price, "reserve_price", ValueError)
        if reserve <= 0:
            raise ValueError("reserve_price must be positive")
        if bid_deposit_credits is None:
            deposit = round(reserve * 0.10, 6)
            if deposit <= 0:  # tiny reserve rounded to zero: keep > 0
                deposit = reserve * 0.10
        else:
            deposit = _finite_float(bid_deposit_credits, "bid_deposit_credits", ValueError)
        if deposit <= 0:
            raise ValueError("bid_deposit_credits must be positive")
        self.auction_id = auction_id or f"auction:{uuid.uuid4().hex[:12]}"
        # Normally a lab-id string; an identity object is also accepted,
        # in which case the buyer lab is derived from its public key
        # (and its claimed .lab_id, if any, is excluded as an alias).
        self._buyer_lab_ids: set = set()
        self.buyer_derived: str | None = None
        if isinstance(buyer_lab_id, str):
            self.buyer_lab_id = buyer_lab_id
            self._buyer_lab_ids.add(buyer_lab_id)
        elif getattr(buyer_lab_id, "public_key_der", None) is not None:
            derived_buyer, _ = _identity_lab_and_pubkey(buyer_lab_id)
            self.buyer_lab_id = derived_buyer
            self.buyer_derived = derived_buyer
            self._buyer_lab_ids.add(derived_buyer)
            claimed_buyer = _claimed_lab_id(buyer_lab_id)
            if claimed_buyer is not None:
                self._buyer_lab_ids.add(claimed_buyer)
        else:
            self.buyer_lab_id = buyer_lab_id
            self._buyer_lab_ids.add(buyer_lab_id)
        self.task_hash = task_hash
        self.reserve_price = reserve
        self.commit_deadline = commit_dl
        self.reveal_deadline = reveal_dl
        self.excluded_lab_ids = set(excluded_lab_ids) if excluded_lab_ids else set()
        # Deposit obligation recorded per commit; reported (and the
        # slashable set derived) at close for external settlement.
        self.bid_deposit_credits = float(deposit)
        self._commitments: dict[str, str] = {}          # derived lab -> commitment hash
        self._commitment_records: dict[str, dict[str, str]] = {}  # lab -> {commitment, public_key_hex}
        self._bidder_public_keys: dict[str, str] = {}   # derived lab -> public key hex
        self._deposits: dict[str, float] = {}           # derived lab -> deposit obligation
        self._reveals: dict[str, float] = {}            # derived lab -> price
        self._closed = False

    @staticmethod
    def commitment_for(auction_id: str, lab_id: str, price: float, nonce: str) -> str:
        payload = {"auction_id": auction_id, "bidder": lab_id,
                   "price": float(price), "nonce": nonce}
        return hashlib.sha256(canonical_json(payload)).hexdigest()

    def _tie_hash(self, lab_id: str) -> str:
        return hashlib.sha256((self.auction_id + lab_id).encode("utf-8")).hexdigest()

    def commit(self, identity, price: float, nonce: str) -> str:
        """Seal a bid for ``identity`` at ``price`` under ``nonce`` (>=16 chars).

        Records the bidder's deposit obligation
        (``bid_deposit_credits``) alongside the commitment.
        """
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
        self._deposits[lab_id] = float(self.bid_deposit_credits)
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
    def deposits(self) -> dict[str, float]:
        """Derived lab -> deposit obligation recorded at commit time."""
        return dict(self._deposits)

    @property
    def bidder_public_keys(self) -> dict[str, str]:
        """Derived lab id -> bidder public key hex, for committed bidders."""
        return dict(self._bidder_public_keys)

    def close(self) -> dict:
        """Settle: lowest eligible (<= reserve) bid wins, pays second price.

        price_paid: if >=2 eligible bids -> min(second-lowest, reserve);
        if exactly 1 -> that bid; if 0 -> no winner (result winner=None).

        The result carries ``buyer_lab_id``, ``bidder_public_keys``
        ({derived lab: public key hex} for committed bidders) so the
        outcome is attributable to the keys that sealed the bids, plus
        the deposit fields: ``deposits`` ({committed lab: amount}),
        ``slashable`` (labs that committed but did not reveal — their
        deposits are forfeit) and ``forfeit_total`` (sum over the
        slashable labs). Equal-price ties break by ascending
        ``sha256(auction_id + lab_id)`` hash.
        """
        if self._closed:
            raise AuctionError("auction already closed")
        if self.reveal_deadline is not None and time.time() < self.reveal_deadline:
            raise AuctionError("cannot close before reveal_deadline")
        self._closed = True
        bidder_public_keys = dict(self._bidder_public_keys)
        deposits = {lab: float(amount) for lab, amount in self._deposits.items()}
        slashable = [lab for lab in self._commitment_records if lab not in self._reveals]
        forfeit_total = round(sum(deposits.get(lab, 0.0) for lab in slashable), 6)
        base = {"auction_id": self.auction_id, "task_hash": self.task_hash,
                "buyer_lab_id": self.buyer_lab_id,
                "bids": dict(self._reveals),
                "bidder_public_keys": bidder_public_keys,
                "deposits": deposits,
                "slashable": slashable,
                "forfeit_total": float(forfeit_total)}
        # Winner must bid <= reserve; payment is the second-lowest bid
        # overall capped at reserve (Vickrey with reserve). A lone bid
        # above reserve wins nothing; a lone eligible bid pays itself.
        # Ordering: price ascending, then sha256(auction_id+lab_id)
        # ascending for ties (deterministic, per-auction).
        ordered = sorted(
            self._reveals.items(),
            key=lambda kv: (float(kv[1]), self._tie_hash(kv[0])),
        )
        if not ordered or float(ordered[0][1]) > self.reserve_price:
            return {**base, "winner": None, "price_paid": None}
        winner, winner_price_raw = ordered[0]
        winner_price = float(winner_price_raw)
        if len(ordered) >= 2:
            paid = min(float(ordered[1][1]), self.reserve_price)
        else:
            paid = winner_price
        return {**base, "winner": winner, "price_paid": round(float(paid), 6),
                "winning_bid": float(winner_price)}

    def settle_on_delivery(self, auction_result, delivery_ref_hash,
                           credits_ledger, buyer_identity):
        """Instance convenience wrapper for module-level ``settle_on_delivery``."""
        return settle_on_delivery(
            auction_result, delivery_ref_hash, credits_ledger, buyer_identity
        )


def _settle_buyer_lab_id(buyer_identity) -> str:
    """Lab id claimed by the buyer identity for the settlement check.

    Uses ``buyer_identity.lab_id`` (the auction buyer may have been a
    plain lab-id string, recorded in the result as ``buyer_lab_id``);
    falls back to deriving from ``public_key_der()`` when no usable
    ``.lab_id`` attribute is present.
    """
    if isinstance(buyer_identity, str):
        return buyer_identity
    claimed = _claimed_lab_id(buyer_identity)
    if claimed:
        return claimed
    try:
        derived, _ = _identity_lab_and_pubkey(buyer_identity)
    except Exception as exc:
        raise AuctionError(
            "buyer_identity must expose .lab_id (or .public_key_der())"
        ) from exc
    return derived


def settle_on_delivery(auction_result, delivery_ref_hash, credits_ledger,
                       buyer_identity):
    """Pay the auction winner via credits, bound to a delivery reference.

    Validates that ``auction_result`` has a winner and a price, that
    ``delivery_ref_hash`` is a 64-hex content hash of the delivered
    work, and that ``buyer_identity`` is the auction buyer
    (``buyer_identity.lab_id == auction_result["buyer_lab_id"]``,
    recorded by ``close()``; the constructor also stores
    ``buyer_derived`` when the buyer was passed as an identity object,
    but the constructor buyer may be a plain lab-id string, so the
    result field is the canonical check). Any failure raises
    :class:`AuctionError` (a ``ValueError``) before any spend.

    On success calls
    ``credits_ledger.issue_spend(buyer_identity, price_paid,
    credit_to=winner, reason=f"{auction_id}:{delivery_ref_hash}")``
    and returns ``(auction_result, spend_record)``.

    Note this pays the winner; slashing the deposits of
    ``result["slashable"]`` labs (see ``close()``) is the caller's
    duty through the credits ledger's settlement rules — this helper
    reports/uses the obligation, it holds no funds itself.
    """
    if not isinstance(auction_result, dict):
        raise AuctionError("auction_result must be a dict from SealedBidAuction.close()")
    winner = auction_result.get("winner")
    if winner is None:
        raise AuctionError("cannot settle: auction has no winner")
    price_paid_raw = auction_result.get("price_paid")
    if price_paid_raw is None:
        raise AuctionError("cannot settle: auction result has no price_paid")
    price_paid = _finite_float(price_paid_raw, "price_paid", AuctionError)
    if price_paid <= 0:
        raise AuctionError("cannot settle: price_paid must be positive")
    result_buyer = auction_result.get("buyer_lab_id")
    if not isinstance(result_buyer, str) or not result_buyer:
        raise AuctionError("cannot settle: auction result has no buyer_lab_id")
    if _settle_buyer_lab_id(buyer_identity) != result_buyer:
        raise AuctionError("buyer_identity is not the auction buyer")
    if not _is_64_hex(delivery_ref_hash):
        raise AuctionError("delivery_ref_hash must be a 64-hex content hash")
    auction_id = auction_result.get("auction_id", "")
    spend_record = credits_ledger.issue_spend(
        buyer_identity, price_paid,
        credit_to=winner,
        reason=f"{auction_id}:{delivery_ref_hash}",
    )
    return auction_result, spend_record


# ---------------------------------------------------------------------------
# 2. Batch double auction (uniform-price clearing for fungible flow)
# ---------------------------------------------------------------------------

_EPS = 1e-12


def _order_core(lab_id, side, price, qty) -> dict:
    """Canonical signed core of a double-auction order.

    Only these four fields are signed (and re-verified): signature and
    signer fields themselves and any ``ts`` are excluded, so a ``ts``
    can be attached after signing without breaking the signature.
    """
    return {"lab_id": lab_id, "side": side,
            "price": float(price), "qty": float(qty)}


def _sign_order_core(identity, core: dict) -> str:
    sign_json = getattr(identity, "sign_json", None)
    if callable(sign_json):
        sig = sign_json(core)
    else:
        sign_bytes = getattr(identity, "sign_bytes", None)
        if callable(sign_bytes):
            sig = sign_bytes(canonical_json(core))
        else:
            raise TypeError("identity must provide sign_json() (or sign_bytes()) to sign orders")
    if isinstance(sig, (bytes, bytearray)):
        return bytes(sig).hex()
    return str(sig)


def make_signed_order(identity, side, price, qty, ts=None) -> dict:
    """Build a signed double-auction order for ``identity``.

    Returns ``{"lab_id", "side", "price", "qty", "signer_public_key",
    "signature"}`` where ``lab_id`` is derived from the identity's
    public key, ``signer_public_key`` is the hex DER public key, and
    ``signature`` is over the canonical core
    ``{lab_id, side, price, qty}`` (price/qty normalised to float).
    An optional ``ts`` (epoch float) is attached unsigned — it is
    excluded from the signed core — for use with the batch's
    ``close_ts`` deadline. No positivity/finiteness policy is applied
    here beyond float conversion; ``batch_double_auction`` validates.
    """
    try:
        lab_id, pub_hex = _identity_lab_and_pubkey(identity)
    except Exception:
        lab_id = _claimed_lab_id(identity)
        pub_hex = getattr(identity, "signer_public_key", None)
        if pub_hex is None:
            pub_hex = getattr(identity, "public_key_hex", None)
        if not lab_id or not pub_hex:
            raise
        if isinstance(pub_hex, (bytes, bytearray)):
            pub_hex = bytes(pub_hex).hex()
    core = _order_core(lab_id, side, price, qty)
    order = {
        "lab_id": core["lab_id"],
        "side": core["side"],
        "price": core["price"],
        "qty": core["qty"],
        "signer_public_key": pub_hex,
        "signature": _sign_order_core(identity, core),
    }
    if ts is not None:
        order["ts"] = float(ts)
    return order


def _verify_order_signature(lab_id, side, price_f: float, qty_f: float,
                            signer_public_key, signature,
                            price_raw=None, qty_raw=None) -> bool:
    """Verify a signed order core; never raises.

    Primary core is the float-normalised ``{lab_id, side, price, qty}``
    (as built by ``make_signed_order``). As a compatibility fallback, a
    core signed over the caller's raw price/qty values (e.g. ints,
    whose canonical JSON differs from floats) is also accepted — the
    signature still binds exactly those numeric values.
    """
    try:
        if isinstance(signer_public_key, (bytes, bytearray)):
            pub_der = bytes(signer_public_key)
        elif isinstance(signer_public_key, str):
            pub_der = bytes.fromhex(signer_public_key.strip())
        else:
            return False
        if not pub_der:
            return False
        if isinstance(signature, (bytes, bytearray)):
            signature_hex = bytes(signature).hex()
        elif isinstance(signature, str):
            signature_hex = signature
        else:
            return False
        # Derived lab (lazy identity.lab_id_from_public_der, local
        # identical fallback in _lab_id_from_public_der) must match.
        if _lab_id_from_public_der(pub_der) != lab_id:
            return False
        cores = [_order_core(lab_id, side, price_f, qty_f)]
        if price_raw is not None or qty_raw is not None:
            raw_core = {"lab_id": lab_id, "side": side,
                        "price": price_raw, "qty": qty_raw}
            if raw_core != cores[0]:
                cores.append(raw_core)
        verify_fn = getattr(_identity_module, "verify_json", None)
        for core in cores:
            if callable(verify_fn):
                try:
                    if bool(verify_fn(pub_der, core, signature_hex)):
                        return True
                except Exception:
                    continue
            else:
                # Fallback identical to identity.verify_json, if ever absent.
                try:
                    from cryptography.hazmat.primitives import serialization as _ser

                    pub_key = _ser.load_der_public_key(pub_der)
                    pub_key.verify(bytes.fromhex(signature_hex.strip()),
                                   canonical_json(core))
                    return True
                except Exception:
                    continue
        return False
    except Exception:
        return False


def _owner_of_lab(lab_id, owner_of):
    """Root owner for ``lab_id`` under ``owner_of`` (dict or callable)."""
    if owner_of is None:
        return lab_id
    if callable(owner_of):
        try:
            owner = owner_of(lab_id)
        except Exception:
            return lab_id
        return lab_id if owner is None else owner
    get = getattr(owner_of, "get", None)
    if callable(get):
        try:
            owner = get(lab_id, lab_id)
        except Exception:
            return lab_id
        return lab_id if owner is None else owner
    return lab_id


def _balance_for(balance_of, lab_id) -> float:
    """Credits balance for ``lab_id`` under ``balance_of`` (callable/mapping)."""
    try:
        if callable(balance_of):
            value = balance_of(lab_id)
        else:
            get = getattr(balance_of, "get", None)
            if callable(get):
                value = get(lab_id, 0.0)
            else:
                return 0.0
    except Exception:
        return 0.0
    if value is None:
        return 0.0
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return out if math.isfinite(out) else 0.0


def _greedy_match(buys: list[dict], sells: list[dict],
                  clearing_price: float, owner_of=None) -> list[dict]:
    """Greedily match pre-sorted buys (desc) against sells (asc) at ``clearing_price``.

    Self-pairs (same lab — or same root owner under ``owner_of`` — on
    both sides) are *skipped as a pairing* only: neither order is
    consumed or removed, so the sell order remains available to later
    buyers (and vice versa). Remaining quantities are tracked in side
    copies; the input order dicts are not mutated. Eligibility
    (buy price >= clearing >= sell price) is enforced by the caller
    supplying only eligible orders.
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
            if _owner_of_lab(b["lab_id"], owner_of) == _owner_of_lab(s["lab_id"], owner_of):
                continue  # skip this pairing only; keep both orders alive
            qty = min(buy_remaining[bi], sell_remaining[si])
            if qty <= _EPS:
                continue
            trades.append({"buyer": b["lab_id"], "seller": s["lab_id"],
                           "qty": qty, "price": float(clearing_price)})
            buy_remaining[bi] -= qty
            sell_remaining[si] -= qty
    return trades


def batch_double_auction(orders: list[dict], *, balance_of=None, owner_of=None,
                         min_qty: float = 1.0, now=None, close_ts=None) -> dict:
    """Clear one batch of signed buy/sell orders at a uniform price.

    Orders: ``{"lab_id", "side": "buy"|"sell", "price", "qty",
    "signer_public_key", "signature"}`` where price is credits per
    unit (e.g. per 1k tokens) and qty is in units. SIGNATURES ARE
    REQUIRED (M4 breaking change): the signature is over the canonical
    core ``{lab_id, side, price, qty}`` (float-normalised), excluding
    the signature/signer fields and any ``ts`` — see
    :func:`make_signed_order`. The lab derived from
    ``signer_public_key`` must equal ``lab_id`` and ``verify_json``
    must pass; unsigned or invalid-signature orders are excluded and
    reported in ``rejected_orders`` (``[{"lab_id", "reason"}, ...]``)
    rather than raising. Structurally malformed orders (missing core
    fields, bad side, non-finite/non-positive price/qty) still raise
    :class:`AuctionError` as before.

    Optional gates, each excluding the order into ``rejected_orders``:

    - ``balance_of``: callable ``lab_id -> float`` credits balance
      (a mapping is also accepted). Orders with ``qty * price`` above
      the balance are excluded, reason ``"insufficient-balance"``.
    - ``close_ts``: optional batch close (epoch float). Orders with
      ``ts > close_ts`` are excluded, reason ``"after-close"`` (orders
      without a ``ts`` are unaffected). ``now`` is accepted (and
      validated when given) as the caller's current epoch time for
      symmetry with other batch APIs; exclusion is governed by
      ``close_ts`` as specified — keep it simple.

    Dust pinning (M4): candidate clearing prices are taken ONLY from
    sell orders with ``qty >= min_qty`` (default 1.0 unit). Sub-
    ``min_qty`` sell orders can still fill at a clearing price set by
    real size if compatible, but cannot *set* the price. Residual:
    ``min_qty`` is a protocol-ish parameter — a batch whose genuine
    liquidity is all below it will not clear, and an attacker with
    ``min_qty``-sized orders can still attempt pinning (now at real
    size/cost, and only in signed, balance-checked orders).

    Matching: highest buys against lowest sells while buy >= sell,
    skipping self-trades (same lab, or same root owner under
    ``owner_of`` — a dict ``lab_id -> root_owner``, or a callable)
    without discarding either order. Clearing price is the
    quantity-maximising uniform price; ties break to the lowest
    candidate achieving the maximum. Candidate volumes are computed
    by *simulating* the matching (excluding owner-self pairs) for
    each candidate price, so volume that only exists as a self-trade
    never inflates the chosen price.
    Returns ``{"clearing_price", "volume", "trades", "rejected_orders"}``
    with the uniform price equal to the chosen candidate.
    """
    min_qty_f = _finite_float(min_qty, "min_qty", ValueError)
    if min_qty_f < 0:
        raise ValueError("min_qty must be non-negative")
    close_ts_f = None if close_ts is None else _finite_float(close_ts, "close_ts", ValueError)
    if now is not None:
        _finite_float(now, "now", ValueError)  # validated; see docstring

    buys: list[dict] = []
    sells: list[dict] = []
    rejected_orders: list[dict] = []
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

        signer_public_key = o.get("signer_public_key")
        signature = o.get("signature")
        if signer_public_key in (None, "") or signature in (None, ""):
            rejected_orders.append({"lab_id": lab_id, "reason": "unsigned"})
            continue
        if not _verify_order_signature(lab_id, side, price, qty,
                                       signer_public_key, signature,
                                       price_raw=price_raw, qty_raw=qty_raw):
            rejected_orders.append({"lab_id": lab_id, "reason": "invalid-signature"})
            continue

        if "ts" in o and o.get("ts") is not None:
            try:
                ts_val = float(o["ts"])
            except (TypeError, ValueError, OverflowError):
                rejected_orders.append({"lab_id": lab_id, "reason": "invalid-ts"})
                continue
            if not math.isfinite(ts_val):
                rejected_orders.append({"lab_id": lab_id, "reason": "invalid-ts"})
                continue
            if close_ts_f is not None and ts_val > close_ts_f:
                rejected_orders.append({"lab_id": lab_id, "reason": "after-close"})
                continue

        if balance_of is not None:
            balance = _balance_for(balance_of, lab_id)
            if qty * price > balance + 1e-9:
                rejected_orders.append({"lab_id": lab_id, "reason": "insufficient-balance"})
                continue

        (buys if side == "buy" else sells).append(
            {"lab_id": lab_id, "price": price, "qty": qty}
        )
    buys.sort(key=lambda o: -o["price"])
    sells.sort(key=lambda o: o["price"])
    if not buys or not sells:
        return {"clearing_price": None, "volume": 0.0, "trades": [],
                "rejected_orders": rejected_orders}

    # Candidate uniform prices: sell prices of real-sized sells only
    # (qty >= min_qty) — dust sells may fill but may not set the price.
    # For each candidate, simulate the full (owner-self-trade-excluding)
    # matching on copies to get the realisable volume — no order list
    # is ever mutated, so a self-pair at the top of the book cannot
    # kill later liquidity.
    candidates = sorted({o["price"] for o in sells if o["qty"] >= min_qty_f})
    best_price: float | None = None
    best_volume = -1.0
    best_trades: list[dict] = []
    for p in candidates:
        eligible_buys = [b for b in buys if b["price"] >= p]
        eligible_sells = [s for s in sells if s["price"] <= p]
        sim_trades = _greedy_match(eligible_buys, eligible_sells, p, owner_of=owner_of)
        vol = sum(t["qty"] for t in sim_trades)
        if vol > best_volume:
            best_volume, best_price, best_trades = vol, p, sim_trades
    if best_price is None or best_volume <= _EPS or not best_trades:
        return {"clearing_price": None, "volume": 0.0, "trades": [],
                "rejected_orders": rejected_orders}

    trades = [{"buyer": t["buyer"], "seller": t["seller"],
               "qty": round(float(t["qty"]), 6), "price": float(best_price)}
              for t in best_trades if t["qty"] > _EPS]
    volume = round(sum(t["qty"] for t in trades), 6)
    if volume <= 0:
        return {"clearing_price": None, "volume": 0.0, "trades": [],
                "rejected_orders": rejected_orders}
    return {"clearing_price": float(best_price), "volume": volume, "trades": trades,
            "rejected_orders": rejected_orders}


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

    M5 protections: ``fee_bps`` is capped at 1000 (10%) — a pool creator
    fee above that was a confiscation vector. ``buy_units`` /
    ``sell_units`` accept ``min_out`` and ``deadline`` (checked against
    ``now``, defaulting to ``time.time()``; an optional ``ts`` aliases
    the observation timestamp): the output is computed with no
    mutation first, and the swap raises :class:`AuctionError` leaving
    reserves unchanged if ``out < min_out`` or the deadline has passed.

    LP shares (M5): the seed reserves mint ``credits_reserve`` shares
    (1 credit : 1 share) to ``lp_lab_id`` (default ``"lab:pool"``).
    ``add_liquidity(lab, credits_in, units_in)`` mints
    ``min(credits_in / credits_reserve, units_in / units_reserve) *
    total_shares`` shares (re-seeding 1:1 in credits if no shares are
    outstanding) and adds BOTH full input amounts to the reserves —
    any excess over the minted share proportion stays in the pool for
    existing LPs (documented; deposit at the pool ratio to avoid a
    donation). ``remove_liquidity(lab, shares)`` pays out the
    pro-rata share of both reserves and burns the shares.

    TWAP (M5): each swap records ``(ts, price_credits_per_unit)``
    (post-swap spot) in ``observations``. ``twap(k=10)`` averages the
    last ``k`` observations, or returns spot if none exist yet. The
    spot price itself remains an unsafe oracle — moving it a few
    percent costs only the round-trip fee — so consumers should use
    ``twap()`` (or an external index), never spot, for settlement.
    """

    def __init__(self, class_id: str, credits_reserve: float, units_reserve: float,
                 fee_bps: int = 30, lp_lab_id: str = "lab:pool"):
        credits = _finite_float(credits_reserve, "credits_reserve", ValueError)
        units = _finite_float(units_reserve, "units_reserve", ValueError)
        if credits <= 0 or units <= 0:
            raise ValueError("reserves must be positive")
        fee = _finite_float(fee_bps, "fee_bps", ValueError)
        if not (0 <= fee <= 1000):
            raise ValueError("fee_bps must satisfy 0 <= fee_bps <= 1000 (10% cap)")
        if not isinstance(lp_lab_id, str) or not lp_lab_id:
            raise ValueError("lp_lab_id must be a non-empty string")
        self.class_id = class_id
        self.credits_reserve = credits
        self.units_reserve = units
        self.fee_bps = int(fee)
        self.lp_lab_id = lp_lab_id
        # Initial LP shares: 1 share per seeded credit, to lp_lab_id.
        self.shares: dict[str, float] = {lp_lab_id: float(credits)}
        self._total_shares = float(credits)
        # TWAP observations: list of (ts, price_credits_per_unit).
        self.observations: list[tuple[float, float]] = []
        self._observations = self.observations  # alias, same list object

    @property
    def price_units_per_credit(self) -> float:
        return self.units_reserve / self.credits_reserve

    @property
    def price_credits_per_unit(self) -> float:
        return self.credits_reserve / self.units_reserve

    # -- LP shares ---------------------------------------------------------
    @property
    def total_shares(self) -> float:
        return float(self._total_shares)

    @total_shares.setter
    def total_shares(self, value) -> None:
        self._total_shares = _finite_float(value, "total_shares", ValueError)

    def shares_of(self, lab_id: str) -> float:
        return float(self.shares.get(lab_id, 0.0))

    def add_liquidity(self, lab_id: str, credits_in: float, units_in: float) -> float:
        """Add both reserves; mint pro-rata LP shares to ``lab_id``.

        Shares minted = ``min(credits_in / credits_reserve,
        units_in / units_reserve) * total_shares`` computed on the
        pre-deposit reserves (if no shares are outstanding, re-seed
        1 share per credit in, mirroring construction). Both full
        input amounts are added to the reserves: any excess over the
        minted proportion stays in the pool (a donation to existing
        LPs) — deposit at the current pool ratio to avoid it.
        Returns the shares minted.
        """
        if not isinstance(lab_id, str) or not lab_id:
            raise ValueError("lab_id must be a non-empty string")
        credits = _finite_float(credits_in, "credits_in", ValueError)
        units = _finite_float(units_in, "units_in", ValueError)
        if credits <= 0 or units <= 0:
            raise ValueError("liquidity inputs must be positive")
        if self._total_shares <= 0:
            minted = credits
        else:
            minted = min(credits / self.credits_reserve,
                         units / self.units_reserve) * self._total_shares
        minted = round(float(minted), 6)
        self.credits_reserve = float(self.credits_reserve + credits)
        self.units_reserve = float(self.units_reserve + units)
        self.shares[lab_id] = round(float(self.shares.get(lab_id, 0.0) + minted), 6)
        self._total_shares = float(self._total_shares + minted)
        return float(minted)

    def remove_liquidity(self, lab_id: str, shares: float) -> tuple[float, float]:
        """Burn ``lab_id``'s LP shares; return pro-rata reserves paid out.

        Returns ``(credits_out, units_out)`` = the lab's fraction of
        each reserve. Raises :class:`AuctionError` (a ``ValueError``)
        before mutating anything if the lab's share balance is
        insufficient.
        """
        if not isinstance(lab_id, str) or not lab_id:
            raise ValueError("lab_id must be a non-empty string")
        amount = _finite_float(shares, "shares", ValueError)
        if amount <= 0:
            raise ValueError("shares must be positive")
        if self._total_shares <= 0:
            raise AuctionError("pool has no outstanding LP shares")
        balance = self.shares_of(lab_id)
        if amount > balance + 1e-9:
            raise AuctionError(
                f"insufficient LP shares: {lab_id} holds {balance}, tried to remove {amount}"
            )
        if amount >= self._total_shares - 1e-12:
            credits_out = float(self.credits_reserve)
            units_out = float(self.units_reserve)
        else:
            fraction = amount / self._total_shares
            credits_out = round(fraction * float(self.credits_reserve), 6)
            units_out = round(fraction * float(self.units_reserve), 6)
        self.credits_reserve = float(self.credits_reserve - credits_out)
        self.units_reserve = float(self.units_reserve - units_out)
        remaining = float(balance - amount)
        self.shares[lab_id] = 0.0 if abs(remaining) <= 1e-9 else round(remaining, 6)
        total_remaining = float(self._total_shares - amount)
        self._total_shares = 0.0 if abs(total_remaining) <= 1e-9 else total_remaining
        return float(credits_out), float(units_out)

    # -- TWAP ---------------------------------------------------------------
    def twap(self, k: int = 10) -> float:
        """Average of the last ``k`` post-swap observation prices.

        Falls back to spot (``price_credits_per_unit``) when no swap
        has been recorded yet. Prefer this over spot as a price feed:
        spot is cheap to move (M5), a TWAP over recorded swaps is the
        in-module oracle consumers should settle against.
        """
        try:
            kk = int(k)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("k must be a positive integer") from exc
        if kk <= 0:
            raise ValueError("k must be a positive integer")
        if not self.observations:
            return float(self.price_credits_per_unit)
        prices = [float(p) for _ts, p in self.observations[-kk:]]
        return float(sum(prices) / len(prices))

    # -- swaps ---------------------------------------------------------------
    def _swap(self, amount_in: float, input_is_credits: bool, *,
              min_out: float = 0.0, deadline=None, now=None, ts=None) -> float:
        amount = _finite_float(amount_in, "amount", ValueError)
        if amount <= 0:
            raise ValueError("amount must be positive")
        min_out_f = _finite_float(min_out, "min_out", ValueError)
        if min_out_f < 0:
            raise ValueError("min_out must be non-negative")
        # Effective clock: explicit ts, else now, else wall time. The
        # same value timestamps the TWAP observation and is compared
        # against the deadline (M5: no mutation if either check fails).
        if ts is not None:
            obs_ts = _finite_float(ts, "ts", ValueError)
        elif now is not None:
            obs_ts = _finite_float(now, "now", ValueError)
        else:
            obs_ts = float(time.time())
        if deadline is not None:
            deadline_f = _finite_float(deadline, "deadline", ValueError)
            if obs_ts > deadline_f:
                raise AuctionError("swap deadline passed")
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
        # Checks before mutating: the swap must never drain (or overflow)
        # either reserve, and must honour min_out. ``out`` is the
        # rounded, caller-visible amount.
        if out >= reserve_out or not math.isfinite(new_reserve_in):
            raise AuctionError("swap would drain the pool reserve")
        if out < min_out_f:
            raise AuctionError(
                f"swap output {out} below min_out {min_out_f} (sandwich/slippage guard)"
            )
        if input_is_credits:
            self.credits_reserve = new_reserve_in
            self.units_reserve = reserve_out - out
        else:
            self.units_reserve = new_reserve_in
            self.credits_reserve = reserve_out - out
        self.observations.append((float(obs_ts), float(self.price_credits_per_unit)))
        if self._observations is not self.observations:
            self._observations.append((float(obs_ts), float(self.price_credits_per_unit)))
        return out

    def buy_units(self, credits_in: float, min_out: float = 0.0,
                  deadline=None, now=None, ts=None) -> float:
        """Pay credits, receive class capacity units.

        Raises :class:`AuctionError` (reserves unchanged) if the
        computed output is below ``min_out`` or ``now``/``ts`` is past
        ``deadline``.
        """
        return self._swap(credits_in, input_is_credits=True,
                          min_out=min_out, deadline=deadline, now=now, ts=ts)

    def sell_units(self, units_in: float, min_out: float = 0.0,
                   deadline=None, now=None, ts=None) -> float:
        """Sell class capacity units back, receive credits.

        Raises :class:`AuctionError` (reserves unchanged) if the
        computed output is below ``min_out`` or ``now``/``ts`` is past
        ``deadline``.
        """
        return self._swap(units_in, input_is_credits=False,
                          min_out=min_out, deadline=deadline, now=now, ts=ts)
