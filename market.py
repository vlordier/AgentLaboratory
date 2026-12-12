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
"""

from __future__ import annotations

import hashlib
import uuid

from identity import canonical_json

__all__ = [
    "SealedBidAuction",
    "batch_double_auction",
    "ClassPool",
    "AuctionError",
]


class AuctionError(ValueError):
    pass


# ---------------------------------------------------------------------------
# 1. Sealed-bid procurement (Vickrey reverse auction)
# ---------------------------------------------------------------------------

class SealedBidAuction:
    def __init__(self, buyer_lab_id: str, task_hash: str, reserve_price: float,
                 auction_id: str | None = None):
        if reserve_price <= 0:
            raise ValueError("reserve_price must be positive")
        self.auction_id = auction_id or f"auction:{uuid.uuid4().hex[:12]}"
        self.buyer_lab_id = buyer_lab_id
        self.task_hash = task_hash
        self.reserve_price = float(reserve_price)
        self._commitments: dict[str, str] = {}   # lab_id -> commitment hash
        self._reveals: dict[str, float] = {}     # lab_id -> price
        self._closed = False

    @staticmethod
    def commitment_for(auction_id: str, lab_id: str, price: float, nonce: str) -> str:
        payload = {"auction_id": auction_id, "bidder": lab_id,
                   "price": float(price), "nonce": nonce}
        return hashlib.sha256(canonical_json(payload)).hexdigest()

    def commit(self, lab_id: str, price: float, nonce: str) -> str:
        if self._closed:
            raise AuctionError("auction already closed")
        if lab_id == self.buyer_lab_id:
            raise AuctionError("buyer cannot bid on own auction")
        if price <= 0:
            raise AuctionError("price must be positive")
        commitment = self.commitment_for(self.auction_id, lab_id, price, nonce)
        self._commitments[lab_id] = commitment
        return commitment

    def reveal(self, lab_id: str, price: float, nonce: str) -> bool:
        if self._closed:
            raise AuctionError("auction already closed")
        expected = self.commitments.get(lab_id)
        if expected is None:
            return False
        if self.commitment_for(self.auction_id, lab_id, price, nonce) != expected:
            return False
        self._reveals[lab_id] = float(price)
        return True

    @property
    def commitments(self) -> dict[str, str]:
        return dict(self._commitments)

    def close(self) -> dict:
        """Settle: lowest eligible (<= reserve) bid wins, pays second price.

        price_paid: if >=2 eligible bids -> min(second-lowest, reserve);
        if exactly 1 -> that bid; if 0 -> no winner (result winner=None).
        """
        if self._closed:
            raise AuctionError("auction already closed")
        self._closed = True
        # Winner must bid <= reserve; payment is the second-lowest bid
        # overall capped at reserve (Vickrey with reserve). A lone bid
        # above reserve wins nothing; a lone eligible bid pays itself.
        ordered = sorted((price, lab) for lab, price in self._reveals.items())
        if not ordered or ordered[0][0] > self.reserve_price:
            return {"auction_id": self.auction_id, "task_hash": self.task_hash,
                    "winner": None, "price_paid": None, "bids": dict(self._reveals)}
        winner_price, winner = ordered[0]
        if len(ordered) >= 2:
            paid = min(ordered[1][0], self.reserve_price)
        else:
            paid = winner_price
        return {"auction_id": self.auction_id, "task_hash": self.task_hash,
                "winner": winner, "price_paid": round(float(paid), 6),
                "winning_bid": float(winner_price), "bids": dict(self._reveals)}


# ---------------------------------------------------------------------------
# 2. Batch double auction (uniform-price clearing for fungible flow)
# ---------------------------------------------------------------------------

def batch_double_auction(orders: list[dict]) -> dict:
    """Clear one batch of buy/sell orders at a uniform price.

    Orders: {"lab_id", "side": "buy"|"sell", "price", "qty"} where price
    is credits per unit (e.g. per 1k tokens) and qty is in units.
    Matching: highest buys against lowest sells while buy >= sell,
    skipping self-trades (same lab both sides). Clearing price is the
    quantity-maximising uniform price; ties break to the median
    candidate price. Returns {"clearing_price", "volume", "trades"}.
    """
    buys, sells = [], []
    for i, o in enumerate(orders):
        if o.get("side") not in ("buy", "sell"):
            raise AuctionError(f"order {i}: side must be buy/sell")
        if float(o["price"]) <= 0 or float(o["qty"]) <= 0:
            raise AuctionError(f"order {i}: price/qty must be positive")
        (buys if o["side"] == "buy" else sells).append(
            {**o, "_remaining": float(o["qty"])}
        )
    buys.sort(key=lambda o: -float(o["price"]))
    sells.sort(key=lambda o: float(o["price"]))
    if not buys or not sells:
        return {"clearing_price": None, "volume": 0.0, "trades": []}

    # Candidate uniform prices: every sell price (and midpoints matter
    # only for reporting; volume is determined by price thresholds).
    candidates = sorted({float(o["price"]) for o in sells})
    best_price, best_volume = None, -1.0
    for p in candidates:
        vol = min(
            sum(o["_remaining"] for o in buys if float(o["price"]) >= p),
            sum(o["_remaining"] for o in sells if float(o["price"]) <= p),
        )
        # self-trade-only volume doesn't count; refined in matching below
        if vol > best_volume:
            best_volume, best_price = vol, p
    if best_price is None or best_volume <= 0:
        # No overlap at any sell price: maybe buys clear below lowest sell? impossible
        # under uniform >= sell constraint; report no trade.
        return {"clearing_price": None, "volume": 0.0, "trades": []}

    trades: list[dict] = []
    volume = 0.0
    bi = si = 0
    while bi < len(buys) and si < len(sells):
        b, s = buys[bi], sells[si]
        if float(b["price"]) < best_price or float(s["price"]) > best_price:
            break
        if b["lab_id"] == s["lab_id"]:  # no self-trades: skip the sell side
            sells.pop(si)
            continue
        qty = min(b["_remaining"], s["_remaining"])
        if qty <= 0:
            break
        trades.append({"buyer": b["lab_id"], "seller": s["lab_id"],
                       "qty": round(qty, 6), "price": float(best_price)})
        volume += qty
        b["_remaining"] -= qty
        s["_remaining"] -= qty
        if b["_remaining"] <= 1e-12:
            bi += 1
        if s["_remaining"] <= 1e-12:
            si += 1
    if volume <= 0:
        return {"clearing_price": None, "volume": 0.0, "trades": []}
    return {"clearing_price": float(best_price), "volume": round(volume, 6), "trades": trades}


# ---------------------------------------------------------------------------
# 3. Per-class AMM liquidity pool (constant product, fee to reserves)
# ---------------------------------------------------------------------------

class ClassPool:
    """credits <-> hardware-class capacity units, x*y=k with fee retained.

    ``units`` are class capacity units (e.g. reference accelerator-hours
    for ``nvidia-v100-16gb``). Price (units per credit) moves against
    buyers as they consume — utilisation regulation emerges from the
    curve instead of an admin setpoint.
    """

    def __init__(self, class_id: str, credits_reserve: float, units_reserve: float,
                 fee_bps: int = 30):
        if credits_reserve <= 0 or units_reserve <= 0:
            raise ValueError("reserves must be positive")
        self.class_id = class_id
        self.credits_reserve = float(credits_reserve)
        self.units_reserve = float(units_reserve)
        self.fee_bps = int(fee_bps)

    @property
    def price_units_per_credit(self) -> float:
        return self.units_reserve / self.credits_reserve

    @property
    def price_credits_per_unit(self) -> float:
        return self.credits_reserve / self.units_reserve

    def _swap(self, amount_in: float, input_is_credits: bool) -> float:
        if amount_in <= 0:
            raise ValueError("amount must be positive")
        fee_factor = 1.0 - self.fee_bps / 10_000.0
        eff = amount_in * fee_factor
        if input_is_credits:
            out = self.units_reserve * eff / (self.credits_reserve + eff)
            self.credits_reserve += amount_in
            self.units_reserve -= out
        else:
            out = self.credits_reserve * eff / (self.units_reserve + eff)
            self.units_reserve += amount_in
            self.credits_reserve -= out
        return round(out, 6)

    def buy_units(self, credits_in: float) -> float:
        """Pay credits, receive class capacity units."""
        return self._swap(credits_in, input_is_credits=True)

    def sell_units(self, units_in: float) -> float:
        """Sell class capacity units back, receive credits."""
        return self._swap(units_in, input_is_credits=False)
