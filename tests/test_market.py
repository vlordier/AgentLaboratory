"""Tests for market.py auctions/AMM + settlement through credits.CreditLedger."""

import hashlib
import inspect
import time

import pytest

import market as market_module
from credits import PROTOCOL_GENESIS_TS as T0
from credits import CreditLedger
from identity import generate_identity, verify_json
from market import (
    AuctionError,
    ClassPool,
    SealedBidAuction,
    batch_double_auction,
    make_signed_order,
    settle_on_delivery,
)


def _nonce(tag):
    """Nonce satisfying the >=16-char sealed-bid entropy guard."""
    return f"nonce-{tag}-0123456789abcdef"


class _FakeClock:
    """Stand-in for the ``time`` module as used by market.py (``time.time()``)."""

    def __init__(self):
        self.now = time.time()

    def time(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    """Fake clock patched into market.time so mandatory deadlines are deterministic."""
    fake = _FakeClock()
    monkeypatch.setattr(market_module, "time", fake)
    return fake


def _future_deadlines():
    now = time.time()
    return {"commit_deadline": now + 3600, "reveal_deadline": now + 7200}


def _clock_deadlines(clock):
    return {"commit_deadline": clock.now + 3600,
            "reveal_deadline": clock.now + 7200}


def _auction_with_bids(bidder_prices, clock, reserve=100.0, buyer=None, **kwargs):
    """SealedBidAuction with each (identity, price) committed and revealed.

    Deadlines are mandatory, so they are taken from the fake ``clock``;
    after the reveals the clock is advanced past ``reveal_deadline`` so
    the caller can ``close()`` immediately.
    """
    buyer = buyer or generate_identity("buyer")
    kwargs.setdefault("auction_id", "auction:test")
    for key, value in _clock_deadlines(clock).items():
        kwargs.setdefault(key, value)
    a = SealedBidAuction(
        buyer.lab_id, "task:1", reserve_price=reserve, **kwargs,
    )
    for ident, price in bidder_prices:
        nonce = _nonce(ident.name or ident.lab_id)
        a.commit(ident, price, nonce)
        assert a.reveal(ident, price, nonce) is True
    clock.now = max(clock.now, a.reveal_deadline + 1)
    return a


def _identities(*names):
    return {name: generate_identity(name) for name in names}


# ---------------------------------------------------------------------------
# Sealed-bid auction
# ---------------------------------------------------------------------------

def test_sealed_vickrey_second_price(clock):
    a_ident, b_ident, c_ident = (generate_identity(n) for n in "abc")
    buyer = generate_identity("buyer")
    a = _auction_with_bids(
        [(a_ident, 5.0), (b_ident, 9.0), (c_ident, 20.0)], clock, buyer=buyer,
    )
    result = a.close()
    assert result["winner"] == a_ident.lab_id
    assert result["price_paid"] == 9.0  # second price, not winning bid
    assert result["winning_bid"] == 5.0
    assert result["buyer_lab_id"] == buyer.lab_id
    # Audit attribution: bidder public keys recorded at commit time.
    assert result["bidder_public_keys"][a_ident.lab_id] == a_ident.public_key_der().hex()
    assert result["bidder_public_keys"][b_ident.lab_id] == b_ident.public_key_der().hex()
    # Deposits: default 10% of reserve (100) recorded for every committer.
    assert result["deposits"] == {
        a_ident.lab_id: 10.0, b_ident.lab_id: 10.0, c_ident.lab_id: 10.0,
    }
    assert result["slashable"] == []
    assert result["forfeit_total"] == 0.0


def test_sealed_single_bid_and_reserve_cap(clock):
    a_ident, b_ident = generate_identity("a"), generate_identity("b")
    a = _auction_with_bids([(a_ident, 7.0)], clock, reserve=50.0)
    assert a.close()["price_paid"] == 7.0

    b = _auction_with_bids([(a_ident, 40.0), (b_ident, 80.0)], clock, reserve=50.0)
    result = b.close()
    assert result["winner"] == a_ident.lab_id
    assert result["price_paid"] == 50.0  # second price capped at reserve


def test_sealed_no_eligible_and_bad_reveal(clock):
    buyer, bidder, pricey, late = (generate_identity(n) for n in
                                   ("buyer", "a", "pricey", "late"))
    uncommitted = generate_identity("uncommitted")
    a = SealedBidAuction(buyer.lab_id, "task:1", reserve_price=10.0,
                         auction_id="auction:x", **_clock_deadlines(clock))
    nonce = _nonce("a")
    a.commit(bidder, 3.0, nonce)
    assert a.reveal(bidder, 4.0, nonce) is False  # wrong price vs commitment
    assert a.reveal(bidder, 3.0, _nonce("wrong")) is False
    assert a.reveal(uncommitted, 1.0, _nonce("n")) is False
    assert a.reveal(bidder, 3.0, nonce) is True
    a.commit(pricey, 999.0, _nonce("pricey"))
    assert a.reveal(pricey, 999.0, _nonce("pricey")) is True  # above reserve -> ineligible
    clock.now = a.reveal_deadline + 1
    result = a.close()
    assert result["winner"] == bidder.lab_id
    assert result["slashable"] == []
    with pytest.raises(AuctionError):
        a.commit(late, 1.0, _nonce("late"))


def test_sealed_string_bidder_rejected():
    """Bare lab-id strings prove nothing: identity objects are required."""
    bidder = generate_identity("bidder")
    a = SealedBidAuction("lab:buyer", "task:1", reserve_price=10.0,
                         auction_id="auction:s", **_future_deadlines())
    with pytest.raises(TypeError, match="identity"):
        a.commit(bidder.lab_id, 1.0, _nonce("x"))
    with pytest.raises(TypeError, match="identity"):
        a.commit("lab:a", 1.0, _nonce("x"))
    with pytest.raises(TypeError, match="identity"):
        a.reveal(bidder.lab_id, 1.0, _nonce("x"))


def test_sealed_recommit_rejected_no_overwrite():
    bidder = generate_identity("bidder")
    a = SealedBidAuction("lab:buyer", "task:1", reserve_price=100.0,
                         auction_id="auction:r", **_future_deadlines())
    first = a.commit(bidder, 5.0, _nonce("first"))
    with pytest.raises(AuctionError):
        a.commit(bidder, 7.0, _nonce("second"))
    # Original commitment stands; the would-be overwrite does not verify.
    assert a.commitments[bidder.lab_id] == first
    assert a.reveal(bidder, 7.0, _nonce("second")) is False
    assert a.reveal(bidder, 5.0, _nonce("first")) is True


def test_sealed_short_nonce_rejected():
    bidder = generate_identity("bidder")
    a = SealedBidAuction("lab:buyer", "task:1", reserve_price=100.0,
                         auction_id="auction:n", **_future_deadlines())
    for bad in ("", "short", "0123456789abcde"):  # 0, 5 and 15 chars
        with pytest.raises(AuctionError):
            a.commit(bidder, 5.0, bad)
    a.commit(bidder, 5.0, "0123456789abcdef")  # exactly 16 chars: accepted
    assert a.reveal(bidder, 5.0, "0123456789abcdef") is True


def test_sealed_finite_price_reserve_and_deposit():
    bidder = generate_identity("bidder")
    a = SealedBidAuction("lab:buyer", "task:1", reserve_price=100.0,
                         auction_id="auction:f", bid_deposit_credits=12.5,
                         **_future_deadlines())
    assert a.bid_deposit_credits == 12.5
    # Default deposit: 10% of reserve.
    default = SealedBidAuction("lab:buyer", "task:1", reserve_price=100.0,
                               auction_id="auction:fd", **_future_deadlines())
    assert default.bid_deposit_credits == 10.0
    # Deposits must be positive and finite.
    for bad_deposit in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            SealedBidAuction("lab:buyer", "t", reserve_price=10.0,
                             bid_deposit_credits=bad_deposit, **_future_deadlines())
    for bad_price in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(AuctionError):
            a.commit(bidder, bad_price, _nonce("p"))
    for bad_reserve in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            SealedBidAuction("lab:buyer", "t", reserve_price=bad_reserve,
                             **_future_deadlines())


def test_sealed_missing_deadlines_raise():
    """M3: commit_deadline and reveal_deadline are both mandatory."""
    future = time.time() + 3600
    with pytest.raises(ValueError):
        SealedBidAuction("lab:buyer", "t", reserve_price=10.0)
    with pytest.raises(ValueError):
        SealedBidAuction("lab:buyer", "t", reserve_price=10.0,
                         commit_deadline=None, reveal_deadline=future)
    with pytest.raises(ValueError):
        SealedBidAuction("lab:buyer", "t", reserve_price=10.0,
                         commit_deadline=future, reveal_deadline=None)
    # Both supplied: constructs fine.
    SealedBidAuction("lab:buyer", "t", reserve_price=10.0,
                     commit_deadline=future, reveal_deadline=future + 3600)


def test_sealed_phase_deadlines(clock):
    bidder, other = generate_identity("bidder"), generate_identity("other")

    # Commit after commit_deadline -> rejected.
    a = SealedBidAuction("lab:buyer", "task:1", reserve_price=100.0,
                         auction_id="auction:d1",
                         commit_deadline=clock.now - 1,
                         reveal_deadline=clock.now + 3600)
    with pytest.raises(AuctionError, match="commit"):
        a.commit(bidder, 5.0, _nonce("d1"))

    # Reveal after reveal_deadline -> rejected (commit itself was in time).
    b = SealedBidAuction("lab:buyer", "task:1", reserve_price=100.0,
                         auction_id="auction:d2", **_clock_deadlines(clock))
    b.commit(bidder, 5.0, _nonce("d2"))
    clock.now = b.reveal_deadline + 1
    with pytest.raises(AuctionError, match="reveal"):
        b.reveal(bidder, 5.0, _nonce("d2"))

    # Close before reveal_deadline -> rejected, and auction stays open.
    c = SealedBidAuction("lab:buyer", "task:1", reserve_price=100.0,
                         auction_id="auction:d3", **_clock_deadlines(clock))
    c.commit(bidder, 5.0, _nonce("d3"))
    assert c.reveal(bidder, 5.0, _nonce("d3")) is True
    with pytest.raises(AuctionError, match="close"):
        c.close()
    # Still open: another bidder can commit+reveal after the failed close.
    c.commit(other, 9.0, _nonce("d3b"))
    assert c.reveal(other, 9.0, _nonce("d3b")) is True
    clock.now = c.reveal_deadline + 1
    result = c.close()
    assert result["winner"] == bidder.lab_id
    assert result["price_paid"] == 9.0


def test_sealed_buyer_shill_and_excluded_rejected():
    buyer = generate_identity("buyer")
    excluded = generate_identity("excluded")
    honest = generate_identity("honest")

    # The buyer's own identity cannot bid (derived lab == buyer lab).
    a = SealedBidAuction(buyer.lab_id, "task:1", reserve_price=100.0,
                         auction_id="auction:b", **_future_deadlines())
    with pytest.raises(AuctionError):
        a.commit(buyer, 1.0, _nonce("buyer"))

    # An object merely *claiming* the buyer's lab_id is also turned away.
    class _ClaimingBuyer:
        lab_id = buyer.lab_id

        def public_key_der(self):
            return honest.public_key_der()

    with pytest.raises(AuctionError):
        a.commit(_ClaimingBuyer(), 1.0, _nonce("claim"))

    # Explicitly excluded labs cannot bid; everyone else can.
    b = SealedBidAuction(buyer.lab_id, "task:1", reserve_price=100.0,
                         auction_id="auction:e", excluded_lab_ids={excluded.lab_id},
                         **_future_deadlines())
    with pytest.raises(AuctionError):
        b.commit(excluded, 1.0, _nonce("excluded"))
    b.commit(honest, 1.0, _nonce("honest"))
    assert b.reveal(honest, 1.0, _nonce("honest")) is True


def test_sealed_lab_derived_from_public_key_not_claimed_string(clock):
    """A lying .lab_id attribute is ignored; the derived id is recorded."""
    real = generate_identity("real")

    class _StubIdentity:
        lab_id = "lab:liar-spoof"  # claimed string must be ignored for recording

        def public_key_der(self):
            return real.public_key_der()

    a = SealedBidAuction("lab:buyer", "task:1", reserve_price=100.0,
                         auction_id="auction:stub", **_clock_deadlines(clock))
    a.commit(_StubIdentity(), 5.0, _nonce("stub"))
    assert real.lab_id in a.commitments
    assert "lab:liar-spoof" not in a.commitments
    # Reveal with the real identity (same key) verifies against the stub's commitment.
    assert a.reveal(real, 5.0, _nonce("stub")) is True
    clock.now = a.reveal_deadline + 1
    result = a.close()
    assert result["winner"] == real.lab_id
    assert result["bidder_public_keys"][real.lab_id] == real.public_key_der().hex()


def test_sealed_tie_break_by_auction_hash(clock):
    """Equal prices: winner is sha256(auction_id+lab_id)-smallest, not lab-string order."""
    x, y = generate_identity("tie-x"), generate_identity("tie-y")
    a = _auction_with_bids([(x, 5.0), (y, 5.0)], clock, auction_id="auction:tie")
    expected = min(
        (x.lab_id, y.lab_id),
        key=lambda lab: hashlib.sha256(("auction:tie" + lab).encode()).hexdigest(),
    )
    result = a.close()
    assert result["winner"] == expected
    assert result["price_paid"] == 5.0


def test_sealed_deposit_forfeit_on_non_reveal(clock):
    """M3: committed-but-not-revealed bidders are slashable for their deposit."""
    buyer = generate_identity("buyer")
    revealer = generate_identity("revealer")
    withholder = generate_identity("withholder")
    a = SealedBidAuction(buyer.lab_id, "task:1", reserve_price=100.0,
                         auction_id="auction:forfeit", **_clock_deadlines(clock))
    a.commit(revealer, 5.0, _nonce("revealer"))
    a.commit(withholder, 1.0, _nonce("withholder"))  # never reveals
    assert a.reveal(revealer, 5.0, _nonce("revealer")) is True
    clock.now = a.reveal_deadline + 1
    result = a.close()
    assert result["winner"] == revealer.lab_id
    # Default deposit is 10% of the 100 reserve for each committer.
    assert result["deposits"] == {revealer.lab_id: 10.0, withholder.lab_id: 10.0}
    assert result["slashable"] == [withholder.lab_id]
    assert result["forfeit_total"] == 10.0


# ---------------------------------------------------------------------------
# Batch double auction (signed orders required)
# ---------------------------------------------------------------------------

def test_make_signed_order_structure():
    ident = generate_identity("signer")
    order = make_signed_order(ident, "buy", 2.0, 10)
    assert order["lab_id"] == ident.lab_id
    assert order["signer_public_key"] == ident.public_key_der().hex()
    core = {"lab_id": ident.lab_id, "side": "buy", "price": 2.0, "qty": 10.0}
    assert verify_json(ident.public_key_der(), core, order["signature"]) is True
    # ts is attached unsigned: present in the dict, absent from the core.
    timed = make_signed_order(ident, "buy", 2.0, 10, ts=1234.5)
    assert timed["ts"] == 1234.5
    assert timed["signature"] == order["signature"]


def test_batch_double_auction_uniform_clearing():
    ids = _identities("buyer1", "buyer2", "seller1", "seller2")
    orders = [
        make_signed_order(ids["buyer1"], "buy", 3.0, 10),
        make_signed_order(ids["buyer2"], "buy", 1.5, 10),
        make_signed_order(ids["seller1"], "sell", 1.0, 10),
        make_signed_order(ids["seller2"], "sell", 2.0, 10),
    ]
    result = batch_double_auction(orders)
    assert result["rejected_orders"] == []
    # At price 1.0: demand 20 (both buys >=1), supply 10 -> volume 10.
    assert result["volume"] == 10.0
    assert result["clearing_price"] is not None
    total_paid = sum(t["qty"] * t["price"] for t in result["trades"])
    assert total_paid == pytest.approx(result["volume"] * result["clearing_price"])
    # no trade at a price above buyer's bid or below seller's ask
    asks = {ids["seller1"].lab_id: 1.0, ids["seller2"].lab_id: 2.0}
    bids = {ids["buyer1"].lab_id: 3.0, ids["buyer2"].lab_id: 1.5}
    for t in result["trades"]:
        assert t["price"] <= bids[t["buyer"]] and t["price"] >= asks[t["seller"]]


def test_batch_double_auction_no_cross_and_self_trade():
    ids = _identities("x", "y")
    orders = [
        make_signed_order(ids["x"], "buy", 1.0, 5),
        make_signed_order(ids["y"], "sell", 2.0, 5),
    ]
    result = batch_double_auction(orders)
    assert result["trades"] == []
    assert result["clearing_price"] is None
    assert result["rejected_orders"] == []

    self_orders = [
        make_signed_order(ids["x"], "buy", 5.0, 5),
        make_signed_order(ids["x"], "sell", 1.0, 5),
        make_signed_order(ids["y"], "sell", 1.0, 5),
    ]
    result = batch_double_auction(self_orders)
    assert all(t["buyer"] != t["seller"] for t in result["trades"])
    assert result["volume"] == 5.0


def test_batch_double_auction_liquidity_kill_self_trade():
    """Attacker wash orders must not kill honest liquidity (review scenario).

    Attacker posts buy 1@100 and sell 1000@1 under one lab; honest
    buyer wants 1000@99 and honest seller offers 1000@50. The old
    matcher popped the attacker's whole sell order on the self-pair,
    stranding the honest flow; the old volume estimate also counted
    self-trade volume. Correct clearing: 50, volume 1001 (attacker buy
    lifts 1 from the honest seller; honest buy lifts the attacker's
    1000 sell), with no self-trade and the honest seller participating.
    """
    ids = _identities("attacker", "honest-buy", "honest-seller")
    orders = [
        make_signed_order(ids["attacker"], "buy", 100.0, 1),
        make_signed_order(ids["attacker"], "sell", 1.0, 1000),
        make_signed_order(ids["honest-buy"], "buy", 99.0, 1000),
        make_signed_order(ids["honest-seller"], "sell", 50.0, 1000),
    ]
    result = batch_double_auction(orders)
    assert result["rejected_orders"] == []
    assert result["volume"] == 1001.0
    assert result["clearing_price"] == 50.0
    assert all(t["buyer"] != t["seller"] for t in result["trades"])
    assert any(t["seller"] == ids["honest-seller"].lab_id for t in result["trades"])
    bids = {ids["attacker"].lab_id: 100.0, ids["honest-buy"].lab_id: 99.0}
    asks = {ids["attacker"].lab_id: 1.0, ids["honest-seller"].lab_id: 50.0}
    for t in result["trades"]:
        assert t["price"] <= bids[t["buyer"]] and t["price"] >= asks[t["seller"]]
    assert sum(t["qty"] for t in result["trades"]) == pytest.approx(result["volume"])


def test_batch_double_auction_self_only_volume_is_phantom():
    """Volume that exists only as a self-trade must not clear at all."""
    ids = _identities("x")
    orders = [
        make_signed_order(ids["x"], "buy", 10.0, 100),
        make_signed_order(ids["x"], "sell", 1.0, 100),
    ]
    result = batch_double_auction(orders)
    assert result["clearing_price"] is None
    assert result["volume"] == 0.0
    assert result["trades"] == []
    assert result["rejected_orders"] == []


def test_batch_double_auction_finite_validation():
    ident = generate_identity("finite")
    for field, bad in (("price", float("nan")), ("price", float("inf")),
                       ("qty", float("nan")), ("qty", float("inf")),
                       ("qty", 0.0), ("qty", -1.0), ("price", 0.0), ("price", -2.0)):
        price = bad if field == "price" else 1.0
        qty = bad if field == "qty" else 1.0
        order = make_signed_order(ident, "buy", price, qty)
        with pytest.raises(AuctionError):
            batch_double_auction([order])


def test_batch_double_auction_unsigned_and_tampered_rejected():
    """M4: legacy unsigned orders and tampered signed orders are rejected."""
    ids = _identities("honest-buyer", "honest-seller", "tamperer")
    tampered = make_signed_order(ids["tamperer"], "sell", 1.0, 1000)
    tampered = {**tampered, "price": 0.2}  # signature no longer matches the core
    unsigned = {"lab_id": "lab:unsigned-seller", "side": "sell",
                "price": 0.1, "qty": 1000}
    orders = [
        make_signed_order(ids["honest-buyer"], "buy", 2.0, 10),
        make_signed_order(ids["honest-seller"], "sell", 1.0, 10),
        unsigned,
        tampered,
    ]
    result = batch_double_auction(orders)
    # The cheap unsigned/tampered sells would have set the price at
    # 0.1/0.2 if counted; the honest book clears at 1.0 instead.
    assert result["clearing_price"] == 1.0
    assert result["volume"] == 10.0
    rejected = {r["lab_id"]: r["reason"] for r in result["rejected_orders"]}
    assert rejected == {
        "lab:unsigned-seller": "unsigned",
        ids["tamperer"].lab_id: "invalid-signature",
    }


def test_batch_double_auction_balance_of_exclusion():
    ids = _identities("broke-buyer", "honest-buyer", "seller1", "seller2")
    balances = {
        ids["broke-buyer"].lab_id: 10.0,      # cannot cover 100 * 3.0
        ids["honest-buyer"].lab_id: 1000.0,
        ids["seller1"].lab_id: 1000.0,
        ids["seller2"].lab_id: 1000.0,
    }
    orders = [
        make_signed_order(ids["broke-buyer"], "buy", 3.0, 100),
        make_signed_order(ids["honest-buyer"], "buy", 2.5, 10),
        make_signed_order(ids["seller1"], "sell", 1.0, 10),
        make_signed_order(ids["seller2"], "sell", 2.0, 10),
    ]
    result = batch_double_auction(
        orders, balance_of=lambda lab: balances.get(lab, 0.0))
    assert result["clearing_price"] == 1.0
    assert result["volume"] == 10.0
    assert result["rejected_orders"] == [
        {"lab_id": ids["broke-buyer"].lab_id, "reason": "insufficient-balance"},
    ]
    assert all(t["buyer"] != ids["broke-buyer"].lab_id for t in result["trades"])


def test_batch_double_auction_owner_of_self_trade_skip():
    """M4: two labs under one root owner cannot trade with each other."""
    ids = _identities("sybil-a", "sybil-b", "honest-buyer", "honest-seller")
    owner_of = {
        ids["sybil-a"].lab_id: "root:attacker",
        ids["sybil-b"].lab_id: "root:attacker",
    }

    def owner(lab):
        return owner_of.get(lab, lab)

    pure = [
        make_signed_order(ids["sybil-a"], "buy", 10.0, 100),
        make_signed_order(ids["sybil-b"], "sell", 1.0, 100),
    ]
    result = batch_double_auction(pure, owner_of=owner_of)
    assert result["clearing_price"] is None
    assert result["volume"] == 0.0
    assert result["trades"] == []

    # Cross-owner legs of the same orders still fill: the self-pair is
    # skipped as a pairing, neither order is discarded.
    orders = [
        make_signed_order(ids["sybil-a"], "buy", 10.0, 100),
        make_signed_order(ids["sybil-b"], "sell", 1.0, 100),
        make_signed_order(ids["honest-buyer"], "buy", 2.0, 100),
        make_signed_order(ids["honest-seller"], "sell", 2.0, 100),
    ]
    result = batch_double_auction(orders, owner_of=owner_of)
    assert result["clearing_price"] == 2.0
    assert result["volume"] == 200.0
    assert all(owner(t["buyer"]) != owner(t["seller"]) for t in result["trades"])
    assert any(t["buyer"] == ids["sybil-a"].lab_id
               and t["seller"] == ids["honest-seller"].lab_id
               for t in result["trades"])
    assert any(t["buyer"] == ids["honest-buyer"].lab_id
               and t["seller"] == ids["sybil-b"].lab_id
               for t in result["trades"])


def test_batch_double_auction_dust_does_not_set_price():
    """M4: sub-min_qty sells may fill but cannot pin the clearing price."""
    ids = _identities("dust-seller", "honest-seller", "honest-buyer")
    honest = [
        make_signed_order(ids["honest-buyer"], "buy", 2.0, 1000),
        make_signed_order(ids["honest-seller"], "sell", 1.0, 1000),
    ]
    # Dust ask at 1.99 (the review's pinning probe): with dust-only
    # pricing the batch would clear at 1.99; correctly it clears at 1.0.
    dust_high = make_signed_order(ids["dust-seller"], "sell", 1.99, 0.5)
    result = batch_double_auction([*honest, dust_high])
    assert result["clearing_price"] == 1.0
    assert result["volume"] == 1000.0

    # Dust below the honest ask fills at the honest price but does not set it.
    dust_low = make_signed_order(ids["dust-seller"], "sell", 0.5, 0.5)
    deep_buy = make_signed_order(ids["honest-buyer"], "buy", 2.0, 2000)
    result = batch_double_auction(
        [deep_buy, honest[1], dust_low])
    assert result["clearing_price"] == 1.0
    assert result["volume"] == 1000.5
    assert any(t["seller"] == ids["dust-seller"].lab_id and t["qty"] == 0.5
               and t["price"] == 1.0 for t in result["trades"])


def test_batch_double_auction_close_ts_excludes_late_orders():
    ids = _identities("buyer", "seller", "late-seller")
    orders = [
        make_signed_order(ids["buyer"], "buy", 3.0, 10, ts=1000.0),
        make_signed_order(ids["seller"], "sell", 1.0, 10, ts=1500.0),
        make_signed_order(ids["late-seller"], "sell", 1.5, 10, ts=2500.0),
    ]
    result = batch_double_auction(orders, close_ts=2000.0, now=2000.0)
    assert result["clearing_price"] == 1.0
    assert result["volume"] == 10.0
    assert result["rejected_orders"] == [
        {"lab_id": ids["late-seller"].lab_id, "reason": "after-close"},
    ]


# ---------------------------------------------------------------------------
# ClassPool AMM
# ---------------------------------------------------------------------------

def test_class_pool_amm_slippage_and_fee():
    pool = ClassPool("apple-m4-pro-48gb", credits_reserve=1000.0, units_reserve=1000.0)
    p0 = pool.price_credits_per_unit
    units_before = pool.units_reserve
    out1 = pool.buy_units(100.0)
    assert 0 < out1 < 100.0  # slippage: average price worse than spot
    # Rounded out is the amount actually deducted from the units reserve.
    assert units_before - pool.units_reserve == pytest.approx(out1)
    assert pool.price_credits_per_unit > p0  # price rose against buyer
    k_before = pool.credits_reserve * pool.units_reserve
    pool.sell_units(out1 * 0.5)
    assert pool.credits_reserve * pool.units_reserve >= k_before - 1e-6  # fee retained
    with pytest.raises(ValueError):
        pool.buy_units(0)


def test_class_pool_validation_and_drain_guard():
    for bad_reserve in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ClassPool("c", credits_reserve=bad_reserve, units_reserve=1000.0)
        with pytest.raises(ValueError):
            ClassPool("c", credits_reserve=1000.0, units_reserve=bad_reserve)
    # M5: creator fee capped at 10% (1000 bps).
    for bad_fee in (-1, 1001, 10_000, 10_001, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ClassPool("c", credits_reserve=1000.0, units_reserve=1000.0, fee_bps=bad_fee)
    # Boundary fees are legal.
    ClassPool("c", credits_reserve=1000.0, units_reserve=1000.0, fee_bps=0)
    ClassPool("c", credits_reserve=1000.0, units_reserve=1000.0, fee_bps=1000)

    pool = ClassPool("c", credits_reserve=1000.0, units_reserve=1000.0)
    for bad_amount in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            pool.buy_units(bad_amount)
        with pytest.raises(ValueError):
            pool.sell_units(bad_amount)

    # A swap whose rounded output would drain the reserve is rejected
    # before any reserve moves.
    before = (pool.credits_reserve, pool.units_reserve)
    with pytest.raises(AuctionError):
        pool.buy_units(1e15)
    assert (pool.credits_reserve, pool.units_reserve) == before


def test_class_pool_min_out_and_deadline_rejection():
    """M5: min_out/deadline failures raise before any reserve moves."""
    pool = ClassPool("c", credits_reserve=1000.0, units_reserve=1000.0, fee_bps=0)
    before = (pool.credits_reserve, pool.units_reserve)
    with pytest.raises(AuctionError):
        pool.buy_units(100.0, min_out=91.0)  # true out is ~90.909091
    assert (pool.credits_reserve, pool.units_reserve) == before
    assert pool.observations == []

    out = pool.buy_units(100.0, min_out=90.0, now=1000.0)
    assert out == pytest.approx(90.909091)

    before = (pool.credits_reserve, pool.units_reserve)
    with pytest.raises(AuctionError):
        pool.buy_units(10.0, deadline=1000.0, now=1001.0)
    assert (pool.credits_reserve, pool.units_reserve) == before
    with pytest.raises(AuctionError):
        pool.sell_units(10.0, min_out=1e9)
    assert (pool.credits_reserve, pool.units_reserve) == before
    # A swap inside its deadline still goes through.
    pool.sell_units(1.0, deadline=2000.0, now=1500.0)


def test_class_pool_lp_add_remove_pro_rata():
    pool = ClassPool("c", credits_reserve=1000.0, units_reserve=1000.0,
                     fee_bps=0, lp_lab_id="lab:seed")
    # Seed: 1 share per credit, minted to lp_lab_id.
    assert pool.total_shares == 1000.0
    assert pool.shares_of("lab:seed") == 1000.0
    assert pool.shares_of("lab:alice") == 0.0

    minted = pool.add_liquidity("lab:alice", 100.0, 100.0)
    assert minted == pytest.approx(100.0)
    assert pool.shares_of("lab:alice") == pytest.approx(100.0)
    assert pool.total_shares == pytest.approx(1100.0)
    assert (pool.credits_reserve, pool.units_reserve) == (1100.0, 1100.0)

    # Skewed deposit: shares mint on the limiting leg, but BOTH full
    # amounts join the reserves (excess stays in the pool).
    minted = pool.add_liquidity("lab:bob", 110.0, 55.0)
    assert minted == pytest.approx(55.0)
    assert pool.shares_of("lab:bob") == pytest.approx(55.0)
    assert pool.total_shares == pytest.approx(1155.0)
    assert (pool.credits_reserve, pool.units_reserve) == (1210.0, 1155.0)

    credits_out, units_out = pool.remove_liquidity("lab:alice", 100.0)
    assert credits_out == pytest.approx(100.0 / 1155.0 * 1210.0)
    assert units_out == pytest.approx(100.0)
    assert pool.shares_of("lab:alice") == 0.0
    assert pool.total_shares == pytest.approx(1055.0)
    assert pool.credits_reserve == pytest.approx(1210.0 - credits_out)
    assert pool.units_reserve == pytest.approx(1155.0 - units_out)

    # Overdrawing shares is rejected before anything moves.
    before = (pool.credits_reserve, pool.units_reserve, pool.total_shares)
    with pytest.raises(AuctionError):
        pool.remove_liquidity("lab:alice", 1.0)
    with pytest.raises(AuctionError):
        pool.remove_liquidity("lab:bob", 56.0)
    assert (pool.credits_reserve, pool.units_reserve, pool.total_shares) == before


def test_class_pool_twap_after_swaps():
    pool = ClassPool("c", credits_reserve=1000.0, units_reserve=1000.0, fee_bps=0)
    # No observations yet: TWAP falls back to spot.
    assert pool.twap() == pytest.approx(pool.price_credits_per_unit)

    pool.buy_units(100.0, now=1000.0)
    pool.sell_units(10.0, now=1010.0)
    assert len(pool.observations) == 2
    assert pool.observations[0][0] == 1000.0
    assert pool.observations[1][0] == 1010.0
    prices = [p for _ts, p in pool.observations]
    assert pool.twap() == pytest.approx(sum(prices) / len(prices))
    assert pool.twap(k=1) == pytest.approx(prices[-1])
    assert pool.twap(k=2) == pytest.approx(sum(prices) / 2)

    # Explicit ts is honoured as the observation timestamp.
    pool.buy_units(10.0, ts=2000.0)
    assert pool.observations[-1][0] == 2000.0
    assert len(pool.observations) == 3


# ---------------------------------------------------------------------------
# Settlement via credits
# ---------------------------------------------------------------------------

def _earn_credits(ledger, issuer, cosigner, subject_lab_id):
    """Earn credits to ``subject_lab_id`` under the ledger's current API.

    Uses a 64-hex reference, genesis-window ts, token factor 1.0 and
    neutral utilization; passes a cosigner/second verifier only if the
    current ``issue_earn`` signature accepts one (it may require two
    verifiers under newer credits rules).
    """
    params = inspect.signature(ledger.issue_earn).parameters
    kwargs = {}
    if "reference" in params:
        kwargs["reference"] = hashlib.sha256(b"task:infer-verification").hexdigest()
    if "ts" in params:
        kwargs["ts"] = float(T0)
    if "hardware_factor" in params:
        kwargs["hardware_factor"] = 1.0
    if "utilization" in params:
        kwargs["utilization"] = None
    if "passport_slug" in params:
        kwargs["passport_slug"] = None
    placed = False
    if "cosigner_identities" in params:
        # Current credits API: issuer plus a tuple of cosigner identities.
        kwargs["cosigner_identities"] = (cosigner,)
        placed = True
    for name in (("cosigner", "co_signer", "second_verifier",
                  "additional_verifier", "countersigner", "co_verifier")
                 if not placed else ()):
        if name in params:
            kwargs[name] = cosigner
            placed = True
            break
    if not placed:
        if "cosigners" in params:
            kwargs["cosigners"] = [cosigner]
        elif "co_signers" in params:
            kwargs["co_signers"] = [cosigner]
        elif "verifiers" in params:
            kwargs["verifiers"] = [issuer, cosigner]
    return ledger.issue_earn(
        issuer, subject_lab_id, "inference_tokens", 100_000, **kwargs)


def test_auction_settlement_via_credits(tmp_path, clock):
    buyer = generate_identity("buyer")
    provider = generate_identity("provider")
    rival = generate_identity("rival")
    try:
        # Genesis-window ts for the earn (T0) would expire under the
        # protocol expiry before a wall-clock spend; pin the ledger
        # clock just after genesis and disable expiry for this test.
        ledger = CreditLedger(tmp_path / "credits.jsonl", expiry_days=None,
                              now_fn=lambda: float(T0) + 3600)
    except TypeError:
        ledger = CreditLedger(tmp_path / "credits.jsonl")
    _earn_credits(ledger, rival, provider, buyer.lab_id)
    buyer_before = ledger.balance(buyer.lab_id)
    assert buyer_before > 9.0

    auction = _auction_with_bids(
        [(provider, 5.0), (rival, 9.0)], clock,
        buyer=buyer, auction_id="auction:settle",
    )
    result = auction.close()
    assert result["winner"] == provider.lab_id and result["price_paid"] == 9.0
    assert result["bidder_public_keys"][provider.lab_id] == provider.public_key_der().hex()
    assert result["buyer_lab_id"] == buyer.lab_id

    delivery_ref = hashlib.sha256(b"delivery:infer-result").hexdigest()
    returned, spend = settle_on_delivery(result, delivery_ref, ledger, buyer)
    assert returned is result
    assert spend["credit_to"] == provider.lab_id
    assert spend["reason"] == f"auction:settle:{delivery_ref}"
    assert ledger.balance(buyer.lab_id) == pytest.approx(buyer_before - 9.0)
    assert ledger.balance(provider.lab_id) == pytest.approx(9.0 * 0.99)
    assert ledger.verify_chain() is True


def test_settle_on_delivery_wrong_buyer_and_bad_inputs(tmp_path, clock):
    buyer = generate_identity("buyer")
    provider = generate_identity("provider")
    rival = generate_identity("rival")
    ledger = CreditLedger(tmp_path / "credits.jsonl")
    auction = _auction_with_bids(
        [(provider, 5.0)], clock, buyer=buyer, auction_id="auction:settle-bad")
    result = auction.close()
    delivery_ref = hashlib.sha256(b"delivery:ok").hexdigest()

    # Wrong buyer (module helper and method form) raises before spending.
    with pytest.raises(AuctionError):
        settle_on_delivery(result, delivery_ref, ledger, rival)
    with pytest.raises(AuctionError):
        auction.settle_on_delivery(result, delivery_ref, ledger, rival)
    assert ledger.read_all() == []

    # Bad delivery refs raise for the true buyer too.
    for bad_ref in ("", "xyz", "a" * 63, "g" * 64, None, 123):
        with pytest.raises(AuctionError):
            settle_on_delivery(result, bad_ref, ledger, buyer)
    assert ledger.read_all() == []

    # A no-winner result cannot settle at all.
    empty = SealedBidAuction(buyer.lab_id, "task:empty", reserve_price=10.0,
                             auction_id="auction:empty", **_clock_deadlines(clock))
    clock.now = empty.reveal_deadline + 1
    no_winner = empty.close()
    assert no_winner["winner"] is None
    with pytest.raises(AuctionError):
        settle_on_delivery(no_winner, delivery_ref, ledger, buyer)
