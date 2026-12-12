"""Tests for market.py auctions/AMM + settlement through credits.CreditLedger."""

import time

import pytest

from credits import CreditLedger
from identity import generate_identity
from market import AuctionError, ClassPool, SealedBidAuction, batch_double_auction


def _nonce(tag):
    """Nonce satisfying the >=16-char sealed-bid entropy guard."""
    return f"nonce-{tag}-0123456789abcdef"


def _auction_with_bids(bidder_prices, reserve=100.0, buyer=None, **kwargs):
    """SealedBidAuction with each (identity, price) committed and revealed."""
    buyer = buyer or generate_identity("buyer")
    a = SealedBidAuction(
        buyer.lab_id, "task:1", reserve_price=reserve,
        auction_id="auction:test", **kwargs,
    )
    for ident, price in bidder_prices:
        nonce = _nonce(ident.name or ident.lab_id)
        a.commit(ident, price, nonce)
        assert a.reveal(ident, price, nonce) is True
    return a


def test_sealed_vickrey_second_price():
    a_ident, b_ident, c_ident = (generate_identity(n) for n in "abc")
    a = _auction_with_bids([(a_ident, 5.0), (b_ident, 9.0), (c_ident, 20.0)])
    result = a.close()
    assert result["winner"] == a_ident.lab_id
    assert result["price_paid"] == 9.0  # second price, not winning bid
    assert result["winning_bid"] == 5.0
    # Audit attribution: bidder public keys recorded at commit time.
    assert result["bidder_public_keys"][a_ident.lab_id] == a_ident.public_key_der().hex()
    assert result["bidder_public_keys"][b_ident.lab_id] == b_ident.public_key_der().hex()


def test_sealed_single_bid_and_reserve_cap():
    a_ident, b_ident = generate_identity("a"), generate_identity("b")
    a = _auction_with_bids([(a_ident, 7.0)], reserve=50.0)
    assert a.close()["price_paid"] == 7.0

    b = _auction_with_bids([(a_ident, 40.0), (b_ident, 80.0)], reserve=50.0)
    result = b.close()
    assert result["winner"] == a_ident.lab_id
    assert result["price_paid"] == 50.0  # second price capped at reserve


def test_sealed_no_eligible_and_bad_reveal():
    buyer, bidder, pricey, late = (generate_identity(n) for n in
                                   ("buyer", "a", "pricey", "late"))
    uncommitted = generate_identity("uncommitted")
    a = SealedBidAuction(buyer.lab_id, "task:1", reserve_price=10.0, auction_id="auction:x")
    nonce = _nonce("a")
    a.commit(bidder, 3.0, nonce)
    assert a.reveal(bidder, 4.0, nonce) is False  # wrong price vs commitment
    assert a.reveal(bidder, 3.0, _nonce("wrong")) is False
    assert a.reveal(uncommitted, 1.0, _nonce("n")) is False
    assert a.reveal(bidder, 3.0, nonce) is True
    a.commit(pricey, 999.0, _nonce("pricey"))
    assert a.reveal(pricey, 999.0, _nonce("pricey")) is True  # above reserve -> ineligible
    result = a.close()
    assert result["winner"] == bidder.lab_id
    with pytest.raises(AuctionError):
        a.commit(late, 1.0, _nonce("late"))


def test_sealed_string_bidder_rejected():
    """Bare lab-id strings prove nothing: identity objects are required."""
    bidder = generate_identity("bidder")
    a = SealedBidAuction("lab:buyer", "task:1", reserve_price=10.0, auction_id="auction:s")
    with pytest.raises(TypeError, match="identity"):
        a.commit(bidder.lab_id, 1.0, _nonce("x"))
    with pytest.raises(TypeError, match="identity"):
        a.commit("lab:a", 1.0, _nonce("x"))
    with pytest.raises(TypeError, match="identity"):
        a.reveal(bidder.lab_id, 1.0, _nonce("x"))


def test_sealed_recommit_rejected_no_overwrite():
    bidder = generate_identity("bidder")
    a = SealedBidAuction("lab:buyer", "task:1", reserve_price=100.0, auction_id="auction:r")
    first = a.commit(bidder, 5.0, _nonce("first"))
    with pytest.raises(AuctionError):
        a.commit(bidder, 7.0, _nonce("second"))
    # Original commitment stands; the would-be overwrite does not verify.
    assert a.commitments[bidder.lab_id] == first
    assert a.reveal(bidder, 7.0, _nonce("second")) is False
    assert a.reveal(bidder, 5.0, _nonce("first")) is True


def test_sealed_short_nonce_rejected():
    bidder = generate_identity("bidder")
    a = SealedBidAuction("lab:buyer", "task:1", reserve_price=100.0, auction_id="auction:n")
    for bad in ("", "short", "0123456789abcde"):  # 0, 5 and 15 chars
        with pytest.raises(AuctionError):
            a.commit(bidder, 5.0, bad)
    a.commit(bidder, 5.0, "0123456789abcdef")  # exactly 16 chars: accepted
    assert a.reveal(bidder, 5.0, "0123456789abcdef") is True


def test_sealed_finite_price_reserve_and_deposit():
    bidder = generate_identity("bidder")
    a = SealedBidAuction("lab:buyer", "task:1", reserve_price=100.0,
                         auction_id="auction:f", bid_deposit_credits=12.5)
    assert a.bid_deposit_credits == 12.5  # recorded; enforcement is external
    for bad_price in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(AuctionError):
            a.commit(bidder, bad_price, _nonce("p"))
    for bad_reserve in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            SealedBidAuction("lab:buyer", "t", reserve_price=bad_reserve)
    with pytest.raises(ValueError):
        SealedBidAuction("lab:buyer", "t", reserve_price=10.0,
                         bid_deposit_credits=float("nan"))


def test_sealed_phase_deadlines():
    now = time.time()
    bidder, other = generate_identity("bidder"), generate_identity("other")

    # Commit after commit_deadline -> rejected.
    a = SealedBidAuction("lab:buyer", "task:1", reserve_price=100.0,
                         auction_id="auction:d1", commit_deadline=now - 1)
    with pytest.raises(AuctionError):
        a.commit(bidder, 5.0, _nonce("d1"))

    # Reveal after reveal_deadline -> rejected (commit itself was in time).
    b = SealedBidAuction("lab:buyer", "task:1", reserve_price=100.0,
                         auction_id="auction:d2", reveal_deadline=now - 1)
    b.commit(bidder, 5.0, _nonce("d2"))
    with pytest.raises(AuctionError):
        b.reveal(bidder, 5.0, _nonce("d2"))

    # Close before reveal_deadline -> rejected, and auction stays open.
    c = SealedBidAuction("lab:buyer", "task:1", reserve_price=100.0,
                         auction_id="auction:d3", reveal_deadline=now + 3600)
    c.commit(bidder, 5.0, _nonce("d3"))
    assert c.reveal(bidder, 5.0, _nonce("d3")) is True
    with pytest.raises(AuctionError):
        c.close()
    # Still open: another bidder can commit+reveal after the failed close.
    c.commit(other, 9.0, _nonce("d3b"))
    assert c.reveal(other, 9.0, _nonce("d3b")) is True

    # Future deadlines admit the normal commit/reveal flow.
    d = SealedBidAuction("lab:buyer", "task:1", reserve_price=100.0,
                         auction_id="auction:d4", commit_deadline=now + 3600,
                         reveal_deadline=now - 1)  # reveal leg covered above
    d.commit(bidder, 5.0, _nonce("d4"))


def test_sealed_buyer_shill_and_excluded_rejected():
    buyer = generate_identity("buyer")
    excluded = generate_identity("excluded")
    honest = generate_identity("honest")

    # The buyer's own identity cannot bid (derived lab == buyer lab).
    a = SealedBidAuction(buyer.lab_id, "task:1", reserve_price=100.0, auction_id="auction:b")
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
                         auction_id="auction:e", excluded_lab_ids={excluded.lab_id})
    with pytest.raises(AuctionError):
        b.commit(excluded, 1.0, _nonce("excluded"))
    b.commit(honest, 1.0, _nonce("honest"))
    assert b.reveal(honest, 1.0, _nonce("honest")) is True


def test_sealed_lab_derived_from_public_key_not_claimed_string():
    """A lying .lab_id attribute is ignored; the derived id is recorded."""
    real = generate_identity("real")

    class _StubIdentity:
        lab_id = "lab:liar-spoof"  # claimed string must be ignored for recording

        def public_key_der(self):
            return real.public_key_der()

    a = SealedBidAuction("lab:buyer", "task:1", reserve_price=100.0, auction_id="auction:stub")
    a.commit(_StubIdentity(), 5.0, _nonce("stub"))
    assert real.lab_id in a.commitments
    assert "lab:liar-spoof" not in a.commitments
    # Reveal with the real identity (same key) verifies against the stub's commitment.
    assert a.reveal(real, 5.0, _nonce("stub")) is True
    result = a.close()
    assert result["winner"] == real.lab_id
    assert result["bidder_public_keys"][real.lab_id] == real.public_key_der().hex()


def test_batch_double_auction_uniform_clearing():
    orders = [
        {"lab_id": "buyer1", "side": "buy", "price": 3.0, "qty": 10},
        {"lab_id": "buyer2", "side": "buy", "price": 1.5, "qty": 10},
        {"lab_id": "seller1", "side": "sell", "price": 1.0, "qty": 10},
        {"lab_id": "seller2", "side": "sell", "price": 2.0, "qty": 10},
    ]
    result = batch_double_auction(orders)
    # At price 1.0: demand 20 (both buys >=1), supply 10 -> volume 10.
    assert result["volume"] == 10.0
    assert result["clearing_price"] is not None
    total_paid = sum(t["qty"] * t["price"] for t in result["trades"])
    assert total_paid == pytest.approx(result["volume"] * result["clearing_price"])
    # no trade at a price above buyer's bid or below seller's ask
    asks = {"seller1": 1.0, "seller2": 2.0}
    bids = {"buyer1": 3.0, "buyer2": 1.5}
    for t in result["trades"]:
        assert t["price"] <= bids[t["buyer"]] and t["price"] >= asks[t["seller"]]


def test_batch_double_auction_no_cross_and_self_trade():
    orders = [
        {"lab_id": "x", "side": "buy", "price": 1.0, "qty": 5},
        {"lab_id": "y", "side": "sell", "price": 2.0, "qty": 5},
    ]
    assert batch_double_auction(orders)["trades"] == []

    self_orders = [
        {"lab_id": "x", "side": "buy", "price": 5.0, "qty": 5},
        {"lab_id": "x", "side": "sell", "price": 1.0, "qty": 5},
        {"lab_id": "y", "side": "sell", "price": 1.0, "qty": 5},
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
    orders = [
        {"lab_id": "attacker", "side": "buy", "price": 100.0, "qty": 1},
        {"lab_id": "attacker", "side": "sell", "price": 1.0, "qty": 1000},
        {"lab_id": "honest-buy", "side": "buy", "price": 99.0, "qty": 1000},
        {"lab_id": "honest-seller", "side": "sell", "price": 50.0, "qty": 1000},
    ]
    result = batch_double_auction(orders)
    assert result["volume"] == 1001.0
    assert result["clearing_price"] == 50.0
    assert all(t["buyer"] != t["seller"] for t in result["trades"])
    assert any(t["seller"] == "honest-seller" for t in result["trades"])
    bids = {"attacker": 100.0, "honest-buy": 99.0}
    asks = {"attacker": 1.0, "honest-seller": 50.0}
    for t in result["trades"]:
        assert t["price"] <= bids[t["buyer"]] and t["price"] >= asks[t["seller"]]
    assert sum(t["qty"] for t in result["trades"]) == pytest.approx(result["volume"])


def test_batch_double_auction_self_only_volume_is_phantom():
    """Volume that exists only as a self-trade must not clear at all."""
    orders = [
        {"lab_id": "x", "side": "buy", "price": 10.0, "qty": 100},
        {"lab_id": "x", "side": "sell", "price": 1.0, "qty": 100},
    ]
    result = batch_double_auction(orders)
    assert result == {"clearing_price": None, "volume": 0.0, "trades": []}


def test_batch_double_auction_finite_validation():
    base = {"lab_id": "a", "side": "buy", "price": 1.0, "qty": 1.0}
    for field, bad in (("price", float("nan")), ("price", float("inf")),
                       ("qty", float("nan")), ("qty", float("inf")),
                       ("qty", 0.0), ("qty", -1.0), ("price", 0.0), ("price", -2.0)):
        with pytest.raises(AuctionError):
            batch_double_auction([{**base, field: bad}])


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
    for bad_fee in (-1, 10_000, 10_001, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ClassPool("c", credits_reserve=1000.0, units_reserve=1000.0, fee_bps=bad_fee)
    # Boundary fees are legal.
    ClassPool("c", credits_reserve=1000.0, units_reserve=1000.0, fee_bps=0)
    ClassPool("c", credits_reserve=1000.0, units_reserve=1000.0, fee_bps=9_999)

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


def test_auction_settlement_via_credits(tmp_path):
    buyer = generate_identity("buyer")
    provider = generate_identity("provider")
    rival = generate_identity("rival")
    ledger = CreditLedger(tmp_path / "credits.jsonl")
    ledger.issue_earn(rival, buyer.lab_id, "inference_tokens", 100_000,
                      reference="task:infer-verification")
    auction = SealedBidAuction(buyer.lab_id, "task:infer", reserve_price=100.0, auction_id="auction:settle")
    for ident, price in [(provider, 5.0), (rival, 9.0)]:
        nonce = _nonce(ident.name)
        auction.commit(ident, price, nonce)
        assert auction.reveal(ident, price, nonce) is True
    result = auction.close()
    assert result["winner"] == provider.lab_id and result["price_paid"] == 9.0
    assert result["bidder_public_keys"][provider.lab_id] == provider.public_key_der().hex()
    ledger.issue_spend(buyer, result["price_paid"], credit_to=provider.lab_id,
                       reason=result["auction_id"])
    assert ledger.balance(buyer.lab_id) < 1_000_100
    assert ledger.balance(provider.lab_id) == pytest.approx(9.0 * 0.99)
    assert ledger.verify_chain() is True
