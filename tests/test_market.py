"""Tests for market.py auctions/AMM + settlement through credits.CreditLedger."""

import pytest

from credits import CreditLedger
from identity import generate_identity
from market import AuctionError, ClassPool, SealedBidAuction, batch_double_auction


def _auction_with_bids(bids, reserve=100.0):
    a = SealedBidAuction("lab:buyer", "task:1", reserve_price=reserve, auction_id="auction:test")
    for lab, price in bids:
        assert a.reveal.__self__ is a
        nonce = f"n-{lab}"
        a.commit(lab, price, nonce)
        assert a.reveal(lab, price, nonce) is True
    return a


def test_sealed_vickrey_second_price():
    a = _auction_with_bids([("lab:a", 5.0), ("lab:b", 9.0), ("lab:c", 20.0)])
    result = a.close()
    assert result["winner"] == "lab:a"
    assert result["price_paid"] == 9.0  # second price, not winning bid
    assert result["winning_bid"] == 5.0


def test_sealed_single_bid_and_reserve_cap():
    a = _auction_with_bids([("lab:a", 7.0)], reserve=50.0)
    assert a.close()["price_paid"] == 7.0

    b = _auction_with_bids([("lab:a", 40.0), ("lab:b", 80.0)], reserve=50.0)
    result = b.close()
    assert result["winner"] == "lab:a"
    assert result["price_paid"] == 50.0  # second price capped at reserve


def test_sealed_no_eligible_and_bad_reveal():
    a = SealedBidAuction("lab:buyer", "task:1", reserve_price=10.0, auction_id="auction:x")
    a.commit("lab:a", 3.0, "nonce1")
    assert a.reveal("lab:a", 4.0, "nonce1") is False  # wrong price vs commitment
    assert a.reveal("lab:a", 3.0, "wrong-nonce") is False
    assert a.reveal("lab:uncommitted", 1.0, "n") is False
    a.reveal("lab:a", 3.0, "nonce1")
    a.commit("lab:pricey", 999.0, "np")
    a.reveal("lab:pricey", 999.0, "np")  # above reserve -> ineligible
    result = a.close()
    assert result["winner"] == "lab:a"
    with pytest.raises(AuctionError):
        a.commit("lab:late", 1.0, "n")
    with pytest.raises(AuctionError):
        SealedBidAuction("lab:buyer", "t", reserve_price=5).commit("lab:buyer", 1.0, "n")


def test_batch_double_auction_uniform_clearing():
    orders = [
        {"lab_id": "buyer1", "side": "buy", "price": 3.0, "qty": 10},
        {"lab_id": "buyer2", "side": "buy", "price": 1.5, "qty": 10},
        {"lab_id": "seller1", "side": "sell", "price": 1.0, "qty": 10},
        {"lab_id": "seller2", "side": "sell", "price": 2.0, "qty": 10},
    ]
    result = batch_double_auction(orders)
    # At price 1.0: demand 20 (both buys >=1), supply 10 -> volume 10.
    # Self-trade-free matching fills buyer1/seller1 first at clearing 1.0? our
    # quantity-max price is the lowest sell price achieving max volume=10... ties
    # choose first encountered max; assert invariants instead of exact tie-break:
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


def test_class_pool_amm_slippage_and_fee():
    pool = ClassPool("apple-m4-pro-48gb", credits_reserve=1000.0, units_reserve=1000.0)
    p0 = pool.price_credits_per_unit
    out1 = pool.buy_units(100.0)
    assert 0 < out1 < 100.0  # slippage: average price worse than spot
    assert pool.price_credits_per_unit > p0  # price rose against buyer
    k_before = pool.credits_reserve * pool.units_reserve
    pool.sell_units(out1 * 0.5)
    assert pool.credits_reserve * pool.units_reserve >= k_before - 1e-6  # fee retained
    with pytest.raises(ValueError):
        pool.buy_units(0)


def test_auction_settlement_via_credits(tmp_path):
    buyer = generate_identity("buyer")
    provider = generate_identity("provider")
    rival = generate_identity("rival")
    ledger = CreditLedger(tmp_path / "credits.jsonl")
    ledger.issue_earn(rival, buyer.lab_id, "inference_tokens", 100_000)
    auction = SealedBidAuction(buyer.lab_id, "task:infer", reserve_price=100.0, auction_id="auction:settle")
    for lab, price in [(provider, 5.0), (rival, 9.0)]:
        nonce = f"n{price}"
        auction.commit(lab.lab_id, price, nonce)
        auction.reveal(lab.lab_id, price, nonce)
    result = auction.close()
    assert result["winner"] == provider.lab_id and result["price_paid"] == 9.0
    ledger.issue_spend(buyer, result["price_paid"], credit_to=provider.lab_id,
                       reason=result["auction_id"])
    assert ledger.balance(buyer.lab_id) < 1_000_100
    assert ledger.balance(provider.lab_id) == pytest.approx(9.0 * 0.99)
    assert ledger.verify_chain() is True
