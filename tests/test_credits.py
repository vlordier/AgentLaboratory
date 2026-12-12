"""Tests for credits.CreditLedger: early-provider + market multipliers, replay, tamper."""

import json

import pytest

from credits import CreditLedger, InsufficientCreditsError, epoch_multiplier, market_multiplier

pytest.importorskip("cryptography")
from identity import generate_identity  # noqa: E402

DAY = 86400.0
GENESIS = 1_700_000_000.0


@pytest.fixture()
def ledger(tmp_path):
    return CreditLedger(tmp_path / "credits.jsonl", genesis_ts=GENESIS)


def test_epoch_multiplier_decays(ledger):
    a = epoch_multiplier(GENESIS, GENESIS)
    b = epoch_multiplier(GENESIS + 180 * DAY, GENESIS)
    c = epoch_multiplier(GENESIS + 720 * DAY, GENESIS)
    assert a == pytest.approx(3.0)
    assert a > b > c > 1.0


def test_market_multiplier_bounds():
    assert market_multiplier(None) == 1.0
    assert market_multiplier(0.0) == pytest.approx(0.5)
    assert market_multiplier(1.0) == pytest.approx(2.0)
    assert market_multiplier(99) == pytest.approx(2.0)   # clamped
    assert market_multiplier(-3) == pytest.approx(0.5)   # clamped


def test_earn_early_beats_earn_late_same_work(ledger):
    early = generate_identity("early")
    late = generate_identity("late")
    verifier = generate_identity("verifier")
    r_early = ledger.issue_earn(verifier, early.lab_id, "inference_tokens", 100_000, ts=GENESIS)
    r_late = ledger.issue_earn(verifier, late.lab_id, "inference_tokens", 100_000, ts=GENESIS + 720 * DAY)
    assert r_early["credits"] > r_late["credits"] * 2  # ~3x vs ~1.04x
    assert ledger.balance(early.lab_id) > ledger.balance(late.lab_id)


def test_earn_utilization_and_hardware_factor(ledger):
    lab = generate_identity("lab")
    hot = ledger.issue_earn(lab, lab.lab_id, "compute_seconds", 3600,
                            hardware_factor=6.56, utilization=1.0, ts=GENESIS + 720 * DAY)
    cold = ledger.issue_earn(lab, lab.lab_id, "compute_seconds", 3600,
                             hardware_factor=6.56, utilization=0.0, ts=GENESIS + 720 * DAY)
    assert hot["credits"] == pytest.approx(cold["credits"] * 4, rel=1e-5)
    with pytest.raises(ValueError):
        ledger.issue_earn(lab, lab.lab_id, "nonsense_kind", 10)
    with pytest.raises(ValueError):
        ledger.issue_earn(lab, lab.lab_id, "inference_tokens", 0)


def test_spend_replay_and_fee(ledger):
    earner = generate_identity("earner")
    spender = generate_identity("spender")
    provider = generate_identity("provider")
    ledger.issue_earn(earner, spender.lab_id, "inference_tokens", 100_000, ts=GENESIS)
    bal_before = ledger.balance(spender.lab_id)
    assert bal_before > 0
    ledger.issue_spend(spender, 100.0, credit_to=provider.lab_id, reason="inference 1M tokens", ts=GENESIS + 10)
    assert ledger.balance(spender.lab_id) == pytest.approx(bal_before - 100.0)
    # 1% fee to treasury, 99 to provider
    from credits import TREASURY_LAB_ID
    assert ledger.balance(provider.lab_id) == pytest.approx(99.0)
    assert ledger.balance(TREASURY_LAB_ID) == pytest.approx(1.0)


def test_spend_insufficient_and_self_payment(ledger):
    lab = generate_identity("broke")
    with pytest.raises(InsufficientCreditsError):
        ledger.issue_spend(lab, 10.0)
    ledger.issue_earn(lab, lab.lab_id, "inference_tokens", 1000, ts=GENESIS)
    with pytest.raises(ValueError):
        ledger.issue_spend(lab, 1.0, credit_to=lab.lab_id)


def test_balance_expiry(ledger):
    lab = generate_identity("lab")
    ledger.issue_earn(lab, lab.lab_id, "inference_tokens", 10_000, ts=GENESIS)
    assert ledger.balance(lab.lab_id, at_ts=GENESIS + 10 * DAY, expiry_days=30) > 0
    assert ledger.balance(lab.lab_id, at_ts=GENESIS + 90 * DAY, expiry_days=30) == 0.0


def test_verify_chain_and_tamper(ledger, tmp_path):
    lab = generate_identity("lab")
    ledger.issue_earn(lab, lab.lab_id, "inference_tokens", 5000, ts=GENESIS)
    ledger.issue_spend(lab, 1.0, ts=GENESIS + 1)
    assert ledger.verify_chain() is True

    path = tmp_path / "credits.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[0]["credits"] = 999999.0  # tamper
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert ledger.verify_chain() is False
