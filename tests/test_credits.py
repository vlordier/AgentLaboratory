"""Tests for credits.CreditLedger: early-provider + market multipliers, replay, tamper."""

import hashlib
import json
import math

import pytest

from credits import (
    PROTOCOL_AMPLITUDE,
    PROTOCOL_FEE_BPS,
    PROTOCOL_GENESIS_TS,
    PROTOCOL_TAU_DAYS,
    CreditLedger,
    InsufficientCreditsError,
    epoch_multiplier,
    market_multiplier,
)

pytest.importorskip("cryptography")
from identity import canonical_json, generate_identity  # noqa: E402

DAY = 86400.0
GENESIS = 1_700_000_000.0

PROTOCOL_PARAMS = {
    "genesis_ts": PROTOCOL_GENESIS_TS,
    "amplitude": PROTOCOL_AMPLITUDE,
    "tau_days": PROTOCOL_TAU_DAYS,
    "fee_bps": PROTOCOL_FEE_BPS,
}


@pytest.fixture()
def ledger(tmp_path):
    return CreditLedger(tmp_path / "credits.jsonl", genesis_ts=GENESIS)


def _protocol_params():
    return dict(PROTOCOL_PARAMS)


def _append_crafted(ledger_obj, rec, signer):
    """Sign+hash ``rec`` with ``signer`` and append it to the ledger file.

    Simulates an attacker who holds their own signing key and crafts a
    structurally valid (correctly hashed/signed) hostile record.
    """
    rows = ledger_obj.read_all()
    rec.setdefault("prev_hash", rows[-1]["record_hash"] if rows else "0" * 64)
    rec["signer_public_key"] = signer.public_key_der().hex()
    rec["signature"] = signer.sign_json(rec)
    core = {k: v for k, v in rec.items() if k not in ("signature", "record_hash")}
    rec["record_hash"] = hashlib.sha256(canonical_json(core)).hexdigest()
    with open(ledger_obj.path, "a") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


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


def test_protocol_constants():
    assert PROTOCOL_GENESIS_TS == 1_735_689_600
    assert PROTOCOL_AMPLITUDE == 2.0
    assert PROTOCOL_TAU_DAYS == 180.0
    assert PROTOCOL_FEE_BPS == 100
    assert CreditLedger.__init__.__defaults__ is not None


def test_earn_early_beats_earn_late_same_work(ledger):
    early = generate_identity("early")
    late = generate_identity("late")
    verifier = generate_identity("verifier")
    r_early = ledger.issue_earn(verifier, early.lab_id, "inference_tokens", 100_000, ts=GENESIS, reference="receipt-early")
    r_late = ledger.issue_earn(verifier, late.lab_id, "inference_tokens", 100_000, ts=GENESIS + 720 * DAY, reference="receipt-late")
    assert r_early["credits"] > r_late["credits"] * 2  # ~3x vs ~1.04x
    assert ledger.balance(early.lab_id) > ledger.balance(late.lab_id)
    assert r_early["params"]["genesis_ts"] == GENESIS
    assert r_early["params"]["fee_bps"] == PROTOCOL_FEE_BPS


def test_earn_utilization_and_hardware_factor(ledger):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    hot = ledger.issue_earn(verifier, lab.lab_id, "compute_seconds", 3600,
                            hardware_factor=6.56, utilization=1.0, ts=GENESIS + 720 * DAY,
                            reference="receipt-hot")
    cold = ledger.issue_earn(verifier, lab.lab_id, "compute_seconds", 3600,
                             hardware_factor=6.56, utilization=0.0, ts=GENESIS + 720 * DAY,
                             reference="receipt-cold")
    assert hot["credits"] == pytest.approx(cold["credits"] * 4, rel=1e-5)
    with pytest.raises(ValueError):
        ledger.issue_earn(verifier, lab.lab_id, "nonsense_kind", 10, reference="receipt-x")
    with pytest.raises(ValueError):
        ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 0, reference="receipt-x")


def test_spend_replay_and_fee(ledger):
    earner = generate_identity("earner")
    spender = generate_identity("spender")
    provider = generate_identity("provider")
    ledger.issue_earn(earner, spender.lab_id, "inference_tokens", 100_000, ts=GENESIS, reference="receipt-earn")
    bal_before = ledger.balance(spender.lab_id)
    assert bal_before > 0
    rec = ledger.issue_spend(spender, 100.0, credit_to=provider.lab_id, reason="inference 1M tokens", ts=GENESIS + 10)
    assert rec["fee_bps"] == PROTOCOL_FEE_BPS
    assert rec["params"]["fee_bps"] == PROTOCOL_FEE_BPS
    assert ledger.balance(spender.lab_id) == pytest.approx(bal_before - 100.0)
    # 1% fee to treasury, 99 to provider
    from credits import TREASURY_LAB_ID
    assert ledger.balance(provider.lab_id) == pytest.approx(99.0)
    assert ledger.balance(TREASURY_LAB_ID) == pytest.approx(1.0)


def test_spend_insufficient_and_self_payment(ledger):
    lab = generate_identity("broke")
    verifier = generate_identity("verifier")
    with pytest.raises(InsufficientCreditsError):
        ledger.issue_spend(lab, 10.0)
    ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 1000, ts=GENESIS, reference="receipt-seed")
    with pytest.raises(ValueError):
        ledger.issue_spend(lab, 1.0, credit_to=lab.lab_id)


def test_balance_expiry(ledger):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 10_000, ts=GENESIS, reference="receipt-expiry")
    assert ledger.balance(lab.lab_id, at_ts=GENESIS + 10 * DAY, expiry_days=30) > 0
    assert ledger.balance(lab.lab_id, at_ts=GENESIS + 90 * DAY, expiry_days=30) == 0.0


def test_verify_chain_and_tamper(ledger, tmp_path):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 5000, ts=GENESIS, reference="receipt-chain")
    ledger.issue_spend(lab, 1.0, ts=GENESIS + 1)
    assert ledger.verify_chain() is True

    path = tmp_path / "credits.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[0]["credits"] = 999999.0  # tamper
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert ledger.verify_chain() is False


# -- hostile issuance --------------------------------------------------------


def test_self_issuance_rejected(ledger):
    lab = generate_identity("lab")
    with pytest.raises(ValueError, match="self-issuance"):
        ledger.issue_earn(lab, lab.lab_id, "inference_tokens", 1000, ts=GENESIS, reference="receipt-self")
    assert ledger.balance(lab.lab_id) == 0.0
    assert ledger.read_all() == []


def test_reference_required(ledger):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    for bad in (None, "", "   "):
        with pytest.raises(ValueError):
            ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 1000, ts=GENESIS, reference=bad)
    with pytest.raises(ValueError):
        ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 1000, ts=GENESIS)
    assert ledger.read_all() == []


def test_inf_nan_rejected_everywhere(ledger):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    for bad in (math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError):
            ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", bad, ts=GENESIS, reference="r")
        with pytest.raises(ValueError):
            ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 1000,
                              hardware_factor=bad, ts=GENESIS, reference="r")
        with pytest.raises(ValueError):
            ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 1000,
                              utilization=bad, ts=GENESIS, reference="r")
        with pytest.raises(ValueError):
            ledger.issue_spend(lab, bad, ts=GENESIS)
    assert ledger.read_all() == []


def test_hardware_factor_clamped(ledger):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    rec = ledger.issue_earn(verifier, lab.lab_id, "compute_seconds", 3600,
                            hardware_factor=100_000.0, ts=GENESIS, reference="receipt-hw")
    assert rec["hardware_factor"] == 1000.0


# -- hostile replay (crafted, correctly signed records) -----------------------


def test_inflated_earn_rejected_in_balance(ledger):
    """Resigned earn with inflated credits must not replay (recompute check)."""
    beneficiary = generate_identity("beneficiary")
    verifier = generate_identity("verifier")
    # Honest credits for 1000 tokens at GENESIS would be 3.0; claim 9999.
    _append_crafted(ledger, {
        "schema": "agentlab-credit/1",
        "type": "earn",
        "lab_id": verifier.lab_id,
        "subject": beneficiary.lab_id,
        "work_kind": "inference_tokens",
        "amount": 1000.0,
        "hardware_factor": 1.0,
        "utilization": None,
        "credits": 9999.0,
        "reference": "forged-receipt",
        "ts": GENESIS,
        "params": _protocol_params(),
    }, verifier)
    assert ledger.balance(beneficiary.lab_id) == 0.0
    assert ledger.verify_chain() is False


def test_self_issued_earn_rejected_in_balance(ledger):
    lab = generate_identity("lab")
    _append_crafted(ledger, {
        "schema": "agentlab-credit/1",
        "type": "earn",
        "lab_id": lab.lab_id,
        "subject": lab.lab_id,
        "work_kind": "inference_tokens",
        "amount": 1000.0,
        "hardware_factor": 1.0,
        "utilization": None,
        "credits": 3.0,
        "reference": "self-receipt",
        "ts": GENESIS,
        "params": _protocol_params(),
    }, lab)
    assert ledger.balance(lab.lab_id) == 0.0
    assert ledger.verify_chain() is False


def test_forged_spend_signer_mismatch_rejected_in_balance(ledger):
    victim = generate_identity("victim")
    attacker = generate_identity("attacker")
    verifier = generate_identity("verifier")
    ledger.issue_earn(verifier, victim.lab_id, "inference_tokens", 100_000,
                      ts=GENESIS, reference="receipt-victim")
    bal_before = ledger.balance(victim.lab_id)
    # Attacker signs a spend claiming the victim is the spender.
    _append_crafted(ledger, {
        "schema": "agentlab-credit/1",
        "type": "spend",
        "lab_id": attacker.lab_id,
        "subject": victim.lab_id,
        "credits": 100.0,
        "credit_to": attacker.lab_id,
        "reason": "forged spend",
        "fee_bps": PROTOCOL_FEE_BPS,
        "ts": GENESIS + 10,
        "params": _protocol_params(),
    }, attacker)
    assert ledger.balance(victim.lab_id) == pytest.approx(bal_before)
    assert ledger.balance(attacker.lab_id) == 0.0
    assert ledger.verify_chain() is False


def test_lab_id_binding_mismatch_earn_rejected(ledger):
    """Record claims lab_id=victim but is signed by the attacker."""
    victim = generate_identity("victim")
    attacker = generate_identity("attacker")
    beneficiary = generate_identity("beneficiary")
    # Credits recompute correctly (3.0) but signer binding must fail.
    _append_crafted(ledger, {
        "schema": "agentlab-credit/1",
        "type": "earn",
        "lab_id": victim.lab_id,
        "subject": beneficiary.lab_id,
        "work_kind": "inference_tokens",
        "amount": 1000.0,
        "hardware_factor": 1.0,
        "utilization": None,
        "credits": 3.0,
        "reference": "framed-receipt",
        "ts": GENESIS,
        "params": _protocol_params(),
    }, attacker)
    assert ledger.balance(beneficiary.lab_id) == 0.0
    assert ledger.verify_chain() is False


def test_nonfinite_earn_rejected_in_balance(ledger):
    beneficiary = generate_identity("beneficiary")
    verifier = generate_identity("verifier")
    _append_crafted(ledger, {
        "schema": "agentlab-credit/1",
        "type": "earn",
        "lab_id": verifier.lab_id,
        "subject": beneficiary.lab_id,
        "work_kind": "inference_tokens",
        "amount": math.inf,
        "hardware_factor": 1.0,
        "utilization": None,
        "credits": math.inf,
        "reference": "inf-receipt",
        "ts": GENESIS,
        "params": _protocol_params(),
    }, verifier)
    assert ledger.balance(beneficiary.lab_id) == 0.0
    assert ledger.verify_chain() is False


def test_spend_fee_uses_record_fee_not_instance_fee(ledger):
    spender = generate_identity("spender")
    provider = generate_identity("provider")
    verifier = generate_identity("verifier")
    from credits import TREASURY_LAB_ID
    ledger.issue_earn(verifier, spender.lab_id, "inference_tokens", 100_000,
                      ts=GENESIS, reference="receipt-fee")
    ledger.issue_spend(spender, 100.0, credit_to=provider.lab_id, ts=GENESIS + 1)
    # A later ledger instance with a punitive fee must not rewrite history.
    other = CreditLedger(ledger.path, genesis_ts=GENESIS, fee_bps=5000)
    assert other.balance(provider.lab_id) == pytest.approx(99.0)
    assert other.balance(TREASURY_LAB_ID) == pytest.approx(1.0)


def test_ledger_level_expiry_applies_to_issue_spend(tmp_path):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    expiring = CreditLedger(tmp_path / "exp.jsonl", genesis_ts=GENESIS, expiry_days=30)
    expiring.issue_earn(verifier, lab.lab_id, "inference_tokens", 10_000,
                        ts=GENESIS, reference="receipt-old")
    with pytest.raises(InsufficientCreditsError):
        expiring.issue_spend(lab, 1.0, ts=GENESIS + 90 * DAY)


def test_malformed_lines_do_not_brick_balance(ledger):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 10_000,
                      ts=GENESIS, reference="receipt-garbage")
    bal_before = ledger.balance(lab.lab_id)
    with open(ledger.path, "a") as fh:
        fh.write("this is not json\n")
        fh.write('{"broken": \n')
    assert ledger.balance(lab.lab_id) == pytest.approx(bal_before)
    # Issuance still works after garbage lines.
    ledger.issue_spend(lab, 1.0, ts=GENESIS + 1)
    assert ledger.balance(lab.lab_id) == pytest.approx(bal_before - 1.0)
