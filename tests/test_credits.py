"""Tests for credits.CreditLedger: multipliers, quorum earns, FIFO replay, tamper."""

import hashlib
import json
import math

import pytest

from credits import (
    AMOUNT_CAPS,
    CLASS_HARDWARE_FACTORS,
    MIN_VERIFIERS,
    PROTOCOL_AMPLITUDE,
    PROTOCOL_EXPIRY_DAYS,
    PROTOCOL_FEE_BPS,
    PROTOCOL_GENESIS_TS,
    PROTOCOL_TAU_DAYS,
    TREASURY_LAB_ID,
    CreditLedger,
    InsufficientCreditsError,
    epoch_multiplier,
    market_multiplier,
)

pytest.importorskip("cryptography")
from identity import canonical_json, generate_identity  # noqa: E402

DAY = 86400.0
GENESIS = float(PROTOCOL_GENESIS_TS)

PROTOCOL_PARAMS = {
    "genesis_ts": PROTOCOL_GENESIS_TS,
    "amplitude": PROTOCOL_AMPLITUDE,
    "tau_days": PROTOCOL_TAU_DAYS,
    "fee_bps": PROTOCOL_FEE_BPS,
}


def _ref(label: str) -> str:
    """64-char lowercase-hex reference (content-hash shaped)."""
    return hashlib.sha256(label.encode()).hexdigest()


class Clock:
    def __init__(self, t):
        self.t = float(t)

    def __call__(self):
        return self.t


@pytest.fixture()
def ledger(tmp_path):
    # Most tests exercise non-expiry behaviour; expiry-specific tests
    # build their own expiring ledger (constructor expiry_days=None
    # disables instance expiry — see credits module docstring).
    return CreditLedger(tmp_path / "credits.jsonl", genesis_ts=GENESIS,
                        expiry_days=None, now_fn=Clock(GENESIS + 800 * DAY))


def _protocol_params():
    return dict(PROTOCOL_PARAMS)


def _append_crafted(ledger_obj, rec, signer, cosigners=(), guardians=()):
    """Sign+hash ``rec`` with ``signer`` (and cosigners/guardians) and append.

    Simulates an attacker who holds their own signing keys and crafts
    a structurally valid (correctly hashed/signed) hostile record.
    All signers sign the core excluding signature/record_hash/
    cosignatures/guardian_signatures, matching the protocol.
    """
    rows = ledger_obj.read_all()
    rec.setdefault("prev_hash", rows[-1]["record_hash"] if rows else "0" * 64)
    rec["signer_public_key"] = signer.public_key_der().hex()
    core = {k: v for k, v in rec.items()
            if k not in ("signature", "record_hash", "cosignatures", "guardian_signatures")}
    rec["signature"] = signer.sign_json(core)
    if cosigners:
        rec["cosignatures"] = [{
            "lab_id": c.lab_id,
            "signer_public_key": c.public_key_der().hex(),
            "signature": c.sign_json(core),
        } for c in cosigners]
    if guardians:
        rec["guardian_signatures"] = [{
            "lab_id": g.lab_id,
            "signer_public_key": g.public_key_der().hex(),
            "signature": g.sign_json(core),
        } for g in guardians]
    hash_core = {k: v for k, v in rec.items() if k not in ("signature", "record_hash")}
    rec["record_hash"] = hashlib.sha256(canonical_json(hash_core)).hexdigest()
    with open(ledger_obj.path, "a") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


def _crafted_earn(issuer, subject_id, cosigner=None, *, amount=1000.0, credits=3.0,
                  ts=None, work_kind="inference_tokens", hardware_factor=1.0,
                  utilization=None, params=None, reference=None, passport_slug=None):
    verifiers = [issuer.lab_id] + ([cosigner.lab_id] if cosigner else [])
    return {
        "schema": "agentlab-credit/1",
        "type": "earn",
        "lab_id": issuer.lab_id,
        "subject": subject_id,
        "work_kind": work_kind,
        "amount": amount,
        "hardware_factor": hardware_factor,
        "passport_slug": passport_slug,
        "utilization": utilization,
        "credits": credits,
        "reference": _ref("crafted") if reference is None else reference,
        "verifiers": sorted(verifiers),
        "cosignatures": [],
        "ts": GENESIS if ts is None else ts,
        "params": _protocol_params() if params is None else params,
    }


def _earn(ledger_obj, issuer, cosigner, subject_id, work_kind, amount, label, **kw):
    kw.setdefault("reference", _ref(label))
    return ledger_obj.issue_earn(issuer, subject_id, work_kind, amount,
                                 cosigner_identities=(cosigner,), **kw)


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


def test_protocol_constants(tmp_path):
    assert PROTOCOL_GENESIS_TS == 1_704_067_200
    assert PROTOCOL_AMPLITUDE == 2.0
    assert PROTOCOL_TAU_DAYS == 180.0
    assert PROTOCOL_FEE_BPS == 100
    assert PROTOCOL_EXPIRY_DAYS == 365
    assert MIN_VERIFIERS == 2
    assert CLASS_HARDWARE_FACTORS["nvidia-rtx5090-32gb"] == 6.56
    assert AMOUNT_CAPS["inference_tokens"] == 10_000_000
    assert AMOUNT_CAPS["compute_seconds"] == 2_592_000
    default = CreditLedger(tmp_path / "default.jsonl")
    assert default.genesis_ts == float(PROTOCOL_GENESIS_TS)
    assert default.fee_bps == PROTOCOL_FEE_BPS
    assert default.expiry_days == PROTOCOL_EXPIRY_DAYS


def test_earn_early_beats_earn_late_same_work(ledger):
    early = generate_identity("early")
    late = generate_identity("late")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    r_early = _earn(ledger, verifier, cosigner, early.lab_id, "inference_tokens",
                    100_000, "early", ts=GENESIS)
    r_late = _earn(ledger, verifier, cosigner, late.lab_id, "inference_tokens",
                   100_000, "late", ts=GENESIS + 720 * DAY)
    assert r_early["credits"] > r_late["credits"] * 2  # ~3x vs ~1.04x
    assert ledger.balance(early.lab_id) > ledger.balance(late.lab_id)
    assert r_early["params"]["genesis_ts"] == GENESIS
    assert r_early["params"]["fee_bps"] == PROTOCOL_FEE_BPS
    assert r_early["verifiers"] == sorted([verifier.lab_id, cosigner.lab_id])
    assert len(r_early["cosignatures"]) == 1
    assert r_early["cosignatures"][0]["lab_id"] == cosigner.lab_id


def test_earn_utilization_and_hardware_factor(ledger):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    hot = _earn(ledger, verifier, cosigner, lab.lab_id, "compute_seconds", 3600,
                "hot", hardware_factor=6.56, utilization=1.0, ts=GENESIS + 720 * DAY)
    cold = _earn(ledger, verifier, cosigner, lab.lab_id, "compute_seconds", 3600,
                 "cold", hardware_factor=6.56, utilization=0.0, ts=GENESIS + 720 * DAY)
    assert hot["credits"] == pytest.approx(cold["credits"] * 4, rel=1e-5)
    with pytest.raises(ValueError):
        _earn(ledger, verifier, cosigner, lab.lab_id, "nonsense_kind", 10, "x")
    with pytest.raises(ValueError):
        _earn(ledger, verifier, cosigner, lab.lab_id, "inference_tokens", 0, "x")


def test_spend_replay_and_fee(ledger):
    earner = generate_identity("earner")
    cosigner = generate_identity("cosigner")
    spender = generate_identity("spender")
    provider = generate_identity("provider")
    _earn(ledger, earner, cosigner, spender.lab_id, "inference_tokens",
          100_000, "earn", ts=GENESIS)
    bal_before = ledger.balance(spender.lab_id)
    assert bal_before > 0
    rec = ledger.issue_spend(spender, 100.0, credit_to=provider.lab_id,
                             reason="inference 1M tokens", ts=GENESIS + 10)
    assert rec["fee_bps"] == PROTOCOL_FEE_BPS
    assert rec["params"]["fee_bps"] == PROTOCOL_FEE_BPS
    assert ledger.balance(spender.lab_id) == pytest.approx(bal_before - 100.0)
    # 1% fee to treasury, 99 to provider
    assert ledger.balance(provider.lab_id) == pytest.approx(99.0)
    assert ledger.balance(TREASURY_LAB_ID) == pytest.approx(1.0)


def test_spend_insufficient_and_self_payment(ledger):
    lab = generate_identity("broke")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    with pytest.raises(InsufficientCreditsError):
        ledger.issue_spend(lab, 10.0)
    _earn(ledger, verifier, cosigner, lab.lab_id, "inference_tokens",
          1000, "seed", ts=GENESIS)
    with pytest.raises(ValueError):
        ledger.issue_spend(lab, 1.0, credit_to=lab.lab_id)


def test_balance_expiry(ledger):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    _earn(ledger, verifier, cosigner, lab.lab_id, "inference_tokens",
          10_000, "expiry", ts=GENESIS)
    assert ledger.balance(lab.lab_id, at_ts=GENESIS + 10 * DAY, expiry_days=30) > 0
    assert ledger.balance(lab.lab_id, at_ts=GENESIS + 90 * DAY, expiry_days=30) == 0.0


def test_verify_chain_and_tamper(ledger, tmp_path):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    _earn(ledger, verifier, cosigner, lab.lab_id, "inference_tokens",
          5000, "chain", ts=GENESIS)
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
        ledger.issue_earn(lab, lab.lab_id, "inference_tokens", 1000,
                          ts=GENESIS, reference=_ref("self"))
    assert ledger.balance(lab.lab_id) == 0.0
    assert ledger.read_all() == []


def test_reference_required_hex(ledger):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    for bad in (None, "", "   ", "receipt-early", "g" * 64, "A" * 64, "a" * 63):
        with pytest.raises(ValueError):
            ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 1000,
                              ts=GENESIS, reference=bad,
                              cosigner_identities=(cosigner,))
    with pytest.raises(ValueError):
        ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 1000,
                          ts=GENESIS, cosigner_identities=(cosigner,))
    assert ledger.read_all() == []


def test_inf_nan_rejected_everywhere(ledger):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    for bad in (math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError):
            _earn(ledger, verifier, cosigner, lab.lab_id, "inference_tokens",
                  bad, "bad-amount", ts=GENESIS)
        with pytest.raises(ValueError):
            _earn(ledger, verifier, cosigner, lab.lab_id, "inference_tokens", 1000,
                  "bad-hw", hardware_factor=bad, ts=GENESIS)
        with pytest.raises(ValueError):
            _earn(ledger, verifier, cosigner, lab.lab_id, "inference_tokens", 1000,
                  "bad-util", utilization=bad, ts=GENESIS)
        with pytest.raises(ValueError):
            ledger.issue_spend(lab, bad, ts=GENESIS)
    assert ledger.read_all() == []


def test_seconds_hardware_factor_without_slug_bounded(ledger):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    for too_big in (31.0, 1000.0, 100_000.0):
        with pytest.raises(ValueError):
            _earn(ledger, verifier, cosigner, lab.lab_id, "compute_seconds", 3600,
                  "hw-big", hardware_factor=too_big, ts=GENESIS)
    assert ledger.read_all() == []


def test_earn_requires_two_distinct_verifiers(ledger):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    # Single verifier, no cosigner.
    with pytest.raises(ValueError, match="verifier"):
        ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 1000,
                          ts=GENESIS, reference=_ref("solo"))
    # Cosigner is the subject.
    with pytest.raises(ValueError):
        ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 1000,
                          ts=GENESIS, reference=_ref("subj-cosig"),
                          cosigner_identities=(lab,))
    # Duplicate cosigner / cosigner == issuer.
    with pytest.raises(ValueError):
        ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 1000,
                          ts=GENESIS, reference=_ref("dup-cosig"),
                          cosigner_identities=(cosigner, cosigner))
    with pytest.raises(ValueError):
        ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 1000,
                          ts=GENESIS, reference=_ref("issuer-cosig"),
                          cosigner_identities=(verifier,))
    assert ledger.read_all() == []
    # A proper quorum works.
    _earn(ledger, verifier, cosigner, lab.lab_id, "inference_tokens", 1000,
          "quorum", ts=GENESIS)
    assert ledger.balance(lab.lab_id) > 0


def test_duplicate_reference_rejected_at_issuance(ledger):
    lab = generate_identity("lab")
    other = generate_identity("other")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    ref = _ref("dup-ref")
    ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 1000,
                      ts=GENESIS, reference=ref, cosigner_identities=(cosigner,))
    with pytest.raises(ValueError, match="duplicate reference"):
        ledger.issue_earn(verifier, other.lab_id, "inference_tokens", 1000,
                          ts=GENESIS, reference=ref, cosigner_identities=(cosigner,))
    assert len(ledger.read_all()) == 1


def test_token_kind_hardware_factor_must_be_one(ledger):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    for kind in ("inference_tokens", "training_tokens"):
        with pytest.raises(ValueError):
            _earn(ledger, verifier, cosigner, lab.lab_id, kind, 1000,
                  f"token-{kind}", hardware_factor=2.0, ts=GENESIS)
    assert ledger.read_all() == []


def test_passport_slug_factor_must_match_table(ledger):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    with pytest.raises(ValueError):
        _earn(ledger, verifier, cosigner, lab.lab_id, "compute_seconds", 3600,
              "slug-mismatch", hardware_factor=1.0,
              passport_slug="nvidia-a100-80gb", ts=GENESIS)
    with pytest.raises(ValueError):
        _earn(ledger, verifier, cosigner, lab.lab_id, "compute_seconds", 3600,
              "slug-unknown", hardware_factor=1.0,
              passport_slug="acme-xyz-1", ts=GENESIS)
    rec = _earn(ledger, verifier, cosigner, lab.lab_id, "compute_seconds", 3600,
                "slug-ok", hardware_factor=CLASS_HARDWARE_FACTORS["nvidia-a100-80gb"],
                passport_slug="nvidia-a100-80gb", ts=GENESIS)
    assert rec["hardware_factor"] == pytest.approx(7.09)
    assert rec["passport_slug"] == "nvidia-a100-80gb"
    assert ledger.balance(lab.lab_id) > 0


def test_amount_cap_rejected(ledger):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    with pytest.raises(ValueError, match="cap"):
        _earn(ledger, verifier, cosigner, lab.lab_id, "inference_tokens",
              AMOUNT_CAPS["inference_tokens"] + 1, "over-cap", ts=GENESIS)
    with pytest.raises(ValueError, match="cap"):
        _earn(ledger, verifier, cosigner, lab.lab_id, "compute_seconds",
              AMOUNT_CAPS["compute_seconds"] + 1, "over-cap-sec", ts=GENESIS)
    assert ledger.read_all() == []
    # Exactly at the cap is allowed.
    _earn(ledger, verifier, cosigner, lab.lab_id, "inference_tokens",
          AMOUNT_CAPS["inference_tokens"], "at-cap", ts=GENESIS)
    assert ledger.balance(lab.lab_id) == pytest.approx(30_000.0)


def test_future_and_pre_genesis_ts_rejected(tmp_path):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    timed = CreditLedger(tmp_path / "timed.jsonl", genesis_ts=GENESIS,
                         expiry_days=None, now_fn=Clock(GENESIS + 10 * DAY))
    _earn(timed, verifier, cosigner, lab.lab_id, "inference_tokens", 100_000,
          "seed", ts=GENESIS)
    with pytest.raises(ValueError, match="future"):
        _earn(timed, verifier, cosigner, lab.lab_id, "inference_tokens", 1000,
              "future", ts=GENESIS + 20 * DAY)
    with pytest.raises(ValueError, match="future"):
        timed.issue_spend(lab, 1.0, ts=GENESIS + 20 * DAY)
    with pytest.raises(ValueError):
        _earn(timed, verifier, cosigner, lab.lab_id, "inference_tokens", 1000,
              "pre-genesis", ts=GENESIS - 1)
    with pytest.raises(ValueError):
        timed.issue_spend(lab, 1.0, ts=GENESIS - 1)
    assert len(timed.read_all()) == 1


# -- hostile replay (crafted, correctly signed records) -----------------------


def test_inflated_earn_rejected_in_balance(ledger):
    """Resigned earn with inflated credits must not replay (recompute check)."""
    beneficiary = generate_identity("beneficiary")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    # Honest credits for 1000 tokens at GENESIS would be 3.0; claim 9999.
    _append_crafted(ledger, _crafted_earn(
        verifier, beneficiary.lab_id, cosigner, credits=9999.0,
        reference=_ref("forged-receipt")), verifier, cosigners=(cosigner,))
    assert ledger.balance(beneficiary.lab_id) == 0.0
    assert ledger.verify_chain() is False


def test_self_issued_earn_rejected_in_balance(ledger):
    lab = generate_identity("lab")
    cosigner = generate_identity("cosigner")
    _append_crafted(ledger, _crafted_earn(
        lab, lab.lab_id, cosigner, credits=3.0,
        reference=_ref("self-receipt")), lab, cosigners=(cosigner,))
    assert ledger.balance(lab.lab_id) == 0.0
    assert ledger.verify_chain() is False


def test_single_verifier_earn_rejected_in_balance(ledger):
    beneficiary = generate_identity("beneficiary")
    verifier = generate_identity("verifier")
    _append_crafted(ledger, _crafted_earn(
        verifier, beneficiary.lab_id, None, credits=3.0,
        reference=_ref("solo-receipt")), verifier)
    assert ledger.balance(beneficiary.lab_id) == 0.0
    assert ledger.verify_chain() is False


def test_duplicate_reference_rejected_in_replay(ledger):
    beneficiary = generate_identity("beneficiary")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    _earn(ledger, verifier, cosigner, beneficiary.lab_id, "inference_tokens",
          1000, "dup-crafted-first", ts=GENESIS)
    # Craft a second earn reusing the first earn's reference (new amount).
    first_ref = ledger.read_all()[0]["reference"]
    _append_crafted(ledger, _crafted_earn(
        verifier, beneficiary.lab_id, cosigner, amount=2000.0, credits=6.0,
        ts=GENESIS + 1, reference=first_ref), verifier, cosigners=(cosigner,))
    assert ledger.balance(beneficiary.lab_id) == pytest.approx(3.0)
    assert ledger.verify_chain() is False


def test_forged_spend_signer_mismatch_rejected_in_balance(ledger):
    victim = generate_identity("victim")
    attacker = generate_identity("attacker")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    _earn(ledger, verifier, cosigner, victim.lab_id, "inference_tokens", 100_000,
          "victim", ts=GENESIS)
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
    cosigner = generate_identity("cosigner")
    # Credits recompute correctly (3.0) but signer binding must fail.
    _append_crafted(ledger, _crafted_earn(
        victim, beneficiary.lab_id, cosigner, credits=3.0,
        reference=_ref("framed-receipt")), attacker, cosigners=(cosigner,))
    assert ledger.balance(beneficiary.lab_id) == 0.0
    assert ledger.verify_chain() is False


def test_nonfinite_earn_rejected_in_balance(ledger):
    beneficiary = generate_identity("beneficiary")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    _append_crafted(ledger, _crafted_earn(
        verifier, beneficiary.lab_id, cosigner, amount=math.inf, credits=math.inf,
        reference=_ref("inf-receipt")), verifier, cosigners=(cosigner,))
    assert ledger.balance(beneficiary.lab_id) == 0.0
    assert ledger.verify_chain() is False


def test_crafted_zero_fee_spend_replays_at_protocol_fee(ledger):
    """fee_bps=0 top-level must not avoid the protocol fee on replay."""
    spender = generate_identity("spender")
    provider = generate_identity("provider")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    _earn(ledger, verifier, cosigner, spender.lab_id, "inference_tokens", 100_000,
          "fee-seed", ts=GENESIS)
    _append_crafted(ledger, {
        "schema": "agentlab-credit/1",
        "type": "spend",
        "lab_id": spender.lab_id,
        "subject": spender.lab_id,
        "credits": 100.0,
        "credit_to": provider.lab_id,
        "reason": "fee avoidance attempt",
        "fee_bps": 0,
        "ts": GENESIS + 10,
        "params": _protocol_params(),  # params fee is protocol; top-level is ignored
    }, spender)
    assert ledger.balance(provider.lab_id) == pytest.approx(99.0)   # not 100
    assert ledger.balance(TREASURY_LAB_ID) == pytest.approx(1.0)    # not 0
    assert ledger.balance(spender.lab_id) == pytest.approx(200.0)
    assert ledger.verify_chain() is True


def test_spend_fee_is_protocol_constant_not_instance_fee(ledger):
    spender = generate_identity("spender")
    provider = generate_identity("provider")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    _earn(ledger, verifier, cosigner, spender.lab_id, "inference_tokens", 100_000,
          "fee-instance", ts=GENESIS)
    ledger.issue_spend(spender, 100.0, credit_to=provider.lab_id, ts=GENESIS + 1)
    # A later ledger instance with a punitive fee must not rewrite history.
    other = CreditLedger(ledger.path, genesis_ts=GENESIS, fee_bps=5000,
                         expiry_days=None, now_fn=Clock(GENESIS + 800 * DAY))
    assert other.balance(provider.lab_id) == pytest.approx(99.0)
    assert other.balance(TREASURY_LAB_ID) == pytest.approx(1.0)


def test_fifo_expiry_consumes_oldest_lot_first(tmp_path):
    lab = generate_identity("lab")
    provider = generate_identity("provider")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    expiring = CreditLedger(tmp_path / "fifo.jsonl", genesis_ts=GENESIS,
                            expiry_days=30, now_fn=Clock(GENESIS + 35 * DAY))
    _earn(expiring, verifier, cosigner, lab.lab_id, "inference_tokens", 10_000,
          "fifo-old", ts=GENESIS)  # 30 credits, day 0
    second = _earn(expiring, verifier, cosigner, lab.lab_id, "inference_tokens",
                   10_000, "fifo-new", ts=GENESIS + 20 * DAY)
    # Spend the full day-0 lot on day 21: FIFO must consume lot 1, not lot 2.
    expiring.issue_spend(lab, 30.0, credit_to=provider.lab_id, ts=GENESIS + 21 * DAY)
    bal35 = expiring.balance(lab.lab_id, at_ts=GENESIS + 35 * DAY)
    assert bal35 >= 0
    # Lot 2 (age 15d at day 35) survives intact; under LIFO it would
    # have been consumed and lot 1's remainder would be expired (0).
    assert bal35 == pytest.approx(second["credits"])
    # By day 90 expiry=30 drops everything unspent; never negative.
    assert expiring.balance(lab.lab_id, at_ts=GENESIS + 90 * DAY) == 0.0


def test_ledger_level_expiry_applies_to_issue_spend(tmp_path):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    expiring = CreditLedger(tmp_path / "exp.jsonl", genesis_ts=GENESIS,
                            expiry_days=30, now_fn=Clock(GENESIS + 90 * DAY))
    _earn(expiring, verifier, cosigner, lab.lab_id, "inference_tokens", 10_000,
          "old", ts=GENESIS)
    with pytest.raises(InsufficientCreditsError):
        expiring.issue_spend(lab, 1.0, ts=GENESIS + 90 * DAY)


def test_malformed_lines_do_not_brick_balance(ledger):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    _earn(ledger, verifier, cosigner, lab.lab_id, "inference_tokens", 10_000,
          "garbage-seed", ts=GENESIS)
    bal_before = ledger.balance(lab.lab_id)
    with open(ledger.path, "a") as fh:
        fh.write("this is not json\n")
        fh.write('{"broken": \n')
    assert ledger.balance(lab.lab_id) == pytest.approx(bal_before)
    # Issuance still works after garbage lines.
    ledger.issue_spend(lab, 1.0, ts=GENESIS + 1)
    assert ledger.balance(lab.lab_id) == pytest.approx(bal_before - 1.0)


# -- treasury quorum ----------------------------------------------------------


def _funded_treasury_ledger(tmp_path, name="treasury.jsonl", clock_t=None):
    spender = generate_identity("spender")
    provider = generate_identity("provider")
    verifier = generate_identity("verifier")
    cosigner = generate_identity("cosigner")
    g1, g2, g3 = (generate_identity(f"guardian-{i}") for i in (1, 2, 3))
    ledger_obj = CreditLedger(
        tmp_path / name, genesis_ts=GENESIS, expiry_days=None,
        now_fn=Clock(GENESIS + 800 * DAY if clock_t is None else clock_t),
        treasury_guardians=[g1.lab_id, g2.lab_id, g3.lab_id],
        treasury_threshold=2)
    _earn(ledger_obj, verifier, cosigner, spender.lab_id, "inference_tokens",
          100_000, f"fund-{name}", ts=GENESIS)
    ledger_obj.issue_spend(spender, 100.0, credit_to=provider.lab_id,
                           ts=GENESIS + 5)  # treasury gains 1.0 fee credit
    assert ledger_obj.balance(TREASURY_LAB_ID) == pytest.approx(1.0)
    return ledger_obj, (g1, g2, g3), spender, provider


def test_treasury_spend_requires_configuration(ledger):
    guardian = generate_identity("guardian")
    recipient = generate_identity("recipient")
    with pytest.raises(RuntimeError):
        ledger.issue_treasury_spend((guardian,), 1.0, recipient.lab_id, ts=GENESIS)


def test_treasury_spend_quorum_two_of_three_works(tmp_path):
    ledger_obj, (g1, g2, g3), _spender, _provider = _funded_treasury_ledger(tmp_path)
    recipient = generate_identity("recipient")
    outsider = generate_identity("outsider")
    # 1-of-2 at issuance fails; a non-guardian fails too.
    with pytest.raises(ValueError):
        ledger_obj.issue_treasury_spend((g1,), 1.0, recipient.lab_id, ts=GENESIS + 10)
    with pytest.raises(ValueError):
        ledger_obj.issue_treasury_spend((outsider, g2), 1.0, recipient.lab_id,
                                        ts=GENESIS + 10)
    rec = ledger_obj.issue_treasury_spend((g1, g2), 1.0, recipient.lab_id,
                                          reason="verifier budget", ts=GENESIS + 10)
    assert rec["type"] == "treasury_spend"
    assert rec["subject"] == TREASURY_LAB_ID
    assert rec["guardian_threshold"] == 2
    assert len(rec["guardian_signatures"]) == 2
    # Treasury spends pay no fee: recipient gets the full 1.0.
    assert ledger_obj.balance(recipient.lab_id) == pytest.approx(1.0)
    assert ledger_obj.balance(TREASURY_LAB_ID) == pytest.approx(0.0)
    assert ledger_obj.verify_chain() is True


def test_treasury_spend_one_of_two_crafted_rejected(tmp_path):
    ledger_obj, (g1, g2, g3), _spender, _provider = _funded_treasury_ledger(
        tmp_path, name="treasury-crafted.jsonl")
    recipient = generate_identity("recipient")
    _append_crafted(ledger_obj, {
        "schema": "agentlab-credit/1",
        "type": "treasury_spend",
        "lab_id": g1.lab_id,
        "subject": TREASURY_LAB_ID,
        "credits": 1.0,
        "credit_to": recipient.lab_id,
        "reason": "single guardian grab",
        "guardians": sorted([g1.lab_id, g2.lab_id, g3.lab_id]),
        "guardian_threshold": 2,
        "guardian_signatures": [],
        "ts": GENESIS + 10,
        "params": _protocol_params(),
    }, g1, guardians=(g1,))
    assert ledger_obj.balance(recipient.lab_id) == 0.0
    assert ledger_obj.balance(TREASURY_LAB_ID) == pytest.approx(1.0)
    assert ledger_obj.verify_chain() is False
