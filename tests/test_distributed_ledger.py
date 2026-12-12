"""Tests for distributed_ledger: deterministic merge replay, checkpoints, equivocation."""

import hashlib
import json
import math
import random

import pytest

from credits import (
    PROTOCOL_AMPLITUDE,
    PROTOCOL_FEE_BPS,
    PROTOCOL_GENESIS_TS,
    PROTOCOL_TAU_DAYS,
    TREASURY_LAB_ID,
    CreditLedger,
)
from distributed_ledger import (
    collect_entries,
    cosign_checkpoint,
    detect_equivocation,
    make_anchor,
    make_checkpoint,
    merge_entries,
    verify_checkpoint,
)
from identity import canonical_json, generate_identity

T0 = 1_700_000_000.0

PROTOCOL_PARAMS = {
    "genesis_ts": PROTOCOL_GENESIS_TS,
    "amplitude": PROTOCOL_AMPLITUDE,
    "tau_days": PROTOCOL_TAU_DAYS,
    "fee_bps": PROTOCOL_FEE_BPS,
}


def _ledger(tmp_path, name, genesis=PROTOCOL_GENESIS_TS):
    return CreditLedger(tmp_path / name, genesis_ts=genesis)


def _crafted(rec, signer):
    """Sign+hash a hand-built record with ``signer`` (deterministic Ed25519)."""
    rec = dict(rec)
    rec.setdefault("prev_hash", "0" * 64)
    rec["signer_public_key"] = signer.public_key_der().hex()
    rec["signature"] = signer.sign_json(rec)
    core = {k: v for k, v in rec.items() if k not in ("signature", "record_hash")}
    rec["record_hash"] = hashlib.sha256(canonical_json(core)).hexdigest()
    return rec


def _earn_rec(issuer, subject, *, amount=1000.0, credits=3.0, ts=T0,
              work_kind="inference_tokens", hardware_factor=1.0,
              utilization=None, params=None, reference="receipt-x"):
    return {
        "schema": "agentlab-credit/1",
        "type": "earn",
        "lab_id": issuer.lab_id,
        "subject": subject.lab_id if hasattr(subject, "lab_id") else subject,
        "work_kind": work_kind,
        "amount": amount,
        "hardware_factor": hardware_factor,
        "utilization": utilization,
        "credits": credits,
        "reference": reference,
        "ts": ts,
        "params": dict(PROTOCOL_PARAMS) if params is None else params,
    }


def test_merge_converges_regardless_of_order(tmp_path):
    a, b = generate_identity("a"), generate_identity("b")
    la = _ledger(tmp_path, "a.jsonl")
    lb = _ledger(tmp_path, "b.jsonl")
    verifier = generate_identity("verifier")
    la.issue_earn(verifier, a.lab_id, "inference_tokens", 100_000, ts=T0, reference="receipt-a")
    lb.issue_earn(verifier, b.lab_id, "inference_tokens", 50_000, ts=T0, reference="receipt-b")
    la.issue_spend(a, 10.0, credit_to=b.lab_id, ts=T0 + 5)

    entries = collect_entries([tmp_path / "a.jsonl", tmp_path / "b.jsonl"])
    m1 = merge_entries(entries)
    shuffled = list(entries)
    random.Random(1).shuffle(shuffled)
    m2 = merge_entries(shuffled)
    assert m1["balances"] == m2["balances"]
    assert m1["root"] == m2["root"]
    assert m1["balances"][b.lab_id] > 0
    assert m1["balances"][TREASURY_LAB_ID] == pytest.approx(0.1)  # 1% of 10


def test_double_spend_fork_exactly_one_loses(tmp_path):
    lab = generate_identity("double-spender")
    verifier = generate_identity("verifier")
    # Same lab, two forked ledger files each spending the same credits.
    fork1 = _ledger(tmp_path, "fork1.jsonl")
    fork2 = _ledger(tmp_path, "fork2.jsonl")
    for fork in (fork1, fork2):
        fork.issue_earn(verifier, lab.lab_id, "inference_tokens", 100_000, ts=T0, reference="receipt-fork")
        fork.issue_spend(lab, 100.0, ts=T0 + 10)
    entries = collect_entries([tmp_path / "fork1.jsonl", tmp_path / "fork2.jsonl"])
    merged = merge_entries(entries)
    # Earns dedupe (identical record? different files, same content -> same hash)
    # spends have same ts but different record_hash? content identical -> same
    # record_hash too, so they dedupe to ONE spend. Balance must be earn-100.
    spends = [r for r in merged["valid"] if r["type"] == "spend"]
    assert len(spends) == 1
    assert merged["balances"][lab.lab_id] == pytest.approx(
        fork1.balance(lab.lab_id, at_ts=T0 + 10))


def test_double_spend_distinct_records_one_invalid(tmp_path):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    other = generate_identity("other")
    l1 = _ledger(tmp_path, "l1.jsonl")
    l2 = _ledger(tmp_path, "l2.jsonl")
    earn = l1.issue_earn(verifier, lab.lab_id, "inference_tokens", 100_000, ts=T0, reference="receipt-double")
    assert earn["credits"] == pytest.approx(300.0)  # 100 units x3 epoch at genesis
    # Fork: copy the identical earn record into l2 so both forks can
    # locally issue a *different* 250-credit spend (distinct records).
    import json as _json

    with open(tmp_path / "l2.jsonl", "w") as fh:
        fh.write(_json.dumps(earn) + "\n")
    l1.issue_spend(lab, 250.0, credit_to=other.lab_id, reason="fork-A", ts=T0 + 10)
    l2.issue_spend(lab, 250.0, credit_to=verifier.lab_id, reason="fork-B", ts=T0 + 20)

    entries = collect_entries([tmp_path / "l1.jsonl", tmp_path / "l2.jsonl"])
    merged = merge_entries(entries)
    # Earn dedupes to 300; first spend (earlier ts) wins, second is invalid.
    assert merged["height"] == 2  # earn + winning spend
    assert merged["balances"][lab.lab_id] == pytest.approx(50.0)
    invalid_spends = [i for i in merged["invalid"] if i["record"]["type"] == "spend"]
    assert len(invalid_spends) == 1
    assert "insufficient" in invalid_spends[0]["reason"]


def test_checkpoint_cosign_quorum(tmp_path):
    a, b, c = generate_identity("a"), generate_identity("b"), generate_identity("c")
    verifier = generate_identity("verifier")
    ledger = _ledger(tmp_path, "x.jsonl")
    ledger.issue_earn(verifier, a.lab_id, "inference_tokens", 1000, ts=T0, reference="receipt-cp")
    merged = merge_entries(collect_entries([tmp_path / "x.jsonl"]))
    cp = make_checkpoint(a, merged, ts=T0 + 100)
    assert verify_checkpoint(cp, min_signers=1) is True
    assert verify_checkpoint(cp, min_signers=2) is False
    cp = cosign_checkpoint(b, cp)
    assert verify_checkpoint(cp, min_signers=2) is True
    assert verify_checkpoint(cp, min_signers=3) is False
    cp = cosign_checkpoint(c, cp)
    assert verify_checkpoint(cp, min_signers=3) is True
    assert verify_checkpoint(cp, min_signers=3, expected_root=merged["root"]) is True
    assert verify_checkpoint(cp, min_signers=3, expected_root="0" * 64) is False
    anchor = make_anchor(cp, "git-commit:deadbeef")
    assert anchor["root"] == merged["root"] and anchor["external_ref"] == "git-commit:deadbeef"


def test_equivocation_detected():
    a = generate_identity("a")
    cp1 = make_checkpoint(a, {"height": 5, "root": "aa" * 32}, ts=T0)
    cp2 = make_checkpoint(a, {"height": 5, "root": "bb" * 32}, ts=T0 + 1)
    cp_ok = make_checkpoint(a, {"height": 6, "root": "cc" * 32}, ts=T0 + 2)
    proofs = detect_equivocation([cp1, cp2, cp_ok])
    assert len(proofs) == 1
    assert proofs[0]["lab_id"] == a.lab_id and proofs[0]["height"] == 5
    assert set(proofs[0]["roots"]) == {"aa" * 32, "bb" * 32}
    # tampered checkpoint is ignored, not a proof
    forged = dict(cp2, root="dd" * 32)
    assert detect_equivocation([cp1, forged]) == []


def test_tampered_entry_excluded_from_merge(tmp_path):
    import json

    a = generate_identity("a")
    verifier = generate_identity("verifier")
    ledger = _ledger(tmp_path, "x.jsonl")
    ledger.issue_earn(verifier, a.lab_id, "inference_tokens", 1000, ts=T0, reference="receipt-tamper")
    path = tmp_path / "x.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[0]["credits"] = 999999.0
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    merged = merge_entries(collect_entries([path]))
    assert merged["height"] == 0
    assert merged["balances"] == {}
    assert merged["invalid"][0]["reason"] == "bad hash or signature"


# -- hostile merge replay -------------------------------------------------------


def test_inflated_earn_invalid_at_merge():
    """Correctly signed earn whose credits exceed protocol recomputation."""
    beneficiary = generate_identity("beneficiary")
    verifier = generate_identity("verifier")
    # 1000 tokens at T0 -> honest credits 3.0; claim a fake-genesis windfall.
    rec = _crafted(_earn_rec(verifier, beneficiary, credits=9999.0), verifier)
    merged = merge_entries([rec])
    assert merged["height"] == 0
    assert merged["balances"].get(beneficiary.lab_id, 0.0) == 0.0
    assert merged["invalid"][0]["reason"] == "earn credits do not match recomputation"


def test_fake_genesis_earn_invalid_at_merge():
    """Backdated earn minted off a fake genesis (non-protocol params)."""
    beneficiary = generate_identity("beneficiary")
    verifier = generate_identity("verifier")
    fake_params = dict(PROTOCOL_PARAMS, genesis_ts=1_600_000_000)
    # credits=3.0 still matches protocol recomputation at T0, so only
    # the params check can catch this record.
    rec = _crafted(_earn_rec(verifier, beneficiary, credits=3.0, params=fake_params), verifier)
    merged = merge_entries([rec])
    assert merged["height"] == 0
    assert merged["balances"].get(beneficiary.lab_id, 0.0) == 0.0
    assert merged["invalid"][0]["reason"] == "non-protocol params"


def test_self_issuance_earn_invalid_at_merge():
    lab = generate_identity("lab")
    rec = _crafted(_earn_rec(lab, lab, credits=3.0), lab)
    merged = merge_entries([rec])
    assert merged["height"] == 0
    assert merged["balances"].get(lab.lab_id, 0.0) == 0.0
    assert merged["invalid"][0]["reason"] == "self-issuance"


def test_forged_spend_invalid_at_merge(tmp_path):
    victim = generate_identity("victim")
    attacker = generate_identity("attacker")
    verifier = generate_identity("verifier")
    ledger = _ledger(tmp_path, "v.jsonl")
    ledger.issue_earn(verifier, victim.lab_id, "inference_tokens", 100_000,
                      ts=T0, reference="receipt-victim-merge")
    earn_rec = collect_entries([tmp_path / "v.jsonl"])[0]
    forged_spend = _crafted({
        "schema": "agentlab-credit/1",
        "type": "spend",
        "lab_id": attacker.lab_id,
        "subject": victim.lab_id,
        "credits": 100.0,
        "credit_to": attacker.lab_id,
        "reason": "forged spend",
        "fee_bps": PROTOCOL_FEE_BPS,
        "ts": T0 + 10,
        "params": dict(PROTOCOL_PARAMS),
    }, attacker)
    merged = merge_entries([earn_rec, forged_spend])
    assert merged["height"] == 1  # only the honest earn
    assert merged["balances"][victim.lab_id] == pytest.approx(300.0)
    assert merged["balances"].get(attacker.lab_id, 0.0) == 0.0
    reasons = [i["reason"] for i in merged["invalid"]]
    assert "spend signer does not match subject" in reasons


def test_lab_binding_mismatch_earn_invalid_at_merge():
    """Earn claims lab_id=victim but is signed by the attacker."""
    victim = generate_identity("victim")
    attacker = generate_identity("attacker")
    beneficiary = generate_identity("beneficiary")
    rec_dict = _earn_rec(victim, beneficiary, credits=3.0)
    rec = _crafted(rec_dict, attacker)
    merged = merge_entries([rec])
    assert merged["height"] == 0
    assert merged["balances"].get(beneficiary.lab_id, 0.0) == 0.0
    assert "signer_public_key" in merged["invalid"][0]["reason"]


def test_inf_nan_earn_invalid_at_merge():
    beneficiary = generate_identity("beneficiary")
    verifier = generate_identity("verifier")
    for amount, credits in ((math.inf, math.inf), (math.nan, math.nan), (1000.0, math.inf)):
        rec = _crafted(_earn_rec(verifier, beneficiary, amount=amount, credits=credits), verifier)
        merged = merge_entries([rec])
        assert merged["height"] == 0
        assert merged["balances"].get(beneficiary.lab_id, 0.0) == 0.0
        assert merged["invalid"]


def test_merge_expiry_days_uses_max_ts_as_now(tmp_path):
    lab = generate_identity("lab")
    verifier = generate_identity("verifier")
    ledger = _ledger(tmp_path, "exp.jsonl")
    ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 100_000, ts=T0, reference="receipt-old")
    ledger.issue_earn(verifier, lab.lab_id, "inference_tokens", 10_000, ts=T0 + 90 * 86400,
                      reference="receipt-new")
    entries = collect_entries([tmp_path / "exp.jsonl"])
    fresh = merge_entries(entries)
    assert fresh["balances"][lab.lab_id] == pytest.approx(330.0)
    expired = merge_entries(entries, expiry_days=30)
    # Max ts is T0+90d: the T0 earn (300cr) is expired, the new one (30cr) stands.
    assert expired["balances"][lab.lab_id] == pytest.approx(30.0)
    assert expired["height"] == 1
    assert any(i["reason"] == "expired earn" for i in expired["invalid"])


def test_merge_spend_uses_record_fee(tmp_path):
    spender = generate_identity("spender")
    provider = generate_identity("provider")
    verifier = generate_identity("verifier")
    ledger = _ledger(tmp_path, "fee.jsonl")
    ledger.issue_earn(verifier, spender.lab_id, "inference_tokens", 100_000,
                      ts=T0, reference="receipt-fee-merge")
    ledger.issue_spend(spender, 100.0, credit_to=provider.lab_id, ts=T0 + 1)
    merged = merge_entries(collect_entries([tmp_path / "fee.jsonl"]), fee_bps=5000)
    # Recorded fee (100 bps) wins over the merging replica's fee_bps arg.
    assert merged["balances"][provider.lab_id] == pytest.approx(99.0)
    assert merged["balances"][TREASURY_LAB_ID] == pytest.approx(1.0)


# -- hostile checkpoints --------------------------------------------------------


def _resign_checkpoint(cp, signer):
    forged = dict(cp)
    forged["cosignatures"] = list(cp.get("cosignatures", []))
    core = {k: v for k, v in forged.items() if k not in ("signature", "cosignatures")}
    forged["signature"] = signer.sign_json(core)
    return forged


def test_checkpoint_lab_binding_mismatch_rejected():
    a = generate_identity("a")
    b = generate_identity("b")
    cp = make_checkpoint(a, {"height": 3, "root": "aa" * 32}, ts=T0)
    assert verify_checkpoint(cp, min_signers=1) is True
    # Attacker (a's key) claims to be b: signature is valid for a's key,
    # but the claimed lab_id is not derived from that key.
    forged = _resign_checkpoint(dict(cp, lab_id=b.lab_id), a)
    assert verify_checkpoint(forged, min_signers=1) is False


def test_checkpoint_cosigner_lab_mismatch_not_counted():
    a, b, c = generate_identity("a"), generate_identity("b"), generate_identity("c")
    cp = make_checkpoint(a, {"height": 3, "root": "aa" * 32}, ts=T0)
    cp = cosign_checkpoint(b, cp)
    # Cosignatures are unsigned labels: relabel b's cosignature as c's lab.
    cp["cosignatures"][0]["lab_id"] = c.lab_id
    assert verify_checkpoint(cp, min_signers=1) is True
    assert verify_checkpoint(cp, min_signers=2) is False


def test_equivocation_framing_rejected():
    victim = generate_identity("victim")
    attacker = generate_identity("attacker")
    legit = make_checkpoint(victim, {"height": 5, "root": "aa" * 32}, ts=T0)
    # Attacker signs a conflicting root but claims the victim's lab_id.
    framed = make_checkpoint(attacker, {"height": 5, "root": "bb" * 32}, ts=T0 + 1)
    framed = _resign_checkpoint(dict(framed, lab_id=victim.lab_id), attacker)
    assert detect_equivocation([legit, framed]) == []
    # The attacker's honest checkpoint under their own id also frames nobody.
    honest_attacker = make_checkpoint(attacker, {"height": 5, "root": "bb" * 32}, ts=T0 + 1)
    assert detect_equivocation([legit, honest_attacker]) == []
