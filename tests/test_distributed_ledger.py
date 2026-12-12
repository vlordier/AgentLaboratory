"""Tests for distributed_ledger: deterministic merge replay, checkpoints, equivocation."""

import random

import pytest

from credits import TREASURY_LAB_ID, CreditLedger
from distributed_ledger import (
    collect_entries,
    cosign_checkpoint,
    detect_equivocation,
    make_anchor,
    make_checkpoint,
    merge_entries,
    verify_checkpoint,
)
from identity import generate_identity

T0 = 1_700_000_000.0


def _ledger(tmp_path, name, genesis=T0):
    return CreditLedger(tmp_path / name, genesis_ts=genesis)


def test_merge_converges_regardless_of_order(tmp_path):
    a, b = generate_identity("a"), generate_identity("b")
    la = _ledger(tmp_path, "a.jsonl")
    lb = _ledger(tmp_path, "b.jsonl")
    verifier = generate_identity("verifier")
    la.issue_earn(verifier, a.lab_id, "inference_tokens", 100_000, ts=T0)
    lb.issue_earn(verifier, b.lab_id, "inference_tokens", 50_000, ts=T0)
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
        fork.issue_earn(verifier, lab.lab_id, "inference_tokens", 100_000, ts=T0)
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
    earn = l1.issue_earn(verifier, lab.lab_id, "inference_tokens", 100_000, ts=T0)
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
    ledger = _ledger(tmp_path, "x.jsonl")
    ledger.issue_earn(a, a.lab_id, "inference_tokens", 1000, ts=T0)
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
    ledger = _ledger(tmp_path, "x.jsonl")
    ledger.issue_earn(a, a.lab_id, "inference_tokens", 1000, ts=T0)
    path = tmp_path / "x.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[0]["credits"] = 999999.0
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    merged = merge_entries(collect_entries([path]))
    assert merged["height"] == 0
    assert merged["balances"] == {}
    assert merged["invalid"][0]["reason"] == "bad hash or signature"
