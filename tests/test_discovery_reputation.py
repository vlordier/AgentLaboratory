"""Tests for discovery.py, reputation.py and searchindex.py.

Signing-dependent tests prefer the real ``identity.generate_identity``
when the parallel identity module is present, and otherwise fall back
to a minimal fake Ed25519 identity (``cryptography``); tests that need
signing skip cleanly when ``cryptography`` is unavailable.  BM25 and
``compare_runs`` tests use plain dicts/strings and never skip.
"""

import hashlib
import inspect
import json

import pytest

from discovery import AnnouncementLog, common_topics
from reputation import ReceiptLedger, compare_runs
from searchindex import LocalIndex, federated_search


# ---------------------------------------------------------------------------
# Identity helpers
# ---------------------------------------------------------------------------


def _canonical(obj) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


class _FakeIdentity:
    """Minimal stand-in matching the identity duck-type contract.

    ``lab_id`` is derived from the generated public key
    (``"lab:" + sha256(der).hexdigest()``), like the real identity, so
    it satisfies the signer<->lab binding enforced by discovery and
    reputation.  The constructor argument is kept only as a human
    name/seed for call-site compatibility.
    """

    def __init__(self, lab_id=None):
        self._name = lab_id
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
        )

        self._private = Ed25519PrivateKey.generate()
        self.lab_id = "lab:" + hashlib.sha256(
            self.public_key_der()
        ).hexdigest()

    def public_key_der(self) -> bytes:
        from cryptography.hazmat.primitives import serialization

        return self._private.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )

    def sign_json(self, obj) -> str:
        return self._private.sign(_canonical(obj)).hex()


def _real_identity(lab_id):
    """Try the real identity module, if present; return None on failure."""
    try:
        import identity
    except Exception:
        return None

    def _acceptable(obj) -> bool:
        return (
            obj is not None
            and isinstance(getattr(obj, "lab_id", None), str)
            and bool(getattr(obj, "lab_id"))
            and callable(getattr(obj, "sign_json", None))
            and callable(getattr(obj, "public_key_der", None))
        )

    generate = getattr(identity, "generate_identity", None)
    if callable(generate):
        attempts = []
        try:
            params = list(inspect.signature(generate).parameters)
        except (TypeError, ValueError):
            params = []
        path_like = {"path", "key_dir", "dir", "directory", "output_dir", "key_path"}
        if "lab_id" in params:
            attempts.append(lambda: generate(lab_id=lab_id))
        elif any(name in params for name in ("name", "lab", "identity_id", "id")):
            name = next(
                n for n in ("name", "lab", "identity_id", "id") if n in params
            )
            attempts.append(lambda name=name: generate(**{name: lab_id}))
        elif params and not any(p in path_like for p in params):
            attempts.append(lambda: generate(lab_id))
        if not attempts:
            attempts.append(lambda: generate())
        for attempt in attempts:
            try:
                result = attempt()
            except Exception:
                continue
            if _acceptable(result):
                return result
        return None

    lab_identity = getattr(identity, "LabIdentity", None)
    if lab_identity is not None:
        for factory_name in ("generate", "create", "new"):
            factory = getattr(lab_identity, factory_name, None)
            if not callable(factory):
                continue
            for attempt in (lambda f=factory: f(lab_id), lambda f=factory: f()):
                try:
                    result = attempt()
                except Exception:
                    continue
                if _acceptable(result):
                    return result
    return None


def _make_identity(lab_id):
    pytest.importorskip("cryptography")
    real = None
    try:
        real = _real_identity(lab_id)
    except Exception:
        real = None
    if real is not None:
        return real
    return _FakeIdentity(lab_id)


# ---------------------------------------------------------------------------
# discovery: AnnouncementLog
# ---------------------------------------------------------------------------


def test_publish_read_by_topic_and_artifact(tmp_path):
    ident = _make_identity("lab-a")
    log = AnnouncementLog(tmp_path / "announce.jsonl")

    rec1 = log.publish(ident, "ml/agents", "experiment_run", "abc123", ts=1000.0)
    rec2 = log.publish(ident, "ml/agents", "paper", "def456", ts=1001.0)
    rec3 = log.publish(ident, "ml/vision", "experiment_run", "ghi789", ts=1002.0)

    assert rec1["schema"] == "agentlab-announce/1"
    assert rec1["topic"] == "ml/agents"
    assert rec1["kind"] == "experiment_run"
    assert rec1["artifact_hash"] == "abc123"
    assert rec1["lab_id"] == ident.lab_id
    assert rec1["ts"] == 1000.0
    assert rec1["prev_hash"] == "0" * 64
    assert rec2["prev_hash"] == rec1["record_hash"]
    assert rec1["signature"] and rec1["signer_public_key"]

    assert log.read_all() == [rec1, rec2, rec3]
    assert log.by_topic("ml/agents") == [rec1, rec2]
    assert log.by_topic("ml/vision") == [rec3]
    assert log.by_topic("missing") == []
    assert log.by_artifact("def456") == [rec2]
    assert log.by_artifact("missing") == []
    assert log.verify_record(rec1)
    assert log.verify_chain()
    assert common_topics(log) == {"ml/agents": 2, "ml/vision": 1}


def test_common_topics_with_plain_records():
    records = [
        {"topic": "a"},
        {"topic": "a"},
        {"topic": "b"},
        {"no_topic": True},
    ]
    assert common_topics(records) == {"a": 2, "b": 1}


def test_sync_from_dedupes_shared_records(tmp_path):
    ident = _make_identity("lab-a")
    log_a = AnnouncementLog(tmp_path / "a.jsonl")
    log_b_path = tmp_path / "b.jsonl"

    shared = log_a.publish(ident, "ml/agents", "experiment_run", "shared", ts=1000.0)

    # Log B starts as a copy of A (the shared record), then adds one more.
    log_b_path.write_text(log_a.path.read_text(encoding="utf-8"), encoding="utf-8")
    log_b = AnnouncementLog(log_b_path)
    extra = log_b.publish(ident, "ml/agents", "paper", "extra", ts=1001.0)

    added = log_a.sync_from(str(log_b_path))
    assert added == 1  # only `extra`, not the shared record again
    hashes = [r["record_hash"] for r in log_a.read_all()]
    assert hashes == [shared["record_hash"], extra["record_hash"]]
    # Idempotent: syncing again adds nothing.
    assert log_a.sync_from(log_b_path) == 0


def test_sync_from_skips_hash_invalid_records(tmp_path):
    ident = _make_identity("lab-a")
    log_a = AnnouncementLog(tmp_path / "a.jsonl")
    log_b = AnnouncementLog(tmp_path / "b.jsonl")
    log_a.publish(ident, "t", "k", "artifact-a", ts=1000.0)
    good = log_b.publish(ident, "t", "k", "artifact-b", ts=1001.0)
    bad = dict(good)
    bad["topic"] = "tampered"  # record_hash no longer recomputes
    with log_b.path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(bad, sort_keys=True) + "\n")
    good2 = log_b.publish(ident, "t", "k", "artifact-c", ts=1002.0)

    added = log_a.sync_from(log_b.path)
    assert added == 2
    topics = [r["topic"] for r in log_a.read_all()]
    assert "tampered" not in topics
    assert good2["artifact_hash"] == "artifact-c"


def test_sync_from_forged_announcement_imports_zero(tmp_path):
    ident = _make_identity("lab-a")
    source = AnnouncementLog(tmp_path / "source.jsonl")
    good = source.publish(ident, "t", "k", "artifact-b", ts=1001.0)

    # Forged copy: hash still recomputes (signature is not hashed), but
    # the signature is garbage, so verify-before-dedupe sync must
    # import nothing.
    forged = dict(good)
    sig = forged["signature"]
    forged["signature"] = ("0" if sig[0] != "0" else "1") + sig[1:]
    forged_path = tmp_path / "forged.jsonl"
    forged_path.write_text(
        json.dumps(forged, sort_keys=True) + "\n", encoding="utf-8"
    )

    dest = AnnouncementLog(tmp_path / "dest.jsonl")
    assert dest.sync_from(forged_path) == 0
    assert dest.read_all() == []
    # And the forged record must not poison dedupe for the genuine one.
    assert dest.sync_from(source.path) == 1
    assert dest.read_all() == [good]


def test_verify_record_tamper_fails(tmp_path):
    ident = _make_identity("lab-a")
    log = AnnouncementLog(tmp_path / "announce.jsonl")
    rec = log.publish(ident, "ml/agents", "experiment_run", "abc123", ts=1000.0)
    assert log.verify_record(rec)

    tampered = dict(rec)
    tampered["topic"] = "evil/topic"
    assert not log.verify_record(tampered)

    tampered_artifact = dict(rec)
    tampered_artifact["artifact_hash"] = "forged"
    assert not log.verify_record(tampered_artifact)

    bad_sig = dict(rec)
    bad_sig["signature"] = ("0" if rec["signature"][0] != "0" else "1") + rec["signature"][1:]
    assert not log.verify_record(bad_sig)

    missing = dict(rec)
    del missing["record_hash"]
    assert not log.verify_record(missing)


def test_empty_log_reads(tmp_path):
    log = AnnouncementLog(tmp_path / "missing.jsonl")
    assert log.read_all() == []
    assert log.by_topic("x") == []
    assert common_topics(log) == {}
    assert log.sync_from(tmp_path / "also-missing.jsonl") == 0


# ---------------------------------------------------------------------------
# reputation: compare_runs
# ---------------------------------------------------------------------------


def _run(metric_value, *, lab_id="lab-b", log_hash="log-b", metric_name="accuracy", task_hash="task-1"):
    return {
        "schema": "agentlab-run/1",
        "task_hash": task_hash,
        "lab_id": lab_id,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "status": "ok",
        "log_hash": log_hash,
        "commit": "abc",
    }


def test_compare_runs_agree_exact_and_within_tolerance():
    run_a = _run(0.90, lab_id="lab-a", log_hash="log-a")
    run_b = _run(0.90)
    result = compare_runs(run_a, run_b)
    assert result["verdict"] == "agree"
    assert result["metric_a"] == 0.90
    assert result["metric_b"] == 0.90
    assert result["abs_diff"] == 0.0
    assert isinstance(result["reason"], str) and result["reason"]

    run_b_close = _run(0.91)
    assert compare_runs(run_a, run_b_close, tolerance=0.05)["verdict"] == "agree"


def test_compare_runs_disagree():
    run_a = _run(0.90, lab_id="lab-a", log_hash="log-a")
    run_b = _run(0.50)
    result = compare_runs(run_a, run_b)
    assert result["verdict"] == "disagree"
    assert result["abs_diff"] == pytest.approx(0.40)


def test_compare_runs_tolerance_is_relative_to_metric_a():
    run_a = _run(100.0, lab_id="lab-a", log_hash="log-a")
    run_b = _run(102.0)
    # threshold = tolerance * max(1.0, |100|) -> 5.0 at 5%, 1.0 at 1%
    assert compare_runs(run_a, run_b, tolerance=0.05)["verdict"] == "agree"
    assert compare_runs(run_a, run_b, tolerance=0.01)["verdict"] == "disagree"


def test_compare_runs_incomparable_different_task():
    run_a = _run(0.90, lab_id="lab-a", log_hash="log-a", task_hash="task-1")
    run_b = _run(0.90, task_hash="task-2")
    result = compare_runs(run_a, run_b)
    assert result["verdict"] == "incomparable"
    assert result["abs_diff"] is None
    assert "task" in result["reason"]


def test_compare_runs_incomparable_metric_name_mismatch():
    run_a = _run(0.90, lab_id="lab-a", log_hash="log-a", metric_name="accuracy")
    run_b = _run(0.90, metric_name="f1")
    result = compare_runs(run_a, run_b)
    assert result["verdict"] == "incomparable"
    assert result["abs_diff"] is None


def test_compare_runs_incomparable_missing_or_non_numeric_metric():
    run_a = _run(0.90, lab_id="lab-a", log_hash="log-a")
    for bad_value in (None, "high", float("nan"), True):
        run_b = _run(bad_value)
        result = compare_runs(run_a, run_b)
        assert result["verdict"] == "incomparable", bad_value
        assert result["metric_b"] is None
        assert result["abs_diff"] is None

    run_b_missing = _run(0.90)
    del run_b_missing["metric_value"]
    assert compare_runs(run_a, run_b_missing)["verdict"] == "incomparable"


# ---------------------------------------------------------------------------
# reputation: ReceiptLedger
# ---------------------------------------------------------------------------


def test_receipt_issue_and_reputation_score(tmp_path):
    issuer = _make_identity("lab-issuer")
    ledger = ReceiptLedger(tmp_path / "receipts.jsonl")

    ledger.issue(issuer, "run_kept", "lab-subject", "art-1", ts=1000.0)
    ledger.issue(issuer, "replication_agree", "lab-subject", "art-2", ts=1001.0)
    ledger.issue(issuer, "review", "lab-subject", "art-3", ts=1002.0)
    ledger.issue(issuer, "replication_disagree", "lab-subject", "art-4", ts=1003.0)
    ledger.issue(issuer, "pin", "lab-subject", "art-5", ts=1004.0)
    ledger.issue(issuer, "run_discarded", "lab-subject", "art-6", ts=1005.0)
    ledger.issue(issuer, "run_kept", "someone-else", "art-7", ts=1006.0)

    records = ledger.read_all()
    assert len(records) == 7
    first = records[0]
    assert first["schema"] == "agentlab-receipt/1"
    assert first["type"] == "run_kept"
    assert first["subject_lab_id"] == "lab-subject"
    assert first["lab_id"] == issuer.lab_id
    assert first["prev_hash"] == "0" * 64
    assert records[1]["prev_hash"] == first["record_hash"]

    # score = replication_agree*2 + run_kept + review - replication_disagree
    #       = 2 + 1 + 1 - 1 = 3.0   (pin counted, weight 0)
    assert ledger.reputation("lab-subject") == {
        "run_kept": 1,
        "replication_agree": 1,
        "replication_disagree": 1,
        "review": 1,
        "pin": 1,
        "penalty": 0,
        "clawback": 0,
        "score": 3.0,
    }
    assert ledger.reputation("someone-else")["run_kept"] == 1
    assert ledger.reputation("nobody") == {
        "run_kept": 0,
        "replication_agree": 0,
        "replication_disagree": 0,
        "review": 0,
        "pin": 0,
        "penalty": 0,
        "clawback": 0,
        "score": 0.0,
    }
    assert ledger.verify_chain()


def test_receipt_invalid_type_rejected(tmp_path):
    issuer = _make_identity("lab-issuer")
    ledger = ReceiptLedger(tmp_path / "receipts.jsonl")
    with pytest.raises(ValueError):
        ledger.issue(issuer, "bogus_type", "lab-subject", "art-1")
    assert ledger.read_all() == []


def test_receipt_tamper_breaks_verify_chain(tmp_path):
    issuer = _make_identity("lab-issuer")
    ledger = ReceiptLedger(tmp_path / "receipts.jsonl")
    ledger.issue(issuer, "run_kept", "lab-subject", "art-1", metric_value=0.9, ts=1000.0)
    ledger.issue(issuer, "review", "lab-subject", "art-2", ts=1001.0)
    assert ledger.verify_chain()

    lines = ledger.path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["metric_value"] = 0.1
    lines[0] = json.dumps(tampered, sort_keys=True)
    ledger.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert not ledger.verify_chain()

    # Breaking a prev_hash link also fails, even with valid JSON.
    ledger2 = ReceiptLedger(tmp_path / "receipts2.jsonl")
    ledger2.issue(issuer, "run_kept", "lab-subject", "art-1", ts=1000.0)
    ledger2.issue(issuer, "review", "lab-subject", "art-2", ts=1001.0)
    lines = ledger2.path.read_text(encoding="utf-8").splitlines()
    broken = json.loads(lines[1])
    broken["prev_hash"] = "f" * 64
    lines[1] = json.dumps(broken, sort_keys=True)
    ledger2.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert not ledger2.verify_chain()


def test_issue_for_comparison(tmp_path):
    issuer = _make_identity("lab-issuer")
    ledger = ReceiptLedger(tmp_path / "receipts.jsonl")
    run_a = _run(0.90, lab_id="lab-a", log_hash="log-a")

    agree_b = _run(0.91, lab_id="lab-b", log_hash="log-b")
    rec = ledger.issue_for_comparison(issuer, run_a, agree_b, tolerance=0.05)
    assert rec is not None
    assert rec["type"] == "replication_agree"
    assert rec["subject_lab_id"] == "lab-b"
    assert rec["artifact_hash"] == "log-b"
    assert rec["task_hash"] == "task-1"
    assert rec["metric_value"] == 0.91
    assert ledger.reputation("lab-b")["replication_agree"] == 1
    assert ledger.reputation("lab-b")["score"] == 2.0

    disagree_b = _run(0.50, lab_id="lab-c", log_hash="log-c")
    rec = ledger.issue_for_comparison(issuer, run_a, disagree_b)
    assert rec is not None
    assert rec["type"] == "replication_disagree"
    assert rec["subject_lab_id"] == "lab-c"
    assert ledger.reputation("lab-c")["replication_disagree"] == 1
    assert ledger.reputation("lab-c")["score"] == -1.0

    other_task_b = _run(0.90, lab_id="lab-d", log_hash="log-d", task_hash="task-2")
    before = len(ledger.read_all())
    assert ledger.issue_for_comparison(issuer, run_a, other_task_b) is None
    assert len(ledger.read_all()) == before
    assert ledger.verify_chain()


# ---------------------------------------------------------------------------
# searchindex: LocalIndex + federated_search
# ---------------------------------------------------------------------------


def test_local_index_ranking():
    index = LocalIndex()
    index.add("cats", "cats cats cats dogs")
    index.add("mixed", "dogs birds fish")
    index.add("physics", "quantum physics relativity")

    results = index.search("cats")
    assert results and results[0][0] == "cats"
    assert all(score > 0 for _, score in results)

    results = index.search("quantum physics")
    assert results[0][0] == "physics"

    results = index.search("dogs")
    assert [doc_id for doc_id, _ in results] == ["cats", "mixed"] or results[0][0] in (
        "cats",
        "mixed",
    )
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)

    assert index.search("nonexistentterm") == []


def test_local_index_empty_query_and_index():
    index = LocalIndex()
    assert index.search("anything") == []
    assert index.search("") == []

    index.add("doc", "some text here")
    assert index.search("") == []
    assert index.search("   ") == []
    assert index.search("!!!") == []
    assert index.search("some", k=0) == []


def test_local_index_add_artifact_text_and_replace():
    index = LocalIndex()
    index.add_artifact_text("doc", "alpha beta")
    assert index.search("alpha")[0][0] == "doc"

    index.add("doc", "gamma delta")
    assert index.search("alpha") == []
    assert index.search("gamma")[0][0] == "doc"


def test_federated_merge_uses_rrf_rank_fusion():
    index1 = LocalIndex()
    index1.add("shared", "alpha beta")
    index1.add("only1", "alpha one")

    index2 = LocalIndex()
    index2.add("shared", "alpha beta gamma gamma gamma")
    index2.add("only2", "gamma two")

    # RRF semantics (not raw-score merging): fused score per doc is
    # sum over indexes of 1/(60+rank), rank starting at 1, computed
    # from each index's own search(query, k) ranking.
    expected: dict[str, float] = {}
    for index in (index1, index2):
        for rank, (doc_id, _raw) in enumerate(
            index.search("alpha gamma", k=10), start=1
        ):
            expected[doc_id] = expected.get(doc_id, 0.0) + 1.0 / (60 + rank)

    results = federated_search("alpha gamma", [index1, index2], k=10)
    doc_ids = [doc_id for doc_id, _ in results]
    assert doc_ids.count("shared") == 1
    assert set(doc_ids) == {"shared", "only1", "only2"}
    fused = dict(results)
    for doc_id, score in expected.items():
        assert fused[doc_id] == pytest.approx(score)
    # A doc present in both indexes (fused from two ranks) outranks
    # single-index docs.
    assert doc_ids[0] == "shared"
    assert fused["shared"] > fused["only1"]
    assert fused["shared"] > fused["only2"]
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)

    assert [doc_id for doc_id, _ in federated_search("alpha gamma", [index1, index2], k=1)] == [
        doc_ids[0]
    ]
    assert federated_search("alpha", []) == []
    assert federated_search("", [index1, index2]) == []


@pytest.mark.parametrize("bad_k", [0, -1, 1001, 10**9, float("inf"), float("nan")])
def test_federated_search_rejects_out_of_bounds_k(bad_k):
    index = LocalIndex()
    index.add("doc", "alpha beta")
    with pytest.raises(ValueError):
        federated_search("alpha", [index], k=bad_k)


def test_federated_search_k_boundaries_are_allowed():
    index = LocalIndex()
    index.add("doc", "alpha beta")
    assert [d for d, _ in federated_search("alpha", [index], k=1)] == ["doc"]
    assert [d for d, _ in federated_search("alpha", [index], k=1000)] == ["doc"]


def test_penalty_and_clawback_score_math(tmp_path):
    issuer = _make_identity("lab-issuer-p")
    ledger = ReceiptLedger(tmp_path / "receipts2.jsonl")
    ledger.issue(issuer, "replication_agree", "lab-subject", "art-1", ts=2000.0)
    ledger.issue(issuer, "penalty", "lab-subject", "art-2", ts=2001.0)
    ledger.issue(issuer, "clawback", "lab-subject", "art-3", ts=2002.0)
    rep = ledger.reputation("lab-subject")
    assert rep["penalty"] == 1 and rep["clawback"] == 1
    # score = replication_agree*2 - penalty*10 - clawback*2 = 2 - 10 - 2
    assert rep["score"] == -10.0
