"""Tests for artifacts.py (mocked/fake signer; no network or crypto deps)."""

from __future__ import annotations

import hashlib
import hmac
import json
import sys
import types
from datetime import datetime

import pytest

from artifacts import (
    ArtifactStore,
    canonical_json,
    content_hash,
    make_experiment_run,
    make_export_manifest,
    make_task_envelope,
    now_iso,
)

# ---------------------------------------------------------------------------
# Fake signer / fake identity.verify_json
#
# The fake scheme is symmetric (key derived from the public_key_der bytes
# themselves) purely so sign + verify agree without a crypto dependency.
# It is a test double only. artifacts.verify_manifest resolves
# identity.verify_json lazily, so installing this fake ``identity`` module
# in sys.modules exercises the real verification path.
# ---------------------------------------------------------------------------

FAKE_PUBLIC_DER = b"\x30\x03\x02\x01\x07fake-der"


def _fake_signature(public_der: bytes, obj: dict) -> str:
    return hashlib.sha256(
        public_der + b"\n" + canonical_json(obj)
    ).hexdigest()


class FakeSigner:
    """Signer whose ``lab_id`` is derived from its DER bytes.

    ``lab_id == "lab:" + sha256(der).hexdigest()`` -- the same derivation
    ``identity.lab_id_from_public_der`` / artifacts' local fallback use --
    so signed puts satisfy the signer<->lab binding.
    """

    def __init__(self, der: bytes = FAKE_PUBLIC_DER):
        self._der = bytes(der)

    @property
    def lab_id(self) -> str:
        return "lab:" + hashlib.sha256(self._der).hexdigest()

    def public_key_der(self) -> bytes:
        return self._der

    def sign_json(self, obj: dict) -> str:
        return _fake_signature(self.public_key_der(), obj)


def _fake_verify_json(public_der: bytes, obj: dict, signature_hex: str) -> bool:
    try:
        expected = _fake_signature(public_der, obj)
    except Exception:
        return False
    return isinstance(signature_hex, str) and hmac.compare_digest(
        expected, signature_hex
    )


@pytest.fixture
def fake_identity(monkeypatch):
    module = types.ModuleType("identity")
    module.verify_json = _fake_verify_json  # type: ignore[attr-defined]
    module.lab_id_from_public_der = (  # type: ignore[attr-defined]
        lambda der: "lab:" + hashlib.sha256(bytes(der)).hexdigest()
    )
    monkeypatch.setitem(sys.modules, "identity", module)
    return module


# ---------------------------------------------------------------------------
# canonical_json / content_hash / now_iso
# ---------------------------------------------------------------------------


def test_canonical_json_sorted_compact_utf8():
    assert canonical_json({"b": 1, "a": [2, 3]}) == b'{"a":[2,3],"b":1}'
    assert canonical_json({"é": 1}) == '{"é":1}'.encode("utf-8")
    assert isinstance(canonical_json({}), bytes)


def test_content_hash_known_value():
    # sha256(b"hello")
    assert (
        content_hash(b"hello")
        == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    )
    assert content_hash(b"") == hashlib.sha256(b"").hexdigest()


def test_now_iso_utc_z():
    stamp = now_iso()
    assert stamp.endswith("Z")
    parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    assert parsed.tzinfo is not None


# ---------------------------------------------------------------------------
# ArtifactStore: put/get round-trip, layout, dedupe
# ---------------------------------------------------------------------------


def test_put_get_roundtrip(tmp_path):
    store = ArtifactStore(tmp_path)
    payload = b"print('hi')\n"
    manifest = store.put(
        kind="code",
        payload=payload,
        lab_id="lab-1",
        parents=["deadbeef"],
        licence="MIT",
        metadata={"x": 1},
    )

    expected_hash = content_hash(payload)
    assert set(manifest) == {
        "schema",
        "kind",
        "lab_id",
        "created_at",
        "payload_hash",
        "payload_size",
        "parents",
        "licence",
        "metadata",
        "signature",
        "signer_public_key",
    }
    assert manifest["schema"] == "agentlab-artifact/1"
    assert manifest["kind"] == "code"
    assert manifest["lab_id"] == "lab-1"
    assert manifest["created_at"].endswith("Z")
    assert manifest["payload_hash"] == expected_hash
    assert manifest["payload_size"] == len(payload)
    assert manifest["parents"] == ["deadbeef"]
    assert manifest["licence"] == "MIT"
    assert manifest["metadata"] == {"x": 1}
    assert manifest["signature"] is None
    assert manifest["signer_public_key"] is None
    json.dumps(manifest)  # JSON-serializable

    # Layout: objects/<hash[:2]>/<hash>, manifests/<hash>.json
    payload_path = tmp_path / "objects" / expected_hash[:2] / expected_hash
    assert payload_path.read_bytes() == payload
    manifest_path = tmp_path / "manifests" / f"{expected_hash}.json"
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest

    assert store.get_manifest(expected_hash) == manifest
    assert store.read_payload(expected_hash) == payload
    # Unsigned manifests are not authentic: verified == signed by the
    # key derived from the claimed lab id, so these flip to False.
    assert store.verify_manifest(manifest) is False
    assert store.verify(expected_hash) is False


def test_put_defaults(tmp_path):
    store = ArtifactStore(str(tmp_path))  # str root accepted
    manifest = store.put(kind="log", payload=b"x", lab_id="lab-2")
    assert manifest["parents"] == []
    assert manifest["licence"] == "MIT"
    assert manifest["metadata"] == {}


def test_dedupe_same_payload_same_hash(tmp_path):
    store = ArtifactStore(tmp_path)
    first = store.put(kind="code", payload=b"same bytes", lab_id="lab-1")
    second = store.put(kind="code", payload=b"same bytes", lab_id="lab-1")

    assert second["payload_hash"] == first["payload_hash"]
    assert store.read_payload(first["payload_hash"]) == b"same bytes"
    # One payload file and one manifest for the one hash.
    assert len(list((tmp_path / "objects").rglob("*"))) >= 1
    object_files = [p for p in (tmp_path / "objects").rglob("*") if p.is_file()]
    assert len(object_files) == 1
    assert len(store.list_manifests()) == 1


# ---------------------------------------------------------------------------
# Tampering / verification
# ---------------------------------------------------------------------------


def test_tampered_payload_fails_verification(tmp_path, fake_identity):
    store = ArtifactStore(tmp_path)
    signer = FakeSigner()
    manifest = store.put(
        kind="code", payload=b"original", lab_id=signer.lab_id, signer=signer
    )
    payload_hash = manifest["payload_hash"]
    assert store.verify(payload_hash) is True

    payload_path = tmp_path / "objects" / payload_hash[:2] / payload_hash
    payload_path.write_bytes(b"tampered!")

    assert store.verify_manifest(manifest) is False
    assert store.verify(payload_hash) is False


def test_tampered_size_fails_verification(tmp_path, fake_identity):
    store = ArtifactStore(tmp_path)
    signer = FakeSigner()
    manifest = store.put(
        kind="code", payload=b"data", lab_id=signer.lab_id, signer=signer
    )
    assert store.verify_manifest(manifest) is True
    tampered = dict(manifest, payload_size=999)
    assert store.verify_manifest(tampered) is False


def test_verify_manifest_never_raises_on_garbage(tmp_path):
    store = ArtifactStore(tmp_path)
    assert store.verify_manifest({}) is False
    assert store.verify_manifest({"payload_hash": 123}) is False
    assert store.verify_manifest({"payload_hash": "0" * 64}) is False
    assert store.verify_manifest(None) is False  # type: ignore[arg-type]
    assert store.verify("0" * 64) is False


def test_signed_manifest_verifies_with_fake_signer(tmp_path, fake_identity):
    store = ArtifactStore(tmp_path)
    signer = FakeSigner()
    payload = b"signed payload"
    manifest = store.put(
        kind="weights",
        payload=payload,
        lab_id=signer.lab_id,
        metadata={"step": 3},
        signer=signer,
    )

    assert manifest["signer_public_key"] == FAKE_PUBLIC_DER.hex()
    manifest_without_signature = {
        k: v for k, v in manifest.items() if k != "signature"
    }
    assert manifest["signature"] == signer.sign_json(manifest_without_signature)
    json.dumps(manifest)

    assert store.verify_manifest(manifest) is True
    loaded = store.get_manifest(manifest["payload_hash"])
    assert store.verify_manifest(loaded) is True
    assert store.verify(manifest["payload_hash"]) is True

    # Tampered signed content / signature must fail.
    tampered = dict(loaded)
    tampered["metadata"] = {"step": 999}
    assert store.verify_manifest(tampered) is False

    bad_sig = dict(loaded, signature="0" * 64)
    assert store.verify_manifest(bad_sig) is False


def test_unsigned_manifest_fails_verification(tmp_path):
    # Unsigned manifests are not authentic: verify must be False, with
    # or without an identity module installed.
    store = ArtifactStore(tmp_path)
    manifest = store.put(kind="log", payload=b"log line", lab_id="lab-1")
    assert manifest["signature"] is None
    assert store.verify_manifest(manifest) is False
    assert store.verify(manifest["payload_hash"]) is False


def test_put_signer_lab_mismatch_raises(tmp_path, fake_identity):
    store = ArtifactStore(tmp_path)
    signer = FakeSigner()
    with pytest.raises(ValueError, match="does not match signer"):
        store.put(
            kind="code",
            payload=b"payload",
            lab_id="lab-not-the-signers",
            signer=signer,
        )
    assert store.list_manifests() == []


def test_overwrite_manifest_by_other_lab_raises(tmp_path, fake_identity):
    store = ArtifactStore(tmp_path)
    signer_a = FakeSigner()
    signer_b = FakeSigner(der=b"\x30\x03\x02\x01\x07other-der")
    first = store.put(
        kind="code", payload=b"same bytes", lab_id=signer_a.lab_id, signer=signer_a
    )
    # Another lab/signer cannot overwrite the existing signed manifest.
    with pytest.raises(ValueError):
        store.put(
            kind="code",
            payload=b"same bytes",
            lab_id=signer_b.lab_id,
            signer=signer_b,
        )
    # Nor can an unsigned put overwrite it.
    with pytest.raises(ValueError):
        store.put(kind="code", payload=b"same bytes", lab_id=signer_a.lab_id)
    assert store.get_manifest(first["payload_hash"])["lab_id"] == signer_a.lab_id
    assert store.verify(first["payload_hash"]) is True


@pytest.mark.parametrize(
    "bad_hash",
    ["xyz", "a" * 63, "a" * 65, "g" * 64, "A" * 64, "", 123, None],
)
def test_invalid_payload_hash_rejected(tmp_path, bad_hash):
    # Not exactly 64 lowercase hex chars: rejected on every read path.
    store = ArtifactStore(tmp_path)
    with pytest.raises(FileNotFoundError):
        store.get_manifest(bad_hash)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        store.read_payload(bad_hash)  # type: ignore[arg-type]
    assert store.verify(bad_hash) is False  # type: ignore[arg-type]
    assert store.verify_manifest({"payload_hash": bad_hash}) is False


# ---------------------------------------------------------------------------
# list_manifests / missing artefacts
# ---------------------------------------------------------------------------


def test_list_manifests(tmp_path):
    store = ArtifactStore(tmp_path)
    assert store.list_manifests() == []

    a = store.put(kind="code", payload=b"a", lab_id="lab-1")
    b = store.put(kind="log", payload=b"b", lab_id="lab-1")

    manifests = store.list_manifests()
    assert {m["payload_hash"] for m in manifests} == {
        a["payload_hash"],
        b["payload_hash"],
    }
    assert all(m["schema"] == "agentlab-artifact/1" for m in manifests)


def test_missing_manifest_raises(tmp_path):
    store = ArtifactStore(tmp_path)
    missing = "0" * 64
    with pytest.raises(FileNotFoundError, match="manifest not found"):
        store.get_manifest(missing)
    with pytest.raises(FileNotFoundError, match="payload not found"):
        store.read_payload(missing)


# ---------------------------------------------------------------------------
# make_task_envelope
# ---------------------------------------------------------------------------


def test_task_envelope_defaults():
    envelope = make_task_envelope(
        task_kind="math", metric_name="accuracy"
    )
    assert envelope == {
        "schema": "agentlab-task/1",
        "task_kind": "math",
        "description": "",
        "metric": {"name": "accuracy", "direction": "maximize"},
        "time_budget_s": 300,
        "weights_gb": {},
        "kv_gb_per_seq": 0.5,
        "context_tokens": 4096,
        "min_memory_gb": None,
        "min_bandwidth_gbps": None,
        "target_class": None,
        "runtime_needs": [],
        "extra": {},
    }
    json.dumps(envelope)


def test_task_envelope_custom_values():
    envelope = make_task_envelope(
        task_kind="coding",
        description="solve it",
        metric_name="loss",
        metric_direction="minimize",
        time_budget_s=60,
        weights_gb={"7b": 4.0},
        kv_gb_per_seq=0.25,
        context_tokens=8192,
        min_memory_gb=16.0,
        min_bandwidth_gbps=10.0,
        target_class="nvidia-cuda",
        runtime_needs=["cuda"],
        extra={"seed": 1},
    )
    assert envelope["target_class"] == "nvidia-cuda"
    assert envelope["metric"] == {"name": "loss", "direction": "minimize"}
    assert envelope["weights_gb"] == {"7b": 4.0}
    assert envelope["runtime_needs"] == ["cuda"]
    assert envelope["extra"] == {"seed": 1}
    assert envelope["min_memory_gb"] == 16.0


def test_task_envelope_rejects_bad_metric_direction():
    with pytest.raises(ValueError):
        make_task_envelope(
            task_kind="math",
            metric_name="accuracy",
            metric_direction="sideways",
        )


# ---------------------------------------------------------------------------
# make_experiment_run
# ---------------------------------------------------------------------------


def test_experiment_run_builder():
    run = make_experiment_run(
        task_hash="abc123",
        lab_id="lab-1",
        metric_name="accuracy",
        metric_value=0.9,
        status="completed",
        passport_slug="m4pro-48gb",
        log_hash="def456",
        commit="cafe123",
        extra={"note": "ok"},
    )
    assert run["schema"] == "agentlab-run/1"
    assert run["task_hash"] == "abc123"
    assert run["lab_id"] == "lab-1"
    assert run["metric_name"] == "accuracy"
    assert run["metric_value"] == 0.9
    assert run["status"] == "completed"
    assert run["passport_slug"] == "m4pro-48gb"
    assert run["log_hash"] == "def456"
    assert run["commit"] == "cafe123"
    assert run["extra"] == {"note": "ok"}
    assert run["created_at"].endswith("Z")
    json.dumps(run)


def test_experiment_run_defaults_and_statuses():
    for status in ("completed", "crash", "timeout", "discard"):
        run = make_experiment_run(
            task_hash="t",
            lab_id="lab-1",
            metric_name="loss",
            metric_value=None,
            status=status,
        )
        assert run["status"] == status
        assert run["passport_slug"] is None
        assert run["log_hash"] is None
        assert run["commit"] is None
        assert run["extra"] == {}


def test_experiment_run_rejects_bad_status():
    with pytest.raises(ValueError):
        make_experiment_run(
            task_hash="t",
            lab_id="lab-1",
            metric_name="loss",
            metric_value=1.0,
            status="exploded",
        )


# ---------------------------------------------------------------------------
# make_export_manifest (export gate: target-class eval required)
# ---------------------------------------------------------------------------


def _export_kwargs(**over):
    base = {
        "master_hash": "abc123",
        "target_passport_slug": "apple-m4-pro-48gb",
        "target_class": "apple-silicon-unified",
        "format": "gguf",
        "quantization": "Q4_K_M",
        "dtype": "mixed",
        "source_lab_id": "lab:a",
        "eval_metric_name": "val_loss",
        "eval_metric_value": 1.23,
    }
    base.update(over)
    return base


def test_export_manifest_with_eval():
    manifest = make_export_manifest(**_export_kwargs())
    assert manifest["schema"] == "agentlab-export/1"
    assert manifest["eval_metric"] == {"name": "val_loss", "value": 1.23}
    json.dumps(manifest)


def test_export_manifest_zero_eval_value_is_allowed():
    # 0.0 is a real measurement, not a missing value.
    manifest = make_export_manifest(**_export_kwargs(eval_metric_value=0.0))
    assert manifest["eval_metric"] == {"name": "val_loss", "value": 0.0}


@pytest.mark.parametrize(
    "over",
    [
        {"eval_metric_name": None, "eval_metric_value": None},
        {"eval_metric_name": None},
        {"eval_metric_value": None},
        {"eval_metric_name": "val_loss", "eval_metric_value": None},
        {"eval_metric_name": None, "eval_metric_value": 1.23},
    ],
)
def test_export_manifest_without_eval_raises(over):
    # Export gate: both eval fields are required, not None.
    with pytest.raises(ValueError, match="eval"):
        make_export_manifest(**_export_kwargs(**over))


def test_export_manifest_missing_eval_kwarg_raises():
    kwargs = _export_kwargs()
    del kwargs["eval_metric_name"]
    del kwargs["eval_metric_value"]
    with pytest.raises(ValueError, match="eval"):
        make_export_manifest(**kwargs)
