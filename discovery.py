"""Announcement log: the git-syncable discovery/transport substrate.

An :class:`AnnouncementLog` is an append-only JSONL file of signed
records of the form::

    {"schema": "agentlab-announce/1", "topic": str, "kind": str,
     "artifact_hash": str, "lab_id": str, "ts": float,
     "prev_hash": str, "record_hash": str, "signature": hex,
     "signer_public_key": hex}

``record_hash`` is ``sha256(canonical_json(record_without_signature_
and_record_hash))`` -- i.e. the hash covers every field except
``signature`` and ``record_hash`` itself (``signer_public_key`` *is*
covered, so the key cannot be swapped without invalidating the hash).
The signature covers the record including ``record_hash`` (everything
except ``signature``), via ``identity.sign_json`` on the issuing lab
identity.  ``prev_hash`` chains records like a ledger: each record
points at the previous record's ``record_hash`` (the genesis record
points at ``"0" * 64``).

Syncing: :meth:`AnnouncementLog.sync_from` merges another log by
``record_hash`` (dedupe, ``ts`` order) and appends foreign records
as-is, so after a merge ``prev_hash`` refers to the *foreign* chain.
Chain verification is therefore per-record: validate each record's
``record_hash`` recomputation plus its signature
(:meth:`AnnouncementLog.verify_record`); ``prev_hash`` linkage is
advisory and only strictly meaningful for a single-writer log
(see :meth:`AnnouncementLog.verify_chain`).

Identity handling is lazy / duck-typed: publishing only needs an
identity object with ``lab_id``, ``public_key_der()`` and
``sign_json(obj)``.  Verification lazily imports
``identity.verify_json`` when available and falls back to a local
canonical-JSON definition plus direct Ed25519 (``cryptography``)
verification when the parallel ``identity`` module is absent.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from numbers import Real
from pathlib import Path
from typing import Any, Iterable

__all__ = [
    "AnnouncementLog",
    "common_topics",
    "verify_record",
    "canonical_json",
    "GENESIS_HASH",
]

SCHEMA = "agentlab-announce/1"
GENESIS_HASH = "0" * 64


def _local_canonical_json(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def canonical_json(obj: Any) -> bytes:
    """Canonical JSON encoding, preferring ``identity.canonical_json``."""
    try:
        from identity import canonical_json as _identity_canonical_json
    except Exception:
        return _local_canonical_json(obj)
    try:
        result = _identity_canonical_json(obj)
    except Exception:
        return _local_canonical_json(obj)
    if isinstance(result, bytes):
        return result
    if isinstance(result, str):
        return result.encode("utf-8")
    return _local_canonical_json(obj)


def _canonical(obj: Any) -> bytes:
    return canonical_json(obj)


def _compute_record_hash(record: dict) -> str:
    base = {k: v for k, v in record.items() if k not in ("signature", "record_hash")}
    return hashlib.sha256(_canonical(base)).hexdigest()


def _pub_hex(identity: Any) -> str:
    value = identity.public_key_der()
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    raise TypeError("identity.public_key_der() must return bytes or hex str")


def _der_bytes(value: Any) -> bytes:
    """Normalise a public-key value (DER bytes or hex str) to bytes."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return bytes.fromhex(text)
        except ValueError:
            return text.encode("utf-8")
    raise TypeError("public key must be bytes or a hex str")


def _lab_id_from_public_der(pub_der: Any) -> str:
    """``"lab:" + sha256(der)``, lazily via identity with local fallback."""
    der = _der_bytes(pub_der)
    try:
        from identity import lab_id_from_public_der as _identity_fn
    except Exception:
        _identity_fn = None
    if _identity_fn is not None:
        try:
            result = _identity_fn(der)
        except Exception:
            result = None
        if isinstance(result, str) and result:
            return result
    return "lab:" + hashlib.sha256(der).hexdigest()


def _sig_hex(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    raise TypeError("identity.sign_json() must return hex str or bytes")


def _verify_signature(pub_der: bytes, obj: Any, sig: Any) -> bool:
    """Verify ``sig`` (hex) over canonical_json(obj) for pub_der (DER)."""
    if isinstance(sig, str):
        sig_hex = sig
        try:
            sig_bytes = bytes.fromhex(sig)
        except ValueError:
            return False
    elif isinstance(sig, (bytes, bytearray)):
        sig_bytes = bytes(sig)
        sig_hex = sig_bytes.hex()
    else:
        return False
    try:
        from identity import verify_json
    except Exception:
        verify_json = None  # type: ignore[assignment]
    if verify_json is not None:
        try:
            return bool(verify_json(pub_der, obj, sig_hex))
        except Exception:
            return False
    # Fallback (identity module not merged yet): verify Ed25519 directly.
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PublicKey,
        )
        from cryptography.hazmat.primitives.serialization import load_der_public_key
    except Exception:
        return False
    payload = _canonical(obj)
    try:
        public_key = load_der_public_key(pub_der)
    except Exception:
        try:
            public_key = Ed25519PublicKey.from_public_bytes(pub_der)
        except Exception:
            return False
    try:
        public_key.verify(sig_bytes, payload)  # type: ignore[attr-defined]
    except Exception:
        return False
    return True


def verify_record(record: Any) -> bool:
    """True iff record_hash recomputes, the signature verifies, and the
    lab id derived from ``signer_public_key`` equals ``lab_id``."""
    if not isinstance(record, dict):
        return False
    try:
        sig = record.get("signature")
        pub_hex = record.get("signer_public_key")
        record_hash = record.get("record_hash")
        if not sig or not pub_hex or not record_hash:
            return False
        if _compute_record_hash(record) != record_hash:
            return False
        try:
            pub_der = bytes.fromhex(pub_hex) if isinstance(pub_hex, str) else bytes(pub_hex)
        except Exception:
            return False
        try:
            if _lab_id_from_public_der(pub_der) != record.get("lab_id"):
                return False
        except Exception:
            return False
        signed_obj = {k: v for k, v in record.items() if k != "signature"}
        return _verify_signature(pub_der, signed_obj, sig)
    except Exception:
        return False


def _hash_is_valid(record: Any) -> bool:
    """Cheap validity check used by sync: record_hash recomputation only."""
    if not isinstance(record, dict):
        return False
    record_hash = record.get("record_hash")
    if not record_hash or not isinstance(record_hash, str):
        return False
    try:
        return _compute_record_hash(record) == record_hash
    except Exception:
        return False


def _read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL log, skipping blank and malformed lines (sync-friendly)."""
    if not path.exists():
        return []
    records: list[dict] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            records.append(obj)
    return records


class AnnouncementLog:
    """Append-only signed announcement log backed by a JSONL file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    # -- writing -----------------------------------------------------

    def _append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")

    def publish(
        self,
        identity: Any,
        topic: str,
        kind: str,
        artifact_hash: str,
        ts: float | None = None,
    ) -> dict:
        """Create, sign and append an announcement; return the record."""
        for name, value in (
            ("topic", topic),
            ("kind", kind),
            ("artifact_hash", artifact_hash),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty str")
        lab_id = getattr(identity, "lab_id", None)
        if not isinstance(lab_id, str) or not lab_id:
            raise ValueError("identity must have a non-empty str lab_id")
        publisher_pub_hex = _pub_hex(identity)
        derived_lab = _lab_id_from_public_der(_der_bytes(publisher_pub_hex))
        if derived_lab != lab_id:
            raise ValueError(
                "identity lab_id does not match derived lab id from "
                f"public key: lab_id={lab_id!r} derived={derived_lab!r}"
            )
        existing = self.read_all()
        prev_hash = existing[-1].get("record_hash", GENESIS_HASH) if existing else GENESIS_HASH
        base = {
            "schema": SCHEMA,
            "topic": topic,
            "kind": kind,
            "artifact_hash": artifact_hash,
            "lab_id": lab_id,
            "ts": float(time.time()) if ts is None else float(ts),
            "prev_hash": prev_hash,
            "signer_public_key": publisher_pub_hex,
        }
        record_hash = hashlib.sha256(_canonical(base)).hexdigest()
        signed_obj = {**base, "record_hash": record_hash}
        signature = _sig_hex(identity.sign_json(signed_obj))
        record = {**signed_obj, "signature": signature}
        self._append(record)
        return dict(record)

    # -- reading -----------------------------------------------------

    def read_all(self) -> list[dict]:
        return _read_jsonl(self.path)

    def by_topic(self, topic: str) -> list[dict]:
        """Stored records for ``topic``.

        Returns stored records as-is: they are trustworthy because
        ``sync_from`` only imports fully verified records and local
        ``publish`` creates valid (binding-checked, signed) records.
        """
        return [r for r in self.read_all() if r.get("topic") == topic]

    def by_artifact(self, artifact_hash: str) -> list[dict]:
        """Stored records for ``artifact_hash`` (see :meth:`by_topic`)."""
        return [r for r in self.read_all() if r.get("artifact_hash") == artifact_hash]

    # -- verification ------------------------------------------------

    verify_record = staticmethod(verify_record)

    def verify_chain(self, records: list[dict] | None = None) -> bool:
        """Strict single-writer chain check: prev_hash linkage + per-record
        hash/signature verification.  After ``sync_from`` merges a foreign
        chain this typically returns False by design -- verify merged logs
        per-record with :meth:`verify_record` instead (see module docstring).
        """
        recs = self.read_all() if records is None else records
        prev_hash = GENESIS_HASH
        for record in recs:
            if record.get("prev_hash") != prev_hash:
                return False
            if not verify_record(record):
                return False
            prev_hash = record.get("record_hash", "")
        return True

    # -- sync --------------------------------------------------------

    @staticmethod
    def _records_from(other: Any) -> list[dict]:
        if hasattr(other, "read_all"):
            try:
                return list(other.read_all())
            except Exception:
                return []
        return _read_jsonl(Path(other))

    def sync_from(self, other_path: Any) -> int:
        """Append records from another log that are missing locally.

        Only records passing *full* verification are imported: schema,
        recomputed ``record_hash``, signature (``verify_json``), and
        derived-lab binding (``lab_id`` derived from
        ``signer_public_key``). Records are deduped by
        ``(record_hash, signature)``, appended in ``ts`` order as-is
        (their ``prev_hash`` still refers to the foreign chain --
        merged logs are verified per-record, not by a single
        prev_hash chain). Verification happens *before* dedupe
        insertion, so a forged record cannot poison the dedupe set
        and block a later legitimate record with the same hash.
        Returns the number of records added.
        """
        other_records = self._records_from(other_path)

        def _dedupe_key(rec: dict) -> tuple[Any, Any]:
            sig = rec.get("signature")
            sig_key = bytes(sig).hex() if isinstance(sig, (bytes, bytearray)) else sig
            return (rec.get("record_hash"), sig_key)

        seen: set[tuple[Any, Any]] = set()
        for local in self.read_all():
            if local.get("record_hash"):
                seen.add(_dedupe_key(local))
        candidates: list[dict] = []
        for record in other_records:
            if not isinstance(record, dict):
                continue
            # Verify BEFORE dedupe insertion (pre-poison fix).
            if record.get("schema") != SCHEMA:
                continue
            if not verify_record(record):
                continue
            key = _dedupe_key(record)
            if not key[0] or key in seen:
                continue
            seen.add(key)
            candidates.append(record)

        def _ts_key(rec: dict) -> tuple[float, str]:
            ts = rec.get("ts")
            ts_value = float(ts) if isinstance(ts, Real) and not isinstance(ts, bool) else 0.0
            return (ts_value, str(rec.get("record_hash", "")))

        candidates.sort(key=_ts_key)
        for record in candidates:
            self._append(dict(record))
        return len(candidates)


def common_topics(log: Any) -> dict[str, int]:
    """Count announcements per topic.

    ``log`` may be an :class:`AnnouncementLog`, a path to a JSONL log,
    or an iterable of record dicts.
    """
    if hasattr(log, "read_all"):
        records = list(log.read_all())
    elif isinstance(log, (str, Path)):
        records = _read_jsonl(Path(log))
    elif isinstance(log, Iterable):
        records = [r for r in log if isinstance(r, dict)]
    else:
        records = []
    counts: Counter[str] = Counter()
    for record in records:
        topic = record.get("topic")
        if isinstance(topic, str) and topic:
            counts[topic] += 1
    return dict(counts)
