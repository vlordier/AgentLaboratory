"""Signed contribution receipts and replication comparison.

* :func:`compare_runs` decides whether two experiment-run dicts (shape:
  ``{"schema": "agentlab-run/1", "task_hash", "lab_id", "metric_name",
  "metric_value", "status", "passport_slug", "log_hash", "commit", ...}``)
  agree on their metric within a relative tolerance.
* :class:`ReceiptLedger` is a hash-chained, signed, append-only JSONL
  ledger of receipts::

      {"schema": "agentlab-receipt/1",
       "type": "run_kept"|"run_discarded"|"replication_agree"|
               "replication_disagree"|"review"|"pin"|"penalty"|"clawback",
       "subject_lab_id": str, "artifact_hash": str,
       "task_hash": str|None, "metric_value": float|None,
       "lab_id": str, "ts": float, "prev_hash": str,
       "record_hash": str, "signature": hex, "signer_public_key": hex}

  ``lab_id`` is the issuer; ``subject_lab_id`` is the credited lab.
  ``record_hash`` is ``sha256(canonical_json(record_without_signature_
  and_record_hash))`` (covering ``signer_public_key``) and the signature
  (``identity.sign_json``) covers the record including ``record_hash``.
  ``prev_hash`` chains records (genesis: ``"0" * 64``).
* Reputation score for a lab (see :meth:`ReceiptLedger.reputation`)::

      score = replication_agree*2 + run_kept*1 + review*1
              - replication_disagree*1 - penalty*10 - clawback*2

  ``penalty`` receipts subtract 10 points each and ``clawback``
  receipts subtract 2 each (both are counted in the reputation dict).
  ``pin`` receipts are counted but carry no score weight, and
  ``run_discarded`` receipts are recorded but neither counted in the
  reputation dict nor weighted.

Identity handling mirrors :mod:`discovery`: lazy
``from identity import canonical_json, verify_json`` when available,
with a local canonical-JSON fallback and direct Ed25519 verification
if the parallel ``identity`` module is absent.  Publishing/issuing
only duck-types the identity object (``lab_id``, ``public_key_der()``,
``sign_json(obj)``).

Authenticity binding (docs/REVIEW.md #1/#4): a record only verifies
when the lab id derived from ``signer_public_key``
(``"lab:" + sha256(der)``, via ``identity.lab_id_from_public_der``
when available) equals the record ``lab_id`` (the issuer).  ``issue``
enforces that binding and rejects self-issuance (issuer derived lab
== ``subject_lab_id``).  :meth:`ReceiptLedger.reputation` counts
*only* records passing :func:`verify_record`; unverified/forged or
malformed lines never affect a score (``read_all`` stays raw).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from numbers import Real
from pathlib import Path
from typing import Any

__all__ = [
    "compare_runs",
    "ReceiptLedger",
    "verify_record",
    "canonical_json",
    "RECEIPT_TYPES",
    "GENESIS_HASH",
]

SCHEMA = "agentlab-receipt/1"
GENESIS_HASH = "0" * 64
RECEIPT_TYPES = {
    "run_kept",
    "run_discarded",
    "replication_agree",
    "replication_disagree",
    "review",
    "pin",
    "penalty",
    "clawback",
}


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
    """True iff record_hash recomputes, the signature verifies, and
    the lab id derived from ``signer_public_key`` equals ``lab_id``."""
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
            pub_der = _der_bytes(pub_hex)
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


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        result = float(value)
    except Exception:
        return None
    return result if math.isfinite(result) else None


def _tolerance(value: Any) -> float:
    numeric = _numeric(value)
    if numeric is None:
        return 0.0
    return max(0.0, numeric)


def compare_runs(run_a: dict, run_b: dict, tolerance: float = 0.0) -> dict:
    """Compare two experiment runs' metrics.

    Returns ``{"verdict": "agree"|"disagree"|"incomparable",
    "metric_a": float|None, "metric_b": float|None,
    "abs_diff": float|None, "reason": str}``.

    Incomparable when either ``metric_value`` is missing/non-numeric
    (bools and non-finite floats count as non-numeric), the
    ``metric_name`` values differ, or the ``task_hash`` values differ.
    Otherwise the runs agree iff
    ``abs(metric_a - metric_b) <= tolerance * max(1.0, abs(metric_a))``
    (``tolerance`` is relative to ``metric_a``, floored at 1.0).
    """
    if not isinstance(run_a, dict) or not isinstance(run_b, dict):
        return {
            "verdict": "incomparable",
            "metric_a": None,
            "metric_b": None,
            "abs_diff": None,
            "reason": "run is not a dict",
        }
    metric_a = _numeric(run_a.get("metric_value"))
    metric_b = _numeric(run_b.get("metric_value"))
    if metric_a is None or metric_b is None:
        return {
            "verdict": "incomparable",
            "metric_a": metric_a,
            "metric_b": metric_b,
            "abs_diff": None,
            "reason": "missing or non-numeric metric_value",
        }
    if run_a.get("metric_name") != run_b.get("metric_name"):
        return {
            "verdict": "incomparable",
            "metric_a": metric_a,
            "metric_b": metric_b,
            "abs_diff": None,
            "reason": "metric_name mismatch",
        }
    if run_a.get("task_hash") != run_b.get("task_hash"):
        return {
            "verdict": "incomparable",
            "metric_a": metric_a,
            "metric_b": metric_b,
            "abs_diff": None,
            "reason": "task_hash mismatch",
        }
    abs_diff = abs(metric_a - metric_b)
    threshold = _tolerance(tolerance) * max(1.0, abs(metric_a))
    if abs_diff <= threshold:
        return {
            "verdict": "agree",
            "metric_a": metric_a,
            "metric_b": metric_b,
            "abs_diff": abs_diff,
            "reason": "within tolerance",
        }
    return {
        "verdict": "disagree",
        "metric_a": metric_a,
        "metric_b": metric_b,
        "abs_diff": abs_diff,
        "reason": "exceeds tolerance",
    }


class ReceiptLedger:
    """Hash-chained signed JSONL ledger of reputation receipts."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    # -- writing -----------------------------------------------------

    def _append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")

    def issue(
        self,
        identity: Any,
        type: str,
        subject_lab_id: str,
        artifact_hash: str,
        task_hash: str | None = None,
        metric_value: float | None = None,
        ts: float | None = None,
    ) -> dict:
        """Create, sign and append a receipt; return the record.

        Raises ``ValueError`` if the identity's ``lab_id`` does not
        match the lab derived from its public key, or on self-issuance
        (issuer derived lab == ``subject_lab_id``).
        """
        if type not in RECEIPT_TYPES:
            raise ValueError(
                f"invalid receipt type {type!r}; must be one of {sorted(RECEIPT_TYPES)}"
            )
        if not isinstance(subject_lab_id, str) or not subject_lab_id:
            raise ValueError("subject_lab_id must be a non-empty str")
        if not isinstance(artifact_hash, str) or not artifact_hash:
            raise ValueError("artifact_hash must be a non-empty str")
        if task_hash is not None and not isinstance(task_hash, str):
            raise ValueError("task_hash must be a str or None")
        metric: float | None = None
        if metric_value is not None:
            metric = _numeric(metric_value)
            if metric is None:
                raise ValueError("metric_value must be a finite number or None")
        lab_id = getattr(identity, "lab_id", None)
        if not isinstance(lab_id, str) or not lab_id:
            raise ValueError("identity must have a non-empty str lab_id")
        signer_pub_hex = _pub_hex(identity)
        derived_lab = _lab_id_from_public_der(_der_bytes(signer_pub_hex))
        if derived_lab != lab_id:
            raise ValueError(
                "identity lab_id does not match derived lab id from "
                f"public key: lab_id={lab_id!r} derived={derived_lab!r}"
            )
        if derived_lab == subject_lab_id:
            raise ValueError(
                "self-issuance rejected: issuer lab cannot issue a "
                f"receipt for itself (subject_lab_id={subject_lab_id!r})"
            )
        existing = self.read_all()
        prev_hash = existing[-1].get("record_hash", GENESIS_HASH) if existing else GENESIS_HASH
        base = {
            "schema": SCHEMA,
            "type": type,
            "subject_lab_id": subject_lab_id,
            "artifact_hash": artifact_hash,
            "task_hash": task_hash,
            "metric_value": metric,
            "lab_id": lab_id,
            "ts": float(time.time()) if ts is None else float(ts),
            "prev_hash": prev_hash,
            "signer_public_key": signer_pub_hex,
        }
        record_hash = hashlib.sha256(_canonical(base)).hexdigest()
        signed_obj = {**base, "record_hash": record_hash}
        signature = _sig_hex(identity.sign_json(signed_obj))
        record = {**signed_obj, "signature": signature}
        self._append(record)
        return dict(record)

    def issue_for_comparison(
        self,
        identity: Any,
        run_a: dict,
        run_b: dict,
        tolerance: float = 0.0,
        artifact_hash: str | None = None,
    ) -> dict | None:
        """Issue a replication receipt for comparing ``run_a``/``run_b``.

        Agree -> a ``replication_agree`` receipt crediting ``run_b``'s lab
        (the replicator); disagree -> a ``replication_disagree`` receipt
        naming ``run_b``'s lab (a record of the dispute); incomparable ->
        ``None`` (no receipt).  ``artifact_hash`` defaults to
        ``run_b``'s ``log_hash`` (then its ``artifact_hash``/``task_hash``,
        then ``run_a``'s, then ``"unknown"``).  The receipt's
        ``task_hash``/``metric_value`` come from ``run_b``.

        Malformed run dicts -- not dicts, or missing a non-empty str
        ``lab_id`` or metric fields (``metric_name`` / a finite numeric
        ``metric_value``) on either run -- return ``None`` (no receipt).

        The issuer must not be ``run_b``'s lab: the credited replicator
        cannot issue its own receipt, so an issuer whose derived lab id
        equals ``run_b["lab_id"]`` raises ``ValueError``.  The issuer
        *may* be ``run_a``'s lab (countersigning the original run is
        allowed) provided it differs from ``run_b``'s lab.
        """
        for run in (run_a, run_b):
            if not isinstance(run, dict):
                return None
            run_lab = run.get("lab_id")
            if not isinstance(run_lab, str) or not run_lab:
                return None
            if not isinstance(run.get("metric_name"), str) or not run.get(
                "metric_name"
            ):
                return None
            if _numeric(run.get("metric_value")) is None:
                return None
        try:
            issuer_derived_lab = _lab_id_from_public_der(
                _der_bytes(_pub_hex(identity))
            )
        except Exception:
            issuer_derived_lab = getattr(identity, "lab_id", None)
        if (
            isinstance(issuer_derived_lab, str)
            and issuer_derived_lab == run_b.get("lab_id")
        ):
            raise ValueError(
                "issuer cannot issue a replication receipt for its own "
                f"lab (run_b lab_id={run_b.get('lab_id')!r}): the credited "
                "replicator cannot issue its own receipt"
            )
        comparison = compare_runs(run_a, run_b, tolerance=tolerance)
        verdict = comparison["verdict"]
        if verdict == "incomparable":
            return None
        receipt_type = (
            "replication_agree" if verdict == "agree" else "replication_disagree"
        )
        subject_lab_id = run_b.get("lab_id")
        resolved_artifact = (
            artifact_hash
            or (run_b.get("log_hash") if isinstance(run_b, dict) else None)
            or (run_b.get("artifact_hash") if isinstance(run_b, dict) else None)
            or (run_b.get("task_hash") if isinstance(run_b, dict) else None)
            or (run_a.get("log_hash") if isinstance(run_a, dict) else None)
            or (run_a.get("artifact_hash") if isinstance(run_a, dict) else None)
            or (run_a.get("task_hash") if isinstance(run_a, dict) else None)
            or "unknown"
        )
        task_hash = None
        if isinstance(run_b, dict) and isinstance(run_b.get("task_hash"), str):
            task_hash = run_b["task_hash"]
        elif isinstance(run_a, dict) and isinstance(run_a.get("task_hash"), str):
            task_hash = run_a["task_hash"]
        return self.issue(
            identity,
            receipt_type,
            subject_lab_id=subject_lab_id,
            artifact_hash=str(resolved_artifact),
            task_hash=task_hash,
            metric_value=comparison["metric_b"],
        )

    # -- reading -----------------------------------------------------

    def read_all(self) -> list[dict]:
        if not self.path.exists():
            return []
        records: list[dict] = []
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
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

    # -- verification ------------------------------------------------

    verify_record = staticmethod(verify_record)

    def verify_chain(self, records: list[dict] | None = None) -> bool:
        """True iff every record's hash, prev_hash link, schema and
        signature check out (an empty/missing ledger verifies True).
        Malformed JSON lines fail verification (unlike lenient
        :meth:`read_all`, which skips them).
        """
        if records is not None:
            recs = list(records)
        else:
            if not self.path.exists():
                return True
            try:
                lines = self.path.read_text(encoding="utf-8").splitlines()
            except OSError:
                return False
            recs = []
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    return False
                if not isinstance(obj, dict):
                    return False
                recs.append(obj)
        prev_hash = GENESIS_HASH
        for record in recs:
            if record.get("schema") != SCHEMA:
                return False
            if record.get("prev_hash") != prev_hash:
                return False
            if not verify_record(record):
                return False
            prev_hash = record.get("record_hash", "")
        return True

    # -- reputation --------------------------------------------------

    def reputation(self, lab_id: str) -> dict:
        """Receipt counts and score credited to ``lab_id`` (as subject).

        Score formula::

            score = replication_agree*2 + run_kept*1 + review*1
                    - replication_disagree*1 - penalty*10 - clawback*2

        (``penalty`` subtracts 10 per receipt and ``clawback``
        subtracts 2 per receipt; both are counted in the returned
        dict. ``pin`` counts with weight 0; ``run_discarded`` is
        recorded in the ledger but is not part of this dict or the
        score.)

        Only records passing :func:`verify_record` (hash + signature +
        derived-lab binding) are counted; forged/unverified records
        do not affect the score, and malformed lines are skipped
        (``read_all`` itself stays raw/lenient).
        """
        counts = {
            "run_kept": 0,
            "replication_agree": 0,
            "replication_disagree": 0,
            "review": 0,
            "pin": 0,
            "penalty": 0,
            "clawback": 0,
        }
        for record in self.read_all():
            if not verify_record(record):
                continue
            if record.get("subject_lab_id") != lab_id:
                continue
            receipt_type = record.get("type")
            if receipt_type in counts:
                counts[receipt_type] += 1
        score = (
            counts["replication_agree"] * 2
            + counts["run_kept"] * 1
            + counts["review"] * 1
            - counts["replication_disagree"] * 1
            - counts["penalty"] * 10
            - counts["clawback"] * 2
        )
        return {**counts, "score": float(score)}
