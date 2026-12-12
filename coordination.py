"""Hardware-aware task coordination for the decentralised AgentLab design.

Two concerns live here:

* *Fitting* — decide whether a node described by a hardware *passport*
  (see ``scripts/hardware_probe.py``) can run a task described by a
  resource *envelope* (see ``artifacts.make_task_envelope``), and score
  how attractive that node is for the task.
* *Claiming* — a JSONL, append-only, hash-chained, signed ledger
  (``ClaimLedger``) recording which lab has leased which task hash.
  Records are content-addressed and signed so any node can verify the
  chain offline; nothing here relies on shared in-memory state.

Identity contract (``identity.py``, imported lazily so this module
works before/without that module being present)::

    canonical_json(obj) -> bytes
    LabIdentity.lab_id / .public_key_der() -> bytes / .sign_json(obj) -> hex
    verify_json(pub_der, obj, sig) -> bool

If ``identity`` cannot be imported, a local ``canonical_json`` with the
same shape (sorted keys, compact separators, UTF-8) is used for record
hashes, and signature checking in :meth:`ClaimLedger.verify_chain` is
skipped (hash-chain checks still run; this is documented behaviour).
``claim``/``release`` sign via the duck-typed identity object passed
in, so they work with any object honouring the contract above.

Signing payload: the signature covers the record *without* the
``signature`` field (i.e. including ``record_hash``), while
``record_hash`` covers the record without both ``signature`` and
``record_hash``. External verifiers can therefore do either
``verify_json(pub_der, record_without_signature, record["signature"])``
or recompute the hash from the record minus those two fields.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from pathlib import Path

# --- canonical JSON / verify_json: prefer identity module, fall back locally ---

try:  # pragma: no cover - exercised when identity.py is present
    from identity import canonical_json as _identity_canonical_json
except Exception:  # ImportError or a broken/partial identity module
    _identity_canonical_json = None

try:  # pragma: no cover - exercised when identity.py is present
    from identity import verify_json as _top_verify_json
except Exception:
    _top_verify_json = None


def _local_canonical_json(obj: object) -> bytes:
    """Canonical JSON identical in shape to identity/artifacts canonical form."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


#: Canonical JSON used for hashing. Identity's version when available.
canonical_json = _identity_canonical_json or _local_canonical_json


def _canonical_json_bytes(obj: object) -> bytes:
    """Canonical bytes, lazily preferring ``identity.canonical_json``.

    Lazy lookup means a module that appears (or is injected into
    ``sys.modules``) after this module was imported is still honoured.
    Falls back to the module-level ``canonical_json`` on any failure.
    """
    try:
        from identity import canonical_json as imported  # lazy by design
    except Exception:
        imported = None
    fn = imported or canonical_json
    result = fn(obj)
    if isinstance(result, (bytes, bytearray)):
        return bytes(result)
    return str(result).encode("utf-8")


def _lazy_verify_json():
    """Return ``identity.verify_json`` lazily, or None if unavailable.

    None means "signature verification unavailable — check hashes only"
    (see module docstring). Never raises.
    """
    try:
        from identity import verify_json  # lazy by design
    except Exception:
        return _top_verify_json
    return verify_json


__all__ = [
    "AlreadyClaimedError",
    "ClaimLedger",
    "canonical_json",
    "fits_envelope",
    "match_score",
    "needed_memory_gb",
]

_GENESIS_HASH = "0" * 64
_CLAIM_SCHEMA = "agentlab-claim/1"
_ACTIVATIONS_HEADROOM_GB = 2.0


class AlreadyClaimedError(Exception):
    """Raised when claiming a task that another lab actively leases."""


# --- envelope / passport fitting -------------------------------------------


def _safe_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def needed_memory_gb(envelope: dict) -> float:
    """Memory (GB) an envelope needs on a passport.

    ``needed = max(weights_gb.values(), default=0) + kv_gb_per_seq + 2.0``
    (2 GB activations/runtime headroom), raised to at least the
    envelope's explicit ``min_memory_gb`` when that is set.
    Missing/invalid pieces count as 0.
    """
    weights = (envelope or {}).get("weights_gb") or {}
    weight_values: list[float] = []
    if isinstance(weights, dict):
        candidates = list(weights.values())
    elif isinstance(weights, (list, tuple)):
        candidates = list(weights)
    elif isinstance(weights, (int, float)):
        candidates = [weights]
    else:
        candidates = []
    for cand in candidates:
        val = _safe_float(cand)
        if val is not None:
            weight_values.append(val)
    needed = (
        max(weight_values, default=0.0)
        + (_safe_float((envelope or {}).get("kv_gb_per_seq")) or 0.0)
        + _ACTIVATIONS_HEADROOM_GB
    )
    min_memory = _safe_float((envelope or {}).get("min_memory_gb"))
    if min_memory is not None:
        needed = max(needed, min_memory)
    return needed


def _parse_compute_capability(passport: dict) -> float | None:
    raw = (passport or {}).get("compute_capability")
    return _safe_float(raw)


def fits_envelope(passport: dict, envelope: dict) -> tuple[bool, list[str]]:
    """Return ``(fits, reasons)``; ``reasons`` is empty iff it fits.

    Rules (all human-readable failures are appended to ``reasons``):

    * Memory: ``needed`` as in :func:`needed_memory_gb` must not exceed
      the passport's ``memory_gb`` (checked only when both are known).
    * Bandwidth: if the envelope sets ``min_bandwidth_gbps`` and the
      passport sets ``bandwidth_gbps_spec``, spec must be >= the minimum.
    * Runtime (ANY-match): if ``runtime_needs`` is non-empty, at least
      one entry must be satisfied — ``cpu`` always; ``metal``/``apple``
      need class ``apple-silicon-unified``; ``cuda`` needs
      ``nvidia-cuda``; ``cuda-fp8`` needs ``nvidia-cuda`` *and* a
      parseable ``compute_capability`` >= 8.9 (missing/unparseable
      fails with its own reason); ``rocm`` needs ``amd-rocm``. An
      unknown need can never satisfy the requirement and yields an
      "unknown runtime need" reason when no other need matches.
    """
    passport = passport or {}
    envelope = envelope or {}
    reasons: list[str] = []

    needed = needed_memory_gb(envelope)
    memory_gb = _safe_float(passport.get("memory_gb"))
    if memory_gb is not None and memory_gb < needed:
        reasons.append(
            f"insufficient memory: need {needed:.2f} GB "
            f"(max weights + KV per seq + 2.0 GB headroom"
            + (
                f", min_memory_gb {float(envelope.get('min_memory_gb')):.2f} GB"
                if _safe_float(envelope.get("min_memory_gb")) is not None
                else ""
            )
            + f"), have {memory_gb:.2f} GB"
        )

    min_bw = _safe_float(envelope.get("min_bandwidth_gbps"))
    spec_bw = _safe_float(passport.get("bandwidth_gbps_spec"))
    if min_bw is not None and spec_bw is not None and spec_bw < min_bw:
        reasons.append(
            f"insufficient memory bandwidth: need >= {min_bw:.1f} GB/s, "
            f"have {spec_bw:.1f} GB/s"
        )

    needs_raw = envelope.get("runtime_needs") or []
    if isinstance(needs_raw, str):
        needs: list = [needs_raw]
    elif isinstance(needs_raw, (list, tuple)):
        needs = list(needs_raw)
    else:
        needs = [needs_raw]

    if needs:
        cls = str(passport.get("class") or "")
        satisfied = False
        runtime_reasons: list[str] = []
        for raw_need in needs:
            need = str(raw_need).strip().lower()
            if need == "cpu":
                satisfied = True
            elif need in ("metal", "apple"):
                if cls == "apple-silicon-unified":
                    satisfied = True
                else:
                    runtime_reasons.append(
                        f"runtime '{need}' requires class "
                        f"'apple-silicon-unified', passport class is "
                        f"'{cls or 'unknown'}'"
                    )
            elif need == "cuda":
                if cls == "nvidia-cuda":
                    satisfied = True
                else:
                    runtime_reasons.append(
                        f"runtime 'cuda' requires class 'nvidia-cuda', "
                        f"passport class is '{cls or 'unknown'}'"
                    )
            elif need == "cuda-fp8":
                if cls != "nvidia-cuda":
                    runtime_reasons.append(
                        f"runtime 'cuda-fp8' requires class 'nvidia-cuda', "
                        f"passport class is '{cls or 'unknown'}'"
                    )
                else:
                    cc = _parse_compute_capability(passport)
                    if cc is None:
                        runtime_reasons.append(
                            "runtime 'cuda-fp8' requires compute_capability "
                            ">= 8.9, but passport compute_capability is "
                            "missing or unparseable "
                            f"({passport.get('compute_capability')!r})"
                        )
                    elif cc < 8.9:
                        runtime_reasons.append(
                            f"runtime 'cuda-fp8' requires compute_capability "
                            f">= 8.9, passport compute_capability is {cc:g}"
                        )
                    else:
                        satisfied = True
            elif need == "rocm":
                if cls == "amd-rocm":
                    satisfied = True
                else:
                    runtime_reasons.append(
                        f"runtime 'rocm' requires class 'amd-rocm', "
                        f"passport class is '{cls or 'unknown'}'"
                    )
            elif need == "":
                runtime_reasons.append("empty runtime need in runtime_needs")
            else:
                runtime_reasons.append(f"unknown runtime need '{raw_need}'")
        if not satisfied:
            reasons.extend(
                runtime_reasons or ["runtime_needs not satisfied"]
            )

    return (not reasons, reasons)


def match_score(passport: dict, envelope: dict) -> float:
    """Score a passport for an envelope; higher is better. Deterministic.

    Returns ``0.0`` when the passport does not fit (:func:`fits_envelope`).
    Otherwise::

        score = bandwidth * (1 + headroom_ratio)
        bandwidth = passport["bandwidth_gbps_spec"] or 100.0 if unset
        headroom_ratio = clamp((memory_gb - needed) / needed, 0, 2)

    where ``needed`` is :func:`needed_memory_gb`. When ``memory_gb`` is
    unknown the headroom ratio is 0 (score is just the bandwidth term).
    The clamp caps the headroom bonus at +200% so a huge-memory,
    low-bandwidth node cannot outscore fast memory without bound.
    """
    fits, _reasons = fits_envelope(passport, envelope)
    if not fits:
        return 0.0
    needed = needed_memory_gb(envelope)
    memory_gb = _safe_float((passport or {}).get("memory_gb"))
    if memory_gb is not None and needed > 0:
        headroom_ratio = max(0.0, min(2.0, (memory_gb - needed) / needed))
    else:
        headroom_ratio = 0.0
    bw_raw = (passport or {}).get("bandwidth_gbps_spec")
    bw = _safe_float(bw_raw)
    bandwidth = bw if bw is not None else 100.0
    return float(bandwidth * (1.0 + headroom_ratio))


# --- ClaimLedger ------------------------------------------------------------


def _resolve_lab_id(identity: object) -> str:
    lab_id = getattr(identity, "lab_id", None)
    if callable(lab_id):
        lab_id = lab_id()
    if lab_id is None:
        raise TypeError(
            "identity must expose lab_id, sign_json(obj) and "
            "public_key_der() (see identity.py contract)"
        )
    return str(lab_id)


def _resolve_public_key_hex(identity: object) -> str:
    der = identity.public_key_der()  # type: ignore[attr-defined]
    if isinstance(der, (bytes, bytearray)):
        return bytes(der).hex()
    if isinstance(der, str):
        return der.strip().lower()
    return str(der)


def _resolve_signature(identity: object, payload: dict) -> str:
    sig = identity.sign_json(payload)  # type: ignore[attr-defined]
    if isinstance(sig, (bytes, bytearray)):
        # Contract says hex str; tolerate bytes holding ASCII hex.
        try:
            return bytes(sig).decode("ascii")
        except UnicodeDecodeError:
            return bytes(sig).hex()
    return str(sig)


class ClaimLedger:
    """Append-only JSONL hash-chained signed claim/release ledger.

    Records look like::

        {"schema": "agentlab-claim/1", "type": "claim"|"release",
         "task_hash": str, "lab_id": str, "issued_at": float,
         "lease_expires": float|None, "prev_hash": str,
         "record_hash": str, "signature": hex,
         "signer_public_key": hex-of-DER}

    ``record_hash`` is ``sha256(canonical_json(record minus signature
    and record_hash))``; ``prev_hash`` is the previous record's hash or
    the genesis hash ``"0"*64``. The signature covers the record minus
    ``signature`` (see module docstring).

    ``verify_fn`` is an optional override with the identity contract
    shape ``verify_fn(pub_der: bytes, obj: dict, signature_hex: str)
    -> bool`` (useful for fake identities in tests). When omitted,
    ``identity.verify_json`` is imported lazily inside
    :meth:`verify_chain`; if unavailable, signature checking is
    skipped and only hashes/links are checked.

    Thread/process safety is best-effort only: records are appended
    via a single ``open(path, "a+")`` write + flush (and fsync where
    supported), but there is no inter-process locking, so concurrent
    writers can race on ``prev_hash``. Treat the file as the source
    of truth to be reconciled by ``verify_chain``/callers, or guard
    it externally (e.g. one writer node) — see docs/DISTRIBUTED.md.
    """

    def __init__(self, path, verify_fn=None):
        self.path = Path(path)
        self._verify_fn = verify_fn

    # -- low-level file handling -------------------------------------------

    def _read_raw(self) -> tuple[list[dict], bool]:
        """Return (records, clean_parse). Missing file == empty, clean."""
        if not self.path.exists():
            return [], True
        records: list[dict] = []
        clean = True
        try:
            text = self.path.read_text(encoding="utf-8")
        except OSError:
            return [], False
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except (json.JSONDecodeError, ValueError):
                clean = False
                continue
            if not isinstance(obj, dict):
                clean = False
                continue
            records.append(obj)
        return records, clean

    def read_records(self) -> list[dict]:
        """All parseable records in file order (malformed lines skipped)."""
        records, _clean = self._read_raw()
        return records

    def _append_record(
        self,
        record_type: str,
        task_hash: str,
        identity: object,
        issued_at: float,
        lease_expires: float | None,
    ) -> dict:
        # Validate identity shape before touching the file.
        lab_id = _resolve_lab_id(identity)
        signer_hex = _resolve_public_key_hex(identity)
        if not callable(getattr(identity, "sign_json", None)):
            raise TypeError(
                "identity must expose lab_id, sign_json(obj) and "
                "public_key_der() (see identity.py contract)"
            )

        existing, _clean = self._read_raw()
        prev_hash = _GENESIS_HASH
        if existing:
            last_hash = existing[-1].get("record_hash")
            if isinstance(last_hash, str) and last_hash:
                prev_hash = last_hash

        base = {
            "schema": _CLAIM_SCHEMA,
            "type": record_type,
            "task_hash": str(task_hash),
            "lab_id": lab_id,
            "issued_at": float(issued_at),
            "lease_expires": (
                float(lease_expires) if lease_expires is not None else None
            ),
            "prev_hash": prev_hash,
            "signer_public_key": signer_hex,
        }
        record_hash = hashlib.sha256(_canonical_json_bytes(base)).hexdigest()
        signed_payload = {**base, "record_hash": record_hash}
        signature = _resolve_signature(identity, signed_payload)
        record = {**signed_payload, "signature": signature}

        self.path.parent.mkdir(parents=True, exist_ok=True)
        line_bytes = _canonical_json_bytes(record)
        line = line_bytes.decode("utf-8") + "\n"
        with open(self.path, "a+", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        return dict(record)

    # -- public API ---------------------------------------------------------

    def claim(
        self,
        task_hash: str,
        identity,
        lease_s: float = 600,
        now: float | None = None,
    ) -> dict:
        """Claim ``task_hash`` for ``identity``'s lab; return the record.

        Raises :class:`AlreadyClaimedError` if an *unexpired* claim by
        a *different* lab exists. Re-claiming by the owning lab is a
        renewal (a fresh record extending the lease). Expired or
        released claims never block.
        """
        issued_at = float(time.time() if now is None else now)
        lab_id = _resolve_lab_id(identity)
        active = self.active_claims(now=issued_at)
        existing = active.get(str(task_hash))
        if existing is not None and str(existing.get("lab_id")) != lab_id:
            raise AlreadyClaimedError(
                f"task {task_hash!r} already claimed by lab "
                f"{existing.get('lab_id')!r} until "
                f"{existing.get('lease_expires')!r}"
            )
        lease_expires = (
            issued_at + float(lease_s) if lease_s is not None else None
        )
        return self._append_record(
            "claim", str(task_hash), identity, issued_at, lease_expires
        )

    def release(
        self, task_hash: str, identity, now: float | None = None
    ) -> dict:
        """Append a signed release record for ``task_hash``; return it."""
        issued_at = float(time.time() if now is None else now)
        return self._append_record(
            "release", str(task_hash), identity, issued_at, None
        )

    def active_claims(self, now: float | None = None) -> dict[str, dict]:
        """Map task_hash -> latest claim record not released/expired.

        Records are replayed in file order: a claim sets the entry, a
        release clears it. A claim whose ``lease_expires`` is not None
        and is <= ``now`` is expired and excluded.
        """
        at = float(time.time() if now is None else now)
        active: dict[str, dict] = {}
        for rec in self.read_records():
            task_hash = rec.get("task_hash")
            if not isinstance(task_hash, str) or not task_hash:
                continue
            if rec.get("type") == "claim":
                active[task_hash] = rec
            elif rec.get("type") == "release":
                active.pop(task_hash, None)
        expired = [
            th
            for th, rec in active.items()
            if rec.get("lease_expires") is not None
            and _safe_float(rec.get("lease_expires")) is not None
            and float(rec["lease_expires"]) <= at  # type: ignore[arg-type]
        ]
        for th in expired:
            active.pop(th, None)
        return active

    def verify_chain(self) -> bool:
        """Verify hash chain, prev-links and (when available) signatures.

        Recomputes every ``record_hash``, checks each ``prev_hash``
        link and the schema, and — when a verifier is available (the
        optional ``verify_fn``, else lazily imported
        ``identity.verify_json``) — checks each signature. If no
        verifier is available, signature checks are skipped and only
        hashes/links are verified. Never raises; any malformation,
        unreadable file or failed check returns ``False``. An empty /
        missing ledger verifies as ``True``.
        """
        try:
            records, clean_parse = self._read_raw()
            if not clean_parse:
                return False
            verify_fn = self._verify_fn or _lazy_verify_json()
            prev_hash = _GENESIS_HASH
            for rec in records:
                if rec.get("schema") != _CLAIM_SCHEMA:
                    return False
                if rec.get("prev_hash") != prev_hash:
                    return False
                record_hash = rec.get("record_hash")
                if not isinstance(record_hash, str) or not record_hash:
                    return False
                hash_payload = {
                    k: v
                    for k, v in rec.items()
                    if k not in ("signature", "record_hash")
                }
                expected = hashlib.sha256(
                    _canonical_json_bytes(hash_payload)
                ).hexdigest()
                if not hmac.compare_digest(expected, record_hash):
                    return False
                if verify_fn is not None:
                    signer_hex = rec.get("signer_public_key")
                    signature = rec.get("signature")
                    if not isinstance(signer_hex, str) or not isinstance(
                        signature, str
                    ):
                        return False
                    try:
                        pub_der = bytes.fromhex(signer_hex)
                    except ValueError:
                        return False
                    signed_payload = {
                        k: v for k, v in rec.items() if k != "signature"
                    }
                    try:
                        ok = verify_fn(pub_der, signed_payload, signature)
                    except Exception:
                        return False
                    if not ok:
                        return False
                prev_hash = record_hash
            return True
        except Exception:
            return False
