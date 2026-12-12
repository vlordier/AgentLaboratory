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
hashes, and signature checking in :meth:`ClaimLedger.verify_chain` /
:meth:`ClaimLedger.active_claims` is skipped (fail-open for signatures
only: hash and derived-lab binding checks still run; this is
documented behaviour).  When ``identity`` *is* importable, signature
verification via lazy ``identity.verify_json`` is always attempted.
Every verified record must also satisfy the lab binding
``lab_id == "lab:" + sha256(signer_public_key_der)`` (preferring
``identity.lab_id_from_public_der`` when available, with an identical
local fallback).  ``claim``/``release`` sign via the duck-typed
identity object passed in, so they work with any object honouring the
contract above.

``claim``/``release`` read-modify-append under an exclusive advisory
file lock (``<path>.lock`` via ``fcntl.flock`` where available).

Signing payload: the signature covers the record *without* the
``signature`` field (i.e. including ``record_hash``), while
``record_hash`` covers the record without both ``signature`` and
``record_hash``. External verifiers can therefore do either
``verify_json(pub_der, record_without_signature, record["signature"])``
or recompute the hash from the record minus those two fields.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import math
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


def _finite_positive(value: object) -> float | None:
    """Finite positive float for ``value``, else ``None`` (bools excluded)."""
    if isinstance(value, bool):
        return None
    val = _safe_float(value)
    if val is None or not math.isfinite(val) or val <= 0:
        return None
    return val


def _envelope_extra(envelope: dict) -> dict:
    extra = (envelope or {}).get("extra")
    return extra if isinstance(extra, dict) else {}


def _envelope_concurrency(envelope: dict) -> float:
    """Concurrency from ``envelope["extra"]["concurrency"]`` (default 1)."""
    val = _safe_float(_envelope_extra(envelope).get("concurrency", 1))
    if val is None or not math.isfinite(val) or val <= 0:
        return 1.0
    return val


def needed_memory_gb(envelope: dict) -> float:
    """Memory (GB) an envelope needs on a passport.

    ``needed = max(weights_gb.values(), default=0)
    + kv_gb_per_seq * concurrency + 2.0``
    (2 GB activations/runtime headroom; ``concurrency`` is
    ``extra["concurrency"]``, default 1), raised to at least the
    envelope's explicit ``min_memory_gb`` when that is set.
    Missing/invalid pieces count as 0 (concurrency falls back to 1).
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
        * _envelope_concurrency(envelope or {})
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
    * Benchmark: if ``extra["require_benchmark"]`` is truthy, the
      passport must carry a finite positive measured ``benchmark_tok_s``;
      a spec-only (unverified) passport fails with a
      "no measured benchmark" reason.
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
            f"(max weights + KV per seq x concurrency + 2.0 GB headroom"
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

    if _envelope_extra(envelope).get("require_benchmark"):
        if _finite_positive(passport.get("benchmark_tok_s")) is None:
            reasons.append(
                "no measured benchmark: envelope requires a finite "
                "positive benchmark_tok_s on the passport but none is "
                f"present (benchmark_tok_s={passport.get('benchmark_tok_s')!r})"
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


def match_score(
    passport: dict,
    envelope: dict,
    price_credits: float | None = None,
    target_class: str | None = None,
) -> float:
    """Score a passport for an envelope; higher is better. Deterministic.

    Returns ``0.0`` when the passport does not fit (:func:`fits_envelope`).
    Otherwise::

        score = bandwidth * (1 + headroom_ratio)
        headroom_ratio = clamp((memory_gb - needed) / needed, 0, 2)

    where ``needed`` is :func:`needed_memory_gb`. When ``memory_gb`` is
    unknown the headroom ratio is 0 (score is just the bandwidth term).
    The clamp caps the headroom bonus at +200% so a huge-memory,
    low-bandwidth node cannot outscore fast memory without bound.

    Bandwidth term: a measured ``benchmark_tok_s`` (finite positive) is
    trusted at face value; an unverified spec figure is discounted —
    ``(bandwidth_gbps_spec or 100.0) * 0.5`` — so a passport claiming a
    huge spec bandwidth without a measurement cannot outscore measured
    hardware at the same nominal bandwidth.

    Optional adjustments (applied after the base score, in this order):

    * ``price_credits``: when given (finite positive), the score is
      divided by ``1 + max(0, price_credits)`` — price matters, so a
      cheap node is preferred at equal speed.
    * ``target_class`` (falling back to ``envelope["target_class"]``
      when the argument is not given): when the passport's ``class``
      equals it, the score gets a x1.5 affinity bonus.
    """
    fits, _reasons = fits_envelope(passport, envelope)
    if not fits:
        return 0.0
    passport = passport or {}
    envelope = envelope or {}
    needed = needed_memory_gb(envelope)
    memory_gb = _safe_float(passport.get("memory_gb"))
    if memory_gb is not None and needed > 0:
        headroom_ratio = max(0.0, min(2.0, (memory_gb - needed) / needed))
    else:
        headroom_ratio = 0.0
    benchmark = _finite_positive(passport.get("benchmark_tok_s"))
    if benchmark is not None:
        bandwidth = benchmark
    else:
        spec = _finite_positive(passport.get("bandwidth_gbps_spec"))
        bandwidth = (spec if spec is not None else 100.0) * 0.5
    score = float(bandwidth * (1.0 + headroom_ratio))

    price = _safe_float(price_credits)
    if price is not None and price > 0:
        if math.isfinite(price):
            score /= 1.0 + max(0.0, price)
        else:
            score = 0.0

    effective_target = (
        target_class if target_class is not None else envelope.get("target_class")
    )
    if effective_target and str(passport.get("class") or "") == str(effective_target):
        score *= 1.5
    return float(score)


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


def _der_bytes(value: object) -> bytes:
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


def _lab_id_from_public_der(pub_der: object) -> str:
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


def _derived_lab_from_identity(identity: object) -> str:
    """Derived lab id for an identity object (from its public key).

    Falls back to the identity's declared ``lab_id`` only when no
    usable public key is exposed.
    """
    try:
        der = _der_bytes(identity.public_key_der())  # type: ignore[attr-defined]
    except Exception:
        return _resolve_lab_id(identity)
    return _lab_id_from_public_der(der)


class ClaimLedger:
    """Append-only JSONL hash-chained signed claim/release ledger.

    Records look like::

        {"schema": "agentlab-claim/1", "type": "claim"|"release",
         "task_hash": str, "lab_id": str, "issued_at": float,
         "lease_expires": float|None, "prev_hash": str,
         "record_hash": str, "signature": hex,
         "signer_public_key": hex-of-DER,
         "deposit_credits": float (claim records only, default 0.0)}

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

    Thread/process safety: ``claim``/``release`` perform their
    read-modify-append under an exclusive advisory lock on
    ``<path>.lock`` (``fcntl.flock`` where available; a no-op
    ``contextlib.nullcontext`` fallback on non-Unix). Records are
    appended via a single ``open(path, "a+")`` write + flush (+ fsync
    where supported). ``active_claims`` replay only honours records
    that verify (hash + signature when a verifier is available +
    derived-lab binding); invalid records are skipped, as are
    releases by a non-owner, and claims that would steal a still-live
    lease from another lab.
    """

    def __init__(self, path, verify_fn=None):
        self.path = Path(path)
        self._verify_fn = verify_fn

    @contextlib.contextmanager
    def _locked(self):
        """Exclusive advisory lock on ``<path>.lock`` (fcntl.flock).

        Falls back to a no-op ``contextlib.nullcontext`` when ``fcntl``
        is unavailable (non-Unix / ImportError).
        """
        lock_path = Path(str(self.path) + ".lock")
        try:
            import fcntl
        except Exception:
            with contextlib.nullcontext():
                yield
            return
        if not hasattr(fcntl, "flock"):
            with contextlib.nullcontext():
                yield
            return
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(lock_path, "a+")
        try:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            except OSError:
                pass  # locking best-effort; proceed unlocked
            try:
                yield
            finally:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass
        finally:
            fh.close()

    def _resolved_verify_fn(self):
        return self._verify_fn or _lazy_verify_json()

    def _record_is_verified(self, rec: dict, verify_fn=None) -> bool:
        """Hash + derived-lab binding (+ signature when a verifier exists).

        Fail-open for signatures only when *no* verifier is available
        (neither a ``verify_fn`` override nor lazy
        ``identity.verify_json``): hash and binding checks still run.
        """
        try:
            if not isinstance(rec, dict):
                return False
            if rec.get("schema") != _CLAIM_SCHEMA:
                return False
            record_hash = rec.get("record_hash")
            if not isinstance(record_hash, str) or not record_hash:
                return False
            hash_payload = {
                k: v for k, v in rec.items()
                if k not in ("signature", "record_hash")
            }
            expected = hashlib.sha256(
                _canonical_json_bytes(hash_payload)
            ).hexdigest()
            if not hmac.compare_digest(expected, record_hash):
                return False
            signer_hex = rec.get("signer_public_key")
            if signer_hex is None:
                return False
            if isinstance(signer_hex, str):
                try:
                    pub_der = bytes.fromhex(signer_hex)
                except ValueError:
                    return False
            elif isinstance(signer_hex, (bytes, bytearray)):
                pub_der = bytes(signer_hex)
            else:
                return False
            if _lab_id_from_public_der(pub_der) != rec.get("lab_id"):
                return False
            fn = verify_fn if verify_fn is not None else self._resolved_verify_fn()
            # Caller may pass verify_fn=None meaning "resolve"; use a
            # sentinel via _resolved_verify_fn above. When fn is still
            # None, signature checking is skipped (documented fail-open).
            if fn is not None:
                signature = rec.get("signature")
                if not isinstance(signature, str) or not signature:
                    return False
                signed_payload = {
                    k: v for k, v in rec.items() if k != "signature"
                }
                try:
                    ok = fn(pub_der, signed_payload, signature)
                except Exception:
                    return False
                if not ok:
                    return False
            return True
        except Exception:
            return False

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
        deposit_credits: float | None = None,
    ) -> dict:
        """Append under the file lock (see :meth:`_locked`)."""
        with self._locked():
            return self._append_record_locked(
                record_type,
                task_hash,
                identity,
                issued_at,
                lease_expires,
                deposit_credits=deposit_credits,
            )

    def _append_record_locked(
        self,
        record_type: str,
        task_hash: str,
        identity: object,
        issued_at: float,
        lease_expires: float | None,
        deposit_credits: float | None = None,
    ) -> dict:
        # Validate identity shape before touching the file.
        lab_id = _resolve_lab_id(identity)
        signer_hex = _resolve_public_key_hex(identity)
        if not callable(getattr(identity, "sign_json", None)):
            raise TypeError(
                "identity must expose lab_id, sign_json(obj) and "
                "public_key_der() (see identity.py contract)"
            )
        derived_lab = _lab_id_from_public_der(_der_bytes(signer_hex))
        if derived_lab != lab_id:
            raise ValueError(
                "identity lab_id does not match derived lab id from "
                f"public key: lab_id={lab_id!r} derived={derived_lab!r}"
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
        if deposit_credits is not None:
            base["deposit_credits"] = float(deposit_credits)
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

    def _renewal_count(self, task_hash: str, derived_lab: str) -> int:
        """Claims by ``derived_lab`` for ``task_hash`` since its last release.

        Replays *verified* records (hash + derived-lab binding +
        signature when a verifier is available) in file order: a
        verified claim by this lab increments the count, a verified
        release by this lab resets it to 0. Unverified records and
        records for other tasks/labs are ignored.
        """
        verify_fn = self._resolved_verify_fn()
        count = 0
        for rec in self.read_records():
            if str(rec.get("task_hash")) != str(task_hash):
                continue
            if str(rec.get("lab_id")) != str(derived_lab):
                continue
            if not self._record_is_verified(rec, verify_fn=verify_fn):
                continue
            if rec.get("type") == "claim":
                count += 1
            elif rec.get("type") == "release":
                count = 0
        return count

    def claim(
        self,
        task_hash: str,
        identity,
        lease_s: float = 600,
        now: float | None = None,
        deposit_credits: float = 0.0,
    ) -> dict:
        """Claim ``task_hash`` for ``identity``'s lab; return the record.

        Raises :class:`AlreadyClaimedError` if an *unexpired* claim by
        a *different* lab exists. Re-claiming by the owning lab is a
        renewal (a fresh record extending the lease). Expired or
        released claims never block another lab.

        ``lease_s`` must be finite with ``0 < lease_s <= 7*86400``;
        ``lease_s=None`` (the legacy never-expiring lease) now raises
        ``ValueError``, as does any other out-of-bounds value.

        ``deposit_credits`` (default 0.0) must be finite and >= 0;
        it is recorded verbatim in the claim record as
        ``"deposit_credits"`` (signed, under the record hash).

        Renewal cap: renewals are counted by replaying verified
        records — the number of prior claim records by this lab
        (derived from its public key) for this task since its last
        release. A new claim that would be the 4th in that run
        (i.e. >= 3 prior claims) raises
        ``ValueError("renewal cap reached")`` and appends nothing;
        releasing the task resets the count.

        The read-modify-append runs under the ledger file lock.
        """
        if lease_s is None:
            raise ValueError(
                "lease_s must be a finite number (got None); "
                "never-expiring leases are no longer allowed"
            )
        if isinstance(lease_s, bool):
            raise ValueError("lease_s must be a finite number")
        try:
            lease_val = float(lease_s)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("lease_s must be a finite number") from exc
        if (
            not math.isfinite(lease_val)
            or lease_val <= 0
            or lease_val > 7 * 86400
        ):
            raise ValueError(
                "lease_s must be finite and 0 < lease_s <= 604800, "
                f"got {lease_s!r}"
            )
        if isinstance(deposit_credits, bool):
            raise ValueError("deposit_credits must be a finite number >= 0")
        try:
            deposit_val = float(deposit_credits)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "deposit_credits must be a finite number >= 0"
            ) from exc
        if not math.isfinite(deposit_val) or deposit_val < 0:
            raise ValueError(
                f"deposit_credits must be finite and >= 0, got {deposit_credits!r}"
            )
        issued_at = float(time.time() if now is None else now)
        lab_id = _resolve_lab_id(identity)
        derived_lab = _derived_lab_from_identity(identity)
        with self._locked():
            active = self.active_claims(now=issued_at)
            existing = active.get(str(task_hash))
            if existing is not None and str(existing.get("lab_id")) != lab_id:
                raise AlreadyClaimedError(
                    f"task {task_hash!r} already claimed by lab "
                    f"{existing.get('lab_id')!r} until "
                    f"{existing.get('lease_expires')!r}"
                )
            if self._renewal_count(str(task_hash), derived_lab) >= 3:
                raise ValueError("renewal cap reached")
            lease_expires = (
                issued_at + lease_val if lease_val is not None else None
            )
            return self._append_record_locked(
                "claim",
                str(task_hash),
                identity,
                issued_at,
                lease_expires,
                deposit_credits=deposit_val,
            )

    def release(
        self, task_hash: str, identity, now: float | None = None
    ) -> dict:
        """Append a signed release record for ``task_hash``; return it.

        Only the active claim owner may release: the releaser's lab id
        derived from its public key must equal the (verified) active
        claim's ``lab_id``. Otherwise ``PermissionError`` is raised
        and nothing is appended. The check + append run under the
        ledger file lock.
        """
        issued_at = float(time.time() if now is None else now)
        task_key = str(task_hash)
        with self._locked():
            active = self.active_claims(now=issued_at)
            existing = active.get(task_key)
            derived_lab = _derived_lab_from_identity(identity)
            if existing is None or str(existing.get("lab_id")) != derived_lab:
                raise PermissionError(
                    f"lab {derived_lab!r} is not the active claim owner "
                    f"for task {task_hash!r}"
                )
            return self._append_record_locked(
                "release", task_key, identity, issued_at, None
            )

    def active_claims(self, now: float | None = None) -> dict[str, dict]:
        """Map task_hash -> latest claim record not released/expired.

        Records are replayed in file order, but only *verified*
        records count (hash recomputation + derived-lab binding +
        signature via ``verify_fn``/lazy ``identity.verify_json`` when
        a verifier is available; signature checking is the only
        fail-open case when no verifier is importable — see
        :meth:`_record_is_verified`). Invalid records are skipped
        silently. A verified claim sets the entry unless another lab
        still holds a live (unexpired at the claim's ``issued_at``)
        lease for the task; a verified release clears the entry only
        when the releaser is the active claim owner. A claim whose
        ``lease_expires`` is not None and is <= ``now`` is expired and
        excluded from the result.
        """
        at = float(time.time() if now is None else now)
        verify_fn = self._resolved_verify_fn()
        active: dict[str, dict] = {}
        for rec in self.read_records():
            task_hash = rec.get("task_hash")
            if not isinstance(task_hash, str) or not task_hash:
                continue
            if not self._record_is_verified(rec, verify_fn=verify_fn):
                continue
            if rec.get("type") == "claim":
                current = active.get(task_hash)
                if current is not None and str(current.get("lab_id")) != str(
                    rec.get("lab_id")
                ):
                    cur_exp = _safe_float(current.get("lease_expires"))
                    issued = _safe_float(rec.get("issued_at"))
                    # Live lease held by another lab at issuance: the
                    # later claim cannot steal it in replay.
                    if cur_exp is None or (
                        issued is not None and cur_exp > issued
                    ):
                        continue
                active[task_hash] = rec
            elif rec.get("type") == "release":
                current = active.get(task_hash)
                if current is not None and str(
                    current.get("lab_id")
                ) == str(rec.get("lab_id")):
                    active.pop(task_hash, None)
                # Non-owner releases are ignored in replay.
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
        """Verify hash chain, prev-links, lab binding and signatures.

        Recomputes every ``record_hash``, checks each ``prev_hash``
        link and the schema, checks the derived-lab binding
        (``lab_id`` must equal the id derived from
        ``signer_public_key``) for every record, and — when a verifier
        is available (the optional ``verify_fn``, else lazily imported
        ``identity.verify_json``) — checks each signature. If no
        verifier is available, signature checks are skipped
        (fail-open for signatures only) and hashes/links/binding are
        verified. Never raises; any malformation, unreadable file or
        failed check returns ``False``. An empty / missing ledger
        verifies as ``True``.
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
                # Derived-lab binding (always checked, verifier or not).
                signer_hex = rec.get("signer_public_key")
                if isinstance(signer_hex, str):
                    try:
                        pub_der = bytes.fromhex(signer_hex)
                    except ValueError:
                        return False
                elif isinstance(signer_hex, (bytes, bytearray)):
                    pub_der = bytes(signer_hex)
                else:
                    return False
                if _lab_id_from_public_der(pub_der) != rec.get("lab_id"):
                    return False
                if verify_fn is not None:
                    signature = rec.get("signature")
                    if not isinstance(signature, str):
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
