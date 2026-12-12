"""Compute credits: time-weighted ledger for the decentralised lab network.

Implements the mechanism designed in docs/DISTRIBUTED_COMPUTE.md:
provide verified compute -> earn credits -> spend credits on inference
(or pay other labs), where

- EPOCH multiplier decays exponentially from genesis: the earlier you
  provide compute, the more credits per unit work you mint
  (``1 + amplitude * exp(-age_days / tau_days)``).
- MARKET multiplier reacts to queue utilisation and is bounded, so the
  protocol counter-cyclically rewards supply when inference demand is hot
  and cools minting when the network is idle.
- Balances are derived by replaying a hash-chained, signed, append-only
  ledger (same pattern as reputation.ReceiptLedger). No blockchain:
  ledgers sync like the announcement log and checkpoint roots anchor
  into git. Double-spend across forks is detectable on replay and is
  handled by reputation slashing (see docs/GOVERNANCE.md), not consensus.

Security / protocol rules (enforced at issuance *and* on replay):

- Protocol constants are canonical (``PROTOCOL_*`` below). A ledger may
  be constructed with non-protocol params (e.g. a test genesis), and
  the params it minted with are recorded in every entry, but replay
  (``balance`` / ``verify_chain`` and distributed-ledger merge)
  recomputes earn credits with the *protocol* params. Records minted
  under non-protocol params therefore replay to zero unless the
  recomputation coincides (e.g. age clamped at 0 before the protocol
  genesis). That is intended: the protocol params are canonical.
- Self-issuance is rejected at issuance and on replay: an issuer may
  not credit itself. Earns require a ``reference`` that is a 64-char
  lowercase-hex content hash (the verification artifact this earn is
  based on); the reference is a nullifier — its second use is invalid
  on replay and rejected at issuance when already present in verified
  local records.
- Earns require a verifier quorum: at least ``MIN_VERIFIERS`` distinct
  verifier labs (the issuer plus distinct cosigners, none of them the
  subject). Cosigners sign the same core as the issuer (record minus
  ``signature``/``record_hash``/``cosignatures``); replay checks every
  cosignature, its derived-lab binding, and that the record's
  ``verifiers`` list (when present) is exactly that set.
- Replay only counts *verified* records: schema, finite values,
  record-hash, signature, and the signer binding (the lab id derived
  from ``signer_public_key`` must equal the record's ``lab_id``; for
  spends the derived signer must equal ``subject``).
- Amounts are capped per work kind (``AMOUNT_CAPS``). Hardware factors
  are protocol-bound: token work kinds always use 1.0; seconds kinds
  use the signed class table (``CLASS_HARDWARE_FACTORS``) when a
  ``passport_slug`` is given, else a factor in (0, 30].
- Timestamps must lie in ``[PROTOCOL_GENESIS_TS, now + 300s]`` at
  issuance (``now`` from the ledger's ``now_fn``). Replay ordering is
  still by ``(ts, record_hash)`` for determinism; the issuance window
  plus the merge layer's ``replay_now`` future check are the mitigation
  against backdated/future-dated records winning replay races.
- Replay is FIFO over lots: an earn creates a lot, a spend consumes
  the subject's oldest *unexpired* lots first (lots older than
  ``expiry_days`` at the spend ts are dropped). Spend fees are always
  the protocol constant ``PROTOCOL_FEE_BPS`` — a record's own
  ``fee_bps`` field is recorded for compatibility but ignored on
  replay, so fee avoidance cannot be crafted in.
- The treasury (fee pool) is spendable only by a guardian quorum:
  ``treasury_spend`` records debit ``TREASURY_LAB_ID`` lots FIFO and
  credit the recipient in full (no fee on treasury spends), and are
  valid only with at least ``guardian_threshold`` distinct guardian
  signatures from labs in the record's ``guardians`` list.
- ``balance(lab_id, at_ts=None, expiry_days=None)``: ``expiry_days=None``
  means *use the ledger instance's expiry* (changed semantics; the
  constructor default is now ``PROTOCOL_EXPIRY_DAYS`` and passing
  ``expiry_days=None`` to the constructor disables expiry for that
  ledger). ``balance(at_ts)`` evaluates lot expiry as of ``at_ts``;
  ``balance()`` without ``at_ts`` evaluates expiry as of ``now_fn()``
  when an expiry is effective. Pass ``expiry_days=float("inf")`` to
  disable expiry for a single balance call on an expiring ledger.

Work kinds and their reference units (credits before multipliers):

- ``inference_tokens``  : per 1,000 tokens generated (verified/spot-checked)
- ``training_tokens``   : per 1,000 tokens trained (local DiLoCo steps)
- ``compute_seconds``   : per hour of verified capacity provision,
                          scaled by ``hardware_factor``
- ``experiment_seconds``: per hour of experiment execution, same scaling

``hardware_factor`` normalises across silicon: pass the passport's
relative efficiency (e.g. bandwidth_gbps_spec / 273 for the reference
Apple M4 Pro profile) so an hour on faster hardware mints proportionally
more when the work kind is capacity-time. For token-denominated work,
leave it at 1.0 — faster hardware then rewards you through volume per
hour, not through a per-token premium (avoids paying a windfall for
tokens that are tokens regardless of where they were produced).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path

try:  # identity ships canonical_json; keep a local identical fallback.
    from identity import canonical_json, lab_id_from_public_der, verify_json
except Exception:  # pragma: no cover - identity module always present in repo
    def canonical_json(obj) -> bytes:  # type: ignore[no-redef]
        return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False).encode()

    def lab_id_from_public_der(public_der: bytes) -> str:  # type: ignore[no-redef]
        return "lab:" + hashlib.sha256(bytes(public_der)).hexdigest()

    def verify_json(pub_der, obj, sig):  # type: ignore[no-redef]
        return False

__all__ = [
    "AMOUNT_CAPS",
    "CLASS_HARDWARE_FACTORS",
    "CreditLedger",
    "InsufficientCreditsError",
    "MIN_VERIFIERS",
    "PROTOCOL_AMPLITUDE",
    "PROTOCOL_EXPIRY_DAYS",
    "PROTOCOL_FEE_BPS",
    "PROTOCOL_GENESIS_TS",
    "PROTOCOL_TAU_DAYS",
    "TREASURY_LAB_ID",
    "WORK_UNIT_SIZES",
    "epoch_multiplier",
    "market_multiplier",
    "replay_entries",
]

# Canonical protocol constants. Replay recomputes earn credits with
# these, whatever params a ledger instance was constructed with.
PROTOCOL_GENESIS_TS = 1_704_067_200  # 2024-01-01T00:00:00Z
PROTOCOL_AMPLITUDE = 2.0
PROTOCOL_TAU_DAYS = 180.0
PROTOCOL_FEE_BPS = 100
PROTOCOL_EXPIRY_DAYS = 365
MIN_VERIFIERS = 2

TREASURY_LAB_ID = "lab:treasury"

# Per-class hardware normalisation factors (bandwidth_gbps_spec / 273
# for the reference class). Seconds-denominated earns naming a
# passport_slug must use exactly the table value for that class.
CLASS_HARDWARE_FACTORS = {
    "apple-m4-pro-48gb": 1.0,
    "apple-m4-16gb": 0.44,
    "nvidia-rtx5090-32gb": 6.56,
    "nvidia-a100-40gb": 5.70,
    "nvidia-a100-80gb": 7.09,
    "nvidia-v100-16gb": 3.30,
    "nvidia-h100-80gb": 12.27,
    "amd-mi300x-192gb": 19.40,
}

AMOUNT_CAPS = {
    "inference_tokens": 10_000_000,
    "training_tokens": 10_000_000,
    "compute_seconds": 2_592_000,
    "experiment_seconds": 2_592_000,
}

WORK_UNIT_SIZES = {
    "inference_tokens": 1000.0,      # per 1k tokens
    "training_tokens": 1000.0,       # per 1k tokens
    "compute_seconds": 3600.0,       # per hour
    "experiment_seconds": 3600.0,    # per hour
}

_TOKEN_KINDS = {"inference_tokens", "training_tokens"}
_ENTRY_TYPES = {"earn", "spend", "treasury_spend"}
_REFERENCE_RE = re.compile(r"^[0-9a-f]{64}$")

# Sanity bound on the hardware normalisation factor for seconds kinds
# without a passport_slug (0 < factor <= 30).
_MAX_HARDWARE_FACTOR = 30.0

_PROTOCOL_PARAMS = {
    "genesis_ts": PROTOCOL_GENESIS_TS,
    "amplitude": PROTOCOL_AMPLITUDE,
    "tau_days": PROTOCOL_TAU_DAYS,
    "fee_bps": PROTOCOL_FEE_BPS,
}

_SIGNING_EXCLUDE = ("signature", "record_hash", "cosignatures", "guardian_signatures")


class InsufficientCreditsError(Exception):
    """Raised when a spend exceeds the lab's replayed balance."""


def _is_finite_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _require_finite_number(value, name: str) -> float:
    if not _is_finite_number(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _validate_expiry_days(value):
    """Normalise an expiry setting: None/inf -> None (no expiry)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("expiry_days must be a finite non-negative number or None")
    try:
        val = float(value)
    except (TypeError, ValueError):
        raise ValueError("expiry_days must be a finite non-negative number or None") from None
    if math.isinf(val):
        if val > 0:
            return None
        raise ValueError("expiry_days must be a finite non-negative number or None")
    if not math.isfinite(val) or val < 0:
        raise ValueError("expiry_days must be a finite non-negative number or None")
    return val


def epoch_multiplier(ts: float, genesis_ts: float,
                     amplitude: float = PROTOCOL_AMPLITUDE,
                     tau_days: float = PROTOCOL_TAU_DAYS) -> float:
    """Early-provider multiplier: 3.0 at genesis decaying to 1.0.

    amplitude=2, tau=180d -> genesis 3.0x, +180d ~1.74x, +360d ~1.27x,
    +720d ~1.04x. Earlier compute mints strictly more per unit work.
    """
    ts = _require_finite_number(ts, "ts")
    genesis_ts = _require_finite_number(genesis_ts, "genesis_ts")
    amplitude = _require_finite_number(amplitude, "amplitude")
    tau_days = _require_finite_number(tau_days, "tau_days")
    if tau_days <= 0:
        raise ValueError("tau_days must be positive")
    age_days = max(0.0, (ts - genesis_ts) / 86400.0)
    return 1.0 + amplitude * math.exp(-age_days / tau_days)


def market_multiplier(utilization: float | None) -> float:
    """Bounded counter-cyclical market regulation.

    utilization None -> neutral 1.0. Otherwise utilisation 0..1 maps to
    0.5 (idle network: mint cools) .. 2.0 (saturated: supply rewarded),
    clamped so the protocol can never mint unboundedly from one knob.
    """
    if utilization is None:
        return 1.0
    u = _require_finite_number(utilization, "utilization")
    u = min(1.0, max(0.0, u))
    return round(0.5 + 1.5 * u, 6)


def _record_fee_bps(rec: dict):
    """Legacy helper: fee recorded on a spend, or None if invalid.

    Retained for compatibility only — replay ignores recorded fees
    entirely and always applies ``PROTOCOL_FEE_BPS``.
    """
    value = None
    if "fee_bps" in rec and rec.get("fee_bps") is not None:
        value = rec["fee_bps"]
    elif isinstance(rec.get("params"), dict) and rec["params"].get("fee_bps") is not None:
        value = rec["params"]["fee_bps"]
    else:
        return float(PROTOCOL_FEE_BPS)
    if not _is_finite_number(value):
        return None
    fee = float(value)
    if fee < 0.0 or fee > 10_000.0:
        return None
    return fee


def _recompute_earn_credits(rec: dict):
    """Credits an earn record *should* carry under protocol params.

    Returns None when the inputs are malformed / non-finite, so the
    caller treats the record as unverified. Uses the canonical
    protocol genesis/amplitude/tau (not any ledger-instance or
    record-supplied params).
    """
    try:
        work_kind = rec.get("work_kind")
        if work_kind not in WORK_UNIT_SIZES:
            return None
        amount = rec.get("amount")
        hardware_factor = rec.get("hardware_factor")
        utilization = rec.get("utilization")
        ts = rec.get("ts")
        if not _is_finite_number(amount) or float(amount) <= 0:
            return None
        if not _is_finite_number(hardware_factor) or float(hardware_factor) <= 0:
            return None
        if utilization is not None and not _is_finite_number(utilization):
            return None
        if not _is_finite_number(ts):
            return None
        hw = float(hardware_factor)
        em = epoch_multiplier(float(ts), float(PROTOCOL_GENESIS_TS),
                              PROTOCOL_AMPLITUDE, PROTOCOL_TAU_DAYS)
        mm = market_multiplier(utilization)
        base = (float(amount) / WORK_UNIT_SIZES[work_kind]) * hw
        return round(base * em * mm, 6)
    except Exception:
        return None


def _credits_match(actual, expected) -> bool:
    if expected is None or not _is_finite_number(actual):
        return False
    actual_f = float(actual)
    expected_f = float(expected)
    if actual_f <= 0 or expected_f <= 0:
        return False
    return abs(actual_f - expected_f) <= 1e-4 * abs(expected_f) + 1e-9


def _record_hash(rec: dict) -> str:
    core = {k: v for k, v in rec.items() if k not in ("signature", "record_hash")}
    return hashlib.sha256(canonical_json(core)).hexdigest()


def _signing_core(rec: dict) -> dict:
    """Core signed by issuer/cosigners/guardians (excludes sig fields)."""
    return {k: v for k, v in rec.items() if k not in _SIGNING_EXCLUDE}


def _params_are_protocol(rec: dict) -> bool:
    """True if no params are recorded, or they equal protocol constants."""
    if "params" not in rec or rec.get("params") is None:
        return True
    params = rec["params"]
    if not isinstance(params, dict):
        return False
    if set(params.keys()) != set(_PROTOCOL_PARAMS.keys()):
        return False
    for key, expected in _PROTOCOL_PARAMS.items():
        value = params.get(key)
        if not _is_finite_number(value) or float(value) != float(expected):
            return False
    return True


def _derived_lab_id(signer_public_key_hex):
    """Lab id derived from a hex-encoded public key, else None."""
    try:
        pub = bytes.fromhex(signer_public_key_hex or "")
    except Exception:
        return None
    try:
        return lab_id_from_public_der(pub)
    except Exception:
        return None


def _verify_record_detailed(rec):
    """(ok, reason) — full stateless per-record verification.

    Checks: dict shape, schema, type, finite ts/credits, record hash,
    signature, signer binding, protocol params, ts >= protocol genesis,
    and the type-specific rules (earn: no self-issuance, verifier
    quorum with valid cosignatures, 64-hex reference, amount cap,
    hardware-factor rules, credits recompute under protocol params;
    spend: signer == subject; treasury_spend: guardian quorum).
    Stateful rules (duplicate reference, sufficient unexpired balance,
    self-payment) are applied by :func:`replay_entries`. Never raises.
    """
    try:
        if not isinstance(rec, dict):
            return False, "malformed entry"
        if rec.get("schema") != "agentlab-credit/1":
            return False, "malformed entry"
        rtype = rec.get("type")
        if rtype not in _ENTRY_TYPES:
            return False, "malformed entry"
        lab_id = rec.get("lab_id")
        if not isinstance(lab_id, str) or not lab_id:
            return False, "malformed entry"
        if not _is_finite_number(rec.get("ts")):
            return False, "non-finite value"
        credits = rec.get("credits")
        if credits is None and rtype == "treasury_spend":
            credits = rec.get("amount")
        if not _is_finite_number(credits) or float(credits) <= 0:
            return False, "non-finite value"
        # Record hash binds everything except signature/record_hash
        # themselves (including cosignatures / guardian_signatures).
        if rec.get("record_hash") != _record_hash(rec):
            return False, "bad hash or signature"
        signing_core = _signing_core(rec)
        # Main signer binding + signature.
        derived_main = None
        pub_main = None
        signer_hex = rec.get("signer_public_key")
        has_main_sig = rec.get("signature") is not None
        treasury_pseudo = rtype == "treasury_spend" and lab_id == TREASURY_LAB_ID
        if treasury_pseudo and signer_hex is None and not has_main_sig:
            pass  # guardian signatures are the authority; no main signer
        else:
            try:
                pub_main = bytes.fromhex(signer_hex or "")
                derived_main = lab_id_from_public_der(pub_main)
            except Exception:
                return False, "bad hash or signature"
            if not treasury_pseudo and derived_main != lab_id:
                return False, "lab_id does not match signer_public_key"
            if has_main_sig or rtype != "treasury_spend":
                if not verify_json(pub_main, signing_core, rec.get("signature", "")):
                    return False, "bad hash or signature"
        if not _params_are_protocol(rec):
            return False, "non-protocol params"
        if float(rec.get("ts")) < float(PROTOCOL_GENESIS_TS):
            return False, "ts before protocol genesis"
        if rtype == "earn":
            subject = rec.get("subject")
            if not isinstance(subject, str) or not subject:
                return False, "malformed entry"
            if subject == lab_id:
                return False, "self-issuance"
            reference = rec.get("reference")
            if not isinstance(reference, str) or not _REFERENCE_RE.match(reference):
                return False, "invalid reference"
            # Verifier quorum: issuer + distinct cosigners, all valid.
            cosigs = rec.get("cosignatures", [])
            if cosigs is None:
                cosigs = []
            if not isinstance(cosigs, list):
                return False, "malformed entry"
            cosig_labs: list[str] = []
            for entry in cosigs:
                if not isinstance(entry, dict):
                    return False, "bad cosignature"
                clab = entry.get("lab_id")
                cderived = _derived_lab_id(entry.get("signer_public_key", ""))
                if cderived is None:
                    return False, "bad cosignature"
                if cderived != clab:
                    return False, "cosigner lab_id does not match signer_public_key"
                if clab == subject:
                    return False, "cosigner is subject"
                if clab == lab_id or clab in cosig_labs:
                    return False, "duplicate verifier"
                try:
                    cpub = bytes.fromhex(entry.get("signer_public_key", ""))
                except Exception:
                    return False, "bad cosignature"
                if not verify_json(cpub, signing_core, entry.get("signature", "")):
                    return False, "bad hash or signature"
                cosig_labs.append(clab)
            verifier_set = {lab_id, *cosig_labs}
            if "verifiers" in rec and rec.get("verifiers") is not None:
                vraw = rec["verifiers"]
                if (not isinstance(vraw, list)
                        or any(not isinstance(v, str) for v in vraw)
                        or set(vraw) != verifier_set
                        or len(vraw) != len(set(vraw))):
                    return False, "verifiers mismatch"
            if len(verifier_set) < MIN_VERIFIERS:
                return False, "insufficient verifiers"
            # Amount cap + hardware-factor rules.
            work_kind = rec.get("work_kind")
            if work_kind not in AMOUNT_CAPS:
                return False, "malformed entry"
            amount = rec.get("amount")
            if not _is_finite_number(amount) or float(amount) <= 0:
                return False, "non-finite value"
            if float(amount) > float(AMOUNT_CAPS[work_kind]):
                return False, "amount exceeds cap"
            hardware_factor = rec.get("hardware_factor")
            if not _is_finite_number(hardware_factor):
                return False, "non-finite value"
            hw = float(hardware_factor)
            if hw <= 0:
                return False, "hardware factor out of range"
            if work_kind in _TOKEN_KINDS:
                if hw != 1.0:
                    return False, "hardware factor must be 1.0 for token work"
                slug = rec.get("passport_slug")
                if slug is not None and slug not in CLASS_HARDWARE_FACTORS:
                    return False, "unknown passport_slug"
            else:
                slug = rec.get("passport_slug")
                if slug is not None:
                    if slug not in CLASS_HARDWARE_FACTORS:
                        return False, "unknown passport_slug"
                    if abs(hw - float(CLASS_HARDWARE_FACTORS[slug])) > 1e-6:
                        return False, "hardware factor does not match passport_slug"
                elif hw > _MAX_HARDWARE_FACTOR:
                    return False, "hardware factor out of range"
            expected = _recompute_earn_credits(rec)
            if expected is None:
                return False, "malformed entry"
            if not _credits_match(credits, expected):
                return False, "earn credits do not match recomputation"
        elif rtype == "spend":
            subject = rec.get("subject")
            # Derived signer == lab_id (checked above): require the
            # spender (subject) to be that signer.
            if subject != derived_main:
                return False, "spend signer does not match subject"
            recipient = rec.get("credit_to")
            if recipient is not None and (not isinstance(recipient, str) or not recipient):
                return False, "malformed entry"
            # Record fee_bps is ignored on replay (protocol constant).
        else:  # treasury_spend
            subject = rec.get("subject", TREASURY_LAB_ID)
            if subject != TREASURY_LAB_ID:
                return False, "malformed entry"
            recipient = rec.get("credit_to")
            if recipient is not None and (not isinstance(recipient, str) or not recipient):
                return False, "malformed entry"
            guardians = rec.get("guardians")
            if (not isinstance(guardians, list) or not guardians
                    or any(not isinstance(g, str) or not g for g in guardians)
                    or len(set(guardians)) != len(guardians)):
                return False, "malformed entry"
            threshold_raw = rec.get("guardian_threshold")
            if not _is_finite_number(threshold_raw) or float(threshold_raw) != int(float(threshold_raw)):
                return False, "invalid guardian_threshold"
            threshold = int(float(threshold_raw))
            if threshold < 1 or threshold > len(guardians):
                return False, "invalid guardian_threshold"
            gsigs = rec.get("guardian_signatures")
            if not isinstance(gsigs, list):
                return False, "malformed entry"
            signed_labs: list[str] = []
            for entry in gsigs:
                if not isinstance(entry, dict):
                    return False, "bad guardian signature"
                glab = entry.get("lab_id")
                gderived = _derived_lab_id(entry.get("signer_public_key", ""))
                if gderived is None:
                    return False, "bad guardian signature"
                if gderived != glab:
                    return False, "guardian lab_id does not match signer_public_key"
                if gderived not in guardians:
                    return False, "guardian not in guardians list"
                if gderived in signed_labs:
                    return False, "duplicate guardian signature"
                try:
                    gpub = bytes.fromhex(entry.get("signer_public_key", ""))
                except Exception:
                    return False, "bad guardian signature"
                if not verify_json(gpub, signing_core, entry.get("signature", "")):
                    return False, "bad hash or signature"
                signed_labs.append(gderived)
            if len(signed_labs) < threshold:
                return False, "insufficient guardian signatures"
        return True, ""
    except Exception:
        return False, "malformed entry"


def _verify_credit_record(rec) -> bool:
    """Stateless per-record verification (see _verify_record_detailed).

    Stateful replay rules (duplicate reference nullifier, sufficient
    unexpired FIFO balance, self-payment) are enforced by
    :func:`replay_entries`, which ``balance``/``verify_chain`` and the
    distributed merge all share.
    """
    ok, _reason = _verify_record_detailed(rec)
    return ok


def replay_entries(records, expiry_days=PROTOCOL_EXPIRY_DAYS, now_ts=None):
    """Replay a record set deterministically; core of all balance views.

    Returns ``(balances, valid_records, invalid_list)`` where
    ``invalid_list`` items are ``{"record": ..., "reason": ...}``.

    Records are deduped by ``record_hash``, statelessly verified (see
    ``_verify_record_detailed``), then replayed in ``(ts, record_hash)``
    order. Ordering by claimed ts is kept for determinism; the
    mitigation against backdating is the issuance ts window
    (``[genesis, now+300]``) and, in the distributed layer, rejecting
    records future-dated relative to ``replay_now``.

    Lots are FIFO: earns add a lot for the subject; spends (and
    treasury spends, against ``TREASURY_LAB_ID``) consume the oldest
    unexpired lots first. When ``expiry_days`` is set (not None/inf),
    lots older than that at the spending record's ts are dropped, and
    lots still unspent at the evaluation time are dropped from the
    final balances. The evaluation time is ``now_ts`` when given,
    otherwise the maximum ts in the (statelessly verified) set —
    deterministic for a fixed entry set. Spend fees are always
    ``PROTOCOL_FEE_BPS`` regardless of any record field; recipients
    are credited via a new lot dated the spend ts and the treasury
    via a fee lot dated the spend ts. Treasury spends pay no fee.
    A second use of an earn ``reference`` is invalid (nullifier).
    """
    effective_expiry = _validate_expiry_days(expiry_days)
    eval_ts = None
    if now_ts is not None:
        eval_ts = _require_finite_number(now_ts, "now_ts")
    invalid: list[dict] = []
    candidates: list[dict] = []
    seen_hashes: set[str] = set()
    for rec in list(records) if records is not None else []:
        if not isinstance(rec, dict):
            invalid.append({"record": rec, "reason": "malformed entry"})
            continue
        rh = rec.get("record_hash")
        if rh and rh in seen_hashes:
            continue
        if rh:
            seen_hashes.add(rh)
        ok, reason = _verify_record_detailed(rec)
        if not ok:
            invalid.append({"record": rec, "reason": reason})
            continue
        candidates.append(rec)
    ordered = sorted(candidates, key=lambda r: (float(r.get("ts", 0.0)), r["record_hash"]))
    if eval_ts is None and ordered:
        eval_ts = max(float(r.get("ts", 0.0)) for r in ordered)

    lots: dict[str, list[dict]] = {}

    def add_lot(lab: str, ts: float, amount: float, rh: str) -> None:
        if amount <= 0:
            # Still register the lab so a zero fee lot does not hide it;
            # a zero/negative lot carries no balance.
            lots.setdefault(lab, [])
            return
        lots.setdefault(lab, []).append(
            {"lab": lab, "ts": float(ts), "remaining": float(amount), "record_hash": rh})

    def consume(lab: str, amount: float, spend_ts: float) -> bool:
        lab_lots = lots.get(lab, [])
        total = 0.0
        for lot in lab_lots:
            if (effective_expiry is not None
                    and (spend_ts - lot["ts"]) > effective_expiry * 86400.0):
                lot["remaining"] = 0.0  # expired at spend ts: drop
            elif lot["remaining"] > 0:
                total += lot["remaining"]
        if total + 1e-9 < amount:
            return False
        remaining = float(amount)
        for lot in lab_lots:  # FIFO: lots are appended in replay order
            if remaining <= 0:
                break
            if lot["remaining"] <= 0:
                continue
            take = min(lot["remaining"], remaining)
            lot["remaining"] -= take
            remaining -= take
        return True

    seen_references: set[str] = set()
    valid: list[dict] = []
    for rec in ordered:
        rtype = rec.get("type")
        ts = float(rec.get("ts", 0.0))
        rh = rec["record_hash"]
        if rtype == "earn":
            reference = rec.get("reference")
            if reference in seen_references:
                invalid.append({"record": rec, "reason": "duplicate reference"})
                continue
            seen_references.add(reference)
            add_lot(rec["subject"], ts, float(rec["credits"]), rh)
            valid.append(rec)
        elif rtype == "spend":
            subject = rec.get("subject")
            recipient = rec.get("credit_to")
            if recipient is not None and recipient == subject:
                invalid.append({"record": rec, "reason": "self-payment"})
                continue
            amt = float(rec["credits"])
            if not consume(subject, amt, ts):
                invalid.append({"record": rec,
                                "reason": "insufficient balance (double-spend loser)"})
                continue
            if recipient:
                fee = amt * float(PROTOCOL_FEE_BPS) / 10_000.0
                add_lot(recipient, ts, amt - fee, rh)
                add_lot(TREASURY_LAB_ID, ts, fee, rh)
            valid.append(rec)
        elif rtype == "treasury_spend":
            recipient = rec.get("credit_to")
            if recipient is not None and recipient == TREASURY_LAB_ID:
                invalid.append({"record": rec, "reason": "self-payment"})
                continue
            amt_raw = rec.get("credits")
            if amt_raw is None:
                amt_raw = rec.get("amount")
            amt = float(amt_raw)
            if not consume(TREASURY_LAB_ID, amt, ts):
                invalid.append({"record": rec,
                                "reason": "insufficient balance (double-spend loser)"})
                continue
            if recipient:
                add_lot(recipient, ts, amt, rh)  # full amount, no fee
            valid.append(rec)
        else:  # pragma: no cover - stateless verify already filtered
            invalid.append({"record": rec, "reason": "malformed entry"})

    if effective_expiry is not None and eval_ts is not None:
        for lab_lots in lots.values():
            for lot in lab_lots:
                if (eval_ts - lot["ts"]) > effective_expiry * 86400.0:
                    lot["remaining"] = 0.0
    balances: dict[str, float] = {}
    for lab, lab_lots in lots.items():
        balances[lab] = round(sum(lot["remaining"] for lot in lab_lots) + 0.0, 6)
    return balances, valid, invalid


class CreditLedger:
    """Append-only signed JSONL credit ledger with replayed balances."""

    def __init__(self, path, genesis_ts: float = PROTOCOL_GENESIS_TS,
                 amplitude: float = PROTOCOL_AMPLITUDE,
                 tau_days: float = PROTOCOL_TAU_DAYS,
                 fee_bps: int = PROTOCOL_FEE_BPS,
                 expiry_days: float | None = PROTOCOL_EXPIRY_DAYS,
                 now_fn=None, treasury_guardians=None, treasury_threshold: int = 2):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.genesis_ts = (
            float(PROTOCOL_GENESIS_TS) if genesis_ts is None
            else _require_finite_number(genesis_ts, "genesis_ts")
        )
        self.amplitude = _require_finite_number(amplitude, "amplitude")
        self.tau_days = _require_finite_number(tau_days, "tau_days")
        if self.tau_days <= 0:
            raise ValueError("tau_days must be positive")
        fee = _require_finite_number(fee_bps, "fee_bps")
        if fee < 0 or fee > 10_000:
            raise ValueError("fee_bps must be between 0 and 10000")
        self.fee_bps = int(fee)  # recorded for compat; replay uses PROTOCOL_FEE_BPS
        # Constructor expiry_days=None disables expiry for this ledger;
        # the default is the protocol expiry. balance()'s expiry_days
        # argument uses None to mean "this instance's expiry".
        self.expiry_days = _validate_expiry_days(expiry_days)
        if now_fn is None:
            now_fn = time.time
        if not callable(now_fn):
            raise ValueError("now_fn must be callable")
        self.now_fn = now_fn
        if treasury_guardians is not None:
            if isinstance(treasury_guardians, str) or hasattr(treasury_guardians, "lab_id"):
                treasury_guardians = [treasury_guardians]
            guardians = [
                g if isinstance(g, str) else getattr(g, "lab_id", None)
                for g in treasury_guardians
            ]
            if any(not isinstance(g, str) or not g for g in guardians):
                raise ValueError("treasury_guardians must be lab id strings")
            if len(set(guardians)) != len(guardians):
                raise ValueError("treasury_guardians must be distinct")
            self.treasury_guardians = guardians
        else:
            self.treasury_guardians = None
        if not _is_finite_number(treasury_threshold) or int(treasury_threshold) != treasury_threshold or int(treasury_threshold) < 1:
            raise ValueError("treasury_threshold must be a positive integer")
        self.treasury_threshold = int(treasury_threshold)

    def _now_ts(self) -> float:
        return _require_finite_number(self.now_fn(), "now_fn()")

    def _validate_ts(self, ts_f: float, now_snapshot: float | None = None) -> None:
        if ts_f < float(PROTOCOL_GENESIS_TS):
            raise ValueError("ts is before the protocol genesis")
        now = self._now_ts() if now_snapshot is None else now_snapshot
        if ts_f > now + 300:
            raise ValueError("ts is future-dated beyond now+300")

    def _params(self) -> dict:
        """This ledger's minting params, recorded in every entry."""
        return {
            "genesis_ts": float(self.genesis_ts),
            "amplitude": float(self.amplitude),
            "tau_days": float(self.tau_days),
            "fee_bps": int(self.fee_bps),
        }

    # -- internal helpers -------------------------------------------------
    def _records(self) -> list[dict]:
        """Parsed records; malformed JSON lines are skipped, not fatal."""
        if not self.path.exists():
            return []
        rows = []
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if isinstance(rec, dict):
                rows.append(rec)
        return rows

    @staticmethod
    def _record_hash(rec: dict) -> str:
        return _record_hash(rec)

    def _verified_records(self) -> list[dict]:
        """Statelessly verified records (see _verify_credit_record)."""
        return [rec for rec in self._records() if _verify_credit_record(rec)]

    def _sign_and_append(self, rec: dict, identity, signing_exclude=(),
                         cosigner_identities=(), guardian_identities=()) -> dict:
        """Set prev_hash/signer, sign the core, add cosigs, hash, append.

        Signing order: build the record (incl. ``verifiers`` for earns),
        set ``prev_hash`` and ``signer_public_key``, then the issuer
        signs the signing core (record minus signature/record_hash and
        any ``signing_exclude`` fields such as ``cosignatures``);
        cosigners/guardians sign that same core. ``record_hash`` is
        computed last over the record minus signature/record_hash.
        """
        prev = self._records()
        rec["prev_hash"] = (
            prev[-1].get("record_hash") or ("0" * 64)) if prev else "0" * 64
        rec["signer_public_key"] = identity.public_key_der().hex()
        core = {k: v for k, v in rec.items()
                if k not in ("signature", "record_hash", *signing_exclude)}
        rec["signature"] = identity.sign_json(core)
        if cosigner_identities:
            rec["cosignatures"] = [{
                "lab_id": c.lab_id,
                "signer_public_key": c.public_key_der().hex(),
                "signature": c.sign_json(core),
            } for c in cosigner_identities]
        if guardian_identities:
            rec["guardian_signatures"] = [{
                "lab_id": g.lab_id,
                "signer_public_key": g.public_key_der().hex(),
                "signature": g.sign_json(core),
            } for g in guardian_identities]
        rec["record_hash"] = self._record_hash(rec)
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec

    # -- earning ----------------------------------------------------------
    def issue_earn(self, identity, subject_lab_id: str, work_kind: str,
                   amount: float, hardware_factor: float = 1.0,
                   utilization: float | None = None, ts: float | None = None,
                   reference: str | None = None, passport_slug: str | None = None,
                   cosigner_identities=()) -> dict:
        """Mint credits for verified work (issuer = verifier/lab countersigning).

        ``reference`` is required and must be a 64-char lowercase-hex
        content hash of the verification artifact; reusing a reference
        already present in verified local records is rejected. At
        least ``MIN_VERIFIERS`` distinct verifiers are required: the
        issuer plus ``cosigner_identities``, none of them the subject.
        """
        if work_kind not in WORK_UNIT_SIZES:
            raise ValueError(f"unknown work_kind {work_kind!r}; expected one of {sorted(WORK_UNIT_SIZES)}")
        if not isinstance(subject_lab_id, str) or not subject_lab_id:
            raise ValueError("subject_lab_id must be a non-empty string")
        issuer_lab_id = identity.lab_id
        if subject_lab_id == issuer_lab_id:
            raise ValueError(
                "self-issuance rejected: issuer cannot credit itself; "
                "a distinct verifier must countersign the earn"
            )
        if not isinstance(reference, str) or not _REFERENCE_RE.match(reference):
            raise ValueError(
                "reference is required and must be a 64-char lowercase hex "
                "content hash of the verification artifact")
        if cosigner_identities and hasattr(cosigner_identities, "lab_id"):
            cosigner_identities = (cosigner_identities,)
        cosigners = list(cosigner_identities) if cosigner_identities else []
        cosig_labs: list[str] = []
        for cosigner in cosigners:
            try:
                clab = cosigner.lab_id
            except Exception:
                raise ValueError("cosigner_identities must be lab identities") from None
            if clab == subject_lab_id:
                raise ValueError("cosigner cannot be the earn subject")
            if clab == issuer_lab_id or clab in cosig_labs:
                raise ValueError("cosigners must be distinct from the issuer and each other")
            cosig_labs.append(clab)
        verifiers = sorted({issuer_lab_id, *cosig_labs})
        if len(verifiers) < MIN_VERIFIERS:
            raise ValueError(
                f"insufficient verifiers: earn requires at least {MIN_VERIFIERS} "
                "distinct verifiers (issuer plus cosigner identities)")
        if not _is_finite_number(amount) or float(amount) <= 0:
            raise ValueError("amount must be positive and finite")
        amount_f = float(amount)
        if amount_f > float(AMOUNT_CAPS[work_kind]):
            raise ValueError(f"amount exceeds cap {AMOUNT_CAPS[work_kind]} for {work_kind}")
        if not _is_finite_number(hardware_factor) or float(hardware_factor) <= 0:
            raise ValueError("hardware_factor must be positive and finite")
        hardware_f = float(hardware_factor)
        if passport_slug is not None and passport_slug not in CLASS_HARDWARE_FACTORS:
            raise ValueError(f"unknown passport_slug {passport_slug!r}")
        if work_kind in _TOKEN_KINDS:
            if hardware_f != 1.0:
                raise ValueError("hardware_factor must be 1.0 for token work kinds")
        else:
            if passport_slug is not None:
                if abs(hardware_f - float(CLASS_HARDWARE_FACTORS[passport_slug])) > 1e-6:
                    raise ValueError(
                        "hardware_factor must equal the CLASS_HARDWARE_FACTORS "
                        f"value for passport_slug {passport_slug!r}")
            elif hardware_f > _MAX_HARDWARE_FACTOR:
                raise ValueError("hardware_factor must be <= 30 without a passport_slug")
        if utilization is not None and not _is_finite_number(utilization):
            raise ValueError("utilization must be finite when given")
        utilization_f = None if utilization is None else float(utilization)
        if ts is None:
            ts_f = self._now_ts()
            now_snapshot = ts_f
        else:
            ts_f = _require_finite_number(ts, "ts")
            now_snapshot = None
        self._validate_ts(ts_f, now_snapshot)
        for existing in self._records():
            if (existing.get("type") == "earn"
                    and existing.get("reference") == reference
                    and _verify_credit_record(existing)):
                raise ValueError("duplicate reference: already used by a verified earn")
        em = epoch_multiplier(ts_f, self.genesis_ts, self.amplitude, self.tau_days)
        mm = market_multiplier(utilization_f)
        base = (amount_f / WORK_UNIT_SIZES[work_kind]) * hardware_f
        credits = round(base * em * mm, 6)
        rec = {
            "schema": "agentlab-credit/1",
            "type": "earn",
            "lab_id": issuer_lab_id,              # issuer/verifier
            "subject": subject_lab_id,           # credited lab
            "work_kind": work_kind,
            "amount": amount_f,
            "hardware_factor": hardware_f,
            "passport_slug": passport_slug,
            "utilization": utilization_f,
            "epoch_multiplier": round(em, 6),
            "market_multiplier": mm,
            "credits": credits,
            "reference": reference,
            "verifiers": verifiers,
            "cosignatures": [],
            "ts": ts_f,
            "params": self._params(),
        }
        return self._sign_and_append(rec, identity,
                                     signing_exclude=("cosignatures",),
                                     cosigner_identities=cosigners)

    # -- spending ---------------------------------------------------------
    def balance(self, lab_id: str, at_ts: float | None = None,
                expiry_days: float | None = None) -> float:
        """Replay verified records up to ``at_ts`` with FIFO lot expiry.

        ``expiry_days=None`` (the default) means use this ledger
        instance's expiry (changed semantics — see module docstring);
        an instance constructed with ``expiry_days=None`` therefore
        never expires lots, and ``expiry_days=float("inf")`` disables
        expiry for a single call. Lot expiry is evaluated as of
        ``at_ts`` when given, otherwise as of ``now_fn()`` when an
        expiry is effective. Spend fees are always the protocol
        constant, whatever any record or instance says.
        """
        if at_ts is not None:
            at_ts = _require_finite_number(at_ts, "at_ts")
        if expiry_days is None:
            effective_expiry = self.expiry_days
        else:
            effective_expiry = _validate_expiry_days(expiry_days)
        records = self._records()
        if at_ts is not None:
            filtered = []
            for rec in records:
                ts_val = rec.get("ts")
                if _is_finite_number(ts_val) and float(ts_val) <= at_ts:
                    filtered.append(rec)
            records = filtered
        if effective_expiry is not None:
            eval_ts = at_ts if at_ts is not None else self._now_ts()
        else:
            eval_ts = at_ts
        balances, _valid, _invalid = replay_entries(
            records, expiry_days=effective_expiry, now_ts=eval_ts)
        return round(balances.get(lab_id, 0.0), 6)

    def issue_spend(self, identity, amount_credits: float,
                    credit_to: str | None = None, reason: str = "",
                    ts: float | None = None) -> dict:
        """Spend credits. Spender signs; balance must cover it at ``ts``.

        The balance check replays only verified records and applies
        this ledger's ``expiry_days`` (when set). With ``credit_to``
        (paying another lab for inference/compute) a protocol fee of
        ``PROTOCOL_FEE_BPS`` is taken to TREASURY_LAB_ID on replay and
        the instance's configured fee is still recorded on the spend
        for compatibility (replay ignores it). Self-payment
        (credit_to == spender) is rejected — no wash-trading credits.
        """
        if not _is_finite_number(amount_credits) or float(amount_credits) <= 0:
            raise ValueError("amount_credits must be positive and finite")
        amount_f = float(amount_credits)
        if credit_to is not None and (not isinstance(credit_to, str) or not credit_to):
            raise ValueError("credit_to must be a lab id string or None")
        if credit_to is not None and credit_to == identity.lab_id:
            raise ValueError("self-payment rejected (wash trading)")
        if ts is None:
            ts_f = self._now_ts()
            now_snapshot = ts_f
        else:
            ts_f = _require_finite_number(ts, "ts")
            now_snapshot = None
        self._validate_ts(ts_f, now_snapshot)
        bal = self.balance(identity.lab_id, at_ts=ts_f)
        if bal < amount_f:
            raise InsufficientCreditsError(
                f"{identity.lab_id} balance {bal} < spend {amount_f}")
        rec = {
            "schema": "agentlab-credit/1",
            "type": "spend",
            "lab_id": identity.lab_id,
            "subject": identity.lab_id,          # spender
            "credits": round(amount_f, 6),
            "credit_to": credit_to,
            "reason": reason,
            "fee_bps": int(self.fee_bps),
            "ts": ts_f,
            "params": self._params(),
        }
        return self._sign_and_append(rec, identity)

    def issue_treasury_spend(self, guardian_identities, amount: float,
                             credit_to: str, reason: str = "",
                             ts: float | None = None) -> dict:
        """Spend the treasury fee pool under a guardian quorum.

        Requires ``treasury_guardians`` (lab ids) configured on this
        ledger (RuntimeError otherwise) and at least
        ``treasury_threshold`` distinct guardian identities from that
        list. The record is a ``treasury_spend`` debiting
        ``TREASURY_LAB_ID``; the recipient is credited in full on
        replay (treasury spends pay no fee). The first guardian is
        the submitting signer (``lab_id``); every guardian signs the
        core (record minus signature/record_hash/guardian_signatures).
        """
        if not self.treasury_guardians:
            raise RuntimeError(
                "treasury guardians not configured on this ledger")
        if not _is_finite_number(amount) or float(amount) <= 0:
            raise ValueError("amount must be positive and finite")
        amount_f = float(amount)
        if not isinstance(credit_to, str) or not credit_to:
            raise ValueError("credit_to must be a non-empty lab id string")
        if credit_to == TREASURY_LAB_ID:
            raise ValueError("self-payment rejected (wash trading)")
        if guardian_identities and hasattr(guardian_identities, "lab_id"):
            guardian_identities = (guardian_identities,)
        guardians_in = list(guardian_identities) if guardian_identities else []
        distinct: list = []
        seen_labs: list[str] = []
        for guardian in guardians_in:
            try:
                glab = guardian.lab_id
            except Exception:
                raise ValueError("guardian_identities must be lab identities") from None
            if glab in seen_labs:
                continue
            if glab not in self.treasury_guardians:
                raise ValueError(f"guardian {glab} is not in the configured treasury guardians")
            seen_labs.append(glab)
            distinct.append(guardian)
        if len(distinct) < self.treasury_threshold:
            raise ValueError(
                f"insufficient guardian signatures: treasury spend requires at "
                f"least {self.treasury_threshold} distinct guardians")
        if ts is None:
            ts_f = self._now_ts()
            now_snapshot = ts_f
        else:
            ts_f = _require_finite_number(ts, "ts")
            now_snapshot = None
        self._validate_ts(ts_f, now_snapshot)
        bal = self.balance(TREASURY_LAB_ID, at_ts=ts_f)
        if bal < amount_f:
            raise InsufficientCreditsError(
                f"{TREASURY_LAB_ID} balance {bal} < treasury spend {amount_f}")
        submitter = distinct[0]
        rec = {
            "schema": "agentlab-credit/1",
            "type": "treasury_spend",
            "lab_id": submitter.lab_id,
            "subject": TREASURY_LAB_ID,
            "credits": round(amount_f, 6),
            "credit_to": credit_to,
            "reason": reason,
            "guardians": sorted(self.treasury_guardians),
            "guardian_threshold": int(self.treasury_threshold),
            "guardian_signatures": [],
            "ts": ts_f,
            "params": self._params(),
        }
        return self._sign_and_append(rec, submitter,
                                     signing_exclude=("guardian_signatures",),
                                     guardian_identities=distinct)

    # -- verification -----------------------------------------------------
    def read_all(self) -> list[dict]:
        return self._records()

    def verify_chain(self) -> bool:
        """Check hashes, prev-links, signatures and replay validity.

        Uses the same verification as balance replay
        (:func:`replay_entries`: hash + signature + signer binding +
        verifier/guardian quorums + protocol recomputation + FIFO lot
        sufficiency + reference nullifiers), plus the prev-hash chain
        linkage. Every record in the file must replay as valid.
        Never raises.
        """
        prev_hash = "0" * 64
        try:
            records = self._records()
            for rec in records:
                if rec.get("prev_hash") != prev_hash:
                    return False
                prev_hash = rec["record_hash"]
            _balances, valid, _invalid = replay_entries(
                records, expiry_days=self.expiry_days, now_ts=None)
            if len(valid) != len(records):
                return False
            valid_hashes = {r["record_hash"] for r in valid}
            return all(rec.get("record_hash") in valid_hashes for rec in records)
        except Exception:
            return False
