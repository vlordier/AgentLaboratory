"""Distributed replication for the credit ledger (docs/DISTRIBUTED_COMPUTE.md §3.8).

Design (no blockchain): every lab keeps its own signed hash-chained
CreditLedger segment (credits.py). Segments sync like the announcement
log (dedupe by record_hash). Global state is a *deterministic replay*:
all replicas holding the same entry set sort entries by (ts,
record_hash) and replay earn/spend rules identically, so they converge
on the same balances. A spend that would overdraw at its replay
position (e.g. a forked double-spend) is invalid on every replica —
deterministically, without consensus.

Replay verification (``merge_entries``) applies the same rules as
``credits.CreditLedger`` replay, so a record that would not count in a
local balance cannot count merged either:

- record hash + signature must verify, and the lab id *derived* from
  ``signer_public_key`` must equal the record's claimed ``lab_id``
  (a signer cannot claim another lab's id — framing is impossible);
- earns: issuer != subject (no self-issuance) and ``credits`` must
  match recomputation from amount/work_kind/hardware_factor/
  utilization/ts under the canonical protocol constants
  (``credits.PROTOCOL_*``). A ``params`` field, when present, must
  equal those protocol constants exactly, else the record is invalid
  ("non-protocol params") — a fake genesis cannot mint extra credits;
- spends: the derived signer must equal ``subject`` (the spender),
  and the fee is taken from the record's own ``fee_bps`` (fallback
  ``PROTOCOL_FEE_BPS``), not from the merging replica's setting;
- all amount/credit/ts values must be finite.

Accountability instead of consensus:

- **Checkpoints** — labs periodically sign (height, merkle_root) over
  their merged view and *cosign* each other's (transparency-log style
  witnessing). A quorum of distinct cosigners makes a checkpoint hard
  to rewrite retroactively. Claimed lab ids are always checked
  against the id derived from the signer's public key.
- **Equivocation proofs** — two different roots signed by the same lab
  at the same height are cryptographic proof of misbehaviour
  (``detect_equivocation``), feeding reputation slashing (GOVERNANCE.md).
- **Anchoring** — a checkpoint root may be anchored externally (a git
  commit in the lab federation repo today; a public chain timestamp
  tomorrow) via ``make_anchor``. Anchoring is timestamping, not trust.

Graduation path (documented, not implemented): if participation becomes
permissionless/an600ymous at high value, replace cosigned checkpoints
with a BFT validator epoch (threshold-signed checkpoints). The entry
format and replay rules do not change; only who may checkpoint does.
"""

from __future__ import annotations

import hashlib
import json
import math

from credits import (
    PROTOCOL_AMPLITUDE,
    PROTOCOL_FEE_BPS,
    PROTOCOL_GENESIS_TS,
    PROTOCOL_TAU_DAYS,
    TREASURY_LAB_ID,
    WORK_UNIT_SIZES,
    epoch_multiplier,
    market_multiplier,
)
from identity import canonical_json, lab_id_from_public_der, verify_json

__all__ = [
    "merge_entries",
    "collect_entries",
    "merkle_root",
    "make_checkpoint",
    "cosign_checkpoint",
    "verify_checkpoint",
    "detect_equivocation",
    "make_anchor",
]

_CHECKPOINT_SCHEMA = "agentlab-ledger-checkpoint/1"
_ANCHOR_SCHEMA = "agentlab-ledger-anchor/1"
_PROTOCOL_FEE_BPS = PROTOCOL_FEE_BPS  # must match CreditLedger defaults network-wide
_ENTRY_TYPES = {"earn", "spend"}
_MAX_HARDWARE_FACTOR = 1000.0

_PROTOCOL_PARAMS = {
    "genesis_ts": PROTOCOL_GENESIS_TS,
    "amplitude": PROTOCOL_AMPLITUDE,
    "tau_days": PROTOCOL_TAU_DAYS,
    "fee_bps": PROTOCOL_FEE_BPS,
}


def _record_hash(rec: dict) -> str:
    core = {k: v for k, v in rec.items() if k not in ("signature", "record_hash")}
    return hashlib.sha256(canonical_json(core)).hexdigest()


def _is_finite_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _record_fee_bps(rec: dict):
    """Recorded spend fee (bps), protocol fallback, or None if invalid.

    Mirrors credits._record_fee_bps: the record's own top-level
    ``fee_bps`` (else ``params.fee_bps``), else ``PROTOCOL_FEE_BPS``.
    Present-but-non-finite/out-of-range fees make the record invalid.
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
    """Protocol-params recomputation of an earn's credits (None if malformed)."""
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
        hw = min(float(hardware_factor), _MAX_HARDWARE_FACTOR)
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


def _params_are_protocol(rec: dict) -> bool:
    """True if no params are recorded, or they equal the protocol constants."""
    if "params" not in rec or rec.get("params") is None:
        return True
    params = rec["params"]
    if not isinstance(params, dict):
        return False
    for key, expected in _PROTOCOL_PARAMS.items():
        value = params.get(key)
        if not _is_finite_number(value) or float(value) != float(expected):
            return False
    # No extra/missing keys beyond the protocol set.
    return set(params.keys()) == set(_PROTOCOL_PARAMS.keys())


def _verify_record_detailed(rec):
    """(ok, reason) — full per-record verification for merge replay."""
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
        if not _is_finite_number(credits) or float(credits) <= 0:
            return False, "non-finite value"
        # Hash + signer binding + signature (order preserves the
        # historical "bad hash or signature" reason for tampered rows).
        if rec.get("record_hash") != _record_hash(rec):
            return False, "bad hash or signature"
        try:
            pub = bytes.fromhex(rec.get("signer_public_key", ""))
        except Exception:
            return False, "bad hash or signature"
        derived_lab_id = lab_id_from_public_der(pub)
        if derived_lab_id != lab_id:
            return False, "lab_id does not match signer_public_key"
        signed = {k: v for k, v in rec.items() if k not in ("signature", "record_hash")}
        if not verify_json(pub, signed, rec.get("signature", "")):
            return False, "bad hash or signature"
        if not _params_are_protocol(rec):
            return False, "non-protocol params"
        if rtype == "earn":
            subject = rec.get("subject")
            if not isinstance(subject, str) or not subject:
                return False, "malformed entry"
            if subject == lab_id:
                return False, "self-issuance"
            expected = _recompute_earn_credits(rec)
            if expected is None:
                return False, "malformed entry"
            if not _credits_match(credits, expected):
                return False, "earn credits do not match recomputation"
        else:  # spend
            subject = rec.get("subject")
            # Derived signer == lab_id (checked above): require the
            # spender (subject) to be that signer.
            if subject != derived_lab_id:
                return False, "spend signer does not match subject"
            if _record_fee_bps(rec) is None:
                return False, "non-finite value"
        return True, ""
    except Exception:
        return False, "malformed entry"


def _verify_record(rec: dict) -> bool:
    ok, _reason = _verify_record_detailed(rec)
    return ok


def _derived_lab_id(signer_public_key_hex):
    """Lab id derived from a hex-encoded signer public key, else None."""
    try:
        pub = bytes.fromhex(signer_public_key_hex or "")
    except Exception:
        return None
    try:
        return lab_id_from_public_der(pub)
    except Exception:
        return None


def collect_entries(paths) -> list[dict]:
    """Read raw entries from several ledger files (no verification yet).

    Malformed JSON lines are skipped rather than bricking collection.
    """
    out: list[dict] = []
    for path in paths:
        from pathlib import Path

        p = Path(path)
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if isinstance(rec, dict):
                out.append(rec)
    return out


def merkle_root(record_hashes) -> str:
    """Merkle root over sorted record hashes (sha256 pairwise fold)."""
    level = sorted(record_hashes)
    if not level:
        return hashlib.sha256(b"").hexdigest()
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else level[i]
            nxt.append(hashlib.sha256(bytes.fromhex(left) + bytes.fromhex(right)).hexdigest())
        level = nxt
    return level[0]


def merge_entries(entries: list[dict], fee_bps: int = _PROTOCOL_FEE_BPS,
                  expiry_days: float | None = None) -> dict:
    """Deterministically replay a merged entry set.

    Returns {"balances": {lab_id: float}, "valid": [...], "invalid":
    [{"record":..., "reason":...}], "root": merkle root of valid hashes,
    "height": len(valid)}. Invalid = bad signature/hash, signer/lab-id
    binding mismatch, malformed or non-finite values, self-issuance,
    earn credits that do not match protocol-params recomputation,
    non-protocol ``params``, a forged spend (signer != subject),
    self-payment, an expired earn (when ``expiry_days`` is set), or a
    spend that overdraws at its replay position (double-spend loser).
    Every replica with the same entry set converges to the same result
    regardless of input order.

    Fees: each spend's fee is taken from the record's own ``fee_bps``
    (fallback ``PROTOCOL_FEE_BPS``); the ``fee_bps`` argument is kept
    for compatibility and echoed in the result, but does not override
    recorded fees.

    Expiry: when ``expiry_days`` is set, earns older than that many
    days relative to the maximum ``ts`` in the (verified) entry set
    are excluded as expired. Using the set's max ts as "now" keeps the
    replay deterministic — every replica holding the same set agrees.
    """
    if expiry_days is not None:
        if not _is_finite_number(expiry_days) or float(expiry_days) < 0:
            raise ValueError("expiry_days must be a finite non-negative number or None")
        expiry_days = float(expiry_days)
    seen: dict[str, dict] = {}
    invalid: list[dict] = []
    for rec in entries:
        if not isinstance(rec, dict):
            invalid.append({"record": rec, "reason": "malformed entry"})
            continue
        rh = rec.get("record_hash")
        if rh and rh in seen:
            continue
        ok, reason = _verify_record_detailed(rec)
        if not ok:
            invalid.append({"record": rec, "reason": reason})
            continue
        seen[rec["record_hash"]] = rec

    ordered = sorted(seen.values(), key=lambda r: (float(r.get("ts", 0.0)), r["record_hash"]))
    now_ts = max((float(r.get("ts", 0.0)) for r in ordered), default=None)
    balances: dict[str, float] = {}
    valid: list[dict] = []

    def credit(lab: str, amt: float) -> None:
        balances[lab] = round(balances.get(lab, 0.0) + amt, 6)

    def debit(lab: str, amt: float) -> None:
        balances[lab] = round(balances.get(lab, 0.0) - amt, 6)

    for rec in ordered:
        rtype = rec.get("type")
        subject = rec.get("subject")
        amt = float(rec.get("credits", 0) or 0)
        if rtype == "earn" and subject and amt > 0:
            if (expiry_days is not None and now_ts is not None
                    and (now_ts - float(rec.get("ts", 0.0))) > expiry_days * 86400.0):
                invalid.append({"record": rec, "reason": "expired earn"})
                continue
            credit(subject, amt)
            valid.append(rec)
        elif rtype == "spend" and subject and amt > 0:
            recipient = rec.get("credit_to")
            if recipient is not None and recipient == subject:
                invalid.append({"record": rec, "reason": "self-payment"})
                continue
            if balances.get(subject, 0.0) < amt:
                invalid.append({"record": rec, "reason": "insufficient balance (double-spend loser)"})
                continue
            debit(subject, amt)
            if recipient:
                rec_fee_bps = _record_fee_bps(rec)
                # Verified above, so rec_fee_bps is not None here.
                fee = amt * (rec_fee_bps or 0.0) / 10_000.0
                credit(recipient, amt - fee)
                credit(TREASURY_LAB_ID, fee)
            valid.append(rec)
        else:
            invalid.append({"record": rec, "reason": "malformed entry"})
    return {
        "balances": balances,
        "valid": valid,
        "invalid": invalid,
        "root": merkle_root([r["record_hash"] for r in valid]),
        "height": len(valid),
        "fee_bps": fee_bps,
    }


# ---------------------------------------------------------------------------
# Checkpoints, cosigning, equivocation, anchoring
# ---------------------------------------------------------------------------

def _checkpoint_core(cp: dict) -> dict:
    return {k: v for k, v in cp.items() if k not in ("signature", "cosignatures")}


def make_checkpoint(identity, merged: dict, ts: float | None = None) -> dict:
    import time

    cp = {
        "schema": _CHECKPOINT_SCHEMA,
        "lab_id": identity.lab_id,
        "height": int(merged["height"]),
        "root": merged["root"],
        "ts": float(ts) if ts is not None else time.time(),
        "cosignatures": [],
    }
    cp["signer_public_key"] = identity.public_key_der().hex()
    # Sign the core (minus signature/cosignatures) — exactly what
    # verify_checkpoint recomputes.
    cp["signature"] = identity.sign_json(_checkpoint_core(cp))
    return cp


def cosign_checkpoint(identity, checkpoint: dict) -> dict:
    """Return a copy of the checkpoint with this lab's cosignature added."""
    import copy

    cp = copy.deepcopy(checkpoint)
    # Signature covers the core (no signature/cosignatures fields yet
    # added for this signer — cosignatures are excluded from the core).
    sig = identity.sign_json(_checkpoint_core(cp))
    cp.setdefault("cosignatures", []).append({
        "lab_id": identity.lab_id,
        "signer_public_key": identity.public_key_der().hex(),
        "signature": sig,
    })
    return cp


def verify_checkpoint(checkpoint: dict, min_signers: int = 1,
                      expected_root: str | None = None) -> bool:
    """Verify issuer signature + distinct cosigners >= min_signers (issuer counts).

    The claimed ``lab_id`` of the issuer and of every cosigner must
    match the lab id derived from that signer's ``signer_public_key``;
    mismatched claims are rejected / not counted, so a signer cannot
    impersonate another lab or stuff the quorum with aliases for one
    key. Cosignatures from the same derived lab count once.
    """
    try:
        if checkpoint.get("schema") != _CHECKPOINT_SCHEMA:
            return False
        if expected_root is not None and checkpoint.get("root") != expected_root:
            return False
        core = _checkpoint_core(checkpoint)
        issuer_pub = bytes.fromhex(checkpoint.get("signer_public_key", ""))
        if lab_id_from_public_der(issuer_pub) != checkpoint.get("lab_id"):
            return False
        if not verify_json(issuer_pub, core, checkpoint.get("signature", "")):
            return False
        signers = {checkpoint.get("lab_id")}
        for cosig in checkpoint.get("cosignatures", []) or []:
            if not isinstance(cosig, dict):
                continue
            derived = _derived_lab_id(cosig.get("signer_public_key", ""))
            if derived is None or derived != cosig.get("lab_id"):
                continue
            pub = bytes.fromhex(cosig.get("signer_public_key", ""))
            if verify_json(pub, core, cosig.get("signature", "")):
                signers.add(derived)
        signers.discard(None)
        return len(signers) >= min_signers
    except Exception:
        return False


def detect_equivocation(checkpoints: list[dict]) -> list[dict]:
    """Find labs that signed two different roots at the same height.

    Returns proof bundles: {"lab_id", "height", "roots": [...],
    "checkpoints": [...]} — the pair of validly-signed checkpoints is
    self-contained evidence for slashing (docs/GOVERNANCE.md).

    Only checkpoints whose claimed ``lab_id`` matches the id derived
    from ``signer_public_key`` (and whose signature verifies) count,
    so an attacker cannot frame a victim by signing a conflicting
    checkpoint under the victim's claimed id with the attacker's key.
    """
    by_key: dict[tuple, dict[str, list[dict]]] = {}
    for cp in checkpoints:
        if not isinstance(cp, dict) or cp.get("schema") != _CHECKPOINT_SCHEMA:
            continue
        # only count checkpoints whose issuer signature verifies and
        # whose claimed lab_id is the derived signer identity
        try:
            pub = bytes.fromhex(cp.get("signer_public_key", ""))
            if lab_id_from_public_der(pub) != cp.get("lab_id"):
                continue
            if not verify_json(pub, _checkpoint_core(cp), cp.get("signature", "")):
                continue
            height = int(cp.get("height", -1))
        except Exception:
            continue
        key = (cp.get("lab_id"), height)
        by_key.setdefault(key, {}).setdefault(cp.get("root"), []).append(cp)
    proofs = []
    for (lab_id, height), roots in sorted(by_key.items()):
        if len(roots) > 1:
            proofs.append({
                "lab_id": lab_id,
                "height": height,
                "roots": sorted(roots),
                "checkpoints": [cps[0] for cps in roots.values()],
            })
    return proofs


def make_anchor(checkpoint: dict, external_ref: str) -> dict:
    """Wrap a checkpoint root with an external anchoring reference.

    ``external_ref`` is e.g. a git commit hash in the federation repo,
    or a public-chain txid. The anchor record itself is unsigned data
    pointing at a signed checkpoint — verification strength comes from
    the checkpoint signatures, not the anchor.
    """
    return {
        "schema": _ANCHOR_SCHEMA,
        "checkpoint_lab_id": checkpoint.get("lab_id"),
        "height": checkpoint.get("height"),
        "root": checkpoint.get("root"),
        "external_ref": external_ref,
    }
