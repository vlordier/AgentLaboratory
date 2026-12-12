"""Distributed replication for the credit ledger (docs/DISTRIBUTED_COMPUTE.md §3.8).

Design (no blockchain): every lab keeps its own signed hash-chained
CreditLedger segment (credits.py). Segments sync like the announcement
log (dedupe by record_hash). Global state is a *deterministic replay*:
all replicas holding the same entry set sort entries by (ts,
record_hash) and replay earn/spend rules identically, so they converge
on the same balances. A spend that would overdraw at its replay
position (e.g. a forked double-spend) is invalid on every replica —
deterministically, without consensus.

Replay verification (``merge_entries``) is delegated to
``credits.replay_entries`` — the same core replay ``CreditLedger.
balance`` uses — so a record that would not count in a local balance
cannot count merged either:

- record hash + signature must verify, and the lab id *derived* from
  ``signer_public_key`` must equal the record's claimed ``lab_id``
  (a signer cannot claim another lab's id — framing is impossible);
- earns: issuer != subject (no self-issuance), at least
  ``MIN_VERIFIERS`` distinct verifiers with valid cosignatures, a
  64-hex ``reference`` used exactly once (nullifier), amount caps and
  hardware-factor rules (token kinds 1.0; seconds kinds the class
  table for a ``passport_slug``, else <= 30), and ``credits`` must
  match recomputation from amount/work_kind/hardware_factor/
  utilization/ts under the canonical protocol constants
  (``credits.PROTOCOL_*``). A ``params`` field, when present, must
  equal those protocol constants exactly, else the record is invalid
  ("non-protocol params") — a fake genesis cannot mint extra credits;
- spends: the derived signer must equal ``subject`` (the spender);
  the fee is always the protocol constant ``PROTOCOL_FEE_BPS`` — a
  record's own ``fee_bps`` is ignored on replay, so fee avoidance
  cannot be crafted in;
- lots are FIFO with expiry (see credits.replay_entries): spends
  consume the oldest unexpired lots, and unspent lots older than
  ``expiry_days`` at the evaluation time drop out of the balances.
  Evaluation time is ``replay_now`` when given, else the maximum ts
  in the entry set (deterministic for a fixed set);
- all amount/credit/ts values must be finite.

Finality (``finalized_record_hashes``): when a finalized hash set is
provided, the returned balances/``valid`` are the *settlement-grade*
view — spend/treasury_spend records whose hash is not in the set do
not debit and are not in ``valid``; those that would have been valid
in the full replay are returned as ``pending_spends`` instead. With
the default ``finalized_record_hashes=None`` every valid spend
settles (compatibility behaviour) and ``pending_spends`` is empty.

Accountability instead of consensus:

- **Checkpoints** — labs periodically sign (height, merkle_root) over
  their merged view and *cosign* each other's (transparency-log style
  witnessing). A quorum of distinct cosigners (``verify_checkpoint``
  defaults to 2 signers) makes a checkpoint hard to rewrite
  retroactively. Claimed lab ids are always checked against the id
  derived from the signer's public key, and ``cosign_checkpoint``
  refuses to blindly cosign a root other than ``expected_root``.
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
    PROTOCOL_EXPIRY_DAYS,
    PROTOCOL_FEE_BPS,
    PROTOCOL_GENESIS_TS,
    PROTOCOL_TAU_DAYS,
    TREASURY_LAB_ID,
    WORK_UNIT_SIZES,
    epoch_multiplier,
    market_multiplier,
    replay_entries,
)
from credits import _verify_record_detailed as _credits_verify_detailed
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
_ENTRY_TYPES = {"earn", "spend", "treasury_spend"}
_SPEND_TYPES = {"spend", "treasury_spend"}
_MAX_HARDWARE_FACTOR = 30.0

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
    """Legacy helper: recorded spend fee, protocol fallback, or None.

    Retained for compatibility only — merge replay ignores recorded
    fees and always applies ``PROTOCOL_FEE_BPS``.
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
    return set(params.keys()) == set(_PROTOCOL_PARAMS.keys())


def _verify_record_detailed(rec):
    """(ok, reason) — stateless per-record verification via credits core."""
    return _credits_verify_detailed(rec)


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


def merge_entries(entries: list[dict], fee_bps: int = PROTOCOL_FEE_BPS,
                  expiry_days: float | None = PROTOCOL_EXPIRY_DAYS,
                  replay_now: float | None = None,
                  finalized_record_hashes=None) -> dict:
    """Deterministically replay a merged entry set via credits.replay_entries.

    Returns {"balances": {lab_id: float}, "valid": [...], "invalid":
    [{"record":..., "reason":...}], "root": merkle root of valid hashes,
    "height": len(valid), "fee_bps": PROTOCOL_FEE_BPS,
    "pending_spends": [...]}. Invalid = bad signature/hash, signer/lab-id
    binding mismatch, malformed or non-finite values, self-issuance,
    fewer than MIN_VERIFIERS verifiers, a duplicate earn reference,
    amount-cap / hardware-factor violations, earn credits that do not
    match protocol-params recomputation, non-protocol ``params``, a
    forged spend (signer != subject), self-payment, a record
    future-dated relative to ``replay_now`` ("future-dated"), or a
    spend that overdraws unexpired FIFO lots at its replay position
    (double-spend loser). Every replica with the same entry set
    converges to the same result regardless of input order.

    Fees: always the protocol constant ``PROTOCOL_FEE_BPS``. The
    ``fee_bps`` argument is a legacy parameter kept for compatibility
    and is ignored (recorded fees are ignored too); the result's
    ``fee_bps`` reports the protocol constant actually applied.

    Expiry: FIFO lots (see credits.replay_entries). The evaluation
    time for dropping expired unspent lots is ``replay_now`` when
    given, otherwise the maximum ts in the verified entry set —
    deterministic for a fixed set. ``expiry_days=None`` disables
    expiry. When ``replay_now`` is given, records with ts greater
    than ``replay_now + 300`` are invalid ("future-dated") and never
    replayed.

    Finality: when ``finalized_record_hashes`` is provided, only
    spend/treasury_spend records in that set debit in the returned
    (settlement-grade) replay; spends that are valid in the full
    replay but not finalized are excluded from ``valid``/balances
    and listed in ``pending_spends``. ``finalized_record_hashes=None``
    (default) settles every valid spend and ``pending_spends`` is [].
    """
    if replay_now is not None:
        if not _is_finite_number(replay_now):
            raise ValueError("replay_now must be a finite number or None")
        replay_now = float(replay_now)
    # Partition future-dated records (only meaningful against a
    # caller-supplied replay clock; replay_entries itself is
    # clock-free apart from the expiry evaluation time).
    future_invalid: list[dict] = []
    active: list[dict] = []
    seen_future: set[str] = set()
    for rec in entries:
        if (replay_now is not None and isinstance(rec, dict)
                and _is_finite_number(rec.get("ts"))
                and float(rec["ts"]) > replay_now + 300):
            rh = rec.get("record_hash")
            if rh and rh in seen_future:
                continue
            if rh:
                seen_future.add(rh)
            future_invalid.append({"record": rec, "reason": "future-dated"})
            continue
        active.append(rec)

    balances, valid, invalid = replay_entries(
        active, expiry_days=expiry_days, now_ts=replay_now)

    pending_spends: list[dict] = []
    if finalized_record_hashes is not None:
        finalized = set(finalized_record_hashes)
        pending_spends = [
            r for r in valid
            if r.get("type") in _SPEND_TYPES and r.get("record_hash") not in finalized
        ]
        filtered = [
            r for r in active
            if not (isinstance(r, dict)
                    and r.get("type") in _SPEND_TYPES
                    and r.get("record_hash")
                    and r["record_hash"] not in finalized)
        ]
        balances, valid, invalid_f = replay_entries(
            filtered, expiry_days=expiry_days, now_ts=replay_now)
        merged_invalid: list[dict] = list(future_invalid) + list(invalid_f)
        # Surface full-replay invalids for excluded (unfinalized)
        # spends that the filtered replay never saw.
        for item in invalid:
            rec = item.get("record")
            if not (isinstance(rec, dict) and rec.get("type") in _SPEND_TYPES):
                continue
            rh = rec.get("record_hash")
            if rh and rh in finalized:
                continue
            duplicate = any(
                existing.get("reason") == item.get("reason")
                and (existing.get("record") is rec
                     or (isinstance(existing.get("record"), dict)
                         and rh
                         and existing["record"].get("record_hash") == rh))
                for existing in merged_invalid)
            if not duplicate:
                merged_invalid.append(item)
        invalid = merged_invalid
    else:
        invalid = future_invalid + invalid

    return {
        "balances": balances,
        "valid": valid,
        "invalid": invalid,
        "root": merkle_root([r["record_hash"] for r in valid]),
        "height": len(valid),
        "fee_bps": PROTOCOL_FEE_BPS,
        "pending_spends": pending_spends,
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


def cosign_checkpoint(identity, checkpoint: dict, expected_root: str | None = None) -> dict:
    """Return a copy of the checkpoint with this lab's cosignature added.

    When ``expected_root`` is given and does not match the
    checkpoint's root, raise ValueError — blind cosigning of any
    handed-in root is exactly how rubber-stamp checkpoints form.
    """
    import copy

    if expected_root is not None and checkpoint.get("root") != expected_root:
        raise ValueError(
            "expected_root does not match checkpoint root; "
            "refusing to blindly cosign")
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


def verify_checkpoint(checkpoint: dict, min_signers: int = 2,
                      expected_root: str | None = None) -> bool:
    """Verify issuer signature + distinct cosigners >= min_signers (issuer counts).

    ``min_signers`` defaults to 2: a single-signer checkpoint is not a
    quorum checkpoint. The claimed ``lab_id`` of the issuer and of
    every cosigner must match the lab id derived from that signer's
    ``signer_public_key``; mismatched claims are rejected / not
    counted, so a signer cannot impersonate another lab or stuff the
    quorum with aliases for one key. Cosignatures from the same
    derived lab count once.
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
