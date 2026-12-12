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
  not credit itself. Earns require a non-empty ``reference`` (the
  verification artifact this earn is based on).
- Replay only counts *verified* records: schema, finite values,
  record-hash, signature, and the signer binding (the lab id derived
  from ``signer_public_key`` must equal the record's ``lab_id``; for
  spends the derived signer must equal ``subject``). Spend fees are
  replayed from the record's own ``fee_bps`` (fallback
  ``PROTOCOL_FEE_BPS``), not the replaying ledger instance's fee, so a
  fee change cannot retroactively alter past balances.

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
    "CreditLedger",
    "InsufficientCreditsError",
    "PROTOCOL_AMPLITUDE",
    "PROTOCOL_FEE_BPS",
    "PROTOCOL_GENESIS_TS",
    "PROTOCOL_TAU_DAYS",
    "TREASURY_LAB_ID",
    "WORK_UNIT_SIZES",
    "epoch_multiplier",
    "market_multiplier",
]

# Canonical protocol constants. Replay recomputes earn credits with
# these, whatever params a ledger instance was constructed with.
PROTOCOL_GENESIS_TS = 1_735_689_600
PROTOCOL_AMPLITUDE = 2.0
PROTOCOL_TAU_DAYS = 180.0
PROTOCOL_FEE_BPS = 100

TREASURY_LAB_ID = "lab:treasury"

WORK_UNIT_SIZES = {
    "inference_tokens": 1000.0,      # per 1k tokens
    "training_tokens": 1000.0,       # per 1k tokens
    "compute_seconds": 3600.0,       # per hour
    "experiment_seconds": 3600.0,    # per hour
}

_ENTRY_TYPES = {"earn", "spend"}

# Sanity bound on the hardware normalisation factor (finite values
# above this are clamped at issuance and on recomputation).
_MAX_HARDWARE_FACTOR = 1000.0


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
    """Fee (bps) recorded on a spend, or None if the value is invalid.

    Uses the record's own ``fee_bps`` (top-level, else ``params``),
    falling back to ``PROTOCOL_FEE_BPS`` for legacy records that carry
    neither. Returns a float in [0, 10000], or None when present but
    non-finite / out of range (the record is then unverified).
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
    record-supplied params) and the same hardware-factor clamp as
    issuance.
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


def _verify_credit_record(rec) -> bool:
    """Per-record verification shared by balance replay and verify_chain.

    Checks: dict shape, schema, type, finite ts/credits, record hash,
    signature, signer binding (lab id derived from signer_public_key
    equals record lab_id) and the type-specific rules (earn: no
    self-issuance + credits recompute under protocol params; spend:
    signer == subject == lab_id, no self-payment, sane recorded fee).
    Never raises.
    """
    try:
        if not isinstance(rec, dict):
            return False
        if rec.get("schema") != "agentlab-credit/1":
            return False
        rtype = rec.get("type")
        if rtype not in _ENTRY_TYPES:
            return False
        lab_id = rec.get("lab_id")
        if not isinstance(lab_id, str) or not lab_id:
            return False
        if not _is_finite_number(rec.get("ts")):
            return False
        credits = rec.get("credits")
        if not _is_finite_number(credits) or float(credits) <= 0:
            return False
        # Hash + signature over the record minus signature/record_hash.
        core = {k: v for k, v in rec.items() if k not in ("signature", "record_hash")}
        expected_hash = hashlib.sha256(canonical_json(core)).hexdigest()
        if rec.get("record_hash") != expected_hash:
            return False
        try:
            pub = bytes.fromhex(rec.get("signer_public_key", ""))
        except Exception:
            return False
        if lab_id_from_public_der(pub) != lab_id:
            return False
        if not verify_json(pub, core, rec.get("signature", "")):
            return False
        if rtype == "earn":
            subject = rec.get("subject")
            if not isinstance(subject, str) or not subject:
                return False
            if subject == lab_id:
                return False  # self-issuance
            if _recompute_earn_credits(rec) is None:
                return False
            if not _credits_match(credits, _recompute_earn_credits(rec)):
                return False
        else:  # spend
            subject = rec.get("subject")
            # Derived signer == lab_id (checked above), so this also
            # binds the spend to its signer: subject must be the signer.
            if subject != lab_id:
                return False
            recipient = rec.get("credit_to")
            if recipient is not None and recipient == subject:
                return False  # self-payment
            if _record_fee_bps(rec) is None:
                return False
        return True
    except Exception:
        return False


class CreditLedger:
    """Append-only signed JSONL credit ledger with replayed balances."""

    def __init__(self, path, genesis_ts: float | None = None,
                 amplitude: float = PROTOCOL_AMPLITUDE,
                 tau_days: float = PROTOCOL_TAU_DAYS,
                 fee_bps: int = PROTOCOL_FEE_BPS,
                 expiry_days: float | None = None):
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
        self.fee_bps = int(fee)  # 100 bps = 1% protocol fee on spends-to-a-lab
        if expiry_days is not None:
            expiry_days = _require_finite_number(expiry_days, "expiry_days")
            if expiry_days < 0:
                raise ValueError("expiry_days must be non-negative")
        self.expiry_days = expiry_days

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
        core = {k: v for k, v in rec.items() if k not in ("signature", "record_hash")}
        return hashlib.sha256(canonical_json(core)).hexdigest()

    def _verified_records(self) -> list[dict]:
        """Records passing per-record verification (see _verify_credit_record).

        Only these are replayed by ``balance``; forged, tampered,
        self-issued or credit-inflated records contribute nothing.
        """
        return [rec for rec in self._records() if _verify_credit_record(rec)]

    def _sign_and_append(self, rec: dict, identity) -> dict:
        prev = self._records()
        rec["prev_hash"] = (
            prev[-1].get("record_hash") or ("0" * 64)) if prev else "0" * 64
        # signer_public_key must be set BEFORE signing: verify_chain
        # checks the signature over the record minus signature/record_hash,
        # which includes signer_public_key.
        rec["signer_public_key"] = identity.public_key_der().hex()
        rec["signature"] = identity.sign_json(rec)
        rec["record_hash"] = self._record_hash(rec)
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec

    # -- earning ----------------------------------------------------------
    def issue_earn(self, identity, subject_lab_id: str, work_kind: str,
                   amount: float, hardware_factor: float = 1.0,
                   utilization: float | None = None, ts: float | None = None,
                   reference: str | None = None) -> dict:
        """Mint credits for verified work (issuer = verifier/lab countersigning).

        ``reference`` names the verification artifact/run hash this earn
        is based on (replication receipt, canary result, …) and is
        required: None/empty is rejected. The issuer may not credit
        itself (self-issuance is rejected).
        """
        if work_kind not in WORK_UNIT_SIZES:
            raise ValueError(f"unknown work_kind {work_kind!r}; expected one of {sorted(WORK_UNIT_SIZES)}")
        if not isinstance(subject_lab_id, str) or not subject_lab_id:
            raise ValueError("subject_lab_id must be a non-empty string")
        if subject_lab_id == identity.lab_id:
            raise ValueError(
                "self-issuance rejected: issuer cannot credit itself; "
                "a distinct verifier must countersign the earn"
            )
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("reference is required and must be a non-empty string")
        if not _is_finite_number(amount) or float(amount) <= 0:
            raise ValueError("amount must be positive and finite")
        if not _is_finite_number(hardware_factor) or float(hardware_factor) <= 0:
            raise ValueError("hardware_factor must be positive and finite")
        if utilization is not None and not _is_finite_number(utilization):
            raise ValueError("utilization must be finite when given")
        amount_f = float(amount)
        hardware_f = min(float(hardware_factor), _MAX_HARDWARE_FACTOR)
        utilization_f = None if utilization is None else float(utilization)
        ts_f = time.time() if ts is None else _require_finite_number(ts, "ts")
        em = epoch_multiplier(ts_f, self.genesis_ts, self.amplitude, self.tau_days)
        mm = market_multiplier(utilization_f)
        base = (amount_f / WORK_UNIT_SIZES[work_kind]) * hardware_f
        credits = round(base * em * mm, 6)
        rec = {
            "schema": "agentlab-credit/1",
            "type": "earn",
            "lab_id": identity.lab_id,          # issuer/verifier
            "subject": subject_lab_id,           # credited lab
            "work_kind": work_kind,
            "amount": amount_f,
            "hardware_factor": hardware_f,
            "utilization": utilization_f,
            "epoch_multiplier": round(em, 6),
            "market_multiplier": mm,
            "credits": credits,
            "reference": reference,
            "ts": ts_f,
            "params": self._params(),
        }
        return self._sign_and_append(rec, identity)

    # -- spending ---------------------------------------------------------
    def balance(self, lab_id: str, at_ts: float | None = None,
                expiry_days: float | None = None) -> float:
        """Replay verified records up to ``at_ts``; expiry_days drops old earns.

        Only verified records count (see ``_verified_records``). Spend
        fees use each record's own recorded ``fee_bps`` (fallback
        ``PROTOCOL_FEE_BPS``), not ``self.fee_bps``, so changing a
        ledger instance's fee cannot rewrite history.
        """
        if at_ts is not None:
            at_ts = _require_finite_number(at_ts, "at_ts")
        if expiry_days is not None:
            expiry_days = _require_finite_number(expiry_days, "expiry_days")
            if expiry_days < 0:
                raise ValueError("expiry_days must be non-negative")
        total = 0.0
        for rec in self._verified_records():
            ts = float(rec.get("ts", 0.0))
            if at_ts is not None and ts > at_ts:
                continue
            if expiry_days is not None and rec.get("type") == "earn" \
                    and at_ts is not None and (at_ts - ts) > expiry_days * 86400.0:
                continue
            if rec.get("type") == "earn":
                if rec.get("subject") == lab_id:
                    total += float(rec["credits"])
            elif rec.get("type") == "spend":
                amt = float(rec["credits"])
                fee_bps = _record_fee_bps(rec)
                # Verified above, so fee_bps is not None here.
                fee_fraction = (fee_bps or 0.0) / 10_000.0
                if rec.get("subject") == lab_id:
                    total -= amt
                recipient = rec.get("credit_to")
                if recipient == lab_id and recipient != rec.get("subject"):
                    total += amt - amt * fee_fraction
                if lab_id == TREASURY_LAB_ID and recipient:
                    total += amt * fee_fraction
        return round(total, 6)

    def issue_spend(self, identity, amount_credits: float,
                    credit_to: str | None = None, reason: str = "",
                    ts: float | None = None) -> dict:
        """Spend credits. Spender signs; balance must cover it at ``ts``.

        The balance check replays only verified records and applies
        this ledger's ``expiry_days`` (when set). With ``credit_to``
        (paying another lab for inference/compute) a protocol fee of
        fee_bps is taken to TREASURY_LAB_ID and that fee is recorded on
        the spend so replay uses it. Self-payment (credit_to ==
        spender) is rejected — no wash-trading credits.
        """
        if not _is_finite_number(amount_credits) or float(amount_credits) <= 0:
            raise ValueError("amount_credits must be positive and finite")
        amount_f = float(amount_credits)
        ts_f = time.time() if ts is None else _require_finite_number(ts, "ts")
        if credit_to is not None and not isinstance(credit_to, str):
            raise ValueError("credit_to must be a lab id string or None")
        if credit_to is not None and credit_to == identity.lab_id:
            raise ValueError("self-payment rejected (wash trading)")
        bal = self.balance(identity.lab_id, at_ts=ts_f,
                           expiry_days=self.expiry_days)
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

    # -- verification -----------------------------------------------------
    def read_all(self) -> list[dict]:
        return self._records()

    def verify_chain(self) -> bool:
        """Check hashes, prev-links, signatures and earn recomputation.

        Uses the same per-record verification as balance replay
        (hash + signature + signer binding + finite values + earn
        credits recomputed under protocol params), plus the prev-hash
        chain linkage. Never raises.
        """
        prev_hash = "0" * 64
        try:
            for rec in self._records():
                if rec.get("prev_hash") != prev_hash:
                    return False
                if not _verify_credit_record(rec):
                    return False
                prev_hash = rec["record_hash"]
            return True
        except Exception:
            return False
