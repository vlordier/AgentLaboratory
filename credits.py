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

try:  # identity ships canonical_json; keep a local identical fallback.
    from identity import canonical_json, verify_json
except Exception:  # pragma: no cover - identity module always present in repo
    def canonical_json(obj) -> bytes:  # type: ignore[no-redef]
        return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False).encode()

    def verify_json(pub_der, obj, sig):  # type: ignore[no-redef]
        return False

__all__ = [
    "CreditLedger",
    "InsufficientCreditsError",
    "TREASURY_LAB_ID",
    "WORK_UNIT_SIZES",
    "epoch_multiplier",
    "market_multiplier",
]

TREASURY_LAB_ID = "lab:treasury"

WORK_UNIT_SIZES = {
    "inference_tokens": 1000.0,      # per 1k tokens
    "training_tokens": 1000.0,       # per 1k tokens
    "compute_seconds": 3600.0,       # per hour
    "experiment_seconds": 3600.0,    # per hour
}

_ENTRY_TYPES = {"earn", "spend"}


class InsufficientCreditsError(Exception):
    """Raised when a spend exceeds the lab's replayed balance."""


def epoch_multiplier(ts: float, genesis_ts: float,
                     amplitude: float = 2.0, tau_days: float = 180.0) -> float:
    """Early-provider multiplier: 3.0 at genesis decaying to 1.0.

    amplitude=2, tau=180d -> genesis 3.0x, +180d ~1.74x, +360d ~1.27x,
    +720d ~1.04x. Earlier compute mints strictly more per unit work.
    """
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
    u = min(1.0, max(0.0, float(utilization)))
    return round(0.5 + 1.5 * u, 6)


class CreditLedger:
    """Append-only signed JSONL credit ledger with replayed balances."""

    def __init__(self, path, genesis_ts: float | None = None,
                 amplitude: float = 2.0, tau_days: float = 180.0,
                 fee_bps: int = 100):
        from pathlib import Path

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.genesis_ts = float(genesis_ts) if genesis_ts is not None else time.time()
        self.amplitude = float(amplitude)
        self.tau_days = float(tau_days)
        self.fee_bps = int(fee_bps)  # 100 bps = 1% protocol fee on spends-to-a-lab

    # -- internal helpers -------------------------------------------------
    def _records(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows = []
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows

    @staticmethod
    def _record_hash(rec: dict) -> str:
        core = {k: v for k, v in rec.items() if k not in ("signature", "record_hash")}
        return hashlib.sha256(canonical_json(core)).hexdigest()

    def _sign_and_append(self, rec: dict, identity) -> dict:
        prev = self._records()
        rec["prev_hash"] = prev[-1]["record_hash"] if prev else "0" * 64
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

        ``reference`` optionally names the verification artifact/run hash
        this earn is based on (replication receipt, canary result, …).
        """
        if work_kind not in WORK_UNIT_SIZES:
            raise ValueError(f"unknown work_kind {work_kind!r}; expected one of {sorted(WORK_UNIT_SIZES)}")
        if amount <= 0:
            raise ValueError("amount must be positive")
        if hardware_factor <= 0:
            raise ValueError("hardware_factor must be positive")
        ts = float(ts) if ts is not None else time.time()
        em = epoch_multiplier(ts, self.genesis_ts, self.amplitude, self.tau_days)
        mm = market_multiplier(utilization)
        base = (float(amount) / WORK_UNIT_SIZES[work_kind]) * float(hardware_factor)
        credits = round(base * em * mm, 6)
        rec = {
            "schema": "agentlab-credit/1",
            "type": "earn",
            "lab_id": identity.lab_id,          # issuer/verifier
            "subject": subject_lab_id,           # credited lab
            "work_kind": work_kind,
            "amount": float(amount),
            "hardware_factor": float(hardware_factor),
            "utilization": utilization,
            "epoch_multiplier": round(em, 6),
            "market_multiplier": mm,
            "credits": credits,
            "reference": reference,
            "ts": ts,
        }
        return self._sign_and_append(rec, identity)

    # -- spending ---------------------------------------------------------
    def balance(self, lab_id: str, at_ts: float | None = None,
                expiry_days: float | None = None) -> float:
        """Replay the ledger up to ``at_ts``; expiry_days drops old earns."""
        total = 0.0
        for rec in self._records():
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
                if rec.get("subject") == lab_id:
                    total -= amt
                recipient = rec.get("credit_to")
                if recipient == lab_id and recipient != rec.get("subject"):
                    fee = amt * self.fee_bps / 10_000.0
                    total += amt - fee
                if lab_id == TREASURY_LAB_ID and recipient:
                    total += amt * self.fee_bps / 10_000.0
        return round(total, 6)

    def issue_spend(self, identity, amount_credits: float,
                    credit_to: str | None = None, reason: str = "",
                    ts: float | None = None) -> dict:
        """Spend credits. Spender signs; balance must cover it at ``ts``.

        With ``credit_to`` (paying another lab for inference/compute) a
        protocol fee of fee_bps is taken to TREASURY_LAB_ID. Self-payment
        (credit_to == spender) is rejected — no wash-trading credits.
        """
        if amount_credits <= 0:
            raise ValueError("amount_credits must be positive")
        ts = float(ts) if ts is not None else time.time()
        if credit_to is not None and credit_to == identity.lab_id:
            raise ValueError("self-payment rejected (wash trading)")
        bal = self.balance(identity.lab_id, at_ts=ts)
        if bal < amount_credits:
            raise InsufficientCreditsError(
                f"{identity.lab_id} balance {bal} < spend {amount_credits}")
        rec = {
            "schema": "agentlab-credit/1",
            "type": "spend",
            "lab_id": identity.lab_id,
            "subject": identity.lab_id,          # spender
            "credits": round(float(amount_credits), 6),
            "credit_to": credit_to,
            "reason": reason,
            "ts": ts,
        }
        return self._sign_and_append(rec, identity)

    # -- verification -----------------------------------------------------
    def read_all(self) -> list[dict]:
        return self._records()

    def verify_chain(self) -> bool:
        """Check hashes, prev-links, signatures. Never raises."""
        prev_hash = "0" * 64
        try:
            for rec in self._records():
                if rec.get("prev_hash") != prev_hash:
                    return False
                if rec.get("record_hash") != self._record_hash(rec):
                    return False
                try:
                    pub = bytes.fromhex(rec.get("signer_public_key", ""))
                except ValueError:
                    return False
                signed = {k: v for k, v in rec.items() if k not in ("signature", "record_hash")}
                if not verify_json(pub, signed, rec.get("signature", "")):
                    return False
                prev_hash = rec["record_hash"]
            return True
        except Exception:
            return False
