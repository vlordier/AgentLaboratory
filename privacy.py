"""Privacy primitives: sealed artifacts, DP noise, prompt redaction.

Implements the mechanisms specified in docs/PRIVACY.md:

- **Sealed artifacts** — payloads encrypted to recipient labs' X25519
  keys (ephemeral ECDH -> HKDF -> AES-GCM, content-key wrapped per
  recipient) *before* pinning/sharing, so storage nodes and mirrors
  only ever hold ciphertext. Encryption keys are bound to the Ed25519
  lab identity (identity.py) by a signed binding record.
- **Differential-privacy helpers** — Gaussian noise addition for
  training deltas/gradients plus the classic (epsilon, delta) Gaussian
  mechanism calibration (sensitivity 1). Full DP-SGD training is
  Opacus' job (see docs/PRIVACY.md); this is the small, auditable core.
- **Prompt redaction** — strip obvious secrets from prompts before they
  leave the node for a remote inference tier.

Threat model and tier rules: docs/PRIVACY.md. This module never sees
network or storage; it transforms bytes in memory only.
"""

from __future__ import annotations

import base64
import hashlib
import math
import os
import random
import re
from typing import Sequence

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
    load_der_public_key,
)

try:
    from identity import canonical_json, verify_json
except Exception:  # pragma: no cover
    import json as _json

    def canonical_json(obj) -> bytes:  # type: ignore[no-redef]
        return _json.dumps(obj, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False).encode()

    def verify_json(pub_der, obj, sig):  # type: ignore[no-redef]
        return False

__all__ = [
    "EncryptionIdentity",
    "generate_encryption_identity",
    "make_binding",
    "verify_binding",
    "seal",
    "open_envelope",
    "add_gaussian_noise",
    "gaussian_epsilon",
    "noise_for_epsilon",
    "redact_secrets",
]

_SEALED_SCHEMA = "agentlab-sealed/1"
_BINDING_SCHEMA = "agentlab-enc-binding/1"
_INFO = b"agentlab-sealed/1"


def _fingerprint(public_der: bytes) -> str:
    return hashlib.sha256(public_der).hexdigest()


def _hkdf(shared: bytes, info: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(shared)


# ---------------------------------------------------------------------------
# Encryption identity (X25519), bound to the Ed25519 lab identity
# ---------------------------------------------------------------------------

class EncryptionIdentity:
    """An X25519 keypair for receiving sealed payloads."""

    def __init__(self, private_key: X25519PrivateKey, name: str = ""):
        self._private_key = private_key
        self.name = name

    @property
    def fingerprint(self) -> str:
        return _fingerprint(self.public_key_der())

    def public_key_der(self) -> bytes:
        return self._private_key.public_key().public_bytes(
            Encoding.DER, PublicFormat.SubjectPublicKeyInfo
        )

    def private_key_der(self) -> bytes:
        from cryptography.hazmat.primitives.serialization import (
            NoEncryption,
            PrivateFormat,
        )

        return self._private_key.private_bytes(
            Encoding.DER, PrivateFormat.PKCS8, NoEncryption()
        )

    @classmethod
    def from_private_der(cls, der: bytes, name: str = "") -> "EncryptionIdentity":
        return cls(X25519PrivateKey.from_private_bytes(der), name=name)


def generate_encryption_identity(name: str = "") -> EncryptionIdentity:
    return EncryptionIdentity(X25519PrivateKey.generate(), name=name)


def make_binding(ed_identity, enc_identity: EncryptionIdentity) -> dict:
    """Signed record tying an encryption key to an Ed25519 lab identity."""
    rec = {
        "schema": _BINDING_SCHEMA,
        "lab_id": ed_identity.lab_id,
        "encryption_public_key": enc_identity.public_key_der().hex(),
        "fingerprint": enc_identity.fingerprint,
    }
    rec["signature"] = ed_identity.sign_json(rec)
    return rec


def verify_binding(ed_public_der: bytes, record: dict) -> bool:
    """Verify a binding record against the lab's Ed25519 public key."""
    try:
        if record.get("schema") != _BINDING_SCHEMA:
            return False
        signed = {k: v for k, v in record.items() if k != "signature"}
        if _fingerprint(bytes.fromhex(record["encryption_public_key"])) != record.get("fingerprint"):
            return False
        return bool(verify_json(ed_public_der, signed, record.get("signature", "")))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Sealing: content key wrapped per recipient (X25519 ECDH -> HKDF -> AES-GCM)
# ---------------------------------------------------------------------------

def seal(payload: bytes, recipients: list[tuple[str, bytes]],
         sender_lab_id: str | None = None) -> dict:
    """Encrypt ``payload`` for one or more recipient labs.

    ``recipients`` is a list of ``(lab_id, x25519_public_der)``. Returns a
    JSON-serializable envelope; only envelope holders whose fingerprint
    matches a recipient entry (key owners) can open it.
    """
    if not recipients:
        raise ValueError("at least one recipient required")
    content_key = os.urandom(32)
    nonce = os.urandom(12)
    ciphertext = AESGCM(content_key).encrypt(nonce, payload, _INFO)
    wrapped = []
    for lab_id, pub_der in recipients:
        pub = load_der_public_key(pub_der)  # SPKI DER (X25519PublicKey.from_public_bytes wants raw)
        eph = X25519PrivateKey.generate()
        shared = eph.exchange(pub)
        fp = _fingerprint(pub_der)
        wrap_key = _hkdf(shared, _INFO + b":" + fp.encode())
        wrap_nonce = os.urandom(12)
        wrapped_key = AESGCM(wrap_key).encrypt(wrap_nonce, content_key, _INFO)
        wrapped.append({
            "lab_id": lab_id,
            "fingerprint": fp,
            "ephemeral_public_key": eph.public_key().public_bytes(
                Encoding.DER, PublicFormat.SubjectPublicKeyInfo
            ).hex(),
            "wrap_nonce": base64.b64encode(wrap_nonce).decode(),
            "wrapped_key": base64.b64encode(wrapped_key).decode(),
        })
    return {
        "schema": _SEALED_SCHEMA,
        "sender_lab_id": sender_lab_id,
        "nonce": base64.b64encode(nonce).decode(),
        "ciphertext": base64.b64encode(ciphertext).decode(),
        "recipients": wrapped,
    }


def open_envelope(envelope: dict, enc_identity: EncryptionIdentity) -> bytes:
    """Open a sealed envelope with the recipient's encryption identity."""
    if envelope.get("schema") != _SEALED_SCHEMA:
        raise ValueError(f"not a sealed envelope: schema={envelope.get('schema')!r}")
    entry = next(
        (r for r in envelope.get("recipients", []) if r.get("fingerprint") == enc_identity.fingerprint),
        None,
    )
    if entry is None:
        raise ValueError("this identity is not a recipient of the envelope")
    try:
        eph_pub = load_der_public_key(bytes.fromhex(entry["ephemeral_public_key"]))
        shared = enc_identity._private_key.exchange(eph_pub)
        wrap_key = _hkdf(shared, _INFO + b":" + enc_identity.fingerprint.encode())
        content_key = AESGCM(wrap_key).decrypt(
            base64.b64decode(entry["wrap_nonce"]),
            base64.b64decode(entry["wrapped_key"]),
            _INFO,
        )
        return AESGCM(content_key).decrypt(
            base64.b64decode(envelope["nonce"]),
            base64.b64decode(envelope["ciphertext"]),
            _INFO,
        )
    except InvalidTag as exc:
        raise ValueError("sealed envelope failed authentication (wrong key or tampered)") from exc


# ---------------------------------------------------------------------------
# Differential privacy helpers (Gaussian mechanism, sensitivity 1)
# ---------------------------------------------------------------------------

def add_gaussian_noise(values: Sequence[float], sigma: float,
                       rng: random.Random) -> list[float]:
    """Add N(0, sigma^2) noise elementwise. Pass a seeded Random for tests."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return [float(v) + rng.gauss(0.0, sigma) for v in values]


def gaussian_epsilon(sigma: float, delta: float = 1e-5) -> float:
    """Epsilon of the one-shot Gaussian mechanism (sensitivity 1).

    epsilon = sqrt(2 * ln(1.25 / delta)) / sigma — the classic textbook
    bound; composition over steps needs an accountant (use Opacus for
    DP-SGD training runs, docs/PRIVACY.md).
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must be in (0, 1)")
    return math.sqrt(2.0 * math.log(1.25 / delta)) / sigma


def noise_for_epsilon(epsilon: float, delta: float = 1e-5) -> float:
    """Inverse of gaussian_epsilon."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must be in (0, 1)")
    return math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon


# ---------------------------------------------------------------------------
# Prompt redaction (client-side, before any remote inference tier)
# ---------------------------------------------------------------------------

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),                                   # OpenAI-style keys
    re.compile(r"(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{8,}"),                   # GitHub tokens
    re.compile(r"github_pat_[A-Za-z0-9_]{8,}"),                             # GitHub fine-grained PATs
    re.compile(r"AKIA[0-9A-Z]{12,}"),                                       # AWS access key ids
    re.compile(r"Bearer\s+[A-Za-z0-9_\-\.=]+", re.IGNORECASE),              # bearer tokens
    re.compile(r"\b(password|passwd|secret|api[_-]?key)\s*[:=]\s*\S+", re.IGNORECASE),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),      # emails
]


def redact_secrets(text: str) -> tuple[str, int]:
    """Replace obvious secrets in ``text``; returns (cleaned, n_replacements).

    Deliberately conservative pattern list — this is a seatbelt for
    accidental leakage into remote prompts, not a DLP system. Callers
    route anything still sensitive to local-only tiers (PRIVACY.md).
    """
    count = 0
    out = text
    for pat in _SECRET_PATTERNS:
        out, n = pat.subn("[REDACTED]", out)
        count += n
    return out, count
