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
    load_der_private_key,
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


def _coerce_der_bytes(value) -> bytes:
    """Accept DER bytes (or a hex string of them) and return plain bytes."""
    if isinstance(value, str):
        try:
            return bytes.fromhex(value)
        except Exception:
            return value.encode("utf-8")
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    return value


def _lab_id_from_public_der(public_der) -> str:
    """Derive ``lab:<sha256(SPKI DER)>`` for an Ed25519 public key.

    Imported lazily from :mod:`identity` when
    ``identity.lab_id_from_public_der`` is available (added in parallel);
    otherwise fall back to the identical local derivation
    ``"lab:" + sha256(der).hexdigest()`` used by ``LabIdentity.lab_id``.
    """
    der = _coerce_der_bytes(public_der)
    try:
        from identity import lab_id_from_public_der
    except Exception:
        return "lab:" + hashlib.sha256(der).hexdigest()
    try:
        return lab_id_from_public_der(der)
    except Exception:
        return "lab:" + hashlib.sha256(der).hexdigest()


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
        """Return the private key as **plaintext** PKCS8 DER.

        WARNING — plaintext key custody: anyone holding these bytes can
        decrypt every sealed envelope addressed to this identity. This
        encoding is ``NoEncryption()``; store it only encrypted at rest
        (e.g. via the encrypted-key custody in ``identity.py``) or in a
        ``0600`` file, never in a prompt, log, artifact, or repo.
        """
        from cryptography.hazmat.primitives.serialization import (
            NoEncryption,
            PrivateFormat,
        )

        return self._private_key.private_bytes(
            Encoding.DER, PrivateFormat.PKCS8, NoEncryption()
        )

    @classmethod
    def from_private_der(cls, der: bytes, name: str = "") -> "EncryptionIdentity":
        """Load an identity from PKCS8 DER or a raw 32-byte private key.

        PKCS8 DER (as produced by :meth:`private_key_der`) is tried first
        via ``load_der_private_key``; on failure the input is treated as a
        raw 32-byte X25519 private key (``from_private_bytes``), preserving
        the historical calling convention.
        """
        der = _coerce_der_bytes(der)
        try:
            key = load_der_private_key(der, password=None)
        except Exception:
            return cls(X25519PrivateKey.from_private_bytes(der), name=name)
        if not isinstance(key, X25519PrivateKey):
            raise ValueError(
                "private key is not X25519 (got "
                f"{type(key).__name__}); only X25519 encryption "
                "identities are supported"
            )
        return cls(key, name=name)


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
    """Verify a binding record against the lab's Ed25519 public key.

    As well as the signature, ``record["lab_id"]`` must equal the lab id
    derived from ``ed_public_der`` itself. Without that check an attacker
    could sign a binding with their *own* key while labelling it with a
    victim lab's id (victim-labelling forgery), and a verifier trusting
    the label would attribute the attacker's encryption key to the victim.
    """
    try:
        if record.get("schema") != _BINDING_SCHEMA:
            return False
        if record.get("lab_id") != _lab_id_from_public_der(ed_public_der):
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

def _sealed_aad(sender_lab_id, fingerprints) -> bytes:
    """Additional authenticated data for both AES-GCM layers (seal/open).

    Binds the payload ciphertext and every wrapped content key to the
    envelope schema, the claimed sender lab id, and the ordered list of
    recipient fingerprints — tampering with any of them fails GCM
    authentication even before any (optional) sender signature is checked.
    """
    return canonical_json({
        "schema": _SEALED_SCHEMA,
        "sender_lab_id": sender_lab_id,
        "fingerprints": list(fingerprints),
    })


def _envelope_core(sender_lab_id, fingerprints, nonce_b64, ciphertext_b64) -> dict:
    """Canonical signed core of a sealed envelope.

    This exact dict (signature and signer key excluded) is what a sender
    signs with ``sign_json`` when ``sender_identity`` is given:

        {"schema": ..., "sender_lab_id": ..., "fingerprints": [...],
         "nonce": <b64>, "ciphertext": <b64>}

    ``fingerprints`` is the recipient fingerprints list, in envelope
    ``recipients`` order. Ephemeral/wrapped-key material is deliberately
    not part of the signed core; it is authenticated by the AES-GCM AAD
    (see :func:`_sealed_aad`) instead.
    """
    return {
        "schema": _SEALED_SCHEMA,
        "sender_lab_id": sender_lab_id,
        "fingerprints": list(fingerprints),
        "nonce": nonce_b64,
        "ciphertext": ciphertext_b64,
    }


def seal(payload: bytes, recipients: list[tuple[str, bytes]],
         sender_lab_id: str | None = None, sender_identity=None) -> dict:
    """Encrypt ``payload`` for one or more recipient labs.

    ``recipients`` is a list of ``(lab_id, x25519_public_der)``. Returns a
    JSON-serializable envelope; only envelope holders whose fingerprint
    matches a recipient entry (key owners) can open it.

    Sender authentication (optional, recommended): pass
    ``sender_identity`` — an Ed25519 ``LabIdentity``-like object with
    ``.lab_id``, ``.sign_json(obj)`` and ``.public_key_der()``. When given,
    ``sender_lab_id`` is *derived* from that identity (any passed
    ``sender_lab_id`` is ignored/overridden, so a sender cannot label an
    envelope with another lab's id), and the envelope gains ``signature``
    (hex, from ``sign_json``) and ``signer_public_key`` (hex SPKI DER)
    fields over the canonical core in :func:`_envelope_core`.

    When ``sender_identity`` is None the envelope is *unauthenticated*:
    ``sender_lab_id`` stays whatever (unverified) string the caller
    supplied, for backwards compatibility only. Recipients who need
    sender authentication must pass ``expected_sender_public_der`` to
    :func:`open_envelope`.

    Both AES-GCM layers (payload encryption and content-key wrapping) use
    ``_sealed_aad(sender_lab_id, fingerprints)`` as AAD, consistently in
    :func:`open_envelope`.
    """
    if not recipients:
        raise ValueError("at least one recipient required")
    if sender_identity is not None:
        derived_lab_id = sender_identity.lab_id
        if callable(derived_lab_id):  # tolerate method-style duck types
            derived_lab_id = derived_lab_id()
        effective_sender_lab_id = derived_lab_id
    else:
        effective_sender_lab_id = sender_lab_id
    fingerprints = [_fingerprint(pub_der) for _lab_id, pub_der in recipients]
    aad = _sealed_aad(effective_sender_lab_id, fingerprints)
    content_key = os.urandom(32)
    nonce = os.urandom(12)
    ciphertext = AESGCM(content_key).encrypt(nonce, payload, aad)
    wrapped = []
    for (lab_id, pub_der), fp in zip(recipients, fingerprints):
        pub = load_der_public_key(pub_der)  # SPKI DER (X25519PublicKey.from_public_bytes wants raw)
        eph = X25519PrivateKey.generate()
        shared = eph.exchange(pub)
        wrap_key = _hkdf(shared, _INFO + b":" + fp.encode())
        wrap_nonce = os.urandom(12)
        wrapped_key = AESGCM(wrap_key).encrypt(wrap_nonce, content_key, aad)
        wrapped.append({
            "lab_id": lab_id,
            "fingerprint": fp,
            "ephemeral_public_key": eph.public_key().public_bytes(
                Encoding.DER, PublicFormat.SubjectPublicKeyInfo
            ).hex(),
            "wrap_nonce": base64.b64encode(wrap_nonce).decode(),
            "wrapped_key": base64.b64encode(wrapped_key).decode(),
        })
    nonce_b64 = base64.b64encode(nonce).decode()
    ciphertext_b64 = base64.b64encode(ciphertext).decode()
    envelope = {
        "schema": _SEALED_SCHEMA,
        "sender_lab_id": effective_sender_lab_id,
        "nonce": nonce_b64,
        "ciphertext": ciphertext_b64,
        "recipients": wrapped,
    }
    if sender_identity is not None:
        core = _envelope_core(
            effective_sender_lab_id, fingerprints, nonce_b64, ciphertext_b64
        )
        signature = sender_identity.sign_json(core)
        if isinstance(signature, (bytes, bytearray)):
            raw_sig = bytes(signature)
            try:
                text_sig = raw_sig.decode("ascii")
            except UnicodeDecodeError:
                text_sig = ""
            # Hex-ascii signatures (LabIdentity.sign_json) stay as-is; any
            # other bytes are hex-encoded so verify_json can parse them.
            if text_sig and len(text_sig) % 2 == 0 and all(
                c in "0123456789abcdefABCDEF" for c in text_sig
            ):
                signature = text_sig
            else:
                signature = raw_sig.hex()
        signer_pub = sender_identity.public_key_der()
        envelope["signature"] = signature
        envelope["signer_public_key"] = (
            signer_pub if isinstance(signer_pub, str) else bytes(signer_pub).hex()
        )
    return envelope


def open_envelope(envelope: dict, enc_identity: EncryptionIdentity,
                  expected_sender_public_der: bytes | None = None) -> bytes:
    """Open a sealed envelope with the recipient's encryption identity.

    Sender authentication: if ``expected_sender_public_der`` (SPKI DER of
    the expected sender's Ed25519 key) is given, the envelope *must* carry
    a ``signature`` that verifies against that key over the canonical core
    (see :func:`_envelope_core`), any ``signer_public_key`` field must match
    the expected key, and the lab id derived from the expected key must
    equal ``envelope["sender_lab_id"]`` — unsigned or forged envelopes are
    rejected with :class:`ValueError` before any decryption.

    If no expected sender is given, a signature (when present) is *not*
    verified — backwards compatibility: legacy/unsigned envelopes still
    open, and their ``sender_lab_id`` remains unauthenticated. (Tampering
    with ``sender_lab_id``/fingerprints/ciphertext still fails AES-GCM
    AAD authentication in that mode.)
    """
    if envelope.get("schema") != _SEALED_SCHEMA:
        raise ValueError(f"not a sealed envelope: schema={envelope.get('schema')!r}")
    if expected_sender_public_der is not None:
        expected_der = _coerce_der_bytes(expected_sender_public_der)
        signature = envelope.get("signature")
        if not signature:
            raise ValueError(
                "sealed envelope is unsigned but an expected sender was "
                "supplied; refusing to open unauthenticated envelope"
            )
        signer_pub = envelope.get("signer_public_key")
        if signer_pub is not None:
            try:
                signer_der = _coerce_der_bytes(signer_pub)
            except Exception as exc:
                raise ValueError("sealed envelope signer_public_key is malformed") from exc
            if signer_der != expected_der:
                raise ValueError(
                    "sealed envelope signer_public_key does not match the "
                    "expected sender"
                )
        try:
            expected_lab_id = _lab_id_from_public_der(expected_der)
        except Exception as exc:
            raise ValueError("expected sender public key is invalid") from exc
        if expected_lab_id != envelope.get("sender_lab_id"):
            raise ValueError(
                "sealed envelope sender_lab_id does not match the expected sender"
            )
        fingerprints = [
            r.get("fingerprint") if isinstance(r, dict) else None
            for r in envelope.get("recipients", [])
        ]
        core = _envelope_core(
            envelope.get("sender_lab_id"),
            fingerprints,
            envelope.get("nonce"),
            envelope.get("ciphertext"),
        )
        if not verify_json(expected_der, core, signature):
            raise ValueError("sealed envelope signature verification failed")
    entry = next(
        (r for r in envelope.get("recipients", []) if r.get("fingerprint") == enc_identity.fingerprint),
        None,
    )
    if entry is None:
        raise ValueError("this identity is not a recipient of the envelope")
    aad = _sealed_aad(
        envelope.get("sender_lab_id"),
        [r.get("fingerprint") if isinstance(r, dict) else None
         for r in envelope.get("recipients", [])],
    )
    try:
        eph_pub = load_der_public_key(bytes.fromhex(entry["ephemeral_public_key"]))
        shared = enc_identity._private_key.exchange(eph_pub)
        wrap_key = _hkdf(shared, _INFO + b":" + enc_identity.fingerprint.encode())
        content_key = AESGCM(wrap_key).decrypt(
            base64.b64decode(entry["wrap_nonce"]),
            base64.b64decode(entry["wrapped_key"]),
            aad,
        )
        return AESGCM(content_key).decrypt(
            base64.b64decode(envelope["nonce"]),
            base64.b64decode(envelope["ciphertext"]),
            aad,
        )
    except InvalidTag as exc:
        raise ValueError("sealed envelope failed authentication (wrong key or tampered)") from exc


# ---------------------------------------------------------------------------
# Differential privacy helpers (Gaussian mechanism, sensitivity 1)
# ---------------------------------------------------------------------------

def add_gaussian_noise(values: Sequence[float], sigma: float,
                       rng: random.Random) -> list[float]:
    """Add N(0, sigma^2) noise elementwise.

    WARNING — deterministic seeds are for tests only. The caller supplies
    ``rng`` so tests can pass a seeded ``random.Random`` for reproducible
    output, but a known, fixed, or guessable seed makes the noise exactly
    reproducible: anyone who can guess the seed can subtract the noise and
    recover the un-noised values, voiding any differential-privacy
    guarantee. In production the RNG MUST be seeded from secret randomness
    (e.g. ``random.Random(secrets.randbits(256))``, or a
    ``random.SystemRandom`` instance, whose draws come from the OS CSPRNG)
    and the seed/state must never be logged or published alongside the
    noised values.
    """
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
    # PEM private-key blocks first (multi-line): -----BEGIN ... PRIVATE KEY-----
    # … -----END ... PRIVATE KEY----- (RSA/EC/OPENSSH/PKCS8, optional label words).
    re.compile(r"-----BEGIN [^-]*PRIVATE KEY-----[\s\S]*?-----END [^-]*PRIVATE KEY-----"),
    re.compile(r"-----BEGIN [^-]*PRIVATE KEY-----[^\n]*"),                   # dangling/truncated PEM header line
    # Database URLs carrying a password: scheme://user:password@host...
    re.compile(r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?)://[^\s/:@]+:[^\s/@]+@[^\s]+", re.IGNORECASE),
    re.compile(r"\beyJ[A-Za-z0-9_\-]+={0,2}\.[A-Za-z0-9_\-]+={0,2}\.[A-Za-z0-9_\-]+={0,2}"),  # JWTs (header.payload.signature)
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"),                                # Anthropic keys
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),                                    # OpenAI-style keys
    re.compile(r"AIza[0-9A-Za-z_\-]{6,}"),                                   # Google API keys
    re.compile(r"xox[baprs]-[A-Za-z0-9\-]{6,}"),                             # Slack tokens (xoxb-, xoxp-, …)
    re.compile(r"(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{8,}"),                   # GitHub tokens
    re.compile(r"github_pat_[A-Za-z0-9_]{8,}"),                             # GitHub fine-grained PATs
    re.compile(r"AKIA[0-9A-Z]{12,}"),                                       # AWS access key ids
    re.compile(r"Bearer\s+[A-Za-z0-9_\-\.=]+", re.IGNORECASE),              # bearer tokens
    # Key=value assignments for credential-looking names, incl. AWS-style
    # aws_secret_access_key = <40-char base64-ish secret> and generic
    # secret_key/access_key (extends the previous password/secret/api_key set).
    re.compile(
        r"[A-Za-z0-9_\-]*(?:aws[_-]?secret(?:[_-]?access[_-]?key)?|secret[_-]?access[_-]?key"
        r"|client[_-]?secret|private[_-]?key|secret[_-]?key|access[_-]?key|api[_-]?key|auth[_-]?token"
        r"|password|passwd|secret)[A-Za-z0-9_\-]*\s*[:=]\s*\S+",
        re.IGNORECASE,
    ),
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
