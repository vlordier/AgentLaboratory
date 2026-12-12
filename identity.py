"""Lab / node identity based on Ed25519 keys.

Public contract (other modules code against this):

- ``canonical_json(obj) -> bytes``
- ``LabIdentity`` with ``name``, ``lab_id``, ``public_key_der()``,
  ``public_key_pem()``, ``sign_bytes(data)`` and ``sign_json(obj)``
- ``generate_identity(name)``
- ``identity_from_private_pem(pem_bytes, passphrase=None)``
- ``identity_from_private_der(der, passphrase=None)``
- ``verify_bytes(public_der, data, signature_hex)`` (never raises)
- ``verify_json(public_der, obj, signature_hex)``
- ``save_identity(...)`` / ``load_identity(...)``
- ``export_encrypted(...)`` / ``import_encrypted(...)``

``lab_id`` is ``"lab:" + sha256(SPKI DER public key).hexdigest()`` and is
therefore deterministic for a given key.

Encrypted export blob format::

    b"AGLAB1" + salt(16 bytes) + nonce(12 bytes) + ciphertext

where ``ciphertext`` is AES-256-GCM (tag appended by the library) over the
PKCS8 DER encoding (``NoEncryption``) of the private key, using a 32-byte
key derived with PBKDF2-HMAC-SHA256 (200,000 iterations) from the passphrase
and the random salt.

All cryptography errors caused by a bad passphrase or corrupt data are
wrapped in :class:`ValueError` with a clear message.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.serialization import (
    BestAvailableEncryption,
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

__all__ = [
    "LabIdentity",
    "canonical_json",
    "export_encrypted",
    "generate_identity",
    "identity_from_private_der",
    "identity_from_private_pem",
    "import_encrypted",
    "load_identity",
    "save_identity",
    "verify_bytes",
    "verify_json",
]

_EXPORT_MAGIC = b"AGLAB1"
_EXPORT_SALT_LEN = 16
_EXPORT_NONCE_LEN = 12
_EXPORT_ITERATIONS = 200_000
_EXPORT_KEY_LEN = 32
# Minimum AES-GCM ciphertext size is the 16-byte authentication tag.
_EXPORT_MIN_LEN = (
    len(_EXPORT_MAGIC) + _EXPORT_SALT_LEN + _EXPORT_NONCE_LEN + 16
)


def canonical_json(obj: dict) -> bytes:
    """Return the canonical JSON encoding of ``obj`` as UTF-8 bytes.

    Exactly ``json.dumps(obj, sort_keys=True, separators=(",", ":"),
    ensure_ascii=False).encode()`` so that key order in the source mapping
    never affects the encoding (and therefore signatures).
    """
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()


def _passphrase_to_bytes(
    passphrase: str | bytes | bytearray | None,
    *,
    context: str = "passphrase",
) -> bytes | None:
    """Normalise a passphrase to bytes (``None`` stays ``None``)."""
    if passphrase is None:
        return None
    if isinstance(passphrase, str):
        return passphrase.encode("utf-8")
    if isinstance(passphrase, (bytes, bytearray)):
        return bytes(passphrase)
    raise ValueError(
        f"{context} must be str, bytes or None, got {type(passphrase).__name__}"
    )


class LabIdentity:
    """An Ed25519 lab/node identity.

    Attributes:
        name: Human-readable name (may be ``""`` when loaded from a key
            file, which does not store names).

    The private key is kept in the private ``_private_key`` attribute and
    is never exposed through the public API; use :func:`save_identity` or
    :func:`export_encrypted` for key custody.

    Prefer creating identities via :func:`generate_identity`,
    :func:`identity_from_private_pem`/:func:`identity_from_private_der`,
    :func:`load_identity` or :func:`import_encrypted`. Direct construction
    also accepts ``LabIdentity(name, private_key)`` or
    ``LabIdentity(private_key, name="...")``.
    """

    name: str

    def __init__(
        self,
        name_or_private_key: str | Ed25519PrivateKey | None = None,
        private_key: Ed25519PrivateKey | str | None = None,
        *,
        name: str | None = None,
    ) -> None:
        resolved_name: str | None = None
        resolved_key = None
        for arg in (name_or_private_key, private_key):
            if arg is None:
                continue
            if isinstance(arg, str):
                resolved_name = arg
            else:
                # Anything else is treated as a key candidate and
                # validated below, so wrong key types get a clear error.
                resolved_key = arg
        if name is not None:
            if isinstance(name, str):
                resolved_name = name
            else:
                raise ValueError(
                    f"identity name must be str, got {type(name).__name__}"
                )
        if resolved_key is None:
            raise ValueError(
                "LabIdentity requires an Ed25519 private key; use "
                "generate_identity() or identity_from_private_pem()"
            )
        if not isinstance(resolved_key, Ed25519PrivateKey):
            raise ValueError(
                "LabIdentity requires an Ed25519 private key, got "
                f"{type(resolved_key).__name__}"
            )
        self.name = "" if resolved_name is None else resolved_name
        self._private_key: Ed25519PrivateKey = resolved_key

    # -- identification -------------------------------------------------

    def public_key_der(self) -> bytes:
        """Return the SubjectPublicKeyInfo DER encoding of the public key."""
        return self._private_key.public_key().public_bytes(
            Encoding.DER, PublicFormat.SubjectPublicKeyInfo
        )

    def public_key_pem(self) -> bytes:
        """Return the SubjectPublicKeyInfo PEM encoding of the public key."""
        return self._private_key.public_key().public_bytes(
            Encoding.PEM, PublicFormat.SubjectPublicKeyInfo
        )

    @property
    def lab_id(self) -> str:
        """Deterministic identity: ``"lab:" + sha256(SPKI DER).hexdigest()``."""
        return "lab:" + hashlib.sha256(self.public_key_der()).hexdigest()

    # -- signing ----------------------------------------------------------

    def sign_bytes(self, data: bytes) -> str:
        """Sign ``data`` and return the signature as a hex string."""
        if isinstance(data, (bytearray, memoryview)):
            data = bytes(data)
        if not isinstance(data, bytes):
            raise TypeError(
                f"data must be bytes, got {type(data).__name__}"
            )
        return self._private_key.sign(data).hex()

    def sign_json(self, obj: dict) -> str:
        """Sign ``canonical_json(obj)``; return the signature as hex."""
        return self.sign_bytes(canonical_json(obj))

    # -- dunder -----------------------------------------------------------

    def __repr__(self) -> str:  # never leaks private key material
        return f"LabIdentity(name={self.name!r}, lab_id={self.lab_id!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LabIdentity):
            return NotImplemented
        return self.public_key_der() == other.public_key_der()

    def __hash__(self) -> int:
        return hash(self.lab_id)


def generate_identity(name: str) -> LabIdentity:
    """Generate a fresh Ed25519 identity called ``name``."""
    if not isinstance(name, str):
        raise ValueError(f"name must be str, got {type(name).__name__}")
    return LabIdentity(name, Ed25519PrivateKey.generate())


def _identity_from_loaded_key(key: object) -> LabIdentity:
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError(
            "private key is not Ed25519 (got "
            f"{type(key).__name__}); only Ed25519 identities are supported"
        )
    return LabIdentity("", key)


def identity_from_private_pem(
    pem_bytes: bytes, passphrase: bytes | str | None = None
) -> LabIdentity:
    """Load an identity from a PKCS8 PEM private key.

    ``passphrase`` (bytes or str) is required if the PEM is encrypted.
    The returned identity's ``name`` is ``""`` (PEM stores no name).
    Raises :class:`ValueError` on a bad passphrase or corrupt data.
    """
    if isinstance(pem_bytes, str):
        pem_bytes = pem_bytes.encode("utf-8")
    if isinstance(pem_bytes, (bytearray, memoryview)):
        pem_bytes = bytes(pem_bytes)
    if not isinstance(pem_bytes, bytes):
        raise ValueError(
            f"pem_bytes must be bytes, got {type(pem_bytes).__name__}"
        )
    password = _passphrase_to_bytes(passphrase)
    try:
        key = serialization.load_pem_private_key(pem_bytes, password=password)
    except Exception as exc:  # cryptography raises several error types
        raise ValueError(
            "invalid private key PEM (corrupt data or bad passphrase): "
            f"{exc}"
        ) from exc
    return _identity_from_loaded_key(key)


def identity_from_private_der(
    der: bytes, passphrase: bytes | str | None = None
) -> LabIdentity:
    """Load an identity from a PKCS8 DER private key.

    ``passphrase`` (bytes or str) is required if the DER is encrypted.
    The returned identity's ``name`` is ``""``.
    Raises :class:`ValueError` on a bad passphrase or corrupt data.
    """
    if isinstance(der, str):
        der = der.encode("utf-8")
    if isinstance(der, (bytearray, memoryview)):
        der = bytes(der)
    if not isinstance(der, bytes):
        raise ValueError(f"der must be bytes, got {type(der).__name__}")
    password = _passphrase_to_bytes(passphrase)
    try:
        key = serialization.load_der_private_key(der, password=password)
    except Exception as exc:
        raise ValueError(
            "invalid private key DER (corrupt data or bad passphrase): "
            f"{exc}"
        ) from exc
    return _identity_from_loaded_key(key)


def _load_public_key(public_der: object):
    """Load a public key from SPKI DER (PEM accepted as a fallback)."""
    if hasattr(public_der, "verify"):
        return public_der  # already a cryptography public key object
    if isinstance(public_der, str):
        public_der = public_der.encode("utf-8")
    if isinstance(public_der, (bytearray, memoryview)):
        public_der = bytes(public_der)
    if not isinstance(public_der, bytes):
        raise ValueError(
            f"public key must be bytes, got {type(public_der).__name__}"
        )
    try:
        return serialization.load_der_public_key(public_der)
    except Exception:
        # Fall back to PEM so callers passing public_key_pem() output
        # still verify; DER remains the documented format.
        return serialization.load_pem_public_key(public_der)


def verify_bytes(
    public_der: bytes, data: bytes, signature_hex: str
) -> bool:
    """Verify a hex Ed25519 signature over ``data``. Never raises.

    Returns ``False`` for a corrupt/invalid public key, a malformed
    signature, an invalid signature, or any other failure.
    """
    try:
        if isinstance(data, (bytearray, memoryview)):
            data = bytes(data)
        if not isinstance(data, bytes):
            return False
        if isinstance(signature_hex, (bytes, bytearray)):
            signature_hex = bytes(signature_hex).decode("ascii")
        if not isinstance(signature_hex, str):
            return False
        signature = bytes.fromhex(signature_hex.strip())
        public_key = _load_public_key(public_der)
        public_key.verify(signature, data)
        return True
    except InvalidSignature:
        return False
    except Exception:
        return False


def verify_json(public_der: bytes, obj: dict, signature_hex: str) -> bool:
    """Verify a hex signature over ``canonical_json(obj)``. Never raises."""
    try:
        return verify_bytes(public_der, canonical_json(obj), signature_hex)
    except Exception:
        return False


# -- key persistence ------------------------------------------------------


def save_identity(
    identity: LabIdentity,
    dir_path: str | Path,
    passphrase: str | bytes | None = None,
) -> tuple[Path, Path]:
    """Write ``identity``'s keys into ``dir_path`` (created if needed).

    Writes ``<lab_id>.key.pem`` (PKCS8 PEM, encrypted with
    ``BestAvailableEncryption`` if ``passphrase`` is given/truthy, else
    ``NoEncryption``; chmod ``0o600`` where supported) and
    ``<lab_id>.pub.pem`` (SPKI PEM). Returns ``(key_path, pub_path)``.
    """
    if not isinstance(identity, LabIdentity):
        raise ValueError(
            f"identity must be a LabIdentity, got {type(identity).__name__}"
        )
    directory = Path(dir_path)
    directory.mkdir(parents=True, exist_ok=True)

    password = _passphrase_to_bytes(passphrase)
    encryption: object = (
        BestAvailableEncryption(password) if password else NoEncryption()
    )
    private_pem = identity._private_key.private_bytes(
        Encoding.PEM, PrivateFormat.PKCS8, encryption  # type: ignore[arg-type]
    )
    public_pem = identity.public_key_pem()

    key_path = directory / f"{identity.lab_id}.key.pem"
    pub_path = directory / f"{identity.lab_id}.pub.pem"

    key_path.write_bytes(private_pem)
    try:
        os.chmod(key_path, 0o600)
    except (OSError, NotImplementedError):
        pass  # permissions are best-effort where unsupported
    pub_path.write_bytes(public_pem)
    return key_path, pub_path


def load_identity(
    key_path: str | Path, passphrase: str | bytes | None = None
) -> LabIdentity:
    """Load an identity from a ``.key.pem`` file written by save_identity.

    ``name`` is ``""`` (key files store no name). Raises
    :class:`ValueError` on a bad passphrase or corrupt data.
    """
    pem_bytes = Path(key_path).read_bytes()
    return identity_from_private_pem(pem_bytes, passphrase)


def _derive_export_key(passphrase: bytes, salt: bytes) -> bytes:
    kdf = PBKDF2HMAC(
        algorithm=SHA256(),
        length=_EXPORT_KEY_LEN,
        salt=salt,
        iterations=_EXPORT_ITERATIONS,
    )
    return kdf.derive(passphrase)


def _require_export_passphrase(
    passphrase: str | bytes | bytearray | None,
) -> bytes:
    password = _passphrase_to_bytes(passphrase)
    if not password:
        raise ValueError("passphrase must be a non-empty str or bytes")
    return password


def export_encrypted(identity: LabIdentity, passphrase: str) -> bytes:
    """Export ``identity`` as an AESGCM-encrypted blob (see module docstring).

    Format: ``b"AGLAB1" + salt(16) + nonce(12) + ciphertext`` with key =
    PBKDF2-HMAC-SHA256(passphrase, salt, 200_000 iterations, 32 bytes)
    over the PKCS8 DER (NoEncryption) of the private key.
    """
    if not isinstance(identity, LabIdentity):
        raise ValueError(
            f"identity must be a LabIdentity, got {type(identity).__name__}"
        )
    password = _require_export_passphrase(passphrase)
    plaintext = identity._private_key.private_bytes(
        Encoding.DER, PrivateFormat.PKCS8, NoEncryption()
    )
    salt = os.urandom(_EXPORT_SALT_LEN)
    nonce = os.urandom(_EXPORT_NONCE_LEN)
    key = _derive_export_key(password, salt)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, None)
    return _EXPORT_MAGIC + salt + nonce + ciphertext


def import_encrypted(blob: bytes, passphrase: str) -> LabIdentity:
    """Import an identity exported by :func:`export_encrypted`.

    Raises :class:`ValueError` on a bad passphrase or corrupt blob.
    The returned identity's ``name`` is ``""``.
    """
    password = _require_export_passphrase(passphrase)
    if isinstance(blob, (bytearray, memoryview)):
        blob = bytes(blob)
    if not isinstance(blob, bytes):
        raise ValueError(f"blob must be bytes, got {type(blob).__name__}")
    if len(blob) < _EXPORT_MIN_LEN:
        raise ValueError(
            "invalid encrypted identity blob: too short "
            f"({len(blob)} bytes, expected at least {_EXPORT_MIN_LEN})"
        )
    if not blob.startswith(_EXPORT_MAGIC):
        raise ValueError(
            "invalid encrypted identity blob: bad header (expected "
            f"{_EXPORT_MAGIC!r})"
        )
    offset = len(_EXPORT_MAGIC)
    salt = blob[offset : offset + _EXPORT_SALT_LEN]
    offset += _EXPORT_SALT_LEN
    nonce = blob[offset : offset + _EXPORT_NONCE_LEN]
    offset += _EXPORT_NONCE_LEN
    ciphertext = blob[offset:]
    key = _derive_export_key(password, salt)
    try:
        plaintext = AESGCM(key).decrypt(nonce, ciphertext, None)
    except (InvalidTag, ValueError) as exc:
        raise ValueError(
            "failed to decrypt encrypted identity blob (corrupt data or "
            f"bad passphrase): {exc}"
        ) from exc
    return identity_from_private_der(plaintext)
