"""Tests for identity.py (LabIdentity / Ed25519 lab identity). No network."""

import hashlib
import re
import stat

import pytest

pytest.importorskip("cryptography")

from cryptography.hazmat.primitives import serialization

from identity import (
    canonical_json,
    export_encrypted,
    generate_identity,
    identity_from_private_der,
    identity_from_private_pem,
    import_encrypted,
    lab_id_from_public_der,
    load_identity,
    save_identity,
    verify_bytes,
    verify_json,
)


# -- canonical_json -------------------------------------------------------


def test_canonical_json_exact_format():
    assert canonical_json({"b": 1, "a": 2}) == b'{"a":2,"b":1}'
    assert canonical_json({}) == b"{}"


def test_canonical_json_key_order_invariance():
    left = {"z": [{"b": 1, "a": 2}], "a": {"y": 1, "x": 2}}
    right = {"a": {"x": 2, "y": 1}, "z": [{"a": 2, "b": 1}]}
    assert canonical_json(left) == canonical_json(right)


def test_canonical_json_unicode_not_ascii_escaped():
    encoded = canonical_json({"name": "café"})
    assert encoded == '{"name":"café"}'.encode("utf-8")
    assert b"\\u" not in encoded


# -- generation / lab_id ----------------------------------------------------


def test_generate_lab_id_format_and_stability():
    identity = generate_identity("lab-a")
    assert identity.name == "lab-a"
    assert re.fullmatch(r"lab:[0-9a-f]{64}", identity.lab_id)
    # Stable across accesses, and exactly sha256 of the SPKI DER public key.
    expected = "lab:" + hashlib.sha256(identity.public_key_der()).hexdigest()
    assert identity.lab_id == expected
    assert identity.lab_id == expected


def test_generate_identities_are_distinct():
    assert generate_identity("same").lab_id != generate_identity("same").lab_id


def test_lab_id_from_public_der():
    identity = generate_identity("lab-a")
    der = identity.public_key_der()
    assert lab_id_from_public_der(der) == identity.lab_id
    assert lab_id_from_public_der(der) == "lab:" + hashlib.sha256(der).hexdigest()
    assert lab_id_from_public_der(bytearray(der)) == identity.lab_id


def test_public_key_encodings_round_trip():
    identity = generate_identity("lab-a")
    der_key = serialization.load_der_public_key(identity.public_key_der())
    pem_key = serialization.load_pem_public_key(identity.public_key_pem())
    assert der_key.public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    ) == identity.public_key_der()
    assert pem_key.public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    ) == identity.public_key_der()


# -- signing / verification ---------------------------------------------------


def test_sign_json_verify_json_round_trip():
    identity = generate_identity("lab-a")
    obj = {"metric": 0.5, "run": 1}
    signature = identity.sign_json(obj)
    assert isinstance(signature, str)
    assert re.fullmatch(r"[0-9a-f]{128}", signature)  # 64-byte Ed25519 sig
    assert verify_json(identity.public_key_der(), obj, signature) is True
    # Key order in the object must not matter.
    assert (
        verify_json(identity.public_key_der(), {"run": 1, "metric": 0.5}, signature)
        is True
    )


def test_sign_bytes_verify_bytes_round_trip():
    identity = generate_identity("lab-a")
    signature = identity.sign_bytes(b"hello")
    assert verify_bytes(identity.public_key_der(), b"hello", signature) is True


def test_tampered_object_fails_verification():
    identity = generate_identity("lab-a")
    obj = {"result": "pass"}
    signature = identity.sign_json(obj)
    assert verify_json(identity.public_key_der(), {"result": "fail"}, signature) is False
    assert verify_bytes(identity.public_key_der(), b"tampered", signature) is False


def test_wrong_key_fails_verification():
    identity = generate_identity("lab-a")
    other = generate_identity("lab-b")
    signature = identity.sign_json({"a": 1})
    assert verify_json(other.public_key_der(), {"a": 1}, signature) is False


def test_verify_never_raises_on_garbage():
    identity = generate_identity("lab-a")
    public_der = identity.public_key_der()
    signature = identity.sign_bytes(b"data")
    assert verify_bytes(public_der, b"data", "not-hex") is False
    assert verify_bytes(public_der, b"data", "") is False
    assert verify_bytes(public_der, b"data", "00" * 64) is False
    assert verify_bytes(b"not a key", b"data", signature) is False
    assert verify_bytes(public_der, "not-bytes", signature) is False
    assert verify_json(b"not a key", {"a": 1}, signature) is False


# -- private key loading --------------------------------------------------------


def test_identity_from_private_pem_and_der(tmp_path):
    identity = generate_identity("lab-a")
    key_path, _ = save_identity(identity, tmp_path)
    pem_bytes = key_path.read_bytes()

    from_pem = identity_from_private_pem(pem_bytes)
    assert from_pem.lab_id == identity.lab_id
    assert from_pem.name == ""

    loaded_key = serialization.load_pem_private_key(pem_bytes, password=None)
    der_bytes = loaded_key.private_bytes(
        serialization.Encoding.DER,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    from_der = identity_from_private_der(der_bytes)
    assert from_der.lab_id == identity.lab_id


def test_identity_from_private_pem_bad_data_raises():
    with pytest.raises(ValueError):
        identity_from_private_pem(b"not a pem at all")


# -- save / load ------------------------------------------------------------------


def test_save_load_without_passphrase(tmp_path):
    identity = generate_identity("lab-a")
    key_path, pub_path = save_identity(identity, tmp_path / "nested")

    assert key_path.name == f"{identity.lab_id}.key.pem"
    assert pub_path.name == f"{identity.lab_id}.pub.pem"
    assert key_path.parent == pub_path.parent
    assert key_path.is_file() and pub_path.is_file()
    assert pub_path.read_bytes() == identity.public_key_pem()

    loaded = load_identity(key_path)
    assert loaded.lab_id == identity.lab_id
    assert loaded.public_key_der() == identity.public_key_der()
    # Cross-check signatures between original and loaded identity.
    signature = identity.sign_json({"x": 1})
    assert verify_json(loaded.public_key_der(), {"x": 1}, signature) is True


def test_save_load_key_file_permissions(tmp_path):
    import os

    if os.name != "posix":
        pytest.skip("POSIX file permissions not supported")
    identity = generate_identity("lab-a")
    key_path, _ = save_identity(identity, tmp_path)
    assert stat.S_IMODE(key_path.stat().st_mode) == 0o600


def test_save_load_with_passphrase(tmp_path):
    identity = generate_identity("lab-a")
    key_path, pub_path = save_identity(identity, tmp_path, passphrase="s3cret")

    # Stored key is encrypted, not a plain PKCS8 PEM.
    stored = key_path.read_bytes()
    assert b"ENCRYPTED" in stored
    assert pub_path.read_bytes() == identity.public_key_pem()

    loaded = load_identity(key_path, passphrase="s3cret")
    assert loaded.lab_id == identity.lab_id

    with pytest.raises(ValueError):
        load_identity(key_path, passphrase="wrong")
    with pytest.raises(ValueError):
        load_identity(key_path)  # no passphrase for an encrypted key


def test_save_identity_second_save_same_dir_fails_cleanly(tmp_path):
    identity = generate_identity("lab-a")
    key_path, pub_path = save_identity(identity, tmp_path)
    key_bytes = key_path.read_bytes()
    pub_bytes = pub_path.read_bytes()
    with pytest.raises(FileExistsError):
        save_identity(identity, tmp_path)
    # Original files untouched and still loadable.
    assert key_path.read_bytes() == key_bytes
    assert pub_path.read_bytes() == pub_bytes
    assert load_identity(key_path).lab_id == identity.lab_id
    # No leftover temp files from the failed save.
    assert not list(tmp_path.glob(".*.tmp-*"))


def test_save_identity_does_not_follow_symlink(tmp_path):
    identity = generate_identity("lab-a")
    victim = tmp_path / "victim.txt"
    victim.write_text("do not touch")
    key_target = tmp_path / f"{identity.lab_id}.key.pem"
    try:
        key_target.symlink_to(victim)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported")
    with pytest.raises(FileExistsError):
        save_identity(identity, tmp_path)
    assert victim.read_text() == "do not touch"
    assert key_target.is_symlink()


def test_save_identity_pub_symlink_fails_cleanly(tmp_path):
    identity = generate_identity("lab-a")
    victim = tmp_path / "victim-pub.txt"
    victim.write_text("do not touch")
    pub_target = tmp_path / f"{identity.lab_id}.pub.pem"
    try:
        pub_target.symlink_to(victim)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported")
    with pytest.raises(FileExistsError):
        save_identity(identity, tmp_path)
    assert victim.read_text() == "do not touch"
    # Key must not have been left behind by the failed pair-write.
    assert not (tmp_path / f"{identity.lab_id}.key.pem").exists()


# -- encrypted export / import ------------------------------------------------------


def test_export_import_encrypted_round_trip():
    identity = generate_identity("lab-a")
    blob = export_encrypted(identity, "correct horse battery staple")

    assert blob.startswith(b"AGLAB1")
    # header(6) + salt(16) + nonce(12) + at least the AES-GCM tag.
    assert len(blob) > 6 + 16 + 12 + 16

    imported = import_encrypted(blob, "correct horse battery staple")
    assert imported.lab_id == identity.lab_id
    signature = imported.sign_json({"ok": True})
    assert verify_json(identity.public_key_der(), {"ok": True}, signature) is True


def test_export_encrypted_uses_fresh_salt_and_nonce():
    identity = generate_identity("lab-a")
    assert export_encrypted(identity, "pw") != export_encrypted(identity, "pw")


def test_import_encrypted_wrong_passphrase_raises():
    identity = generate_identity("lab-a")
    blob = export_encrypted(identity, "right")
    with pytest.raises(ValueError):
        import_encrypted(blob, "wrong")


def test_import_encrypted_corrupt_blob_raises():
    identity = generate_identity("lab-a")
    blob = export_encrypted(identity, "pw")
    with pytest.raises(ValueError):
        import_encrypted(b"XXXXXX" + blob[6:], "pw")  # bad magic
    with pytest.raises(ValueError):
        import_encrypted(blob[:20], "pw")  # truncated
    with pytest.raises(ValueError):
        import_encrypted(blob[:-1] + b"\x00", "pw")  # tampered ciphertext/tag
    with pytest.raises(ValueError):
        import_encrypted(b"", "pw")
