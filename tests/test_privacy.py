"""Tests for privacy.py (sealing, bindings, DP helpers, redaction) + export manifests."""

import base64
import random

import pytest

import privacy
from artifacts import make_export_manifest
from identity import generate_identity

pytest.importorskip("cryptography")


def test_seal_open_roundtrip_single():
    enc = privacy.generate_encryption_identity("lab-b")
    env = privacy.seal(b"secret payload", [("lab:b", enc.public_key_der())], sender_lab_id="lab:a")
    assert privacy.open_envelope(env, enc) == b"secret payload"
    # ciphertext must not leak plaintext
    assert b"secret" not in base64.b64decode(env["ciphertext"])


def test_seal_multi_recipient_and_wrong_recipient():
    enc_a = privacy.generate_encryption_identity("a")
    enc_b = privacy.generate_encryption_identity("b")
    enc_c = privacy.generate_encryption_identity("c")
    env = privacy.seal(b"for a and b", [("lab:a", enc_a.public_key_der()),
                                        ("lab:b", enc_b.public_key_der())])
    assert privacy.open_envelope(env, enc_a) == b"for a and b"
    assert privacy.open_envelope(env, enc_b) == b"for a and b"
    with pytest.raises(ValueError):
        privacy.open_envelope(env, enc_c)


def test_seal_tamper_detected():
    enc = privacy.generate_encryption_identity("lab")
    env = privacy.seal(b"payload", [("lab:x", enc.public_key_der())])
    env["ciphertext"] = base64.b64encode(b"tampered-bytes").decode()
    with pytest.raises(ValueError):
        privacy.open_envelope(env, enc)


def test_binding_verify_and_forgery():
    ed = generate_identity("lab-a")
    enc = privacy.generate_encryption_identity("lab-a-enc")
    binding = privacy.make_binding(ed, enc)
    assert privacy.verify_binding(ed.public_key_der(), binding) is True
    other = generate_identity("lab-b")
    assert privacy.verify_binding(other.public_key_der(), binding) is False
    forged = dict(binding, fingerprint="0" * 64)
    assert privacy.verify_binding(ed.public_key_der(), forged) is False


def test_binding_victim_labelling_forgery_rejected():
    # Attacker signs a binding with their OWN key but labels it with the
    # victim lab's id. The signature is perfectly valid for the attacker's
    # key, so only the lab_id == derived-from-public-key check rejects it.
    victim = generate_identity("victim-lab")
    attacker = generate_identity("attacker-lab")
    enc = privacy.generate_encryption_identity("attacker-enc")
    forged = {
        "schema": "agentlab-enc-binding/1",
        "lab_id": victim.lab_id,
        "encryption_public_key": enc.public_key_der().hex(),
        "fingerprint": enc.fingerprint,
    }
    forged["signature"] = attacker.sign_json(forged)
    assert privacy.verify_binding(attacker.public_key_der(), forged) is False
    assert privacy.verify_binding(victim.public_key_der(), forged) is False
    # Tampering a genuine binding's lab_id is likewise rejected.
    genuine = privacy.make_binding(victim, enc)
    tampered = dict(genuine, lab_id=attacker.lab_id)
    assert privacy.verify_binding(victim.public_key_der(), tampered) is False


def test_encryption_identity_der_roundtrip_and_raw():
    enc = privacy.generate_encryption_identity("lab-enc")
    restored = privacy.EncryptionIdentity.from_private_der(enc.private_key_der())
    assert restored.public_key_der() == enc.public_key_der()
    assert restored.fingerprint == enc.fingerprint
    # Raw 32-byte private keys are still accepted (DER tried first).
    from cryptography.hazmat.primitives.serialization import (
        Encoding,
        NoEncryption,
        PrivateFormat,
    )

    raw = enc._private_key.private_bytes(
        Encoding.Raw, PrivateFormat.Raw, NoEncryption()
    )
    assert len(raw) == 32
    restored_raw = privacy.EncryptionIdentity.from_private_der(raw)
    assert restored_raw.public_key_der() == enc.public_key_der()


def test_sealed_envelope_sender_signature_verifies():
    sender = generate_identity("sender-lab")
    enc = privacy.generate_encryption_identity("recipient")
    env = privacy.seal(
        b"authenticated payload",
        [("lab:recipient", enc.public_key_der())],
        sender_lab_id="lab:spoofed-claim",  # must be overridden by identity
        sender_identity=sender,
    )
    assert env["sender_lab_id"] == sender.lab_id
    assert env["signature"]
    assert env["signer_public_key"] == sender.public_key_der().hex()
    # Verifies when the expected sender key is supplied...
    assert privacy.open_envelope(
        env, enc, expected_sender_public_der=sender.public_key_der()
    ) == b"authenticated payload"
    # ...and still opens unauthenticated when no expected sender is given
    # (back-compat; document that sender_lab_id is then unverified).
    assert privacy.open_envelope(env, enc) == b"authenticated payload"
    # Wrong expected sender is rejected.
    other = generate_identity("other-lab")
    with pytest.raises(ValueError):
        privacy.open_envelope(
            env, enc, expected_sender_public_der=other.public_key_der()
        )


def test_sealed_envelope_tampered_sender_lab_id_fails_with_expected_sender():
    sender = generate_identity("sender-lab")
    enc = privacy.generate_encryption_identity("recipient")
    env = privacy.seal(
        b"payload", [("lab:recipient", enc.public_key_der())],
        sender_identity=sender,
    )
    tampered = dict(env, sender_lab_id="lab:victim")
    with pytest.raises(ValueError):
        privacy.open_envelope(
            tampered, enc, expected_sender_public_der=sender.public_key_der()
        )


def test_unsigned_envelope_fails_with_expected_sender_but_opens_without():
    sender = generate_identity("alleged-sender")
    enc = privacy.generate_encryption_identity("recipient")
    env = privacy.seal(
        b"payload", [("lab:recipient", enc.public_key_der())],
        sender_lab_id="lab:alleged-sender",
    )
    assert "signature" not in env
    with pytest.raises(ValueError):
        privacy.open_envelope(
            env, enc, expected_sender_public_der=sender.public_key_der()
        )
    # Back-compat: unsigned envelopes still open with no expected sender.
    assert privacy.open_envelope(env, enc) == b"payload"


def test_dp_noise_and_epsilon_inverse():
    rng = random.Random(42)
    out = privacy.add_gaussian_noise([0.0, 0.0, 0.0], sigma=2.0, rng=rng)
    rng2 = random.Random(42)
    assert out == privacy.add_gaussian_noise([0.0, 0.0, 0.0], sigma=2.0, rng=rng2)  # deterministic
    assert any(v != 0.0 for v in out)
    eps = privacy.gaussian_epsilon(sigma=1.0, delta=1e-5)
    assert privacy.noise_for_epsilon(eps, delta=1e-5) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        privacy.add_gaussian_noise([1.0], sigma=0.0, rng=random.Random(0))
    with pytest.raises(ValueError):
        privacy.gaussian_epsilon(sigma=-1.0)


def test_redact_secrets():
    text = "key sk-abcdefgh12345678 and password=hunter2 mail me at a@b.com Bearer abc.def.ghi"
    clean, n = privacy.redact_secrets(text)
    assert n >= 3
    assert "sk-" not in clean and "hunter2" not in clean and "a@b.com" not in clean
    assert "[REDACTED]" in clean
    clean2, n2 = privacy.redact_secrets("nothing sensitive here")
    assert n2 == 0 and clean2 == "nothing sensitive here"


def test_redact_secrets_new_patterns():
    pem = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCPEMSECRETLINE12345\n"
        "-----END RSA PRIVATE KEY-----"
    )
    # Fake secrets are assembled from fragments so no scanner-shaped
    # literal ever appears in source (GitHub push protection).
    jwt = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJVadQssw5c"
    )
    ant_key = "sk-" + "ant-api03-ANTSECRETKEY1234567890"
    goog_key = "AI" + "zaSyDUMMYGOOGLEKEYFORTESTING12345"
    slack_tok = "xox" + "b-123456789012-1234567890123-SlackSecretTokenValue"
    aws_secret = "wJalrXUtnFEMI" + "/K7MDENG/bPxRfiCYEXAMPLEKEY"
    text = "\n".join([
        pem,
        f"jwt={jwt}",
        f"anthropic {ant_key} done",
        f"google {goog_key} done",
        f"slack {slack_tok} done",
        "db postgres://appuser:pgpass12345@db.internal.example.com:5432/appdb",
        "db2 mysql://root:mysqlpass67890@127.0.0.1:3306/app",
        "db3 mongodb+srv://mongoUser:mongopass13579@cluster0.example.net/app",
        f"aws_secret_access_key = {aws_secret}",
        "access_key = plainaccesskeyvalue123456",
    ])
    clean, n = privacy.redact_secrets(text)
    assert n >= 8
    assert "BEGIN" not in clean and "PEMSECRETLINE12345" not in clean
    assert jwt not in clean and "eyJ" not in clean
    assert ant_key.split("-")[-1] not in clean
    assert goog_key not in clean
    assert slack_tok.split("-")[-1] not in clean and "xoxb-" not in clean
    assert "pgpass12345" not in clean
    assert "mysqlpass67890" not in clean
    assert "mongopass13579" not in clean
    assert "wJalrXUtnFEMI" not in clean
    assert "plainaccesskeyvalue123456" not in clean


def test_export_manifest_validation():
    m = make_export_manifest(
        master_hash="abc123", target_passport_slug="apple-m4-pro-48gb",
        target_class="apple-silicon-unified", format="gguf",
        quantization="Q4_K_M", dtype="mixed", source_lab_id="lab:a",
        eval_metric_name="val_loss", eval_metric_value=1.23,
    )
    assert m["schema"] == "agentlab-export/1"
    assert m["eval_metric"] == {"name": "val_loss", "value": 1.23}
    with pytest.raises(ValueError):
        make_export_manifest(master_hash="x", target_passport_slug="y", target_class="z",
                             format="proprietary", quantization="bf16", dtype="bf16",
                             source_lab_id="lab:a")
    with pytest.raises(ValueError):
        make_export_manifest(master_hash="x", target_passport_slug="y", target_class="z",
                             format="safetensors", quantization="", dtype="bf16",
                             source_lab_id="lab:a")
