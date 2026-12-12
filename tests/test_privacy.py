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
