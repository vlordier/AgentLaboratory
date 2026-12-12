"""Tests for coordination.fits_envelope / match_score / ClaimLedger.

Uses a deterministic FakeIdentity (sha256-based stand-in honouring the
identity contract shape) plus a matching verify_fn, so the ledger
tests run without the cryptography-backed identity module. An
additional test exercises the real identity module when it (and
cryptography) are available, skipping cleanly otherwise.
"""

import hashlib
import hmac
import json
import math

import pytest

import coordination
from coordination import (
    AlreadyClaimedError,
    ClaimLedger,
    fits_envelope,
    match_score,
    needed_memory_gb,
)

# --- deterministic fake identity -------------------------------------------

_FAKE_LABS_BY_DER: dict[bytes, str] = {}


class FakeIdentity:
    """identity.py contract shape with an HMAC-ish sha256 signature.

    The constructor argument is only a seed/name differentiating the
    fake keys; ``lab_id`` is *derived* from the fake DER bytes
    (``"lab:" + sha256(der).hexdigest()``) so it satisfies the
    signer<->lab binding, and ``fake_verify`` maps DER -> that derived
    lab consistently.
    """

    def __init__(self, seed: str = "lab-a"):
        self._seed = seed
        self._der = hashlib.sha256(
            f"fake-der:{seed}".encode("utf-8")
        ).digest()
        _FAKE_LABS_BY_DER[self._der] = "lab:" + hashlib.sha256(
            self._der
        ).hexdigest()

    @property
    def lab_id(self) -> str:
        return "lab:" + hashlib.sha256(self._der).hexdigest()

    def public_key_der(self) -> bytes:
        return self._der

    def sign_json(self, obj) -> str:
        payload = coordination.canonical_json(obj)
        return hashlib.sha256(
            payload + b"|" + self.lab_id.encode("utf-8")
        ).hexdigest()


def fake_verify(pub_der: bytes, obj, sig) -> bool:
    lab_id = _FAKE_LABS_BY_DER.get(bytes(pub_der))
    if lab_id is None or not isinstance(sig, str):
        return False
    payload = coordination.canonical_json(obj)
    expected = hashlib.sha256(
        payload + b"|" + lab_id.encode("utf-8")
    ).hexdigest()
    return hmac.compare_digest(expected, sig)


def make_ledger(tmp_path, name="claims.jsonl") -> ClaimLedger:
    return ClaimLedger(tmp_path / name, verify_fn=fake_verify)


# --- passport / envelope fixtures ------------------------------------------


def apple_passport(**over):
    base = {
        "class": "apple-silicon-unified",
        "memory_gb": 48.0,
        "bandwidth_gbps_spec": 273.0,
        "device": "Apple M4 Pro",
    }
    base.update(over)
    return base


def nvidia_passport(cc="8.0", **over):
    base = {
        "class": "nvidia-cuda",
        "memory_gb": 80.0,
        "bandwidth_gbps_spec": 1555.0,
        "compute_capability": cc,
        "device": "NVIDIA A100-SXM4-80GB",
    }
    base.update(over)
    return base


def envelope(**over):
    # needed = 13.8 + 0.5 + 2.0 = 16.3 GB
    base = {
        "weights_gb": {"bf16": 13.8, "fp8": 6.9},
        "kv_gb_per_seq": 0.5,
        "context_tokens": 8192,
        "min_memory_gb": None,
        "min_bandwidth_gbps": None,
        "runtime_needs": ["cuda"],
    }
    base.update(over)
    return base


# --- fits_envelope ----------------------------------------------------------


def test_needed_memory_formula():
    assert needed_memory_gb(envelope()) == pytest.approx(16.3)
    assert (
        needed_memory_gb(envelope(min_memory_gb=32.0)) == pytest.approx(32.0)
    )
    assert needed_memory_gb({}) == pytest.approx(2.0)
    assert needed_memory_gb(envelope(weights_gb={})) == pytest.approx(2.5)


def test_apple_passport_fails_cuda_fp8():
    fits, reasons = fits_envelope(
        apple_passport(), envelope(runtime_needs=["cuda-fp8"])
    )
    assert fits is False
    assert reasons
    assert any("cuda-fp8" in r for r in reasons)


def test_a100_cc80_fails_cuda_fp8_but_passes_cuda():
    fits, reasons = fits_envelope(
        nvidia_passport(cc="8.0"), envelope(runtime_needs=["cuda-fp8"])
    )
    assert fits is False
    assert any("compute_capability" in r and "8.9" in r for r in reasons)

    fits, reasons = fits_envelope(
        nvidia_passport(cc="8.0"), envelope(runtime_needs=["cuda"])
    )
    assert fits is True
    assert reasons == []


def test_rtx5090_cc120_passes_cuda_fp8():
    passport = nvidia_passport(
        cc="12.0",
        memory_gb=32.0,
        bandwidth_gbps_spec=1792.0,
        device="NVIDIA GeForce RTX 5090",
    )
    fits, reasons = fits_envelope(passport, envelope(runtime_needs=["cuda-fp8"]))
    assert fits is True
    assert reasons == []


def test_cuda_fp8_missing_compute_capability_fails():
    passport = nvidia_passport()
    del passport["compute_capability"]
    fits, reasons = fits_envelope(passport, envelope(runtime_needs=["cuda-fp8"]))
    assert fits is False
    assert any("compute_capability" in r for r in reasons)


def test_memory_too_small_fails():
    fits, reasons = fits_envelope(
        nvidia_passport(memory_gb=8.0), envelope()
    )
    assert fits is False
    assert any("memory" in r.lower() for r in reasons)


def test_explicit_min_memory_gb_fails():
    # Computed need is 16.3 GB; explicit minimum raises it to 40 GB.
    fits, reasons = fits_envelope(
        apple_passport(memory_gb=24.0),
        envelope(runtime_needs=["metal"], min_memory_gb=40.0),
    )
    assert fits is False
    assert any("memory" in r.lower() for r in reasons)


def test_memory_unknown_on_passport_skips_memory_check():
    passport = nvidia_passport(memory_gb=None)
    fits, reasons = fits_envelope(passport, envelope())
    assert fits is True
    assert reasons == []


def test_bandwidth_minimum():
    fits, reasons = fits_envelope(
        apple_passport(), envelope(runtime_needs=["metal"], min_bandwidth_gbps=1000.0)
    )
    assert fits is False
    assert any("bandwidth" in r.lower() for r in reasons)

    # Unknown spec bandwidth cannot fail the bandwidth check.
    fits, reasons = fits_envelope(
        apple_passport(bandwidth_gbps_spec=None),
        envelope(runtime_needs=["metal"], min_bandwidth_gbps=1000.0),
    )
    assert fits is True


def test_runtime_any_match_cpu_and_metal_and_rocm():
    # cpu always satisfies.
    fits, _ = fits_envelope(
        {"class": "cpu-only", "memory_gb": 64.0},
        envelope(runtime_needs=["cpu"]),
    )
    assert fits is True

    # ANY-match: cpu rescues an otherwise unsatisfiable list.
    fits, reasons = fits_envelope(
        apple_passport(), envelope(runtime_needs=["cuda-fp8", "cpu"])
    )
    assert fits is True
    assert reasons == []

    fits, _ = fits_envelope(
        apple_passport(), envelope(runtime_needs=["apple"])
    )
    assert fits is True

    fits, _ = fits_envelope(
        {"class": "amd-rocm", "memory_gb": 64.0, "bandwidth_gbps_spec": 100.0},
        envelope(runtime_needs=["rocm"]),
    )
    assert fits is True

    fits, reasons = fits_envelope(
        nvidia_passport(), envelope(runtime_needs=["rocm"])
    )
    assert fits is False
    assert any("rocm" in r for r in reasons)


def test_unknown_runtime_need_fails():
    fits, reasons = fits_envelope(
        nvidia_passport(), envelope(runtime_needs=["bogus-runtime"])
    )
    assert fits is False
    assert any("unknown" in r.lower() for r in reasons)


def test_no_runtime_needs_no_runtime_failure():
    fits, reasons = fits_envelope(
        apple_passport(), envelope(runtime_needs=[])
    )
    assert fits is True
    assert reasons == []


# --- match_score ------------------------------------------------------------


def test_match_score_zero_when_not_fitting():
    assert match_score(apple_passport(), envelope(runtime_needs=["cuda"])) == 0.0
    assert match_score(nvidia_passport(memory_gb=1.0), envelope()) == 0.0


def test_match_score_formula_and_caps():
    env = envelope()  # needed 16.3
    # Spec-only passports get the 0.5 unverified discount:
    # (1000 * 0.5) * (1 + headroom).
    # memory == needed -> headroom 0 -> score == discounted bandwidth
    passport = nvidia_passport(memory_gb=16.3, bandwidth_gbps_spec=1000.0)
    assert match_score(passport, env) == pytest.approx(500.0)
    # memory == 2*needed -> headroom 1.0 -> score == 2*bandwidth
    passport = nvidia_passport(memory_gb=32.6, bandwidth_gbps_spec=1000.0)
    assert match_score(passport, env) == pytest.approx(1000.0)
    # memory == 10*needed -> headroom clamped to 2 -> score == 3*bandwidth
    passport = nvidia_passport(memory_gb=163.0, bandwidth_gbps_spec=1000.0)
    assert match_score(passport, env) == pytest.approx(1500.0)
    # unknown bandwidth -> (100.0 default) * 0.5; unknown memory -> headroom 0
    passport = nvidia_passport(memory_gb=None, bandwidth_gbps_spec=None)
    assert match_score(passport, env) == pytest.approx(50.0)


def test_match_score_ordering():
    env = envelope(runtime_needs=["cpu"])  # every class fits via cpu
    fast = nvidia_passport(
        cc="12.0", memory_gb=32.6, bandwidth_gbps_spec=1792.0,
        device="NVIDIA GeForce RTX 5090",
    )
    mid = nvidia_passport(memory_gb=32.6, bandwidth_gbps_spec=1555.0)
    slow = apple_passport(memory_gb=32.6, bandwidth_gbps_spec=273.0)
    assert match_score(fast, env) > match_score(mid, env) > match_score(slow, env) > 0.0

    # Same bandwidth, more headroom room scores higher.
    roomy = nvidia_passport(memory_gb=48.9, bandwidth_gbps_spec=1000.0)
    tight = nvidia_passport(memory_gb=16.3, bandwidth_gbps_spec=1000.0)
    assert match_score(roomy, env) > match_score(tight, env)


def test_needed_memory_scales_kv_with_concurrency():
    # Default concurrency 1: 13.8 + 0.5*1 + 2.0 = 16.3 (unchanged).
    assert needed_memory_gb(envelope()) == pytest.approx(16.3)
    # concurrency 4: 13.8 + 0.5*4 + 2.0 = 17.8
    assert (
        needed_memory_gb(envelope(extra={"concurrency": 4}))
        == pytest.approx(17.8)
    )
    # A passport that fit at concurrency 1 may not fit at concurrency 8.
    tight = nvidia_passport(memory_gb=17.0)
    fits, _ = fits_envelope(tight, envelope())
    assert fits is True
    fits, reasons = fits_envelope(
        tight, envelope(extra={"concurrency": 8})  # needs 19.8 GB
    )
    assert fits is False
    assert any("memory" in r.lower() for r in reasons)


def test_require_benchmark_rejects_spec_only_passport():
    env = envelope(extra={"require_benchmark": True})
    # Fake passport: huge spec bandwidth but no measured benchmark.
    fake = nvidia_passport(bandwidth_gbps_spec=10000.0)
    fits, reasons = fits_envelope(fake, env)
    assert fits is False
    assert any("no measured benchmark" in r for r in reasons)
    assert match_score(fake, env) == 0.0


@pytest.mark.parametrize(
    "bad_benchmark", [None, 0, 0.0, -5.0, float("nan"), float("inf"), "fast"]
)
def test_require_benchmark_rejects_non_finite_or_non_positive(bad_benchmark):
    env = envelope(extra={"require_benchmark": True})
    passport = nvidia_passport(benchmark_tok_s=bad_benchmark)
    fits, reasons = fits_envelope(passport, env)
    assert fits is False
    assert any("no measured benchmark" in r for r in reasons)


def test_require_benchmark_accepts_measured_passport():
    env = envelope(extra={"require_benchmark": True})
    passport = nvidia_passport(benchmark_tok_s=250.0)
    fits, reasons = fits_envelope(passport, env)
    assert fits is True
    assert reasons == []
    assert match_score(passport, env) > 0.0
    # Without require_benchmark, a spec-only passport still fits.
    fits, _ = fits_envelope(nvidia_passport(), envelope())
    assert fits is True


def test_benchmark_passport_outscores_spec_only_at_same_bandwidth():
    env = envelope()  # needed 16.3; memory == needed -> headroom 0
    measured = nvidia_passport(
        memory_gb=16.3, bandwidth_gbps_spec=1000.0, benchmark_tok_s=1000.0
    )
    spec_only = nvidia_passport(
        memory_gb=16.3, bandwidth_gbps_spec=1000.0, benchmark_tok_s=None
    )
    # Measured: 1000 at face value. Spec-only: 1000 * 0.5 discount.
    assert match_score(measured, env) == pytest.approx(1000.0)
    assert match_score(spec_only, env) == pytest.approx(500.0)
    assert match_score(measured, env) > match_score(spec_only, env)


def test_match_score_price_reduces_score():
    env = envelope()
    passport = nvidia_passport(memory_gb=16.3, bandwidth_gbps_spec=1000.0)
    base = match_score(passport, env)
    assert base == pytest.approx(500.0)
    # Divided by (1 + price).
    assert match_score(passport, env, price_credits=1.0) == pytest.approx(base / 2)
    assert match_score(passport, env, price_credits=9.0) == pytest.approx(base / 10)
    # Zero / negative prices do not change the score.
    assert match_score(passport, env, price_credits=0.0) == pytest.approx(base)
    assert match_score(passport, env, price_credits=-3.0) == pytest.approx(base)
    # Price never rescues a non-fitting passport.
    assert (
        match_score(
            apple_passport(), envelope(runtime_needs=["cuda"]), price_credits=1.0
        )
        == 0.0
    )


def test_match_score_target_class_bonus():
    env = envelope()
    passport = nvidia_passport(memory_gb=16.3, bandwidth_gbps_spec=1000.0)
    base = match_score(passport, env)
    # Matching target class: x1.5 affinity bonus.
    assert (
        match_score(passport, env, target_class="nvidia-cuda")
        == pytest.approx(base * 1.5)
    )
    # Non-matching target class: no bonus.
    assert (
        match_score(passport, env, target_class="apple-silicon-unified")
        == pytest.approx(base)
    )
    # The envelope's target_class is used when no argument is passed.
    env_targeted = envelope(target_class="nvidia-cuda")
    assert match_score(passport, env_targeted) == pytest.approx(base * 1.5)
    # Price and target bonus compose: (base / (1+price)) * 1.5.
    assert (
        match_score(
            passport, env, price_credits=9.0, target_class="nvidia-cuda"
        )
        == pytest.approx(base / 10 * 1.5)
    )


# --- ClaimLedger ------------------------------------------------------------


def test_claim_happy_path_record_shape(tmp_path):
    ledger = make_ledger(tmp_path)
    alice = FakeIdentity("lab-a")
    rec = ledger.claim("task-1", alice, lease_s=600, now=1000.0)

    assert rec["schema"] == "agentlab-claim/1"
    assert rec["type"] == "claim"
    assert rec["task_hash"] == "task-1"
    assert rec["lab_id"] == alice.lab_id
    assert rec["issued_at"] == 1000.0
    assert rec["lease_expires"] == 1600.0
    assert rec["prev_hash"] == "0" * 64
    assert len(rec["record_hash"]) == 64
    assert rec["signer_public_key"] == alice.public_key_der().hex()
    assert rec["signature"]

    assert set(ledger.active_claims(now=1100.0)) == {"task-1"}
    assert ledger.read_records() == [rec]
    assert ledger.verify_chain() is True


def test_double_claim_by_other_lab_raises(tmp_path):
    ledger = make_ledger(tmp_path)
    alice, bob = FakeIdentity("lab-a"), FakeIdentity("lab-b")
    ledger.claim("task-1", alice, lease_s=600, now=1000.0)
    with pytest.raises(AlreadyClaimedError):
        ledger.claim("task-1", bob, lease_s=600, now=1100.0)
    # The failed claim must not have been appended.
    assert len(ledger.read_records()) == 1


def test_same_lab_renewal_extends_lease(tmp_path):
    ledger = make_ledger(tmp_path)
    alice = FakeIdentity("lab-a")
    ledger.claim("task-1", alice, lease_s=600, now=1000.0)
    renewed = ledger.claim("task-1", alice, lease_s=600, now=1500.0)
    assert renewed["lease_expires"] == 2100.0
    assert renewed["prev_hash"] != "0" * 64
    assert len(ledger.read_records()) == 2
    assert ledger.active_claims(now=2000.0)["task-1"]["lease_expires"] == 2100.0
    assert ledger.verify_chain() is True


def test_expired_claim_can_be_stolen_at_injected_now(tmp_path):
    ledger = make_ledger(tmp_path)
    alice, bob = FakeIdentity("lab-a"), FakeIdentity("lab-b")
    ledger.claim("task-1", alice, lease_s=10, now=1000.0)
    assert "task-1" in ledger.active_claims(now=1005.0)
    assert ledger.active_claims(now=1011.0) == {}
    rec = ledger.claim("task-1", bob, lease_s=600, now=1011.0)
    assert rec["lab_id"] == bob.lab_id
    assert ledger.verify_chain() is True


def test_release_then_other_lab_can_claim(tmp_path):
    ledger = make_ledger(tmp_path)
    alice, bob = FakeIdentity("lab-a"), FakeIdentity("lab-b")
    ledger.claim("task-1", alice, lease_s=600, now=1000.0)
    rel = ledger.release("task-1", alice, now=1100.0)
    assert rel["type"] == "release"
    assert rel["lease_expires"] is None
    assert ledger.active_claims(now=1100.0) == {}

    rec = ledger.claim("task-1", bob, lease_s=600, now=1200.0)
    assert rec["lab_id"] == bob.lab_id
    assert [r["type"] for r in ledger.read_records()] == [
        "claim",
        "release",
        "claim",
    ]
    assert ledger.verify_chain() is True


def test_prev_hash_chain_links_records(tmp_path):
    ledger = make_ledger(tmp_path)
    alice, bob = FakeIdentity("lab-a"), FakeIdentity("lab-b")
    r1 = ledger.claim("task-1", alice, lease_s=600, now=1000.0)
    r2 = ledger.claim("task-2", bob, lease_s=600, now=1001.0)
    assert r2["prev_hash"] == r1["record_hash"]
    assert ledger.verify_chain() is True
    # A fresh ledger object over the same file sees the same chain.
    assert make_ledger(tmp_path).verify_chain() is True
    assert set(make_ledger(tmp_path).active_claims(now=1002.0)) == {
        "task-1",
        "task-2",
    }


def test_verify_chain_detects_line_tampering(tmp_path):
    ledger = make_ledger(tmp_path)
    alice = FakeIdentity("lab-a")
    ledger.claim("task-1", alice, lease_s=600, now=1000.0)
    ledger.claim("task-2", alice, lease_s=600, now=1001.0)
    assert ledger.verify_chain() is True

    path = tmp_path / "claims.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    record["lab_id"] = "mallory"
    lines[0] = json.dumps(record, sort_keys=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert ledger.verify_chain() is False


def test_verify_chain_detects_signature_tampering(tmp_path):
    ledger = make_ledger(tmp_path)
    alice = FakeIdentity("lab-a")
    ledger.claim("task-1", alice, lease_s=600, now=1000.0)
    assert ledger.verify_chain() is True

    path = tmp_path / "claims.jsonl"
    record = json.loads(path.read_text(encoding="utf-8").strip())
    sig = record["signature"]
    record["signature"] = ("0" if sig[0] != "0" else "1") + sig[1:]
    path.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")

    assert ledger.verify_chain() is False


def test_verify_chain_detects_broken_prev_link(tmp_path):
    ledger = make_ledger(tmp_path)
    alice = FakeIdentity("lab-a")
    ledger.claim("task-1", alice, lease_s=600, now=1000.0)
    ledger.claim("task-2", alice, lease_s=600, now=1001.0)

    path = tmp_path / "claims.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[1])
    record["prev_hash"] = "f" * 64
    lines[1] = json.dumps(record, sort_keys=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert ledger.verify_chain() is False


def test_empty_ledger(tmp_path):
    ledger = make_ledger(tmp_path, name="missing.jsonl")
    assert ledger.read_records() == []
    assert ledger.active_claims(now=1000.0) == {}
    assert ledger.verify_chain() is True


def test_non_owner_release_raises_permission_error(tmp_path):
    ledger = make_ledger(tmp_path)
    alice, bob = FakeIdentity("lab-a"), FakeIdentity("lab-b")
    ledger.claim("task-1", alice, lease_s=600, now=1000.0)
    with pytest.raises(PermissionError):
        ledger.release("task-1", bob, now=1100.0)
    # Nothing appended; alice's claim is still active.
    assert len(ledger.read_records()) == 1
    assert ledger.active_claims(now=1100.0)["task-1"]["lab_id"] == alice.lab_id
    # Releasing a task with no active claim is likewise refused.
    with pytest.raises(PermissionError):
        ledger.release("no-such-task", alice, now=1100.0)


@pytest.mark.parametrize(
    "bad_lease_s",
    [math.inf, -math.inf, math.nan, 0, 0.0, -1, 7 * 86400 + 1, 10**9],
)
def test_claim_rejects_out_of_bounds_lease_s(tmp_path, bad_lease_s):
    ledger = make_ledger(tmp_path)
    alice = FakeIdentity("lab-a")
    with pytest.raises(ValueError):
        ledger.claim("task-1", alice, lease_s=bad_lease_s, now=1000.0)
    assert ledger.read_records() == []
    assert ledger.active_claims(now=1000.0) == {}


def test_forged_claim_line_bad_signature_skipped_by_active_claims(tmp_path):
    ledger = make_ledger(tmp_path)
    alice = FakeIdentity("lab-a")
    legit = ledger.claim("task-1", alice, lease_s=600, now=1000.0)

    # Forged line: hash recomputes correctly for task-forged, but the
    # signature is garbage, so replay must skip it entirely.
    forged = dict(legit)
    forged["task_hash"] = "task-forged"
    forged["prev_hash"] = legit["record_hash"]
    hash_payload = {
        k: v for k, v in forged.items() if k not in ("signature", "record_hash")
    }
    forged["record_hash"] = hashlib.sha256(
        coordination.canonical_json(hash_payload)
    ).hexdigest()
    sig = forged["signature"]
    forged["signature"] = ("0" if sig[0] != "0" else "1") + sig[1:]
    with ledger.path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(forged, sort_keys=True) + "\n")

    active = ledger.active_claims(now=1100.0)
    assert "task-forged" not in active
    assert active["task-1"]["lab_id"] == alice.lab_id
    assert ledger.verify_chain() is False


def test_real_identity_when_available(tmp_path, monkeypatch):
    """Exercise the real identity module if present; skip otherwise."""
    pytest.importorskip("cryptography")
    identity_mod = pytest.importorskip("identity")
    lab_identity_cls = getattr(identity_mod, "LabIdentity", None)
    if lab_identity_cls is None:
        pytest.skip("identity module has no LabIdentity")
    # Construct in a tmp cwd so any key material lands outside the repo.
    monkeypatch.chdir(tmp_path)
    identity = None
    factories = []
    generate_identity = getattr(identity_mod, "generate_identity", None)
    if generate_identity is not None:
        factories.append(lambda: generate_identity("test-lab"))
    factories += [
        lambda: lab_identity_cls(),
        lambda: lab_identity_cls.generate(),
        lambda: lab_identity_cls.create(),
    ]
    for make in factories:
        try:
            identity = make()
            break
        except Exception:
            continue
    if identity is None:
        pytest.skip("could not construct a LabIdentity with known factories")
    try:
        identity.sign_json({"probe": 1})
        identity.public_key_der()
    except Exception:
        pytest.skip("constructed identity does not honour the contract shape")

    ledger = ClaimLedger(tmp_path / "real-claims.jsonl")  # lazy real verify
    rec = ledger.claim("task-real", identity, lease_s=600, now=1000.0)
    assert rec["lab_id"] == identity.lab_id
    assert ledger.verify_chain() is True
    assert set(ledger.active_claims(now=1100.0)) == {"task-real"}


def test_claim_lease_none_and_bad_values_rejected(tmp_path):
    ledger = make_ledger(tmp_path)
    alice = FakeIdentity("lab-a")
    with pytest.raises(ValueError):
        ledger.claim("task-1", alice, lease_s=None, now=1000.0)
    with pytest.raises(ValueError):
        ledger.claim("task-1", alice, lease_s=float("inf"), now=1000.0)
    with pytest.raises(ValueError):
        ledger.claim("task-1", alice, lease_s=8 * 86400, now=1000.0)  # > 7 days
    assert ledger.read_records() == []


def test_claim_renewal_cap_and_release_reset(tmp_path):
    ledger = make_ledger(tmp_path)
    alice = FakeIdentity("lab-a")
    for i in range(3):
        ledger.claim("task-1", alice, lease_s=600, now=1000.0 + i * 100)
    with pytest.raises(ValueError, match="renewal cap"):
        ledger.claim("task-1", alice, lease_s=600, now=1400.0)
    ledger.release("task-1", alice, now=1500.0)
    rec = ledger.claim("task-1", alice, lease_s=600, now=1600.0)  # reset works
    assert rec["lab_id"] == alice.lab_id


def test_claim_deposit_recorded_and_validated(tmp_path):
    ledger = make_ledger(tmp_path)
    alice = FakeIdentity("lab-a")
    rec = ledger.claim("task-1", alice, lease_s=600, now=1000.0, deposit_credits=25.0)
    assert rec["deposit_credits"] == 25.0
    assert ledger.verify_chain() is True
    with pytest.raises(ValueError):
        ledger.claim("task-2", alice, lease_s=600, now=1000.0, deposit_credits=-1.0)
    with pytest.raises(ValueError):
        ledger.claim("task-2", alice, lease_s=600, now=1000.0, deposit_credits=float("nan"))
