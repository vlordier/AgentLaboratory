"""Tests for scripts/hardware_probe.py (pure functions only, no hardware assumptions)."""

import importlib.util
import pathlib

import pytest

_REPO = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "hardware_probe", _REPO / "scripts" / "hardware_probe.py"
)
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


def test_bandwidth_table_known_chips():
    assert probe.bandwidth_for("Apple M4 Pro")[0] == 273.0
    assert probe.bandwidth_for("Apple M4 Max")[0] == 546.0
    # Order matters: "M4 Pro" must not fall through to the plain "M4" entry.
    assert probe.bandwidth_for("Apple M4 Pro")[0] != probe.bandwidth_for("Apple M4")[0]
    assert probe.bandwidth_for("NVIDIA GeForce RTX 5090")[0] == 1792.0
    assert probe.bandwidth_for("NVIDIA A100-SXM4-80GB")[0] == 1935.0


def test_bandwidth_unknown_device():
    assert probe.bandwidth_for("SomePrototypeChip 9000") == (None, None)


def test_gib_conversion():
    assert probe.gib(48 * 1024**3) == 48.0
    assert probe.gib(51539607552) == 48.0  # this repo's M4 Pro dev machine


def test_recommend_apple_unified():
    rec = probe.recommend({"class": "apple-silicon-unified", "memory_gb": 48.0})
    assert "llama.cpp" in rec["recommended_runtime"]
    assert rec["env"]["OLMOE_BASE_URL"] == "http://localhost:8080/v1"


def test_recommend_nvidia_ampere_no_fp8():
    rec = probe.recommend({"class": "nvidia-cuda", "memory_gb": 40.0, "compute_capability": "8.0"})
    assert "INT8" in rec["recommended_precision"] or "bf16" in rec["recommended_precision"]


def test_recommend_nvidia_hopper_fp8():
    rec = probe.recommend({"class": "nvidia-cuda", "memory_gb": 80.0, "compute_capability": "9.0"})
    assert "fp8" in rec["recommended_precision"].lower()


def test_build_passport_shape():
    p = probe.build_passport()
    assert p["schema"] == "agentlab-hardware-passport/1"
    assert "class" in p and "recommended_runtime" in p
    assert "OLMOE_BASE_URL" in p["env"] or p["class"] == "amd-rocm"


def test_hardware_profiles_exist_and_parse():
    yaml = pytest.importorskip("yaml")
    profiles = sorted((_REPO / "hardware").glob("*.yaml"))
    assert {p.name for p in profiles} >= {
        "apple-m4-pro-48gb.yaml",
        "nvidia-rtx5090-32gb.yaml",
        "nvidia-a100-40gb.yaml",
        "nvidia-a100-80gb.yaml",
    }
    for path in profiles:
        data = yaml.safe_load(path.read_text())
        assert data["device"] and data["class"] and data["olmoe"]["env"]["OLMOE_BASE_URL"]
