"""Tests for artifacts.make_campaign + V100 probe recommendation."""

import importlib.util
import pathlib

import pytest

from artifacts import make_campaign

REPO = pathlib.Path(__file__).resolve().parent.parent


def _campaign(**kw):
    base = dict(
        model_name="allenai/OLMoE-1B-7B-0125-Instruct",
        train_pool_classes=["nvidia-cuda"],
        target_class="apple-silicon-unified",
        target_passport_slug="apple-m4-pro-48gb",
        metric_name="val_loss",
        metric_direction="minimize",
    )
    base.update(kw)
    return make_campaign(**base)


def test_campaign_defaults_all_stack_dimensions():
    c = _campaign()
    assert c["schema"] == "agentlab-campaign/1"
    assert set(c["stack_dimensions"]) == {
        "engine", "architecture", "data", "training", "quantization", "serving"
    }
    assert c["export_format"] == "gguf" and c["export_quantization"] == "Q4_K_M"


def test_campaign_v100_to_m4_shape():
    c = _campaign(stack_dimensions=["training", "quantization", "engine", "data"],
                  extra={"note": "cheap V100 fleet trains, M4 fleet infers"})
    assert c["train_pool_classes"] == ["nvidia-cuda"]
    assert c["target_passport_slug"] == "apple-m4-pro-48gb"
    assert c["extra"]["note"].startswith("cheap V100")


def test_campaign_validation():
    with pytest.raises(ValueError):
        _campaign(train_pool_classes=[])
    with pytest.raises(ValueError):
        _campaign(metric_direction="sideways")
    with pytest.raises(ValueError):
        _campaign(stack_dimensions=["magic"])
    with pytest.raises(ValueError):
        _campaign(data_class="top-secret")


def test_probe_v100_bandwidth_and_recommendation():
    spec = importlib.util.spec_from_file_location(
        "hardware_probe", REPO / "scripts" / "hardware_probe.py"
    )
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    assert probe.bandwidth_for("NVIDIA V100")[0] == 900.0
    rec = probe.recommend({"class": "nvidia-cuda", "memory_gb": 16.0,
                           "compute_capability": "7.0"})
    assert "fp16" in rec["recommended_precision"].lower()
    assert "bf16" in rec["recommended_precision"].lower()  # warns NO bf16 path


def test_v100_profile_parses():
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load((REPO / "hardware" / "nvidia-v100-16gb.yaml").read_text())
    assert data["compute_capability"].startswith("7.0")
    assert data["olmoe"]["env"]["OLMOE_BASE_URL"]
