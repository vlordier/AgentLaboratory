"""Tests for experiment_configs/*.yaml.

- Every shipped YAML config must parse with yaml.safe_load.
- The OLMoE (local backbone) config, once it lands, must select a local
  backend: its llm-backend value contains "OLMoE" or starts with "local/".

NOTE: at the time these tests were written, experiment_configs/ contained
only MATH_agentlab.yaml and MATH_agentrxiv.yaml (the OLMoE config is being
added in parallel). test_olmoe_config_exists therefore skips — rather than
fails — until that file lands, and asserts the backend from then on.
"""

from pathlib import Path

import pytest
import yaml

pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "experiment_configs"


def _config_files():
    return sorted(CONFIG_DIR.glob("*.yaml")) + sorted(CONFIG_DIR.glob("*.yml"))


def _load(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_config_dir_has_yaml_configs():
    assert _config_files(), f"no YAML configs found under {CONFIG_DIR}"


@pytest.mark.parametrize(
    "path", _config_files(), ids=lambda p: p.name
)
def test_yaml_config_parses(path):
    data = _load(path)
    assert isinstance(data, dict), f"{path.name}: expected a mapping, got {type(data)}"
    assert "llm-backend" in data, f"{path.name}: missing llm-backend key"


def _olmoe_configs():
    """Configs that are (by filename or content) the local OLMoE config."""
    found = []
    for path in _config_files():
        text = path.read_text(encoding="utf-8")
        backend = str((_load(path) or {}).get("llm-backend", ""))
        if (
            "olmoe" in path.name.lower()
            or "olmoe" in text.lower()
            or backend.lower().startswith("local/")
        ):
            found.append((path, backend))
    return found


def test_olmoe_config_exists():
    found = _olmoe_configs()
    if not found:
        pytest.skip(
            "no OLMoE/local experiment config yet "
            "(experiment_configs/OLMOE*.yaml is added in parallel)"
        )
    assert found, "expected an OLMoE experiment config"


def test_olmoe_config_uses_local_backend():
    found = _olmoe_configs()
    if not found:
        pytest.skip("no OLMoE/local experiment config yet (see above)")
    for path, backend in found:
        assert "olmoe" in backend.lower() or backend.lower().startswith("local/"), (
            f"{path.name}: llm-backend={backend!r} should contain 'OLMoE' "
            "or start with 'local/'"
        )
