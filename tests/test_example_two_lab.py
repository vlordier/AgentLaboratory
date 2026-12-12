"""The two-lab example in examples/ must keep passing end-to-end."""

import importlib.util
import pathlib

import pytest

pytest.importorskip("cryptography")


def test_two_lab_smoke(tmp_path):
    repo = pathlib.Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "two_lab_smoke", repo / "examples" / "two_lab_smoke.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    result = mod.run_smoke(tmp_path)
    assert len(result["steps"]) == 7
    assert result["credits_b"] > 0
    assert result["score_b"] > result["score_a"]  # 5090 outscores M4 on fp8 task
