"""Tests for sandbox.run_sandboxed / scrub_env (isolation-lite subprocess)."""

import json
import os
from pathlib import Path

from sandbox import run_sandboxed, scrub_env


def test_hello_stdout():
    result = run_sandboxed("print('hello sandbox')")
    assert result["returncode"] == 0
    assert result["timed_out"] is False
    assert result["stdout"].strip() == "hello sandbox"
    assert result["stderr"] == ""
    assert result["duration_s"] >= 0
    assert isinstance(result["cwd_used"], str) and result["cwd_used"]


def test_exception_stderr_and_nonzero_returncode():
    result = run_sandboxed("raise ValueError('boom')")
    assert result["returncode"] not in (0, None)
    assert result["timed_out"] is False
    assert "ValueError" in result["stderr"]
    assert "boom" in result["stderr"]


def test_timeout_kills_process():
    result = run_sandboxed("import time; time.sleep(5)", timeout_s=0.5)
    assert result["timed_out"] is True
    assert result["returncode"] is None
    assert result["duration_s"] < 4.0


def test_scrub_env_helper_direct():
    env = {
        "PATH": "/usr/bin",
        "LANG": "en_US.UTF-8",
        "SECRET_KEY": "x",
        "my_api_key": "x",
        "AUTH_TOKEN": "x",
        "client_secret": "x",
        "db_password": "x",
        "CUSTOM_OK": "visible",
    }
    cleaned = scrub_env(env)
    assert cleaned == {
        "PATH": "/usr/bin",
        "LANG": "en_US.UTF-8",
        "CUSTOM_OK": "visible",
    }
    # Input untouched, None tolerated.
    assert "SECRET_KEY" in env
    assert scrub_env(None) == {}


def test_env_extra_secrets_never_reach_child():
    code = (
        "import os, json; "
        "keys = ['SECRET_KEY', 'MY_API_KEY', 'AUTH_TOKEN', "
        "'DB_PASSWORD', 'CUSTOM_OK']; "
        "print(json.dumps({k: os.environ.get(k, 'ABSENT') for k in keys}))"
    )
    result = run_sandboxed(
        code,
        env_extra={
            "SECRET_KEY": "s3cr3t-value",
            "MY_API_KEY": "key-value",
            "AUTH_TOKEN": "token-value",
            "DB_PASSWORD": "pw-value",
            "CUSTOM_OK": "visible-value",
        },
    )
    assert result["returncode"] == 0, result["stderr"]
    seen = json.loads(result["stdout"])
    for secret_key in ("SECRET_KEY", "MY_API_KEY", "AUTH_TOKEN", "DB_PASSWORD"):
        assert seen[secret_key] == "ABSENT"
    assert seen["CUSTOM_OK"] == "visible-value"
    for leaked in ("s3cr3t-value", "key-value", "token-value", "pw-value"):
        assert leaked not in result["stdout"]


def test_parent_environment_not_leaked(monkeypatch):
    monkeypatch.setenv("CUSTOM_PARENT_FLAG", "parent-visible")
    monkeypatch.setenv("PARENT_SECRET_MARKER", "parent-secret")
    result = run_sandboxed(
        "import os; "
        "print(os.environ.get('CUSTOM_PARENT_FLAG', 'ABSENT')); "
        "print(os.environ.get('PARENT_SECRET_MARKER', 'ABSENT'))"
    )
    assert result["returncode"] == 0, result["stderr"]
    lines = result["stdout"].strip().splitlines()
    assert lines == ["ABSENT", "ABSENT"]


def test_no_shell_injection(tmp_path):
    sentinel = tmp_path / "pwned-by-shell"
    # Shell metacharacters live inside a Python string literal. With
    # shell=True the $(...) / ; rm ... would execute in a shell and
    # create the sentinel; as a -c argument they are just printed.
    code = f"print('$(touch {sentinel}) ; rm {sentinel}')"
    result = run_sandboxed(code)
    assert result["returncode"] == 0, result["stderr"]
    assert "$(touch" in result["stdout"]
    assert not sentinel.exists()


def test_cwd_given_is_used(tmp_path):
    result = run_sandboxed("import os; print(os.getcwd())", cwd=str(tmp_path))
    assert result["returncode"] == 0, result["stderr"]
    assert result["cwd_used"] == str(tmp_path)
    assert Path(result["stdout"].strip()).resolve() == tmp_path.resolve()


def test_output_truncation_noted():
    result = run_sandboxed("print('x' * 200000)")
    assert result["returncode"] == 0, result["stderr"]
    assert len(result["stdout"]) == 100_000
    assert result["stdout_truncated"] is True
    assert result["stderr_truncated"] is False


def test_memory_limit_smoke():
    # A generous limit must not break an ordinary run where rlimits apply.
    result = run_sandboxed("print(123)", memory_mb=2048)
    assert result["returncode"] == 0, result["stderr"]
    assert result["stdout"].strip() == "123"


def test_result_keys_present():
    result = run_sandboxed("print(1)")
    for key in ("returncode", "stdout", "stderr", "timed_out",
                "duration_s", "cwd_used"):
        assert key in result
    assert os.path.sep in result["cwd_used"] or Path(result["cwd_used"]).name
