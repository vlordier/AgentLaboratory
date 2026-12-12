"""Tests for sandbox.run_sandboxed / scrub_env (isolation-lite subprocess)."""

import json
import os
from pathlib import Path

import pytest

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


def test_home_is_temp_cwd_not_parent_home():
    parent_home = os.environ.get("HOME", "")
    code = (
        "import os, json; "
        "print(json.dumps({'HOME': os.environ.get('HOME'), "
        "'CWD': os.getcwd()}))"
    )
    result = run_sandboxed(code)
    assert result["returncode"] == 0, result["stderr"]
    seen = json.loads(result["stdout"])
    # HOME is pinned to the sandbox working directory...
    assert seen["HOME"] == result["cwd_used"]
    assert Path(seen["CWD"]).resolve() == Path(result["cwd_used"]).resolve()
    # ...never the parent's HOME.
    if parent_home:
        assert seen["HOME"] != parent_home


def test_scrub_env_widened_markers_and_prefixes():
    env = {
        "PATH": "/usr/bin",
        "AWS_REGION": "us-east-1",
        "AWS_DEFAULT_REGION": "eu-west-1",
        "AWS_SECRET_ACCESS_KEY": "x",
        "AWS_ACCESS_KEY_ID": "x",
        "AWS_SESSION_TOKEN": "x",
        "AWS_PROFILE": "x",
        "GITHUB_TOKEN": "x",
        "GITHUB_SHA": "x",
        "HF_TOKEN": "x",
        "HUGGINGFACE_TOKEN": "x",
        "LD_PRELOAD": "/tmp/evil.so",
        "LD_LIBRARY_PATH": "/tmp/evil",
        "DYLD_INSERT_LIBRARIES": "/tmp/evil.dylib",
        "DYLD_LIBRARY_PATH": "/tmp/evil",
        "PYTHONPATH": "/tmp/evil",
        "SSH_AUTH_SOCK": "/tmp/agent.sock",
        "DATABASE_URL": "postgres://u:p@h/db",
        "MY_DATABASE_URL": "postgres://u:p@h/db",
        "PRIVATE_KEY": "x",
        "APP_CREDENTIALS": "x",
        "db_passwd": "x",
        "CUSTOM_OK": "visible",
    }
    cleaned = scrub_env(env)
    assert cleaned == {
        "PATH": "/usr/bin",
        "AWS_REGION": "us-east-1",
        "AWS_DEFAULT_REGION": "eu-west-1",
        "CUSTOM_OK": "visible",
    }


def test_loader_and_aws_secrets_never_reach_child():
    keys = [
        "AWS_SECRET_ACCESS_KEY", "AWS_ACCESS_KEY_ID", "AWS_REGION",
        "LD_PRELOAD", "LD_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES",
        "DYLD_LIBRARY_PATH", "PYTHONPATH", "SSH_AUTH_SOCK",
        "DATABASE_URL", "PRIVATE_KEY", "CUSTOM_OK",
    ]
    code = (
        "import os, json; "
        f"print(json.dumps({{k: os.environ.get(k, 'ABSENT') for k in {keys!r}}}))"
    )
    result = run_sandboxed(
        code,
        env_extra={
            "AWS_SECRET_ACCESS_KEY": "aws-secret-value",
            "AWS_ACCESS_KEY_ID": "aws-id-value",
            "AWS_REGION": "us-east-1",
            "LD_PRELOAD": "/tmp/evil.so",
            "LD_LIBRARY_PATH": "/tmp/evil-lib",
            "DYLD_INSERT_LIBRARIES": "/tmp/evil.dylib",
            "DYLD_LIBRARY_PATH": "/tmp/evil-dyld",
            "PYTHONPATH": "/tmp/evil-path",
            "SSH_AUTH_SOCK": "/tmp/ssh-agent.sock",
            "DATABASE_URL": "postgres://u:p@h/db",
            "PRIVATE_KEY": "private-key-value",
            "CUSTOM_OK": "visible-value",
        },
    )
    assert result["returncode"] == 0, result["stderr"]
    seen = json.loads(result["stdout"])
    for scrubbed_key in keys:
        if scrubbed_key in ("AWS_REGION", "CUSTOM_OK"):
            continue
        assert seen[scrubbed_key] == "ABSENT", scrubbed_key
    assert seen["AWS_REGION"] == "us-east-1"
    assert seen["CUSTOM_OK"] == "visible-value"
    for leaked in ("aws-secret-value", "/tmp/evil.so", "postgres://u:p@h/db",
                   "private-key-value"):
        assert leaked not in result["stdout"]


def test_execute_code_sandboxed_smoke_and_secret_absence(monkeypatch):
    # tools pulls heavy optional deps (arxiv/datasets/sklearn/...); skip
    # cleanly where they are unavailable instead of failing the suite.
    tools = pytest.importorskip("tools")
    monkeypatch.setenv("MY_PARENT_SECRET_TOKEN", "topsecretvalue123")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "awssecretvalue123")

    # Arithmetic through the sandbox, with the utils prelude applied.
    out = tools.execute_code("print(1+1)", timeout=60)
    assert "[CODE EXECUTION ERROR]" not in out
    assert out.strip() == "2"

    # utils star-import helpers are available to generated code.
    out_utils = tools.execute_code(
        "print(remove_boxed(r'\\boxed{42}'))", timeout=60
    )
    assert "[CODE EXECUTION ERROR]" not in out_utils
    assert out_utils.strip() == "42"

    # Parent secrets never reach the executed code's environment.
    out_env = tools.execute_code(
        "import os; "
        "print(os.environ.get('MY_PARENT_SECRET_TOKEN', 'ABSENT')); "
        "print(os.environ.get('AWS_SECRET_ACCESS_KEY', 'ABSENT'))",
        timeout=60,
    )
    assert "topsecretvalue123" not in out_env
    assert "awssecretvalue123" not in out_env
    assert out_env.strip().splitlines() == ["ABSENT", "ABSENT"]

    # Failures keep the historical [CODE EXECUTION ERROR] marker (which
    # mlesolver/ai_lab_repo branch on) and surface the exception.
    out_err = tools.execute_code("raise ValueError('boom-sandbox')", timeout=60)
    assert "[CODE EXECUTION ERROR]" in out_err
    assert "boom-sandbox" in out_err


def test_result_keys_present():
    result = run_sandboxed("print(1)")
    for key in ("returncode", "stdout", "stderr", "timed_out",
                "duration_s", "cwd_used"):
        assert key in result
    assert os.path.sep in result["cwd_used"] or Path(result["cwd_used"]).name
