"""Tests for inference.query_model / curr_cost_est against the spec.

Spec (the rewritten inference.py preserves this contract):
  - query_model(model_str, prompt, system_prompt, ...) signature preserved
  - unknown model -> ValueError, fast (no retries / no API call)
  - "local/<model>" -> OpenAI-compatible client at OLMOE_BASE_URL
    (default http://localhost:8000/v1), prefix stripped, OLMoE stop list sent
  - DeepSeek-only setup (DEEPSEEK_API_KEY env, no OpenAI key) must not
    raise "No API key provided ..."
  - curr_cost_est() must not crash on unknown-model token entries (-> 0)

NOTE: at the time these tests were written, inference.py in the tree was
still the pre-rewrite version (no local/ route, no ValueError, cost lookup
raises KeyError on unknown models). The spec tests below are expected to
fail against that old version and pass once the rewrite lands. They are
written to the spec, not to the old behaviour.

Everything external is mocked; no network, no real API keys, no downloads.
"""

import inspect
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("openai")
pytest.importorskip("tiktoken")
pytest.importorskip("anthropic")
try:
    import google.genai  # noqa: F401  (new google-genai)
except ImportError:  # pragma: no cover - depends on installed stack
    try:
        import google.generativeai  # noqa: F401  (old module, pre-migration)
    except ImportError:
        pytest.skip(
            "google-genai (or legacy google.generativeai) not installed",
            allow_module_level=True,
        )

try:
    import inference
except ImportError as exc:  # pragma: no cover - light CI installs deps above
    pytest.skip(
        f"inference dependencies not installed: {exc}", allow_module_level=True
    )


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch):
    for attr in ("TOKENS_IN", "TOKENS_OUT"):
        counter = getattr(inference, attr, None)
        if isinstance(counter, dict):
            counter.clear()
    for var in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "DEEPSEEK_API_KEY",
        "OLMOE_BASE_URL",
        "OLMOE_MODEL",
        "OLMOE_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(time, "sleep", lambda *_a, **_k: None)
    yield
    for attr in ("TOKENS_IN", "TOKENS_OUT"):
        counter = getattr(inference, attr, None)
        if isinstance(counter, dict):
            counter.clear()


def _completion(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _install_mock_openai(monkeypatch, content="mocked answer"):
    create = MagicMock(return_value=_completion(content))
    instance = MagicMock()
    instance.chat.completions.create = create
    cls = MagicMock(return_value=instance)
    monkeypatch.setattr(inference, "OpenAI", cls)
    return cls, create


def _call_query_model(model, prompt="hi", system="sys", **kwargs):
    """Call query_model passing only kwargs its signature accepts."""
    params = inspect.signature(inference.query_model).parameters
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    accepted = {
        k: v for k, v in kwargs.items() if has_var_kw or k in params
    }
    return inference.query_model(model, prompt, system, **accepted)


def _call_kwargs(mock):
    """(args, kwargs) of the most recent call, tolerating either style."""
    args, kwargs = mock.call_args
    return args, kwargs


def _openai_ctor_kwargs(cls):
    out = []
    for call in cls.call_args_list:
        out.append(dict(call.kwargs))
    return out


# ---------------------------------------------------------------- unknown model


def test_unknown_model_raises_valueerror_fast(monkeypatch):
    _cls, create = _install_mock_openai(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(ValueError):
        _call_query_model(
            "definitely-not-a-real-model-xyz",
            openai_api_key="test-key",
            tries=2,
            timeout=0,
            print_cost=False,
        )
    assert create.call_count == 0


# ---------------------------------------------------------------- local / OLMoE


def test_local_olmoe_routes_to_default_base_url_and_strips_prefix(monkeypatch):
    cls, create = _install_mock_openai(monkeypatch, content="local hello")
    # Fixture has cleared OLMOE_* env vars, so the default must be used.
    result = _call_query_model(
        "local/allenai/OLMoE-1B-7B-0125-Instruct",
        openai_api_key=None,
        tries=1,
        timeout=0,
        print_cost=False,
    )
    assert result == "local hello"

    ctor_kwargs = _openai_ctor_kwargs(cls)
    assert any(
        kw.get("base_url") == "http://localhost:8000/v1" for kw in ctor_kwargs
    ), f"expected default OLMOE_BASE_URL, got OpenAI() calls: {ctor_kwargs}"

    _args, kwargs = _call_kwargs(create)
    assert kwargs.get("model") == "allenai/OLMoE-1B-7B-0125-Instruct"
    stop = kwargs.get("stop")
    assert stop is not None, "OLMoE calls must send a stop list"
    assert "<|endoftext|>" in list(stop)


def test_local_olmoe_respects_custom_base_url_env(monkeypatch):
    cls, _create = _install_mock_openai(monkeypatch, content="local hello")
    monkeypatch.setenv("OLMOE_BASE_URL", "http://localhost:30000/v1")
    monkeypatch.setenv("OLMOE_MODEL", "allenai/OLMoE-1B-7B-0125-Instruct")
    result = _call_query_model(
        "local/allenai/OLMoE-1B-7B-0125-Instruct",
        openai_api_key=None,
        tries=1,
        timeout=0,
        print_cost=False,
    )
    assert result == "local hello"
    ctor_kwargs = _openai_ctor_kwargs(cls)
    assert any(
        kw.get("base_url") == "http://localhost:30000/v1" for kw in ctor_kwargs
    ), f"expected OLMOE_BASE_URL env to be honoured, got: {ctor_kwargs}"


# ---------------------------------------------------------------- deepseek-only


def test_deepseek_only_does_not_raise_no_api_key(monkeypatch):
    cls, _create = _install_mock_openai(monkeypatch, content="deepseek hello")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-test")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    # Must not raise "No API key provided in query_model function".
    result = _call_query_model(
        "deepseek-chat",
        openai_api_key=None,
        tries=1,
        timeout=0,
        print_cost=False,
    )
    assert result == "deepseek hello"
    assert cls.call_count >= 1


# ---------------------------------------------------------------- happy path (mocked)


def test_gpt4o_mini_mocked_success(monkeypatch):
    _cls, create = _install_mock_openai(monkeypatch, content="hello there")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    result = _call_query_model(
        "gpt-4o-mini",
        openai_api_key="test-key",
        tries=1,
        timeout=0,
        print_cost=False,
    )
    assert result == "hello there"
    _args, kwargs = _call_kwargs(create)
    assert str(kwargs.get("model", "")).startswith("gpt-4o-mini")


# ---------------------------------------------------------------- cost estimation


def test_curr_cost_est_unknown_model_does_not_crash():
    inference.TOKENS_IN["totally-unknown-model-xyz"] = 1234
    inference.TOKENS_OUT["totally-unknown-model-xyz"] = 567
    cost = inference.curr_cost_est()  # must not raise KeyError
    assert cost == 0


def test_curr_cost_est_empty_is_zero():
    assert inference.curr_cost_est() == 0


def test_curr_cost_est_known_model_positive():
    inference.TOKENS_IN["gpt-4o"] = 1_000_000
    inference.TOKENS_OUT["gpt-4o"] = 0
    assert inference.curr_cost_est() > 0
