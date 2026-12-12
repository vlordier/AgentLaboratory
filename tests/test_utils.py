"""Tests for utils helpers (pure functions) + query_* retry behaviour.

Pure-function cases are golden cases taken from the real implementations
in utils.py ( Hendrycks-MATH style normalisation helpers):

  - extract_prompt(text, word): pulls ```<word> ... ``` blocks out of text
  - remove_boxed / last_boxed_only_string / strip_string / is_equiv

Retry spec: on failure, query_* helpers must retry with the SAME api_key.
The current utils.py has a bug there (``query_x(prompt, system, attempt+1)``
passes ``attempt+1`` as the positional ``api_key`` and resets ``attempt``).
These retry tests are written to the spec ("second call receives the same
api_key") and are expected to fail against the buggy version until the
utils.py rewrite lands.

No network / no real keys: OpenAI clients are mocked. Heavy optional
imports of utils (datasets, huggingface_hub, google-genai) are stubbed
only if they are not installed, so the pure helpers can be tested in a
light environment; if utils still cannot be imported, the module skips.
"""

import importlib
import os
import sys
import types
from unittest.mock import MagicMock

import pytest

pytest.importorskip("openai")
pytest.importorskip("tiktoken")


def _ensure_stub(name):
    """Install a minimal stub module for `name` iff it is not importable."""
    try:
        importlib.import_module(name)
        return
    except Exception:
        pass
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            mod = types.ModuleType(parent)
            mod.__path__ = []  # mark as a package
            sys.modules[parent] = mod
    stub = types.ModuleType(name)
    stub.__path__ = []
    # Attribute access (e.g. datasets.Dataset, InferenceClient) -> MagicMock
    stub.__getattr__ = lambda _attr: MagicMock()  # type: ignore[attr-defined]
    sys.modules[name] = stub
    if len(parts) > 1:
        parent_mod = sys.modules[".".join(parts[:-1])]
        setattr(parent_mod, parts[-1], stub)


def _load_utils():
    for mod in ("datasets", "huggingface_hub", "google.genai", "google.generativeai"):
        _ensure_stub(mod)
    try:
        import utils

        return utils
    except Exception as exc:  # pragma: no cover - only in bare environments
        pytest.skip(f"utils dependencies not installed: {exc}", allow_module_level=True)


utils = _load_utils()


# ---------------------------------------------------------------- extract_prompt


def test_extract_prompt_single_python_block():
    text = "Here is code:\n```python\nprint(1)\n```\nDone."
    assert utils.extract_prompt(text, "python") == "print(1)"


def test_extract_prompt_multiple_python_blocks():
    text = "```python\nprint(1)\n```\nmiddle\n```python\nprint(2)\n```"
    out = utils.extract_prompt(text, "python")
    assert "print(1)" in out
    assert "print(2)" in out
    assert "```" not in out


def test_extract_prompt_no_block_returns_empty():
    assert utils.extract_prompt("no code here", "python") == ""


def test_extract_prompt_respects_word_argument():
    text = "```python\nprint(1)\n```\n```latex\n\\section{A}\n```"
    assert utils.extract_prompt(text, "latex") == "\\section{A}"


# ---------------------------------------------------------------- boxed helpers


def test_remove_boxed_basic():
    assert utils.remove_boxed(r"\boxed{42}") == "42"


def test_remove_boxed_dfrac_cleaned_to_frac():
    assert utils.remove_boxed(r"\boxed{\dfrac{1}{2}}") == r"\frac{1}{2}"


def test_remove_boxed_space_variant():
    assert utils.remove_boxed(r"\boxed 42") == "42"


def test_last_boxed_only_string_extracts_last_boxed():
    assert utils.last_boxed_only_string(r"The answer is \boxed{7}.") == r"\boxed{7}"


def test_last_boxed_only_string_none_when_absent():
    assert utils.last_boxed_only_string("no answer here") is None


# ---------------------------------------------------------------- is_equiv / strip_string


@pytest.mark.parametrize(
    "a,b",
    [
        ("42", "42"),
        (r"\frac{1}{2}", r"\dfrac{1}{2}"),
        ("1/2", r"\frac{1}{2}"),
        ("0.5", r"\frac{1}{2}"),
    ],
)
def test_is_equiv_true_cases(a, b):
    assert utils.is_equiv(a, b)


@pytest.mark.parametrize(
    "a,b",
    [
        ("42", "43"),
        (r"\frac{1}{2}", r"\frac{1}{3}"),
    ],
)
def test_is_equiv_false_cases(a, b):
    assert not utils.is_equiv(a, b)


def test_is_equiv_none_cases():
    assert utils.is_equiv(None, None)
    assert not utils.is_equiv(None, "42")
    assert not utils.is_equiv("42", None)


def test_strip_string_decimal_half():
    assert utils.strip_string("0.5") == r"\frac{1}{2}"


def test_strip_string_dfrac_becomes_frac():
    assert utils.strip_string(r"\dfrac{1}{2}") == r"\frac{1}{2}"


# ---------------------------------------------------------------- query_* retry (spec)


class _FlakyOpenAIFactory:
    """OpenAI stand-in: 1st completions.create raises, later ones succeed.

    On any retry the recorded api_key must be the original one; otherwise
    raise KeyboardInterrupt (a BaseException, so the ``except Exception``
    retry handlers in utils.py cannot swallow it and loop forever).
    """

    def __init__(self):
        self.ctor_calls = []
        self.create_calls = 0

    def __call__(self, *args, **kwargs):
        self.ctor_calls.append((args, kwargs))
        factory = self
        instance = MagicMock()

        def create(*_a, **_kw):
            factory.create_calls += 1
            if factory.create_calls == 1:
                raise RuntimeError("boom on first attempt")
            last_args, last_kwargs = factory.ctor_calls[-1]
            if "api_key" in last_kwargs:
                recorded = last_kwargs["api_key"]
            elif last_args:
                recorded = last_args[0]
            else:
                recorded = os.environ.get("OPENAI_API_KEY")
            if recorded != "secret-key":
                raise KeyboardInterrupt(
                    f"retry lost the api_key (got {recorded!r})"
                )
            msg = MagicMock()
            msg.content = "second try ok"
            choice = MagicMock()
            choice.message = msg
            completion = MagicMock()
            completion.choices = [choice]
            return completion

        instance.chat.completions.create.side_effect = create
        return instance


@pytest.fixture()
def _bounded_recursion():
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(200)
    yield
    sys.setrecursionlimit(old)


def test_query_gpt4omini_retry_preserves_api_key(monkeypatch, _bounded_recursion):
    factory = _FlakyOpenAIFactory()
    monkeypatch.setattr(utils, "OpenAI", factory)
    result = utils.query_gpt4omini(prompt="p", system="s", api_key="secret-key")
    assert result == "second try ok"
    assert factory.create_calls >= 2


def test_query_deepseekv3_retry_preserves_api_key(monkeypatch, _bounded_recursion):
    factory = _FlakyOpenAIFactory()
    monkeypatch.setattr(utils, "OpenAI", factory)
    result = utils.query_deepseekv3(prompt="p", system="s", api_key="secret-key")
    assert result == "second try ok"
    assert factory.create_calls >= 2
