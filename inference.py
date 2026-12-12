"""Single-dispatch LLM querying.

Supported ``model_str`` values (canonicalised case-insensitively):

* ``gpt-4o-mini`` (aliases ``gpt4omini`` etc.) -> OpenAI wire ``gpt-4o-mini``
* ``gpt-4o`` (alias ``gpt4o``) -> OpenAI wire ``gpt-4o``
* ``o3-mini`` / ``o1`` -> OpenAI o-series (no ``temperature``; system prompt
  merged into the user message, as those models reject a system role /
  temperature in this code path)
* ``claude*`` (e.g. ``claude-3.5-sonnet``) -> Anthropic SDK wire
  ``claude-sonnet-4-5``
* ``deepseek*`` (e.g. ``deepseek-chat``) -> DeepSeek, OpenAI client with
  ``base_url="https://api.deepseek.com/v1"``
* ``gemini*`` -> ``google.genai`` wire ``gemini-2.5-pro`` if the requested
  name contains ``"pro"`` else ``gemini-2.5-flash`` (current, non-dated
  names; this keeps older ``gemini-*`` aliases working via the prefix)
* local / OpenAI-compatible backend: ``model_str`` equals ``OLMOE_MODEL``
  (default ``allenai/OLMoE-1B-7B-0125-Instruct``), starts with ``local/``
  (prefix stripped before sending), contains ``olmoe`` (case-insensitive),
  or -- if none of the above matched -- ``AGENTLAB_BASE_URL`` is set.

Environment variables: ``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``,
``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``), ``DEEPSEEK_API_KEY``,
``OLMOE_API_KEY`` (default ``"local"``), ``OLMOE_BASE_URL``
(default ``http://localhost:8000/v1``), ``OLMOE_MODEL``,
``AGENTLAB_BASE_URL``.

The legacy pre-1.x OpenAI API path is removed; ``version`` is accepted
(and ignored) for backward compatibility.
"""

from __future__ import annotations

import json
import os
import time

try:
    import anthropic
except Exception:  # pragma: no cover - optional dependency
    anthropic = None

try:
    import openai
    from openai import OpenAI
except Exception:  # pragma: no cover - optional dependency
    openai = None
    OpenAI = None

try:
    import tiktoken
except Exception:  # pragma: no cover - optional dependency
    tiktoken = None

try:
    from google import genai
except Exception:  # pragma: no cover - optional dependency
    genai = None

__all__ = [
    "TOKENS_IN",
    "TOKENS_OUT",
    "encoding",
    "curr_cost_est",
    "query_model",
    "count_tokens",
    "openai",
    "OpenAI",
    "anthropic",
    "genai",
    "tiktoken",
    "os",
    "time",
    "json",
]

TOKENS_IN = dict()
TOKENS_OUT = dict()

try:
    encoding = tiktoken.get_encoding("cl100k_base") if tiktoken is not None else None
except Exception:  # pragma: no cover - tiktoken data may be unavailable
    encoding = None

_DEFAULT_OLMOE_MODEL = "allenai/OLMoE-1B-7B-0125-Instruct"
_OLMOE_STOP_TOKENS = ["<|endoftext|>", "<|user|>", "<|system|>"]
_TOKENIZER_CACHE = {}

# Approximate USD per token. Models not listed (local/unknown/Gemini) cost
# 0.0 via .get() defaults in curr_cost_est(), so they can never KeyError.
_COST_PER_TOKEN_IN = {
    "gpt-4o": 2.50 / 1000000,
    "gpt-4o-mini": 0.150 / 1000000,
    "claude-sonnet-4-5": 3.00 / 1000000,
    "deepseek-chat": 1.00 / 1000000,
    "o1": 15.00 / 1000000,
    "o3-mini": 1.10 / 1000000,
}
_COST_PER_TOKEN_OUT = {
    "gpt-4o": 10.00 / 1000000,
    "gpt-4o-mini": 0.6 / 1000000,
    "claude-sonnet-4-5": 12.00 / 1000000,
    "deepseek-chat": 5.00 / 1000000,
    "o1": 60.00 / 1000000,
    "o3-mini": 4.40 / 1000000,
}


def curr_cost_est():
    total = 0.0
    for key in set(TOKENS_IN) | set(TOKENS_OUT):
        total += _COST_PER_TOKEN_IN.get(key, 0.0) * TOKENS_IN.get(key, 0)
        total += _COST_PER_TOKEN_OUT.get(key, 0.0) * TOKENS_OUT.get(key, 0)
    return total


def _olmoe_model_name():
    return os.getenv("OLMOE_MODEL") or _DEFAULT_OLMOE_MODEL


def _is_olmoe_or_local(model_str):
    if not isinstance(model_str, str) or not model_str.strip():
        return False
    name = model_str.strip()
    return (
        name.startswith("local/")
        or name == _olmoe_model_name()
        or "olmoe" in name.lower()
    )


def _wire_model_for_local(model_str):
    name = model_str.strip()
    if name.startswith("local/"):
        stripped = name[len("local/"):].strip()
        return stripped or _olmoe_model_name()
    return name


def _resolve_model(model_str):
    """Return (kind, wire_model, cost_key) or raise ValueError immediately."""
    if not isinstance(model_str, str) or not model_str.strip():
        raise ValueError(f"Unknown model_str {model_str!r}: expected a non-empty model name.")
    name = model_str.strip()
    lower = name.lower()

    # Explicit local / OLMoE backend takes precedence.
    if _is_olmoe_or_local(name):
        wire = _wire_model_for_local(name)
        return ("local", wire, wire)

    if lower in {"gpt-4o-mini", "gpt4omini", "gpt-4omini", "gpt4o-mini"}:
        return ("openai", "gpt-4o-mini", "gpt-4o-mini")
    if lower in {"gpt-4o", "gpt4o"}:
        return ("openai", "gpt-4o", "gpt-4o")
    if lower in {"o3-mini", "o3mini"}:
        return ("o-series", "o3-mini", "o3-mini")
    if lower == "o1":
        return ("o-series", "o1", "o1")
    if lower.startswith("claude"):
        return ("anthropic", "claude-sonnet-4-5", "claude-sonnet-4-5")
    if lower.startswith("deepseek"):
        return ("deepseek", "deepseek-chat", "deepseek-chat")
    if lower.startswith("gemini"):
        # Current non-dated Gemini wire names; any gemini* alias maps here.
        wire = "gemini-2.5-pro" if "pro" in lower else "gemini-2.5-flash"
        return ("gemini", wire, wire)

    # Fallback: a configured OpenAI-compatible AgentLab endpoint.
    if os.getenv("AGENTLAB_BASE_URL"):
        wire = _wire_model_for_local(name)
        return ("local", wire, wire)

    raise ValueError(
        f"Unknown model_str {model_str!r}. Supported models: gpt-4o-mini, gpt-4o, "
        f"o1, o3-mini, claude* (e.g. claude-3.5-sonnet), deepseek* (e.g. deepseek-chat), "
        f"gemini* (mapped to gemini-2.5-pro/gemini-2.5-flash), local/<model>, "
        f"{_olmoe_model_name()!r}, or set AGENTLAB_BASE_URL for an "
        f"OpenAI-compatible backend."
    )


def _resolve_api_key(kind, openai_api_key=None, gemini_api_key=None, anthropic_api_key=None):
    """Resolve only the key the chosen backend needs (arg OR env).

    Raises ValueError naming the missing env var; never requires an
    unrelated provider's key.
    """
    if kind in ("openai", "o-series"):
        key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError(
                "Missing OpenAI API key: pass openai_api_key=... or set the "
                "OPENAI_API_KEY environment variable."
            )
        return key
    if kind == "deepseek":
        # Env first: ai_lab_repo-style DeepSeek-only configs set
        # DEEPSEEK_API_KEY in the environment while openai_api_key may
        # hold an unrelated OpenAI key (or None).
        key = os.getenv("DEEPSEEK_API_KEY") or openai_api_key
        if not key:
            raise ValueError(
                "Missing DeepSeek API key: set the DEEPSEEK_API_KEY "
                "environment variable or pass openai_api_key=..."
            )
        return key
    if kind == "anthropic":
        key = anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError(
                "Missing Anthropic API key: pass anthropic_api_key=... or set "
                "the ANTHROPIC_API_KEY environment variable."
            )
        return key
    if kind == "gemini":
        key = (
            gemini_api_key
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
        )
        if not key:
            raise ValueError(
                "Missing Gemini API key: pass gemini_api_key=... or set the "
                "GEMINI_API_KEY environment variable."
            )
        return key
    if kind == "local":
        return os.getenv("OLMOE_API_KEY") or "local"
    raise ValueError(f"Unknown backend kind {kind!r}.")  # pragma: no cover


def _import_genai():
    global genai
    if genai is not None:
        # A placeholder/missing-attribute module is treated below via Client.
        if hasattr(genai, "Client"):
            return genai
    try:
        from google import genai as _genai
    except Exception as e:
        raise ImportError(
            "google.genai is not available; install the current SDK with "
            "`pip install google-genai` (the deprecated legacy Gemini "
            "SDK is no longer used)."
        ) from e
    genai = _genai
    if not hasattr(genai, "Client"):
        raise ImportError(
            "google.genai has no Client; install/upgrade the current SDK with "
            "`pip install google-genai`."
        )
    return genai


def _openai_client_class():
    if OpenAI is None:
        raise ImportError(
            "The openai package is not available; install it with "
            "`pip install openai`."
        )
    return OpenAI


def _load_transformers_tokenizer(wire_model):
    """Lazily load (and cache, including failures) a HF tokenizer."""
    if wire_model in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE[wire_model]
    tokenizer = None
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(wire_model, trust_remote_code=False)
    except Exception:
        tokenizer = None
    _TOKENIZER_CACHE[wire_model] = tokenizer
    return tokenizer


def _get_encoder(model_name):
    """Return an object with .encode(str)->list, or None (len//4 fallback)."""
    if isinstance(model_name, str) and model_name.strip():
        if _is_olmoe_or_local(model_name):
            tokenizer = _load_transformers_tokenizer(_wire_model_for_local(model_name))
            if tokenizer is not None:
                return tokenizer
    if tiktoken is None:
        return None
    candidates = []
    if isinstance(model_name, str) and model_name.strip():
        candidates.append(_wire_model_for_local(model_name))
        candidates.append(model_name.strip())
    for candidate in dict.fromkeys(candidates):
        try:
            return tiktoken.encoding_for_model(candidate)
        except Exception:
            continue
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def _count_text(text, model_name=None):
    if not text:
        return 0
    encoder = _get_encoder(model_name)
    if encoder is not None:
        try:
            return len(encoder.encode(text))
        except Exception:
            pass
    return len(text) // 4


def count_tokens(text, model_str=None, model=None):
    """Count tokens in ``text`` (str, or a list of message dicts/strings).

    Prefers the transformers tokenizer for OLMoE/local models (lazily,
    cached, only when it loads), otherwise tiktoken (the model's encoding
    when known, else cl100k_base), otherwise ``len(text) // 4``. Never
    raises for an unknown model. ``model`` is accepted as an alias for
    ``model_str`` so utils-style ``count_tokens(messages, model=...)``
    calls also work when this helper shadows the utils one via
    ``from inference import *``.
    """
    model_name = model_str or model
    if text is None:
        return 0
    if isinstance(text, str):
        return _count_text(text, model_name)
    if isinstance(text, (list, tuple)):
        total = 0
        for item in text:
            if isinstance(item, dict):
                content = item.get("content", "")
            else:
                content = item
            total += _count_text(content if isinstance(content, str) else str(content), model_name)
        return total
    return _count_text(str(text), model_name)


def _extract_anthropic_text(message):
    content = getattr(message, "content", None)
    if isinstance(message, dict):
        content = message.get("content", content)
    if content:
        texts = []
        for block in content:
            if isinstance(block, dict):
                block_text = block.get("text")
            else:
                block_text = getattr(block, "text", None)
            if isinstance(block_text, str):
                texts.append(block_text)
        if texts:
            return "".join(texts)
    to_json = getattr(message, "to_json", None)
    if callable(to_json):
        try:
            data = json.loads(to_json())
            blocks = data.get("content", []) if isinstance(data, dict) else []
            texts = [
                block.get("text", "")
                for block in blocks
                if isinstance(block, dict) and isinstance(block.get("text"), str)
            ]
            if texts:
                return "".join(texts)
        except Exception:
            pass
    raise TypeError(f"Could not extract text from Anthropic response: {message!r}")


def _call_once(kind, wire_model, prompt, system_prompt, api_key, temp, local_base_url):
    if kind in ("openai", "o-series", "deepseek", "local"):
        openai_cls = _openai_client_class()
        if kind == "deepseek":
            client = openai_cls(api_key=api_key, base_url="https://api.deepseek.com/v1")
        elif kind == "local":
            client = openai_cls(api_key=api_key, base_url=local_base_url, timeout=300)
        else:
            client = openai_cls(api_key=api_key)

        if kind == "o-series":
            # o-series models reject temperature / a system role here:
            # merge the system prompt into the user message, no temperature.
            messages = [{"role": "user", "content": system_prompt + prompt}]
            kwargs = {"model": wire_model, "messages": messages}
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
            kwargs = {"model": wire_model, "messages": messages}
            if temp is not None:
                kwargs["temperature"] = temp
            if kind == "local" and "olmoe" in wire_model.lower():
                kwargs["stop"] = list(_OLMOE_STOP_TOKENS)

        completion = client.chat.completions.create(**kwargs)
        return completion.choices[0].message.content

    if kind == "anthropic":
        if anthropic is None:
            raise ImportError(
                "The anthropic package is not available; install it with "
                "`pip install anthropic`."
            )
        client = anthropic.Anthropic(api_key=api_key)
        kwargs = {
            "model": wire_model,
            "system": system_prompt,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": prompt}],
        }
        if temp is not None:
            kwargs["temperature"] = temp
        message = client.messages.create(**kwargs)
        return _extract_anthropic_text(message)

    if kind == "gemini":
        genai_module = _import_genai()
        client = genai_module.Client(api_key=api_key)
        types = getattr(genai_module, "types", None)
        config_kwargs = {}
        if system_prompt:
            config_kwargs["system_instruction"] = system_prompt
        if temp is not None:
            config_kwargs["temperature"] = temp
        config = (
            types.GenerateContentConfig(**config_kwargs)
            if types is not None and hasattr(types, "GenerateContentConfig")
            else (config_kwargs or None)
        )
        response = client.models.generate_content(
            model=wire_model, contents=prompt, config=config
        )
        return response.text

    raise ValueError(f"Unknown backend kind {kind!r}.")  # pragma: no cover


def query_model(model_str, prompt, system_prompt, openai_api_key=None, gemini_api_key=None, anthropic_api_key=None, tries=5, timeout=5.0, temp=None, print_cost=True, version="1.5"):
    # ``version`` is kept for backward compatibility and ignored; the
    # retired legacy pre-1.x OpenAI API path was removed.
    del version

    # Resolve model + the one key it needs up-front: unknown models and
    # missing keys raise ValueError immediately (no pointless retries).
    kind, wire_model, cost_key = _resolve_model(model_str)
    api_key = _resolve_api_key(
        kind,
        openai_api_key=openai_api_key,
        gemini_api_key=gemini_api_key,
        anthropic_api_key=anthropic_api_key,
    )

    local_base_url = None
    if kind == "local":
        if _is_olmoe_or_local(model_str):
            local_base_url = os.getenv("OLMOE_BASE_URL") or "http://localhost:8000/v1"
        else:
            # Reached only via AGENTLAB_BASE_URL.
            local_base_url = (
                os.getenv("AGENTLAB_BASE_URL")
                or os.getenv("OLMOE_BASE_URL")
                or "http://localhost:8000/v1"
            )

    system_prompt = system_prompt or ""
    prompt = prompt or ""
    tries = max(1, int(tries))

    last_error = None
    for attempt in range(tries):
        try:
            answer = _call_once(
                kind, wire_model, prompt, system_prompt, api_key, temp, local_base_url
            )
        except (ValueError, ImportError):
            # Unknown model / missing key / missing SDK: retrying cannot help.
            raise
        except Exception as e:
            last_error = e
            print("Inference Exception:", e)
            if attempt < tries - 1:
                time.sleep(min(float(timeout) * (2 ** attempt), 60.0))
            continue

        # Token/cost accounting must never fail a successful call.
        try:
            TOKENS_IN[cost_key] = TOKENS_IN.get(cost_key, 0) + count_tokens(
                system_prompt + prompt, model_str=model_str
            )
            TOKENS_OUT[cost_key] = TOKENS_OUT.get(cost_key, 0) + count_tokens(
                answer if isinstance(answer, str) else str(answer or ""),
                model_str=model_str,
            )
            if print_cost:
                print(
                    f"Current experiment cost = ${curr_cost_est()}, "
                    "** Approximate values, may not reflect true cost"
                )
        except Exception as e:
            if print_cost:
                print(f"Cost approximation has an error? {e}")
        return answer

    raise RuntimeError(
        f"query_model failed after {tries} attempt(s) for model {model_str!r}: {last_error}"
    ) from last_error
