from __future__ import annotations

import os, re
import shutil
import time
import subprocess, string
from typing import Dict, List

try:
    import tiktoken
except Exception:  # pragma: no cover - optional dependency
    tiktoken = None

try:
    import openai
    from openai import OpenAI
except Exception:  # pragma: no cover - optional dependency
    openai = None
    OpenAI = None

try:
    from huggingface_hub import InferenceClient
except Exception:  # pragma: no cover - optional dependency
    InferenceClient = None

# google.genai is imported lazily by _import_genai(); this placeholder
# keeps the name importable via ``from utils import *``.
try:
    from google import genai
except Exception:  # pragma: no cover - optional dependency
    genai = None

try:
    import datasets
except Exception:  # pragma: no cover - optional dependency
    datasets = None

__all__ = [
    "query_deepseekv3",
    "query_qwen",
    "query_gpt4omini",
    "query_gpt4o",
    "query_gemini",
    "query_gemini2p0",
    "compile_latex",
    "count_tokens",
    "remove_figures",
    "remove_directory",
    "save_to_file",
    "clip_tokens",
    "extract_prompt",
    "process_docs",
    "process_results",
    "is_equiv",
    "clean_answer",
    "remove_boxed",
    "last_boxed_only_string",
    "fix_fracs",
    "fix_a_slash_b",
    "remove_right_units",
    "fix_sqrt",
    "strip_string",
    "os",
    "re",
    "shutil",
    "time",
    "tiktoken",
    "openai",
    "OpenAI",
    "genai",
    "subprocess",
    "string",
    "InferenceClient",
    "datasets",
    "Dict",
    "List",
]

_DEFAULT_OLMOE_MODEL = "allenai/OLMoE-1B-7B-0125-Instruct"
_TOKENIZER_CACHE = {}


def _olmoe_model_name():
    return os.getenv("OLMOE_MODEL") or _DEFAULT_OLMOE_MODEL


def _is_olmoe_or_local(model):
    if not isinstance(model, str) or not model.strip():
        return False
    name = model.strip()
    return (
        name.startswith("local/")
        or name == _olmoe_model_name()
        or "olmoe" in name.lower()
    )


def _wire_model_for_local(model):
    name = model.strip()
    if name.startswith("local/"):
        return name[len("local/"):].strip() or _olmoe_model_name()
    return name


def _import_genai():
    global genai
    if genai is not None and hasattr(genai, "Client"):
        return genai
    try:
        from google import genai as _genai
    except Exception as e:
        raise ImportError(
            "google.genai is not available; install the current SDK with "
            "`uv pip install google-genai` (the deprecated legacy Gemini "
            "SDK is no longer used)."
        ) from e
    genai = _genai
    if not hasattr(genai, "Client"):
        raise ImportError(
            "google.genai has no Client; install/upgrade the current SDK with "
            "`uv pip install google-genai`."
        )
    return genai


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


class _CharEncoding:
    """Last-resort encode/decode (1 char == 1 token) if tiktoken is absent."""

    def encode(self, text):
        return list(text)

    def decode(self, tokens):
        return "".join(t if isinstance(t, str) else chr(t) for t in tokens)


def _get_token_encoder(model="gpt-4"):
    """Encoder for ``model``: transformers tokenizer for OLMoE/local models
    (lazily, cached, only when it loads), else tiktoken, else char fallback."""
    if _is_olmoe_or_local(model):
        tokenizer = _load_transformers_tokenizer(_wire_model_for_local(model))
        if tokenizer is not None:
            return tokenizer
    if tiktoken is not None:
        for candidate in dict.fromkeys(
            [_wire_model_for_local(model) if isinstance(model, str) else model, model]
        ):
            if not candidate:
                continue
            try:
                return tiktoken.encoding_for_model(candidate)
            except Exception:
                continue
        try:
            return tiktoken.get_encoding("cl100k_base")
        except Exception:
            pass
    return _CharEncoding()


def query_deepseekv3(prompt, system=None, api_key=None, attempt=0, temperature=0.0):
    try:
        key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise ValueError("Missing DeepSeek API key: pass api_key=... or set the DEEPSEEK_API_KEY environment variable.")
        if OpenAI is None:
            raise ImportError("The openai package is not available; install it with `uv pip install openai`.")
        client = OpenAI(api_key=key, base_url="https://api.deepseek.com")
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            stream=False, temperature=temperature,
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Query deepseekv3 error: {e}")
        if attempt >= 10: return f"Your attempt to query deepseekv3 failed: {e}"
        return query_deepseekv3(prompt, system, api_key=api_key, attempt=attempt+1, temperature=temperature)


def query_qwen(prompt, system=None, api_key=None, attempt=0, temperature=0.0):
    try:
        key = (
            api_key
            or os.getenv("HUGGINGFACE_API_KEY")
            or os.getenv("HF_TOKEN")
            or os.getenv("HUGGING_FACE_HUB_TOKEN")
        )
        if InferenceClient is None:
            raise ImportError("The huggingface_hub package is not available; install it with `uv pip install huggingface_hub`.")
        client = InferenceClient(api_key=key)
        if system is not None:
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}]
        else:
            messages = [
                {"role": "user", "content": prompt}]

        completion = client.chat.completions.create(
            model="Qwen/QwQ-32B",
            messages=messages,
            max_tokens=500,
            temperature=temperature
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        print(f"Query qwen error: {e}")
        if attempt >= 10: return f"Your attempt to query qwen failed: {e}"
        return query_qwen(prompt, system, api_key=api_key, attempt=attempt+1, temperature=temperature)


def query_gpt4omini(prompt, system=None, api_key=None, attempt=0, temperature=0.0):
    try:
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("Missing OpenAI API key: pass api_key=... or set the OPENAI_API_KEY environment variable.")
        if OpenAI is None:
            raise ImportError("The openai package is not available; install it with `uv pip install openai`.")
        if system is not None:
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}]
        else:
            messages = [
                {"role": "user", "content": prompt}]
        client = OpenAI(api_key=key)
        response = client.chat.completions.create(
            model="gpt-4o-mini", messages=messages, temperature=temperature).choices[0].message.content.strip()
        return response
    except Exception as e:
        print(f"Query 4o-mini error: {e}")
        if attempt >= 10: return f"Your attempt to query gpt4omini failed: {e}"
        return query_gpt4omini(prompt, system, api_key=api_key, attempt=attempt+1, temperature=temperature)



def query_gpt4o(prompt, system=None, api_key=None, attempt=0, temperature=0.0):
    try:
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("Missing OpenAI API key: pass api_key=... or set the OPENAI_API_KEY environment variable.")
        if OpenAI is None:
            raise ImportError("The openai package is not available; install it with `uv pip install openai`.")
        if system is not None:
            messages = [
                {"role": "user", "content":system + prompt}]
        else:
            messages = [
                {"role": "user", "content": prompt}]
        client = OpenAI(api_key=key)
        response = client.chat.completions.create(
            model="gpt-4o", messages=messages, temperature=temperature).choices[0].message.content.strip()
        return response
    except Exception as e:
        print(f"Query gpt-4o error: {e}")
        if attempt >= 10: return f"Your attempt to query gpt4o failed: {e}"
        return query_gpt4o(prompt, system, api_key=api_key, attempt=attempt+1, temperature=temperature)



def _query_genai(wire_model, prompt, system, key, temperature):
    genai_module = _import_genai()
    client = genai_module.Client(api_key=key)
    types = getattr(genai_module, "types", None)
    config_kwargs = {}
    if system is not None:
        config_kwargs["system_instruction"] = system
    if temperature is not None:
        config_kwargs["temperature"] = temperature
    config = (
        types.GenerateContentConfig(**config_kwargs)
        if types is not None and hasattr(types, "GenerateContentConfig")
        else (config_kwargs or None)
    )
    response = client.models.generate_content(model=wire_model, contents=prompt, config=config)
    return response.text.strip()


def query_gemini(prompt, system=None, api_key=None, attempt=0, temperature=0.0):
    try:
        key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise ValueError("Missing Gemini API key: pass api_key=... or set the GEMINI_API_KEY environment variable.")
        response = _query_genai("gemini-2.5-pro", prompt, system, key, temperature)
        time.sleep(1)
        return response
    except Exception as e:
        print(f"Gemini error: {e}")
        if attempt >= 10: return f"Your attempt to query gemini failed: {e}"
        time.sleep(1)
        return query_gemini(prompt, system, api_key=api_key, attempt=attempt+1, temperature=temperature)



def query_gemini2p0(prompt, system=None, api_key=None, attempt=0, temperature=0.0,):
    try:
        key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise ValueError("Missing Gemini API key: pass api_key=... or set the GEMINI_API_KEY environment variable.")
        response = _query_genai("gemini-2.5-flash", prompt, system, key, temperature)
        time.sleep(1)
        return response
    except Exception as e:
        print(f"Gemini error: {e}")
        if attempt >= 10: return f"Your attempt to query gemini2p0 failed: {e}"
        time.sleep(1)
        return query_gemini2p0(prompt, system, api_key=api_key, attempt=attempt+1, temperature=temperature)


def compile_latex(latex_code, output_path, compile=True, timeout=30):
    latex_code = latex_code.replace(
        r"\documentclass{article}",
        "\\documentclass{article}\n\\usepackage{amsmath}\n\\usepackage{amssymb}\n\\usepackage{array}\n\\usepackage{algorithm}\n\\usepackage{algorithmicx}\n\\usepackage{algpseudocode}\n\\usepackage{booktabs}\n\\usepackage{colortbl}\n\\usepackage{color}\n\\usepackage{enumitem}\n\\usepackage{fontawesome5}\n\\usepackage{float}\n\\usepackage{graphicx}\n\\usepackage{hyperref}\n\\usepackage{listings}\n\\usepackage{makecell}\n\\usepackage{multicol}\n\\usepackage{multirow}\n\\usepackage{pgffor}\n\\usepackage{pifont}\n\\usepackage{soul}\n\\usepackage{sidecap}\n\\usepackage{subcaption}\n\\usepackage{titletoc}\n\\usepackage[symbol]{footmisc}\n\\usepackage{url}\n\\usepackage{wrapfig}\n\\usepackage{xcolor}\n\\usepackage{xspace}")
    #print(latex_code)
    dir_path = f"{output_path}/tex"
    try:
        os.makedirs(dir_path, exist_ok=True)
    except OSError as e:
        msg = f"[CODE EXECUTION ERROR]: Could not create directory {dir_path}: {e}"
        print(msg)
        return msg
    tex_file_path = os.path.join(dir_path, "temp.tex")
    # Write the LaTeX code to the .tex file in the specified directory
    with open(tex_file_path, "w") as f:
        f.write(latex_code)

    if not compile:
        return f"Compilation successful"

    # Compiling the LaTeX code using pdflatex with non-interactive mode and timeout
    try:
        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "temp.tex"],
            check=True,                   # Raises a CalledProcessError on non-zero exit codes
            stdout=subprocess.PIPE,        # Capture standard output
            stderr=subprocess.PIPE,        # Capture standard error
            timeout=timeout,               # Timeout for the process
            cwd=dir_path
        )

        # If compilation is successful, return the success message
        return f"Compilation successful: {result.stdout.decode('utf-8')}"

    except FileNotFoundError as e:
        # pdflatex is not installed / not on PATH
        msg = (
            "[CODE EXECUTION ERROR]: pdflatex not found, so LaTeX compilation "
            f"is unavailable. Install a TeX distribution (e.g. TeX Live or MiKTeX) "
            f"and ensure pdflatex is on PATH. ({e})"
        )
        print(msg)
        return msg
    except OSError as e:
        msg = f"[CODE EXECUTION ERROR]: Could not run pdflatex: {e}"
        print(msg)
        return msg
    except subprocess.TimeoutExpired:
        # If the compilation takes too long, return a timeout message
        return "[CODE EXECUTION ERROR]: Compilation timed out after {} seconds".format(timeout)
    except subprocess.CalledProcessError as e:
        # If there is an error during LaTeX compilation, return the error message
        return f"[CODE EXECUTION ERROR]: Compilation failed. There was an error in your latex."


def count_tokens(messages, model="gpt-4"):
    enc = _get_token_encoder(model)
    if isinstance(messages, str):
        return len(enc.encode(messages))
    num_tokens = 0
    for message in messages:
        content = message["content"] if isinstance(message, dict) else message
        num_tokens += len(enc.encode(content if isinstance(content, str) else str(content)))
    return num_tokens

def remove_figures():
    """Remove a directory if it exists."""
    for _file in os.listdir("."):
        if "Figure_" in _file and ".png" in _file:
            os.remove(_file)

def remove_directory(dir_path):
    """Remove a directory if it exists."""
    if os.path.exists(dir_path) and os.path.isdir(dir_path):
        try:
            shutil.rmtree(dir_path)
            print(f"Directory {dir_path} removed successfully.")
        except Exception as e:
            print(f"Error removing directory {dir_path}: {e}")
    else:
        print(f"Directory {dir_path} does not exist or is not a directory.")


def save_to_file(location, filename, data):
    """Utility function to save data as plain text."""
    filepath = os.path.join(location, filename)
    try:
        with open(filepath, 'w') as f:
            f.write(data)  # Write the raw string instead of using json.dump
        print(f"Data successfully saved to {filepath}")
    except Exception as e:
        print(f"Error saving file {filename}: {e}")


def clip_tokens(messages, model="gpt-4", max_tokens=100000):
    # OLMoE/local models have a small (4096-token) context: leave room for
    # the completion by capping the prompt budget at 3072 tokens.
    effective_max_tokens = max_tokens
    if _is_olmoe_or_local(model):
        effective_max_tokens = min(max_tokens, 3072)
    enc = _get_token_encoder(model)
    total_tokens = sum([len(enc.encode(message["content"])) for message in messages])

    if total_tokens <= effective_max_tokens:
        return messages  # No need to clip if under the limit

    # Start removing tokens from the beginning
    tokenized_messages = []
    for message in messages:
        tokenized_content = enc.encode(message["content"])
        tokenized_messages.append({"role": message["role"], "content": tokenized_content})

    # Flatten all tokens
    all_tokens = [token for message in tokenized_messages for token in message["content"]]

    # Remove tokens from the beginning
    clipped_tokens = all_tokens[total_tokens - effective_max_tokens:]

    # Rebuild the clipped messages
    clipped_messages = []
    current_idx = 0
    for message in tokenized_messages:
        message_token_count = len(message["content"])
        if current_idx + message_token_count > len(clipped_tokens):
            clipped_message_content = clipped_tokens[current_idx:]
            clipped_message = enc.decode(clipped_message_content)
            clipped_messages.append({"role": message["role"], "content": clipped_message})
            break
        else:
            clipped_message_content = clipped_tokens[current_idx:current_idx + message_token_count]
            clipped_message = enc.decode(clipped_message_content)
            clipped_messages.append({"role": message["role"], "content": clipped_message})
            current_idx += message_token_count
    return clipped_messages



def extract_prompt(text, word):
    code_block_pattern = rf"```{word}(.*?)```"
    code_blocks = re.findall(code_block_pattern, text, re.DOTALL)
    extracted_code = "\n".join(code_blocks).strip()
    return extracted_code

def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc: dict) -> dict:
        out_doc = {
            "problem": doc["problem"],
            "solution": doc["solution"],
            "answer": remove_boxed(last_boxed_only_string(doc["solution"])),
        }
        return out_doc

    return dataset.map(_process_doc)


def process_results(doc: dict, results: List[str]) -> Dict[str, int]:
    retval = 0
    indices = [pos for pos, char in enumerate(results[0]) if char == "$"]
    if len(indices) <= 1:
        answer = results[0]
    else:
        answer = results[0][indices[0] + 1 : indices[-1]]

    if is_equiv(answer, remove_boxed(last_boxed_only_string(doc["solution"]))):
        retval = 1

    results = {
        "exact_match": retval,
    }
    return results


# string normalization from https://github.com/EleutherAI/lm-evaluation-harness/blob/master/lm_eval/tasks/hendrycks_math.py
def is_equiv(str1, str2, verbose=False):
    if str1 is None and str2 is None:
        print("WARNING: Both None")
        return True
    if str1 is None or str2 is None:
        return False

    try:
        ss1 = strip_string(str1)
        ss2 = strip_string(str2)
        if verbose:
            print(ss1, ss2)
        return ss1 == ss2
    except Exception:
        return str1 == str2


def clean_answer(s):
    s = s.replace("\\dfrac", "\\frac") # makes no difference but can lead to errors
    s = s.replace("x \\in", "")
    return s

def remove_boxed(s):
    if "\\boxed " in s:
        left = "\\boxed "
        assert s[: len(left)] == left
        return s[len(left) :]

    left = "\\boxed{"

    assert s[: len(left)] == left
    assert s[-1] == "}"

    return clean_answer(s[len(left) : -1])


def last_boxed_only_string(string):
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        retval = None
    else:
        retval = string[idx : right_brace_idx + 1]

    return retval


def fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if substr[0] == "{":
                new_str += substr
            else:
                try:
                    assert len(substr) >= 2
                except AssertionError:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}" + b + post_substr
                    else:
                        new_str += "{" + a + "}" + b
    string = new_str
    return string


def fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a = string.split("/")[0]
    b = string.split("/")[1]
    try:
        a = int(a)
        b = int(b)
        assert string == "{}/{}".format(a, b)
        new_string = "\\frac{" + str(a) + "}{" + str(b) + "}"
        return new_string
    except AssertionError:
        return string


def remove_right_units(string):
    # "\\text{ " only ever occurs (at least in the val set) when describing units
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        assert len(splits) == 2
        return splits[0]
    else:
        return string


def fix_sqrt(string):
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split[0] != "{":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def strip_string(string):
    # linebreaks
    string = string.replace("\n", "")

    # remove inverse spaces
    string = string.replace("\\!", "")

    # replace \\ with \
    string = string.replace("\\\\", "\\")

    # replace tfrac and dfrac with frac
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")

    # remove \left and \right
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")

    # Remove circ (degrees)
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")

    # remove dollar signs
    string = string.replace("\\$", "")

    # remove units (on the right)
    string = remove_right_units(string)

    # remove percentage
    string = string.replace("\\%", "")
    string = string.replace(r"\%", "")

    # " 0." equivalent to " ." and "{0." equivalent to "{." Alternatively, add "0" if "." is the start of the string
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    # if empty, return empty string
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string

    # to consider: get rid of e.g. "k = " or "q = " at beginning
    if len(string.split("=")) == 2:
        if len(string.split("=")[0]) <= 2:
            string = string.split("=")[1]

    # fix sqrt3 --> sqrt{3}
    string = fix_sqrt(string)

    # remove spaces
    string = string.replace(" ", "")

    # \frac1b or \frac12 --> \frac{1}{b} and \frac{1}{2}, etc. Even works with \frac1{72} (but not \frac{72}1). Also does a/b --> \\frac{a}{b}
    string = fix_fracs(string)

    # manually change 0.5 --> \frac{1}{2}
    if string == "0.5":
        string = "\\frac{1}{2}"
    if string == "5.5":
        string = "\\frac{11}{2}"
    if "(x - 3)(x + 3)" in string:
        string = string.replace("(x - 3)(x + 3)", "(x+3)(x-3)")

    # NOTE: X/Y changed to \frac{X}{Y} in dataset, but in simple cases fix in case the model output is X/Y
    string = fix_a_slash_b(string)

    return string
