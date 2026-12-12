"""Subprocess sandbox for running generated/untrusted-ish code.

``run_sandboxed`` executes a Python snippet as
``[sys.executable, "-I", "-c", code]`` — never through a shell — in a
fresh temporary directory (unless ``cwd`` is given), with a minimal
allowlisted environment, CPU/memory rlimits where supported, and a
wall-clock timeout that kills the whole process group.

**NOT a security boundary.** The child runs as the *same UID* as the
parent, in the same mount/network namespaces: despite the scrubbed
environment and temporary ``HOME``, it can still read/write any file the
parent user can (including the parent's real ``HOME``, key files and
this repository — env scrubbing only withholds the *values* from its
environment, not filesystem access), open sockets, fork, and otherwise
act with the parent's full authority. This is a convenience/containment
layer for accidental damage and runaway code, not protection against
malicious code.

**NEVER use this sandbox for hostile or adversarial code** (e.g. code
written by an attacker, or treated as fully untrusted). Hostile code
requires a real isolation boundary — a container/VM/jail/TEE with a
pinned image, no credentials mounted, restricted network egress and
resource quotas (Phase 2+ concern; see docs/DISTRIBUTED.md /
docs/HARDWARE.md). LLM-generated code is untrusted-ish at best and is
only tolerated here because the calling workflow accepts that residual
risk; containers remain required for anything stronger.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack

try:  # POSIX only; pre-loaded in the parent so preexec_fn stays trivial.
    import resource as _resource
except Exception:  # pragma: no cover - Windows has no resource module
    _resource = None  # type: ignore[assignment]

__all__ = ["run_sandboxed", "scrub_env"]

_MAX_CAPTURE_CHARS = 100_000

_SENSITIVE_MARKERS = (
    "API_KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PRIVATE",
    "CREDENTIAL",
    "DATABASE_URL",
    "SSH_AUTH_SOCK",
)

# Exact (upper-cased) keys that are always dropped, even when no marker
# above fires: dynamic-loader hijack vectors, the Python module path,
# and the canonical cloud/forge credential variable names.
_SENSITIVE_EXACT_KEYS = frozenset({
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "PYTHONPATH",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "GITHUB_TOKEN",
    "HUGGINGFACE_TOKEN",
    "HF_TOKEN",
})

# Credential-carrying namespaces: everything under AWS_/GITHUB_ is
# dropped except the two harmless region selectors below.
_SENSITIVE_PREFIXES = ("AWS_", "GITHUB_")
_ENV_ALLOWLIST_EXCEPTIONS = frozenset({"AWS_REGION", "AWS_DEFAULT_REGION"})

# Minimal environment allowlist copied from the parent environment.
# Notably absent: HOME (the child gets the sandbox working directory as
# HOME instead — see _build_env), anything secret-looking and anything
# application specific — callers opt in explicitly via env_extra (still
# scrubbed).
_ENV_ALLOWLIST = ("PATH", "LANG", "SystemRoot")


def _is_sensitive_key(key) -> bool:
    """True if an environment key name looks credential-/loader-sensitive."""
    upper = str(key).upper()
    if upper in _ENV_ALLOWLIST_EXCEPTIONS:
        return False
    if upper in _SENSITIVE_EXACT_KEYS:
        return True
    if any(marker in upper for marker in _SENSITIVE_MARKERS):
        return True
    return upper.startswith(_SENSITIVE_PREFIXES)


def scrub_env(env: dict) -> dict:
    """Return ``env`` minus any sensitive-looking key.

    A key is dropped when its upper-cased name:

    - contains any of ``API_KEY``, ``TOKEN``, ``SECRET``, ``PASSWORD``,
      ``PASSWD``, ``PRIVATE``, ``CREDENTIAL``, ``DATABASE_URL`` or
      ``SSH_AUTH_SOCK`` (so ``api_key``, ``MY_AUTH_TOKEN``,
      ``client_secret``, ``db_password``, ``PRIVATE_KEY``,
      ``*_CREDENTIALS`` and ``worker_DATABASE_URL`` all go), or
    - is exactly one of ``LD_PRELOAD``, ``LD_LIBRARY_PATH``,
      ``DYLD_INSERT_LIBRARIES``, ``DYLD_LIBRARY_PATH``, ``PYTHONPATH``,
      ``AWS_ACCESS_KEY_ID``, ``AWS_SECRET_ACCESS_KEY``,
      ``AWS_SESSION_TOKEN``, ``GITHUB_TOKEN``, ``HUGGINGFACE_TOKEN`` or
      ``HF_TOKEN``, or
    - starts with ``AWS_`` or ``GITHUB_`` — except ``AWS_REGION`` and
      ``AWS_DEFAULT_REGION``, which are harmless selectors and kept.

    ``None`` is treated as empty. Values and other keys pass through
    unchanged; the input is not mutated.
    """
    if not env:
        return {}
    cleaned: dict = {}
    for key, value in dict(env).items():
        if _is_sensitive_key(key):
            continue
        cleaned[key] = value
    return cleaned


def _build_env(env_extra: dict | None, home: str | None = None) -> dict[str, str]:
    base: dict[str, str] = {}
    for key in _ENV_ALLOWLIST:
        if key in os.environ:
            base[key] = os.environ[key]
    if sys.platform == "win32" and "SystemRoot" not in base:
        for key, value in os.environ.items():
            if key.lower() == "systemroot":
                base["SystemRoot"] = value
                break
    merged = dict(base)
    # Scrub even caller-supplied extras: a secret must never reach the child.
    merged.update(scrub_env(env_extra or {}))
    if home is not None:
        # HOME is always the sandbox working directory, never the
        # parent's HOME — and overrides any HOME in env_extra, so the
        # child cannot be pointed at the parent's home by a caller.
        merged["HOME"] = str(home)
    return {str(k): str(v) for k, v in merged.items()}


def _make_preexec_fn(timeout_s: float | None, memory_mb: int | None):
    """preexec_fn applying rlimits in the child, or None if unsupported.

    RLIMIT_CPU is ``ceil(timeout_s) + 5`` (grace past the wall-clock
    timeout, which is enforced by the parent regardless).
    RLIMIT_AS is set from ``memory_mb`` only when the platform/module
    supports it — including skipping it on macOS, where per-process
    address-space reservations make RLIMIT_AS unreliable (it tends to
    break interpreter startup rather than bound allocations). Every
    setrlimit call is individually guarded: failures are ignored, and
    this function itself never raises (raising in preexec_fn would
    abort the spawn).
    """
    if _resource is None or sys.platform == "win32":
        return None

    cpu_seconds: int | None = None
    if timeout_s is not None:
        try:
            cpu_seconds = int(math.ceil(float(timeout_s))) + 5
        except Exception:
            cpu_seconds = None

    mem_bytes: int | None = None
    if memory_mb:
        try:
            mem_bytes = int(memory_mb) * 1024 * 1024
        except Exception:
            mem_bytes = None

    def _apply_limits() -> None:  # runs in child between fork and exec
        resource = _resource
        if resource is None:
            return
        if cpu_seconds is not None:
            try:
                resource.setrlimit(
                    resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds)
                )
            except Exception:
                pass
        if mem_bytes is not None and sys.platform != "darwin":
            try:
                if hasattr(resource, "RLIMIT_AS"):
                    resource.setrlimit(
                        resource.RLIMIT_AS, (mem_bytes, mem_bytes)
                    )
            except Exception:
                pass

    return _apply_limits


def _truncate(text: str | None) -> tuple[str, bool]:
    text = text or ""
    if len(text) > _MAX_CAPTURE_CHARS:
        return text[:_MAX_CAPTURE_CHARS], True
    return text, False


def _kill_process_group(proc: subprocess.Popen) -> None:
    try:
        import signal

        if hasattr(os, "killpg") and hasattr(os, "getpgid"):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            return
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass


def run_sandboxed(
    code: str,
    timeout_s: float = 60,
    memory_mb: int | None = None,
    env_extra: dict | None = None,
    cwd: str | None = None,
) -> dict:
    """Run ``code`` in a subprocess sandbox; return a result dict.

    Executes ``[sys.executable, "-I", "-c", code]`` (never ``shell=True``,
    so shell metacharacters in ``code`` stay literal Python source) in
    a fresh ``TemporaryDirectory`` unless ``cwd`` is given. The child
    environment is a minimal allowlist (``PATH``, ``LANG``, ``SystemRoot``
    on Windows) plus ``env_extra``, with every secret-looking key (see
    :func:`scrub_env`) removed — including from ``env_extra`` and from the
    parent environment. The child's ``HOME`` is always set to the working
    directory in use (``cwd_used``) — never the parent's ``HOME``, and
    overriding any ``HOME`` passed via ``env_extra``.

    ``RLIMIT_CPU`` (ceil(timeout)+5 s) and, where supported,
    ``RLIMIT_AS`` (``memory_mb``) are applied via ``preexec_fn``, each
    guarded. On wall-clock timeout the process group is killed
    (``start_new_session=True`` + ``killpg``).

    Result keys: ``returncode`` (``None`` on timeout/spawn failure),
    ``stdout``, ``stderr`` (each truncated to 100_000 chars, with
    ``stdout_truncated``/``stderr_truncated`` booleans noting it),
    ``timed_out``, ``duration_s`` and ``cwd_used``.

    Isolation-lite only — see the module docstring. Not a security
    boundary against hostile code.
    """
    preexec_fn = _make_preexec_fn(timeout_s, memory_mb)
    started = time.monotonic()

    with ExitStack() as stack:
        if cwd is None:
            cwd_used = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="agentlab-sandbox-")
            )
        else:
            cwd_used = str(cwd)

        # Build the child env only now that cwd_used is known, so HOME
        # can be pinned to it (see _build_env).
        env = _build_env(env_extra, home=cwd_used)

        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-c", code],
                cwd=cwd_used,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
                preexec_fn=preexec_fn,
            )
        except OSError as exc:
            stdout_text, stdout_trunc = _truncate("")
            stderr_text, stderr_trunc = _truncate(str(exc))
            return {
                "returncode": None,
                "stdout": stdout_text,
                "stderr": stderr_text,
                "stdout_truncated": stdout_trunc,
                "stderr_truncated": stderr_trunc,
                "timed_out": False,
                "duration_s": time.monotonic() - started,
                "cwd_used": cwd_used,
            }

        timed_out = False
        returncode: int | None
        try:
            stdout_raw, stderr_raw = proc.communicate(timeout=timeout_s)
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            returncode = None
            _kill_process_group(proc)
            try:
                stdout_raw, stderr_raw = proc.communicate(timeout=10)
            except Exception:
                stdout_raw, stderr_raw = "", ""

        stdout_text, stdout_trunc = _truncate(stdout_raw)
        stderr_text, stderr_trunc = _truncate(stderr_raw)
        return {
            "returncode": returncode,
            "stdout": stdout_text,
            "stderr": stderr_text,
            "stdout_truncated": stdout_trunc,
            "stderr_truncated": stderr_trunc,
            "timed_out": timed_out,
            "duration_s": time.monotonic() - started,
            "cwd_used": cwd_used,
        }
