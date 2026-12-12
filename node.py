#!/usr/bin/env python3
"""``agentlab node`` CLI: join the decentralised AgentLab network from a laptop.

Subcommands (see docs/DISTRIBUTED.md §5 "Minimum viable network", item 9):

- ``init``     -- generate a lab Ed25519 identity and save its keys.
- ``doctor``   -- probe this machine and print a hardware passport summary.
- ``passport`` -- publish the hardware passport as a signed artifact.
- ``status``   -- print the loaded identity (lab id + public-key fingerprint).

Examples::

    uv run python3 node.py init --name "My Lab" --keys-dir ~/.agentlab/keys
    uv run python3 node.py doctor
    uv run python3 node.py passport --store ./store --keys ~/.agentlab/keys
    uv run python3 node.py status --keys ~/.agentlab/keys --store ./store

Design notes:

- Only the standard library is imported at module level. ``identity`` and
  ``artifacts`` (parallel modules at the repo root) and ``cryptography`` are
  imported lazily inside subcommands, so ``doctor`` works before any keys
  exist and missing modules degrade to a clear stderr message + exit code 2.
- No network access anywhere. Passphrases are only ever read from the
  environment variable named by ``--passphrase-env``; the CLI never prompts.
- Output is deterministic where feasible (sorted keys/paths/env).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

__all__ = ["build_parser", "main"]

_REPO_ROOT = Path(__file__).resolve().parent
_PROBE_MODULE_NAME = "agentlab_hardware_probe"
_CRYPTOGRAPHY_HINT = (
    "the 'cryptography' package is required for identity operations; "
    "install/sync it with `uv sync` (declared via `uv add cryptography`) and retry"
)


class NodeError(Exception):
    """User-facing error: printed to stderr by ``main`` with exit code 2."""


# --------------------------------------------------------------------------
# Small helpers: passphrase, lazy imports, error normalisation
# --------------------------------------------------------------------------

def _passphrase_from_env(args: argparse.Namespace) -> str | None:
    """Passphrase from ``--passphrase-env VAR`` (env lookup), else None.

    A named-but-unset variable yields None (same as no flag); never prompts.
    """
    var = getattr(args, "passphrase_env", None)
    if not var:
        return None
    return os.environ.get(var)


def _as_node_error(exc: BaseException, prefix: str) -> NodeError:
    if isinstance(exc, ModuleNotFoundError) and (
        exc.name == "cryptography" or (exc.name or "").startswith("cryptography.")
    ):
        return NodeError(_CRYPTOGRAPHY_HINT)
    return NodeError(f"{prefix}: {exc}")


def _import_repo_module(module_name: str) -> Any:
    """Lazily import a flat repo-root module (``identity`` / ``artifacts``)."""
    root = str(_REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing == "cryptography" or missing.startswith("cryptography."):
            raise NodeError(_CRYPTOGRAPHY_HINT) from exc
        if missing == module_name:
            raise NodeError(
                f"required module '{module_name}.py' was not found at the repo "
                f"root ({_REPO_ROOT}); it is provided by a parallel module and "
                f"is needed for this subcommand"
            ) from exc
        raise NodeError(
            f"could not import required module '{module_name}': {exc}"
        ) from exc
    except ImportError as exc:
        if "cryptography" in str(exc):
            raise NodeError(_CRYPTOGRAPHY_HINT) from exc
        raise NodeError(f"could not import required module '{module_name}': {exc}") from exc


def _load_hardware_probe() -> Any:
    """Load ``scripts/hardware_probe.py`` by file path (repo root = this dir)."""
    path = _REPO_ROOT / "scripts" / "hardware_probe.py"
    if not path.is_file():
        raise NodeError(f"hardware probe not found: {path}")
    spec = importlib.util.spec_from_file_location(_PROBE_MODULE_NAME, path)
    if spec is None or spec.loader is None:
        raise NodeError(f"could not load hardware probe: {path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise _as_node_error(exc, f"could not load hardware probe {path}") from exc
    if not callable(getattr(module, "build_passport", None)):
        raise NodeError(f"hardware probe at {path} does not provide build_passport()")
    return module


def _build_passport() -> dict:
    probe = _load_hardware_probe()
    try:
        passport = probe.build_passport()
    except Exception as exc:
        raise _as_node_error(exc, "could not build hardware passport") from exc
    if not isinstance(passport, dict):
        raise NodeError("hardware probe did not return a passport dict")
    return passport


def _canonical_json(identity_mod: Any, obj: Any) -> bytes:
    fn = getattr(identity_mod, "canonical_json", None) if identity_mod is not None else None
    if callable(fn):
        try:
            result = fn(obj)
        except Exception:
            result = None  # fall back to deterministic stdlib canonical form
        if isinstance(result, (bytes, bytearray)):
            return bytes(result)
        if isinstance(result, str):
            return result.encode("utf-8")
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _lab_id(identity_obj: Any) -> str:
    value = getattr(identity_obj, "lab_id", None)
    if callable(value):
        value = value()
    if value is None:
        raise NodeError("loaded identity has no lab_id")
    return str(value)


def _public_key_der(identity_obj: Any) -> bytes | None:
    der = getattr(identity_obj, "public_key_der", None)
    if der is None:
        return None
    try:
        result = der() if callable(der) else der
    except Exception as exc:
        raise _as_node_error(exc, "could not read public key from identity") from exc
    if isinstance(result, (bytes, bytearray)):
        return bytes(result)
    if isinstance(result, str):
        return result.encode("utf-8")
    return None


# --------------------------------------------------------------------------
# Identity load/save against the identity.py contract, accepting either a
# key file or a keys directory for --keys (the contract is load_identity(path)).
# --------------------------------------------------------------------------

def _try_load_identity(identity_mod: Any, candidate: Path, passphrase: str | None) -> Any:
    loader = getattr(identity_mod, "load_identity", None)
    if not callable(loader):
        raise NodeError("identity module does not provide load_identity()")
    try:
        return loader(candidate, passphrase=passphrase)
    except TypeError:
        # Parameter-name drift: retry positionally (load_* has no side effects).
        return loader(candidate, passphrase)


def _candidate_key_paths(path: Path) -> list[Path]:
    candidates: list[Path] = [path]
    if path.is_dir():
        files = [p for p in path.rglob("*") if p.is_file()]

        def rank(p: Path) -> tuple[int, str]:
            name = p.name.lower()
            if "priv" in name or "secret" in name:
                return (0, str(p))
            if p.suffix.lower() in {".key", ".pem"} and "pub" not in name:
                return (1, str(p))
            if "pub" not in name:
                return (2, str(p))
            return (3, str(p))

        candidates.extend(sorted(files, key=rank))
    elif path.is_file():
        # Fallback: some loaders expect the containing directory.
        candidates.append(path.parent)
    seen: set[str] = set()
    unique: list[Path] = []
    for cand in candidates:
        key = str(cand)
        if key not in seen:
            seen.add(key)
            unique.append(cand)
    return unique


def _load_identity(identity_mod: Any, keys_path: str | Path, passphrase: str | None) -> Any:
    path = Path(keys_path)
    if not path.exists():
        raise NodeError(
            f"keys file not found: {path} "
            f"(create one with `agentlab node init --name NAME --keys-dir DIR`)"
        )
    errors: list[str] = []
    for candidate in _candidate_key_paths(path):
        try:
            return _try_load_identity(identity_mod, candidate, passphrase)
        except NodeError:
            raise
        except Exception as exc:
            if isinstance(exc, ModuleNotFoundError) and (
                exc.name == "cryptography" or (exc.name or "").startswith("cryptography.")
            ):
                raise NodeError(_CRYPTOGRAPHY_HINT) from exc
            errors.append(f"{candidate}: {exc}")
    detail = "; ".join(errors[:4]) if errors else "unknown error"
    raise NodeError(f"could not load identity from {path}: {detail}")


def _save_identity(
    identity_mod: Any, identity_obj: Any, keys_dir: Path, passphrase: str | None
) -> Any:
    saver = getattr(identity_mod, "save_identity", None)
    if not callable(saver):
        raise NodeError("identity module does not provide save_identity()")
    try:
        return saver(identity_obj, keys_dir, passphrase=passphrase)
    except TypeError:
        # Parameter-name drift: retry positionally.
        return saver(identity_obj, keys_dir, passphrase)


def _paths_from_result(result: Any) -> list[Path]:
    out: list[Path] = []

    def add(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, (str, os.PathLike)):
            out.append(Path(value))
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                add(value[key])
        elif isinstance(value, (list, tuple)):
            for item in value:
                add(item)
        elif isinstance(value, (set, frozenset)):
            for item in sorted(value, key=str):
                add(item)

    add(result)
    return out


def _collect_key_paths(result: Any, keys_dir: Path) -> list[Path]:
    collected: list[Path] = []
    for path in _paths_from_result(result):
        if path.is_dir():
            collected.extend(sorted(p for p in path.rglob("*") if p.is_file()))
        else:
            collected.append(path)
    if keys_dir.is_dir():
        collected.extend(sorted(p for p in keys_dir.rglob("*") if p.is_file()))
    seen: set[str] = set()
    unique: list[Path] = []
    for path in collected:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


# --------------------------------------------------------------------------
# Artifact-store helpers (status counting; layout-tolerant)
# --------------------------------------------------------------------------

def _looks_like_manifest(data: Any) -> bool:
    return isinstance(data, dict) and "payload_hash" in data


def _count_manifests(store: Path) -> int:
    """Count manifests under ``store`` (0 if the store does not exist)."""
    if not store.is_dir():
        return 0
    manifest_files = sorted(store.rglob("manifest.json"))
    if manifest_files:
        return len(manifest_files)
    count = 0
    for path in sorted(p for p in store.rglob("*") if p.is_file()):
        if path.suffix.lower() not in {".json", ""} and "manifest" not in path.name.lower():
            continue
        try:
            if path.stat().st_size > 1_000_000:
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if _looks_like_manifest(data):
            count += 1
    return count


def _passport_slug(passport: dict) -> str:
    """Replicate hardware_probe ``--slug``: ``apple-m4-pro-48gb`` style."""
    device = str(passport.get("device") or "unknown")
    name = re.sub(r"[^a-z0-9]+", "-", device.lower()).strip("-") or "unknown"
    memory = passport.get("memory_gb")
    try:
        return f"{name}-{int(memory)}gb" if memory else name
    except (TypeError, ValueError):
        return name


def _manifest_get(manifest: Any, key: str) -> Any:
    if isinstance(manifest, dict):
        return manifest.get(key)
    return getattr(manifest, key, None)


# --------------------------------------------------------------------------
# Subcommands
# --------------------------------------------------------------------------

def _cmd_init(args: argparse.Namespace) -> int:
    identity_mod = _import_repo_module("identity")
    generate = getattr(identity_mod, "generate_identity", None)
    if not callable(generate):
        raise NodeError("identity module does not provide generate_identity()")
    keys_dir = Path(args.keys_dir)
    passphrase = _passphrase_from_env(args)
    try:
        identity_obj = generate(args.name)
    except Exception as exc:
        raise _as_node_error(exc, "could not generate identity") from exc
    try:
        result = _save_identity(identity_mod, identity_obj, keys_dir, passphrase)
    except NodeError:
        raise
    except Exception as exc:
        raise _as_node_error(exc, f"could not save identity to {keys_dir}") from exc

    print(f"lab_id: {_lab_id(identity_obj)}")
    print(f"name: {args.name}")
    print(f"keys_dir: {keys_dir}")
    paths = _collect_key_paths(result, keys_dir)
    if paths:
        for path in paths:
            print(f"key_path: {path}")
    else:
        print(f"key_path: {keys_dir}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    passport = _build_passport()
    if args.json:
        print(json.dumps(passport, indent=2, sort_keys=True))
        return 0

    def fmt(value: Any) -> str:
        return "unknown" if value is None else str(value)

    bandwidth = passport.get(
        "bandwidth_gbps_spec",
        passport.get("bandwidth_gbps", passport.get("bandwidth")),
    )
    print(f"device: {fmt(passport.get('device'))}")
    print(f"class: {fmt(passport.get('class'))}")
    print(f"memory_gb: {fmt(passport.get('memory_gb'))}")
    print(f"bandwidth_gbps_spec: {fmt(bandwidth)}")
    print(f"recommended_runtime: {fmt(passport.get('recommended_runtime'))}")
    if passport.get("recommended_precision") is not None:
        print(f"recommended_precision: {passport['recommended_precision']}")
    env = passport.get("env")
    if isinstance(env, dict) and env:
        print("env:")
        for key in sorted(env):
            print(f"  {key}={env[key]}")
    else:
        print("env: {}")
    return 0


def _cmd_passport(args: argparse.Namespace) -> int:
    identity_mod = _import_repo_module("identity")
    artifacts_mod = _import_repo_module("artifacts")
    passphrase = _passphrase_from_env(args)
    identity_obj = _load_identity(identity_mod, Path(args.keys), passphrase)
    lab_id = _lab_id(identity_obj)

    passport = _build_passport()
    slug = _passport_slug(passport)
    payload = _canonical_json(identity_mod, passport)

    store_cls = getattr(artifacts_mod, "ArtifactStore", None)
    if not callable(store_cls):
        raise NodeError("artifacts module does not provide ArtifactStore")
    try:
        store = store_cls(Path(args.store))
    except Exception as exc:
        raise _as_node_error(exc, f"could not open artifact store {args.store}") from exc
    put = getattr(store, "put", None)
    if not callable(put):
        raise NodeError("ArtifactStore does not provide put()")

    metadata = {"passport_slug": slug}
    attempts = [
        dict(
            kind="hardware-passport",
            payload=payload,
            lab_id=lab_id,
            parents=None,
            licence=args.licence,
            metadata=metadata,
            signer=identity_obj,
        ),
        dict(
            kind="hardware-passport",
            payload=payload,
            lab_id=lab_id,
            licence=args.licence,
            metadata=metadata,
            signer=identity_obj,
        ),
        dict(
            kind="hardware-passport",
            payload=payload,
            lab_id=lab_id,
            licence=args.licence,
            metadata=metadata,
            identity=identity_obj,
        ),
        dict(
            kind="hardware-passport",
            payload=payload,
            lab_id=lab_id,
            licence=args.licence,
            metadata=metadata,
        ),
    ]
    manifest: Any = None
    last_type_error: Exception | None = None
    for kwargs in attempts:
        try:
            manifest = put(**kwargs)
            last_type_error = None
            break
        except TypeError as exc:
            last_type_error = exc
            continue
        except Exception as exc:
            raise _as_node_error(exc, "could not publish hardware passport") from exc
    if last_type_error is not None:
        raise NodeError(f"could not publish hardware passport: {last_type_error}")

    payload_hash = (
        _manifest_get(manifest, "payload_hash")
        or _manifest_get(manifest, "payload_sha256")
        or _manifest_get(manifest, "sha256")
        or _manifest_get(manifest, "hash")
        or _manifest_get(manifest, "id")
        or hashlib.sha256(payload).hexdigest()
    )
    print(f"lab_id: {lab_id}")
    print(f"payload_hash: {payload_hash}")
    print("kind: hardware-passport")
    print(f"licence: {args.licence}")
    print(f"passport_slug: {slug}")
    print(f"store: {Path(args.store)}")
    manifest_hash = _manifest_get(manifest, "manifest_hash")
    if manifest_hash:
        print(f"manifest_hash: {manifest_hash}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    identity_mod = _import_repo_module("identity")
    passphrase = _passphrase_from_env(args)
    identity_obj = _load_identity(identity_mod, Path(args.keys), passphrase)

    print(f"lab_id: {_lab_id(identity_obj)}")
    name = getattr(identity_obj, "name", None)
    if isinstance(name, str) and name:
        print(f"name: {name}")
    print(f"keys: {Path(args.keys)}")
    der = _public_key_der(identity_obj)
    if der is not None:
        fingerprint = hashlib.sha256(der).hexdigest()
        print(f"public_key_fingerprint: {fingerprint}")
        print(f"public_key_sha256: {fingerprint}")
        print(f"public_key_der_bytes: {len(der)}")
    else:
        print("public_key_fingerprint: unknown")
    if args.store is not None:
        store = Path(args.store)
        print(f"store: {store}")
        if not store.exists():
            print(
                f"warning: store not found: {store}; manifest_count is 0",
                file=sys.stderr,
            )
        print(f"manifest_count: {_count_manifests(store)}")
    return 0


# --------------------------------------------------------------------------
# Argument parsing / entry point
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentlab node",
        description="AgentLab node CLI: identity, hardware passport, status.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser(
        "init", help="generate a lab identity and save its keys"
    )
    init_parser.add_argument("--name", required=True, help="lab/node display name")
    init_parser.add_argument("--keys-dir", required=True, help="directory for key files")
    init_parser.add_argument(
        "--passphrase-env",
        default=None,
        metavar="VAR",
        help="name of env var holding the key passphrase (never prompts)",
    )
    init_parser.set_defaults(func=_cmd_init)

    doctor_parser = subparsers.add_parser(
        "doctor", help="probe this machine and print a hardware passport summary"
    )
    doctor_parser.add_argument(
        "--json", action="store_true", help="print the full passport as JSON"
    )
    doctor_parser.set_defaults(func=_cmd_doctor)

    passport_parser = subparsers.add_parser(
        "passport", help="publish this node's hardware passport as a signed artifact"
    )
    passport_parser.add_argument("--store", required=True, help="artifact store directory")
    passport_parser.add_argument(
        "--keys", required=True, help="private key file (or keys directory)"
    )
    passport_parser.add_argument(
        "--passphrase-env", default=None, metavar="VAR",
        help="name of env var holding the key passphrase (never prompts)",
    )
    passport_parser.add_argument(
        "--licence", "--license", dest="licence", default="MIT",
        help="licence recorded in the artifact manifest (default: MIT)",
    )
    passport_parser.set_defaults(func=_cmd_passport)

    status_parser = subparsers.add_parser(
        "status", help="print lab id and public-key fingerprint for loaded keys"
    )
    status_parser.add_argument(
        "--keys", required=True, help="private key file (or keys directory)"
    )
    status_parser.add_argument(
        "--passphrase-env", default=None, metavar="VAR",
        help="name of env var holding the key passphrase (never prompts)",
    )
    status_parser.add_argument(
        "--store", default=None, help="optional artifact store; counts manifests"
    )
    status_parser.set_defaults(func=_cmd_status)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except NodeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ImportError as exc:
        if "cryptography" in str(exc):
            print(f"error: {_CRYPTOGRAPHY_HINT}", file=sys.stderr)
        else:
            print(f"error: could not import a required module: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
