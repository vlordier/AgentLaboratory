"""Content-addressed, signed artifacts for AgentLab (``agentlab-artifact/1``).

Layout under the store root::

    <root>/objects/<hash[:2]>/<hash>     # payloads, sha256 of the bytes
    <root>/manifests/<hash>.json         # one manifest per payload hash

A manifest is a small JSON dict describing a payload.  When a signer is
given to :meth:`ArtifactStore.put`, the manifest is signed over the
manifest *without* the ``"signature"`` key (``"signer_public_key"`` is
included in the signed object)::

    signature = signer.sign_json({k: v for k, v in manifest.items()
                                   if k != "signature"})

Signing/verifying is duck-typed against the ``identity`` contract
(``LabIdentity.sign_json`` / ``public_key_der`` and
``verify_json(public_der, obj, signature_hex)``).  ``identity`` is
imported lazily inside :func:`ArtifactStore.verify_manifest`, so this
module imports and works for unsigned artifacts even when ``identity``
(or its crypto backend) is unavailable at import time.

Authenticity binding: a signed manifest is only valid when the lab id
derived from ``signer_public_key`` (``"lab:" + sha256(der)``, via
``identity.lab_id_from_public_der`` when available) equals the
manifest ``lab_id``; ``put`` enforces the same binding for its signer,
manifests are immutable across labs/signers, hashes must be exactly
64 lowercase hex chars, and resolved store paths must stay inside the
store root (payload symlinks are rejected on read).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

__all__ = [
    "canonical_json",
    "content_hash",
    "ArtifactStore",
    "make_task_envelope",
    "make_experiment_run",
    "make_export_manifest",
    "make_campaign",
    "now_iso",
]

_ARTIFACT_SCHEMA = "agentlab-artifact/1"
_TASK_SCHEMA = "agentlab-task/1"
_RUN_SCHEMA = "agentlab-run/1"


def canonical_json(obj) -> bytes:
    """Canonical JSON encoding: sorted keys, compact separators, UTF-8.

    Identical definition to ``identity.canonical_json`` so that bytes
    signed via ``sign_json`` match bytes checked via ``verify_json``.
    """
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def content_hash(data: bytes) -> str:
    """SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def now_iso() -> str:
    """Current UTC time as ISO-8601 with a ``Z`` suffix."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _load_verify_json():
    """Return ``identity.verify_json`` or ``None`` if unavailable.

    Imported lazily (and never cached at module import time) so this
    module works when ``identity`` signing is unavailable, and so tests
    / callers can supply an ``identity`` module via ``sys.modules``.
    """
    try:
        from identity import verify_json
    except Exception:
        return None
    return verify_json


def _der_bytes(value) -> bytes:
    """Normalise a public-key value (DER bytes or hex str) to bytes."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return bytes.fromhex(text)
        except ValueError:
            return text.encode("utf-8")
    raise TypeError("public key must be bytes or a hex str")


def _lab_id_from_public_der(pub_der) -> str:
    """``"lab:" + sha256(pub_der).hexdigest()``, lazily via identity.

    Prefers ``identity.lab_id_from_public_der`` when importable and
    falls back to the identical local definition, so this module keeps
    working before/without that helper landing in ``identity``.
    """
    der = _der_bytes(pub_der)
    try:
        from identity import lab_id_from_public_der as _identity_fn
    except Exception:
        _identity_fn = None
    if _identity_fn is not None:
        try:
            result = _identity_fn(der)
        except Exception:
            result = None
        if isinstance(result, str) and result:
            return result
    return "lab:" + hashlib.sha256(der).hexdigest()


def _valid_hash(payload_hash) -> bool:
    """Exactly 64 lowercase hex chars (a sha256 hex digest)."""
    return (
        isinstance(payload_hash, str)
        and len(payload_hash) == 64
        and all(ch in "0123456789abcdef" for ch in payload_hash)
    )


class ArtifactStore:
    """Filesystem content-addressed store for payloads + manifests."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.objects_dir = self.root / "objects"
        self.manifests_dir = self.root / "manifests"

    # -- paths ---------------------------------------------------------

    def _payload_path(self, payload_hash: str) -> Path:
        return self.objects_dir / payload_hash[:2] / payload_hash

    def _manifest_path(self, payload_hash: str) -> Path:
        return self.manifests_dir / f"{payload_hash}.json"

    def _ensure_inside_root(self, path: Path) -> Path:
        """Return ``path.resolve()`` or raise ``ValueError`` if it escapes.

        Resolved payload/manifest paths must stay inside the store root
        before any read or write (symlinked directories must not let a
        path point outside the store).
        """
        resolved = path.resolve()
        if not resolved.is_relative_to(self.root.resolve()):
            raise ValueError(f"path escapes artifact store: {path}")
        return resolved

    # -- writing -------------------------------------------------------

    def put(
        self,
        kind: str,
        payload: bytes,
        lab_id: str,
        parents: list[str] | None = None,
        licence: str = "MIT",
        metadata: dict | None = None,
        signer=None,
    ) -> dict:
        """Store ``payload`` and its manifest; return the manifest dict.

        Dedupe: the payload is addressed by its content hash, so putting
        the same bytes again by the same lab overwrites the identical
        payload file (and that hash's manifest file).

        Raises ``ValueError`` if a signer is given whose derived lab id
        (``lab_id_from_public_der(signer.public_key_der())``) does not
        equal ``lab_id``, or if a manifest already exists for this hash
        under a different lab / different signer (manifests are
        immutable across labs and signers).
        """
        payload_bytes = bytes(payload)
        payload_hash = content_hash(payload_bytes)

        signer_der: bytes | None = None
        if signer is not None:
            signer_der = _der_bytes(signer.public_key_der())
            derived_lab = _lab_id_from_public_der(signer_der)
            if lab_id != derived_lab:
                raise ValueError(
                    "lab_id does not match signer public key: "
                    f"lab_id={lab_id!r} derived={derived_lab!r}"
                )

        payload_path = self._payload_path(payload_hash)
        manifest_path = self._manifest_path(payload_hash)
        self._ensure_inside_root(payload_path)
        self._ensure_inside_root(manifest_path)

        # Manifest immutability: never let another lab (or an unsigned /
        # differently-signed put) overwrite an existing manifest.
        if manifest_path.is_symlink() or manifest_path.is_file():
            try:
                existing = json.loads(
                    manifest_path.read_text(encoding="utf-8")
                )
            except Exception as exc:
                raise ValueError(
                    "manifest exists for payload but is unreadable"
                ) from exc
            if not isinstance(existing, dict):
                raise ValueError(
                    "manifest exists for payload but is unreadable"
                )
            if existing.get("lab_id") != lab_id:
                raise ValueError(
                    "manifest exists for payload under different lab"
                )
            if existing.get("signature"):
                existing_pub = existing.get("signer_public_key")
                existing_pub_hex = (
                    str(existing_pub).strip().lower()
                    if isinstance(existing_pub, str)
                    else (
                        bytes(existing_pub).hex()
                        if isinstance(existing_pub, (bytes, bytearray))
                        else None
                    )
                )
                if signer_der is None or existing_pub_hex != signer_der.hex():
                    raise ValueError(
                        "manifest exists for payload under different signer"
                    )

        # Atomic payload write: temp file in the same dir + os.replace.
        payload_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_inside_root(payload_path)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(payload_path.parent),
            prefix=payload_path.name + ".",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload_bytes)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, payload_path)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)  # type: ignore[call-arg]
            except Exception:
                pass
            raise

        manifest: dict = {
            "schema": _ARTIFACT_SCHEMA,
            "kind": kind,
            "lab_id": lab_id,
            "created_at": now_iso(),
            "payload_hash": payload_hash,
            "payload_size": len(payload_bytes),
            "parents": list(parents) if parents is not None else [],
            "licence": licence,
            "metadata": dict(metadata) if metadata is not None else {},
            "signature": None,
            "signer_public_key": None,
        }

        if signer is not None:
            assert signer_der is not None
            manifest["signer_public_key"] = signer_der.hex()
            # Signed object: manifest WITHOUT "signature"
            # (signer_public_key included).
            signed_obj = {
                k: v for k, v in manifest.items() if k != "signature"
            }
            manifest["signature"] = signer.sign_json(signed_obj)

        self.manifests_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_inside_root(manifest_path)
        manifest_path.write_text(
            json.dumps(
                manifest, indent=2, sort_keys=True, ensure_ascii=False
            ),
            encoding="utf-8",
        )
        return manifest

    # -- reading -------------------------------------------------------

    def get_manifest(self, payload_hash: str) -> dict:
        """Load the manifest for ``payload_hash``.

        Raises:
            FileNotFoundError: if no manifest exists for the hash.
        """
        if not _valid_hash(payload_hash):
            raise FileNotFoundError(
                f"manifest not found for payload_hash {payload_hash!r}"
            )
        path = self._manifest_path(payload_hash)
        self._ensure_inside_root(path)
        if not path.is_file():
            raise FileNotFoundError(
                f"manifest not found for payload_hash {payload_hash!r}: {path}"
            )
        return json.loads(path.read_text(encoding="utf-8"))

    def read_payload(self, payload_hash: str) -> bytes:
        """Return the payload bytes for ``payload_hash``.

        Raises:
            FileNotFoundError: if no payload exists for the hash.
            ValueError: if the resolved path escapes the store root or
                the payload file itself is a symlink.
        """
        if not _valid_hash(payload_hash):
            raise FileNotFoundError(
                f"payload not found for payload_hash {payload_hash!r}"
            )
        path = self._payload_path(payload_hash)
        self._ensure_inside_root(path)
        if path.is_symlink():
            raise ValueError(f"payload path is a symlink: {path}")
        if not path.is_file():
            raise FileNotFoundError(
                f"payload not found for payload_hash {payload_hash!r}: {path}"
            )
        return path.read_bytes()

    def list_manifests(self) -> list[dict]:
        """All manifests in the store, sorted by payload hash."""
        if not self.manifests_dir.is_dir():
            return []
        manifests: list[dict] = []
        for path in sorted(self.manifests_dir.glob("*.json")):
            try:
                self._ensure_inside_root(path)
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(manifest, dict):
                manifests.append(manifest)
        return manifests

    # -- verification --------------------------------------------------

    def verify_manifest(self, manifest: dict) -> bool:
        """True iff payload hash/size match, the signature verifies, and
        the signer's derived lab id equals the manifest ``lab_id``.

        "Verified" means *authentic*: an unsigned manifest (no
        ``signature`` / ``signer_public_key``) returns ``False``.
        Never raises: any mismatch, missing payload/manifest field, or
        unavailable/broken verifier returns ``False``.
        """
        try:
            if not isinstance(manifest, dict):
                return False
            payload_hash = manifest.get("payload_hash")
            if not _valid_hash(payload_hash):
                return False

            try:
                data = self.read_payload(payload_hash)
            except Exception:
                return False
            if content_hash(data) != payload_hash:
                return False
            if manifest.get("payload_size") != len(data):
                return False

            signature = manifest.get("signature")
            signer_public_key = manifest.get("signer_public_key")
            # Unsigned manifests are not authentic: verified == signed
            # by the key derived from the claimed lab id.
            if not signature or not signer_public_key:
                return False
            verify_json = _load_verify_json()
            if verify_json is None:
                return False
            try:
                pub_der = _der_bytes(signer_public_key)
            except Exception:
                return False
            if _lab_id_from_public_der(pub_der) != manifest.get("lab_id"):
                return False
            signed_obj = {
                k: v for k, v in manifest.items() if k != "signature"
            }
            result = verify_json(pub_der, signed_obj, signature)
            return bool(result)
        except Exception:
            return False

    def verify(self, payload_hash: str) -> bool:
        """Convenience: load the manifest for ``payload_hash`` and verify it."""
        try:
            manifest = self.get_manifest(payload_hash)
        except Exception:
            return False
        return self.verify_manifest(manifest)


def make_task_envelope(
    *,
    task_kind: str,
    description: str = "",
    metric_name: str,
    metric_direction: str = "maximize",
    time_budget_s: int = 300,
    weights_gb: dict | None = None,
    kv_gb_per_seq: float = 0.5,
    context_tokens: int = 4096,
    min_memory_gb: float | None = None,
    min_bandwidth_gbps: float | None = None,
    target_class: str | None = None,
    runtime_needs: list[str] | None = None,
    extra: dict | None = None,
) -> dict:
    """Build an ``agentlab-task/1`` task envelope dict.

    ``target_class`` (default ``None``, for backwards compatibility)
    names the preferred hardware class for the task (e.g.
    ``"nvidia-cuda"``); coordination may use it as a match-score
    affinity signal.
    """
    if metric_direction not in ("maximize", "minimize"):
        raise ValueError(
            "metric_direction must be 'maximize' or 'minimize', "
            f"got {metric_direction!r}"
        )
    return {
        "schema": _TASK_SCHEMA,
        "task_kind": task_kind,
        "description": description,
        "metric": {"name": metric_name, "direction": metric_direction},
        "time_budget_s": time_budget_s,
        "weights_gb": dict(weights_gb) if weights_gb else {},
        "kv_gb_per_seq": kv_gb_per_seq,
        "context_tokens": context_tokens,
        "min_memory_gb": min_memory_gb,
        "min_bandwidth_gbps": min_bandwidth_gbps,
        "target_class": target_class,
        "runtime_needs": list(runtime_needs) if runtime_needs else [],
        "extra": dict(extra) if extra else {},
    }


_RUN_STATUSES = ("completed", "crash", "timeout", "discard")


def make_experiment_run(
    *,
    task_hash: str,
    lab_id: str,
    metric_name: str,
    metric_value: float | None,
    status: str,
    passport_slug: str | None = None,
    log_hash: str | None = None,
    commit: str | None = None,
    extra: dict | None = None,
) -> dict:
    """Build an ``agentlab-run/1`` experiment-run record dict."""
    if status not in _RUN_STATUSES:
        raise ValueError(
            f"status must be one of {list(_RUN_STATUSES)}, got {status!r}"
        )
    return {
        "schema": _RUN_SCHEMA,
        "task_hash": task_hash,
        "lab_id": lab_id,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "status": status,
        "passport_slug": passport_slug,
        "log_hash": log_hash,
        "commit": commit,
        "extra": dict(extra) if extra else {},
        "created_at": now_iso(),
    }


_EXPORT_SCHEMA = "agentlab-export/1"
_EXPORT_FORMATS = {"safetensors", "gguf", "mlx", "onnx", "awq", "gptq"}


def make_export_manifest(
    *,
    master_hash: str,
    target_passport_slug: str,
    target_class: str,
    format: str,
    quantization: str,
    dtype: str,
    source_lab_id: str,
    eval_metric_name: str | None = None,
    eval_metric_value: float | None = None,
    extra: dict | None = None,
) -> dict:
    """Build an ``agentlab-export/1`` cross-hardware export record.

    One trained master checkpoint (safetensors, hardware-neutral) is
    exported per target hardware class: e.g. GGUF-Q6 for Apple Silicon,
    FP8 for RTX 5090/Hopper, BF16/INT-Marlin for A100. The eval fields
    record the metric measured *on the target class* (replicated per
    DISTRIBUTED.md) — an export without target-class eval is a claim,
    not a result. See docs/PRIVACY.md §cross-hardware pipeline.
    """
    if format not in _EXPORT_FORMATS:
        raise ValueError(
            f"format must be one of {sorted(_EXPORT_FORMATS)}, got {format!r}"
        )
    if not quantization:
        raise ValueError("quantization must be non-empty (e.g. 'bf16', 'fp8', 'Q4_K_M')")
    if not master_hash or not target_passport_slug:
        raise ValueError("master_hash and target_passport_slug are required")
    # Export gate: an export without a target-class eval is a claim,
    # not a result, so both eval fields are required (not None).
    if (
        eval_metric_name is None
        or (isinstance(eval_metric_name, str) and not eval_metric_name.strip())
        or eval_metric_value is None
    ):
        raise ValueError(
            "eval_metric_name and eval_metric_value are required for "
            "export (export gate: target-class eval is mandatory)"
        )
    return {
        "schema": _EXPORT_SCHEMA,
        "master_hash": master_hash,
        "target_passport_slug": target_passport_slug,
        "target_class": target_class,
        "format": format,
        "quantization": quantization,
        "dtype": dtype,
        "source_lab_id": source_lab_id,
        "eval_metric": {"name": eval_metric_name, "value": eval_metric_value},
        "extra": dict(extra) if extra else {},
        "created_at": now_iso(),
    }


_CAMPAIGN_SCHEMA = "agentlab-campaign/1"
_STACK_DIMENSIONS = {"engine", "architecture", "data", "training", "quantization", "serving"}


def make_campaign(
    *,
    model_name: str,
    train_pool_classes: list[str],
    target_class: str,
    target_passport_slug: str,
    metric_name: str,
    metric_direction: str = "maximize",
    stack_dimensions: list[str] | None = None,
    master_format: str = "safetensors",
    export_format: str = "gguf",
    export_quantization: str = "Q4_K_M",
    time_budget_s: int = 300,
    data_class: str = "public",
    extra: dict | None = None,
) -> dict:
    """Build an ``agentlab-campaign/1`` research-campaign record.

    A campaign is the unit of research in the hardware-targeted design
    (docs/CAMPAIGNS.md): optimise a *model* for a *target hardware
    class*, experimenting anywhere in the stack (inference engine,
    architecture, data, training recipe, quantization, serving) while
    the metric is measured on the target class. Training may run on an
    entirely different pool (e.g. cheap V100s) than the inference target
    (e.g. Apple M4 laptops): the master checkpoint is hardware-neutral
    and each target export/eval is a tracked artifact.
    """
    if not train_pool_classes:
        raise ValueError("train_pool_classes must be non-empty")
    if metric_direction not in {"maximize", "minimize"}:
        raise ValueError("metric_direction must be 'maximize' or 'minimize'")
    dims = list(stack_dimensions) if stack_dimensions else sorted(_STACK_DIMENSIONS)
    unknown = set(dims) - _STACK_DIMENSIONS
    if unknown:
        raise ValueError(f"unknown stack dimensions {sorted(unknown)}; allowed {sorted(_STACK_DIMENSIONS)}")
    if data_class not in {"public", "lab-private", "secret-until-reveal", "regulated"}:
        raise ValueError("data_class must be public|lab-private|secret-until-reveal|regulated")
    return {
        "schema": _CAMPAIGN_SCHEMA,
        "model_name": model_name,
        "master_format": master_format,
        "train_pool_classes": list(train_pool_classes),
        "target_class": target_class,
        "target_passport_slug": target_passport_slug,
        "export_format": export_format,
        "export_quantization": export_quantization,
        "metric": {"name": metric_name, "direction": metric_direction},
        "stack_dimensions": dims,
        "time_budget_s": int(time_budget_s),
        "data_class": data_class,
        "extra": dict(extra) if extra else {},
        "created_at": now_iso(),
    }
