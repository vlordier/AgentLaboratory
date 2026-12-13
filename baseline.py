"""Baseline suites & graduation: the decentralised source of truth.

Specification: docs/BASELINE.md. Three layers, none owned by an operator:

1. **Suite** (``agentlab-baseline-suite/1``) — a frozen evaluation:
   eval-harness artifact hash + dataset hash + target hardware classes
   + metric/direction. The suite_hash pins all of it; editing any byte
   is a new suite (a new epoch), never a silent change.
2. **Baseline records** (``agentlab-baseline-record/1``) — reference
   measurements of a model on a target class, each backed by run
   artifact hashes and measuring labs. Aggregated by median across
   independent replications.
3. **Promotion records** (``agentlab-promotion/1``) — a candidate
   *graduates* against a pinned suite epoch when its replicated,
   target-class metric beats the aggregated baseline by at least the
   policy margin. Promotion records are signed; the registry root
   (merkle over promotion+baseline records) is checkpointed/cosigned
   with the same machinery as the credit ledger
   (distributed_ledger.make_checkpoint over {"height", "root"}).

Competing epochs coexist as forks: a consumer pins the suite_hash it
trusts and verifies any promotion claim against that epoch by
re-running the suite itself. No registry operator can rewrite history:
suite hashes are content-derived and promotion roots are cosigned.
"""

from __future__ import annotations

import hashlib
import statistics

from artifacts import canonical_json, content_hash
from distributed_ledger import merkle_root
from identity import lab_id_from_public_der, verify_json

__all__ = [
    "make_baseline_suite",
    "make_baseline_record",
    "aggregate_baseline",
    "make_graduation_policy",
    "evaluate_graduation",
    "make_promotion_record",
    "verify_promotion",
    "registry_root",
]

_SUITE_SCHEMA = "agentlab-baseline-suite/1"
_RECORD_SCHEMA = "agentlab-baseline-record/1"
_POLICY_SCHEMA = "agentlab-graduation-policy/1"
_PROMOTION_SCHEMA = "agentlab-promotion/1"
_HEX64 = __import__("re").compile(r"^[0-9a-f]{64}$")


def _check_hash(value: str, field: str) -> None:
    if not isinstance(value, str) or not _HEX64.match(value):
        raise ValueError(f"{field} must be a 64-char sha256 hex hash")


def _core_hash(rec: dict, exclude: tuple[str, ...]) -> str:
    core = {k: v for k, v in rec.items() if k not in exclude}
    return content_hash(canonical_json(core))


# ---------------------------------------------------------------------------
# Suite + baseline records
# ---------------------------------------------------------------------------

def make_baseline_suite(*, name: str, version: int, eval_artifact_hash: str,
                        dataset_hash: str, target_classes: list[str],
                        metric_name: str, metric_direction: str,
                        created_by_lab: str, description: str = "",
                        extra: dict | None = None) -> dict:
    """Build a frozen baseline suite. ``suite_hash`` pins every field."""
    _check_hash(eval_artifact_hash, "eval_artifact_hash")
    _check_hash(dataset_hash, "dataset_hash")
    if not target_classes:
        raise ValueError("target_classes must be non-empty")
    if metric_direction not in {"maximize", "minimize"}:
        raise ValueError("metric_direction must be 'maximize' or 'minimize'")
    if int(version) < 1:
        raise ValueError("version must be >= 1")
    suite = {
        "schema": _SUITE_SCHEMA,
        "name": name,
        "version": int(version),
        "eval_artifact_hash": eval_artifact_hash,
        "dataset_hash": dataset_hash,
        "target_classes": list(target_classes),
        "metric_name": metric_name,
        "metric_direction": metric_direction,
        "created_by_lab": created_by_lab,
        "description": description,
        "extra": dict(extra) if extra else {},
    }
    suite["suite_hash"] = _core_hash(suite, exclude=())
    return suite


def make_baseline_record(*, suite: dict, model_name: str, target_slug: str,
                         target_class: str, metric_value: float,
                         run_hashes: list[str], measured_by: list[str],
                         tok_s: float | None = None) -> dict:
    """One lab's reference measurement of a model on a target class."""
    if suite.get("schema") != _SUITE_SCHEMA or "suite_hash" not in suite:
        raise ValueError("suite must be a make_baseline_suite record")
    for h in run_hashes:
        _check_hash(h, "run_hash")
    rec = {
        "schema": _RECORD_SCHEMA,
        "suite_hash": suite["suite_hash"],
        "model_name": model_name,
        "target_slug": target_slug,
        "target_class": target_class,
        "metric_name": suite["metric_name"],
        "metric_value": float(metric_value),
        "tok_s": tok_s,
        "run_hashes": list(run_hashes),
        "measured_by": list(measured_by),
    }
    rec["record_hash"] = _core_hash(rec, exclude=())
    return rec


def aggregate_baseline(records: list[dict]) -> dict:
    """Median-aggregate baseline records for one (suite, model, target).

    All records must share suite_hash/model/target/metric or ValueError.
    Median (not mean) so one outlier lab cannot move the baseline.
    """
    if not records:
        raise ValueError("no baseline records to aggregate")
    keys = {(r["suite_hash"], r["model_name"], r["target_slug"], r["metric_name"]) for r in records}
    if len(keys) != 1:
        raise ValueError(f"baseline records span multiple suites/models/targets: {sorted(keys)}")
    (suite_hash, model_name, target_slug, metric_name), = keys
    classes = {r.get("target_class") for r in records}
    if len(classes) != 1:
        raise ValueError(f"baseline records span target classes: {sorted(map(str, classes))}")
    values = [float(r["metric_value"]) for r in records]
    return {
        "suite_hash": suite_hash,
        "model_name": model_name,
        "target_slug": target_slug,
        "target_class": classes.pop(),
        "metric_name": metric_name,
        "metric_value": statistics.median(values),
        "measurements": len(values),
        "values": sorted(values),
    }


# ---------------------------------------------------------------------------
# Graduation policy + evaluation
# ---------------------------------------------------------------------------

def make_graduation_policy(*, min_improvement_rel: float = 0.02,
                           min_replications: int = 2,
                           require_export: bool = True) -> dict:
    if min_improvement_rel < 0:
        raise ValueError("min_improvement_rel must be >= 0")
    if int(min_replications) < 1:
        raise ValueError("min_replications must be >= 1")
    return {
        "schema": _POLICY_SCHEMA,
        "min_improvement_rel": float(min_improvement_rel),
        "min_replications": int(min_replications),
        "require_export": bool(require_export),
    }


def evaluate_graduation(*, suite: dict, policy: dict, baseline: dict,
                        candidate_metric_value: float, target_slug: str,
                        replication_count: int,
                        has_export: bool = True) -> dict:
    """Decide graduation of a candidate against an aggregated baseline.

    ``baseline`` is aggregate_baseline output (or any dict with
    suite_hash/metric_value/target_slug). Reasons are human-readable;
    ``margin_rel`` is signed improvement relative to baseline
    (positive = candidate better, in the suite's direction).
    """
    reasons: list[str] = []
    if baseline.get("suite_hash") != suite.get("suite_hash"):
        reasons.append("baseline suite_hash does not match suite (wrong epoch)")
    if baseline.get("target_slug") != target_slug:
        reasons.append("baseline target_slug does not match candidate target")
    if baseline.get("target_class") not in suite.get("target_classes", []):
        reasons.append("baseline target_class not in suite target_classes")
    if int(replication_count) < int(policy["min_replications"]):
        reasons.append(
            f"replications {replication_count} < required {policy['min_replications']}")
    if policy.get("require_export") and not has_export:
        reasons.append("export for target class missing")

    base = float(baseline.get("metric_value"))
    cand = float(candidate_metric_value)
    if base == 0:
        margin = 0.0 if cand == 0 else (1.0 if (
            cand > 0 if suite["metric_direction"] == "maximize" else cand < 0) else -1.0)
        improved = margin > 0
    else:
        raw = (cand - base) / abs(base)
        margin = raw if suite["metric_direction"] == "maximize" else -raw
        improved = margin >= float(policy["min_improvement_rel"])
    if not improved:
        reasons.append(
            f"improvement {margin:.4f} below required {policy['min_improvement_rel']}")
    return {
        "graduated": not reasons,
        "reasons": reasons,
        "margin_rel": round(float(margin), 6),
        "baseline_metric": base,
        "candidate_metric": cand,
        "suite_hash": suite.get("suite_hash"),
        "target_slug": target_slug,
    }


# ---------------------------------------------------------------------------
# Promotion records + registry root
# ---------------------------------------------------------------------------

def make_promotion_record(*, candidate_hash: str, suite: dict, target_slug: str,
                          candidate_metric_value: float, baseline_metric_value: float,
                          replication_runs: list[str], model_name: str,
                          export_hash: str | None = None, signer=None) -> dict:
    """Signed record that a candidate graduated under a pinned suite epoch."""
    _check_hash(candidate_hash, "candidate_hash")
    for h in replication_runs:
        _check_hash(h, "replication_run")
    if export_hash is not None:
        _check_hash(export_hash, "export_hash")
    rec = {
        "schema": _PROMOTION_SCHEMA,
        "candidate_hash": candidate_hash,
        "suite_hash": suite["suite_hash"],
        "model_name": model_name,
        "target_slug": target_slug,
        "candidate_metric_value": float(candidate_metric_value),
        "baseline_metric_value": float(baseline_metric_value),
        "replication_runs": list(replication_runs),
        "export_hash": export_hash,
        "signature": None,
        "signer_public_key": None,
    }
    if signer is not None:
        pub_der = signer.public_key_der()
        rec["signer_public_key"] = pub_der.hex()
        rec["lab_id"] = lab_id_from_public_der(pub_der)
        # Sign the core (everything except "signature"/"record_hash") —
        # exactly what verify_promotion recomputes. Signing `rec` as-is
        # would include the placeholder signature=None and never verify.
        rec["signature"] = signer.sign_json(
            {k: v for k, v in rec.items() if k not in ("signature", "record_hash")})
    rec["record_hash"] = _core_hash(rec, exclude=("record_hash",))
    return rec


def verify_promotion(record: dict, suite: dict | None = None,
                     policy: dict | None = None, baseline: dict | None = None) -> bool:
    """Verify a promotion record.

    Always: record integrity (record_hash) + signature/binding if signed
    (signed records must verify; unsigned records verify only on hash —
    such records are NOT trustworthy promotions, see docs/BASELINE.md).
    If suite+policy+baseline are supplied, also re-evaluate graduation.
    """
    try:
        if record.get("schema") != _PROMOTION_SCHEMA:
            return False
        expected = _core_hash(record, exclude=("record_hash",))
        if record.get("record_hash") != expected:
            return False
        if record.get("signature") is not None:
            pub = bytes.fromhex(record.get("signer_public_key") or "")
            if lab_id_from_public_der(pub) != record.get("lab_id"):
                return False
            signed = {k: v for k, v in record.items()
                      if k not in ("signature", "record_hash")}
            if not verify_json(pub, signed, record.get("signature", "")):
                return False
        if suite is not None and record.get("suite_hash") != suite.get("suite_hash"):
            return False
        if suite is not None and policy is not None and baseline is not None:
            result = evaluate_graduation(
                suite=suite, policy=policy, baseline=baseline,
                candidate_metric_value=float(record["candidate_metric_value"]),
                target_slug=record["target_slug"],
                replication_count=len(record.get("replication_runs", [])),
                has_export=record.get("export_hash") is not None,
            )
            if not result["graduated"]:
                return False
            if abs(float(record["baseline_metric_value"]) - float(baseline["metric_value"])) > 1e-9:
                return False
        return True
    except Exception:
        return False


def registry_root(records: list[dict]) -> str:
    """Merkle root over promotion/baseline record hashes (order-free).

    Feed {"height": len(records), "root": registry_root(records)} into
    distributed_ledger.make_checkpoint to cosign/anchor the registry.
    """
    hashes = []
    for rec in records:
        rh = rec.get("record_hash") or _core_hash(rec, exclude=("record_hash",))
        hashes.append(rh)
    return merkle_root(hashes)
