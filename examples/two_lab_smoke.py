"""Two-lab end-to-end smoke example for the decentralised foundation.

Runs the whole Phase 0/1 loop in one process with two simulated labs:
Lab A uses this machine's real hardware passport (Apple M4 Pro);
Lab B is a simulated RTX 5090 node.

    uv run python3 examples/two_lab_smoke.py

Steps: identity init -> signed passport artifacts -> hardware matching
-> task claim/lease -> sandboxed experiment on both labs -> replication
comparison -> reputation receipt + credit earn/spend -> discovery sync
-> federated search. Printed lines are the tutorial; assertions make it
a regression test too (tests/test_example_two_lab.py calls run_smoke()).
"""

from __future__ import annotations

import importlib.util
import re
import tempfile
from pathlib import Path

import artifacts
import coordination
import credits
import discovery
import identity
import reputation
import sandbox
import searchindex

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_hardware_probe():
    spec = importlib.util.spec_from_file_location(
        "hardware_probe", REPO_ROOT / "scripts" / "hardware_probe.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_smoke(base_dir: str | Path | None = None) -> dict:
    tmp = Path(base_dir) if base_dir else Path(tempfile.mkdtemp())
    steps: list[str] = []

    # 1. Identities (encrypted key persistence round-trips).
    lab_a = identity.generate_identity("lab-a-m4pro")
    lab_b = identity.generate_identity("lab-b-5090")
    lab_c = identity.generate_identity("lab-c-verifier")
    key_path, _ = identity.save_identity(lab_a, tmp / "keysA", passphrase="pw-a")
    assert identity.load_identity(key_path, passphrase="pw-a").lab_id == lab_a.lab_id
    steps.append(f"1 identities OK labA={lab_a.lab_id[:16]}… labB={lab_b.lab_id[:16]}…")

    # 2. Hardware passports published as signed artifacts.
    passport_a = _load_hardware_probe().build_passport()
    passport_b = {"device": "NVIDIA GeForce RTX 5090", "class": "nvidia-cuda",
                  "memory_gb": 32.0, "bandwidth_gbps_spec": 1792.0,
                  "compute_capability": "12.0"}
    store_a, store_b = artifacts.ArtifactStore(tmp / "storeA"), artifacts.ArtifactStore(tmp / "storeB")
    man_a = store_a.put("hardware-passport", identity.canonical_json(passport_a), lab_a.lab_id, signer=lab_a)
    man_b = store_b.put("hardware-passport", identity.canonical_json(passport_b), lab_b.lab_id, signer=lab_b)
    assert store_a.verify_manifest(man_a) and store_b.verify_manifest(man_b)
    steps.append("2 signed passport artifacts verified OK")

    # 3. Hardware matching: task envelope vs both passports.
    task = artifacts.make_task_envelope(
        task_kind="experiment", description="two-lab smoke",
        metric_name="metric", weights_gb={"bf16": 13.8, "fp8": 6.9},
        kv_gb_per_seq=0.5, runtime_needs=["cuda-fp8", "metal"])
    fit_a, _ = coordination.fits_envelope(passport_a, task)
    fit_b, _ = coordination.fits_envelope(passport_b, task)
    assert fit_a and fit_b
    score_a = coordination.match_score(passport_a, task)
    score_b = coordination.match_score(passport_b, task)
    steps.append(f"3 hardware matching OK scoreA={score_a:.0f} (M4) scoreB={score_b:.0f} (5090)")

    # 4. Claim / lease coordination.
    ledger = coordination.ClaimLedger(tmp / "claims.jsonl")
    ledger.claim("task-smoke-1", lab_a, lease_s=300)
    try:
        ledger.claim("task-smoke-1", lab_b, lease_s=300)
        raise AssertionError("double claim should have been rejected")
    except coordination.AlreadyClaimedError:
        pass
    ledger.release("task-smoke-1", lab_a)
    ledger.claim("task-smoke-1", lab_b, lease_s=300)
    assert ledger.verify_chain()
    steps.append("4 claim/lease/release + chain OK")

    # 5. Sandboxed experiment on both labs + replication comparison.
    code = "print('metric: 42.5')"
    out_a = sandbox.run_sandboxed(code, timeout_s=10, env_extra={"MY_SECRET_KEY": "leak"})
    out_b = sandbox.run_sandboxed(code, timeout_s=10)
    assert out_a["returncode"] == 0 and "leak" not in out_a["stdout"]
    metric = lambda out: float(re.search(r"metric: ([\d.]+)", out).group(1))  # noqa: E731
    run_a = artifacts.make_experiment_run(task_hash="task-smoke-1", lab_id=lab_a.lab_id,
                                          metric_name="metric", metric_value=metric(out_a["stdout"]),
                                          status="completed", passport_slug="apple-m4-pro-48gb")
    run_b = artifacts.make_experiment_run(task_hash="task-smoke-1", lab_id=lab_b.lab_id,
                                          metric_name="metric", metric_value=metric(out_b["stdout"]),
                                          status="completed", passport_slug="nvidia-rtx5090-32gb")
    cmp = reputation.compare_runs(run_a, run_b)
    assert cmp["verdict"] == "agree", cmp
    steps.append("5 sandboxed runs replicated (agree) OK")

    # 6. Reputation receipt + credit earn/spend (A pays B for replication work).
    receipts = reputation.ReceiptLedger(tmp / "receipts.jsonl")
    receipts.issue_for_comparison(lab_a, run_a, run_b)
    assert receipts.verify_chain() and receipts.reputation(lab_b.lab_id)["score"] > 0
    credit_ledger = credits.CreditLedger(tmp / "credits.jsonl")
    # Earns need a 64-hex artifact reference (nullifier), a verifier
    # quorum (lab_a issuer + lab_c cosigner), and — for seconds work
    # naming a passport class — the class-table hardware factor.
    credit_ledger.issue_earn(
        lab_a, lab_b.lab_id, "experiment_seconds", 3600,
        hardware_factor=credits.CLASS_HARDWARE_FACTORS["nvidia-rtx5090-32gb"],
        passport_slug="nvidia-rtx5090-32gb",
        reference=artifacts.content_hash(b"smoke-work"),
        cosigner_identities=(lab_c,))
    bal_b = credit_ledger.balance(lab_b.lab_id)
    credit_ledger.issue_spend(lab_b, min(10.0, bal_b), credit_to=lab_a.lab_id,
                              reason="inference tokens")
    assert credit_ledger.verify_chain()
    steps.append(f"6 receipt + credits OK (B earned {bal_b:.1f} credits)")

    # 7. Discovery announcement sync + federated search.
    log_a = discovery.AnnouncementLog(tmp / "announceA.jsonl")
    log_a.publish(lab_a, topic="agentlab/smoke", kind="experiment-run",
                  artifact_hash=man_a["payload_hash"])
    log_b = discovery.AnnouncementLog(tmp / "announceB.jsonl")
    assert log_b.sync_from(tmp / "announceA.jsonl") == 1
    index = searchindex.LocalIndex()
    index.add("paper1", "distributed autoresearch experiments on MoE hardware")
    index.add("paper2", "cooking recipes for pasta")
    assert searchindex.federated_search("autoresearch MoE hardware", [index])[0][0] == "paper1"
    steps.append("7 discovery sync + federated search OK")

    return {"steps": steps, "lab_a": lab_a.lab_id, "lab_b": lab_b.lab_id,
            "score_a": score_a, "score_b": score_b, "credits_b": bal_b}


def main() -> int:
    result = run_smoke()
    for line in result["steps"]:
        print(line)
    print("E2E_SMOKE_ALL_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
