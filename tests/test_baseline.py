"""Tests for baseline.py: suites, aggregation, graduation, promotion records."""

import pytest

from baseline import (
    aggregate_baseline,
    evaluate_graduation,
    make_baseline_record,
    make_baseline_suite,
    make_graduation_policy,
    make_promotion_record,
    registry_root,
    verify_promotion,
)
from identity import generate_identity

EVAL_HASH = "a" * 64
DATA_HASH = "b" * 64
RUN1, RUN2, RUN3 = "c" * 64, "d" * 64, "e" * 64


def _suite(**kw):
    base = dict(
        name="olmoe-freeze", version=1, eval_artifact_hash=EVAL_HASH,
        dataset_hash=DATA_HASH, target_classes=["apple-silicon-unified", "nvidia-cuda"],
        metric_name="val_loss", metric_direction="minimize",
        created_by_lab="lab:creator",
    )
    base.update(kw)
    return make_baseline_suite(**base)


def _baseline_records(suite, values=(2.41, 2.39, 2.55)):
    recs = []
    for i, v in enumerate(values):
        recs.append(make_baseline_record(
            suite=suite, model_name="OLMoE-1B-7B", target_slug="apple-m4-pro-48gb",
            target_class="apple-silicon-unified", metric_value=v,
            run_hashes=[[RUN1, RUN2, RUN3][i]], measured_by=[f"lab:m{i}"]))
    return recs


def test_suite_hash_pins_everything():
    s1, s2 = _suite(), _suite()
    assert s1["suite_hash"] == s2["suite_hash"]  # deterministic
    assert _suite(version=2)["suite_hash"] != s1["suite_hash"]
    assert _suite(eval_artifact_hash="f" * 64)["suite_hash"] != s1["suite_hash"]
    with pytest.raises(ValueError):
        _suite(eval_artifact_hash="not-a-hash")
    with pytest.raises(ValueError):
        _suite(metric_direction="sideways")


def test_aggregate_baseline_median_and_validation():
    suite = _suite()
    agg = aggregate_baseline(_baseline_records(suite))
    assert agg["metric_value"] == pytest.approx(2.41)  # median of 2.39/2.41/2.55
    assert agg["measurements"] == 3
    assert agg["target_class"] == "apple-silicon-unified"
    other = _suite(version=2)
    with pytest.raises(ValueError):
        aggregate_baseline(_baseline_records(suite) + _baseline_records(other))
    with pytest.raises(ValueError):
        aggregate_baseline([])


def test_graduation_pass_and_failures():
    suite = _suite()
    agg = aggregate_baseline(_baseline_records(suite))
    policy = make_graduation_policy(min_improvement_rel=0.02, min_replications=2)
    ok = evaluate_graduation(suite=suite, policy=policy, baseline=agg,
                             candidate_metric_value=2.33, target_slug="apple-m4-pro-48gb",
                             replication_count=2, has_export=True)
    assert ok["graduated"] is True and ok["margin_rel"] > 0.03

    small = evaluate_graduation(suite=suite, policy=policy, baseline=agg,
                                candidate_metric_value=2.40, target_slug="apple-m4-pro-48gb",
                                replication_count=2, has_export=True)
    assert small["graduated"] is False  # below 2% margin

    few_reps = evaluate_graduation(suite=suite, policy=policy, baseline=agg,
                                   candidate_metric_value=2.33, target_slug="apple-m4-pro-48gb",
                                   replication_count=1, has_export=True)
    assert few_reps["graduated"] is False

    no_export = evaluate_graduation(suite=suite, policy=policy, baseline=agg,
                                    candidate_metric_value=2.33, target_slug="apple-m4-pro-48gb",
                                    replication_count=2, has_export=False)
    assert no_export["graduated"] is False

    wrong_epoch = evaluate_graduation(suite=_suite(version=2), policy=policy, baseline=agg,
                                      candidate_metric_value=2.33, target_slug="apple-m4-pro-48gb",
                                      replication_count=2, has_export=True)
    assert wrong_epoch["graduated"] is False  # suite mismatch


def test_promotion_record_sign_verify_and_tamper():
    suite = _suite()
    agg = aggregate_baseline(_baseline_records(suite))
    policy = make_graduation_policy()
    signer = generate_identity("promoter")
    rec = make_promotion_record(
        candidate_hash="1" * 64, suite=suite, target_slug="apple-m4-pro-48gb",
        candidate_metric_value=2.33, baseline_metric_value=agg["metric_value"],
        replication_runs=[RUN1, RUN2], model_name="OLMoE-1B-7B",
        export_hash="2" * 64, signer=signer)
    assert rec["lab_id"] == signer.lab_id
    assert verify_promotion(rec) is True
    assert verify_promotion(rec, suite=suite, policy=policy, baseline=agg) is True
    # wrong epoch fails
    assert verify_promotion(rec, suite=_suite(version=2)) is False
    # tampered metric breaks hash/signature
    tampered = dict(rec, candidate_metric_value=1.0)
    assert verify_promotion(tampered) is False
    # unsigned record: hash-only integrity (documented weak form)
    unsigned = make_promotion_record(
        candidate_hash="1" * 64, suite=suite, target_slug="apple-m4-pro-48gb",
        candidate_metric_value=2.33, baseline_metric_value=agg["metric_value"],
        replication_runs=[RUN1, RUN2], model_name="OLMoE-1B-7B", export_hash="2" * 64)
    assert verify_promotion(unsigned) is True  # integrity only


def test_registry_root_order_independent():
    suite = _suite()
    recs = _baseline_records(suite)
    r1 = registry_root(recs)
    r2 = registry_root(list(reversed(recs)))
    assert r1 == r2 and len(r1) == 64
    assert registry_root(recs[:2]) != r1


def test_maximize_direction():
    suite = _suite(metric_name="accuracy", metric_direction="maximize")
    recs = [make_baseline_record(suite=suite, model_name="M", target_slug="nvidia-rtx5090-32gb",
                                 target_class="nvidia-cuda", metric_value=v,
                                 run_hashes=[RUN1], measured_by=["lab:x"])
            for v in (0.70, 0.72)]
    agg = aggregate_baseline(recs)
    policy = make_graduation_policy(min_improvement_rel=0.02, min_replications=1)
    res = evaluate_graduation(suite=suite, policy=policy, baseline=agg,
                              candidate_metric_value=0.75, target_slug="nvidia-rtx5090-32gb",
                              replication_count=1, has_export=True)
    assert res["graduated"] is True
