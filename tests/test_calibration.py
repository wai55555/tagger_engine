"""較正コア（材料非依存スライス）の性質・往復・不正値テスト。

サンプル画像の取得や実測値は扱わない。選択規則、保存形式、注入点、
提案抑止、保存層の遷移の純粋な振る舞いだけを固定する。
"""
from __future__ import annotations

import dataclasses
import inspect
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import tagger_engine
from tagger_engine import (
    CALIBRATION_COMPOSITIONS,
    CALIBRATION_MATERIAL_SOURCES,
    CALIBRATION_SCHEMA_VERSION,
    CalibrationApplication,
    CalibrationAutoResolution,
    CalibrationContext,
    CalibrationSample,
    CalibrationSelection,
    CalibrationTransition,
    CalibrationValues,
    apply_calibration,
    calibration_payload_problems,
    calibration_proposal_suppressed,
    calibration_save_problems,
    deserialize_calibration,
    make_calibration_payload,
    resolve_auto_calibration,
    resolve_batch_workers,
    resolve_batch_workers_with_calibration,
    select_calibration,
    serialize_calibration,
    transition_calibration_storage,
)
from tagger_engine import calibration as calibration_module

ROOT = Path(__file__).resolve().parent.parent

PUBLIC_CALIBRATION_NAMES = (
    "CALIBRATION_COMPOSITIONS",
    "CALIBRATION_MATERIAL_SOURCES",
    "CALIBRATION_SCHEMA_VERSION",
    "CalibrationApplication",
    "CalibrationAutoResolution",
    "CalibrationContext",
    "CalibrationSample",
    "CalibrationSelection",
    "CalibrationTransition",
    "CalibrationValues",
    "apply_calibration",
    "calibration_payload_problems",
    "calibration_proposal_suppressed",
    "calibration_save_problems",
    "deserialize_calibration",
    "make_calibration_payload",
    "resolve_auto_calibration",
    "resolve_batch_workers_with_calibration",
    "select_calibration",
    "serialize_calibration",
    "transition_calibration_storage",
)


def _valid_payload(**overrides):
    values = {
        "app": "app-a",
        "model_identity": "model-1:weights-1:tags-1",
        "effective_provider": "CUDAExecutionProvider",
        "onnx_threads": 4,
        "material_source": "original",
        "batch": 8,
        "workers": 2,
        "composition": "measured",
        "full_verification": False,
    }
    values.update(overrides)
    return make_calibration_payload(**values)


def _valid_context(**overrides):
    values = {
        "app": "app-a",
        "model_identity": "model-1:weights-1:tags-1",
        "effective_provider": "CUDAExecutionProvider",
        "onnx_threads": 4,
        "max_batch": 16,
        "fixed_batch_dim": None,
        "material_source": "original",
    }
    values.update(overrides)
    return CalibrationContext(**values)


# --- 公開面 -----------------------------------------------------------------

def test_calibration_names_are_reexported_from_package_root():
    for name in PUBLIC_CALIBRATION_NAMES:
        assert hasattr(tagger_engine, name), name
        assert getattr(tagger_engine, name) is getattr(calibration_module, name)
        assert name in tagger_engine.__all__
    assert CALIBRATION_SCHEMA_VERSION == 1


def test_calibration_import_has_no_side_effects_and_does_not_load_ort(tmp_path):
    code = (
        "import sys\n"
        "import tagger_engine\n"
        "import tagger_engine.calibration\n"
        "print('onnxruntime' in sys.modules)\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(tmp_path), env=env,
        capture_output=True, text=True, encoding="utf-8", timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("False")
    assert list(tmp_path.iterdir()) == []


# --- 選択規則（膝点・クランプ・失敗除外） -----------------------------------

def test_select_calibration_picks_knee_not_maximum_throughput():
    samples = [
        CalibrationSample(batch=1, workers=1, throughput=10.0),
        CalibrationSample(batch=2, workers=1, throughput=60.0),
        CalibrationSample(batch=4, workers=1, throughput=100.0),
    ]
    selection = select_calibration(samples, knee_fraction=0.5)
    assert isinstance(selection, CalibrationSelection)
    assert selection.adopted is True
    assert selection.values == CalibrationValues(batch=2, workers=1)
    assert selection.reason == "knee"
    assert selection.max_throughput == 100.0
    assert selection.threshold == 50.0


def test_select_calibration_uses_resource_order_for_smallest_configuration():
    samples = [
        CalibrationSample(batch=2, workers=3, throughput=100.0),  # product 6
        CalibrationSample(batch=4, workers=1, throughput=100.0),  # product 4
        CalibrationSample(batch=1, workers=4, throughput=100.0),  # product 4, batch tie
    ]
    selection = select_calibration(samples, knee_fraction=1.0)
    assert selection.values == CalibrationValues(batch=1, workers=4)


def test_select_calibration_failure_prunes_condition_and_dominated_conditions():
    samples = [
        ("ok", 1, 1, 10.0),
        ("ok", 2, 2, 60.0),
        ("ok", 4, 2, 100.0),
        ("fail", 4, 2, None),
        ("ok", 8, 4, 200.0),
        ("ok", 4, 1, 70.0),  # not dominated: workers < failed workers
    ]
    payload = [
        CalibrationSample(batch=batch, workers=workers, throughput=throughput, failed=status == "fail")
        for status, batch, workers, throughput in samples
    ]
    selection = select_calibration(payload, knee_fraction=1.0)
    # (4,2) と (8,4) は失敗条件以上なので除外される。(4,1) は残る。
    assert selection.values == CalibrationValues(batch=4, workers=1)


def test_select_calibration_respects_model_cap_fixed_dimension_and_clamps():
    samples = [
        CalibrationSample(batch=1, workers=1, throughput=10.0),
        CalibrationSample(batch=2, workers=2, throughput=50.0),
        CalibrationSample(batch=2, workers=2, throughput=100.0),
        CalibrationSample(batch=4, workers=2, throughput=200.0),
        CalibrationSample(batch=8, workers=32, throughput=300.0),  # out of worker clamp
        CalibrationSample(batch=128, workers=2, throughput=400.0),  # out of batch clamp
    ]
    capped = select_calibration(samples, knee_fraction=1.0, max_batch=2)
    assert capped.values == CalibrationValues(batch=2, workers=2)

    fixed = select_calibration(samples, knee_fraction=1.0, max_batch=2, fixed_batch_dim=4)
    assert fixed.values == CalibrationValues(batch=4, workers=2)

    impossible = select_calibration(
        samples, knee_fraction=1.0, max_batch=4, fixed_batch_dim=8)
    assert impossible.values is None
    assert impossible.reason == "undetermined"


def test_select_calibration_fixed_dimension_needs_matching_sample():
    samples = [CalibrationSample(batch=1, workers=1, throughput=100.0)]
    selection = select_calibration(samples, knee_fraction=0.5, fixed_batch_dim=4)
    assert selection.adopted is False
    assert selection.values is None


def test_select_calibration_undetermined_returns_no_adoption():
    empty = select_calibration([], knee_fraction=0.8)
    assert empty.values is None and empty.reason == "undetermined"

    all_failed = select_calibration(
        [CalibrationSample(batch=2, workers=2, failed=True)], knee_fraction=0.8)
    assert all_failed.values is None

    invalid_throughputs = [
        CalibrationSample(batch=1, workers=1, throughput=float("nan")),
        CalibrationSample(batch=2, workers=1, throughput=float("inf")),
        CalibrationSample(batch=4, workers=1, throughput=0.0),
        CalibrationSample(batch=8, workers=1, throughput=-1.0),
        {"batch": 16, "workers": 1, "throughput": "100"},
        {"batch": 32, "workers": 1, "throughput": True},
    ]
    invalid = select_calibration(invalid_throughputs, knee_fraction=0.8)
    assert invalid.values is None and invalid.reason == "undetermined"


@pytest.mark.parametrize(
    "fraction",
    [0, 0.0, -0.1, 1.1, 2, float("nan"), float("inf"), True, "0.5", None],
)
def test_select_calibration_validates_knee_fraction_range(fraction):
    with pytest.raises(ValueError):
        select_calibration(
            [CalibrationSample(batch=1, workers=1, throughput=1.0)],
            knee_fraction=fraction,
        )


def test_select_calibration_accepts_fraction_boundary_one():
    selection = select_calibration(
        [CalibrationSample(batch=1, workers=1, throughput=5.0)],
        knee_fraction=1,
    )
    assert selection.values == CalibrationValues(batch=1, workers=1)


def test_select_calibration_aggregates_duplicate_condition_deterministically():
    samples = [
        CalibrationSample(batch=2, workers=1, throughput=10.0),
        CalibrationSample(batch=2, workers=1, throughput=40.0),
        CalibrationSample(batch=4, workers=1, throughput=50.0),
    ]
    selection = select_calibration(samples, knee_fraction=0.8)
    assert selection.values == CalibrationValues(batch=2, workers=1)


def test_select_calibration_property_knee_and_bounds():
    """決定的乱数で、採用結果が膝点・範囲・失敗除外の性質を満たすことを見る。"""
    rng = random.Random(20261224)
    adopted_count = 0
    multi_qualified_count = 0
    undetermined_count = 0
    for _ in range(300):
        max_batch = rng.choice([None, 1, 2, 4, 8, 16, 64])
        fixed_dim = rng.choice([None, None, 1, 2, 4, 8])
        fraction = rng.choice([0.25, 0.5, 0.75, 0.9, 1.0])
        samples = []
        for _ in range(rng.randint(1, 12)):
            if rng.random() < 0.85:
                batch = rng.choice([1, 2, 4, 8, 16, 32, 64, 1, 2, 4, 8])
                workers = rng.choice([1, 2, 4, 8, 16, 1, 2, 4, 8])
            else:
                batch = rng.choice([128, 0, 64])
                workers = rng.choice([32, 0, 16])
            if rng.random() < 0.10:
                failed_flag: Any = rng.choice([True, 1, "true"])
                samples.append(CalibrationSample(
                    batch, workers=workers, failed=failed_flag))
            else:
                selector = rng.random()
                if selector < 0.8:
                    throughput: Any = rng.uniform(0.1, 500.0)
                elif selector < 0.85:
                    throughput = float("nan")
                elif selector < 0.9:
                    throughput = float("inf")
                elif selector < 0.95:
                    throughput = 10**400
                else:
                    throughput = rng.choice([0.0, -1.0])
                samples.append(CalibrationSample(
                    batch, workers=workers, throughput=throughput))

        selection = select_calibration(
            samples, knee_fraction=fraction, max_batch=max_batch,
            fixed_batch_dim=fixed_dim,
        )

        def valid_range(batch_value, workers_value):
            return (isinstance(batch_value, int) and not isinstance(batch_value, bool)
                    and 1 <= batch_value <= 64
                    and isinstance(workers_value, int) and not isinstance(workers_value, bool)
                    and 1 <= workers_value <= 16)

        failed_conditions = [
            (sample.batch, sample.workers) for sample in samples
            if bool(sample.failed) and valid_range(sample.batch, sample.workers)
        ]
        table = {}
        for sample in samples:
            if bool(sample.failed) or not valid_range(sample.batch, sample.workers):
                continue
            raw = sample.throughput
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                continue
            try:
                throughput_value = float(raw)
            except OverflowError:
                continue
            if not math.isfinite(throughput_value) or throughput_value <= 0.0:
                continue
            condition = (sample.batch, sample.workers)
            if condition not in table or throughput_value > table[condition]:
                table[condition] = throughput_value

        expected = {}
        for (batch_value, workers_value), throughput_value in table.items():
            if fixed_dim is not None:
                if batch_value != fixed_dim:
                    continue
            elif max_batch is not None and batch_value > max_batch:
                continue
            if any(batch_value >= fb and workers_value >= fw for fb, fw in failed_conditions):
                continue
            expected[(batch_value, workers_value)] = throughput_value

        if not expected:
            undetermined_count += 1
            assert selection.adopted is False
            assert selection.values is None
            assert selection.reason == "undetermined"
            continue

        def order(condition):
            batch_value, workers_value = condition
            return (batch_value * workers_value, batch_value, workers_value)

        max_throughput = max(expected.values())
        threshold = max_throughput * fraction
        qualified = [condition for condition, throughput_value in expected.items()
                     if throughput_value >= threshold]
        assert qualified
        if len(qualified) > 1:
            multi_qualified_count += 1
        chosen = min(qualified, key=order)
        adopted_count += 1
        assert selection.adopted is True
        assert selection.values is not None
        assert (selection.values.batch, selection.values.workers) == chosen
        assert selection.max_throughput == max_throughput
        assert selection.threshold == threshold
        # 閾値到達と最小性: 採用は閾値以上で最小、より小さい有効候補は閾値未満。
        assert expected[chosen] >= threshold
        for condition, throughput_value in expected.items():
            if order(condition) < order(chosen):
                assert throughput_value < threshold
        # 失敗条件とその条件以上は絶対に採用されない。
        for fb, fw in failed_conditions:
            assert not (chosen[0] >= fb and chosen[1] >= fw)

    # 膝点の最小性 assert が空転しないよう、採用・複数候補・判定不能の件数を固定する。
    assert adopted_count >= 60, adopted_count
    assert multi_qualified_count >= 20, multi_qualified_count
    assert undetermined_count >= 10, undetermined_count

def _within_clamp(batch, workers):
    return (
        isinstance(batch, int) and not isinstance(batch, bool) and 1 <= batch <= 64
        and isinstance(workers, int) and not isinstance(workers, bool) and 1 <= workers <= 16
    )


# --- 表引きと注入点 ---------------------------------------------------------

def test_resolve_auto_calibration_uses_table_and_constraints():
    resolved = resolve_auto_calibration(provider_class="cpu", input_size=448)
    assert isinstance(resolved, CalibrationAutoResolution)
    assert resolved.safe_fallback is False
    assert resolved.batch_source == "table"
    assert resolved.workers_source == "table"
    resolved_batch = resolved.values.batch
    resolved_workers = resolved.values.workers
    assert resolved_batch is not None and resolved_workers is not None
    assert 1 <= resolved_batch <= 64
    assert 1 <= resolved_workers <= 16

    capped = resolve_auto_calibration(provider_class="cpu", input_size=448, max_batch=1)
    assert capped.values.batch == 1

    fixed = resolve_auto_calibration(
        provider_class="cpu", input_size=448, max_batch=1, fixed_batch_dim=8)
    assert fixed.values.batch == 8
    assert fixed.batch_source == "fixed"
    assert fixed.reason == "ok"


def test_resolve_auto_calibration_table_failure_adopts_safe_side_candidate():
    resolved = resolve_auto_calibration(provider_class="unknown-class", input_size=448)
    assert resolved.safe_fallback is True
    assert resolved.values == CalibrationValues(batch=1, workers=1)
    assert resolved.batch_source == "safe_fallback"
    assert resolved.workers_source == "safe_fallback"
    assert resolved.reason == "table_failed_safe"

    fixed = resolve_auto_calibration(
        provider_class="unknown-class", input_size=448,
        max_batch=2, fixed_batch_dim=8)
    assert fixed.safe_fallback is True
    assert fixed.values == CalibrationValues(batch=8, workers=1)
    assert fixed.batch_source == "fixed"
    assert fixed.workers_source == "safe_fallback"
    assert fixed.reason == "table_failed_safe"


@pytest.mark.parametrize("kwargs", [
    {"max_batch": 0}, {"max_batch": -1}, {"max_batch": True}, {"max_batch": "4"},
    {"fixed_batch_dim": 0}, {"fixed_batch_dim": 65}, {"fixed_batch_dim": False},
])
def test_resolve_auto_calibration_validates_limits(kwargs):
    with pytest.raises(ValueError):
        resolve_auto_calibration(provider_class="cpu", input_size=448, **kwargs)


def test_injection_explicit_settings_are_not_overwritten_by_calibration():
    resolved = resolve_batch_workers_with_calibration(
        provider_class="cpu", input_size=448,
        batch_setting=3, workers_setting=2,
        calibration=CalibrationValues(batch=16, workers=8),
    )
    assert resolved.values == CalibrationValues(batch=3, workers=2)
    assert resolved.batch_source == "explicit"
    assert resolved.workers_source == "explicit"


def test_injection_calibration_applies_only_to_automatic_items():
    mixed_batch = resolve_batch_workers_with_calibration(
        provider_class="cpu", input_size=448,
        batch_setting=3, workers_setting=0,
        calibration=CalibrationValues(batch=16, workers=8),
    )
    assert mixed_batch.values == CalibrationValues(batch=3, workers=8)
    assert mixed_batch.batch_source == "explicit"
    assert mixed_batch.workers_source == "calibration"

    mixed_workers = resolve_batch_workers_with_calibration(
        provider_class="cpu", input_size=448,
        batch_setting=0, workers_setting=2,
        calibration=CalibrationValues(batch=16, workers=8),
    )
    assert mixed_workers.values == CalibrationValues(batch=16, workers=2)
    assert mixed_workers.batch_source == "calibration"
    assert mixed_workers.workers_source == "explicit"

    both_auto = resolve_batch_workers_with_calibration(
        provider_class="cpu", input_size=448,
        batch_setting=0, workers_setting=0,
        calibration=CalibrationValues(batch=8, workers=4),
    )
    assert both_auto.values == CalibrationValues(batch=8, workers=4)
    assert both_auto.batch_source == "calibration"
    assert both_auto.workers_source == "calibration"


def test_injection_fixed_dimension_has_priority_and_max_batch_clamps_calibration():
    fixed = resolve_batch_workers_with_calibration(
        provider_class="cpu", input_size=448,
        batch_setting=0, workers_setting=0,
        fixed_batch_dim=4,
        calibration=CalibrationValues(batch=16, workers=8),
    )
    assert fixed.values.batch == 4
    assert fixed.batch_source == "fixed"
    assert fixed.values.workers == 8

    capped = resolve_batch_workers_with_calibration(
        provider_class="cpu", input_size=448,
        batch_setting=0, workers_setting=0,
        max_batch=2,
        calibration=CalibrationValues(batch=16, workers=8),
    )
    assert capped.values.batch == 2


@pytest.mark.parametrize("settings", [
    (0, 0), (3, 0), (0, 2), (5, 7), ("4", "2"), (True, -1), (100, 100),
])
def test_injection_without_calibration_matches_layer_a_resolve(settings):
    batch_setting, workers_setting = settings
    expected = resolve_batch_workers(
        provider_class="cpu", input_size=448,
        batch_setting=batch_setting, workers_setting=workers_setting,
        onnx_threads=4, logical_cores=8, max_batch=16,
    )
    resolved = resolve_batch_workers_with_calibration(
        provider_class="cpu", input_size=448,
        batch_setting=batch_setting, workers_setting=workers_setting,
        onnx_threads=4, logical_cores=8, max_batch=16,
    )
    assert (resolved.values.batch, resolved.values.workers) == expected


def test_injection_table_failure_uses_safe_side_only_for_automatic_items():
    auto = resolve_batch_workers_with_calibration(
        provider_class="unknown-class", input_size=448,
        batch_setting=0, workers_setting=0,
    )
    assert auto.safe_fallback is True
    assert auto.values == CalibrationValues(batch=1, workers=1)

    explicit = resolve_batch_workers_with_calibration(
        provider_class="unknown-class", input_size=448,
        batch_setting=3, workers_setting=0,
    )
    assert explicit.values.batch == 3
    assert explicit.batch_source == "explicit"
    assert explicit.workers_source == "safe_fallback"

    covered = resolve_batch_workers_with_calibration(
        provider_class="unknown-class", input_size=448,
        batch_setting=0, workers_setting=0,
        calibration=CalibrationValues(batch=8, workers=4),
    )
    assert covered.values == CalibrationValues(batch=8, workers=4)
    assert covered.safe_fallback is False


def test_injection_calibration_type_is_distinct_and_values_are_validated():
    bad_calibration: Any = {"batch": 4, "workers": 2}
    with pytest.raises(TypeError):
        resolve_batch_workers_with_calibration(
            provider_class="cpu", input_size=448, calibration=bad_calibration)
    for invalid_kwargs in (
        {"batch": 0, "workers": 1},
        {"batch": 65, "workers": 1},
        {"batch": 4, "workers": 17},
    ):
        with pytest.raises(ValueError):
            CalibrationValues(**invalid_kwargs)
    for bad in (
        {"batch": True, "workers": 1},
        {"batch": float("nan"), "workers": 1},
        {"batch": "4", "workers": 1},
    ):
        with pytest.raises(ValueError):
            CalibrationValues(**bad)


# --- 保存形式・往復・不正値 -------------------------------------------------

def test_calibration_payload_roundtrip_json_and_apply():
    payload = _valid_payload()
    assert calibration_payload_problems(payload) == []
    assert calibration_save_problems(payload) == []

    text = serialize_calibration(payload)
    loaded, problems = deserialize_calibration(text)
    assert problems == []
    assert loaded == payload

    context = _valid_context()
    application = apply_calibration(loaded, context=context)
    assert isinstance(application, CalibrationApplication)
    assert application.applied is True
    assert application.values == CalibrationValues(batch=8, workers=2)
    assert application.problems == ()

    from_text = apply_calibration(text, context=context)
    assert from_text.applied is True
    assert from_text.values == CalibrationValues(batch=8, workers=2)


def test_calibration_payload_is_applied_only_with_matching_context_keys():
    payload = _valid_payload()
    context = _valid_context()
    assert apply_calibration(payload, context=context).applied is True

    # 材料の出所区分は context が明示したときだけ照合する。
    assert apply_calibration(payload, context=_valid_context(material_source=None)).applied is True

    for override in (
        {"app": "app-b"},
        {"model_identity": "model-1:weights-2:tags-1"},
        {"effective_provider": "CPUExecutionProvider"},
        {"onnx_threads": 0},
        {"material_source": "synthetic"},
        {"fixed_batch_dim": 4},
        {"max_batch": 4},
    ):
        mismatched = _valid_context(**override)
        application = apply_calibration(payload, context=mismatched)
        assert application.applied is False
        assert application.values is None
        assert application.problems


def test_calibration_invalid_values_are_not_applied_and_fallback_is_safe():
    context = _valid_context()
    base = _valid_payload()
    invalid_payloads = [
        None, [], "not-an-object", 42,
        {k: v for k, v in base.items() if k != "schema_version"},
        {k: v for k, v in base.items() if k != "app"},
        {k: v for k, v in base.items() if k != "model_identity"},
        {k: v for k, v in base.items() if k != "effective_provider"},
        {k: v for k, v in base.items() if k != "onnx_threads"},
        {k: v for k, v in base.items() if k != "material_source"},
        {k: v for k, v in base.items() if k != "batch"},
        {k: v for k, v in base.items() if k != "workers"},
        {k: v for k, v in base.items() if k != "composition"},
        {k: v for k, v in base.items() if k != "full_verification"},
        dict(base, schema_version=CALIBRATION_SCHEMA_VERSION + 1),
        dict(base, schema_version=0),
        dict(base, schema_version=True),
        dict(base, schema_version="1"),
        dict(base, app=""),
        dict(base, model_identity=3),
        dict(base, effective_provider=""),
        dict(base, onnx_threads=-1),
        dict(base, onnx_threads=True),
        dict(base, onnx_threads="4"),
        dict(base, onnx_threads=float("nan")),
        dict(base, onnx_threads=4.0),
        dict(base, material_source="unknown-source"),
        dict(base, material_source=""),
        dict(base, material_source=1),
        dict(base, batch=0),
        dict(base, batch=65),
        dict(base, batch=-1),
        dict(base, batch=True),
        dict(base, batch="8"),
        dict(base, batch=float("nan")),
        dict(base, batch=8.0),
        dict(base, workers=0),
        dict(base, workers=17),
        dict(base, workers=False),
        dict(base, workers="2"),
        dict(base, workers=float("nan")),
        dict(base, composition="derived"),
        dict(base, composition=None),
        dict(base, full_verification=1),
        dict(base, full_verification="true"),
        dict(base, full_verification=None),
        dict(base, extra_key="x"),
    ]
    for payload in invalid_payloads:
        assert calibration_payload_problems(payload), payload
        assert calibration_payload_problems(payload, context=context), payload
        application = apply_calibration(payload, context=context)
        assert application.applied is False
        assert application.values is None
        with pytest.raises(ValueError):
            serialize_calibration(payload)


def test_calibration_declared_cap_and_fixed_dimension_conflicts_are_rejected():
    context = _valid_context(max_batch=4)
    payload = _valid_payload(batch=8)
    problems = calibration_save_problems(payload, context=context)
    assert any("max_batch" in problem for problem in problems)
    assert apply_calibration(payload, context=context).applied is False

    fixed_context = _valid_context(fixed_batch_dim=4)
    problems = calibration_save_problems(payload, context=fixed_context)
    assert any("fixed_batch_dim" in problem for problem in problems)
    assert apply_calibration(payload, context=fixed_context).applied is False

    # 固定次元に一致し、上限にも収まるなら適用できる。
    matching = _valid_payload(batch=4)
    assert apply_calibration(matching, context=fixed_context).applied is True
    assert apply_calibration(matching, context=_valid_context(max_batch=4)).applied is True


def test_calibration_context_validation_is_fail_closed():
    payload = _valid_payload()
    invalid_contexts = [
        CalibrationContext(app="", model_identity="m", effective_provider="p"),
        CalibrationContext(app="a", model_identity="", effective_provider="p"),
        CalibrationContext(app="a", model_identity="m", effective_provider=""),
        CalibrationContext(app="a", model_identity="m", effective_provider="p", onnx_threads=-1),
        CalibrationContext(app="a", model_identity="m", effective_provider="p", onnx_threads=True),
        CalibrationContext(app="a", model_identity="m", effective_provider="p", max_batch=0),
        CalibrationContext(app="a", model_identity="m", effective_provider="p", fixed_batch_dim=65),
        CalibrationContext(app="a", model_identity="m", effective_provider="p",
                           material_source="bogus"),
    ]
    for context in invalid_contexts:
        assert calibration_payload_problems(payload, context=context)
        assert apply_calibration(payload, context=context).applied is False
    # 固定次元 > 宣言上限は固定次元優先の有効な文脈。
    valid_fixed_context = CalibrationContext(
        app="app-a", model_identity="model-1:weights-1:tags-1",
        effective_provider="CUDAExecutionProvider", onnx_threads=4,
        max_batch=4, fixed_batch_dim=8, material_source="original")
    matching = _valid_payload(batch=8)
    assert calibration_payload_problems(matching, context=valid_fixed_context) == []


def test_invalid_saved_result_falls_back_to_table_lookup():
    context = _valid_context()
    invalid = dict(_valid_payload(), batch=0)
    application = apply_calibration(invalid, context=context)
    assert application.applied is False
    assert application.values is None

    fallback = resolve_batch_workers_with_calibration(
        provider_class="cpu", input_size=448,
        batch_setting=0, workers_setting=0,
        onnx_threads=context.onnx_threads,
        max_batch=context.max_batch,
        calibration=application.values,
    )
    from_core = resolve_batch_workers(
        provider_class="cpu", input_size=448,
        batch_setting=0, workers_setting=0,
        onnx_threads=context.onnx_threads,
        max_batch=context.max_batch,
    )
    assert (fallback.values.batch, fallback.values.workers) == from_core
    assert fallback.batch_source == "table"
    assert fallback.workers_source == "table"
    assert fallback.reason == "ok"


def test_calibration_deserialize_rejects_bad_json_and_nan_constants():
    for text in ("", "{", "[]", "null", '{"batch": NaN}', '{"batch": Infinity}', 123):
        loaded, problems = deserialize_calibration(text)
        assert loaded is None
        assert problems


def test_calibration_synthetic_composition_requires_full_verification():
    unverified = _valid_payload(composition="synthetic", full_verification=False)
    assert calibration_payload_problems(unverified) == []
    save_problems = calibration_save_problems(unverified)
    assert any("full_verification" in problem for problem in save_problems)
    assert calibration_save_problems(unverified, context=_valid_context())
    with pytest.raises(ValueError):
        serialize_calibration(unverified)
    assert apply_calibration(unverified, context=_valid_context()).applied is False

    verified = _valid_payload(composition="synthetic", full_verification=True)
    assert calibration_save_problems(verified) == []
    assert apply_calibration(verified, context=_valid_context()).applied is True
    assert deserialize_calibration(serialize_calibration(verified))[0] == verified

    measured = _valid_payload(composition="measured", full_verification=False)
    assert calibration_save_problems(measured) == []


def test_calibration_safe_fallback_requires_safe_side_values():
    context = _valid_context()
    safe = _valid_payload(
        batch=1, workers=1, composition="safe_fallback", full_verification=False)
    assert calibration_payload_problems(safe) == []
    assert calibration_save_problems(safe) == []
    assert calibration_save_problems(safe, context=context) == []
    text = serialize_calibration(safe)
    assert deserialize_calibration(text)[0] == safe
    assert apply_calibration(safe, context=context).applied is True
    assert calibration_proposal_suppressed(payload=safe, context=context) is True

    for bad in (
        _valid_payload(batch=8, workers=1, composition="safe_fallback",
                       full_verification=False),
        _valid_payload(batch=1, workers=2, composition="safe_fallback",
                       full_verification=False),
        _valid_payload(batch=1, workers=4, composition="safe_fallback",
                       full_verification=False),
        _valid_payload(batch=8, workers=2, composition="safe_fallback",
                       full_verification=False),
    ):
        assert calibration_payload_problems(bad) == []
        assert calibration_save_problems(bad)
        assert calibration_save_problems(bad, context=context)
        with pytest.raises(ValueError):
            serialize_calibration(bad)
        assert apply_calibration(bad, context=context).applied is False
        assert calibration_proposal_suppressed(payload=bad, context=context) is False

    # 固定 batch 次元がある文脈では batch=固定次元・workers=1 だけが安全側候補。
    fixed_context = _valid_context(max_batch=4, fixed_batch_dim=8)
    fixed_safe = _valid_payload(
        batch=8, workers=1, composition="safe_fallback", full_verification=False)
    assert calibration_save_problems(fixed_safe, context=fixed_context) == []
    assert apply_calibration(fixed_safe, context=fixed_context).applied is True
    assert calibration_save_problems(fixed_safe, context=context)
    assert apply_calibration(fixed_safe, context=context).applied is False




@pytest.mark.parametrize("failed_value", [True, 1, "true", "yes", [1]])
def test_select_calibration_truthy_failed_values_prune_conditions(failed_value):
    samples = [
        CalibrationSample(batch=1, workers=1, throughput=100.0),
        {"batch": 4, "workers": 2, "throughput": 200.0, "failed": failed_value},
        {"batch": 8, "workers": 4, "throughput": 300.0, "failed": failed_value},
    ]
    selection = select_calibration(samples, knee_fraction=1.0)
    assert selection.values == CalibrationValues(batch=1, workers=1)


@pytest.mark.parametrize("failed_value", [False, 0, "", None])
def test_select_calibration_falsy_failed_values_are_not_failures(failed_value):
    samples = [
        {"batch": 4, "workers": 2, "throughput": 200.0, "failed": failed_value},
        {"batch": 1, "workers": 1, "throughput": 100.0},
    ]
    selection = select_calibration(samples, knee_fraction=1.0)
    assert selection.values == CalibrationValues(batch=4, workers=2)


def test_calibration_deserialize_rejects_deeply_nested_json():
    text = "[" * 10000 + "]" * 10000
    loaded, problems = deserialize_calibration(text)
    assert loaded is None
    assert problems
    application = apply_calibration(text, context=_valid_context())
    assert application.applied is False
    assert application.values is None
    assert application.problems
    existing = _valid_payload()
    transitioned = transition_calibration_storage(existing, text, context=_valid_context())
    assert transitioned.action == "kept_previous"
    assert transitioned.payload == existing

    # 残り入口も深い入れ子で例外を漏らさず不適用・抑止なし・破棄へ倒す。
    assert calibration_payload_problems(text)
    assert calibration_save_problems(text)
    assert calibration_save_problems(text, context=_valid_context())
    assert calibration_proposal_suppressed(payload=text) is False
    assert calibration_proposal_suppressed(payload=text, context=_valid_context()) is False
    dropped = transition_calibration_storage(text, None, context=_valid_context())
    assert dropped.action == "dropped"
    assert dropped.payload is None
    with pytest.raises(ValueError):
        serialize_calibration(text)


def test_calibration_string_payload_is_consistent_across_entry_points():
    context = _valid_context()
    payload = _valid_payload()
    text = serialize_calibration(payload)
    assert calibration_payload_problems(text) == []
    assert calibration_save_problems(text) == []
    assert calibration_save_problems(text, context=context) == []
    assert apply_calibration(text, context=context).applied is True
    assert calibration_proposal_suppressed(payload=text, context=context) is True
    assert calibration_proposal_suppressed(payload=text) is True

    kept = transition_calibration_storage(text, None, context=context)
    assert kept.action == "kept_previous"
    assert kept.payload == payload

    latest = _valid_payload(batch=4, workers=2)
    updated = transition_calibration_storage(
        text, serialize_calibration(latest), context=context)
    assert updated.action == "updated"
    assert updated.payload == latest

    invalid_new = transition_calibration_storage(text, "{", context=context)
    assert invalid_new.action == "kept_previous"
    assert invalid_new.payload == payload

    dropped = transition_calibration_storage("{", None, context=context)
    assert dropped.action == "dropped"
    assert dropped.payload is None


def test_fixed_batch_dimension_takes_priority_over_max_batch():
    context = _valid_context(max_batch=4, fixed_batch_dim=8)
    payload = _valid_payload(batch=8, workers=2)
    assert calibration_payload_problems(payload, context=context) == []
    assert calibration_save_problems(payload, context=context) == []
    assert apply_calibration(payload, context=context).applied is True
    assert calibration_proposal_suppressed(payload=payload, context=context) is True
    # 固定次元と矛盾する値は上限内でも拒否する。
    assert calibration_payload_problems(_valid_payload(batch=4), context=context)

    samples = [
        CalibrationSample(batch=8, workers=2, throughput=100.0),
        CalibrationSample(batch=4, workers=2, throughput=500.0),
    ]
    selection = select_calibration(
        samples, knee_fraction=0.5, max_batch=4, fixed_batch_dim=8)
    assert selection.values == CalibrationValues(batch=8, workers=2)

    resolved = resolve_auto_calibration(
        provider_class="cpu", input_size=448, max_batch=4, fixed_batch_dim=8)
    assert resolved.values.batch == 8
    assert resolved.batch_source == "fixed"
    assert resolved.reason == "ok"

    injected = resolve_batch_workers_with_calibration(
        provider_class="cpu", input_size=448,
        batch_setting=3, workers_setting=2,
        max_batch=4, fixed_batch_dim=8,
    )
    assert injected.values.batch == 8
    assert injected.batch_source == "fixed"
    assert injected.values.workers == 2

    safe = _valid_payload(
        batch=8, workers=1, composition="safe_fallback", full_verification=False)
    assert calibration_save_problems(safe, context=context) == []


def test_calibration_priority_order_is_pinned():
    base = {"provider_class": "cpu", "input_size": 448,
            "onnx_threads": 4, "logical_cores": 8}
    # batch: 明示設定（max_batch でクランプ）> 較正値 > 表引き
    explicit = resolve_batch_workers_with_calibration(
        **base, batch_setting=4, workers_setting=0, max_batch=2,
        calibration=CalibrationValues(batch=16, workers=4))
    assert explicit.values == CalibrationValues(batch=2, workers=4)
    assert explicit.batch_source == "explicit"
    assert explicit.workers_source == "calibration"

    calibrated = resolve_batch_workers_with_calibration(
        **base, batch_setting=0, workers_setting=0, max_batch=2,
        calibration=CalibrationValues(batch=16, workers=2))
    assert calibrated.values == CalibrationValues(batch=2, workers=2)
    assert calibrated.batch_source == "calibration"

    table = resolve_batch_workers_with_calibration(
        **base, batch_setting=0, workers_setting=0, max_batch=16)
    assert table.batch_source == "table"
    assert table.workers_source == "table"
    assert table.reason == "ok"
    # workers: 明示設定 > 較正値 > 表引き
    workers_explicit = resolve_batch_workers_with_calibration(
        **base, batch_setting=0, workers_setting=3,
        calibration=CalibrationValues(batch=8, workers=8))
    assert workers_explicit.values.workers == 3
    assert workers_explicit.workers_source == "explicit"
    # fixed batch dimension beats explicit, calibration and max_batch.
    fixed = resolve_batch_workers_with_calibration(
        **base, batch_setting=3, workers_setting=0, max_batch=2, fixed_batch_dim=8,
        calibration=CalibrationValues(batch=16, workers=4))
    assert fixed.values == CalibrationValues(batch=8, workers=4)
    assert fixed.batch_source == "fixed"
    assert fixed.workers_source == "calibration"


def test_make_calibration_payload_rejects_semantically_invalid_arguments():
    with pytest.raises(ValueError):
        make_calibration_payload(
            app="app-a", model_identity="m", effective_provider="CPUExecutionProvider",
            onnx_threads=0, material_source="original", batch=0, workers=1,
        )


# --- 提案抑止判定 -----------------------------------------------------------

def test_proposal_suppressed_by_valid_saved_result_or_explicit_settings():
    context = _valid_context()
    payload = _valid_payload()

    assert calibration_proposal_suppressed() is False
    assert calibration_proposal_suppressed(payload=payload, context=context) is True
    assert calibration_proposal_suppressed(payload=payload) is True

    # 無効・条件不一致の保存結果は抑止に使わない。
    invalid = dict(payload, batch=0)
    assert calibration_proposal_suppressed(payload=invalid, context=context) is False
    assert calibration_proposal_suppressed(
        payload=payload, context=_valid_context(model_identity="other")) is False
    unverified_synthetic = _valid_payload(composition="synthetic", full_verification=False)
    assert calibration_proposal_suppressed(
        payload=unverified_synthetic, context=context) is False

    # 明示設定があれば保存結果の有無に関係なく抑止する。
    for kwargs in (
        {"batch_setting": 1},
        {"workers_setting": 2},
        {"batch_setting": "4"},
        {"workers_setting": 4.0},
    ):
        assert calibration_proposal_suppressed(context=context, **kwargs) is True
    # 自動（0）や不正値は明示扱いしない。
    for kwargs in (
        {"batch_setting": 0, "workers_setting": 0},
        {"batch_setting": True, "workers_setting": -1},
        {"batch_setting": "auto", "workers_setting": 0},
    ):
        assert calibration_proposal_suppressed(context=context, **kwargs) is False


def test_proposal_suppression_is_pure():
    payload = _valid_payload()
    before = json.loads(json.dumps(payload))
    context = _valid_context()
    first = calibration_proposal_suppressed(payload=payload, context=context)
    second = calibration_proposal_suppressed(payload=payload, context=context)
    assert first is True and second is True
    assert payload == before


# --- 保存層の遷移 -----------------------------------------------------------

def test_transition_keeps_old_valid_result_on_recalibration_failure():
    context = _valid_context()
    existing = _valid_payload(batch=4, workers=2)
    latest = _valid_payload(batch=8, workers=4)

    updated = transition_calibration_storage(existing, latest, context=context)
    assert isinstance(updated, CalibrationTransition)
    assert updated.action == "updated"
    assert updated.payload == latest

    for new in (
        None,
        dict(latest, batch=0),
        dict(latest, composition="synthetic", full_verification=False),
    ):
        kept = transition_calibration_storage(existing, new, context=context)
        assert kept.action == "kept_previous"
        assert kept.payload == existing


def test_transition_drops_old_result_invalidated_by_condition_change():
    existing = _valid_payload(batch=4, workers=2)
    changed_contexts = [
        _valid_context(model_identity="model-2:weights-1:tags-1"),
        _valid_context(effective_provider="CPUExecutionProvider"),
        _valid_context(onnx_threads=8),
        _valid_context(material_source="augmented"),
        _valid_context(max_batch=2),
        _valid_context(fixed_batch_dim=8),
    ]
    for context in changed_contexts:
        transitioned = transition_calibration_storage(existing, None, context=context)
        assert transitioned.action == "dropped"
        assert transitioned.payload is None

    # 新しい条件で新しい結果自体が有効なら旧結果ではなく新結果を保存する。
    new_context = _valid_context(onnx_threads=8)
    new_payload = _valid_payload(batch=4, workers=2, onnx_threads=8)
    updated = transition_calibration_storage(existing, new_payload, context=new_context)
    assert updated.action == "updated"
    assert updated.payload == new_payload


def test_transition_drops_when_no_valid_previous_result_exists():
    context = _valid_context()
    dropped = transition_calibration_storage(None, None, context=context)
    assert dropped.action == "dropped"
    assert dropped.payload is None

    invalid_old = dict(_valid_payload(), workers=0)
    dropped_invalid = transition_calibration_storage(invalid_old, None, context=context)
    assert dropped_invalid.action == "dropped"
    assert dropped_invalid.payload is None


# --- 回帰テスト ------------------------------------------------------------

def test_injection_accepts_one_sided_calibration_values():
    base = {"provider_class": "cpu", "input_size": 448,
            "onnx_threads": 4, "logical_cores": 8}
    auto = resolve_batch_workers_with_calibration(
        **base, batch_setting=0, workers_setting=0)
    batch_only = resolve_batch_workers_with_calibration(
        **base, batch_setting=0, workers_setting=0,
        calibration=CalibrationValues(batch=8, workers=None))
    assert batch_only.values.batch == 8
    assert batch_only.batch_source == "calibration"
    assert batch_only.values.workers == auto.values.workers
    assert batch_only.workers_source == "table"

    workers_only = resolve_batch_workers_with_calibration(
        **base, batch_setting=0, workers_setting=0,
        calibration=CalibrationValues(batch=None, workers=4))
    assert workers_only.values.batch == auto.values.batch
    assert workers_only.batch_source == "table"
    assert workers_only.values.workers == 4
    assert workers_only.workers_source == "calibration"


@pytest.mark.parametrize("material_source", list(CALIBRATION_MATERIAL_SOURCES))
def test_calibration_accepts_all_material_source_categories(material_source):
    context = _valid_context(material_source=material_source)
    payload = _valid_payload(material_source=material_source)
    assert calibration_payload_problems(payload, context=context) == []
    assert calibration_save_problems(payload, context=context) == []
    assert apply_calibration(payload, context=context).applied is True


def test_calibration_vocabulary_constants_are_exported():
    assert CALIBRATION_MATERIAL_SOURCES == (
        "original", "augmented", "synthetic", "mixed", "unknown")
    assert CALIBRATION_COMPOSITIONS == ("measured", "synthetic", "safe_fallback")
    assert tagger_engine.CALIBRATION_MATERIAL_SOURCES == CALIBRATION_MATERIAL_SOURCES
    assert tagger_engine.CALIBRATION_COMPOSITIONS == CALIBRATION_COMPOSITIONS


def test_calibration_public_signatures_and_defaults_are_pinned():
    def params(func):
        return list(inspect.signature(func).parameters.values())

    select_params = params(select_calibration)
    assert [p.name for p in select_params] == [
        "samples", "knee_fraction", "max_batch", "fixed_batch_dim"]
    assert select_params[1].kind is inspect.Parameter.KEYWORD_ONLY
    assert select_params[1].default is inspect.Parameter.empty
    assert select_params[2].default is None
    assert select_params[3].default is None

    resolve_params = params(resolve_auto_calibration)
    assert [p.name for p in resolve_params] == [
        "provider_class", "input_size", "onnx_threads",
        "logical_cores", "max_batch", "fixed_batch_dim"]
    assert resolve_params[0].kind is inspect.Parameter.KEYWORD_ONLY
    assert resolve_params[2].default == 0
    assert resolve_params[3].default is None
    assert resolve_params[4].default is None
    assert resolve_params[5].default is None

    inject_params = params(resolve_batch_workers_with_calibration)
    defaults = {p.name: p.default for p in inject_params}
    assert list(defaults) == [
        "provider_class", "input_size", "batch_setting", "workers_setting",
        "onnx_threads", "logical_cores", "max_batch", "fixed_batch_dim",
        "calibration"]
    assert defaults["batch_setting"] == 0
    assert defaults["workers_setting"] == 0
    assert defaults["onnx_threads"] == 0
    assert defaults["logical_cores"] is None
    assert defaults["max_batch"] is None
    assert defaults["fixed_batch_dim"] is None
    assert defaults["calibration"] is None

    values_params = params(CalibrationValues)
    assert [p.name for p in values_params] == ["batch", "workers"]
    assert all(p.default is inspect.Parameter.empty for p in values_params)

    sample_params = params(CalibrationSample)
    assert [p.name for p in sample_params] == [
        "batch", "workers", "throughput", "failed"]
    assert sample_params[2].default is None
    assert sample_params[3].default is False

    context_params = params(CalibrationContext)
    assert [p.name for p in context_params] == [
        "app", "model_identity", "effective_provider",
        "onnx_threads", "max_batch", "fixed_batch_dim", "material_source"]
    assert context_params[3].default == 0
    assert all(p.default is None for p in context_params[4:])

    make_params = params(make_calibration_payload)
    make_defaults = {p.name: p.default for p in make_params}
    assert list(make_defaults) == [
        "app", "model_identity", "effective_provider", "onnx_threads",
        "material_source", "batch", "workers", "composition", "full_verification"]
    assert make_defaults["composition"] == "measured"
    assert make_defaults["full_verification"] is False

    suppress_params = params(calibration_proposal_suppressed)
    assert [p.name for p in suppress_params] == [
        "payload", "context", "batch_setting", "workers_setting"]
    assert suppress_params[0].default is None
    assert suppress_params[1].default is None
    assert suppress_params[2].default == 0
    assert suppress_params[3].default == 0

    assert [p.name for p in params(deserialize_calibration)] == ["text"]
    assert [p.name for p in params(apply_calibration)] == ["payload", "context"]
    assert [p.name for p in params(serialize_calibration)] == ["payload", "context"]
    assert [p.name for p in params(calibration_payload_problems)] == [
        "payload", "context"]
    assert [p.name for p in params(calibration_save_problems)] == [
        "payload", "context"]
    assert [p.name for p in params(transition_calibration_storage)] == [
        "existing", "new", "context"]

    selection_params = params(CalibrationSelection)
    assert [p.name for p in selection_params] == [
        "values", "reason", "max_throughput", "threshold"]
    assert selection_params[1].default is inspect.Parameter.empty
    assert selection_params[2].default is None
    assert selection_params[3].default is None

    resolution_params = params(CalibrationAutoResolution)
    assert [p.name for p in resolution_params] == [
        "values", "batch_source", "workers_source", "safe_fallback", "reason"]
    assert resolution_params[3].default is False
    assert resolution_params[4].default == ""

    application_params = params(CalibrationApplication)
    assert [p.name for p in application_params] == ["values", "problems"]
    assert all(p.default is inspect.Parameter.empty for p in application_params)

    transition_params = params(CalibrationTransition)
    assert [p.name for p in transition_params] == ["payload", "action", "problems"]
    assert transition_params[2].default == ()


def test_huge_integers_do_not_leak_overflow_errors():
    huge = 10**400
    selection = select_calibration(
        [CalibrationSample(batch=4, workers=1, throughput=huge)],
        knee_fraction=0.5,
    )
    assert selection.values is None
    assert selection.reason == "undetermined"
    with pytest.raises(ValueError):
        select_calibration(
            [CalibrationSample(batch=4, workers=1, throughput=10.0)],
            knee_fraction=huge,
        )

    giant = 10**5000
    payload = dict(_valid_payload(), onnx_threads=giant)
    assert calibration_payload_problems(payload)
    assert calibration_save_problems(payload)
    with pytest.raises(ValueError):
        serialize_calibration(payload)
    assert apply_calibration(payload, context=_valid_context()).applied is False
    assert calibration_proposal_suppressed(
        payload=payload, context=_valid_context()) is False
    huge_context = CalibrationContext(
        app="app-a", model_identity="model-1:weights-1:tags-1",
        effective_provider="CUDAExecutionProvider", onnx_threads=giant)
    assert calibration_payload_problems(_valid_payload(), context=huge_context)


def test_unknown_keys_are_rejected_consistently():
    context = _valid_context()
    payload = dict(_valid_payload(), extra="x")
    assert calibration_payload_problems(payload)
    assert calibration_save_problems(payload)
    assert calibration_save_problems(payload, context=context)
    with pytest.raises(ValueError):
        serialize_calibration(payload)
    assert apply_calibration(payload, context=context).applied is False
    assert calibration_proposal_suppressed(payload=payload, context=context) is False
    text = json.dumps(payload)
    assert calibration_payload_problems(text)
    assert apply_calibration(text, context=context).applied is False


def test_make_and_deserialize_do_not_imply_saveability():
    unverified = _valid_payload(
        composition="synthetic", full_verification=False)
    assert isinstance(unverified, dict)
    assert calibration_payload_problems(unverified) == []
    assert calibration_save_problems(unverified)
    with pytest.raises(ValueError):
        serialize_calibration(unverified)
    loaded, problems = deserialize_calibration(json.dumps(unverified))
    assert loaded == unverified
    assert problems == []
    assert apply_calibration(loaded, context=_valid_context()).applied is False
    # 安全側採用の値制約も save / apply / 抑止の側で見る。
    bad_safe = _valid_payload(
        batch=8, workers=2, composition="safe_fallback", full_verification=False)
    loaded_safe, problems_safe = deserialize_calibration(json.dumps(bad_safe))
    assert loaded_safe == bad_safe and problems_safe == []
    assert calibration_save_problems(loaded_safe)
    assert apply_calibration(loaded_safe, context=_valid_context()).applied is False


# --- 追加回帰テスト --------------------------------------------------------

def test_serialize_calibration_does_not_double_encode():
    context = _valid_context()
    payload = _valid_payload()
    first = json.loads(serialize_calibration(payload))
    assert first == payload
    # serialize は文字列入力も解釈して dict を直列化する（二重エンコードしない）。
    second = serialize_calibration(first_text := serialize_calibration(payload))
    assert second == first_text
    assert serialize_calibration(first_text, context=context) == first_text
    loaded, problems = deserialize_calibration(second)
    assert problems == []
    assert loaded == payload
    loaded_twice, problems_twice = deserialize_calibration(
        serialize_calibration(serialize_calibration(payload)))
    assert problems_twice == []
    assert loaded_twice == payload
    assert apply_calibration(second, context=context).applied is True


def test_serialize_calibration_rejects_invalid_string_inputs():
    payload = _valid_payload()
    text = serialize_calibration(payload)
    for bad in ("", "{", "[]", "null", "123", '"str"'):
        with pytest.raises(ValueError):
            serialize_calibration(bad)
    broken = dict(payload, batch=0)
    with pytest.raises(ValueError):
        serialize_calibration(json.dumps(broken))
    unverified = _valid_payload(composition="synthetic", full_verification=False)
    with pytest.raises(ValueError):
        serialize_calibration(json.dumps(unverified))
    assert deserialize_calibration(text)[0] == payload


class _RaisingBool:
    def __bool__(self):
        raise RuntimeError("truthiness exploded")


def test_failed_truthiness_exception_is_treated_as_failure():
    boom: Any = _RaisingBool()
    mapping_samples = [
        {"batch": 4, "workers": 2, "throughput": 500.0, "failed": boom},
        {"batch": 1, "workers": 1, "throughput": 100.0},
    ]
    selection = select_calibration(mapping_samples, knee_fraction=1.0)
    assert selection.values == CalibrationValues(batch=1, workers=1)

    object_samples = [
        CalibrationSample(batch=4, workers=2, throughput=500.0, failed=boom),
        CalibrationSample(batch=1, workers=1, throughput=100.0),
    ]
    selection_obj = select_calibration(object_samples, knee_fraction=1.0)
    assert selection_obj.values == CalibrationValues(batch=1, workers=1)

    # 失敗条件以上も除外される。
    dominated = select_calibration([
        {"batch": 2, "workers": 1, "throughput": 50.0},
        {"batch": 1, "workers": 1, "throughput": 100.0},
        {"batch": 2, "workers": 1, "throughput": 500.0, "failed": boom},
        {"batch": 4, "workers": 2, "throughput": 900.0, "failed": False},
    ], knee_fraction=1.0)
    assert dominated.values == CalibrationValues(batch=1, workers=1)


@pytest.mark.parametrize("extra_key", ["cancelled", "error", "status", "note"])
def test_sample_unknown_keys_are_invalid_and_not_adopted(extra_key):
    samples = [
        {"batch": 4, "workers": 2, "throughput": 500.0, extra_key: True},
        {"batch": 1, "workers": 1, "throughput": 100.0},
    ]
    selection = select_calibration(samples, knee_fraction=1.0)
    assert selection.values == CalibrationValues(batch=1, workers=1)

    only_invalid = [{"batch": 4, "workers": 2, "throughput": 500.0, extra_key: "x"}]
    empty = select_calibration(only_invalid, knee_fraction=1.0)
    assert empty.adopted is False
    assert empty.reason == "undetermined"


def test_fixed_dimension_safe_fallback_requires_context():
    fixed_context = _valid_context(fixed_batch_dim=8)
    no_fixed_context = _valid_context()
    fixed_safe = _valid_payload(
        batch=8, workers=1, composition="safe_fallback", full_verification=False)
    # 固定次元の値は context.fixed_batch_dim からのみ分かるため、context 省略時は
    # batch=8 の safe_fallback を保存・適用・抑止のいずれでも通さない。
    assert calibration_save_problems(fixed_safe)
    assert calibration_save_problems(fixed_safe, context=no_fixed_context)
    with pytest.raises(ValueError):
        serialize_calibration(fixed_safe)
    assert apply_calibration(fixed_safe, context=no_fixed_context).applied is False
    assert calibration_proposal_suppressed(payload=fixed_safe) is False
    assert calibration_proposal_suppressed(
        payload=fixed_safe, context=no_fixed_context) is False
    # 固定次元文脈を渡したときだけ通る。
    assert calibration_save_problems(fixed_safe, context=fixed_context) == []
    assert serialize_calibration(fixed_safe, context=fixed_context)
    assert apply_calibration(fixed_safe, context=fixed_context).applied is True
    assert calibration_proposal_suppressed(
        payload=fixed_safe, context=fixed_context) is True

    # 固定次元文脈では batch=1, workers=1 の safe_fallback を拒否する。
    generic_safe = _valid_payload(
        batch=1, workers=1, composition="safe_fallback", full_verification=False)
    assert calibration_save_problems(generic_safe) == []
    assert calibration_save_problems(generic_safe, context=no_fixed_context) == []
    assert calibration_save_problems(generic_safe, context=fixed_context)
    assert apply_calibration(generic_safe, context=fixed_context).applied is False
    assert calibration_proposal_suppressed(
        payload=generic_safe, context=fixed_context) is False


@pytest.mark.parametrize("field", ["app", "model_identity", "effective_provider"])
def test_lone_surrogates_are_rejected(field):
    context = _valid_context()
    surrogate = "\ud800"
    payload = dict(_valid_payload(), **{field: surrogate})
    assert calibration_payload_problems(payload)
    assert calibration_save_problems(payload)
    assert calibration_save_problems(payload, context=context)
    with pytest.raises(ValueError):
        serialize_calibration(payload)
    assert apply_calibration(payload, context=context).applied is False
    assert calibration_proposal_suppressed(payload=payload, context=context) is False

    # JSON テキスト経由でも検証で弾き、serialize も ValueError に倒す。
    text = json.dumps(payload)
    assert calibration_payload_problems(text)
    assert calibration_save_problems(text)
    with pytest.raises(ValueError):
        serialize_calibration(text)
    loaded, problems = deserialize_calibration(text)
    assert loaded is None
    assert problems
    application = apply_calibration(text, context=context)
    assert application.applied is False
    assert application.problems
    assert calibration_proposal_suppressed(payload=text, context=context) is False
    dropped = transition_calibration_storage(text, None, context=context)
    assert dropped.action == "dropped"
    assert dropped.payload is None
    existing = _valid_payload()
    kept = transition_calibration_storage(existing, text, context=context)
    assert kept.action == "kept_previous"
    assert kept.payload == existing


# --- 追加回帰テスト（検証強化） --------------------------------------------

def test_failed_sample_with_unknown_key_still_prunes_conditions():
    samples = [
        {"batch": 2, "workers": 1, "failed": True, "error": "OOM"},
        {"batch": 4, "workers": 2, "throughput": 500.0},
        {"batch": 1, "workers": 1, "throughput": 100.0},
    ]
    pruned = select_calibration(samples, knee_fraction=1.0)
    assert pruned.values == CalibrationValues(batch=1, workers=1)
    assert pruned.reason == "knee"

    without_error = [dict(item) for item in samples]
    without_error[0] = {"batch": 2, "workers": 1, "failed": True}
    assert select_calibration(without_error, knee_fraction=1.0).values == pruned.values

    # 未知キー付きの失敗サンプルは支配条件を記録し、自身の条件以上を全て除外する。
    for extra_key in ("error", "cancelled", "note", "reason"):
        dominated = select_calibration([
            {"batch": 2, "workers": 1, "failed": "yes", extra_key: "diag"},
            {"batch": 2, "workers": 1, "throughput": 50.0},
            {"batch": 4, "workers": 2, "throughput": 900.0},
            {"batch": 1, "workers": 1, "throughput": 100.0},
        ], knee_fraction=1.0)
        assert dominated.values == CalibrationValues(batch=1, workers=1)


def test_failed_sample_with_unknown_key_and_raising_truthiness_prunes():
    class _Boom:
        def __bool__(self):
            raise RuntimeError("boom")

    samples = [
        {"batch": 2, "workers": 1, "failed": _Boom(), "error": "x"},
        {"batch": 4, "workers": 2, "throughput": 900.0},
        {"batch": 1, "workers": 1, "throughput": 100.0},
    ]
    assert select_calibration(samples, knee_fraction=1.0).values == CalibrationValues(
        batch=1, workers=1)


def test_success_sample_with_unknown_key_remains_excluded():
    samples = [
        {"batch": 4, "workers": 2, "throughput": 900.0, "error": "stale"},
        {"batch": 1, "workers": 1, "throughput": 100.0},
    ]
    selection = select_calibration(samples, knee_fraction=1.0)
    assert selection.values == CalibrationValues(batch=1, workers=1)
    only_invalid = [{"batch": 4, "workers": 2, "throughput": 900.0, "error": "x"}]
    empty = select_calibration(only_invalid, knee_fraction=1.0)
    assert empty.values is None
    assert empty.reason == "undetermined"


def test_unknown_key_with_surrogate_is_ascii_escaped_in_diagnostics():
    payload = _valid_payload()
    payload["\ud800evil"] = 1
    problems = calibration_payload_problems(payload)
    assert problems
    for problem in problems:
        problem.encode("utf-8")
    assert any("\\ud800evil" in problem for problem in problems)

    save_problems = calibration_save_problems(payload, context=_valid_context())
    assert save_problems
    for problem in save_problems:
        problem.encode("utf-8")
    with pytest.raises(ValueError) as excinfo:
        serialize_calibration(payload)
    str(excinfo.value).encode("utf-8")
    assert apply_calibration(payload, context=_valid_context()).applied is False
    assert calibration_proposal_suppressed(
        payload=payload, context=_valid_context()) is False


@pytest.mark.parametrize("bad_context", [{}, "context", 123, object()])
def test_non_calibration_context_never_leaks_attribute_error(bad_context):
    context: Any = bad_context
    safe = _valid_payload(
        batch=1, workers=1, composition="safe_fallback", full_verification=False)
    measured = _valid_payload()
    for payload in (safe, measured):
        problems = calibration_payload_problems(payload, context=context)
        assert problems
        for problem in problems:
            problem.encode("utf-8")
        save_problems = calibration_save_problems(payload, context=context)
        assert save_problems
        for problem in save_problems:
            problem.encode("utf-8")
        with pytest.raises(ValueError):
            serialize_calibration(payload, context=context)
        application = apply_calibration(payload, context=context)
        assert application.applied is False
        assert application.values is None
        assert application.problems
        assert calibration_proposal_suppressed(
            payload=payload, context=context) is False

    dropped = transition_calibration_storage(measured, None, context=context)
    assert dropped.action == "dropped"
    assert dropped.payload is None
    dropped_new = transition_calibration_storage(
        measured, _valid_payload(batch=4, workers=2), context=context)
    assert dropped_new.action == "dropped"
    assert dropped_new.payload is None
    dropped_text = transition_calibration_storage(
        serialize_calibration(measured), None, context=context)
    assert dropped_text.action == "dropped"
    assert dropped_text.payload is None


def test_calibration_dataclasses_are_frozen_with_pinned_field_shapes():
    required = inspect.Parameter.empty
    shapes = [
        (CalibrationValues, [
            ("batch", required, "int | None"),
            ("workers", required, "int | None"),
        ]),
        (CalibrationSample, [
            ("batch", required, "int"),
            ("workers", required, "int"),
            ("throughput", None, "float | None"),
            ("failed", False, "bool"),
        ]),
        (CalibrationSelection, [
            ("values", required, "CalibrationValues | None"),
            ("reason", required, "str"),
            ("max_throughput", None, "float | None"),
            ("threshold", None, "float | None"),
        ]),
        (CalibrationAutoResolution, [
            ("values", required, "CalibrationValues"),
            ("batch_source", required, "str"),
            ("workers_source", required, "str"),
            ("safe_fallback", False, "bool"),
            ("reason", "", "str"),
        ]),
        (CalibrationContext, [
            ("app", required, "str"),
            ("model_identity", required, "str"),
            ("effective_provider", required, "str"),
            ("onnx_threads", 0, "int"),
            ("max_batch", None, "int | None"),
            ("fixed_batch_dim", None, "int | None"),
            ("material_source", None, "str | None"),
        ]),
        (CalibrationApplication, [
            ("values", required, "CalibrationValues | None"),
            ("problems", required, "tuple[str, ...]"),
        ]),
        (CalibrationTransition, [
            ("payload", required, "dict[str, Any] | None"),
            ("action", required, "str"),
            ("problems", (), "tuple[str, ...]"),
        ]),
    ]
    for cls, expected in shapes:
        params_obj = cls.__dataclass_params__
        assert params_obj.frozen is True, cls.__name__
        signature = inspect.signature(cls)
        parameters = list(signature.parameters.values())
        names = [name for name, _, _ in expected]
        assert [p.name for p in parameters] == names, cls.__name__
        fields = cls.__dataclass_fields__
        assert list(fields) == names, cls.__name__
        assert dict(cls.__annotations__) == {
            name: annotation for name, _, annotation in expected
        }, cls.__name__
        for parameter, (name, default, _annotation) in zip(parameters, expected):
            assert parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD, (
                cls.__name__, name)
            field = fields[name]
            if default is required:
                assert parameter.default is required, (cls.__name__, name)
                assert field.default is dataclasses.MISSING, (cls.__name__, name)
                assert field.default_factory is dataclasses.MISSING, (cls.__name__, name)
            else:
                # 型一致込みで比べる（0 と False のすり替えを検出する）。
                assert type(parameter.default) is type(default), (cls.__name__, name)
                assert parameter.default == default, (cls.__name__, name)
                assert type(field.default) is type(default), (cls.__name__, name)
                assert field.default == default, (cls.__name__, name)
                assert field.default_factory is dataclasses.MISSING, (cls.__name__, name)


# --- 追加回帰テスト（fail-closed 強化） -------------------------------------

def test_apply_and_transition_require_calibration_context_while_other_entries_omit_none():
    measured = _valid_payload()
    safe = _valid_payload(
        batch=1, workers=1, composition="safe_fallback", full_verification=False)
    measured_text = serialize_calibration(measured)
    latest = _valid_payload(batch=4, workers=2)

    # 既存契約: これら4入口は context=None を条件照合の省略として扱う。
    assert calibration_payload_problems(measured, context=None) == []
    assert calibration_save_problems(measured, context=None) == []
    assert serialize_calibration(measured, context=None) == measured_text
    assert calibration_proposal_suppressed(payload=measured, context=None) is True
    assert calibration_proposal_suppressed(payload=measured_text, context=None) is True

    # context 必須入口: None も非 context も problems 化し、適用・保持・更新しない。
    for bad_context in (None, {}, "context", 123, object()):
        context: Any = bad_context
        for payload in (measured, safe, measured_text):
            application = apply_calibration(payload, context=context)
            assert application.applied is False
            assert application.values is None
            assert application.problems
            for problem in application.problems:
                problem.encode("utf-8")

        dropped_none = transition_calibration_storage(measured, None, context=context)
        assert dropped_none.action == "dropped"
        assert dropped_none.payload is None
        assert dropped_none.problems
        dropped_update = transition_calibration_storage(
            measured, latest, context=context)
        assert dropped_update.action == "dropped"
        assert dropped_update.payload is None
        assert dropped_update.problems
        dropped_text = transition_calibration_storage(
            measured_text, serialize_calibration(latest), context=context)
        assert dropped_text.action == "dropped"
        assert dropped_text.payload is None
        assert dropped_text.problems
        for transition in (dropped_none, dropped_update, dropped_text):
            for problem in transition.problems:
                problem.encode("utf-8")


def test_str_attribute_raising_unknown_payload_key_is_safely_diagnosed():
    class _BadStr:
        def __str__(self):
            raise RuntimeError("no str")

    class _BadStrSubclass(str):
        def __str__(self):
            raise RuntimeError("no subclass str")

    for key in (_BadStr(), _BadStrSubclass("evil")):
        payload = _valid_payload()
        any_payload: Any = payload
        any_payload[key] = 1
        problems = calibration_payload_problems(payload)
        assert problems
        for problem in problems:
            problem.encode("utf-8")
        assert any("unknown keys:" in problem for problem in problems)
        save_problems = calibration_save_problems(payload, context=_valid_context())
        assert save_problems
        for problem in save_problems:
            problem.encode("utf-8")
        with pytest.raises(ValueError) as excinfo:
            serialize_calibration(payload)
        str(excinfo.value).encode("utf-8")
        assert apply_calibration(payload, context=_valid_context()).applied is False
        assert calibration_proposal_suppressed(
            payload=payload, context=_valid_context()) is False
        dropped = transition_calibration_storage(
            payload, None, context=_valid_context())
        assert dropped.action == "dropped"
        assert dropped.payload is None


def test_unreadable_mapping_payload_and_sample_do_not_leak_exceptions():
    class _BadIterPayload(dict):
        def __iter__(self):
            raise RuntimeError("no iter")

    class _BadGetPayload(dict):
        def get(self, key, default=None):
            raise RuntimeError("no get")

    for cls in (_BadIterPayload, _BadGetPayload):
        payload = cls(_valid_payload())
        problems = calibration_payload_problems(payload)
        assert problems
        for problem in problems:
            problem.encode("utf-8")
        save_problems = calibration_save_problems(
            payload, context=_valid_context())
        assert save_problems
        with pytest.raises(ValueError):
            serialize_calibration(payload)
        assert apply_calibration(payload, context=_valid_context()).applied is False
        assert calibration_proposal_suppressed(
            payload=payload, context=_valid_context()) is False
        assert transition_calibration_storage(
            payload, None, context=_valid_context()).action == "dropped"

    class _BadIterSample(dict):
        def __iter__(self):
            raise RuntimeError("no iter")

    class _BadGetSample(dict):
        def get(self, key, default=None):
            raise RuntimeError("no get")

    # 成功サンプルの列挙・取得が壊れていても候補から除外され、例外は漏れない。
    for bad in (
        _BadIterSample(batch=4, workers=2, throughput=900.0),
        _BadGetSample(batch=4, workers=2, throughput=900.0),
    ):
        selection = select_calibration(
            [bad, {"batch": 1, "workers": 1, "throughput": 100.0}],
            knee_fraction=1.0,
        )
        assert selection.values == CalibrationValues(batch=1, workers=1)
        only_bad = select_calibration([bad], knee_fraction=1.0)
        assert only_bad.values is None
        assert only_bad.reason == "undetermined"

    # 失敗サンプルは __iter__ が壊れていても条件が読めれば剪定に記録する。
    failed_bad_iter = _BadIterSample(
        batch=2, workers=1, failed=True, error="OOM", throughput=900.0)
    pruned = select_calibration([
        failed_bad_iter,
        {"batch": 4, "workers": 2, "throughput": 500.0},
        {"batch": 1, "workers": 1, "throughput": 100.0},
    ], knee_fraction=1.0)
    assert pruned.values == CalibrationValues(batch=1, workers=1)

    # 取得が壊れたサンプルは条件も読めないため除外され例外を漏らさない。
    get_bad = select_calibration(
        [_BadGetSample(batch=1, workers=1, throughput=500.0)],
        knee_fraction=1.0,
    )
    assert get_bad.values is None
    assert get_bad.reason == "undetermined"
