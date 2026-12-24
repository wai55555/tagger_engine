"""較正コア（材料非依存スライス）の性質・往復・不正値テスト。

サンプル画像の取得や実測値は扱わない。選択規則、保存形式、注入点、
提案抑止、保存層の遷移の純粋な振る舞いだけを固定する。
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import tagger_engine
from tagger_engine import (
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
        CalibrationSample(batch=4, workers=2, throughput=100.0),
        CalibrationSample(batch=8, workers=2, throughput=200.0),
        CalibrationSample(batch=4, workers=32, throughput=300.0),  # out of worker clamp
        CalibrationSample(batch=128, workers=2, throughput=400.0),  # out of batch clamp
    ]
    capped = select_calibration(samples, knee_fraction=1.0, max_batch=4)
    assert capped.values == CalibrationValues(batch=4, workers=2)

    fixed = select_calibration(samples, knee_fraction=1.0, max_batch=8, fixed_batch_dim=2)
    assert fixed.values == CalibrationValues(batch=2, workers=2)

    impossible = select_calibration(samples, knee_fraction=1.0, max_batch=1, fixed_batch_dim=2)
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
    for _ in range(200):
        max_batch = rng.choice([None, 1, 2, 4, 8, 16, 64])
        fixed_dim = rng.choice([None, None, 1, 2, 4, 8])
        fraction = rng.choice([0.25, 0.5, 0.75, 0.9, 1.0])
        samples = []
        for _ in range(rng.randint(0, 12)):
            batch = rng.choice([1, 2, 4, 8, 16, 32, 64, 128, 0])
            workers = rng.choice([1, 2, 4, 8, 16, 32, 0])
            if rng.random() < 0.15:
                samples.append(CalibrationSample(batch=batch, workers=workers, failed=True))
            else:
                throughput = rng.choice([
                    rng.uniform(0.1, 500.0),
                    float("nan"),
                    float("inf"),
                    0.0,
                    -1.0,
                ])
                samples.append(CalibrationSample(
                    batch=batch, workers=workers, throughput=throughput))

        selection = select_calibration(
            samples, knee_fraction=fraction, max_batch=max_batch,
            fixed_batch_dim=fixed_dim,
        )
        if not selection.adopted:
            assert selection.values is None
            assert selection.reason == "undetermined"
            continue
        chosen = selection.values
        assert chosen is not None
        chosen_batch = chosen.batch
        chosen_workers = chosen.workers
        assert chosen_batch is not None and chosen_workers is not None
        assert 1 <= chosen_batch <= 64
        assert 1 <= chosen_workers <= 16
        if max_batch is not None:
            assert chosen_batch <= max_batch
        if fixed_dim is not None:
            assert chosen_batch == fixed_dim
        assert selection.max_throughput is not None
        assert selection.threshold == selection.max_throughput * fraction
        # 失敗条件とその条件以上は絶対に採用されない。
        failed = [
            (s.batch, s.workers) for s in samples
            if s.failed and _within_clamp(s.batch, s.workers)
        ]
        for fb, fw in failed:
            assert not (chosen.batch >= fb and chosen.workers >= fw)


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


def test_resolve_auto_calibration_table_failure_adopts_safe_side_candidate():
    resolved = resolve_auto_calibration(provider_class="unknown-class", input_size=448)
    assert resolved.safe_fallback is True
    assert resolved.values == CalibrationValues(batch=1, workers=1)
    assert resolved.batch_source == "safe_fallback"
    assert resolved.workers_source == "safe_fallback"

    fixed = resolve_auto_calibration(
        provider_class="unknown-class", input_size=448, fixed_batch_dim=8)
    assert fixed.safe_fallback is True
    assert fixed.values == CalibrationValues(batch=8, workers=1)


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
                           max_batch=4, fixed_batch_dim=8),
        CalibrationContext(app="a", model_identity="m", effective_provider="p",
                           material_source="bogus"),
    ]
    for context in invalid_contexts:
        assert calibration_payload_problems(payload, context=context)
        assert apply_calibration(payload, context=context).applied is False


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


def test_calibration_safe_fallback_saves_without_full_verification():
    payload = _valid_payload(composition="safe_fallback", full_verification=False)
    assert calibration_payload_problems(payload) == []
    assert calibration_save_problems(payload) == []
    assert deserialize_calibration(serialize_calibration(payload))[0] == payload
    assert apply_calibration(payload, context=_valid_context()).applied is True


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
