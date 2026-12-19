"""M1 段別判定（排他状態・二重判定・区間会計・スキーマ検証）の性質テスト。"""
import copy
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import tagger_engine
from tagger_engine import bench, measure
from tagger_engine.core import (
    InferenceConfig,
    OnnxTagger,
    PreparedItem,
    TagCategory,
    TagMeta,
)
from tagger_engine.pipeline import PipelineHooks, run_tagging


class _SyntheticTagger:
    """合成 fixture 用のタガー。前処理・推論・後処理の遅延を注入できる。"""

    def __init__(self, *, preprocess_delay: float, inference_delay: float,
                 postprocess_delay: float = 0.001) -> None:
        self.preprocess_delay = float(preprocess_delay)
        self.inference_delay = float(inference_delay)
        self.postprocess_delay = float(postprocess_delay)
        self.session = object()
        self.inference_config = SimpleNamespace(input_size=8, extra_inputs=())
        self.tags = [TagMeta(name="t0", category=TagCategory.GENERAL)]
        self.tag_meta_lookup = {}
        self.effective_provider = "CPUExecutionProvider"
        self.input_batch_dim = None
        self.unsupported_reason = None

    def prepare_one(self, image_path):
        time.sleep(self.preprocess_delay)
        pre = self.preprocess_delay
        return PreparedItem(
            tensor=np.zeros((3, 2, 2), dtype=np.float32),
            nbytes=48,
            load_s=pre * 0.25,
            preprocess_s=pre * 0.75,
            decode_s=pre * 0.25,
            resize_s=pre * 0.50,
            normalize_s=pre * 0.25,
        )

    def infer_prepared(self, items, thresholds=None, max_tags=None, stats=None):
        time.sleep(self.inference_delay + self.postprocess_delay)
        if stats is not None:
            stats["infer_calls"] = int(stats.get("infer_calls", 0)) + 1
            stats["inference_s"] = float(stats.get("inference_s", 0.0)) + self.inference_delay
            stats["postprocess_s"] = (
                float(stats.get("postprocess_s", 0.0)) + self.postprocess_delay)
            measure.record_stage_stat(stats, "stack", self.inference_delay)
            measure.record_stage_stat(stats, "session_run", 0.0)
            measure.record_stage_stat(stats, "activate", self.postprocess_delay)
            measure.record_stage_stat(stats, "select", 0.0)
        return [tagger_engine.TagResult(tags=[]) for _ in items]

    def infer_prepared_scores(self, items):
        return np.zeros((len(items), 1), dtype=np.float64)


def _hooks():
    def write_fn(ctx, tag_result, account):
        change = SimpleNamespace(path=ctx.output_path)
        account(change)
        return "written", change

    return PipelineHooks(
        output_path_for=lambda p: Path(str(p) + ".txt"),
        relative_path_for=lambda p: Path(p.name),
        exists_fn=lambda p: False,
        write_fn=write_fn,
        mode="overwrite",
    )


def _paths(tmp_path: Path, count: int = 3) -> list[Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(count):
        path = tmp_path / f"img_{index}.png"
        path.write_bytes(b"x")
        paths.append(path)
    return paths


def _run_synthetic(tmp_path: Path, *, preprocess_delay: float, inference_delay: float) -> dict:
    stats: dict = {}
    paths = _paths(tmp_path)
    result = run_tagging(
        _SyntheticTagger(preprocess_delay=preprocess_delay,
                         inference_delay=inference_delay),
        paths, thresholds={}, max_tags={}, batch_setting=1, workers_setting=1,
        hooks=_hooks(), stats=stats,
    )
    assert result.written == len(paths)
    return stats


def test_exclusive_ratio_reverses_between_preprocess_and_inference_delays(tmp_path):
    pre_dominant = _run_synthetic(tmp_path / "pre", preprocess_delay=0.05,
                                  inference_delay=0.002)
    inf_dominant = _run_synthetic(tmp_path / "inf", preprocess_delay=0.002,
                                  inference_delay=0.05)
    pre_m = pre_dominant["measurement"]
    inf_m = inf_dominant["measurement"]
    pre_ratio = pre_m["exclusive_ratio"]
    inf_ratio = inf_m["exclusive_ratio"]
    # 前処理遅延では待ちが推論を上回り、推論遅延では推論が待ちを上回る。
    assert pre_ratio["wait"] > pre_ratio["inference"]
    assert inf_ratio["inference"] > inf_ratio["wait"]
    # 第二指標（ワーカー合計前処理 / ワーカー数 / 壁時計）も同じ向きに逆転する。
    assert pre_m["second_indicator"] > inf_m["second_indicator"]
    assert pre_m["second_indicator"] > pre_ratio["inference"]
    assert inf_m["second_indicator"] < inf_ratio["inference"]
    # 区間合計は全体壁時計と 1% 以内で一致する。
    for measurement in (pre_m, inf_m):
        wall = float(measurement["wall_s"])
        total = sum(float(value) for value in measurement["state_s"].values())
        assert wall > 0
        assert abs(total - wall) <= max(wall * measure.INTERVAL_SUM_TOLERANCE_RATIO, 1e-9)
        assert abs(sum(measurement["exclusive_ratio"].values()) - 1.0) <= 0.02
        assert measurement["unmeasured"] is False
        assert measurement["threshold_checks"]["judged"] is True
        stages = measurement["stage_breakdown"]
        for key in ("decode_s", "resize_s", "normalize_s",
                    "stack_s", "session_run_s", "activate_s", "select_s"):
            assert key in stages
        assert measurement["failed_attempts"]["infer_calls"] == 3
        assert measurement["failed_attempts"]["failed_items"] == 0


def test_other_ratio_above_five_percent_is_unmeasured_and_not_judged():
    now = [0.0]
    clock = measure.CoordinatorClock(clock=lambda: now[0])
    clock.start()
    clock.push("other")
    now[0] = 0.06
    clock.pop()
    clock.push("wait")
    now[0] = 0.061
    clock.pop()
    stats = clock.as_stats()
    assert measure.OTHER_MAX_RATIO == 0.05
    assert stats["coordinator_unmeasured"] is True
    assert stats["coordinator_unmeasured_reason"] == "other_ratio"
    measurement = stats["measurement"]
    assert measurement["unmeasured"] is True
    assert measurement["unmeasured_reason"] == "other_ratio"
    assert measurement["threshold_checks"]["judged"] is False
    for check in measurement["threshold_checks"]["checks"].values():
        assert check["pass"] is None


def test_measurement_interval_starts_at_first_submit_and_ends_at_last_result(tmp_path):
    stats: dict = {}
    paths = _paths(tmp_path, 2)
    tagger = _SyntheticTagger(preprocess_delay=0.01, inference_delay=0.01)
    run_tagging(tagger, paths, thresholds={}, max_tags={}, batch_setting=1,
                workers_setting=1, hooks=_hooks(), stats=stats)
    measurement = stats["measurement"]
    # teardown は区間外。区間合計は区間壁時計と一致する。
    assert measurement["interval_closed"] is True
    assert measurement["unmeasured"] is False
    total = sum(measurement["state_s"].values())
    assert abs(total - measurement["wall_s"]) <= max(
        measurement["wall_s"] * measure.INTERVAL_SUM_TOLERANCE_RATIO, 1e-9)
    # 区間外のセッション生成・ウォームアップは環境側の別キーで、区間には入らない。
    assert stats["coordinator_total_s"] >= measurement["wall_s"]
    assert stats["coordinator_teardown_s"] >= 0


def test_schema_validation_requires_keys_and_interval_sum_consistency(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.01, inference_delay=0.01)
    measurement = measure.attach_measurement_context(
        stats["measurement"],
        condition_fingerprint="cond",
        fixture_fingerprint="fixture",
        environment_summary={"python": "3.12"},
        representative_definition=measure.REPRESENTATIVE_DEFINITION,
    )
    payload = {
        "schema": measure.S0_SCHEMA_VERSION,
        "generated_by": "test",
        "model_id": "m",
        "condition_model": "cpu-b1-w1",
        "condition_fingerprint": "cond",
        "fixture_fingerprint": "fixture",
        "environment_summary": {"python": "3.12"},
        "representative_definition": measure.REPRESENTATIVE_DEFINITION,
        "measurement": measurement,
        "fixture": {},
        "environment": {},
        "effective": {},
        "run": {"contract": {"iterations": [{"measurement": measurement}]}},
        "resume_key": {},
    }
    assert measure.validate_result_payload(payload) == []
    missing = copy.deepcopy(payload)
    del missing["measurement"]["second_indicator"]
    assert any("second_indicator" in problem
               for problem in measure.validate_result_payload(missing))
    mismatch = copy.deepcopy(payload)
    mismatch["measurement"]["state_s"]["other"] += 1.0
    assert any("interval sum mismatch" in problem
               for problem in measure.validate_result_payload(mismatch))


def test_cli_terminates_nonzero_when_result_schema_is_invalid(tmp_path, monkeypatch, capsys):
    images = tmp_path / "img.png"
    images.write_bytes(b"x")
    monkeypatch.setattr(bench, "run_condition", lambda *a, **k: {
        "ok": True, "environment": {}, "contract": {}})
    monkeypatch.setattr(bench, "build_payload", lambda *a, **k: {
        "schema": measure.S0_SCHEMA_VERSION,
        "measurement": {},
    })
    code = bench.main([
        "run", "--models-root", str(tmp_path), "--model-id", "m",
        "--images", str(images), "--provider", "cpu",
    ])
    captured = capsys.readouterr()
    assert code != 0
    assert "schema validation failed" in captured.err
    assert "missing" in captured.err


def test_sweep_reduction_rule_limits_batch_and_workers_by_fixture_count():
    assert measure.sweep_shape_limits(fixture_count=10, batch=20) == (10, 1)
    assert measure.clamp_sweep_values(fixture_count=10, batch=4, workers=5) == (4, 2)
    assert measure.clamp_sweep_values(fixture_count=10, batch=1, workers=99) == (1, 10)
    condition = bench.clamp_condition_for_fixture(
        bench.Condition(batch=4, workers=6), fixture_count=10)
    assert condition.batch == 4
    assert condition.workers == 2
    # 枚数以下の batch はそのまま、workers は floor(枚数 / batch) 以下。
    assert bench.clamp_condition_for_fixture(
        bench.Condition(batch=3, workers=4), fixture_count=5).workers == 1


def test_representative_definition_helpers():
    assert measure.representative_index([1.0]) == 0
    assert measure.representative_index([1.0, 3.0]) == 1
    assert measure.representative_index([3.0, 1.0]) == 0
    assert measure.representative_index([1.0, 3.0, 2.0]) == 2
    assert measure.REPRESENTATIVE_DEFINITION["rule"] == "median_if_ge_3_else_larger"


def test_failed_attempts_are_attributed_to_the_failing_stage():
    class _FailSession:
        def run(self, output_names, input_feed):
            raise RuntimeError("session exploded")

    tagger = object.__new__(OnnxTagger)
    tagger.tags = [TagMeta(name="t0", category=TagCategory.GENERAL)]
    tagger._build_tag_arrays()
    tagger.session = _FailSession()
    tagger.input_name = "input"
    tagger.output_name = "output"
    tagger.inference_config = InferenceConfig(output_activation="none")
    tagger.input_batch_dim = None
    stats: dict = {}
    try:
        tagger.infer_prepared(
            [PreparedItem(tensor=np.zeros((3, 2, 2), dtype=np.float32))], stats=stats)
    except RuntimeError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected RuntimeError")
    failed = measure.failed_attempts_from_stats(stats)
    assert failed["infer_calls"] == 1
    assert failed["infer_failed_calls"] == 1
    assert failed["by_stage"] == {"session_run": 1}
    assert stats["batch_hist"]["failed"] == {"1": 1}
