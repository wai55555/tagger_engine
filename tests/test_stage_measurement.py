"""M1 段別判定（排他状態・二重判定・区間会計・スキーマ検証）の性質テスト。"""
import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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
                 postprocess_delay: float = 0.001, fixed_stats: bool = False) -> None:
        self.preprocess_delay = float(preprocess_delay)
        self.inference_delay = float(inference_delay)
        self.postprocess_delay = float(postprocess_delay)
        self.fixed_stats = bool(fixed_stats)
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
        started = time.perf_counter()
        time.sleep(self.inference_delay)
        inference_s = time.perf_counter() - started
        post_started = time.perf_counter()
        time.sleep(self.postprocess_delay)
        postprocess_s = time.perf_counter() - post_started
        if self.fixed_stats:
            inference_s = self.inference_delay
            postprocess_s = self.postprocess_delay
        if stats is not None:
            stats["infer_calls"] = int(stats.get("infer_calls", 0)) + 1
            stats["inference_s"] = float(stats.get("inference_s", 0.0)) + inference_s
            stats["postprocess_s"] = (
                float(stats.get("postprocess_s", 0.0)) + postprocess_s)
            measure.record_stage_stat(stats, "stack", inference_s)
            measure.record_stage_stat(stats, "session_run", 0.0)
            measure.record_stage_stat(stats, "activate", postprocess_s)
            measure.record_stage_stat(stats, "select", 0.0)
            hist = stats.get("batch_hist")
            if not isinstance(hist, dict):
                hist = measure.empty_hist(measure.BATCH_HIST_BUCKETS)
            measure.bump_hist(hist, "ok", str(len(items)))
            stats["batch_hist"] = hist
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
    pre_dominant = _run_synthetic(tmp_path / "pre", preprocess_delay=0.08,
                                  inference_delay=0.004)
    inf_dominant = _run_synthetic(tmp_path / "inf", preprocess_delay=0.004,
                                  inference_delay=0.08)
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
    clock.mark_measure_start(now=0.0)
    now[0] = 0.06
    clock.pop()
    clock.push("wait")
    now[0] = 0.061
    clock.pop()
    clock.mark_measure_end(now=0.061)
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
    payload = _valid_result_payload(stats)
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
    tagger.__dict__["tags"] = [TagMeta(name="t0", category=TagCategory.GENERAL)]
    tagger._build_tag_arrays()
    tagger.__dict__["session"] = _FailSession()
    tagger.__dict__["input_name"] = "input"
    tagger.__dict__["output_name"] = "output"
    tagger.__dict__["inference_config"] = InferenceConfig(output_activation="none")
    tagger.__dict__["input_batch_dim"] = None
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


# --- review regression tests -------------------------------------------------
def _coordinator_stats_entry(wall: float) -> dict:
    entry: dict = {"coordinator_total_s": wall, "fixed_batch_dim": None}
    for state in measure.COORDINATOR_STATES:
        entry[measure.stats_totals_key(state)] = wall if state == "wait" else 0.0
    return entry


def _valid_result_payload(stats: dict) -> dict:
    measurement = measure.attach_measurement_context(
        stats["measurement"],
        condition_fingerprint="cond",
        fixture_fingerprint="fixture",
        environment_summary={"python": "3.12"},
        representative_definition=measure.REPRESENTATIVE_DEFINITION,
    )
    workers = int(measurement.get("workers") or 1)
    stage = measurement.get("stage_breakdown")
    counts = stage.get("counts") if isinstance(stage, dict) else None
    count_values = [
        value for value in (counts or {}).values()
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0
    ] if isinstance(counts, dict) else []
    fixture_count = max([1] + count_values)
    top_measurement = copy.deepcopy(measurement)
    iter_measurement = copy.deepcopy(measurement)
    rep_measurement = copy.deepcopy(measurement)
    files = {f"img_{i}.png": {"tags": [], "scores": {}, "status": "written"}
             for i in range(fixture_count)}
    iteration = {
        "wall_s": iter_measurement["wall_s"],
        "raw_wall_s": iter_measurement["wall_s"],
        "fixed_batch_dim": None,
        "effective_batch": 1,
        "effective_workers": workers,
        "files": files,
        "measurement": iter_measurement,
    }
    return {
        "schema": measure.S0_SCHEMA_VERSION,
        "generated_by": "test",
        "model_id": "m",
        "condition_model": "cpu-b1-w1",
        "fixed_batch_dim": None,
        "provider_state": "known",
        "requested_condition": {"batch": 1, "workers": 1},
        "applied_condition": {"batch": 1, "workers": 1},
        "condition_clamped": False,
        "applied_condition_model": "cpu-b1-w1",
        "condition_fingerprint": "cond",
        "fixture_fingerprint": "fixture",
        "environment_summary": {"python": "3.12"},
        "representative_definition": measure.REPRESENTATIVE_DEFINITION,
        "representative": {
            "index": 0,
            "wall_s": rep_measurement["wall_s"],
            "definition": measure.REPRESENTATIVE_DEFINITION,
            "measurement": rep_measurement,
        },
        "measurement": top_measurement,
        "fixture": {"count": fixture_count},
        "environment": {
            "effective_provider": "CPUExecutionProvider",
            "providers": ["CPUExecutionProvider"],
        },
        "effective": {
            "batch": 1,
            "workers": workers,
            "provider": "CPUExecutionProvider",
            "cell": "cpu",
        },
        "run": {
            "effective_provider": "CPUExecutionProvider",
            "fixed_batch_dim": None,
            "provider_state": "known",
            "contract": {
                "cell": "cpu",
                "provider_state": "known",
                "condition": {
                    "provider": "cpu",
                    "requested_batch": 1, "requested_workers": 1,
                    "batch": 1, "workers": 1, "clamped": False,
                },
                "condition_fingerprint": "cond",
                "fixture_fingerprint": "fixture",
                "iterations": [iteration],
                "stats_per_iteration": [
                    _coordinator_stats_entry(iter_measurement["wall_s"]),
                ],
            },
        },
        "resume_key": {},
    }


def _write_pngs(directory: Path, count: int) -> list[Path]:
    from tagger_engine.core import Image

    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(count):
        path = directory / f"img_{index}.png"
        Image.new("RGB", (8, 6)).save(path)
        paths.append(path)
    return paths


def _clock_with_interval_gap(*, wall: float, active: float) -> measure.CoordinatorClock:
    now = [0.0]
    clock = measure.CoordinatorClock(clock=lambda: now[0])
    clock.start()
    clock.mark_measure_start(now=0.0)
    now[0] = max(0.0, wall - active)
    clock.push("wait")
    now[0] = wall
    clock.pop()
    clock.mark_measure_end(now=wall)
    return clock


def _bare_real_tagger(delay: float = 0.001):
    class _StubSession:
        def run(self, output_names, input_feed):
            time.sleep(delay)
            rows = int(input_feed["input"].shape[0])
            return [np.full((rows, 2), 0.5, dtype=np.float64)]

    tagger = object.__new__(OnnxTagger)
    tagger.__dict__["tags"] = [TagMeta(name=f"t{i}", category=TagCategory.GENERAL)
                               for i in range(2)]
    tagger._build_tag_arrays()
    tagger.__dict__["session"] = _StubSession()
    tagger.__dict__["input_name"] = "input"
    tagger.__dict__["output_name"] = "output"
    tagger.__dict__["inference_config"] = InferenceConfig(
        input_size=16, output_activation="none")
    tagger.__dict__["input_batch_dim"] = None
    tagger.__dict__["effective_provider"] = "CPUExecutionProvider"
    tagger.__dict__["session_providers"] = ["CPUExecutionProvider"]
    tagger.__dict__["unsupported_reason"] = None
    tagger.__dict__["tag_meta_lookup"] = {}
    return tagger


def test_streaming_normal_completion_closes_measurement_interval(tmp_path):
    from tagger_engine.pipeline import iter_tag_results

    paths = _paths(tmp_path, 3)
    stats: dict = {}
    items = list(iter_tag_results(
        _SyntheticTagger(preprocess_delay=0.03, inference_delay=0.03),
        paths, batch_setting=1, workers_setting=1, stats=stats))
    assert [item.status for item in items] == ["success", "success", "success"]
    measurement = stats["measurement"]
    assert measurement["interval_closed"] is True
    assert measurement["unmeasured"] is False
    assert measurement["unmeasured_reason"] is None
    assert measurement["threshold_checks"]["judged"] is True
    total = sum(measurement["state_s"].values())
    assert abs(total - measurement["wall_s"]) <= measure.interval_sum_tolerance_s(
        measurement["wall_s"])
    assert stats["coordinator_unmeasured"] is False


def test_measurement_unmeasured_uses_interval_only_and_separates_full_accounting(tmp_path):
    # (a) 区間内 other <= 5%、区間外の other で全体比 > 5%。
    now = [0.0]
    clock = measure.CoordinatorClock(clock=lambda: now[0])
    clock.start()
    clock.push("other")
    now[0] = 0.1
    clock.mark_measure_start(now=0.1)
    now[0] = 0.101
    clock.pop()
    clock.push("wait")
    now[0] = 0.2
    clock.pop()
    clock.mark_measure_end(now=0.2)
    stats = clock.as_stats()
    assert stats["measurement"]["unmeasured"] is False
    assert stats["measurement"]["unmeasured_reason"] is None
    assert stats["full_accounting"]["unmeasured"] is True
    assert stats["full_accounting"]["unmeasured_reason"] == "other_ratio"
    assert stats["coordinator_unmeasured"] is False
    completed = measure.complete_measurement(
        stats["measurement"],
        stage_stats={"decode_s": 0.002, "preprocess_worker_s": 0.008,
                     "stack_s": 0.03, "session_run_s": 0.0,
                     "activate_s": 0.0, "select_s": 0.0,
                     "inference_s": 0.03, "postprocess_s": 0.0},
        workers=1, preprocess_worker_s=0.008,
    )
    assert completed["unmeasured"] is False
    assert completed["threshold_checks"]["judged"] is True

    # (b) 区間内 other > 5%、区間外を含む全体 other <= 5%。
    now = [0.0]
    clock = measure.CoordinatorClock(clock=lambda: now[0])
    clock.start()
    clock.push("eligibility")
    now[0] = 2.0
    clock.pop()
    clock.push("other")
    clock.mark_measure_start(now=2.0)
    now[0] = 2.06
    clock.pop()
    clock.push("wait")
    now[0] = 2.1
    clock.pop()
    clock.mark_measure_end(now=2.1)
    stats = clock.as_stats()
    assert stats["full_accounting"]["unmeasured"] is False
    assert stats["measurement"]["unmeasured"] is True
    assert stats["measurement"]["unmeasured_reason"] == "other_ratio"
    assert stats["coordinator_unmeasured"] is True
    assert stats["coordinator_unmeasured_reason"] == "other_ratio"

    # (c) 一度も投入が無い実行（全件 skip）は区間を作らず no_submission。
    paths = _paths(tmp_path / "skips", 2)
    skip_hooks = PipelineHooks(
        output_path_for=lambda p: Path(str(p) + ".txt"),
        relative_path_for=lambda p: Path(p.name),
        exists_fn=lambda p: True,
        write_fn=lambda ctx, tag_result, account: ("written", None),
        mode="skip",
    )
    skip_stats: dict = {}
    result = run_tagging(
        _SyntheticTagger(preprocess_delay=0.001, inference_delay=0.001),
        paths, thresholds={}, max_tags={}, batch_setting=1, workers_setting=1,
        hooks=skip_hooks, stats=skip_stats)
    assert result.skipped == 2
    assert skip_stats["measurement"]["wall_s"] == 0.0
    assert skip_stats["measurement"]["interval_closed"] is False
    assert skip_stats["measurement"]["unmeasured"] is True
    assert skip_stats["measurement"]["unmeasured_reason"] == "no_submission"
    assert skip_stats["measurement"]["threshold_checks"]["judged"] is False
    assert all(value == 0.0 for value in skip_stats["measurement"]["state_s"].values())
    assert skip_stats["coordinator_unmeasured"] is True
    assert skip_stats["coordinator_unmeasured_reason"] == "no_submission"
    assert skip_stats["full_accounting"]["wall_s"] > 0.0


def test_schema_validation_rejects_inconsistency_nan_and_broken_shapes(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    mismatch_ratio = copy.deepcopy(valid)
    mismatch_ratio["measurement"]["exclusive_ratio"]["inference"] += 0.1
    assert any("does not match state_s/wall_s" in problem
               for problem in measure.validate_result_payload(mismatch_ratio))

    bad_other = copy.deepcopy(valid)
    bad_other["measurement"]["other_ratio"] = 0.2
    bad_other["measurement"]["unmeasured"] = False
    bad_other["measurement"]["unmeasured_reason"] = None
    assert any("requires unmeasured=true" in problem
               for problem in measure.validate_result_payload(bad_other))

    bad_threshold = copy.deepcopy(valid)
    check = bad_threshold["measurement"]["threshold_checks"]["checks"]["inference_min_70"]
    check["pass"] = not bool(check["pass"])
    assert any("threshold_checks" in problem
               for problem in measure.validate_result_payload(bad_threshold))

    for bad_second in (-0.1, 1e9):
        payload = copy.deepcopy(valid)
        payload["measurement"]["second_indicator"] = bad_second
        assert any("second_indicator" in problem
                   for problem in measure.validate_result_payload(payload))

    for mutate in (
        lambda p: p["measurement"].__setitem__("wall_s", float("nan")),
        lambda p: p["measurement"]["state_s"].__setitem__("other", float("inf")),
        lambda p: p["measurement"]["exclusive_ratio"].__setitem__("inference", float("nan")),
    ):
        payload = copy.deepcopy(valid)
        mutate(payload)
        assert any("non-finite" in problem
                   for problem in measure.validate_result_payload(payload))

    bad_run_string = copy.deepcopy(valid)
    bad_run_string["run"] = "broken"
    assert any("run must be an object" in problem
               for problem in measure.validate_result_payload(bad_run_string))

    missing_contract = copy.deepcopy(valid)
    missing_contract["run"] = {}
    assert any("run.contract" in problem
               for problem in measure.validate_result_payload(missing_contract))

    for broken_iterations in ({"a": 1}, []):
        payload = copy.deepcopy(valid)
        payload["run"]["contract"]["iterations"] = broken_iterations
        assert any("iterations" in problem
                   for problem in measure.validate_result_payload(payload))

    missing_rep = copy.deepcopy(valid)
    del missing_rep["representative"]
    assert any("representative" in problem
               for problem in measure.validate_result_payload(missing_rep))

    bad_rep_index = copy.deepcopy(valid)
    bad_rep_index["representative"]["index"] = 5
    assert any("representative.index" in problem
               for problem in measure.validate_result_payload(bad_rep_index))

    bad_rep_wall = copy.deepcopy(valid)
    bad_rep_wall["representative"]["wall_s"] = 999.0
    assert any("representative.wall_s" in problem
               for problem in measure.validate_result_payload(bad_rep_wall))

    bad_rep_measurement = copy.deepcopy(valid)
    bad_rep_measurement["representative"]["measurement"] = copy.deepcopy(
        bad_rep_measurement["measurement"])
    bad_rep_measurement["representative"]["measurement"]["unmeasured"] = True
    bad_rep_measurement["representative"]["measurement"]["unmeasured_reason"] = "injected"
    assert any("representative.measurement" in problem
               for problem in measure.validate_result_payload(bad_rep_measurement))

    bad_fp = copy.deepcopy(valid)
    bad_fp["run"]["contract"]["iterations"][0]["measurement"]["condition_fingerprint"] = "other"
    assert any("condition_fingerprint differs" in problem
               for problem in measure.validate_result_payload(bad_fp))


def test_cli_compare_and_resume_reject_invalid_payloads(tmp_path, monkeypatch, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": measure.S0_SCHEMA_VERSION}), encoding="utf-8")
    legacy = tmp_path / "legacy.json"
    legacy.write_text("{}", encoding="utf-8")
    assert bench.main(["compare", "--legacy", str(legacy), "--current", str(bad)]) != 0
    captured = capsys.readouterr()
    assert "schema validation failed" in captured.err

    _write_pngs(tmp_path / "imgs", 2)
    tagger = SimpleNamespace(
        session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]),
        effective_provider="CPUExecutionProvider", model_path=Path("model.onnx"))

    def fake_build(*args, **kwargs):
        return SimpleNamespace(kind="ok", tagger=tagger, model_path=Path("model.onnx"))

    def fake_collect(tagger_obj, imgs, **kwargs):
        results = [tagger_engine.TagResult(tags=[]) for _ in imgs]
        statuses = [tagger_engine.ItemStatus(index=i, path=Path(p), status="written")
                    for i, p in enumerate(imgs)]
        return SimpleNamespace(
            results=results, statuses=statuses, written=len(imgs), errors=0,
            effective_batch=kwargs.get("batch_setting") or 1,
            effective_workers=kwargs.get("workers_setting") or 1)

    monkeypatch.setattr(bench.tagger_engine, "build_tagger", fake_build)
    monkeypatch.setattr(bench.tagger_engine, "collect_tag_results", fake_collect)
    code = bench.main([
        "run", "--models-root", str(tmp_path), "--model-id", "m",
        "--images", str(tmp_path / "imgs"), "--limit", "2",
        "--provider", "cpu", "--batch", "1", "--workers", "1",
        "--warmup", "0", "--iterations", "1", "--resume", str(bad),
    ])
    captured = capsys.readouterr()
    assert code != 0
    assert "resume payload schema validation failed" in captured.err


def test_cli_records_requested_and_applied_conditions_and_plan_dedupes(tmp_path, monkeypatch, capsys):
    _write_pngs(tmp_path / "imgs", 10)
    tagger = SimpleNamespace(
        session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]),
        effective_provider="CPUExecutionProvider", model_path=Path("model.onnx"))

    def fake_build(*args, **kwargs):
        return SimpleNamespace(kind="ok", tagger=tagger, model_path=Path("model.onnx"))

    def fake_collect(tagger_obj, imgs, **kwargs):
        results = [tagger_engine.TagResult(tags=[]) for _ in imgs]
        statuses = [tagger_engine.ItemStatus(index=i, path=Path(p), status="written")
                    for i, p in enumerate(imgs)]
        return SimpleNamespace(
            results=results, statuses=statuses, written=len(imgs), errors=0,
            effective_batch=kwargs.get("batch_setting") or 1,
            effective_workers=kwargs.get("workers_setting") or 1)

    monkeypatch.setattr(bench.tagger_engine, "build_tagger", fake_build)
    monkeypatch.setattr(bench.tagger_engine, "collect_tag_results", fake_collect)
    output = tmp_path / "payload.json"
    code = bench.main([
        "run", "--models-root", str(tmp_path), "--model-id", "m",
        "--images", str(tmp_path / "imgs"), "--limit", "10",
        "--provider", "cpu", "--batch", "32", "--workers", "8",
        "--warmup", "0", "--iterations", "1", "--budget-min", "10",
        "--output", str(output),
    ])
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert code == 0 and summary["ok"] is True
    assert summary["requested_batch"] == 32
    assert summary["requested_workers"] == 8
    assert summary["applied_batch"] == 10
    assert summary["applied_workers"] == 1
    assert summary["condition_clamped"] is True
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["requested_condition"] == {"batch": 32, "workers": 8}
    assert payload["applied_condition"] == {"batch": 10, "workers": 1}
    assert payload["condition_clamped"] is True
    assert payload["applied_condition_model"] == "cpu-b10-w1"

    conditions = tmp_path / "conditions.json"
    conditions.write_text(json.dumps([
        {"provider": "cpu", "batch": 32, "workers": 8, "warmup": 1, "iterations": 1},
        {"provider": "cpu", "batch": 16, "workers": 4, "warmup": 1, "iterations": 1},
    ]), encoding="utf-8")
    code = bench.main([
        "plan", "--conditions", str(conditions), "--fixture-count", "10",
        "--budget-min", "30",
    ])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["duplicate_count"] == 1
    assert len(out["scheduled"]) == 1
    assert out["requested_conditions"][0]["batch"] == 32
    assert out["requested_conditions"][1]["batch"] == 16
    assert out["applied_conditions"][0] == out["applied_conditions"][1]
    assert out["condition_mapping"][1]["excluded_duplicate"] is True
    assert out["duplicates"][0]["duplicate_of"] == 0


def test_stats_dict_reuse_measurement_matches_single_run(tmp_path):
    polluted = {
        "load_s": 100.0, "preprocess_worker_s": 100.0, "preprocess_s": 100.0,
        "decode_s": 100.0, "resize_s": 100.0, "normalize_s": 100.0,
        "decode_n": 50, "resize_n": 50, "normalize_n": 50,
        "stack_s": 100.0, "session_run_s": 100.0, "activate_s": 100.0,
        "select_s": 100.0, "inference_s": 100.0, "postprocess_s": 100.0,
        "infer_calls": 50, "infer_failed_calls": 7, "inference_errors": 3,
        "batch_hist": {"ok": {"64": 99}, "failed": {"32": 4}},
        "infer_failed_by_stage": {"session_run": 7},
    }
    reused_paths = _paths(tmp_path / "reused", 3)
    run_tagging(
        _SyntheticTagger(preprocess_delay=0.01, inference_delay=0.01,
                         fixed_stats=True),
        reused_paths, thresholds={}, max_tags={}, batch_setting=1,
        workers_setting=1, hooks=_hooks(), stats=polluted)
    reused = polluted["measurement"]

    fresh_stats: dict = {}
    fresh_paths = _paths(tmp_path / "fresh", 3)
    run_tagging(
        _SyntheticTagger(preprocess_delay=0.01, inference_delay=0.01,
                         fixed_stats=True),
        fresh_paths, thresholds={}, max_tags={}, batch_setting=1,
        workers_setting=1, hooks=_hooks(), stats=fresh_stats)
    fresh = fresh_stats["measurement"]
    for key in ("decode_s", "resize_s", "normalize_s", "stack_s", "session_run_s",
                "activate_s", "select_s", "preprocess_worker_s", "preprocess_total_s",
                "inference_s", "postprocess_s"):
        assert reused["stage_breakdown"][key] == fresh["stage_breakdown"][key]
    assert reused["stage_breakdown"]["inference_s"] < 1.0
    assert reused["stage_breakdown"]["postprocess_s"] < 1.0
    assert reused["batch_distribution"] == fresh["batch_distribution"] == {
        "ok": {"1": 3}, "failed": {}}
    assert reused["failed_attempts"]["infer_calls"] == 3
    assert reused["failed_attempts"]["infer_failed_calls"] == 0
    assert reused["failed_attempts"]["inference_errors"] == 0
    assert reused["failed_attempts"]["by_stage"] == {}
    assert reused["preprocess_total_s"] == fresh["preprocess_total_s"]
    for run_measurement in (reused, fresh):
        expected_second = (
            run_measurement["preprocess_total_s"] / run_measurement["workers"]) / run_measurement["wall_s"]
        assert run_measurement["second_indicator"] is not None
        assert abs(run_measurement["second_indicator"] - expected_second) <= 1e-6


def test_second_indicator_includes_decode_and_decode_dominant_fails_thresholds(tmp_path):
    class _DecodeHeavyTagger(_SyntheticTagger):
        def prepare_one(self, image_path):
            time.sleep(0.08)
            return PreparedItem(
                tensor=np.zeros((3, 2, 2), dtype=np.float32),
                nbytes=48,
                load_s=0.08,
                preprocess_s=0.005,
                decode_s=0.08,
                resize_s=0.003,
                normalize_s=0.002,
            )

    paths = _paths(tmp_path, 2)
    stats: dict = {}
    run_tagging(
        _DecodeHeavyTagger(preprocess_delay=0.08, inference_delay=0.002),
        paths, thresholds={}, max_tags={}, batch_setting=1, workers_setting=1,
        hooks=_hooks(), stats=stats)
    measurement = stats["measurement"]
    assert measurement["preprocess_total_s"] > measurement["preprocess_worker_s"]
    expected = (measurement["preprocess_total_s"] / measurement["workers"]) / measurement["wall_s"]
    assert abs(measurement["second_indicator"] - expected) <= 1e-4
    assert measurement["second_indicator"] > 0.5
    checks = measurement["threshold_checks"]["checks"]
    assert checks["preprocess_plus_postprocess_max_15"]["pass"] is False
    assert checks["preprocess_alone_max_25_s1_before"]["pass"] is False
    assert checks["preprocess_alone_max_20_s1_after"]["pass"] is False


def test_slow_progress_is_not_counted_as_inference_state(tmp_path):
    def slow_progress(done, total):
        time.sleep(0.04)

    paths = _paths(tmp_path, 2)
    stats: dict = {}
    run_tagging(
        _SyntheticTagger(preprocess_delay=0.002, inference_delay=0.01),
        paths, thresholds={}, max_tags={}, batch_setting=1, workers_setting=1,
        hooks=_hooks(), progress_cb=slow_progress, stats=stats)
    measurement = stats["measurement"]
    assert measurement["exclusive_ratio"]["inference"] < 0.5
    assert measurement["unmeasured"] is True
    assert measurement["unmeasured_reason"] == "other_ratio"
    assert measurement["threshold_checks"]["judged"] is False


def test_fifty_ms_boundary_and_even_representative_definition(tmp_path):
    # ちょうど 50ms は比率判定を適用し、50ms 未満は免除する。
    now = [0.0]
    clock = measure.CoordinatorClock(clock=lambda: now[0])
    clock.start()
    clock.push("other")
    clock.mark_measure_start(now=0.0)
    now[0] = 0.045
    clock.pop()
    clock.push("wait")
    now[0] = 0.05
    clock.pop()
    clock.mark_measure_end(now=0.05)
    stats = clock.as_stats()
    assert stats["measurement"]["wall_s"] == 0.05
    assert stats["measurement"]["unmeasured"] is True
    assert stats["measurement"]["unmeasured_reason"] == "other_ratio"

    now = [0.0]
    clock = measure.CoordinatorClock(clock=lambda: now[0])
    clock.start()
    clock.push("other")
    clock.mark_measure_start(now=0.0)
    now[0] = 0.0441
    clock.pop()
    clock.push("wait")
    now[0] = 0.049
    clock.pop()
    clock.mark_measure_end(now=0.049)
    stats = clock.as_stats()
    assert stats["measurement"]["other_ratio"] > measure.OTHER_MAX_RATIO
    assert stats["measurement"]["unmeasured"] is False

    assert measure.representative_index([1.0, 2.0, 3.0, 100.0]) == 1
    assert measure.representative_index([1.0, 2.0, 3.0, 4.0]) == 1
    definition = measure.REPRESENTATIVE_DEFINITION
    assert definition["iterations_ge_3"] == "closest_to_median_wall_s"
    assert "two_middle" in definition["even_median"]


def test_interval_tolerance_unifies_clock_and_schema_boundaries(tmp_path):
    assert measure.interval_sum_tolerance_s(0.2) == 0.002
    assert measure.interval_sum_tolerance_s(0.0002) == measure.ROUNDING_ALLOWANCE_S
    # 0.2s で残差 4ms（2%）は未計測。
    clock = _clock_with_interval_gap(wall=0.2, active=0.196)
    stats = clock.as_stats()
    assert stats["measurement"]["unmeasured"] is True
    assert stats["measurement"]["unmeasured_reason"] == "residual"
    # 10s で残差 50ms（0.5%）は許容される。
    clock = _clock_with_interval_gap(wall=10.0, active=9.95)
    stats = clock.as_stats()
    assert stats["measurement"]["unmeasured"] is False
    assert stats["measurement"]["unmeasured_reason"] is None
    # 1% と丸め余裕の境界をスキーマ検証も同じ関数で判定する。
    stats = _run_synthetic(tmp_path, preprocess_delay=0.01, inference_delay=0.01)
    valid = _valid_result_payload(stats)
    wall = valid["measurement"]["wall_s"]
    tolerance = measure.interval_sum_tolerance_s(wall)
    assert tolerance >= wall * measure.INTERVAL_SUM_TOLERANCE_RATIO
    tiny = copy.deepcopy(valid)
    tiny["measurement"]["state_s"]["other"] += tolerance * 0.9
    assert not any("interval sum mismatch" in problem
                   for problem in measure.validate_result_payload(tiny))


def test_real_core_stage_timings_and_postprocess_reclassification(tmp_path):
    from tagger_engine.core import Image

    image_path = tmp_path / "real.png"
    Image.new("RGB", (32, 24), (10, 20, 30)).save(image_path)
    tagger = _bare_real_tagger(delay=0.002)
    item = tagger.prepare_one(image_path)
    assert item.error_kind is None
    assert item.decode_s > 0 and item.resize_s > 0 and item.normalize_s > 0
    assert item.decode_s == item.load_s
    assert abs((item.decode_s + item.resize_s + item.normalize_s)
               - (item.load_s + item.preprocess_s)) < 0.005

    core_stats: dict = {}
    results = tagger.infer_prepared([item], stats=core_stats)
    assert len(results) == 1
    for key in ("stack_s", "session_run_s", "activate_s", "select_s"):
        assert key in core_stats
    assert core_stats["session_run_s"] > 0
    assert abs(core_stats["inference_s"] - (
        core_stats["stack_s"] + core_stats["session_run_s"])) <= 1e-5
    assert abs(core_stats["postprocess_s"] - (
        core_stats["activate_s"] + core_stats["select_s"])) <= 1e-5

    pipeline_stats: dict = {}
    collected = tagger_engine.collect_tag_results(tagger, [image_path], stats=pipeline_stats)
    assert collected.written == 1
    measurement = pipeline_stats["measurement"]
    postprocess_s = measurement["stage_breakdown"]["postprocess_s"]
    assert postprocess_s > 0
    assert abs(measurement["state_s"]["postprocess"] - postprocess_s) < 1e-4
    assert abs(pipeline_stats["coordinator_postprocess_s"] - postprocess_s) < 1e-4
    inference_s = measurement["stage_breakdown"]["inference_s"]
    assert abs(measurement["state_s"]["inference"] - inference_s) < 0.002
    state_total = sum(measurement["state_s"].values())
    assert abs(state_total - measurement["wall_s"]) <= measure.interval_sum_tolerance_s(
        measurement["wall_s"])


def test_legacy_prepared_item_does_not_fabricate_substage_breakdown(tmp_path):
    class _LegacyPrepItemTagger(_SyntheticTagger):
        def prepare_one(self, image_path):
            return PreparedItem(
                tensor=np.zeros((3, 2, 2), dtype=np.float32),
                nbytes=48,
                load_s=0.002,
                preprocess_s=0.01,
            )

    paths = _paths(tmp_path, 1)
    stats: dict = {}
    run_tagging(
        _LegacyPrepItemTagger(preprocess_delay=0.0, inference_delay=0.001),
        paths, thresholds={}, max_tags={}, batch_setting=1, workers_setting=1,
        hooks=_hooks(), stats=stats)
    assert stats["decode_s"] > 0
    assert stats["resize_s"] == 0.0
    assert stats["normalize_s"] == 0.0


def test_reclassify_overflow_marks_measurement_unmeasured() -> None:
    now = [0.0]
    clock = measure.CoordinatorClock(clock=lambda: now[0])
    clock.start()
    clock.push("inference")
    clock.mark_measure_start(now=0.0)
    now[0] = 0.1
    clock.pop()
    clock.mark_measure_end(now=0.1)
    moved = clock.reclassify(from_state="inference", to_state="postprocess", seconds=0.5)
    assert moved <= 0.1 + 1e-9
    stats = clock.as_stats()
    assert stats["measurement"]["unmeasured"] is True
    assert stats["measurement"]["unmeasured_reason"] == "reclassify_overflow"
    assert stats["measurement"]["threshold_checks"]["judged"] is False
    assert stats["full_accounting"]["unmeasured"] is True
    assert stats["full_accounting"]["unmeasured_reason"] == "reclassify_overflow"


def test_unmeasured_stats_keep_head_blocked_postprocess_and_queue_depth() -> None:
    from tagger_engine.pipeline import measure_stats

    now = [0.0]
    clock = measure.CoordinatorClock(clock=lambda: now[0])
    clock.start()
    clock.push("other")
    clock.mark_measure_start(now=0.0)
    now[0] = 0.06
    clock.pop()
    clock.push("wait")
    clock.record_subset("head_blocked", 0.001)
    now[0] = 0.0605
    clock.pop()
    clock.push("postprocess")
    now[0] = 0.0607
    clock.pop()
    clock.mark_measure_end(now=0.0607)
    stats = measure_stats(clock, None, 5)
    assert stats["coordinator_unmeasured"] is True
    assert stats["head_blocked_s"] == approx_value(0.001)
    assert stats["coordinator_postprocess_s"] == approx_value(0.0002)
    assert stats["measurement"]["state_s"]["postprocess"] == approx_value(0.0002)
    assert stats["queue_depth_max"] == 5


def approx_value(expected: float, tolerance: float = 1e-6) -> float:
    class _Approx(float):
        def __eq__(self, other: object) -> bool:
            return isinstance(other, (int, float)) and abs(float(other) - expected) <= tolerance
    return _Approx(expected)


def test_invalid_batch_workers_and_fixture_count_are_rejected(tmp_path, capsys):
    invalid_cases: list[dict[str, Any]] = [
        {"batch": 0}, {"batch": 4.9}, {"batch": True}, {"workers": -3}, {"workers": 0},
    ]
    for kwargs in invalid_cases:
        try:
            bench.Condition(**kwargs)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"expected ValueError for {kwargs}")
    for call in (
        lambda: measure.sweep_shape_limits(fixture_count=0, batch=1),
        lambda: measure.sweep_shape_limits(fixture_count=10, batch=0),
        lambda: measure.clamp_sweep_values(fixture_count=10, batch=4, workers=-1),
    ):
        try:
            call()
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("expected ValueError")
    conditions = tmp_path / "conditions.json"
    conditions.write_text(json.dumps([
        {"provider": "cpu", "batch": 4.9, "workers": 1},
    ]), encoding="utf-8")
    assert bench.main(["plan", "--conditions", str(conditions), "--fixture-count", "10"]) != 0
    capsys.readouterr()
    conditions.write_text(json.dumps([
        {"provider": "cpu", "batch": 1, "workers": 1},
    ]), encoding="utf-8")
    assert bench.main(["plan", "--conditions", str(conditions), "--fixture-count", "0"]) != 0
    capsys.readouterr()
    images = _write_pngs(tmp_path / "imgs", 2)
    assert bench.main([
        "run", "--models-root", str(tmp_path), "--model-id", "m",
        "--images", str(tmp_path / "imgs"), "--limit", "2", "--batch", "0",
    ]) != 0
    captured = capsys.readouterr()
    assert "invalid condition" in captured.err
    assert len(images) == 2


def test_schema_accepts_tiny_interval_rounding_within_allowance(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.0001, inference_delay=0.0001)
    payload = _valid_result_payload(stats)
    measurement = payload["measurement"]
    assert measurement["wall_s"] > 0
    assert measure.interval_sum_tolerance_s(measurement["wall_s"]) >= measure.ROUNDING_ALLOWANCE_S
    assert measure.validate_result_payload(payload) == []


# --- R4 review regression tests ---------------------------------------------
def _measurement_for_wall(wall: float) -> dict:
    state_s = {state: 0.0 for state in measure.COORDINATOR_STATES}
    state_s["wait"] = wall
    base = measure.CoordinatorClock._measurement_dict(
        state_s, wall, 0.0, unmeasured=False, reason=None, closed=True)
    completed = measure.complete_measurement(
        base, stage_stats={}, workers=1, preprocess_worker_s=0.0)
    return measure.attach_measurement_context(
        completed,
        condition_fingerprint="cond",
        fixture_fingerprint="fixture",
        environment_summary={"python": "3.12"},
        representative_definition=measure.REPRESENTATIVE_DEFINITION,
    )


def _payload_from_measurements(walls: list[float], rep_index: int) -> dict:
    measurements = [_measurement_for_wall(wall) for wall in walls]
    iterations = [
        {
            "wall_s": m["wall_s"],
            "raw_wall_s": m["wall_s"],
            "fixed_batch_dim": None,
            "effective_batch": 1,
            "effective_workers": 1,
            "files": {"img_0.png": {"status": "written", "tags": [], "scores": {}}},
            "measurement": m,
        }
        for m in measurements
    ]
    top_measurement = copy.deepcopy(measurements[rep_index])
    rep_measurement = copy.deepcopy(measurements[rep_index])
    return {
        "schema": measure.S0_SCHEMA_VERSION,
        "generated_by": "test",
        "model_id": "m",
        "condition_model": "cpu-b1-w1",
        "fixed_batch_dim": None,
        "provider_state": "known",
        "requested_condition": {"batch": 1, "workers": 1},
        "applied_condition": {"batch": 1, "workers": 1},
        "condition_clamped": False,
        "applied_condition_model": "cpu-b1-w1",
        "condition_fingerprint": "cond",
        "fixture_fingerprint": "fixture",
        "environment_summary": {"python": "3.12"},
        "representative_definition": measure.REPRESENTATIVE_DEFINITION,
        "representative": {
            "index": rep_index,
            "wall_s": rep_measurement["wall_s"],
            "definition": measure.REPRESENTATIVE_DEFINITION,
            "measurement": rep_measurement,
        },
        "measurement": top_measurement,
        "fixture": {"count": 1},
        "environment": {
            "effective_provider": "CPUExecutionProvider",
            "providers": ["CPUExecutionProvider"],
        },
        "effective": {
            "batch": 1, "workers": 1,
            "provider": "CPUExecutionProvider", "cell": "cpu",
        },
        "run": {
            "effective_provider": "CPUExecutionProvider",
            "fixed_batch_dim": None,
            "provider_state": "known",
            "contract": {
                "cell": "cpu",
                "provider_state": "known",
                "condition": {
                    "provider": "cpu",
                    "requested_batch": 1, "requested_workers": 1,
                    "batch": 1, "workers": 1, "clamped": False,
                },
                "condition_fingerprint": "cond",
                "fixture_fingerprint": "fixture",
                "iterations": iterations,
                "stats_per_iteration": [
                    _coordinator_stats_entry(m["wall_s"]) for m in measurements
                ],
            },
        },
        "resume_key": {},
    }


def test_streaming_stop_and_errorize_sweeps_are_unmeasured(tmp_path):
    from tagger_engine.pipeline import iter_tag_results

    # 停止掃引: 1 件成功後に停止し残りが cancelled として配送される。
    stop_paths = _paths(tmp_path / "stop", 3)
    stop_stats: dict = {}
    stopped = [False]

    def stop_checker() -> bool:
        return stopped[0]

    iterator = iter_tag_results(
        _SyntheticTagger(preprocess_delay=0.02, inference_delay=0.02),
        stop_paths, batch_setting=1, workers_setting=1,
        stop_checker=stop_checker, stats=stop_stats)
    first = next(iterator)
    assert first.status == "success"
    stopped[0] = True
    rest = list(iterator)
    assert rest and all(item.status == "cancelled" for item in rest)
    stop_m = stop_stats["measurement"]
    assert stop_m["unmeasured"] is True
    assert stop_m["unmeasured_reason"] == "stream_stopped"
    assert stop_m["threshold_checks"]["judged"] is False
    assert stop_stats["coordinator_unmeasured_reason"] == "stream_stopped"

    # errorize 掃引: 固定バッチ推論失敗で残りが error として配送される。
    class _FailingFixedTagger(_SyntheticTagger):
        def __init__(self):
            super().__init__(preprocess_delay=0.002, inference_delay=0.002)
            self.input_batch_dim = 1

        def infer_prepared(self, items, thresholds=None, max_tags=None, stats=None):
            raise RuntimeError("fixed inference exploded")

    error_paths = _paths(tmp_path / "error", 3)
    error_stats: dict = {}
    items = list(iter_tag_results(
        _FailingFixedTagger(), error_paths,
        batch_setting=1, workers_setting=1, stats=error_stats))
    assert items and all(item.status == "error" for item in items)
    error_m = error_stats["measurement"]
    assert error_m["unmeasured"] is True
    assert error_m["unmeasured_reason"] == "stream_errorized"
    assert error_m["threshold_checks"]["judged"] is False


def test_streaming_consumer_time_is_included_symmetrically(tmp_path):
    from tagger_engine.pipeline import iter_tag_results

    paths = _paths(tmp_path, 1)
    stats: dict = {}
    items = []
    for item in iter_tag_results(
            _SyntheticTagger(preprocess_delay=0.005, inference_delay=0.005),
            paths, batch_setting=1, workers_setting=1, stats=stats):
        items.append(item)
        time.sleep(0.2)
    assert len(items) == 1 and items[0].status == "success"
    measurement = stats["measurement"]
    assert measurement["wall_s"] >= 0.19
    assert measurement["state_s"]["other"] >= 0.19
    assert measurement["other_ratio"] > measure.OTHER_MAX_RATIO
    assert measurement["unmeasured"] is True
    assert measurement["unmeasured_reason"] == "other_ratio"
    assert measurement["threshold_checks"]["judged"] is False


def test_clock_no_submission_sets_coordinator_unmeasured_consistently():
    now = [0.0]
    clock = measure.CoordinatorClock(clock=lambda: now[0])
    clock.start()
    clock.push("wait")
    now[0] = 0.01
    clock.pop()
    stats = clock.as_stats()
    assert stats["measurement"]["unmeasured"] is True
    assert stats["measurement"]["unmeasured_reason"] == "no_submission"
    assert stats["coordinator_unmeasured"] is True
    assert stats["coordinator_unmeasured_reason"] == "no_submission"
    for state in measure.COORDINATOR_STATES:
        assert measure.stats_totals_key(state) in stats


def test_stats_reuse_clears_coordinator_values_in_both_orders(tmp_path):
    paths = _paths(tmp_path / "normal", 2)
    skip_paths = _paths(tmp_path / "skip", 2)
    skip_hooks = PipelineHooks(
        output_path_for=lambda p: Path(str(p) + ".txt"),
        relative_path_for=lambda p: Path(p.name),
        exists_fn=lambda p: True,
        write_fn=lambda ctx, tag_result, account: ("written", None),
        mode="skip",
    )

    # 計測済み -> 未計測
    stats: dict = {}
    run_tagging(
        _SyntheticTagger(preprocess_delay=0.02, inference_delay=0.02),
        paths, thresholds={}, max_tags={}, batch_setting=1, workers_setting=1,
        hooks=_hooks(), stats=stats)
    old_inference = stats["coordinator_inference_s"]
    assert old_inference > 0.01
    assert stats["coordinator_unmeasured"] is False
    assert stats["coordinator_unmeasured_reason"] is None
    run_tagging(
        _SyntheticTagger(preprocess_delay=0.001, inference_delay=0.001),
        skip_paths, thresholds={}, max_tags={}, batch_setting=1, workers_setting=1,
        hooks=skip_hooks, stats=stats)
    assert stats["measurement"]["unmeasured_reason"] == "no_submission"
    assert stats["coordinator_unmeasured"] is True
    assert stats["coordinator_unmeasured_reason"] == "no_submission"
    for state in measure.COORDINATOR_STATES:
        assert measure.stats_totals_key(state) in stats
    assert stats["coordinator_inference_s"] == 0.0
    assert stats["coordinator_inference_s"] != old_inference
    assert stats["coordinator_postprocess_s"] == 0.0

    # 未計測 -> 計測済み
    stats2: dict = {}
    run_tagging(
        _SyntheticTagger(preprocess_delay=0.001, inference_delay=0.001),
        skip_paths, thresholds={}, max_tags={}, batch_setting=1, workers_setting=1,
        hooks=skip_hooks, stats=stats2)
    assert stats2["coordinator_unmeasured"] is True
    assert stats2["coordinator_unmeasured_reason"] == "no_submission"
    run_tagging(
        _SyntheticTagger(preprocess_delay=0.01, inference_delay=0.01),
        paths, thresholds={}, max_tags={}, batch_setting=1, workers_setting=1,
        hooks=_hooks(), stats=stats2)
    assert stats2["coordinator_unmeasured"] is False
    assert stats2["coordinator_unmeasured_reason"] is None
    assert stats2["coordinator_inference_s"] > 0.0


def test_schema_rejects_other_flag_override_and_representative_mismatches(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    bypass = copy.deepcopy(valid)
    bypass["measurement"]["wall_s"] = 1.0
    bypass["measurement"]["other_ratio"] = 0.2
    bypass["measurement"]["other_ratio_check_applies"] = False
    problems = measure.validate_result_payload(bypass)
    assert any("other_ratio_check_applies does not match wall_s boundary" in p
               for p in problems)
    assert any("requires unmeasured=true" in p for p in problems)

    # 代表反復 [1, 2, 3, 100] の正しい代表は index 1（中央 2.5 に最も近い 2）。
    multi = _payload_from_measurements([1.0, 2.0, 3.0, 100.0], 1)
    assert measure.validate_result_payload(multi) == []

    bad_index = copy.deepcopy(multi)
    bad_index["representative"]["index"] = 0
    bad_index["representative"]["wall_s"] = 1.0
    bad_index["representative"]["measurement"] = bad_index["run"]["contract"]["iterations"][0]["measurement"]
    assert any("representative.index does not match representative rule" in p
               for p in measure.validate_result_payload(bad_index))

    bad_top = copy.deepcopy(multi)
    bad_top["measurement"] = copy.deepcopy(
        bad_top["run"]["contract"]["iterations"][0]["measurement"])
    assert any("measurement differs from representative.measurement" in p
               for p in measure.validate_result_payload(bad_top))

    bad_def = copy.deepcopy(valid)
    bad_def["representative_definition"] = {"rule": "fastest"}
    assert any("representative_definition" in p
               for p in measure.validate_result_payload(bad_def))

    bad_iter_wall = copy.deepcopy(multi)
    bad_iter_wall["run"]["contract"]["iterations"][0]["wall_s"] = 1.5
    assert any("wall_s does not match measurement.wall_s" in p
               for p in measure.validate_result_payload(bad_iter_wall))


def test_schema_rejects_stage_residual_and_contract_fingerprint_fabrication(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    stage_inf = copy.deepcopy(valid)
    stage_inf["measurement"]["stage_breakdown"]["inference_s"] = 999.0
    assert any("stage_breakdown" in p
               for p in measure.validate_result_payload(stage_inf))

    stage_resize = copy.deepcopy(valid)
    stage_resize["measurement"]["stage_breakdown"]["resize_s"] = 999.0
    stage_resize["measurement"]["stage_breakdown"]["preprocess_worker_s"] = 0.0
    assert any("stage_breakdown" in p
               for p in measure.validate_result_payload(stage_resize))

    bad_ratio = copy.deepcopy(valid)
    bad_ratio["measurement"]["stage_breakdown"]["ratio_to_wall"]["inference_s"] = 999.0
    assert any("ratio_to_wall" in p
               for p in measure.validate_result_payload(bad_ratio))

    bad_residual = copy.deepcopy(valid)
    bad_residual["measurement"]["residual_s"] = 0.04
    assert any("residual_s" in p
               for p in measure.validate_result_payload(bad_residual))

    missing_fp = copy.deepcopy(valid)
    del missing_fp["run"]["contract"]["condition_fingerprint"]
    del missing_fp["run"]["contract"]["fixture_fingerprint"]
    problems = measure.validate_result_payload(missing_fp)
    assert any("condition_fingerprint is required" in p for p in problems)
    assert any("fixture_fingerprint is required" in p for p in problems)


def test_schema_requires_and_checks_requested_applied_conditions(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    bad = copy.deepcopy(valid)
    bad["condition_model"] = "cpu-b32-w8"
    bad["requested_condition"] = {"batch": 32, "workers": 8}
    bad["applied_condition"] = {"batch": 10, "workers": 1}
    bad["condition_clamped"] = False
    bad["applied_condition_model"] = "cpu-b32-w8"
    bad["run"]["contract"]["condition"] = {
        "requested_batch": 32, "requested_workers": 8,
        "batch": 10, "workers": 1, "clamped": False,
    }
    problems = measure.validate_result_payload(bad)
    assert any("condition_clamped does not match" in p for p in problems)
    assert any("applied_condition_model does not match" in p for p in problems)

    missing = copy.deepcopy(valid)
    for key in ("requested_condition", "applied_condition",
                "condition_clamped", "applied_condition_model"):
        missing.pop(key, None)
    problems = measure.validate_result_payload(missing)
    for key in ("requested_condition", "applied_condition",
                "condition_clamped", "applied_condition_model"):
        assert any(key in p for p in problems)


def test_reclassify_overflow_is_separated_between_full_and_interval():
    now = [0.0]
    clock = measure.CoordinatorClock(clock=lambda: now[0])
    clock.start()
    clock.push("inference")
    now[0] = 1.0
    clock.pop()
    clock.push("inference")
    clock.mark_measure_start(now=1.0)
    now[0] = 1.1
    clock.pop()
    clock.mark_measure_end(now=1.1)
    moved = clock.reclassify(from_state="inference", to_state="postprocess", seconds=0.5)
    assert moved <= 0.5 + 1e-9
    stats = clock.as_stats()
    assert stats["measurement"]["unmeasured"] is True
    assert stats["measurement"]["unmeasured_reason"] == "reclassify_overflow"
    assert stats["full_accounting"]["unmeasured"] is False
    assert stats["full_accounting"]["unmeasured_reason"] is None
    assert "threshold_checks" not in stats["full_accounting"]
    assert stats["full_accounting"]["state_s"]["inference"] == approx_value(0.6)
    assert stats["full_accounting"]["state_s"]["postprocess"] == approx_value(0.5)


def test_raw_scores_fallback_is_unmeasured_with_reason(tmp_path):
    from tagger_engine.pipeline import iter_tag_results

    class _RawFallbackTagger:
        def __init__(self):
            self.session = object()
            self.inference_config = SimpleNamespace(input_size=8, extra_inputs=())
            self.tags = [TagMeta(name="t0", category=TagCategory.GENERAL)]
            self.tag_meta_lookup = {}
            self.effective_provider = "CPUExecutionProvider"
            self.input_batch_dim = None
            self.unsupported_reason = None

        def prepare_one(self, image_path):
            return PreparedItem(
                tensor=np.zeros((3, 2, 2), dtype=np.float32), nbytes=48,
                load_s=0.001, preprocess_s=0.001,
                decode_s=0.001, resize_s=0.001, normalize_s=0.0)

        def infer_prepared(self, items, thresholds=None, max_tags=None, stats=None):
            return [tagger_engine.TagResult(tags=[]) for _ in items]

        def infer_prepared_scores(self, items):
            return np.zeros((len(items), 1), dtype=np.float64)

        def _postprocess_scores(self, scores, thresholds=None, max_tags=None):
            return [tagger_engine.TagResult(tags=[]) for _ in scores]

    paths = _paths(tmp_path, 2)
    stats: dict = {}
    items = list(iter_tag_results(
        _RawFallbackTagger(), paths, batch_setting=1, workers_setting=1,
        raw_scores=True, stats=stats))
    assert len(items) == 2 and all(item.status == "success" for item in items)
    measurement = stats["measurement"]
    assert measurement["unmeasured"] is True
    assert measurement["unmeasured_reason"] == "raw_scores_fallback_uninstrumented"
    assert measurement["threshold_checks"]["judged"] is False


def test_tiny_wall_ratio_uses_rounded_values_and_validates():
    state_s = {state: 0.0 for state in measure.COORDINATOR_STATES}
    state_s["wait"] = 0.0002004
    base = measure.CoordinatorClock._measurement_dict(
        state_s, 0.0002004, 0.0, unmeasured=False, reason=None, closed=True)
    assert base["wall_s"] == 0.0002
    assert base["exclusive_ratio"]["wait"] == 1.0
    completed = measure.complete_measurement(
        base, stage_stats={}, workers=1, preprocess_worker_s=0.0)
    payload = _valid_result_payload({"measurement": completed})
    assert measure.validate_result_payload(payload) == []


def test_residual_gap_applies_below_fifty_ms_boundary():
    clock = _clock_with_interval_gap(wall=0.049, active=0.044)
    stats = clock.as_stats()
    assert stats["measurement"]["wall_s"] == 0.049
    assert stats["measurement"]["other_ratio_check_applies"] is False
    assert stats["measurement"]["unmeasured"] is True
    assert stats["measurement"]["unmeasured_reason"] == "residual"


def test_resume_schema_is_validated_before_benchmark_execution(tmp_path, monkeypatch, capsys):
    images = _write_pngs(tmp_path / "imgs", 2)
    bad = tmp_path / "bad_resume.json"
    bad.write_text(json.dumps({"schema": measure.S0_SCHEMA_VERSION}), encoding="utf-8")

    def must_not_run(*args, **kwargs):
        raise AssertionError("run_condition must not run for an invalid resume payload")

    monkeypatch.setattr(bench, "run_condition", must_not_run)
    code = bench.main([
        "run", "--models-root", str(tmp_path), "--model-id", "m",
        "--images", str(tmp_path / "imgs"), "--limit", "2",
        "--provider", "cpu", "--batch", "1", "--workers", "1",
        "--resume", str(bad),
    ])
    captured = capsys.readouterr()
    assert code != 0
    assert "resume payload schema validation failed" in captured.err
    assert len(images) == 2


# --- R6 review regression tests ---------------------------------------------
def _recompute_ratios_and_checks(m: dict) -> None:
    wall = float(m["wall_s"])
    m["exclusive_ratio"] = {
        state: (round(float(m["state_s"][state]) / wall, 6) if wall > 0 else 0.0)
        for state in measure.COORDINATOR_STATES
    }
    residual = float(m.get("residual_s", 0.0))
    m["other_ratio"] = (
        round((float(m["state_s"]["other"]) + residual) / wall, 6) if wall > 0 else 0.0)
    m["threshold_checks"] = measure.evaluate_stage_thresholds(m)


def test_streaming_close_break_and_islice_after_last_item_are_normal_completion(tmp_path):
    from itertools import islice

    from tagger_engine.pipeline import iter_tag_results

    paths = _paths(tmp_path, 3)
    tagger = lambda: _SyntheticTagger(preprocess_delay=0.01, inference_delay=0.01)

    # close() after next() x total without extra next()
    stats: dict = {}
    iterator = iter_tag_results(tagger(), paths, batch_setting=3,
                                workers_setting=1, stats=stats)
    items = [next(iterator) for _ in paths]
    assert all(item.status == "success" for item in items)
    iterator.close()
    m = stats["measurement"]
    assert m["interval_closed"] is True
    assert m["unmeasured"] is False
    assert m["threshold_checks"]["judged"] is True

    # break after the last item (then close)
    stats2: dict = {}
    iterator2 = iter_tag_results(tagger(), paths, batch_setting=3,
                                 workers_setting=1, stats=stats2)
    received = []
    for index, item in enumerate(iterator2):
        received.append(item)
        if index + 1 == len(paths):
            break
    iterator2.close()
    m2 = stats2["measurement"]
    assert len(received) == 3
    assert m2["unmeasured"] is False
    assert m2["threshold_checks"]["judged"] is True

    # islice(it, total) without an extra next()
    stats3: dict = {}
    iterator3 = iter_tag_results(tagger(), paths, batch_setting=3,
                                 workers_setting=1, stats=stats3)
    items3 = list(islice(iterator3, len(paths)))
    iterator3.close()
    m3 = stats3["measurement"]
    assert len(items3) == 3
    assert m3["interval_closed"] is True
    assert m3["unmeasured"] is False
    assert m3["threshold_checks"]["judged"] is True

    # temporary iterator destroyed after islice (implicit GeneratorExit)
    stats4: dict = {}
    items4 = list(islice(iter_tag_results(
        tagger(), paths, batch_setting=3, workers_setting=1, stats=stats4),
        len(paths)))
    m4 = stats4["measurement"]
    assert len(items4) == 3
    assert m4["interval_closed"] is True
    assert m4["unmeasured"] is False
    assert m4["threshold_checks"]["judged"] is True

    # 停止掃引でも close 経路で stream_stopped が保持される。
    stop_stats: dict = {}
    stopped = [False]
    stop_it = iter_tag_results(
        tagger(), paths, batch_setting=1, workers_setting=1,
        stop_checker=lambda: stopped[0], stats=stop_stats)
    first = next(stop_it)
    assert first.status == "success"
    stopped[0] = True
    rest = list(islice(stop_it, len(paths) - 1))
    stop_it.close()
    assert rest and all(item.status == "cancelled" for item in rest)
    stop_m = stop_stats["measurement"]
    assert stop_m["interval_closed"] is True
    assert stop_m["unmeasured"] is True
    assert stop_m["unmeasured_reason"] == "stream_stopped"
    assert stop_m["threshold_checks"]["judged"] is False


def test_schema_checks_measurement_workers_against_applied_condition(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    targets = [
        lambda p: p["measurement"],
        lambda p: p["run"]["contract"]["iterations"][0]["measurement"],
        lambda p: p["representative"]["measurement"],
    ]
    for target in targets:
        bad = copy.deepcopy(valid)
        m = target(bad)
        m["workers"] = 999
        if m.get("wall_s", 0) > 0:
            m["second_indicator"] = round(
                (float(m["preprocess_total_s"]) / 999.0) / float(m["wall_s"]), 6)
        m["threshold_checks"] = measure.evaluate_stage_thresholds(m)
        problems = measure.validate_result_payload(bad)
        assert any("workers does not match" in p and "effective" in p
                   for p in problems)


def test_fifty_ms_boundary_uses_rounded_wall_consistently():
    now = [0.0]
    clock = measure.CoordinatorClock(clock=lambda: now[0])
    clock.start()
    clock.push("other")
    clock.mark_measure_start(now=0.0)
    now[0] = 0.03
    clock.pop()
    clock.push("wait")
    now[0] = 0.0499996
    clock.pop()
    clock.mark_measure_end(now=0.0499996)
    stats = clock.as_stats()
    m = stats["measurement"]
    assert m["wall_s"] == 0.05
    assert m["other_ratio"] > measure.OTHER_MAX_RATIO
    assert m["other_ratio_check_applies"] is True
    assert m["unmeasured"] is True
    assert m["unmeasured_reason"] == "other_ratio"
    completed = measure.complete_measurement(
        m, stage_stats={}, workers=1, preprocess_worker_s=0.0)
    payload = _valid_result_payload({"measurement": completed})
    assert measure.validate_result_payload(payload) == []


def test_stats_reuse_resets_preprocess_wall_and_budget_keys(tmp_path):
    stats: dict = {
        "preprocess_wall_s": 5.0,
        "pixel_budget_oversize_active": True,
        "pixel_budget_bytes": 1234,
        "pixel_budget_reserved_bytes": 10,
    }
    paths = _paths(tmp_path / "normal", 2)
    run_tagging(
        _SyntheticTagger(preprocess_delay=0.01, inference_delay=0.01),
        paths, thresholds={}, max_tags={}, batch_setting=1, workers_setting=1,
        hooks=_hooks(), stats=stats)
    assert stats["preprocess_wall_s"] < 5.0
    assert stats["preprocess_wall_s"] > 0.0
    assert "pixel_budget_oversize_active" not in stats
    assert not any(key.startswith("pixel_budget") for key in stats)

    skip_hooks = PipelineHooks(
        output_path_for=lambda p: Path(str(p) + ".txt"),
        relative_path_for=lambda p: Path(p.name),
        exists_fn=lambda p: True,
        write_fn=lambda ctx, tag_result, account: ("written", None),
        mode="skip",
    )
    skip_paths = _paths(tmp_path / "skip", 2)
    run_tagging(
        _SyntheticTagger(preprocess_delay=0.001, inference_delay=0.001),
        skip_paths, thresholds={}, max_tags={}, batch_setting=1, workers_setting=1,
        hooks=skip_hooks, stats=stats)
    assert stats["preprocess_wall_s"] == 0.0
    assert stats["coordinator_unmeasured_reason"] == "no_submission"


def test_schema_requires_condition_and_interval_metadata(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    bad_model = copy.deepcopy(valid)
    bad_model["condition_model"] = "cpu-b999-w999"
    assert any("condition_model does not match requested_condition" in p
               for p in measure.validate_result_payload(bad_model))

    no_cond = copy.deepcopy(valid)
    del no_cond["run"]["contract"]["condition"]
    assert any("run.contract.condition is required" in p
               for p in measure.validate_result_payload(no_cond))

    for field in ("interval_closed", "other_ratio_check_applies"):
        missing = copy.deepcopy(valid)
        del missing["measurement"][field]
        assert any(field in p for p in measure.validate_result_payload(missing))

    open_unmeasured = copy.deepcopy(valid)
    open_unmeasured["measurement"]["interval_closed"] = False
    open_unmeasured["measurement"]["unmeasured"] = False
    open_unmeasured["measurement"]["unmeasured_reason"] = None
    open_unmeasured["measurement"]["threshold_checks"] = measure.evaluate_stage_thresholds(
        open_unmeasured["measurement"])
    assert any("interval_closed=false requires unmeasured=true" in p
               for p in measure.validate_result_payload(open_unmeasured))


def test_schema_stage_tolerances_are_tight_and_applied_when_unmeasured(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    stage_pre = copy.deepcopy(valid)
    stage = stage_pre["measurement"]["stage_breakdown"]
    stage["resize_s"] += 0.003
    stage["ratio_to_wall"]["resize_s"] = round(
        stage["resize_s"] / stage_pre["measurement"]["wall_s"], 6)
    assert any("preprocess_worker_s != resize_s + normalize_s" in p
               for p in measure.validate_result_payload(stage_pre))

    state_stage = copy.deepcopy(valid)
    m = state_stage["measurement"]
    m["state_s"]["inference"] += 0.003
    m["state_s"]["other"] = max(0.0, m["state_s"]["other"] - 0.003)
    _recompute_ratios_and_checks(m)
    assert any("state_s.inference does not match" in p
               for p in measure.validate_result_payload(state_stage))

    unmeasured_mismatch = copy.deepcopy(valid)
    um = unmeasured_mismatch["measurement"]
    um["unmeasured"] = True
    um["unmeasured_reason"] = "residual"
    um["state_s"]["inference"] += 0.003
    um["state_s"]["other"] = max(0.0, um["state_s"]["other"] - 0.003)
    _recompute_ratios_and_checks(um)
    assert any("state_s.inference does not match" in p
               for p in measure.validate_result_payload(unmeasured_mismatch))


def test_raw_wall_validation_and_representative_selection_use_interval_wall():
    walls = [1.0, 2.0, 3.0, 100.0]
    payload = _payload_from_measurements(walls, 1)
    # raw wall の並びを変えても代表選択は区間 wall に従う。
    # raw=[3,2,4,100] なら raw 基準では index 0 が近いが、区間 wall では index 1。
    for index, raw in enumerate([3.0, 2.0, 4.0, 100.0]):
        payload["run"]["contract"]["iterations"][index]["raw_wall_s"] = raw
    assert measure.validate_result_payload(payload) == []

    bad_rep = copy.deepcopy(payload)
    bad_rep["representative"] = {
        "index": 0, "wall_s": 1.0,
        "definition": measure.REPRESENTATIVE_DEFINITION,
        "measurement": bad_rep["run"]["contract"]["iterations"][0]["measurement"],
    }
    assert any("representative.index does not match representative rule" in p
               for p in measure.validate_result_payload(bad_rep))

    bad_raw = copy.deepcopy(payload)
    bad_raw["run"]["contract"]["iterations"][0]["raw_wall_s"] = 0.5
    assert any("raw_wall_s is smaller than interval wall_s" in p
               for p in measure.validate_result_payload(bad_raw))

    slightly_smaller = copy.deepcopy(payload)
    slightly_smaller["run"]["contract"]["iterations"][3]["raw_wall_s"] = 99.0
    assert any("raw_wall_s is smaller than interval wall_s" in p
               for p in measure.validate_result_payload(slightly_smaller))

    huge_raw = copy.deepcopy(payload)
    huge_raw["run"]["contract"]["iterations"][1]["raw_wall_s"] = 99999.0
    assert any("raw_wall_s exceeds full-run coordinator_total_s + max(2s, 50%)" in p
               for p in measure.validate_result_payload(huge_raw))

    missing_raw = copy.deepcopy(payload)
    del missing_raw["run"]["contract"]["iterations"][0]["raw_wall_s"]
    assert any("raw_wall_s" in p
               for p in measure.validate_result_payload(missing_raw))


def test_stop_with_all_remaining_ready_success_is_normal_completion(tmp_path, monkeypatch):
    from tagger_engine import pipeline as pipeline_mod
    from tagger_engine.pipeline import iter_tag_results

    def collect_after_all_workers(self):
        with self.clock.state("wait"):
            time.sleep(0.05)
            self._collect_done()

    monkeypatch.setattr(
        pipeline_mod._TaggingPipeline, "_wait_some_checked", collect_after_all_workers)
    paths = _paths(tmp_path, 3)
    stats: dict = {}
    stopped = [False]
    iterator = iter_tag_results(
        _SyntheticTagger(preprocess_delay=0.01, inference_delay=0.01),
        paths, batch_setting=3, workers_setting=3,
        stop_checker=lambda: stopped[0], stats=stats)
    first = next(iterator)
    assert first.status == "success"
    stopped[0] = True
    rest = list(iterator)
    assert all(item.status == "success" for item in rest)
    m = stats["measurement"]
    assert m["unmeasured"] is False
    assert m["unmeasured_reason"] is None
    assert m["threshold_checks"]["judged"] is True


def test_pre_submission_stop_and_error_keep_no_submission_reason(tmp_path):
    from tagger_engine.pipeline import iter_tag_results

    paths = _paths(tmp_path / "stop", 2)
    stats: dict = {}
    items = list(iter_tag_results(
        _SyntheticTagger(preprocess_delay=0.001, inference_delay=0.001),
        paths, batch_setting=1, workers_setting=1,
        stop_checker=lambda: True, stats=stats))
    assert items and all(item.status == "cancelled" for item in items)
    assert stats["measurement"]["unmeasured"] is True
    assert stats["measurement"]["unmeasured_reason"] == "no_submission"
    assert stats["coordinator_unmeasured_reason"] == "no_submission"

    class _UnsupportedTagger(_SyntheticTagger):
        def __init__(self):
            super().__init__(preprocess_delay=0.001, inference_delay=0.001)
            self.unsupported_reason = "unsupported model"

    error_stats: dict = {}
    error_paths = _paths(tmp_path / "error", 2)
    err_items = list(iter_tag_results(
        _UnsupportedTagger(), error_paths, batch_setting=1,
        workers_setting=1, stats=error_stats))
    assert err_items and all(item.status == "error" for item in err_items)
    assert error_stats["measurement"]["unmeasured"] is True
    assert error_stats["measurement"]["unmeasured_reason"] == "no_submission"
    assert error_stats["coordinator_unmeasured_reason"] == "no_submission"


# --- R7 review regression tests ---------------------------------------------
def _update_all_measurements(payload: dict, *, workers: int | None = None) -> None:
    blocks = [
        payload["measurement"],
        payload["run"]["contract"]["iterations"][0]["measurement"],
        payload["representative"]["measurement"],
    ]
    for m in blocks:
        if workers is not None:
            m["workers"] = workers
        if m.get("wall_s", 0) > 0 and isinstance(m.get("preprocess_total_s"), (int, float)):
            m["second_indicator"] = round(
                (float(m["preprocess_total_s"]) / max(1, int(m["workers"])))
                / float(m["wall_s"]), 6)
        m["threshold_checks"] = measure.evaluate_stage_thresholds(m)


def test_schema_accepts_effective_workers_below_applied_cap(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    payload = copy.deepcopy(valid)
    payload["condition_model"] = "cpu-b1-w32"
    payload["requested_condition"] = {"batch": 1, "workers": 32}
    payload["applied_condition"] = {"batch": 1, "workers": 32}
    payload["condition_clamped"] = False
    payload["applied_condition_model"] = "cpu-b1-w32"
    payload["effective"]["workers"] = 16
    payload["run"]["contract"]["condition"] = {
        "provider": "cpu",
        "requested_batch": 1, "requested_workers": 32,
        "batch": 1, "workers": 32, "clamped": False,
    }
    payload["run"]["contract"]["iterations"][0]["effective_workers"] = 16
    _update_all_measurements(payload, workers=16)
    assert measure.validate_result_payload(payload) == []

    too_high = copy.deepcopy(payload)
    too_high["effective"]["workers"] = 17
    too_high["run"]["contract"]["iterations"][0]["effective_workers"] = 17
    _update_all_measurements(too_high, workers=17)
    problems = measure.validate_result_payload(too_high)
    assert any("exceeds min(applied_condition.workers, 16)" in p for p in problems)

    forged = copy.deepcopy(valid)
    forged["measurement"]["workers"] = 999
    _recompute_ratios_and_checks(forged["measurement"])
    assert any("measurement.workers does not match effective.workers" in p
               for p in measure.validate_result_payload(forged))


def test_stop_sweep_pending_reason_preserved_when_closed_before_cancel(tmp_path, monkeypatch):
    from tagger_engine import pipeline as pipeline_mod
    from tagger_engine.pipeline import iter_tag_results

    def collect_after_all_workers(self):
        with self.clock.state("wait"):
            time.sleep(0.05)
            self._collect_done()

    monkeypatch.setattr(
        pipeline_mod._TaggingPipeline, "_wait_some_checked", collect_after_all_workers)
    paths = _paths(tmp_path, 3)
    stats: dict = {}
    stopped = [False]
    iterator = iter_tag_results(
        _SyntheticTagger(preprocess_delay=0.01, inference_delay=0.01),
        paths, batch_setting=2, workers_setting=2,
        stop_checker=lambda: stopped[0], stats=stats)
    first = next(iterator)
    assert first.status == "success"
    stopped[0] = True
    second = next(iterator)
    assert second.status == "success"
    iterator.close()
    m = stats["measurement"]
    assert m["unmeasured"] is True
    assert m["unmeasured_reason"] == "stream_stopped"
    assert m["unmeasured_reason"] != "teardown_before_last_result"
    assert m["threshold_checks"]["judged"] is False
    # cancelled は 1 件も生成されておらず、未配送 1 件が dropped として残る。
    assert stats["stream_yielded"] == 2
    assert stats["stream_cancelled"] == 0
    assert stats["stream_dropped"] == 1


def test_stage_counts_are_required_consistent_and_bounded(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    inflated = copy.deepcopy(valid)
    stage = inflated["measurement"]["stage_breakdown"]
    stage["counts"]["resize_n"] = 100000
    stage["resize_s"] += 0.5
    stage["ratio_to_wall"]["resize_s"] = round(
        stage["resize_s"] / inflated["measurement"]["wall_s"], 6)
    problems = measure.validate_result_payload(inflated)
    assert any("decode/resize/normalize must match" in p for p in problems)
    assert any("exceeds fixture count" in p for p in problems)

    all_inflated = copy.deepcopy(valid)
    stage2 = all_inflated["measurement"]["stage_breakdown"]
    for key in list(stage2["counts"]):
        stage2["counts"][key] = 100000
    assert any("exceeds fixture count" in p
               for p in measure.validate_result_payload(all_inflated))

    missing = copy.deepcopy(valid)
    del missing["measurement"]["stage_breakdown"]["counts"]
    assert any("counts is required" in p
               for p in measure.validate_result_payload(missing))

    mismatched_counts = copy.deepcopy(valid)
    mismatched_counts["measurement"]["stage_breakdown"]["counts"]["decode_n"] += 1
    assert any("decode/resize/normalize must match" in p
               for p in measure.validate_result_payload(mismatched_counts))

    old_schema = copy.deepcopy(valid)
    old_schema["schema"] = measure.S0_SCHEMA_VERSION - 1
    del old_schema["measurement"]["stage_breakdown"]["counts"]
    old_problems = measure.validate_result_payload(old_schema)
    assert any("schema" in p for p in old_problems)
    assert any("counts is required" in p for p in old_problems)


def test_schema_rejects_null_flag_provider_mismatch_and_bad_reasons(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    null_flag = copy.deepcopy(valid)
    null_flag["measurement"]["other_ratio_check_applies"] = None
    assert any("other_ratio_check_applies must be a boolean" in p
               for p in measure.validate_result_payload(null_flag))

    bad_provider = copy.deepcopy(valid)
    bad_provider["condition_model"] = "cuda-b1-w1"
    bad_provider["applied_condition_model"] = "cuda-b1-w1"
    problems = measure.validate_result_payload(bad_provider)
    assert any("condition_model provider differs" in p for p in problems)
    assert any("applied_condition_model provider differs" in p for p in problems)

    null_reason = copy.deepcopy(valid)
    null_reason["measurement"]["interval_closed"] = False
    null_reason["measurement"]["unmeasured"] = True
    null_reason["measurement"]["unmeasured_reason"] = None
    null_reason["measurement"]["threshold_checks"] = measure.evaluate_stage_thresholds(
        null_reason["measurement"])
    assert any("must be a non-empty string" in p
               for p in measure.validate_result_payload(null_reason))

    bogus_reason = copy.deepcopy(valid)
    bogus_reason["measurement"]["interval_closed"] = False
    bogus_reason["measurement"]["unmeasured"] = True
    bogus_reason["measurement"]["unmeasured_reason"] = "bogus_reason"
    bogus_reason["measurement"]["threshold_checks"] = measure.evaluate_stage_thresholds(
        bogus_reason["measurement"])
    assert any("is not an allowed reason" in p
               for p in measure.validate_result_payload(bogus_reason))


def test_other_ratio_boundary_uses_rounded_ratio_consistently():
    now = [0.0]
    clock = measure.CoordinatorClock(clock=lambda: now[0])
    clock.start()
    clock.push("other")
    clock.mark_measure_start(now=0.0)
    now[0] = 0.500004
    clock.pop()
    clock.push("wait")
    now[0] = 10.0
    clock.pop()
    clock.mark_measure_end(now=10.0)
    stats = clock.as_stats()
    m = stats["measurement"]
    assert m["wall_s"] == 10.0
    assert m["other_ratio"] == 0.05
    assert m["other_ratio_check_applies"] is True
    assert m["unmeasured"] is False
    assert m["unmeasured_reason"] is None
    completed = measure.complete_measurement(
        m, stage_stats={}, workers=1, preprocess_worker_s=0.0)
    payload = _valid_result_payload({"measurement": completed})
    assert measure.validate_result_payload(payload) == []


def test_valid_payload_measurements_are_independent_objects(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    top_m = valid["measurement"]
    iter_m = valid["run"]["contract"]["iterations"][0]["measurement"]
    rep_m = valid["representative"]["measurement"]
    assert top_m is not iter_m and top_m is not rep_m and iter_m is not rep_m
    assert top_m == iter_m == rep_m
    valid["measurement"]["workers"] = 999
    assert valid["run"]["contract"]["iterations"][0]["measurement"]["workers"] != 999
    assert valid["representative"]["measurement"]["workers"] != 999


def test_stats_reuse_resets_serial_and_unstarted_paths(tmp_path):
    from tagger_engine.pipeline import iter_tag_results

    class _SerialTagger:
        unsupported_reason = None

        def infer_batch(self, images, thresholds=None, max_tags=None):
            return [tagger_engine.TagResult(tags=[]) for _ in images]

    stale_keys = (
        "write_s", "eligibility_s", "budget_wait_s", "stopped_at",
        "decode_avg_s", "decode_max_s", "resize_avg_s", "normalize_max_s",
        "stack_avg_s", "session_run_max_s", "activate_avg_s", "select_max_s",
        "preprocess_s", "preprocess_worker_s", "preprocess_total_s",
        "infer_failed_calls", "inference_errors", "infer_failed_by_stage",
        "head_blocked_s", "full_accounting", "coordinator_full",
        "queue_depth_max", "load_s", "inference_s", "postprocess_s",
    )

    def stale_stats() -> dict:
        return {
            "preprocess_wall_s": 5.0,
            "pixel_budget_bytes": 1234,
            "pixel_budget_oversize_active": True,
            "measurement": {"wall_s": 99.0},
            "coordinator_unmeasured_reason": "old",
            "effective_batch": 9,
            "effective_workers": 9,
            "final_cap": 9,
            "stream": True,
            "stream_yielded": 7,
            "stream_dropped": 7,
            "stream_custom": 1,
            "failed_items": 5,
            "halved": True,
            "onnx_threads_setting": 2,
            "onnx_threads_session": 1,
            "decode_n": 5,
            "infer_calls": 9,
            "batch_hist": {"ok": {"64": 3}, "failed": {}},
            "shape_hist": {"real": {"64x3x8x8": 3}, "padded": {}},
            "stack_n": 4,
            "write_s": 99.0,
            "eligibility_s": 99.0,
            "budget_wait_s": 99.0,
            "stopped_at": 1,
            "decode_avg_s": 99.0,
            "decode_max_s": 99.0,
            "resize_avg_s": 99.0,
            "normalize_max_s": 99.0,
            "stack_avg_s": 99.0,
            "session_run_max_s": 99.0,
            "activate_avg_s": 99.0,
            "select_max_s": 99.0,
            "preprocess_s": 99.0,
            "preprocess_worker_s": 99.0,
            "preprocess_total_s": 99.0,
            "infer_failed_calls": 9,
            "inference_errors": 9,
            "infer_failed_by_stage": {"session_run": 9},
            "head_blocked_s": 99.0,
            "full_accounting": {"wall_s": 99.0},
            "coordinator_full": {"wall_s": 99.0},
            "queue_depth_max": 99,
            "load_s": 99.0,
            "inference_s": 99.0,
            "postprocess_s": 99.0,
            123: "non-string-key",
        }

    def assert_stale_removed(target: dict) -> None:
        for stale_key in stale_keys:
            assert stale_key not in target, stale_key

    paths = _write_pngs(tmp_path / "serial", 2)
    stats = stale_stats()
    result = run_tagging(
        _SerialTagger(), paths, thresholds={}, max_tags={}, hooks=_hooks(),
        stats=stats)
    assert result.written == 2
    assert stats["preprocess_wall_s"] == 0.0
    assert "measurement" not in stats
    assert not any(isinstance(k, str) and k.startswith("pixel_budget") for k in stats)
    assert stats["effective_batch"] == 1
    assert stats["effective_workers"] == 1
    assert stats["final_cap"] == 1
    assert stats["failed_items"] == 0
    assert not any(isinstance(k, str) and (k == "stream" or k.startswith("stream_"))
                   for k in stats)
    for removed_key in ("halved", "onnx_threads_setting", "onnx_threads_session",
                        "decode_n", "infer_calls", "batch_hist", "shape_hist", "stack_n"):
        assert removed_key not in stats, removed_key
    assert stats["fixed_batch_dim"] is None
    assert_stale_removed(stats)
    assert stats[123] == "non-string-key"

    stream_stats = stale_stats()
    items = list(iter_tag_results(_SerialTagger(), paths, stats=stream_stats))
    assert len(items) == 2 and all(item.status == "success" for item in items)
    assert stream_stats["preprocess_wall_s"] == 0.0
    assert "measurement" not in stream_stats
    assert not any(isinstance(k, str) and k.startswith("pixel_budget")
                   for k in stream_stats)
    assert stream_stats["effective_batch"] == 1
    assert stream_stats["effective_workers"] == 1
    assert stream_stats["final_cap"] == 1
    assert stream_stats["failed_items"] == 0
    assert "stream_custom" not in stream_stats
    assert_stale_removed(stream_stats)
    assert stream_stats[123] == "non-string-key"

    collect_stats = stale_stats()
    collected = tagger_engine.collect_tag_results(
        _SerialTagger(), paths, thresholds={}, max_tags={}, stats=collect_stats)
    assert collected.written == 2
    assert collect_stats["effective_batch"] == 1
    assert collect_stats["effective_workers"] == 1
    assert collect_stats["final_cap"] == 1
    assert collect_stats["failed_items"] == 0
    assert not any(isinstance(k, str) and (k == "stream" or k.startswith("stream_"))
                   for k in collect_stats)
    assert "measurement" not in collect_stats
    assert_stale_removed(collect_stats)

    unstarted = stale_stats()
    iterator = iter_tag_results(
        _SyntheticTagger(preprocess_delay=0.001, inference_delay=0.001),
        paths, batch_setting=1, stats=unstarted)
    iterator.close()
    assert unstarted["preprocess_wall_s"] == 0.0
    assert "measurement" not in unstarted
    assert not any(isinstance(k, str) and k.startswith("pixel_budget")
                   for k in unstarted)
    assert_stale_removed(unstarted)
    assert unstarted[123] == "non-string-key"

    bad_input = stale_stats()
    try:
        list(iter_tag_results(
            _SyntheticTagger(preprocess_delay=0.001, inference_delay=0.001),
            "not-a-sequence", stats=bad_input))
    except TypeError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected TypeError")
    assert bad_input["preprocess_wall_s"] == 0.0
    assert "measurement" not in bad_input
    assert not any(isinstance(k, str) and k.startswith("pixel_budget")
                   for k in bad_input)
    assert_stale_removed(bad_input)
    assert bad_input[123] == "non-string-key"


def test_pipeline_submitted_without_collect_and_nonstring_keys(tmp_path):
    paths = _write_pngs(tmp_path / "normal", 2)
    stats: dict = {
        123: "keep",
        "preprocess_wall_s": 5.0,
        "pixel_budget_oversize_active": True,
        "pixel_budget_bytes": 999,
    }
    run_tagging(
        _SyntheticTagger(preprocess_delay=0.01, inference_delay=0.01),
        paths, thresholds={}, max_tags={}, batch_setting=1, workers_setting=1,
        hooks=_hooks(), stats=stats)
    assert stats[123] == "keep"
    assert stats["preprocess_wall_s"] > 0.0
    assert "pixel_budget_oversize_active" not in stats

    class _ExplodingTagger(_SyntheticTagger):
        def prepare_one(self, image_path):
            raise RuntimeError("worker exploded")

    fatal_stats: dict = {123: "keep", "pixel_budget_oversize_active": True}
    try:
        run_tagging(
            _ExplodingTagger(preprocess_delay=0.001, inference_delay=0.001),
            paths, thresholds={}, max_tags={}, batch_setting=1, workers_setting=1,
            hooks=_hooks(), stats=fatal_stats)
    except RuntimeError as error:
        assert "worker exploded" in str(error)
    else:  # pragma: no cover
        raise AssertionError("expected RuntimeError")
    assert fatal_stats[123] == "keep"
    assert fatal_stats["preprocess_wall_s"] > 0.0
    assert "pixel_budget_oversize_active" not in fatal_stats


def test_measure_stats_budget_oversize_active_is_always_explicit() -> None:
    from tagger_engine.pipeline import measure_stats

    class _FakeBudget:
        reserved_bytes = 0

        def __init__(self, active: bool) -> None:
            self.oversize_active = active

        def as_stats(self):
            return {
                "pixel_budget_bytes": 10,
                "pixel_budget_reserved_bytes": 0,
                "pixel_budget_acquired": 0,
                "pixel_budget_oversize": 1 if self.oversize_active else 0,
                "pixel_budget_released": 0,
                "pixel_budget_leaked_bytes": 0,
            }

    clock = measure.CoordinatorClock()
    stats_off = measure_stats(clock, _FakeBudget(False), 0)
    assert stats_off["pixel_budget_oversize_active"] is False
    stats_on = measure_stats(clock, _FakeBudget(True), 0)
    assert stats_on["pixel_budget_oversize_active"] is True


# --- R8 review regression tests ---------------------------------------------
def _measurement_locations(payload: dict):
    return [
        ("measurement", lambda p: p["measurement"]),
        ("iterations[0].measurement",
         lambda p: p["run"]["contract"]["iterations"][0]["measurement"]),
        ("representative.measurement",
         lambda p: p["representative"]["measurement"]),
    ]


def test_fixture_count_is_required_and_cannot_inflate_counts(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    missing_count = copy.deepcopy(valid)
    del missing_count["fixture"]["count"]
    assert any("fixture.count" in p
               for p in measure.validate_result_payload(missing_count))

    not_object = copy.deepcopy(valid)
    not_object["fixture"] = []
    assert any("fixture must be an object" in p
               for p in measure.validate_result_payload(not_object))

    for bad_count in (-1, True, "3"):
        payload = copy.deepcopy(valid)
        payload["fixture"]["count"] = bad_count
        assert any("fixture.count" in p
                   for p in measure.validate_result_payload(payload))

    inflated = copy.deepcopy(valid)
    inflated["fixture"]["count"] = 100000
    assert any("files count does not match fixture.count" in p
               for p in measure.validate_result_payload(inflated))

    # counts と files を同時に水増ししても、batch_hist との件数恒等式で拒否される。
    inflated_all = copy.deepcopy(valid)
    inflated_all["fixture"]["count"] = 100000
    for m in (
        inflated_all["measurement"],
        inflated_all["run"]["contract"]["iterations"][0]["measurement"],
        inflated_all["representative"]["measurement"],
    ):
        for key in list(m["stage_breakdown"]["counts"]):
            m["stage_breakdown"]["counts"][key] = 100000
    inflated_files = {
        f"img_{i}.png": {"tags": [], "scores": {}, "status": "written"}
        for i in range(100000)
    }
    inflated_all["run"]["contract"]["iterations"][0]["files"] = inflated_files
    problems = measure.validate_result_payload(inflated_all)
    assert any("stack_n does not match batch_distribution total" in p for p in problems)


def test_stats_reuse_resets_unsupported_and_entry_error_paths(tmp_path):
    from types import SimpleNamespace

    stale_extra_keys = (
        "write_s", "eligibility_s", "budget_wait_s", "stopped_at",
        "decode_avg_s", "decode_max_s", "resize_avg_s", "normalize_max_s",
        "stack_avg_s", "session_run_max_s", "activate_avg_s", "select_max_s",
        "preprocess_s", "preprocess_worker_s", "preprocess_total_s",
        "infer_failed_calls", "inference_errors", "infer_failed_by_stage",
        "head_blocked_s", "full_accounting", "coordinator_full",
        "queue_depth_max", "load_s", "inference_s", "postprocess_s",
    )

    def stale_stats() -> dict:
        extra: dict[str, object] = {key: 99.0 for key in stale_extra_keys}
        extra["stopped_at"] = 1
        extra["infer_failed_by_stage"] = {"session_run": 9}
        extra["full_accounting"] = {"wall_s": 99.0}
        extra["coordinator_full"] = {"wall_s": 99.0}
        extra["queue_depth_max"] = 99
        return {
            "preprocess_wall_s": 5.0,
            "pixel_budget_bytes": 10,
            "measurement": {"wall_s": 99.0},
            "effective_batch": 9,
            "effective_workers": 9,
            "final_cap": 9,
            "stream": True,
            "stream_yielded": 7,
            "stream_custom": 1,
            "failed_items": 5,
            **extra,
            123: "keep",
        }

    class _UnsupportedTagger(_SyntheticTagger):
        def __init__(self):
            super().__init__(preprocess_delay=0.001, inference_delay=0.001)
            self.unsupported_reason = "unsupported model"

    paths = _write_pngs(tmp_path / "imgs", 2)
    stats = stale_stats()
    result = run_tagging(
        _UnsupportedTagger(), paths, thresholds={}, max_tags={},
        batch_setting=1, workers_setting=1, hooks=_hooks(), stats=stats)
    assert result.errors == 2
    assert stats["effective_batch"] == 1
    assert stats["effective_workers"] == 1
    assert stats["final_cap"] == 0
    assert stats["failed_items"] == 2
    assert not any(isinstance(k, str) and (k == "stream" or k.startswith("stream_"))
                   for k in stats)
    assert "measurement" in stats
    for stale_key in stale_extra_keys:
        if stale_key == "stopped_at":
            assert stats.get(stale_key) != 1, stale_key
        elif stale_key in ("full_accounting", "coordinator_full"):
            assert stats.get(stale_key) != {"wall_s": 99.0}, stale_key
        else:
            assert stats.get(stale_key) != 99.0, stale_key
    assert stats[123] == "keep"

    broken = SimpleNamespace(prepare_one=lambda image_path: PreparedItem())
    entry_calls = [
        lambda s: run_tagging(
            broken, paths, thresholds={}, max_tags={}, hooks=_hooks(), stats=s),
        lambda s: tagger_engine.collect_tag_results(
            broken, paths, thresholds={}, max_tags={}, stats=s),
    ]
    for call in entry_calls:
        error_stats = stale_stats()
        try:
            call(error_stats)
        except TypeError:
            pass
        else:  # pragma: no cover
            raise AssertionError("expected TypeError")
        assert error_stats["preprocess_wall_s"] == 0.0
        assert error_stats["effective_batch"] == 0
        assert error_stats["effective_workers"] == 0
        assert error_stats["final_cap"] == 0
        assert error_stats["failed_items"] == 0
        assert "measurement" not in error_stats
        assert not any(isinstance(k, str) and (k == "stream" or k.startswith("stream_"))
                       for k in error_stats)
        assert not any(isinstance(k, str) and k.startswith("pixel_budget")
                       for k in error_stats)
        for stale_key in stale_extra_keys:
            assert stale_key not in error_stats, stale_key
        assert error_stats[123] == "keep"


def test_raw_wall_upper_bound_allows_slow_teardown_via_full_run_wall():
    payload = _payload_from_measurements([1.0], 0)
    assert measure.validate_result_payload(payload) == []
    payload["run"]["contract"]["iterations"][0]["raw_wall_s"] = 5.0
    entry = payload["run"]["contract"]["stats_per_iteration"][0]
    entry["coordinator_total_s"] = 4.9
    for state in measure.COORDINATOR_STATES:
        entry[measure.stats_totals_key(state)] = 4.9 if state == "wait" else 0.0
    assert measure.validate_result_payload(payload) == []

    smaller_than_full = copy.deepcopy(payload)
    smaller_than_full["run"]["contract"]["iterations"][0]["raw_wall_s"] = 4.0
    assert any("raw_wall_s is smaller than full-run coordinator_total_s" in p
               for p in measure.validate_result_payload(smaller_than_full))


def test_counts_relations_match_batch_distribution(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    cases = [
        ("stack_n", 2, "stack_n does not match failed_attempts.infer_calls"),
        ("session_run_n", 2, "session_run_n does not match stack_n minus stack failures"),
        ("activate_n", 2, "activate_n does not match attempts before activate"),
        ("select_n", 2, "select_n does not match activate_n minus activate failures"),
    ]
    for key, value, message in cases:
        payload = copy.deepcopy(valid)
        payload["measurement"]["stage_breakdown"]["counts"][key] = value
        assert any(message in p for p in measure.validate_result_payload(payload))

    low_decode = copy.deepcopy(valid)
    counts = low_decode["measurement"]["stage_breakdown"]["counts"]
    counts["decode_n"] = 2
    assert any("decode/resize/normalize must match" in p
               for p in measure.validate_result_payload(low_decode))


def test_schema_checks_reason_preconditions_and_effective_block(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    closed_incomplete = copy.deepcopy(valid)
    m = closed_incomplete["measurement"]
    m["interval_closed"] = True
    m["unmeasured"] = True
    m["unmeasured_reason"] = "interval_incomplete"
    m["threshold_checks"] = measure.evaluate_stage_thresholds(m)
    assert any("interval_incomplete requires interval_closed=false" in p
               for p in measure.validate_result_payload(closed_incomplete))

    other_residual = copy.deepcopy(valid)
    m2 = other_residual["measurement"]
    m2["unmeasured"] = True
    m2["unmeasured_reason"] = "residual"
    m2["other_ratio"] = 0.2
    m2["threshold_checks"] = measure.evaluate_stage_thresholds(m2)
    assert any("reason residual requires interval sum mismatch" in p
               for p in measure.validate_result_payload(other_residual))

    bad_batch = copy.deepcopy(valid)
    bad_batch["effective"]["batch"] = 999
    assert any("effective.batch exceeds min(applied_condition.batch, 64)" in p
               for p in measure.validate_result_payload(bad_batch))

    bad_provider = copy.deepcopy(valid)
    bad_provider["effective"]["provider"] = "CUDAExecutionProvider"
    problems = measure.validate_result_payload(bad_provider)
    assert any("effective.cell does not match effective.provider" in p for p in problems)
    assert any("effective.provider does not match run.effective_provider" in p for p in problems)
    assert any("effective.provider does not match environment.effective_provider"
               in p for p in problems)

    bad_cell = copy.deepcopy(valid)
    bad_cell["effective"]["cell"] = "cuda"
    problems = measure.validate_result_payload(bad_cell)
    assert any("effective.cell does not match effective.provider" in p for p in problems)
    assert any("effective.cell does not match run.contract.cell" in p for p in problems)

    # fixed/lower effective batch（applied 以下）は正当。
    capped_batch = copy.deepcopy(valid)
    capped_batch["condition_model"] = "cpu-b8-w1"
    capped_batch["requested_condition"] = {"batch": 8, "workers": 1}
    capped_batch["applied_condition"] = {"batch": 8, "workers": 1}
    capped_batch["applied_condition_model"] = "cpu-b8-w1"
    capped_batch["effective"]["batch"] = 1
    capped_batch["run"]["contract"]["condition"] = {
        "provider": "cpu",
        "requested_batch": 8, "requested_workers": 1,
        "batch": 8, "workers": 1, "clamped": False,
    }
    capped_batch["run"]["contract"]["iterations"][0]["effective_batch"] = 1
    assert measure.validate_result_payload(capped_batch) == []


def test_schema_validates_counts_flags_and_reasons_at_each_measurement_position(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    for prefix, get_m in _measurement_locations(valid):
        missing_counts = copy.deepcopy(valid)
        del get_m(missing_counts)["stage_breakdown"]["counts"]
        assert any(f"{prefix}.stage_breakdown.counts is required" in p
                   for p in measure.validate_result_payload(missing_counts))

        null_flag = copy.deepcopy(valid)
        get_m(null_flag)["other_ratio_check_applies"] = None
        assert any(f"{prefix}.other_ratio_check_applies must be a boolean" in p
                   for p in measure.validate_result_payload(null_flag))

        bad_reason = copy.deepcopy(valid)
        m = get_m(bad_reason)
        m["unmeasured"] = True
        m["unmeasured_reason"] = "bogus_reason"
        m["threshold_checks"] = measure.evaluate_stage_thresholds(m)
        assert any(f"{prefix}.unmeasured_reason" in p and "is not an allowed reason" in p
                   for p in measure.validate_result_payload(bad_reason))

        open_interval = copy.deepcopy(valid)
        m = get_m(open_interval)
        m["interval_closed"] = True
        m["unmeasured"] = True
        m["unmeasured_reason"] = "interval_incomplete"
        m["threshold_checks"] = measure.evaluate_stage_thresholds(m)
        assert any(f"{prefix}.unmeasured_reason interval_incomplete" in p
                   for p in measure.validate_result_payload(open_interval))

        bad_stage = copy.deepcopy(valid)
        sm = get_m(bad_stage)
        sm["stage_breakdown"]["inference_s"] += 0.003
        assert any(f"{prefix}.state_s.inference does not match" in p
                   for p in measure.validate_result_payload(bad_stage))


def test_counts_attempt_stages_allow_split_retry_above_fixture_count():
    cases = [
        ({"session_run": 1}, 3, 2, 2),
        ({"validate": 1}, 3, 2, 2),
        ({"activate": 1}, 3, 3, 2),
        ({"select": 1}, 3, 3, 3),
        ({"stack": 1}, 2, 2, 2),
    ]
    for failed_by_stage, session_n, activate_n, select_n in cases:
        payload = _payload_from_measurements([1.0], 0)
        # fixture 2 枚、batch 2 の初回失敗 + 1 枚ずつ分割再試行 2 回成功。
        payload["fixture"]["count"] = 2
        payload["condition_model"] = "cpu-b2-w1"
        payload["requested_condition"] = {"batch": 2, "workers": 1}
        payload["applied_condition"] = {"batch": 2, "workers": 1}
        payload["applied_condition_model"] = "cpu-b2-w1"
        payload["effective"]["batch"] = 2
        payload["run"]["contract"]["condition"] = {
            "provider": "cpu",
            "requested_batch": 2, "requested_workers": 1,
            "batch": 2, "workers": 1, "clamped": False,
        }
        iteration = payload["run"]["contract"]["iterations"][0]
        iteration["effective_batch"] = 2
        iteration["files"] = {
            "img_0.png": {"tags": [], "scores": {}, "status": "written"},
            "img_1.png": {"tags": [], "scores": {}, "status": "written"},
        }
        for m in (
            payload["measurement"],
            iteration["measurement"],
            payload["representative"]["measurement"],
        ):
            m["stage_breakdown"]["counts"] = {
                "decode_n": 2, "resize_n": 2, "normalize_n": 2,
                "stack_n": 3, "session_run_n": session_n,
                "activate_n": activate_n, "select_n": select_n,
            }
            m["failed_attempts"] = {
                "infer_calls": 3, "infer_failed_calls": 1,
                "inference_errors": 0, "failed_items": 0,
                "by_stage": dict(failed_by_stage),
            }
            m["batch_distribution"] = {
                "ok": {"1": 2}, "failed": {"2": 1},
            }
            m["batch_hist"] = m["batch_distribution"]
        assert measure.validate_result_payload(payload) == [], (failed_by_stage, activate_n, select_n)


# --- R8 supplementary follow-up regression tests ----------------------------
def test_iteration_effective_values_may_differ_and_top_uses_representative(
        tmp_path, monkeypatch):
    images = _write_pngs(tmp_path / "imgs", 4)
    tagger = SimpleNamespace(
        session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]),
        effective_provider="CPUExecutionProvider", model_path=Path("model.onnx"))

    def fake_build(*args, **kwargs):
        return SimpleNamespace(kind="ok", tagger=tagger, model_path=Path("model.onnx"))

    calls = {"count": 0}

    def fake_collect(tagger_obj, imgs, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            time.sleep(0.02)
            effective_batch, effective_workers = 1, 4
        else:
            effective_batch, effective_workers = 1, 1
        results = [tagger_engine.TagResult(tags=[]) for _ in imgs]
        statuses = [tagger_engine.ItemStatus(index=i, path=Path(p), status="written")
                    for i, p in enumerate(imgs)]
        return SimpleNamespace(
            results=results, statuses=statuses, written=len(imgs), errors=0,
            effective_batch=effective_batch, effective_workers=effective_workers)

    monkeypatch.setattr(bench.tagger_engine, "build_tagger", fake_build)
    monkeypatch.setattr(bench.tagger_engine, "collect_tag_results", fake_collect)
    condition = bench.Condition(batch=1, workers=4, warmup=0, iterations=2)
    run = bench.run_condition(condition, model_id="m", models_root=tmp_path,
                              images=images)
    assert run["ok"] is True
    contract = run["contract"]
    assert contract["representative"]["index"] == 0
    assert contract["iterations"][0]["effective_workers"] == 4
    assert contract["iterations"][1]["effective_workers"] == 1
    assert run["effective_workers"] == 4
    payload = bench.build_payload(
        condition, run, images=images, models_root=tmp_path, model_id="m",
        env_summary=measure.env_summary(run["environment"]),
        order=[condition.key], grouping={condition.key: condition.key},
        images_root=tmp_path / "imgs")
    assert payload["effective"]["workers"] == 4
    assert measure.validate_result_payload(payload) == []

    # top effective が最終反復の 1 だと代表反復の 4 と不一致で拒否される。
    wrong = copy.deepcopy(payload)
    wrong["effective"]["workers"] = 1
    problems = measure.validate_result_payload(wrong)
    assert any("effective.workers does not match representative iteration" in p
               for p in problems)
    assert any("measurement.workers does not match effective.workers" in p
               for p in problems)


def test_collect_tag_results_resets_stats_before_input_list_error():
    stale_extra_keys = (
        "write_s", "eligibility_s", "budget_wait_s", "stopped_at",
        "decode_avg_s", "decode_max_s", "resize_avg_s", "normalize_max_s",
        "stack_avg_s", "session_run_max_s", "activate_avg_s", "select_max_s",
        "preprocess_s", "preprocess_worker_s", "preprocess_total_s",
        "infer_failed_calls", "inference_errors", "infer_failed_by_stage",
        "head_blocked_s", "full_accounting", "coordinator_full",
        "queue_depth_max", "load_s", "inference_s", "postprocess_s",
    )
    stale = {
        "preprocess_wall_s": 5.0,
        "pixel_budget_bytes": 10,
        "measurement": {"wall_s": 99.0},
        "coordinator_unmeasured_reason": "old",
        "effective_batch": 9,
        "effective_workers": 9,
        "final_cap": 9,
        "stream": True,
        "stream_yielded": 7,
        "stream_custom": 1,
        "failed_items": 5,
        **{key: 99.0 for key in stale_extra_keys},
        123: "keep",
    }
    stale["stopped_at"] = 1
    stale["infer_failed_by_stage"] = {"session_run": 9}
    stale["full_accounting"] = {"wall_s": 99.0}
    stale["coordinator_full"] = {"wall_s": 99.0}
    stale["queue_depth_max"] = 99
    try:
        tagger_engine.collect_tag_results(
            _SyntheticTagger(preprocess_delay=0.001, inference_delay=0.001),
            123, stats=stale)
    except TypeError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected TypeError")
    assert stale["preprocess_wall_s"] == 0.0
    assert stale["effective_batch"] == 0
    assert stale["effective_workers"] == 0
    assert stale["final_cap"] == 0
    assert stale["failed_items"] == 0
    assert "measurement" not in stale
    assert not any(
        isinstance(k, str) and (k == "stream" or k.startswith((
            "stream_", "pixel_budget", "coordinator_")))
        for k in stale)
    for stale_key in stale_extra_keys:
        assert stale_key not in stale, stale_key
    assert stale[123] == "keep"


def test_stream_close_with_stop_observed_before_sweep_matches_next_reason(tmp_path):
    from tagger_engine.pipeline import iter_tag_results

    paths = _paths(tmp_path, 2)
    stats: dict = {}
    stopped = [False]
    iterator = iter_tag_results(
        _SyntheticTagger(preprocess_delay=0.01, inference_delay=0.01),
        paths, batch_setting=1, workers_setting=1,
        stop_checker=lambda: stopped[0], stats=stats)
    first = next(iterator)
    assert first.status == "success"
    stopped[0] = True
    iterator.close()
    assert stats["measurement"]["unmeasured"] is True
    assert stats["measurement"]["unmeasured_reason"] == "stream_stopped"

    stats2: dict = {}
    stopped2 = [False]
    iterator2 = iter_tag_results(
        _SyntheticTagger(preprocess_delay=0.01, inference_delay=0.01),
        paths, batch_setting=1, workers_setting=1,
        stop_checker=lambda: stopped2[0], stats=stats2)
    first2 = next(iterator2)
    assert first2.status == "success"
    stopped2[0] = True
    rest = list(iterator2)
    assert rest and all(item.status == "cancelled" for item in rest)
    iterator2.close()
    assert stats2["measurement"]["unmeasured_reason"] == "stream_stopped"


# --- R10 review regression tests --------------------------------------------
def _fixed_dim_payload(tmp_path, fixed_dim: int, applied_batch: int) -> dict:
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    payload = _valid_result_payload(stats)
    payload["fixed_batch_dim"] = fixed_dim
    payload["run"]["fixed_batch_dim"] = fixed_dim
    payload["run"]["contract"]["stats_per_iteration"][0]["fixed_batch_dim"] = fixed_dim
    payload["condition_model"] = f"cpu-b{applied_batch}-w1"
    payload["requested_condition"] = {"batch": applied_batch, "workers": 1}
    payload["applied_condition"] = {"batch": applied_batch, "workers": 1}
    payload["applied_condition_model"] = f"cpu-b{applied_batch}-w1"
    payload["effective"]["batch"] = fixed_dim
    payload["run"]["contract"]["condition"] = {
        "provider": "cpu",
        "requested_batch": applied_batch, "requested_workers": 1,
        "batch": applied_batch, "workers": 1, "clamped": False,
    }
    iteration = payload["run"]["contract"]["iterations"][0]
    iteration["fixed_batch_dim"] = fixed_dim
    iteration["effective_batch"] = fixed_dim
    return payload


def test_fixed_batch_dimension_payloads_are_accepted(tmp_path):
    for fixed_dim, applied_batch in ((16, 8), (128, 128), (16, 1)):
        payload = _fixed_dim_payload(tmp_path / str(fixed_dim), fixed_dim, applied_batch)
        assert measure.validate_result_payload(payload) == [], (fixed_dim, applied_batch)

    missing_top = _fixed_dim_payload(tmp_path / "missing", 16, 8)
    del missing_top["fixed_batch_dim"]
    assert any("fixed_batch_dim" in p
               for p in measure.validate_result_payload(missing_top))

    missing_iter = _fixed_dim_payload(tmp_path / "missing_iter", 16, 8)
    del missing_iter["run"]["contract"]["iterations"][0]["fixed_batch_dim"]
    assert any("fixed_batch_dim" in p
               for p in measure.validate_result_payload(missing_iter))

    mismatched = _fixed_dim_payload(tmp_path / "mismatch", 16, 8)
    mismatched["run"]["contract"]["iterations"][0]["fixed_batch_dim"] = 8
    assert any("fixed_batch_dim differs" in p
               for p in measure.validate_result_payload(mismatched))


def test_effective_provider_and_cell_anchors_cannot_be_bypassed(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    bypass = copy.deepcopy(valid)
    bypass["effective"]["provider"] = "CUDAExecutionProvider"
    bypass["effective"]["cell"] = None
    del bypass["run"]["effective_provider"]
    del bypass["environment"]["effective_provider"]
    del bypass["run"]["contract"]["cell"]
    problems = measure.validate_result_payload(bypass)
    assert any("run.effective_provider is required" in p for p in problems)
    assert any("environment.effective_provider is required" in p for p in problems)
    assert any("run.contract.cell is required" in p for p in problems)
    assert any("effective.cell must be non-null for a known provider" in p for p in problems)

    missing_cell = copy.deepcopy(valid)
    del missing_cell["effective"]["cell"]
    assert any("effective.cell is required" in p
               for p in measure.validate_result_payload(missing_cell))

    unknown = copy.deepcopy(valid)
    unknown["provider_state"] = "unknown"
    unknown["run"]["provider_state"] = "unknown"
    unknown["run"]["contract"]["provider_state"] = "unknown"
    unknown["effective"]["provider"] = "WeirdEP"
    unknown["effective"]["cell"] = None
    unknown["run"]["effective_provider"] = "WeirdEP"
    unknown["environment"]["effective_provider"] = "WeirdEP"
    unknown["run"]["contract"]["cell"] = None
    unknown["run"]["contract"]["provider_issues"] = ["unknown execution provider(s) in session: WeirdEP"]
    assert measure.validate_result_payload(unknown) == []

    mixed = copy.deepcopy(valid)
    mixed["provider_state"] = "mixed"
    mixed["run"]["provider_state"] = "mixed"
    mixed["run"]["contract"]["provider_state"] = "mixed"
    mixed["effective"]["provider"] = "CPUExecutionProvider"
    mixed["effective"]["cell"] = None
    mixed["run"]["contract"]["cell"] = None
    mixed["run"]["contract"]["provider_issues"] = ["mixed execution: a gpu class and cpu are both in effect"]
    assert measure.validate_result_payload(mixed) == []

    bypass_state = copy.deepcopy(valid)
    bypass_state["provider_state"] = "mixed"
    bypass_state["run"]["provider_state"] = "mixed"
    bypass_state["run"]["contract"]["provider_state"] = "mixed"
    bypass_state["effective"]["cell"] = None
    bypass_state["run"]["contract"]["cell"] = None
    bypass_state["run"]["contract"]["provider_issues"] = []
    assert any("provider_state mixed/unknown requires non-empty" in p
               for p in measure.validate_result_payload(bypass_state))


def test_raw_wall_coordinator_total_anchor_cannot_be_inflated(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    inflated = copy.deepcopy(valid)
    entry = inflated["run"]["contract"]["stats_per_iteration"][0]
    entry["coordinator_total_s"] = 9999.0
    inflated["run"]["contract"]["iterations"][0]["raw_wall_s"] = 9999.0
    problems = measure.validate_result_payload(inflated)
    assert any("coordinator_total_s does not match coordinator state sum" in p
               for p in problems)

    smaller = copy.deepcopy(valid)
    smaller["run"]["contract"]["stats_per_iteration"][0]["coordinator_total_s"] = 0.0
    assert any("coordinator_total_s is smaller than wall_s" in p
               for p in measure.validate_result_payload(smaller))

    multi = _payload_from_measurements([1.0, 2.0], 0)
    multi["run"]["contract"]["stats_per_iteration"].pop()
    assert any("stats_per_iteration length must match iterations" in p
               for p in measure.validate_result_payload(multi))

    fallback = copy.deepcopy(valid)
    del fallback["run"]["contract"]["stats_per_iteration"]
    fallback["run"]["contract"]["iterations"][0]["raw_wall_s"] = 99999.0
    assert any("raw_wall_s exceeds interval wall_s + max(2s, 50%)" in p
               for p in measure.validate_result_payload(fallback))


def _retry_payload(failed_by_stage, *, session_n: int = 3,
                   activate_n: int = 2, select_n: int = 2) -> dict:
    payload = _payload_from_measurements([1.0], 0)
    payload["fixture"]["count"] = 2
    payload["condition_model"] = "cpu-b2-w1"
    payload["requested_condition"] = {"batch": 2, "workers": 1}
    payload["applied_condition"] = {"batch": 2, "workers": 1}
    payload["applied_condition_model"] = "cpu-b2-w1"
    payload["effective"]["batch"] = 2
    payload["run"]["contract"]["condition"] = {
        "provider": "cpu",
        "requested_batch": 2, "requested_workers": 1,
        "batch": 2, "workers": 1, "clamped": False,
    }
    iteration = payload["run"]["contract"]["iterations"][0]
    iteration["effective_batch"] = 2
    iteration["files"] = {
        "img_0.png": {"tags": [], "scores": {}, "status": "written"},
        "img_1.png": {"tags": [], "scores": {}, "status": "written"},
    }
    for m in (
        payload["measurement"],
        iteration["measurement"],
        payload["representative"]["measurement"],
    ):
        m["stage_breakdown"]["counts"] = {
            "decode_n": 2, "resize_n": 2, "normalize_n": 2,
            "stack_n": 3, "session_run_n": session_n,
            "activate_n": activate_n, "select_n": select_n,
        }
        m["failed_attempts"] = {
            "infer_calls": 3, "infer_failed_calls": 1,
            "inference_errors": 0, "failed_items": 0,
            "by_stage": dict(failed_by_stage),
        }
        m["batch_distribution"] = {"ok": {"1": 2}, "failed": {"2": 1}}
        m["batch_hist"] = m["batch_distribution"]
    return payload


def test_failed_attempts_by_stage_validation_and_bad_types_do_not_crash():
    impossible = _retry_payload({"validate": 3}, activate_n=0, select_n=0)
    assert any("by_stage total does not match infer_failed_calls" in p
               for p in measure.validate_result_payload(impossible))

    empty = _retry_payload({}, activate_n=3, select_n=3)
    assert any("by_stage total does not match infer_failed_calls" in p
               for p in measure.validate_result_payload(empty))

    for bad_value in ("x", [], float("nan")):
        bad = _retry_payload({"stack": bad_value})
        problems = measure.validate_result_payload(bad)
        assert isinstance(problems, list) and problems
        assert any("by_stage" in p for p in problems)

    unknown = _retry_payload({"bogus": 1})
    assert any("is not a known failed stage" in p
               for p in measure.validate_result_payload(unknown))

    batch_mismatch = _retry_payload({"session_run": 1})
    m = batch_mismatch["measurement"]
    m["batch_distribution"] = {"ok": {"1": 2}, "failed": {"2": 2}}
    m["batch_hist"] = m["batch_distribution"]
    assert any("batch_distribution failed total does not match infer_failed_calls" in p
               for p in measure.validate_result_payload(batch_mismatch))


def test_batch_distribution_keys_buckets_weighted_and_batch_hist(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    assert measure.validate_result_payload(valid) == []

    def _set_dist(payload: dict, dist: dict) -> None:
        payload["measurement"]["batch_distribution"] = dist
        payload["measurement"]["batch_hist"] = copy.deepcopy(dist)

    too_large = copy.deepcopy(valid)
    _set_dist(too_large, {"ok": {"64": 1}, "failed": {}})
    assert any("exceeds effective batch" in p
               for p in measure.validate_result_payload(too_large))

    for bad_key in ("0", "01", "abc", "-1"):
        payload = copy.deepcopy(valid)
        _set_dist(payload, {"ok": {bad_key: 1}, "failed": {}})
        assert any("positive decimal integer string" in p
                   for p in measure.validate_result_payload(payload))

    extra_bucket = copy.deepcopy(valid)
    _set_dist(extra_bucket, {"ok": {"1": 3}, "failed": {}, "extra": {}})
    assert any("buckets must be exactly" in p
               for p in measure.validate_result_payload(extra_bucket))

    hist_diff = copy.deepcopy(valid)
    hist_diff["measurement"]["batch_hist"] = {"ok": {"1": 2}, "failed": {}}
    assert any("batch_distribution differs from batch_hist" in p
               for p in measure.validate_result_payload(hist_diff))

    # effective batch 4 で 4 枚バッチ 3 回は decode 3 枚を超える加重和になる。
    weighted = _fixed_dim_payload(tmp_path / "weighted", 4, 4)
    # fixed=4 を外して通常の applied=4 扱いにする。
    weighted["fixed_batch_dim"] = None
    weighted["run"]["contract"]["iterations"][0]["fixed_batch_dim"] = None
    weighted["effective"]["batch"] = 4
    weighted["run"]["contract"]["iterations"][0]["effective_batch"] = 4
    dist = {"ok": {"4": 3}, "failed": {}}
    for m in (
        weighted["measurement"],
        weighted["run"]["contract"]["iterations"][0]["measurement"],
        weighted["representative"]["measurement"],
    ):
        m["batch_distribution"] = copy.deepcopy(dist)
        m["batch_hist"] = copy.deepcopy(dist)
    assert any("weighted sum exceeds decode_n" in p
               for p in measure.validate_result_payload(weighted))


def test_unmeasured_reason_support_and_other_ratio_tolerance(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)

    missing_stats = copy.deepcopy(valid)
    m = missing_stats["measurement"]
    m["unmeasured"] = True
    m["unmeasured_reason"] = "missing_stage_stats"
    m["threshold_checks"] = measure.evaluate_stage_thresholds(m)
    assert any("missing_stage_stats requires zero stage counts" in p
               for p in measure.validate_result_payload(missing_stats))

    raw_fallback = copy.deepcopy(valid)
    m2 = raw_fallback["measurement"]
    m2["unmeasured"] = True
    m2["unmeasured_reason"] = "raw_scores_fallback_uninstrumented"
    m2["threshold_checks"] = measure.evaluate_stage_thresholds(m2)
    assert any("raw_scores_fallback_uninstrumented requires zero inference/postprocess stages" in p
               for p in measure.validate_result_payload(raw_fallback))

    now = [0.0]
    clock = measure.CoordinatorClock(clock=lambda: now[0])
    clock.start()
    clock.push("other")
    clock.mark_measure_start(now=0.0)
    now[0] = 0.5009
    clock.pop()
    clock.push("wait")
    now[0] = 10.0
    clock.pop()
    clock.mark_measure_end(now=10.0)
    base = clock.as_stats()["measurement"]
    assert base["other_ratio"] == 0.05009
    completed = measure.complete_measurement(
        base, stage_stats={}, workers=1, preprocess_worker_s=0.0)
    completed["other_ratio"] = 0.05
    completed["unmeasured"] = False
    completed["unmeasured_reason"] = None
    completed["threshold_checks"] = measure.evaluate_stage_thresholds(completed)
    payload = _valid_result_payload({"measurement": completed})
    problems = measure.validate_result_payload(payload)
    assert any("other_ratio does not match" in p for p in problems)
    assert any("recomputed other_ratio" in p and "requires unmeasured=true" in p
               for p in problems)


def test_iteration_effective_batch_and_no_submission_other_ratio_preconditions(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)

    bad_iter_batch = copy.deepcopy(valid)
    bad_iter_batch["run"]["contract"]["iterations"][0]["effective_batch"] = 999
    problems = measure.validate_result_payload(bad_iter_batch)
    assert any("iterations[0].effective_batch exceeds min(applied_condition.batch, 64)" in p
               for p in problems)
    assert any("effective.batch does not match representative iteration" in p
               for p in problems)

    fake_no_submission = copy.deepcopy(valid)
    m = fake_no_submission["measurement"]
    m["unmeasured"] = True
    m["unmeasured_reason"] = "no_submission"
    m["threshold_checks"] = measure.evaluate_stage_thresholds(m)
    problems = measure.validate_result_payload(fake_no_submission)
    assert any("no_submission requires interval_closed=false" in p for p in problems)
    assert any("no_submission requires wall_s=0" in p for p in problems)

    fake_other = copy.deepcopy(valid)
    m2 = fake_other["measurement"]
    m2["unmeasured"] = True
    m2["unmeasured_reason"] = "other_ratio"
    m2["threshold_checks"] = measure.evaluate_stage_thresholds(m2)
    assert any("reason other_ratio requires other_ratio > 5%" in p
               for p in measure.validate_result_payload(fake_other))


def _make_bare_tagger_with_session(session, *, fixed_dim=None):
    tagger = object.__new__(OnnxTagger)
    tagger.__dict__["tags"] = [
        TagMeta(name=f"t{i}", category=TagCategory.GENERAL) for i in range(2)]
    tagger._build_tag_arrays()
    tagger.__dict__["session"] = session
    tagger.__dict__["input_name"] = "input"
    tagger.__dict__["output_name"] = "output"
    tagger.__dict__["inference_config"] = InferenceConfig(
        input_size=16, output_activation="none")
    tagger.__dict__["input_batch_dim"] = fixed_dim
    tagger.__dict__["effective_provider"] = "CPUExecutionProvider"
    tagger.__dict__["session_providers"] = ["CPUExecutionProvider"]
    tagger.__dict__["unsupported_reason"] = None
    tagger.__dict__["tag_meta_lookup"] = {}
    return tagger


def test_actual_pipeline_split_retry_and_fixed_dimension_payloads(tmp_path, monkeypatch):
    class _RetrySession:
        def __init__(self):
            self.calls = 0

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, output_names, input_feed):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("first batch failed")
            rows = int(input_feed["input"].shape[0])
            return [np.full((rows, 2), 0.5, dtype=np.float64)]

    images = _write_pngs(tmp_path / "retry_imgs", 2)
    tagger = _make_bare_tagger_with_session(_RetrySession())
    monkeypatch.setattr(
        bench.tagger_engine, "build_tagger",
        lambda *a, **k: SimpleNamespace(kind="ok", tagger=tagger,
                                        model_path=Path("model.onnx")))
    condition = bench.Condition(provider="cpu", batch=2, workers=1,
                                warmup=0, iterations=1)
    run = bench.run_condition(condition, model_id="m", models_root=tmp_path,
                              images=images)
    assert run["ok"] is True
    payload = bench.build_payload(
        condition, run, images=images, models_root=tmp_path, model_id="m",
        env_summary=measure.env_summary(run["environment"]),
        order=[condition.key], grouping={condition.key: condition.key},
        images_root=tmp_path / "retry_imgs")
    assert measure.validate_result_payload(payload) == []
    m = payload["measurement"]
    assert m["stage_breakdown"]["counts"]["stack_n"] == 3
    assert m["stage_breakdown"]["counts"]["session_run_n"] == 3
    assert m["stage_breakdown"]["counts"]["activate_n"] == 2
    assert m["stage_breakdown"]["counts"]["select_n"] == 2
    assert m["failed_attempts"]["by_stage"] == {"session_run": 1}
    assert m["batch_distribution"] == {"ok": {"1": 2}, "failed": {"2": 1}}

    class _FixedSession:
        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, output_names, input_feed):
            rows = int(input_feed["input"].shape[0])
            return [np.full((rows, 2), 0.5, dtype=np.float64)]

    fixed_images = _write_pngs(tmp_path / "fixed_imgs", 2)
    fixed_tagger = _make_bare_tagger_with_session(_FixedSession(), fixed_dim=16)
    monkeypatch.setattr(
        bench.tagger_engine, "build_tagger",
        lambda *a, **k: SimpleNamespace(kind="ok", tagger=fixed_tagger,
                                        model_path=Path("model.onnx")))
    fixed_condition = bench.Condition(provider="cpu", batch=8, workers=1,
                                      warmup=0, iterations=1)
    fixed_run = bench.run_condition(
        fixed_condition, model_id="m", models_root=tmp_path, images=fixed_images)
    fixed_payload = bench.build_payload(
        fixed_condition, fixed_run, images=fixed_images, models_root=tmp_path,
        model_id="m", env_summary=measure.env_summary(fixed_run["environment"]),
        order=[fixed_condition.key], grouping={fixed_condition.key: fixed_condition.key},
        images_root=tmp_path / "fixed_imgs")
    assert fixed_payload["fixed_batch_dim"] == 16
    assert fixed_payload["effective"]["batch"] == 16
    assert measure.validate_result_payload(fixed_payload) == []


def test_serial_exception_finally_records_partial_failed_items(tmp_path):
    class _SerialTagger:
        unsupported_reason = None

        def infer_batch(self, images, thresholds=None, max_tags=None):
            return [tagger_engine.TagResult(tags=[]) for _ in images]

    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    good = _write_pngs(tmp_path / "good", 1)[0]
    paths = [bad, good]

    def boom(done, total):
        raise RuntimeError("progress boom")

    stats: dict = {"failed_items": 5}
    try:
        run_tagging(
            _SerialTagger(), paths, thresholds={}, max_tags={}, hooks=_hooks(),
            progress_cb=boom, stats=stats)
    except RuntimeError as error:
        assert "progress boom" in str(error)
    else:  # pragma: no cover
        raise AssertionError("expected RuntimeError")
    assert stats["failed_items"] == 1

    collect_stats: dict = {"failed_items": 5}
    try:
        tagger_engine.collect_tag_results(
            _SerialTagger(), paths, thresholds={}, max_tags={},
            progress_cb=boom, stats=collect_stats)
    except RuntimeError as error:
        assert "progress boom" in str(error)
    else:  # pragma: no cover
        raise AssertionError("expected RuntimeError")
    assert collect_stats["failed_items"] == 1


def test_stats_reuse_clears_halved_onnx_threads_and_core_public_keys(tmp_path):
    def stale() -> dict:
        return {
            "halved": True,
            "onnx_threads_setting": 2,
            "onnx_threads_session": 1,
            "decode_n": 99,
            "infer_calls": 99,
            "stack_n": 99,
            "batch_hist": {"ok": {"64": 99}, "failed": {}},
            "shape_hist": {"real": {"64x3x8x8": 99}, "padded": {}},
            "infer_failed_by_stage": {"session_run": 9},
            "write_s": 99.0,
            "eligibility_s": 99.0,
            "budget_wait_s": 99.0,
            "stopped_at": 1,
            "decode_avg_s": 99.0,
            "decode_max_s": 99.0,
            "resize_avg_s": 99.0,
            "normalize_max_s": 99.0,
            "stack_avg_s": 99.0,
            "session_run_max_s": 99.0,
            "activate_avg_s": 99.0,
            "select_max_s": 99.0,
            "preprocess_s": 99.0,
            "preprocess_worker_s": 99.0,
            "preprocess_total_s": 99.0,
            "head_blocked_s": 99.0,
            "full_accounting": {"wall_s": 99.0},
            "coordinator_full": {"wall_s": 99.0},
            "queue_depth_max": 99,
            "load_s": 99.0,
            "inference_s": 99.0,
            "postprocess_s": 99.0,
        }

    paths = _paths(tmp_path / "run", 2)
    stats = stale()
    run_tagging(
        _SyntheticTagger(preprocess_delay=0.01, inference_delay=0.01),
        paths, thresholds={}, max_tags={}, batch_setting=1, workers_setting=1,
        hooks=_hooks(), stats=stats)
    assert "halved" not in stats
    assert "onnx_threads_setting" not in stats
    assert "onnx_threads_session" not in stats
    assert "shape_hist" not in stats
    assert stats["decode_n"] == 2
    assert stats["infer_calls"] == 2
    assert stats["stack_n"] == 2
    assert stats["batch_hist"] == {"ok": {"1": 2}, "failed": {}}
    assert stats["write_s"] < 99.0
    assert stats["eligibility_s"] < 99.0
    assert stats["budget_wait_s"] == 0.0
    assert "stopped_at" not in stats
    assert "preprocess_s" not in stats
    assert "preprocess_total_s" not in stats
    assert stats["preprocess_worker_s"] < 99.0
    for stale_stat_key in (
            "decode_avg_s", "decode_max_s", "resize_avg_s", "normalize_max_s",
            "stack_avg_s", "session_run_max_s", "activate_avg_s", "select_max_s"):
        assert stats[stale_stat_key] < 99.0, stale_stat_key
    assert stats["head_blocked_s"] < 99.0
    assert stats["full_accounting"] != {"wall_s": 99.0}
    assert stats["coordinator_full"] != {"wall_s": 99.0}
    assert stats["queue_depth_max"] != 99
    assert stats["load_s"] < 99.0
    assert stats["inference_s"] < 99.0
    assert stats["postprocess_s"] < 99.0

    collect_stats = stale()
    collected = tagger_engine.collect_tag_results(
        _SyntheticTagger(preprocess_delay=0.01, inference_delay=0.01),
        paths, thresholds={}, max_tags={}, batch_setting=1, workers_setting=1,
        stats=collect_stats)
    assert collected.written == 2
    assert "halved" not in collect_stats
    assert "onnx_threads_setting" not in collect_stats
    assert "onnx_threads_session" not in collect_stats
    assert "shape_hist" not in collect_stats
    assert collect_stats["decode_n"] == 2
    assert collect_stats["infer_calls"] == 2
    assert collect_stats["batch_hist"] == {"ok": {"1": 2}, "failed": {}}
    assert collect_stats["write_s"] < 99.0
    assert collect_stats["eligibility_s"] < 99.0
    assert collect_stats["budget_wait_s"] == 0.0
    assert "stopped_at" not in collect_stats
    assert "preprocess_s" not in collect_stats
    assert "preprocess_total_s" not in collect_stats
    assert collect_stats["preprocess_worker_s"] < 99.0
    assert collect_stats.get("infer_failed_calls", 0) == 0
    assert collect_stats.get("inference_errors", 0) == 0
    assert collect_stats.get("infer_failed_by_stage", {}) == {}
    for stale_stat_key in (
            "decode_avg_s", "decode_max_s", "resize_avg_s", "normalize_max_s",
            "stack_avg_s", "session_run_max_s", "activate_avg_s", "select_max_s"):
        assert collect_stats[stale_stat_key] < 99.0, stale_stat_key
    assert collect_stats["head_blocked_s"] < 99.0
    assert collect_stats["full_accounting"] != {"wall_s": 99.0}
    assert collect_stats["coordinator_full"] != {"wall_s": 99.0}
    assert collect_stats["queue_depth_max"] != 99
    assert collect_stats["load_s"] < 99.0
    assert collect_stats["inference_s"] < 99.0
    assert collect_stats["postprocess_s"] < 99.0


# --- R11 review regression tests --------------------------------------------
def test_large_full_accounting_residual_is_accepted(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    payload = _valid_result_payload(stats)
    entry = payload["run"]["contract"]["stats_per_iteration"][0]
    entry["coordinator_total_s"] = 1.1
    for state in measure.COORDINATOR_STATES:
        entry[measure.stats_totals_key(state)] = 1.0 if state == "wait" else 0.0
    entry["full_accounting"] = {
        "wall_s": 1.1,
        "state_s": {
            state: (1.0 if state == "wait" else 0.0)
            for state in measure.COORDINATOR_STATES
        },
        "residual_s": 0.1,
    }
    payload["run"]["contract"]["iterations"][0]["raw_wall_s"] = 1.1
    assert measure.validate_result_payload(payload) == []

    inflated = copy.deepcopy(payload)
    inflated["run"]["contract"]["stats_per_iteration"][0]["coordinator_total_s"] = 1.5
    inflated["run"]["contract"]["iterations"][0]["raw_wall_s"] = 1.5
    problems = measure.validate_result_payload(inflated)
    assert any("does not match coordinator state sum + residual" in p for p in problems)


def test_residual_rounding_bound_blocks_other_ratio_boundary_tamper(tmp_path):
    state_s = {state: 0.0 for state in measure.COORDINATOR_STATES}
    state_s["other"] = 0.0025
    state_s["wait"] = 0.0474
    base = measure.CoordinatorClock._measurement_dict(
        state_s, 0.05, 0.0001, unmeasured=False, reason=None, closed=True)
    assert base["other_ratio"] == 0.052
    # residual を 1e-4 削って other_ratio を 5.0% に見せかける。
    base["residual_s"] = 0.0
    base["other_ratio"] = 0.05
    completed = measure.complete_measurement(
        base, stage_stats={}, workers=1, preprocess_worker_s=0.0)
    payload = _valid_result_payload({"measurement": completed})
    problems = measure.validate_result_payload(payload)
    assert any("residual_s does not match wall_s - state_s total" in p for p in problems)


def test_huge_batch_distribution_key_reports_problem_without_crashing(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    payload = _valid_result_payload(stats)
    huge = "9" * 5000
    dist = {"ok": {huge: 1}, "failed": {}}
    payload["measurement"]["batch_distribution"] = dist
    payload["measurement"]["batch_hist"] = copy.deepcopy(dist)
    problems = measure.validate_result_payload(payload)
    assert isinstance(problems, list) and problems
    assert any("exceeds effective batch" in p for p in problems)


def test_broken_stats_per_iteration_entries_are_reported(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)

    for bad_entry, expected in (
        ("x", "entry must be an object"),
        ({}, "coordinator_total_s is required"),
        ({"coordinator_total_s": "9999"}, "coordinator_total_s must be a finite non-negative number"),
    ):
        payload = copy.deepcopy(valid)
        payload["run"]["contract"]["stats_per_iteration"][0] = copy.deepcopy(bad_entry)
        problems = measure.validate_result_payload(payload)
        assert any(expected in p for p in problems), (bad_entry, expected)


def test_condition_provider_class_mismatch_is_rejected(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    payload = _valid_result_payload(stats)
    payload["provider_state"] = "known"
    payload["effective"]["provider"] = "CUDAExecutionProvider"
    payload["effective"]["cell"] = "cuda"
    payload["run"]["effective_provider"] = "CUDAExecutionProvider"
    payload["environment"]["effective_provider"] = "CUDAExecutionProvider"
    payload["run"]["contract"]["cell"] = "cuda"
    # 条件は cpu のまま。
    assert any("condition provider class does not match effective provider class" in p
               for p in measure.validate_result_payload(payload))

    # 混成で条件と実効クラスが異なる場合、生成側が記録した不一致 issue があれば受理。
    mixed_mismatch = _valid_result_payload(stats)
    mixed_mismatch["provider_state"] = "mixed"
    mixed_mismatch["run"]["provider_state"] = "mixed"
    mixed_mismatch["run"]["contract"]["provider_state"] = "mixed"
    mixed_mismatch["effective"]["provider"] = "CPUExecutionProvider"
    mixed_mismatch["effective"]["cell"] = None
    mixed_mismatch["run"]["contract"]["cell"] = None
    mixed_mismatch["run"]["contract"]["condition"]["provider"] = "directml"
    mixed_mismatch["condition_model"] = "directml-b1-w1"
    mixed_mismatch["applied_condition_model"] = "directml-b1-w1"
    mixed_mismatch["run"]["contract"]["provider_issues"] = [
        "expected directml but effective is cpu",
        "mixed execution: a gpu class and cpu are both in effect",
    ]
    assert measure.validate_result_payload(mixed_mismatch) == []

    # 不一致 issue の無い混成は拒否。
    missing_issue = copy.deepcopy(mixed_mismatch)
    missing_issue["run"]["contract"]["provider_issues"] = ["mixed execution only"]
    assert any("condition provider class does not match effective provider class" in p
               for p in measure.validate_result_payload(missing_issue))


def test_missing_stage_stats_requires_zero_infer_calls():
    m = _measurement_for_wall(1.0)
    m["unmeasured"] = True
    m["unmeasured_reason"] = "missing_stage_stats"
    m["threshold_checks"] = measure.evaluate_stage_thresholds(m)
    m["failed_attempts"] = {
        "infer_calls": 99, "infer_failed_calls": 0,
        "inference_errors": 0, "failed_items": 0,
        "by_stage": {},
    }
    m["batch_distribution"] = {"ok": {}, "failed": {}}
    m["batch_hist"] = copy.deepcopy(m["batch_distribution"])
    payload = _valid_result_payload({"measurement": m})
    assert any("missing_stage_stats requires infer_calls=0" in p
               for p in measure.validate_result_payload(payload))


def test_fixed_batch_dim_anchors_include_run_and_stats_per_iteration(tmp_path):
    payload = _fixed_dim_payload(tmp_path, 16, 8)
    assert measure.validate_result_payload(payload) == []

    bad_run = copy.deepcopy(payload)
    bad_run["run"]["fixed_batch_dim"] = 8
    assert any("run.fixed_batch_dim differs from top-level" in p
               for p in measure.validate_result_payload(bad_run))

    missing_run = copy.deepcopy(payload)
    del missing_run["run"]["fixed_batch_dim"]
    assert any("run.fixed_batch_dim is required" in p
               for p in measure.validate_result_payload(missing_run))

    bad_stats = copy.deepcopy(payload)
    bad_stats["run"]["contract"]["stats_per_iteration"][0]["fixed_batch_dim"] = 8
    assert any("stats_per_iteration.fixed_batch_dim differs from top-level" in p
               for p in measure.validate_result_payload(bad_stats))

    missing_stats = copy.deepcopy(payload)
    del missing_stats["run"]["contract"]["stats_per_iteration"][0]["fixed_batch_dim"]
    assert any("stats_per_iteration.fixed_batch_dim is required" in p
               for p in measure.validate_result_payload(missing_stats))


def test_validation_subbranch_mutations_are_separated(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)

    # raw_scores_fallback: counts 非ゼロのみ（推論/後処理時間はゼロ）
    counts_only = copy.deepcopy(valid)
    m = counts_only["measurement"]
    m["unmeasured"] = True
    m["unmeasured_reason"] = "raw_scores_fallback_uninstrumented"
    stage = m["stage_breakdown"]
    for key in ("stack_s", "session_run_s", "activate_s", "select_s",
                "inference_s", "postprocess_s"):
        stage[key] = 0.0
        if key in stage["ratio_to_wall"]:
            stage["ratio_to_wall"][key] = 0.0
    m["threshold_checks"] = measure.evaluate_stage_thresholds(m)
    assert any("raw_scores_fallback_uninstrumented requires zero inference/postprocess stages" in p
               for p in measure.validate_result_payload(counts_only))

    # raw_scores_fallback: 時間非ゼロのみ（counts はゼロ）
    time_only_base = _measurement_for_wall(1.0)
    time_only_base["unmeasured"] = True
    time_only_base["unmeasured_reason"] = "raw_scores_fallback_uninstrumented"
    time_only_base["stage_breakdown"]["stack_s"] = 0.01
    time_only_base["stage_breakdown"]["inference_s"] = 0.01
    time_only_base["stage_breakdown"]["ratio_to_wall"]["stack_s"] = 0.01
    time_only_base["stage_breakdown"]["ratio_to_wall"]["inference_s"] = 0.01
    time_only_base["threshold_checks"] = measure.evaluate_stage_thresholds(time_only_base)
    time_only = _valid_result_payload({"measurement": time_only_base})
    assert any("raw_scores_fallback_uninstrumented requires zero inference/postprocess stages" in p
               for p in measure.validate_result_payload(time_only))

    # other_ratio 理由前提の再計算側のみ違反（記録 0.050001・再計算 0.049999）
    state_s = {state: 0.0 for state in measure.COORDINATOR_STATES}
    state_s["other"] = 0.49999
    state_s["wait"] = 9.50001
    base = measure.CoordinatorClock._measurement_dict(
        state_s, 10.0, 0.0, unmeasured=True, reason="other_ratio", closed=True)
    base["other_ratio"] = 0.050001
    base["threshold_checks"] = measure.evaluate_stage_thresholds(base)
    completed = measure.complete_measurement(
        base, stage_stats={}, workers=1, preprocess_worker_s=0.0)
    other_payload = _valid_result_payload({"measurement": completed})
    assert any("reason other_ratio requires other_ratio > 5%" in p
               for p in measure.validate_result_payload(other_payload))

    # 失敗時の加重和上限超過
    weighted = _retry_payload({"session_run": 1})
    dist = {"ok": {"2": 2}, "failed": {"2": 1}}
    for measurement in (
        weighted["measurement"],
        weighted["run"]["contract"]["iterations"][0]["measurement"],
        weighted["representative"]["measurement"],
    ):
        measurement["batch_distribution"] = copy.deepcopy(dist)
        measurement["batch_hist"] = copy.deepcopy(dist)
    assert any("weighted sum exceeds decode_n plus retry allowance" in p
               for p in measure.validate_result_payload(weighted))

    # batch count 型・bucket 型
    bad_count = copy.deepcopy(valid)
    dist_bad = {"ok": {"1": "x"}, "failed": {}}
    bad_count["measurement"]["batch_distribution"] = dist_bad
    bad_count["measurement"]["batch_hist"] = copy.deepcopy(dist_bad)
    assert any("must be a non-negative integer" in p
               for p in measure.validate_result_payload(bad_count))

    bad_bucket = copy.deepcopy(valid)
    dist_bucket = {"ok": [], "failed": {}}
    bad_bucket["measurement"]["batch_distribution"] = dist_bucket
    bad_bucket["measurement"]["batch_hist"] = copy.deepcopy(dist_bucket)
    assert any("batch_distribution.ok must be an object" in p
               for p in measure.validate_result_payload(bad_bucket))


# --- R12 review regression tests --------------------------------------------
def test_huge_integers_are_reported_as_problems(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)

    huge_total = copy.deepcopy(valid)
    huge_total["run"]["contract"]["stats_per_iteration"][0]["coordinator_total_s"] = 10 ** 400
    problems = measure.validate_result_payload(huge_total)
    assert problems
    assert any("coordinator_total_s" in p for p in problems)

    huge_model = copy.deepcopy(valid)
    huge_model["condition_model"] = "cpu-b" + "9" * 5000 + "-w1"
    problems = measure.validate_result_payload(huge_model)
    assert problems
    assert any("out-of-range integer" in p for p in problems)

    huge_batch = copy.deepcopy(valid)
    huge_batch["effective"]["batch"] = 10 ** 5000
    problems = measure.validate_result_payload(huge_batch)
    assert problems
    assert any("effective.batch must be a positive integer" in p for p in problems)

    huge_requested = copy.deepcopy(valid)
    huge_requested["requested_condition"]["batch"] = 10 ** 5000
    problems = measure.validate_result_payload(huge_requested)
    assert any("requested_condition.batch must be a positive integer" in p for p in problems)


def test_provider_state_duplicates_and_node_evidence_are_validated(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    base = _valid_result_payload(stats)
    base["run"]["contract"]["node_assignment"] = {
        "providers": ["CPUExecutionProvider"],
        "classes": ["cpu"],
        "effective_class": "cpu",
        "has_cpu_fallback": True,
        "gpu_classes": [],
        "unknown_classes": [],
        "mixed": False,
    }
    assert measure.validate_result_payload(base) == []

    bad_run = copy.deepcopy(base)
    bad_run["run"]["provider_state"] = "mixed"
    assert any("run.provider_state differs" in p
               for p in measure.validate_result_payload(bad_run))

    missing_run = copy.deepcopy(base)
    del missing_run["run"]["provider_state"]
    assert any("run.provider_state is required" in p
               for p in measure.validate_result_payload(missing_run))

    bad_contract = copy.deepcopy(base)
    bad_contract["run"]["contract"]["provider_state"] = "mixed"
    assert any("run.contract.provider_state differs" in p
               for p in measure.validate_result_payload(bad_contract))

    missing_contract = copy.deepcopy(base)
    del missing_contract["run"]["contract"]["provider_state"]
    assert any("run.contract.provider_state is required" in p
               for p in measure.validate_result_payload(missing_contract))

    mixed = copy.deepcopy(base)
    for block in (mixed, mixed["run"], mixed["run"]["contract"]):
        block["provider_state"] = "mixed"
    mixed["effective"]["cell"] = None
    mixed["run"]["contract"]["cell"] = None
    mixed["run"]["contract"]["provider_issues"] = [
        "mixed execution: a gpu class and cpu are both in effect"]
    mixed["run"]["contract"]["node_assignment"] = {
        "providers": ["CPUExecutionProvider", "DmlExecutionProvider"],
        "classes": ["cpu", "directml"],
        "effective_class": "cpu",
        "has_cpu_fallback": True,
        "gpu_classes": ["directml"],
        "unknown_classes": [],
        "mixed": True,
    }
    assert measure.validate_result_payload(mixed) == []

    mixed_as_known = copy.deepcopy(mixed)
    for block in (mixed_as_known, mixed_as_known["run"],
                  mixed_as_known["run"]["contract"]):
        block["provider_state"] = "known"
    mixed_as_known["effective"]["cell"] = "cpu"
    mixed_as_known["run"]["contract"]["cell"] = "cpu"
    problems = measure.validate_result_payload(mixed_as_known)
    assert any("provider_state known conflicts with node_assignment.mixed" in p
               for p in problems)
    assert any("provider_state known conflicts with mixed execution" in p
               for p in problems)

    unknown = copy.deepcopy(base)
    for block in (unknown, unknown["run"], unknown["run"]["contract"]):
        block["provider_state"] = "unknown"
    unknown["effective"]["provider"] = "WeirdEP"
    unknown["effective"]["cell"] = None
    unknown["run"]["effective_provider"] = "WeirdEP"
    unknown["environment"]["effective_provider"] = "WeirdEP"
    unknown["run"]["contract"]["cell"] = None
    unknown["run"]["contract"]["provider_issues"] = ["unknown effective provider: 'WeirdEP'"]
    assert measure.validate_result_payload(unknown) == []

    unknown_as_mixed = copy.deepcopy(unknown)
    for block in (unknown_as_mixed, unknown_as_mixed["run"],
                  unknown_as_mixed["run"]["contract"]):
        block["provider_state"] = "mixed"
    problems = measure.validate_result_payload(unknown_as_mixed)
    assert any("provider_state mixed requires a known effective.provider" in p
               for p in problems)

    bad_issue_type = copy.deepcopy(base)
    bad_issue_type["run"]["contract"]["provider_issues"] = [123]
    problems = measure.validate_result_payload(bad_issue_type)
    assert any("provider_issues entries must be non-empty strings" in p
               for p in problems)


def test_full_accounting_state_allocation_is_cross_checked(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    payload = _valid_result_payload(stats)
    entry = payload["run"]["contract"]["stats_per_iteration"][0]
    entry["coordinator_total_s"] = 1.0
    for state in measure.COORDINATOR_STATES:
        entry[measure.stats_totals_key(state)] = 1.0 if state == "wait" else 0.0
    entry["full_accounting"] = {
        "wall_s": 1.0,
        "state_s": {
            state: (1.0 if state == "wait" else 0.0)
            for state in measure.COORDINATOR_STATES
        },
        "residual_s": 0.0,
    }
    payload["run"]["contract"]["iterations"][0]["raw_wall_s"] = 1.0
    assert measure.validate_result_payload(payload) == []

    tampered = copy.deepcopy(payload)
    tampered["run"]["contract"]["stats_per_iteration"][0][
        "full_accounting"]["state_s"]["wait"] = 0.0
    tampered["run"]["contract"]["stats_per_iteration"][0][
        "full_accounting"]["state_s"]["other"] = 1.0
    problems = measure.validate_result_payload(tampered)
    assert any("full_accounting.state_s.wait differs from coordinator_wait_s" in p
               for p in problems)


def test_residual_boundary_small_window_and_missing_stage_stats_support():
    state_s = {state: 0.0 for state in measure.COORDINATOR_STATES}
    state_s["other"] = 0.0024
    state_s["wait"] = 0.047494
    base = measure.CoordinatorClock._measurement_dict(
        state_s, 0.05, 0.000106, unmeasured=False, reason=None, closed=True)
    assert base["other_ratio"] == 0.05012
    # residual を 7e-6 削り、5.012% を 4.998% に見せかける境界改ざん
    # （旧 1e-5 許容では通るが、丸め上限 5.5e-6 では拒否）。
    base["residual_s"] = 0.000099
    base["other_ratio"] = 0.04998
    assert base["other_ratio"] < measure.OTHER_MAX_RATIO
    completed = measure.complete_measurement(
        base, stage_stats={}, workers=1, preprocess_worker_s=0.0)
    payload = _valid_result_payload({"measurement": completed})
    problems = measure.validate_result_payload(payload)
    assert any("residual_s does not match wall_s - state_s total" in p for p in problems)

    # 1e-5 削って 5.01% を 4.99% に見せかける境界改ざんも拒否。
    state_s = {state: 0.0 for state in measure.COORDINATOR_STATES}
    state_s["other"] = 0.0024
    state_s["wait"] = 0.047495
    base = measure.CoordinatorClock._measurement_dict(
        state_s, 0.05, 0.000105, unmeasured=False, reason=None, closed=True)
    assert base["other_ratio"] == 0.0501
    base["residual_s"] = 0.000095
    base["other_ratio"] = 0.0499
    completed = measure.complete_measurement(
        base, stage_stats={}, workers=1, preprocess_worker_s=0.0)
    payload = _valid_result_payload({"measurement": completed})
    problems = measure.validate_result_payload(payload)
    assert any("residual_s does not match wall_s - state_s total" in p for p in problems)

    missing_time = _measurement_for_wall(1.0)
    missing_time["unmeasured"] = True
    missing_time["unmeasured_reason"] = "missing_stage_stats"
    missing_time["threshold_checks"] = measure.evaluate_stage_thresholds(missing_time)
    missing_time["stage_breakdown"]["stack_s"] = 0.01
    missing_time["stage_breakdown"]["inference_s"] = 0.01
    missing_time["stage_breakdown"]["ratio_to_wall"]["stack_s"] = 0.01
    missing_time["stage_breakdown"]["ratio_to_wall"]["inference_s"] = 0.01
    time_payload = _valid_result_payload({"measurement": missing_time})
    assert any("missing_stage_stats requires zero stage times" in p
               for p in measure.validate_result_payload(time_payload))

    missing_errors = _measurement_for_wall(1.0)
    missing_errors["unmeasured"] = True
    missing_errors["unmeasured_reason"] = "missing_stage_stats"
    missing_errors["threshold_checks"] = measure.evaluate_stage_thresholds(missing_errors)
    missing_errors["failed_attempts"] = {
        "infer_calls": 0,
        "infer_failed_calls": 0,
        "inference_errors": 2,
        "failed_items": 1,
        "by_stage": {},
    }
    error_payload = _valid_result_payload({"measurement": missing_errors})
    problems = measure.validate_result_payload(error_payload)
    assert any("missing_stage_stats requires inference_errors=0" in p
               for p in problems)
    assert any("missing_stage_stats requires failed_items=0" in p
               for p in problems)


# --- R13 review regression tests --------------------------------------------
def test_huge_integer_display_paths_are_reported_without_raising(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    valid = _valid_result_payload(stats)
    huge = 10 ** 5000

    bad_schema = copy.deepcopy(valid)
    bad_schema["schema"] = huge
    problems = measure.validate_result_payload(bad_schema)
    assert problems and any("schema" in p for p in problems)

    keyed_summary = copy.deepcopy(valid)
    keyed_summary["environment_summary"] = {huge: "x"}
    assert isinstance(measure.validate_result_payload(keyed_summary), list)

    bad_stage_key = copy.deepcopy(valid)
    bad_stage_key["measurement"]["failed_attempts"]["by_stage"][huge] = 0
    problems = measure.validate_result_payload(bad_stage_key)
    assert problems
    assert any("by_stage" in p for p in problems)

    bad_batch_key = copy.deepcopy(valid)
    dist = {"ok": {huge: 1}, "failed": {}}
    bad_batch_key["measurement"]["batch_distribution"] = dist
    bad_batch_key["measurement"]["batch_hist"] = copy.deepcopy(dist)
    problems = measure.validate_result_payload(bad_batch_key)
    assert problems
    assert any("must be a positive decimal integer string" in p for p in problems)


def test_node_assignment_consistency_and_deletion_avoidance(tmp_path):
    stats = _run_synthetic(tmp_path, preprocess_delay=0.02, inference_delay=0.02)
    base = _valid_result_payload(stats)
    base["run"]["contract"]["node_assignment"] = measure.node_assignment(
        ["CPUExecutionProvider"])
    assert measure.validate_result_payload(base) == []

    # mixed 証拠なし
    no_evidence = copy.deepcopy(base)
    for block in (no_evidence, no_evidence["run"],
                  no_evidence["run"]["contract"]):
        block["provider_state"] = "mixed"
    no_evidence["effective"]["cell"] = None
    no_evidence["run"]["contract"]["cell"] = None
    no_evidence["run"]["contract"]["provider_issues"] = [
        "mixed execution: a gpu class and cpu are both in effect"]
    problems = measure.validate_result_payload(no_evidence)
    assert any("provider_state mixed requires mixed or mismatched "
               "node_assignment evidence" in p for p in problems)

    # known × unknown_classes 衝突
    known_unknown = copy.deepcopy(base)
    known_unknown["run"]["contract"]["node_assignment"] = measure.node_assignment(
        ["CPUExecutionProvider", "WeirdEP"])
    problems = measure.validate_result_payload(known_unknown)
    assert any("provider_state known conflicts with node_assignment.unknown_classes" in p
               for p in problems)

    # known × effective_class 不一致（providers 再計算との照合）
    known_eff_mismatch = copy.deepcopy(base)
    assignment = measure.node_assignment(["CUDAExecutionProvider"])
    assignment["effective_class"] = "cpu"
    known_eff_mismatch["run"]["contract"]["node_assignment"] = assignment
    problems = measure.validate_result_payload(known_eff_mismatch)
    assert any("node_assignment.effective_class does not match providers" in p
               for p in problems)

    # known × effective_class 不一致（実効 provider との照合、providers 再計算は一致）
    known_eff_provider_mismatch = copy.deepcopy(base)
    known_eff_provider_mismatch["run"]["contract"]["node_assignment"] = (
        measure.node_assignment(["CUDAExecutionProvider"]))
    problems = measure.validate_result_payload(known_eff_provider_mismatch)
    assert any("node_assignment.effective_class does not match effective.provider" in p
               for p in problems)

    # provider_issues 非リスト
    bad_issues = copy.deepcopy(base)
    bad_issues["run"]["contract"]["provider_issues"] = "not-a-list"
    problems = measure.validate_result_payload(bad_issues)
    assert any("run.contract.provider_issues must be a list" in p for p in problems)

    # unknown_classes 要素型・既知クラス
    for invalid_unknown in ([123], ["cpu"]):
        bad_unknown = copy.deepcopy(base)
        assign = measure.node_assignment(["CPUExecutionProvider"])
        assign["unknown_classes"] = invalid_unknown
        bad_unknown["run"]["contract"]["node_assignment"] = assign
        problems = measure.validate_result_payload(bad_unknown)
        assert any("unknown_classes entries must be unknown provider strings" in p
                   for p in problems)

    # unknown_classes のみで mixed 陽性
    mixed_unknown = copy.deepcopy(base)
    mixed_unknown["run"]["contract"]["node_assignment"] = measure.node_assignment(
        ["CPUExecutionProvider", "WeirdEP"])
    for block in (mixed_unknown, mixed_unknown["run"],
                  mixed_unknown["run"]["contract"]):
        block["provider_state"] = "mixed"
    mixed_unknown["effective"]["cell"] = None
    mixed_unknown["run"]["contract"]["cell"] = None
    mixed_unknown["run"]["contract"]["provider_issues"] = [
        "unknown execution provider(s) in session: WeirdEP",
        "mixed execution: a gpu class and cpu are both in effect",
    ]
    assert measure.validate_result_payload(mixed_unknown) == []

    # effective_class 不一致のみで mixed 陽性
    mixed_eff = copy.deepcopy(base)
    mixed_eff["run"]["contract"]["node_assignment"] = measure.node_assignment(
        ["DmlExecutionProvider"])
    for block in (mixed_eff, mixed_eff["run"], mixed_eff["run"]["contract"]):
        block["provider_state"] = "mixed"
    mixed_eff["effective"]["cell"] = None
    mixed_eff["run"]["contract"]["cell"] = None
    mixed_eff["run"]["contract"]["provider_issues"] = [
        "mixed execution: a gpu class and cpu are both in effect"]
    assert measure.validate_result_payload(mixed_eff) == []

    # unknown payload に node_assignment.mixed=true
    unknown = copy.deepcopy(base)
    for block in (unknown, unknown["run"], unknown["run"]["contract"]):
        block["provider_state"] = "unknown"
    unknown["effective"]["provider"] = "WeirdEP"
    unknown["effective"]["cell"] = None
    unknown["run"]["effective_provider"] = "WeirdEP"
    unknown["environment"]["effective_provider"] = "WeirdEP"
    unknown["run"]["contract"]["cell"] = None
    unknown["run"]["contract"]["provider_issues"] = ["unknown effective provider: 'WeirdEP'"]
    assert measure.validate_result_payload(unknown) == []
    unknown_mixed_node = copy.deepcopy(unknown)
    unknown_mixed_node["run"]["contract"]["node_assignment"]["mixed"] = True
    problems = measure.validate_result_payload(unknown_mixed_node)
    assert any("node_assignment.mixed does not match providers" in p for p in problems)

    # mixed payload から node_assignment と contract.provider_state を両方削除
    deleted = copy.deepcopy(mixed_unknown)
    del deleted["run"]["contract"]["node_assignment"]
    del deleted["run"]["contract"]["provider_state"]
    problems = measure.validate_result_payload(deleted)
    assert any("run.contract.provider_state is required" in p for p in problems)


def test_missing_stage_stats_boundaries_huge_counts_and_residual_acceptance():
    # infer_failed_calls 単独非ゼロ
    m = _measurement_for_wall(1.0)
    m["unmeasured"] = True
    m["unmeasured_reason"] = "missing_stage_stats"
    m["threshold_checks"] = measure.evaluate_stage_thresholds(m)
    m["failed_attempts"] = {
        "infer_calls": 0,
        "infer_failed_calls": 1,
        "inference_errors": 0,
        "failed_items": 0,
        "by_stage": {"session_run": 1},
    }
    m["batch_distribution"] = {"ok": {}, "failed": {"1": 1}}
    m["batch_hist"] = copy.deepcopy(m["batch_distribution"])
    payload = _valid_result_payload({"measurement": m})
    problems = measure.validate_result_payload(payload)
    assert any("missing_stage_stats requires infer_failed_calls=0" in p
               for p in problems)

    # 段時間の位置別（各時間フィールドを単独で非ゼロに）
    stage_time_positions = (
        ("stage", "decode_s"),
        ("stage", "resize_s"),
        ("stage", "normalize_s"),
        ("stage", "stack_s"),
        ("stage", "session_run_s"),
        ("stage", "activate_s"),
        ("stage", "select_s"),
        ("stage", "preprocess_worker_s"),
        ("stage", "inference_s"),
        ("stage", "postprocess_s"),
        ("stage", "preprocess_total_s"),
        ("measurement", "preprocess_total_s"),
    )
    for where, time_key in stage_time_positions:
        base = _measurement_for_wall(1.0)
        base["unmeasured"] = True
        base["unmeasured_reason"] = "missing_stage_stats"
        base["threshold_checks"] = measure.evaluate_stage_thresholds(base)
        if where == "stage":
            base["stage_breakdown"][time_key] = 0.01
        else:
            base[time_key] = 0.01
        variant = _valid_result_payload({"measurement": base})
        problems = measure.validate_result_payload(variant)
        assert any("missing_stage_stats requires zero stage times" in p
                   for p in problems), (where, time_key)

    # counts.resize_n / measurement.workers の巨大整数
    resize_payload = _valid_result_payload(
        {"measurement": _measurement_for_wall(1.0)})
    resize_payload["measurement"]["stage_breakdown"]["counts"]["resize_n"] = 10 ** 5000
    problems = measure.validate_result_payload(resize_payload)
    assert any("counts.resize_n must be a non-negative integer" in p
               for p in problems)

    workers_payload = _valid_result_payload(
        {"measurement": _measurement_for_wall(1.0)})
    workers_payload["measurement"]["workers"] = 10 ** 5000
    problems = measure.validate_result_payload(workers_payload)
    assert any("workers must be a positive integer" in p for p in problems)

    # residual 5.5e-6 の陽性境界（5e-6 の差は 6 桁丸め由来として受理）
    state_s = {state: 0.0 for state in measure.COORDINATOR_STATES}
    state_s["wait"] = 0.999995
    boundary = measure.CoordinatorClock._measurement_dict(
        state_s, 1.0, 0.000010, unmeasured=False, reason=None, closed=True)
    completed = measure.complete_measurement(
        boundary, stage_stats={}, workers=1, preprocess_worker_s=0.0)
    boundary_payload = _valid_result_payload({"measurement": completed})
    assert measure.validate_result_payload(boundary_payload) == []
