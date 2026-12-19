"""S0 計測基盤・S2 暫定バジェットの定義固定テスト。

ここは「定義が変わっていないこと」を固定する門。値そのもの（秒数・係数）は
計測で更新してよいが、意味（排他状態・内数・ヒストグラムの形状・再開の拒否
条件・provider 三値・未計測の扱い）は勝手に変えない。
"""
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import tagger_engine
from tagger_engine import budget as budget_mod
from tagger_engine import measure
from tagger_engine import pipeline as pipeline_mod
from tagger_engine.core import (
    Image,
    InferenceConfig,
    OnnxTagger,
    PreparedItem,
    TagCategory,
    TagMeta,
    np,
)
from tagger_engine.pipeline import PipelineHooks, run_tagging


def _pil():
    """PIL.Image モジュール（未導入環境では失敗させる）。"""
    lib = Image
    assert lib is not None, "Pillow is required for these tests"
    return lib


class approx:  # 比較用の小さなヘルパ（pytest 非依存）
    """許容差つき比較（``assert value == approx(0.1)``）。"""

    def __init__(self, value: float, tol: float = 1e-6, abs: float | None = None) -> None:
        self.value = float(value)
        self.tol = float(abs) if abs is not None else tol

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, (int, float)):
            return NotImplemented
        return abs(float(other) - self.value) <= self.tol


def _raises(exc_type, callable_obj):
    """``with raises`` の代わり（例外を返す）。"""
    try:
        callable_obj()
    except exc_type as exc:  # type: ignore[misc]
        return exc
    raise AssertionError(f"expected {getattr(exc_type, '__name__', exc_type)}")


# --- コーディネータの排他的時間 ---------------------------------------------
def test_coordinator_states_are_exclusive_and_sum_to_wall():
    clock = measure.CoordinatorClock()
    clock.start()
    with clock.state("other"):
        clock.mark_measure_start()
        with clock.state("eligibility"):
            time.sleep(0.002)
        with clock.state("wait"):
            time.sleep(0.002)
            clock.record_subset("head_blocked", 0.001)
        clock.mark_measure_end()
    stats = clock.as_stats()
    assert stats["coordinator_unmeasured"] is False
    assert stats["coordinator_unmeasured_reason"] is None
    assert stats["coordinator_eligibility_s"] > 0
    assert stats["coordinator_wait_s"] > 0
    assert stats["head_blocked_s"] == approx(0.001)
    total = sum(stats[measure.stats_totals_key(state)] for state in measure.COORDINATOR_STATES)
    assert total == approx(stats["coordinator_total_s"], abs=measure.RESIDUAL_TOLERANCE_S)


def test_coordinator_marks_other_ratio_as_unmeasured():
    clock = measure.CoordinatorClock()
    clock.start()
    with clock.state("other"):
        clock.mark_measure_start()
        time.sleep(0.06)
        clock.mark_measure_end()
    with clock.state("wait"):
        time.sleep(0.001)
    stats = clock.as_stats()
    assert stats["coordinator_unmeasured"] is True
    assert stats["coordinator_unmeasured_reason"] == "other_ratio"
    # 未計測でも今回 run の状態値は明示的に上書きして公開する。
    assert stats["coordinator_wait_s"] >= 0
    assert stats["coordinator_other_s"] > 0


def test_coordinator_event_table_and_schema_are_fixed():
    for event, state in measure.EVENT_STATES.items():
        assert state in measure.COORDINATOR_STATES, event
    # 後処理は独自の排他状態として inference から分離する。
    assert "postprocess" in measure.COORDINATOR_STATES
    assert "postprocess" not in measure.COORDINATOR_SUBSET_STATES
    schema = measure.stats_schema()
    assert "coordinator_postprocess_s" not in schema["coordinator"]["nested"]
    assert "coordinator_postprocess_s" in schema["coordinator"]["keys"]
    for key in ("coordinator_eligibility_s", "coordinator_inference_s",
                "coordinator_write_s", "coordinator_wait_s", "coordinator_ask_s",
                "coordinator_teardown_s", "head_blocked_s", "budget_wait_s",
                "coordinator_total_s"):
        assert key in schema["coordinator"]["keys"], key
    assert schema["coordinator"]["other_max_ratio"] == measure.OTHER_MAX_RATIO
    assert schema["batch_hist"]["buckets"] == ("ok", "failed")
    assert schema["shape_hist"]["buckets"] == ("real", "padded")


def test_nested_subset_timers_do_not_double_count():
    clock = measure.CoordinatorClock()
    clock.start()
    with clock.state("wait"):
        time.sleep(0.001)
        clock.record_subset("head_blocked", 0.001)
        clock.record_subset("budget_wait", 0.001)
    stats = clock.as_stats()
    assert stats["head_blocked_s"] > 0 and stats["budget_wait_s"] > 0
    total = sum(stats[measure.stats_totals_key(state)] for state in measure.COORDINATOR_STATES)
    assert stats["head_blocked_s"] + stats["budget_wait_s"] > 0
    assert total == approx(stats["coordinator_total_s"], abs=measure.RESIDUAL_TOLERANCE_S)


# --- ヒストグラム・段別時間 -------------------------------------------------
def test_histogram_json_shape_is_fixed():
    hist = measure.empty_hist(measure.BATCH_HIST_BUCKETS)
    measure.bump_hist(hist, "ok", "4")
    measure.bump_hist(hist, "ok", "4")
    measure.bump_hist(hist, "failed", "8")
    assert hist == {"ok": {"4": 2}, "failed": {"8": 1}}
    merged = measure.empty_hist(measure.BATCH_HIST_BUCKETS)
    measure.merge_hist(merged, hist)
    assert json.loads(json.dumps(merged)) == merged
    assert measure.shape_key((4, 3, 448, 448)) == "4x3x448x448"


def test_stage_timer_reports_count_average_and_max():
    timer = measure.StageTimer(prefix="stack_")
    timer.add("dummy", 0.2)
    timer.add("dummy", 0.4)
    stats = timer.as_stats()
    assert stats["stack_dummy_s"] == approx(0.6)
    assert stats["stack_dummy_n"] == 2
    assert stats["stack_dummy_avg_s"] == approx(0.3)
    assert stats["stack_dummy_max_s"] == approx(0.4)


# --- 環境メタデータ ---------------------------------------------------------
def test_environment_metadata_shape_and_physical_cores_rule():
    env = measure.collect_environment()
    for key in ("os", "machine", "python", "ram_mb", "logical_cpu", "physical_cpu",
                "physical_cpu_source", "affinity_cpu", "cpu_model", "numpy", "pillow",
                "onnxruntime", "providers", "gpu", "session_create_s", "warmup_s"):
        assert key in env, key
    # 物理コア数は「論理コアの半分」で代用しない（取得不能なら None）。
    if env["physical_cpu"] is None:
        assert env["physical_cpu_source"] == "unavailable"
    else:
        assert "logical" not in env["physical_cpu_source"]
        assert env["physical_cpu"] >= 1
    # セッション生成・ウォームアップは計測区間外として別キー（既定は未設定）。
    assert env["session_create_s"] is None and env["warmup_s"] is None


def test_fixture_metadata_layers_and_augmentation_cap(tmp_path):
    pil = _pil()
    plain = tmp_path / "plain.jpg"
    pil.new("RGB", (40, 20)).save(plain, format="JPEG")
    alpha = tmp_path / "alpha.png"
    pil.new("RGBA", (10, 10)).save(alpha, format="PNG")
    rotated = tmp_path / "rot.jpg"
    image = pil.new("RGB", (30, 10))
    exif = image.getexif()
    exif[274] = 6
    image.save(rotated, format="JPEG", exif=exif)

    meta = measure.collect_fixture_metadata([plain, alpha, rotated])
    assert meta["count"] == 3
    assert meta["formats"] == {"JPEG": 2, "PNG": 1}
    assert meta["alpha"] == 1
    assert meta["exif_rotated"] == 1
    assert meta["pixels_median"] == 300
    assert meta["pixels_max"] == 800
    assert meta.get("unmeasured") is not True

    augmented = {alpha, rotated}
    capped = measure.collect_fixture_metadata([plain, alpha, rotated], augmented=augmented)
    assert capped["augmented"] == 2
    assert capped["augmented_ratio"] == approx(round(2 / 3, 4))
    assert capped["unmeasured"] is True
    assert capped["unmeasured_reason"] == "augmentation_ratio"
    # 増強分は層別判定から除外して別に数える。
    assert capped["originals"]["formats"] == {"JPEG": 1}


# --- チェックポイント -------------------------------------------------------
def _keys(**overrides: Any):
    base: dict[str, Any] = {
        "engine_version": "0.2.1", "commit": "abc123", "model_fingerprint": "m",
        "fixture_fingerprint": "f",
        "env_summary": {"os": "linux", "python": "3.12",
                        "session_create_s": 1.0, "warmup_s": 0.5},
        "order": ["a", "b"], "grouping": {"a": "g1", "b": "g2"},
    }
    base.update(overrides)
    return measure.resume_key(**base)


def test_checkpoint_rejects_mismatched_identity():
    stored = _keys()
    assert measure.checkpoint_mismatches(stored, _keys()) == []
    reasons = measure.checkpoint_mismatches(stored, _keys(commit="deadbeef"))
    assert "commit differs" in reasons
    reasons = measure.checkpoint_mismatches(stored, _keys(model_fingerprint="m2"))
    assert "model_fingerprint differs" in reasons
    reasons = measure.checkpoint_mismatches(stored, _keys(fixture_fingerprint="f2"))
    assert "fixture_fingerprint differs" in reasons
    reasons = measure.checkpoint_mismatches(stored, _keys(engine_version="0.3.0"))
    assert "engine_version differs" in reasons


def test_checkpoint_env_tolerance_and_condition_fingerprint():
    stored = _keys()
    near = _keys(env_summary={"os": "linux", "python": "3.12",
                              "session_create_s": 1.1, "warmup_s": 0.51})
    assert measure.checkpoint_mismatches(stored, near) == []
    far = _keys(env_summary={"os": "linux", "python": "3.12",
                             "session_create_s": 3.0, "warmup_s": 0.5})
    assert "env.session_create_s differs" in measure.checkpoint_mismatches(stored, far)
    changed = _keys()
    changed["condition_fingerprint"] = "x"
    other = _keys()
    other["condition_fingerprint"] = "y"
    assert "condition_fingerprint differs" in measure.checkpoint_mismatches(changed, other)


def test_condition_fingerprint_covers_every_listed_field():
    base: dict[str, Any] = {
        "batch": 1, "workers": 2, "provider": "cuda", "onnx_threads": 0,
        "warmup": 1, "iterations": 3,
        "thresholds": {"general": 0.3}, "max_tags": {"general": 10},
        "model_config_fingerprint": "mc", "tags_csv_fingerprint": "tc",
        "effective_provider": "cuda", "budget_bytes": 1024,
        "provisional_limits": {"general": 10}, "provider_options": {"x": 1},
    }
    fingerprint = measure.condition_fingerprint(**base)
    for field, value in (("batch", 2), ("workers", 1), ("provider", "directml"),
                         ("onnx_threads", 2), ("warmup", 2), ("iterations", 1),
                         ("thresholds", {"general": 0.4}), ("max_tags", {"general": 4}),
                         ("model_config_fingerprint", "mc2"),
                         ("tags_csv_fingerprint", "tc2"),
                         ("effective_provider", "cpu"), ("budget_bytes", 2048),
                         ("provisional_limits", {"general": 4}),
                         ("provider_options", {"x": 2})):
        changed: dict[str, Any] = dict(base)
        changed[field] = value
        assert measure.condition_fingerprint(**changed) != fingerprint, field


def test_split_grouping_rules():
    assert measure.split_grouping_ok({"a": "g", "b": "g"}, ["a", "b"])[0] is True
    assert measure.split_grouping_ok({"a": "g", "b": "h"}, ["a", "b"])[0] is True
    ok, reason = measure.split_grouping_ok({"a": "g", "b": "g"}, ["a"])
    assert ok is False and "cover different" in reason
    ok, reason = measure.split_grouping_ok({"a": "g"}, ["a", "a"])
    assert ok is False and "duplicates" in reason


# --- provider 三値 ---------------------------------------------------------
def test_provider_tristate_classification_and_cells():
    assert measure.classify_provider_tristate("DmlExecutionProvider") == "directml"
    assert measure.classify_provider_tristate("cuda") == "cuda"
    assert measure.classify_provider_tristate("CPUExecutionProvider") == "cpu"
    # 不明な値は CPU へ寄せない（未計測）。
    assert measure.classify_provider_tristate(None) is None
    assert measure.classify_provider_tristate("weird") is None
    assert measure.provider_cell("directml") == "directml"
    assert measure.provider_cell("directml", mixed=True) is None
    assert measure.provider_cell("weird") is None


def test_provider_mixing_detection_rejects_cpu_nodes_in_gpu_cell():
    # 正常な GPU セッションは [GPU, CPU] の候補列になる（CPU はフォールバック先）。
    # 「CPU が列にある」だけでは混成としない。
    normal = measure.node_assignment(["DmlExecutionProvider", "CPUExecutionProvider"])
    assert normal["mixed"] is False
    assert measure.detect_provider_mixing("directml", "DmlExecutionProvider", normal) == []
    # 実効 provider が CPU なのに GPU クラスが同居している場合は混成扱い。
    degraded = measure.node_assignment(["CPUExecutionProvider", "DmlExecutionProvider"])
    assert degraded["mixed"] is True
    issues = measure.detect_provider_mixing("directml", "CPUExecutionProvider", degraded)
    assert any("mixed execution" in issue for issue in issues)
    # 異なる GPU クラスの同居も混成。
    two_gpu = measure.node_assignment(["CUDAExecutionProvider", "DmlExecutionProvider"])
    assert two_gpu["mixed"] is True
    # 複数 GPU 種別を要求していない場合の混成検出。
    issues = measure.detect_provider_mixing("cuda", "CUDAExecutionProvider", two_gpu)
    assert any("unexpected gpu class" in issue for issue in issues)
    mismatch = measure.detect_provider_mixing("cuda", "CPUExecutionProvider", normal)
    assert any("expected cuda" in issue for issue in mismatch)
    # auto は特定 provider を要求していない（誤報しない）。
    assert measure.detect_provider_mixing("auto", "CUDAExecutionProvider", normal) == []


def test_directml_result_never_goes_into_the_cuda_cell():
    decision = measure.freeze_decision(cell=measure.provider_cell("directml"),
                                       self_agreement=0.999, legacy_ratio=0.99,
                                       legacy_threshold=0.97)
    assert decision["write"] is True
    assert measure.provider_cell("directml") != measure.provider_cell("cuda")
    unstable = measure.freeze_decision(cell="cuda", self_agreement=0.9,
                                       legacy_ratio=0.99, legacy_threshold=0.97)
    assert unstable == {"write": False, "unmeasured": True,
                        "reason": unstable["reason"]}
    assert unstable["unmeasured"] is True


# --- 時間予算 ---------------------------------------------------------------
def test_budget_estimate_includes_process_session_and_warmup():
    condition = SimpleNamespace(key="c", provider="cpu", workers=1, batch=1, iterations=1)
    estimate = measure.estimate_run_seconds([condition], fixture_count=4, per_image_s=0.1)
    assert estimate >= (measure.CHILD_STARTUP_S + measure.SESSION_CREATE_S
                        + measure.WARMUP_PER_ITERATION_S * 4)


def test_condition_plan_marks_dropped_conditions_unmeasured():
    def condition(provider, workers, batch):
        return SimpleNamespace(key=f"{provider}-{workers}-{batch}", provider=provider,
                               workers=workers, batch=batch)

    conditions = [condition("cpu", 1, 1), condition("cpu", 4, 1), condition("cpu", 1, 8),
                  condition("cpu", 2, 2)]
    plan = measure.plan_conditions(conditions, budget_s=3.5, estimate=lambda c: 1.0)
    assert plan.within_budget is True
    assert plan.dropped
    assert plan.as_dict()["dropped_unmeasured"]
    # 必須セルだけで予算超過なら、黙って落とさず未計測として扱う。
    over = measure.plan_conditions(conditions, budget_s=1.0, estimate=lambda c: 1.0)
    assert over.within_budget is False
    assert set(plan.as_dict()["scheduled"]) >= {"cpu-1-1", "cpu-4-1", "cpu-1-8"}


def test_plan_reduces_iterations_before_dropping_conditions():
    from tagger_engine.bench import Condition

    conditions = [Condition(iterations=4), Condition(workers=2, iterations=4)]
    plan = measure.plan_conditions(
        conditions, budget_s=3.0,
        estimate=lambda c: 1.0 if c.iterations == 1 else 3.0)
    assert plan.within_budget is True
    assert plan.as_dict()["dropped_unmeasured"] == []
    assert plan.estimated_s == 2.0
    tighter = measure.plan_conditions(
        conditions, budget_s=1.5, estimate=lambda c: 1.0)
    assert tighter.within_budget is True
    assert tighter.as_dict()["dropped_unmeasured"] == ["cpu-b1-w2"]


def test_version_ownership_policy_marks_mismatch_unmeasured():
    policy = measure.version_mismatch_policy()
    assert policy["rule"] == "exact" and policy["on_mismatch"] == "unmeasured"
    full = {"numpy": "2.0", "pillow": "10", "onnxruntime": "1.23.0"}
    assert measure.version_compatibility(full, dict(full)) == []
    problems = measure.version_compatibility(full, {**full, "numpy": "2.1",
                                                    "onnxruntime": "1.24.0"})
    assert any("numpy" in problem for problem in problems)
    assert any("onnxruntime" in problem for problem in problems)
    assert not any("pillow" in problem for problem in problems)
    # 片側でもキーが欠けたら検証不能（素通りさせない）。
    incomplete = {"numpy": "2.0", "pillow": "10"}
    for left, right in ((incomplete, dict(incomplete)),
                        (dict(full), incomplete),
                        (incomplete, dict(full)),
                        ({}, {})):
        reported = measure.version_compatibility(left, right)
        assert any("cannot be verified" in problem for problem in reported), (left, right)


def test_physical_cores_dedupe_per_package(monkeypatch):
    """Linux の物理コア数は physical id ごとに 1 回だけ数える（論理 CPU 倍しない）。"""
    block = ("processor\t: {n}\nphysical id\t: {pkg}\ncpu cores\t: 4\n\n")
    text = "".join(block.format(n=i, pkg=0 if i < 8 else 1) for i in range(16))

    real_read = Path.read_text

    def fake_read(self, *args, **kwargs):
        # Windows の Path は区切りが違うので正規化して比べる。
        if str(self).replace("\\", "/") == "/proc/cpuinfo":
            return text
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read)
    monkeypatch.setattr(measure.sys, "platform", type("P", (), {"startswith": lambda self, p: p == "linux"})())
    count, source = measure.physical_core_count()
    assert count == 8  # 2 ソケット × 4 コア
    assert source == "proc_cpuinfo_physical_id_x_cpu_cores"


def test_fixture_fingerprint_detects_content_changes(tmp_path):
    from tagger_engine.core import Image

    assert Image is not None
    first = tmp_path / "a.png"
    Image.new("RGB", (4, 4), (1, 1, 1)).save(first)
    before = measure.fixture_fingerprint([first], root=tmp_path)
    assert before != measure.fixture_fingerprint([tmp_path / "b.png"], root=tmp_path)
    Image.new("RGB", (4, 4), (2, 2, 2)).save(first)  # 同名・同サイズで内容だけ違う
    after = measure.fixture_fingerprint([first], root=tmp_path)
    assert after != before


def test_compare_legacy_counts_score_and_status_differences():
    legacy = {"results": {"a.jpg": {"tags": ["x"], "scores": {"x": 0.9}, "status": "written"}}}
    same = {"results": {"a.jpg": {"tags": ["x"], "scores": {"x": 0.9}, "status": "written"}}}
    assert measure.compare_legacy(legacy, same)["agreement"] == 1.0
    # タグ集合が同じでもスコアが違えば不一致。
    score_changed = {"results": {"a.jpg": {"tags": ["x"], "scores": {"x": 0.5},
                                           "status": "written"}}}
    diff = measure.compare_legacy(legacy, score_changed)
    assert diff["agreement"] == 0.0 and diff["score_diff"] == 1
    # 状態の差も数える。
    status_changed = {"results": {"a.jpg": {"tags": ["x"], "scores": {"x": 0.9},
                                            "status": "error"}}}
    assert measure.compare_legacy(legacy, status_changed)["status_diff"] == 1
    # 対象 0 件は未計測（1.0 にしない）。
    assert measure.compare_legacy({}, {})["agreement"] is None


def test_plan_reduction_trigger_includes_the_fixed_cost():
    from tagger_engine.bench import Condition

    conditions = [Condition(iterations=4), Condition(workers=4, iterations=4)]
    fixed = 3.0
    def marginal_high(c):
        return 3.0 if c.iterations > 1 else 1.0
    # 固定費を含めないと「削減すれば収まる」が落ちる予算。
    plan = measure.plan_conditions(conditions, budget_s=6.0, fixed_s=fixed,
                                   estimate=marginal_high)
    assert plan.within_budget is True
    assert plan.as_dict()["dropped_unmeasured"] == []
    assert plan.estimated_s == 5.0  # 固定 3 + 条件 1+1（反復削減後）


def test_warmup_estimate_is_divided_by_workers():
    from tagger_engine.bench import Condition

    single = measure.estimate_condition_seconds(Condition(warmup=2, workers=1),
                                               fixture_count=10, per_image_s=0.1)
    parallel = measure.estimate_condition_seconds(Condition(warmup=2, workers=4),
                                                 fixture_count=10, per_image_s=0.1)
    assert parallel < single


def test_estimate_and_plan_count_fixed_cost_once():
    from tagger_engine.bench import Condition

    conditions = [Condition(), Condition(workers=4), Condition(workers=8)]
    fixed = measure.estimate_fixed_seconds(fixture_count=10)
    total = measure.estimate_run_seconds(conditions, fixture_count=10)
    per_condition = sum(measure.estimate_condition_seconds(c, fixture_count=10)
                        for c in conditions)
    assert total == approx(fixed + per_condition)
    plan = measure.plan_conditions(
        conditions, budget_s=total + 1, fixed_s=fixed,
        estimate=lambda c: measure.estimate_condition_seconds(c, fixture_count=10))
    assert plan.fixed_s == approx(fixed)
    assert plan.estimated_s == approx(total)
    # ウォームアップは条件の周辺費用に入る（0 回と 2 回で差が出る）。
    assert measure.estimate_condition_seconds(
        Condition(warmup=2), fixture_count=10) > measure.estimate_condition_seconds(
        Condition(warmup=0), fixture_count=10)


# --- legacy 比較契約 --------------------------------------------------------
def test_legacy_payload_validation():
    good = {
        "schema": measure.LEGACY_SCHEMA_VERSION, "engine_version": "0.2.1", "commit": "abc",
        "settings_fingerprint": "s", "fixture_fingerprint": "f", "provider": "directml",
        "results": {}, "generated_by": "app",
    }
    assert measure.validate_legacy_payload(good) == []
    problems = measure.validate_legacy_payload({"schema": 99})
    assert any("missing engine_version" in problem for problem in problems)
    assert any("schema" in problem for problem in problems)
    bad_provider = dict(good, provider="gpu")
    assert any("provider" in problem for problem in measure.validate_legacy_payload(bad_provider))


def test_agreement_gate_marks_unstable_as_unmeasured():
    assert measure.effective_agreement_gate(0.999)["gate"] == approx(0.99)
    unstable = measure.effective_agreement_gate(0.9)
    assert unstable["gate"] is None and unstable["unmeasured"] is True


def test_compare_legacy_buckets_and_warmup_symmetry():
    legacy = {"results": {"a.jpg": {"tags": ["x"], "scores": {"x": 0.9}},
                          "b.jpg": {"tags": ["y"], "scores": {"y": 0.8}}}}
    current = {"results": {"a.jpg": {"tags": ["x"], "scores": {"x": 0.9}},
                           "b.jpg": {"tags": ["y", "z"], "scores": {"y": 0.8, "z": 0.7}}}}
    diff = measure.compare_legacy(legacy, current)
    assert diff["files"] == 2
    assert diff["agreement"] == approx(0.5)
    assert diff["tag_set_diff"] == 1
    assert diff["threshold_cross"] == 1
    assert measure.warmup_symmetry(legacy_warmup=1, pipeline_warmup=1,
                                   legacy_order=["a"], pipeline_order=["a"]) == []
    assert measure.warmup_symmetry(legacy_warmup=2, pipeline_warmup=1,
                                   legacy_order=["a"], pipeline_order=["b"])


# --- エンジン stats（内側の単独記録） ---------------------------------------
class _StubSession:
    def __init__(self, *, fail: bool = False, rows: int = 2, cols: int = 2):
        self.fail = fail
        self.rows = rows
        self.cols = cols

    def run(self, output_names, input_feed):
        if self.fail:
            raise RuntimeError("session exploded")
        batch = input_feed["input"]
        rows = int(batch.shape[0])
        return [np.full((rows, self.cols), 0.5, dtype=np.float64)]


def _bare_tagger(*, fail: bool = False, fixed_dim=None, cols: int = 2) -> OnnxTagger:
    tagger = object.__new__(OnnxTagger)
    tagger.tags = [TagMeta(name=f"t{index}", category=TagCategory.GENERAL) for index in range(cols)]
    tagger._build_tag_arrays()
    tagger.session = _StubSession(fail=fail, cols=cols)
    tagger.input_name = "input"
    tagger.output_name = "output"
    tagger.inference_config = InferenceConfig(output_activation="none")
    tagger.input_batch_dim = fixed_dim
    return tagger


def _prepared(count: int = 2) -> list:
    return [PreparedItem(tensor=np.zeros((3, 2, 2), dtype=np.float32), nbytes=48)
            for _ in range(count)]


def test_infer_prepared_records_stats_once():
    tagger = _bare_tagger()
    stats: dict = {}
    results = tagger.infer_prepared(_prepared(), stats=stats)
    assert len(results) == 2
    assert stats["infer_calls"] == 1
    assert stats.get("infer_failed_calls", True)
    assert stats["inference_s"] == approx(
        float(stats.get("stack_s", 0.0)) + float(stats.get("session_run_s", 0.0)), abs=1e-6)
    assert stats["postprocess_s"] == approx(
        float(stats.get("activate_s", 0.0)) + float(stats.get("select_s", 0.0)), abs=1e-6)
    # 二重計上していないこと: 1 回の呼び出しの合計は段の合計と一致する。
    total_core = (float(stats["stack_s"]) + float(stats["session_run_s"])
                  + float(stats["activate_s"]) + float(stats["select_s"]))
    assert stats["inference_s"] + stats["postprocess_s"] == approx(total_core)
    assert stats["batch_hist"]["ok"] == {"2": 1}
    assert stats["shape_hist"]["real"] == {"2x3x2x2": 2}


def test_infer_prepared_records_failure_partial_times_without_double_count():
    tagger = _bare_tagger(fail=True)
    stats: dict = {}
    _raises(RuntimeError, lambda: tagger.infer_prepared(_prepared(), stats=stats))
    assert stats["infer_calls"] == 1
    assert stats["infer_failed_calls"] == 1
    assert stats["batch_hist"]["failed"] == {"2": 1}
    assert "stack_s" in stats  # 失敗時も部分時間を finally 的に残す
    assert stats["inference_s"] == approx(
        float(stats.get("stack_s", 0.0)) + float(stats.get("session_run_s", 0.0)), abs=1e-6)


def test_infer_prepared_records_the_failing_stage_time():
    """session.run が時間を食ってから失敗しても、その段の時間が残る。"""
    import time as _time

    class _SlowFailSession:
        def run(self, output_names, input_feed):
            _time.sleep(0.005)
            raise RuntimeError("session exploded")

    tagger = _bare_tagger()
    tagger.session = _SlowFailSession()
    stats: dict = {}
    _raises(RuntimeError, lambda: tagger.infer_prepared(_prepared(), stats=stats))
    assert stats["session_run_s"] > 0.0
    assert stats["inference_s"] >= stats["session_run_s"]
    assert stats["infer_failed_calls"] == 1


def test_infer_prepared_counts_padded_rows_separately():
    tagger = _bare_tagger(fixed_dim=4)
    stats: dict = {}
    tagger.infer_prepared(_prepared(2), stats=stats)
    assert stats["shape_hist"]["real"] == {"4x3x2x2": 2}
    assert stats["shape_hist"]["padded"] == {"4x3x2x2": 2}


# --- パイプライン stats とバジェット ---------------------------------------
def _paths(tmp_path: Path, names):
    out = []
    for name in names:
        path = tmp_path / name
        path.write_bytes(b"x")
        out.append(path)
    return out


def _hooks() -> PipelineHooks:
    def write_fn(ctx, tag_result, account):
        change = SimpleNamespace(path=ctx.output_path, was_append=False)
        account(change)
        return "written", change

    return PipelineHooks(
        output_path_for=lambda p: Path(str(p)[:-3] + "txt"),
        relative_path_for=lambda p: Path(p.name),
        exists_fn=lambda p: False,
        write_fn=write_fn,
        mode="overwrite",
    )


class _PipelineTagger:
    """パイプライン要件を満たす最小フェイク（core の記録を模す）。"""

    def __init__(self, *, probe_error: str | None = None):
        self.session = object()
        self.inference_config = SimpleNamespace(input_size=8, extra_inputs=())
        self.tags = [TagMeta(name="t0", category=TagCategory.GENERAL)]
        self.tag_meta_lookup = {}
        self.effective_provider = "CPUExecutionProvider"
        self.input_batch_dim = None
        self.unsupported_reason = None
        self.probe_error = probe_error

    def prepare_one(self, image_path):
        return PreparedItem(tensor=np.zeros((3, 2, 2), dtype=np.float32), nbytes=48)

    def infer_prepared(self, items, thresholds=None, max_tags=None, stats=None):
        if stats is not None:
            stats["infer_calls"] = int(stats.get("infer_calls", 0)) + 1
            stats["inference_s"] = float(stats.get("inference_s", 0.0)) + 0.001
        return [tagger_engine.TagResult(tags=[]) for _ in items]

    def infer_prepared_scores(self, items):
        return np.zeros((len(items), 1), dtype=np.float64)


class _BudgetTagger(_PipelineTagger):
    """二段入口（probe → prepare_probed）を持つフェイク。"""

    def __init__(self, *, probe_error: str | None = None, estimate: int = 100,
                 pixel_budget_bytes: int = 10_000):
        super().__init__(probe_error=probe_error)
        self.estimate = estimate
        self.pixel_budget_bytes = pixel_budget_bytes
        self.probed: list = []
        self.prepared_from_probe: list = []

    def probe_one(self, image_path):
        self.probed.append(image_path)
        error = self.probe_error
        return SimpleNamespace(path=Path(image_path), error_kind="load" if error else None,
                               error=error, estimate_bytes=self.estimate,
                               identity_ok=lambda: True)

    def prepare_probed(self, header):
        self.prepared_from_probe.append(header.path)
        return self.prepare_one(header.path)


def test_pipeline_stats_include_coordinator_and_depth(tmp_path):
    paths = _paths(tmp_path, ["a_0.png", "b_1.png"])
    stats: dict = {}
    run_tagging(_PipelineTagger(), paths, thresholds={}, max_tags={},
                batch_setting=1, workers_setting=1, hooks=_hooks(), stats=stats)
    assert stats["infer_calls"] == 2
    assert "coordinator_total_s" in stats
    for state in measure.COORDINATOR_STATES:
        assert measure.stats_totals_key(state) in stats, state
    assert stats["queue_depth_max"] >= 1
    total = sum(stats[measure.stats_totals_key(s)] for s in measure.COORDINATOR_STATES)
    assert total == approx(stats["coordinator_total_s"], abs=measure.RESIDUAL_TOLERANCE_S)
    # 外側が inference_s を足していないこと（内側の記録だけ）。
    assert stats["inference_s"] == approx(0.002)


def test_coordinator_subset_timers_stay_within_the_wait_and_inference_states(tmp_path):
    paths = _paths(tmp_path, ["a_0.png", "b_1.png"])
    stats: dict = {}
    run_tagging(_PipelineTagger(), paths, thresholds={}, max_tags={},
                batch_setting=1, workers_setting=1, hooks=_hooks(), stats=stats)
    assert stats["head_blocked_s"] <= stats["coordinator_wait_s"] + 1e-6
    assert stats["budget_wait_s"] <= stats["coordinator_wait_s"] + 1e-6
    # 後処理は inference から分離した独立の排他状態として出る。
    assert "coordinator_postprocess_s" in stats
    assert stats["coordinator_postprocess_s"] == approx(
        float(stats.get("postprocess_s", 0.0)), abs=0.005)
    assert stats["coordinator_postprocess_s"] <= stats["coordinator_total_s"]


def test_two_stage_budget_is_used_and_fully_released(tmp_path):
    paths = _paths(tmp_path, ["a_0.png", "b_1.png"])
    tagger = _BudgetTagger(estimate=4000, pixel_budget_bytes=8000)
    stats: dict = {}
    result = run_tagging(tagger, paths, thresholds={}, max_tags={},
                         batch_setting=1, workers_setting=1, hooks=_hooks(), stats=stats)
    assert result.written == 2
    assert tagger.probed and tagger.prepared_from_probe  # 二段入口が使われた
    assert stats["pixel_budget_acquired"] >= 2
    assert stats["pixel_budget_released"] >= 2
    assert stats["pixel_budget_leaked_bytes"] == 0


def test_budget_oversize_single_item_runs_alone(tmp_path):
    paths = _paths(tmp_path, ["a_0.png"])
    tagger = _BudgetTagger(estimate=50_000, pixel_budget_bytes=10_000)
    stats: dict = {}
    result = run_tagging(tagger, paths, thresholds={}, max_tags={},
                         batch_setting=1, workers_setting=1, hooks=_hooks(), stats=stats)
    assert result.written == 1
    assert stats["pixel_budget_oversize"] >= 1
    assert stats["pixel_budget_leaked_bytes"] == 0


def test_header_probe_failure_becomes_a_load_error_item(tmp_path):
    paths = _paths(tmp_path, ["a_0.png"])
    tagger = _BudgetTagger(probe_error="OSError: broken header")
    result = run_tagging(tagger, paths, thresholds={}, max_tags={},
                         batch_setting=1, workers_setting=1, hooks=_hooks(), stats={})
    # ヘッダ失敗は load エラー → 最終状態は corrupt（経路で分かれない）。
    assert [item.status for item in result.items] == ["corrupt"]
    assert result.errors == 1
    assert tagger.prepared_from_probe == []  # デコードまで進まない


def test_oversize_head_blocks_small_followers_then_all_complete(tmp_path):
    """先頭が単体超過・後続が小さい競合条件でも、単独実行→解放→続行で完了する。"""
    paths = _paths(tmp_path, ["big_0.png", "small_1.png", "small_2.png"])

    class _MixedBudgetTagger(_BudgetTagger):
        def probe_one(self, image_path):
            self.probed.append(image_path)
            big = Path(image_path).name.startswith("big")
            return SimpleNamespace(path=Path(image_path), error_kind=None, error=None,
                                   estimate_bytes=50_000 if big else 1_000,
                                   identity_ok=lambda: True)

    tagger = _MixedBudgetTagger(pixel_budget_bytes=10_000)
    stats: dict = {}
    result = run_tagging(tagger, paths, thresholds={}, max_tags={},
                         batch_setting=1, workers_setting=2, hooks=_hooks(), stats=stats)
    assert result.written == 3
    assert stats["pixel_budget_oversize"] >= 1
    assert stats["pixel_budget_leaked_bytes"] == 0
    assert stats["pixel_budget_acquired"] >= 3


def test_budget_leak_is_detected_when_a_release_path_is_missing(tmp_path, monkeypatch):
    """安全解放の前に測るため、解放し忘れた取得分は leaked として出る。"""
    paths = _paths(tmp_path, ["a_0.png"])
    tagger = _BudgetTagger(estimate=1000, pixel_budget_bytes=10_000)
    original = budget_mod.MemoryBudget.release

    def skipping_release(self, nbytes):
        # 1 回目の解放だけ落とす（pipeline 側の解除は変えずに漏れを注入）。
        if not getattr(self, "_skipped_once", False):
            self._skipped_once = True
            return
        return original(self, nbytes)

    monkeypatch.setattr(budget_mod.MemoryBudget, "release", skipping_release)
    stats: dict = {}
    run_tagging(tagger, paths, thresholds={}, max_tags={},
                batch_setting=1, workers_setting=1, hooks=_hooks(), stats=stats)
    assert stats["pixel_budget_leaked_bytes"] >= 1000


def test_stop_releases_budget_without_leak(tmp_path):
    paths = _paths(tmp_path, ["a_0.png", "b_1.png", "c_2.png"])
    tagger = _BudgetTagger(estimate=4000, pixel_budget_bytes=8000)
    stats: dict = {}
    state = {"stop": False}
    run_tagging(tagger, paths, thresholds={}, max_tags={},
                batch_setting=1, workers_setting=1, hooks=_hooks(), stats=stats,
                progress_cb=lambda done, total: state.__setitem__("stop", True),
                stop_checker=lambda: state["stop"])
    assert stats["pixel_budget_leaked_bytes"] == 0


def test_partial_pipeline_interface_is_not_silently_serialized(tmp_path):
    # prepare_one は呼べるが必須属性を欠くタガー（直列へ静かに落ちてはいけない）。
    broken = SimpleNamespace(
        session=object(),
        inference_config=SimpleNamespace(input_size=8, extra_inputs=()),
        tags=[],
        effective_provider="CPUExecutionProvider",
        input_batch_dim=None,
        unsupported_reason=None,
        prepare_one=lambda image_path: PreparedItem(
            tensor=np.zeros((3, 2, 2), dtype=np.float32), nbytes=48),
        infer_prepared_scores=lambda items: np.zeros((len(items), 1), dtype=np.float64),
    )
    paths = _paths(tmp_path, ["a_0.png"])
    error = _raises(TypeError, lambda: run_tagging(
        broken, paths, thresholds={}, max_tags={}, hooks=_hooks()))
    assert "refusing to fall back" in str(error)

    real = tmp_path / "real.png"
    _pil().new("RGB", (4, 4)).save(real)
    serial = SimpleNamespace(
        prepare_one=None,
        infer_batch=lambda images, thresholds=None, max_tags=None: [
            tagger_engine.TagResult(tags=[]) for _ in images],
    )
    result = run_tagging(serial, [real], thresholds={}, max_tags={}, hooks=_hooks())
    assert result.written == 1


def test_probe_and_fixture_metadata_treat_decompression_bomb_as_load_error(tmp_path):
    """Pillow の DecompressionBombError も 1 件の load エラー（全体を落とさない）。"""
    from tagger_engine.core import Image

    assert Image is not None
    path = tmp_path / "bomb.png"
    Image.new("RGB", (64, 64)).save(path)
    original = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = 64  # 64x64=4096 画素が上限超えになる
        header = budget_mod.probe_image(path)
        assert header.error_kind == "load"
        assert "DecompressionBombError" in (header.error or "")
        metadata = measure.collect_fixture_metadata([path])
        assert metadata["unreadable"] == 1
        assert metadata["count"] == 1
    finally:
        Image.MAX_IMAGE_PIXELS = original


def test_entry_signature_edge_cases_fail_loudly(tmp_path):
    """引数ゼロ・キーワード専用必須・thresholds 等の欠落・signature 不能を弾く。"""
    paths = _paths(tmp_path, ["a_0.png"])

    base = {
        "session": object(),
        "inference_config": SimpleNamespace(input_size=8, extra_inputs=()),
        "tags": [], "tag_meta_lookup": {},
        "effective_provider": "CPUExecutionProvider",
        "input_batch_dim": None, "unsupported_reason": None,
    }

    def _tagger(**overrides):
        data = dict(base)
        data.update(overrides)
        return SimpleNamespace(**data)

    cases = {
        "zero-arg prepare_one": _tagger(
            prepare_one=lambda: PreparedItem(),
            infer_prepared=lambda items, thresholds=None, max_tags=None, stats=None: [],
            infer_prepared_scores=lambda items: np.zeros((len(items), 1))),
        "kw-only required scores": _tagger(
            prepare_one=lambda p: PreparedItem(),
            infer_prepared=lambda items, thresholds=None, max_tags=None, stats=None: [],
            infer_prepared_scores=lambda *, x: np.zeros((0, 1))),
        "infer_prepared without thresholds/max_tags": _tagger(
            prepare_one=lambda p: PreparedItem(),
            infer_prepared=lambda items, stats=None: [],
            infer_prepared_scores=lambda items: np.zeros((len(items), 1))),
    }
    for label, tagger in cases.items():
        error = _raises(TypeError, lambda t=tagger: run_tagging(
            t, paths, thresholds={}, max_tags={}, hooks=_hooks()))
        assert "refusing to fall back" in str(error), label

    # signature を取れない実装も明示失敗（compatible=False で直列へ落とさない）。
    tagger = cases["zero-arg prepare_one"]
    original = pipeline_mod.inspect.signature

    def broken_signature(func, *a, **k):
        raise ValueError("no signature")

    pipeline_mod.inspect.signature = broken_signature
    try:
        error = _raises(TypeError, lambda: run_tagging(
            tagger, paths, thresholds={}, max_tags={}, hooks=_hooks()))
    finally:
        pipeline_mod.inspect.signature = original
    assert "refusing to fall back" in str(error)


def test_partial_pipeline_signature_is_rejected_explicitly(tmp_path):
    """stats を受けない infer_prepared など、シグネチャだけ不完全なら明示失敗。"""

    class _BadSignature(_PipelineTagger):
        def infer_prepared(self, items, thresholds=None, max_tags=None):
            return [tagger_engine.TagResult(tags=[]) for _ in items]

    paths = _paths(tmp_path, ["a_0.png"])
    error = _raises(TypeError, lambda: run_tagging(
        _BadSignature(), paths, thresholds={}, max_tags={}, hooks=_hooks()))
    assert "refusing to fall back" in str(error)
    assert "stats" in str(error)


def _pipeline_for(tagger, paths, stats=None, stop_checker=None):
    from tagger_engine.pipeline import _TaggingPipeline

    return _TaggingPipeline(
        tagger=tagger, image_paths=paths, thresholds={}, max_tags={},
        batch_setting=1, workers_setting=1, onnx_threads_setting=0,
        hooks=_hooks(), progress_cb=None, stop_checker=stop_checker,
        failed_paths=None, stats=stats if stats is not None else {},
    )


def _done_future(result=None, *, cancel_result=True, error=None):
    import concurrent.futures

    fut = concurrent.futures.Future()
    if error is not None:
        fut.set_exception(error)
    else:
        fut.set_result(result)

    class _Fake(concurrent.futures.Future):
        def cancel(self, *a, **k):
            return cancel_result

    return _Fake()


def test_wait_window_subsets_are_recorded_even_when_collection_raises(tmp_path):
    """待ち窓の内数は例外で抜けても失われない（head_blocked / budget_wait）。"""
    paths = _paths(tmp_path, ["a_0.png", "b_1.png"])
    pipeline = _pipeline_for(_PipelineTagger(), paths)
    pipeline.clock.start()
    pipeline.prepared = {1: PreparedItem(tensor=np.zeros((3, 2, 2), dtype=np.float32), nbytes=48)}
    pipeline.head = 0  # 先頭は未準備、後続が準備済み＝head blocked
    pipeline._budget_waiting = True
    pipeline.futures = {0: _done_future()}

    def boom():
        raise RuntimeError("collection exploded")

    pipeline._collect_done = boom
    _raises(RuntimeError, pipeline._wait_some)
    stats = pipeline.clock.as_stats()
    assert stats["head_blocked_s"] > 0
    assert stats["budget_wait_s"] > 0


def test_cancel_that_fails_keeps_the_budget_until_teardown(tmp_path):
    """実行中で取り消せない future の予算は、その場で解放しない。"""
    paths = _paths(tmp_path, ["a_0.png"])
    tagger = _BudgetTagger(estimate=1000, pixel_budget_bytes=10_000)
    pipeline = _pipeline_for(tagger, paths, stop_checker=lambda: True)
    assert pipeline.budget is not None
    acquired, _ = pipeline.budget.try_acquire(1000)
    assert acquired
    pipeline.budget_held[0] = 1000
    pipeline.futures = {0: _done_future(cancel_result=False)}
    _raises(pipeline_mod._PipelineStop, pipeline._cancel_if_stopped)
    assert pipeline.budget_held.get(0) == 1000  # 解放していない
    pipeline.futures = {0: _done_future(cancel_result=True)}
    _raises(pipeline_mod._PipelineStop, pipeline._cancel_if_stopped)
    assert 0 not in pipeline.budget_held  # 取り消せたので解放する


def test_budget_leak_is_detected_for_both_release_failures(tmp_path, monkeypatch):
    """(a) 完了済みで未解放 (b) 解放呼び出し自体の欠落 の両方を漏れとして数える。"""
    # (a) 完了済みなのに解放記録が無いケース
    paths = _paths(tmp_path, ["a_0.png"])
    tagger = _BudgetTagger(estimate=1000, pixel_budget_bytes=10_000)
    original_release = budget_mod.MemoryBudget.release

    def unreleased_done(self, nbytes):
        # 予算側は減らすが、pipeline 側の解放記録は残す（= 未解放は budget_held に残る）
        original_release(self, nbytes)

    monkeypatch.setattr(budget_mod.MemoryBudget, "release", unreleased_done)
    original_pipeline_release = pipeline_mod._TaggingPipeline._release_budget
    monkeypatch.setattr(pipeline_mod._TaggingPipeline, "_release_budget",
                        lambda self, idx: None)  # 解放の記録そのものを止める
    stats: dict = {}
    run_tagging(tagger, paths, thresholds={}, max_tags={},
                batch_setting=1, workers_setting=1, hooks=_hooks(), stats=stats)
    assert stats["pixel_budget_leaked_bytes"] >= 1000
    monkeypatch.setattr(pipeline_mod._TaggingPipeline, "_release_budget", original_pipeline_release)


def test_stats_dict_reuse_does_not_mix_the_postprocess_subset(tmp_path):
    """stats dict を使い回しても coordinator_postprocess_s は今回分だけ。"""
    paths = _paths(tmp_path, ["a_0.png"])
    stats: dict = {"postprocess_s": 10.0}  # 前 run 分が残っている
    run_tagging(_PipelineTagger(), paths, thresholds={}, max_tags={},
                batch_setting=1, workers_setting=1, hooks=_hooks(), stats=stats)
    assert stats["coordinator_postprocess_s"] <= 1.0


def test_unknown_execution_provider_gets_no_cell(tmp_path, monkeypatch):
    """セッション列に未知 EP があれば cell を付けない（cuda セルへ入れない）。"""
    images = _paths(tmp_path, ["a.png"])
    from tagger_engine import bench

    tagger = SimpleNamespace(
        session=SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider", "WeirdEP"]),
        effective_provider="CUDAExecutionProvider", model_path=None)
    monkeypatch.setattr(bench.tagger_engine, "build_tagger",
                        lambda *a, **k: SimpleNamespace(kind="ok", tagger=tagger,
                                                        model_path=None))
    monkeypatch.setattr(bench.tagger_engine, "collect_tag_results",
                        lambda tagger_obj, paths, **kwargs: SimpleNamespace(
                            results=[tagger_engine.TagResult(tags=[]) for _ in paths],
                            statuses=[tagger_engine.ItemStatus(index=i, path=Path(p),
                                                               status="written")
                                      for i, p in enumerate(paths)],
                            written=len(paths), errors=0, effective_batch=1,
                            effective_workers=1))
    run = bench.run_condition(bench.Condition(), model_id="m", models_root=tmp_path,
                              images=images)
    assert run["contract"]["cell"] is None
    assert any("unknown" in issue.lower() for issue in run["contract"]["provider_issues"])


# --- バジェット単体 ---------------------------------------------------------
def test_memory_budget_state_transitions():
    b = budget_mod.MemoryBudget(1000)
    ok, oversize = b.try_acquire(600)
    assert (ok, oversize) == (True, False)
    assert b.try_acquire(600) == (False, False)  # 合計超過は取得しない
    assert b.reserved_bytes == 600
    big_ok, big_oversize = b.try_acquire(5000)  # 単体超過は他が空くまで待つ
    assert (big_ok, big_oversize) == (False, True)
    b.release(600)
    big_ok, big_oversize = b.try_acquire(5000)
    assert (big_ok, big_oversize) == (True, True)
    assert b.oversize_active is True
    assert b.try_acquire(100) == (False, False)  # 単独実行中は他を入れない
    b.release(1000)
    assert b.oversize_active is False
    assert b.reserved_bytes == 0


def test_probe_and_estimate_bytes():
    header = budget_mod.ImageHeader(path=Path("x"), format="PNG", mode="RGBA",
                                    width=100, height=50)
    estimate = budget_mod.estimate_decoded_bytes(width=100, height=50, mode="RGBA",
                                                 fmt="PNG", exif_rotation=False, alpha=True)
    assert estimate > 100 * 50 * 4
    assert header.identity_ok() is False  # 実在しないファイル
    assert budget_mod.resolve_budget_bytes(SimpleNamespace(pixel_budget_bytes=123)) == 123


def test_probe_image_reports_string_errors(tmp_path):
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    header = budget_mod.probe_image(broken)
    assert header.error_kind == "load"
    assert isinstance(header.error, str)
    assert "Error" in header.error


def test_prepare_probed_drops_traceback_references(tmp_path):
    tagger = _bare_tagger()
    header = budget_mod.probe_image(tmp_path / "missing.png")
    item = tagger.prepare_probed(header)
    assert item.error_kind == "load"
    assert item.error is not None
    assert item.error.__traceback__ is None
    assert isinstance(item.error.args[0], str)
