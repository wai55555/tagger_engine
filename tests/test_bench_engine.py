"""エンジン向けベンチ（S0）のテスト。

実モデルは使わず、公開 API をフェイクに差し替えて契約（ペイロード形状・
比較・再開拒否・条件計画）を固定する。実モデルでの最小実行は別途手順で行う。
"""
import json
from pathlib import Path
from types import SimpleNamespace

import tagger_engine
from tagger_engine import bench, measure
from tagger_engine.core import Image

ROOT = Path(__file__).resolve().parent.parent


def _pil():
    assert Image is not None
    return Image


def _write_images(directory: Path, count: int) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(count):
        path = directory / f"img_{index}.png"
        _pil().new("RGB", (8, 6)).save(path)
        paths.append(path)
    return paths


# --- 条件・fixture ----------------------------------------------------------
def test_parse_pairs_and_collect_images_limits():
    assert bench.parse_pairs("general=0.3,character=0.5") == {"general": 0.3, "character": 0.5}
    assert bench.parse_pairs(None) == {}
    assert bench.parse_pairs("general=10", cast=int) == {"general": 10}
    try:
        bench.parse_pairs("oops")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_collect_images_treats_limit_as_an_upper_bound(tmp_path):
    _write_images(tmp_path / "imgs", 5)
    found = bench.collect_images(tmp_path / "imgs", limit=3)
    assert len(found) == 3
    assert all(path.suffix == ".png" for path in found)
    # limit は上限（下限ではない）: 元画像が少なければ少ないまま。
    assert len(bench.collect_images(tmp_path / "imgs", limit=99)) == 5


# --- 実行（公開 API をフェイクに差し替え） ---------------------------------
def _fake_run(monkeypatch, *, effective="CPUExecutionProvider"):
    class _Session:
        def get_providers(self):
            return [effective]

    tagger = SimpleNamespace(session=_Session(), effective_provider=effective,
                             model_path=Path("model.onnx"))

    def fake_build(*args, **kwargs):
        return SimpleNamespace(kind="ok", tagger=tagger, model_path=Path("model.onnx"))

    def fake_collect(tagger_obj, images, **kwargs):
        stats = kwargs.get("stats")
        if stats is not None:
            stats["infer_calls"] = 1
        results = [tagger_engine.TagResult(tags=[]) for _ in images]
        statuses = [tagger_engine.ItemStatus(index=i, path=Path(p), status="written")
                    for i, p in enumerate(images)]
        return SimpleNamespace(results=results, statuses=statuses, written=len(images),
                               errors=0)

    monkeypatch.setattr(bench.tagger_engine, "build_tagger", fake_build)
    monkeypatch.setattr(bench.tagger_engine, "collect_tag_results", fake_collect)
    return tagger


def test_run_condition_shape_and_mixing_detection(tmp_path, monkeypatch):
    images = _write_images(tmp_path / "imgs", 2)
    _fake_run(monkeypatch)
    condition = bench.Condition(provider="cpu", batch=1, workers=1, warmup=0, iterations=2)
    run = bench.run_condition(condition, model_id="m", models_root=tmp_path, images=images)
    assert run["ok"] is True
    contract = run["contract"]
    assert contract["cell"] == "cpu"
    assert contract["provider_issues"] == []
    assert contract["self_agreement"] == 1.0
    assert len(contract["iterations"]) == 2
    assert sorted(contract["results"]) == [p.name for p in images]
    assert "stats_schema" in contract
    payload = bench.build_payload(condition, run, images=images, models_root=tmp_path,
                                  model_id="m", env_summary=measure.env_summary(run["environment"]),
                                  order=[condition.key], grouping={condition.key: condition.key})
    assert payload["schema"] == measure.S0_SCHEMA_VERSION
    path = tmp_path / "bench.json"
    bench.save_payload(payload, path)
    assert bench.load_payload(path)["schema"] == payload["schema"]


def test_run_condition_flags_cpu_fallback_as_mixing(tmp_path, monkeypatch):
    images = _write_images(tmp_path / "imgs", 1)
    _fake_run(monkeypatch, effective="CPUExecutionProvider")

    class _Mixed(SimpleNamespace):
        pass

    tagger = SimpleNamespace(session=SimpleNamespace(
        get_providers=lambda: ["DmlExecutionProvider", "CPUExecutionProvider"]),
        effective_provider="CPUExecutionProvider", model_path=Path("model.onnx"))
    monkeypatch.setattr(bench.tagger_engine, "build_tagger",
                        lambda *a, **k: SimpleNamespace(kind="ok", tagger=tagger,
                                                        model_path=Path("model.onnx")))
    condition = bench.Condition(provider="directml", iterations=1)
    run = bench.run_condition(condition, model_id="m", models_root=tmp_path, images=images)
    assert run["contract"]["cell"] is None  # 混成はセルに入れない
    assert any("cpu fallback" in issue for issue in run["contract"]["provider_issues"])


def test_run_condition_reports_build_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.tagger_engine, "build_tagger",
                        lambda *a, **k: SimpleNamespace(kind="missing", reason="no model",
                                                        tagger=None, model_path=None))
    run = bench.run_condition(bench.Condition(), model_id="m", models_root=tmp_path,
                              images=[tmp_path / "x.png"])
    assert run == {"ok": False, "kind": "missing", "reason": "no model"}


# --- 比較・再開 -------------------------------------------------------------
def _payload(condition_key="cpu-b1-w1", *, agreement=1.0, fingerprint="c1", fixture="f1",
             results=None, warmup=0.5):
    run = {"contract": {"condition_fingerprint": fingerprint, "self_agreement": agreement,
                        "results": results or {}}}
    return {
        "schema": measure.S0_SCHEMA_VERSION,
        "run": run,
        "resume_key": {
            "engine_version": "0.2.1", "commit": "abc",
            "model_fingerprint": "m", "fixture_fingerprint": fixture,
            "condition_schema": measure.CONDITION_SCHEMA_VERSION,
            "env_summary": {"os": "linux", "warmup_s": warmup},
            "order": [condition_key], "grouping": {condition_key: condition_key},
        },
    }


def test_resume_check_accepts_identical_and_rejects_changes():
    stored = _payload()
    ok, reasons = bench.resume_check(stored, _payload())
    assert ok is True and reasons == []
    ok, reasons = bench.resume_check(stored, _payload(fixture="f2"))
    assert ok is False and any("fixture_fingerprint" in reason for reason in reasons)
    ok, reasons = bench.resume_check(stored, _payload(fingerprint="c2"))
    assert ok is False and "condition_fingerprint differs" in reasons
    # 環境の時間は許容差で比べる（負荷・熱の差を吸収する）。
    ok, _ = bench.resume_check(stored, _payload(warmup=0.55))
    assert ok is True


def test_compare_reports_agreement_and_gate(tmp_path):
    legacy = {
        "schema": measure.LEGACY_SCHEMA_VERSION, "engine_version": "0.2.1", "commit": "abc",
        "settings_fingerprint": "s", "fixture_fingerprint": "f", "provider": "cpu",
        "generated_by": "app",
        "results": {"a.png": {"tags": ["x"], "scores": {"x": 0.9}}},
    }
    current = _payload(agreement=1.0, results={"a.png": {"tags": ["x"], "scores": {"x": 0.9}}})
    report = bench.compare(legacy, current)
    assert report["legacy_problems"] == []
    assert report["comparison"]["agreement"] == 1.0
    assert report["agreement_gate"]["gate"] == 0.99

    unstable = _payload(agreement=0.8, results={"a.png": {"tags": ["y"], "scores": {}}})
    report = bench.compare(legacy, unstable)
    assert report["comparison"]["agreement"] == 0.0
    assert report["agreement_gate"]["unmeasured"] is True


def test_plan_and_estimate_cli_paths(tmp_path, capsys):
    conditions = [
        {"provider": "cpu", "batch": 1, "workers": 1, "warmup": 1, "iterations": 1},
        {"provider": "cpu", "batch": 1, "workers": 8, "warmup": 1, "iterations": 1},
    ]
    path = tmp_path / "conditions.json"
    path.write_text(json.dumps(conditions), encoding="utf-8")
    code = bench.main(["plan", "--conditions", str(path), "--budget-min", "1",
                       "--fixture-count", "4"])
    out = json.loads(capsys.readouterr().out)
    assert out["within_budget"] is True
    assert code == 0
    estimate = measure.estimate_run_seconds(
        [bench.Condition()], fixture_count=4)
    assert estimate > 0


def test_run_cli_minimal_flow(tmp_path, monkeypatch, capsys):
    images = _write_images(tmp_path / "imgs", 2)
    _fake_run(monkeypatch)
    output = tmp_path / "out.json"
    legacy = tmp_path / "legacy.json"
    code = bench.main([
        "run", "--models-root", str(tmp_path), "--model-id", "m",
        "--images", str(tmp_path / "imgs"), "--limit", "2",
        "--provider", "cpu", "--batch", "1", "--workers", "1",
        "--warmup", "0", "--iterations", "1",
        "--output", str(output), "--write-legacy", str(legacy),
    ])
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] is True and summary["files"] == 2
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["fixture"]["count"] == 2
    legacy_payload = json.loads(legacy.read_text(encoding="utf-8"))
    assert measure.validate_legacy_payload(legacy_payload) == []
    assert len(images) == 2


def test_run_cli_rejects_over_budget(tmp_path, capsys):
    _write_images(tmp_path / "imgs", 2)
    code = bench.main([
        "run", "--models-root", str(tmp_path), "--model-id", "m",
        "--images", str(tmp_path / "imgs"), "--limit", "2",
        "--budget-min", "0.01",
    ])
    assert code == 2
    assert "budget" in capsys.readouterr().err
