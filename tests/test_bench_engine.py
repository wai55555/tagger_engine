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
                               errors=0, effective_batch=1, effective_workers=1)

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
    assert any("mixed execution" in issue for issue in run["contract"]["provider_issues"])


def test_run_condition_reports_build_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.tagger_engine, "build_tagger",
                        lambda *a, **k: SimpleNamespace(kind="missing", reason="no model",
                                                        tagger=None, model_path=None))
    run = bench.run_condition(bench.Condition(), model_id="m", models_root=tmp_path,
                              images=[tmp_path / "x.png"])
    assert run == {"ok": False, "kind": "missing", "reason": "no model"}


def test_run_condition_applies_onnx_threads(tmp_path, monkeypatch):
    """--onnx-threads はタガー構築と一括 API の両方へ実際に渡る。"""
    images = _write_images(tmp_path / "imgs", 1)
    captured: dict = {}

    def fake_build(*args, **kwargs):
        captured["build"] = kwargs
        return SimpleNamespace(kind="ok", tagger=SimpleNamespace(
            session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]),
            effective_provider="CPUExecutionProvider", model_path=Path("model.onnx")),
            model_path=Path("model.onnx"))

    def fake_collect(tagger_obj, paths, **kwargs):
        captured.setdefault("collect", []).append(kwargs.get("onnx_threads_setting"))
        results = [tagger_engine.TagResult(tags=[]) for _ in paths]
        statuses = [tagger_engine.ItemStatus(index=i, path=Path(p), status="written")
                    for i, p in enumerate(paths)]
        return SimpleNamespace(results=results, statuses=statuses, written=len(paths),
                               errors=0, effective_batch=kwargs.get("batch_setting"),
                               effective_workers=kwargs.get("workers_setting"))

    monkeypatch.setattr(bench.tagger_engine, "build_tagger", fake_build)
    monkeypatch.setattr(bench.tagger_engine, "collect_tag_results", fake_collect)
    condition = bench.Condition(provider="cpu", onnx_threads=4, warmup=1, iterations=1)
    bench.run_condition(condition, model_id="m", models_root=tmp_path, images=images)
    assert captured["build"]["onnx_threads"] == 4
    assert set(captured["collect"]) == {4}

    # 条件指紋も値の違いを検出する。
    assert (measure.condition_fingerprint(
        batch=1, workers=1, provider="cpu", onnx_threads=4, warmup=1, iterations=1)
        != measure.condition_fingerprint(
            batch=1, workers=1, provider="cpu", onnx_threads=8, warmup=1, iterations=1))


# --- 比較・再開 -------------------------------------------------------------
_ENV = {"numpy": "2.5.5", "pillow": "13.0.0", "onnxruntime": "1.23.0"}


def _payload(condition_key="cpu-b1-w1", *, agreement: float | None = 1.0,
             fingerprint="c1", fixture="f1",
             results=None, warmup=0.5, environment=None):
    run = {"contract": {"condition_fingerprint": fingerprint, "self_agreement": agreement,
                        "results": results or {}}}
    return {
        "schema": measure.S0_SCHEMA_VERSION,
        "run": run,
        "environment": dict(_ENV) if environment is None else environment,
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
    legacy = _legacy_payload({"a.png": {"tags": ["x"], "scores": {"x": 0.9}}})
    current = _payload(agreement=1.0, results={"a.png": {"tags": ["x"], "scores": {"x": 0.9}}})
    report = bench.compare(legacy, current)
    assert report["legacy_problems"] == []
    assert report["comparison"]["agreement"] == 1.0
    assert report["agreement_gate"]["gate"] == 0.99

    unstable = _payload(agreement=0.8, results={"a.png": {"tags": ["y"], "scores": {}}})
    report = bench.compare(legacy, unstable)
    assert report["comparison"]["agreement"] == 0.0
    assert report["agreement_gate"]["unmeasured"] is True


def _legacy_payload(results=None, *, environment=_ENV):
    return {
        "schema": measure.LEGACY_SCHEMA_VERSION, "engine_version": "0.2.1", "commit": "abc",
        "settings_fingerprint": "s", "fixture_fingerprint": "f", "provider": "cpu",
        "generated_by": "app",
        "results": results if results is not None else {
            "a.png": {"tags": ["x"], "scores": {"x": 0.9}, "status": "written"}},
        "environment": environment,
    }


def test_compare_is_not_ok_when_unmeasured_or_below_gate():
    current = _payload(agreement=None, results={"a.png": {"tags": ["x"], "scores": {"x": 0.9},
                                                           "status": "written"}})
    report = bench.compare(_legacy_payload(), current)
    assert report["ok"] is False
    assert any("unmeasured" in reason for reason in report["failures"])

    below = _payload(agreement=1.0, results={"a.png": {"tags": ["y"], "scores": {}}})
    assert bench.compare(_legacy_payload(), below)["ok"] is False

    # 片側に環境（版）が無いと版照合できず未計測扱い。
    no_env = _payload(agreement=1.0, results={"a.png": {"tags": ["x"], "scores": {"x": 0.9},
                                                         "status": "written"}})
    no_env["environment"] = None
    assert bench.compare(_legacy_payload(), no_env)["ok"] is False
    assert any("version" in reason for reason in bench.compare(
        _legacy_payload(), no_env)["failures"])

    # 対象 0 件も成功にしない。
    empty = _payload(agreement=1.0, results={})
    empty["environment"] = {"numpy": "2", "pillow": "10", "onnxruntime": "1.23.0"}
    assert bench.compare(_legacy_payload(results={}), empty)["ok"] is False


def test_results_are_keyed_by_relative_path(tmp_path, monkeypatch):
    """別サブディレクトリの同名ファイルが後勝ちで消えない。"""
    (tmp_path / "imgs" / "a").mkdir(parents=True)
    (tmp_path / "imgs" / "b").mkdir(parents=True)
    from tagger_engine.core import Image

    assert Image is not None
    Image.new("RGB", (4, 4)).save(tmp_path / "imgs" / "a" / "same.png")
    Image.new("RGB", (4, 4)).save(tmp_path / "imgs" / "b" / "same.png")
    _fake_run(monkeypatch)
    images = bench.collect_images(tmp_path / "imgs")
    run = bench.run_condition(bench.Condition(iterations=1), model_id="m",
                              models_root=tmp_path, images=images,
                              images_root=tmp_path / "imgs")
    assert sorted(run["contract"]["results"]) == ["a/same.png", "b/same.png"]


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


def test_run_cli_uses_legacy_and_fails_when_comparison_fails(tmp_path, monkeypatch, capsys):
    _write_images(tmp_path / "imgs", 1)
    _fake_run(monkeypatch)
    output = tmp_path / "out.json"
    legacy = tmp_path / "legacy.json"
    assert bench.main([
        "run", "--models-root", str(tmp_path), "--model-id", "m",
        "--images", str(tmp_path / "imgs"), "--provider", "cpu",
        "--iterations", "2", "--output", str(output), "--write-legacy", str(legacy),
    ]) == 0
    capsys.readouterr()
    # --legacy を渡すと必ず比較し、一致すれば成功。
    code = bench.main([
        "run", "--models-root", str(tmp_path), "--model-id", "m",
        "--images", str(tmp_path / "imgs"), "--provider", "cpu",
        "--iterations", "2", "--legacy", str(legacy),
    ])
    summary = json.loads(capsys.readouterr().out)
    assert summary["comparison"] is not None and summary["comparison"]["ok"] is True
    assert code == 0

    # 一致しない legacy なら比較が失敗し、終了コードも 0 にしない。
    mismatched = json.loads(legacy.read_text(encoding="utf-8"))
    mismatched["results"] = {"img_0.png": {"tags": ["other"], "scores": {}}}
    legacy.write_text(json.dumps(mismatched), encoding="utf-8")
    code = bench.main([
        "run", "--models-root", str(tmp_path), "--model-id", "m",
        "--images", str(tmp_path / "imgs"), "--provider", "cpu",
        "--iterations", "2", "--legacy", str(legacy),
    ])
    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] is False
    assert code == 1


def test_payload_records_effective_values_and_stats_per_iteration(tmp_path, monkeypatch):
    images = _write_images(tmp_path / "imgs", 2)
    _fake_run(monkeypatch)
    condition = bench.Condition(batch=1, workers=1, iterations=2)
    run = bench.run_condition(condition, model_id="m", models_root=tmp_path,
                              images=images, images_root=tmp_path / "imgs")
    contract = run["contract"]
    assert len(contract["stats_per_iteration"]) == 2
    payload = bench.build_payload(
        condition, run, images=images, models_root=tmp_path, model_id="m",
        env_summary=measure.env_summary(run["environment"]),
        order=["c"], grouping={"c": "c"})
    assert payload["generated_by"] == "tagger_engine/bench.py"
    assert payload["effective"]["batch"] == 1
    assert payload["effective"]["workers"] == 1
    assert payload["effective"]["cell"] == "cpu"
    # 実行に使った実効値も run に残る（要求条件との差を後から検証できる）。
    assert run["effective_batch"] == 1 and run["effective_workers"] == 1
    # 環境メタデータは実値（空固定でない）。
    assert isinstance(run["environment"]["session_create_s"], float)
    assert run["environment"]["providers"] == ["CPUExecutionProvider"]


def test_tags_csv_fingerprint_is_measured(tmp_path):
    model_dir = tmp_path / "models" / "m"
    model_dir.mkdir(parents=True)
    (model_dir / "model.onnx").write_bytes(b"onnx")
    tags = model_dir / "selected_tags.csv"
    tags.write_text("name,category\nt,0\n", encoding="utf-8")
    fingerprint = bench._tags_csv_fingerprint(model_dir / "model.onnx")
    assert fingerprint != "unavailable"
    assert fingerprint == measure.file_fingerprint(tags)


def test_tags_csv_fingerprint_follows_the_configured_file_name(tmp_path):
    """model_config.json が指すカスタム名のタグ CSV を指紋対象にする。"""
    model_dir = tmp_path / "models" / "m"
    model_dir.mkdir(parents=True)
    (model_dir / "model.onnx").write_bytes(b"onnx")
    (model_dir / "model_config.json").write_text(
        json.dumps({"model_id": "m", "tags_csv": {"file_name": "labels.csv"}}),
        encoding="utf-8")
    labels = model_dir / "labels.csv"
    labels.write_text("name,category\nt,0\n", encoding="utf-8")
    (model_dir / "selected_tags.csv").write_text("name,category\nz,1\n", encoding="utf-8")
    assert bench._tags_csv_fingerprint(model_dir / "model.onnx") == measure.file_fingerprint(labels)
    # カスタム名のファイルを差し替えると指紋が変わる（再開を許さない）。
    labels.write_text("name,category\nt,0\nu,1\n", encoding="utf-8")
    assert bench._tags_csv_fingerprint(model_dir / "model.onnx") == measure.file_fingerprint(labels)


def test_model_config_fingerprint_uses_content(tmp_path):
    model_dir = tmp_path / "models" / "m"
    model_dir.mkdir(parents=True)
    (model_dir / "model.onnx").write_bytes(b"onnx")
    config = model_dir / "model_config.json"
    config.write_text(json.dumps({"model_id": "m", "input_size": 448}), encoding="utf-8")
    first = bench._model_config_fingerprint(model_dir / "model.onnx")
    assert first != "unavailable"
    config.write_text(json.dumps({"model_id": "m", "input_size": 512}), encoding="utf-8")
    assert bench._model_config_fingerprint(model_dir / "model.onnx") != first


def test_legacy_without_provider_is_not_ok():
    """provider が null・不明な legacy は未計測として弾く。"""
    current = _payload(agreement=1.0, results={"a.png": {"tags": ["x"], "scores": {"x": 0.9},
                                                         "status": "written"}})
    for provider in (None, "gpu", "auto"):
        legacy = _legacy_payload({"a.png": {"tags": ["x"], "scores": {"x": 0.9},
                                            "status": "written"}})
        legacy["provider"] = provider
        report = bench.compare(legacy, current)
        assert report["ok"] is False, provider
        assert any("provider" in problem for problem in report["legacy_problems"]), provider


def test_fixture_fingerprint_detects_reordering_of_same_named_files(tmp_path):
    """再帰 fixture で同名ファイルの内容が入れ替わっても指紋が変わる。"""
    from tagger_engine.core import Image

    assert Image is not None
    root = tmp_path / "imgs"
    (root / "a").mkdir(parents=True)
    (root / "b").mkdir(parents=True)
    a = root / "a" / "same.png"
    b = root / "b" / "same.png"
    Image.new("RGB", (4, 4), (1, 1, 1)).save(a)
    Image.new("RGB", (4, 4), (2, 2, 2)).save(b)
    condition = bench.Condition(iterations=1)
    before = bench.build_payload(
        condition, {"contract": {"condition_fingerprint": "c"},
                    "environment": {}, "model_path": None},
        images=[a, b], models_root=tmp_path, model_id="m", env_summary={},
        order=[condition.key], grouping={condition.key: condition.key},
        images_root=root)["resume_key"]["fixture_fingerprint"]
    # 内容を入れ替える（配置は同じ・識別名と内容の対応が変わる）。
    first = a.read_bytes()
    a.write_bytes(b.read_bytes())
    b.write_bytes(first)
    after = bench.build_payload(
        condition, {"contract": {"condition_fingerprint": "c"},
                    "environment": {}, "model_path": None},
        images=[a, b], models_root=tmp_path, model_id="m", env_summary={},
        order=[condition.key], grouping={condition.key: condition.key},
        images_root=root)["resume_key"]["fixture_fingerprint"]
    assert after != before


def test_failed_run_does_not_overwrite_the_saved_artifacts(tmp_path, monkeypatch, capsys):
    """失敗 run は payload も legacy 基準も書き換えない。"""
    images = _write_images(tmp_path / "imgs", 1)
    # cell が付かない（provider 不明）run を作る。
    tagger = SimpleNamespace(session=SimpleNamespace(get_providers=lambda: ["WeirdEP"]),
                             effective_provider="WeirdEP", model_path=Path("model.onnx"))
    monkeypatch.setattr(bench.tagger_engine, "build_tagger",
                        lambda *a, **k: SimpleNamespace(kind="ok", tagger=tagger,
                                                        model_path=Path("model.onnx")))
    monkeypatch.setattr(bench.tagger_engine, "collect_tag_results",
                        lambda tagger_obj, paths, **kwargs: SimpleNamespace(
                            results=[tagger_engine.TagResult(tags=[]) for _ in paths],
                            statuses=[tagger_engine.ItemStatus(index=i, path=Path(p),
                                                               status="error")
                                      for i, p in enumerate(paths)],
                            written=0, errors=len(paths), effective_batch=1,
                            effective_workers=1))
    output = tmp_path / "out.json"
    legacy = tmp_path / "legacy.json"
    output.write_text("{\"previous\": true}", encoding="utf-8")
    legacy.write_text("{\"previous\": true}", encoding="utf-8")
    code = bench.main([
        "run", "--models-root", str(tmp_path), "--model-id", "m",
        "--images", str(tmp_path / "imgs"), "--provider", "cpu",
        "--output", str(output), "--write-legacy", str(legacy),
    ])
    summary = json.loads(capsys.readouterr().out)
    assert code == 1 and summary["ok"] is False
    assert summary["not_saved"]
    # 既存の成果物はそのまま（失敗 run で上書きしない）。
    assert json.loads(output.read_text(encoding="utf-8")) == {"previous": True}
    assert json.loads(legacy.read_text(encoding="utf-8")) == {"previous": True}
    assert len(images) == 1


def test_run_rejects_unstable_self_agreement_without_legacy(tmp_path, monkeypatch, capsys):
    """自己一致率が不安定（<0.95）なら --legacy 無しでも成功扱いにしない。"""
    _write_images(tmp_path / "imgs", 1)
    _fake_run(monkeypatch)
    calls = {"n": 0}

    def alternating(tagger_obj, paths, **kwargs):
        calls["n"] += 1
        tag = "a" if calls["n"] % 2 else "b"
        results = [tagger_engine.TagResult(tags=[tagger_engine.TagPrediction(
            name=tag, score=0.9, category=tagger_engine.TagCategory.GENERAL)])
            for _ in paths]
        statuses = [tagger_engine.ItemStatus(index=i, path=Path(p), status="written")
                    for i, p in enumerate(paths)]
        return SimpleNamespace(results=results, statuses=statuses, written=len(paths),
                               errors=0, effective_batch=1, effective_workers=1)

    monkeypatch.setattr(bench.tagger_engine, "collect_tag_results", alternating)
    code = bench.main([
        "run", "--models-root", str(tmp_path), "--model-id", "m",
        "--images", str(tmp_path / "imgs"), "--provider", "cpu", "--iterations", "2",
    ])
    summary = json.loads(capsys.readouterr().out)
    assert summary["self_agreement"] is not None and summary["self_agreement"] < 0.95
    assert summary["ok"] is False and code == 1


def test_results_outside_the_fixture_root_never_collapse_to_a_basename(tmp_path):
    """root 外のファイルはフルパスで一意化する（同名の取り違えを戻さない）。"""
    from tagger_engine.core import Image

    assert Image is not None
    root = tmp_path / "imgs"
    outside = tmp_path / "elsewhere"
    root.mkdir()
    outside.mkdir()
    inside = root / "same.png"
    other = outside / "same.png"
    Image.new("RGB", (4, 4)).save(inside)
    Image.new("RGB", (4, 4)).save(other)
    statuses = [tagger_engine.ItemStatus(index=0, path=inside, status="written"),
                tagger_engine.ItemStatus(index=1, path=other, status="written")]
    collected = SimpleNamespace(statuses=statuses, results=[None, None])
    keys = bench._serialize_results(collected, [inside, other], root=root)
    assert "same.png" in keys  # root 内は相対パス
    assert len(keys) == 2  # basename へ落として 1 つに潰れない
    assert any(key != "same.png" for key in keys)


def test_run_cli_rejects_over_budget(tmp_path, capsys):
    _write_images(tmp_path / "imgs", 2)
    code = bench.main([
        "run", "--models-root", str(tmp_path), "--model-id", "m",
        "--images", str(tmp_path / "imgs"), "--limit", "2",
        "--budget-min", "0.01",
    ])
    assert code == 2
    assert "budget" in capsys.readouterr().err


def _fake_stream(monkeypatch, *, effective="CPUExecutionProvider", statuses=None):
    """build_tagger と iter_tag_results を差し替える（stream モードの計測用）。"""
    class _Session:
        def get_providers(self):
            return [effective]

    tagger = SimpleNamespace(session=_Session(), effective_provider=effective,
                             model_path=Path("model.onnx"))

    def fake_build(*args, **kwargs):
        return SimpleNamespace(kind="ok", tagger=tagger, model_path=Path("model.onnx"))

    def fake_iter(tagger_obj, images, **kwargs):
        stats = kwargs.get("stats")
        if stats is not None:
            # 実装と同じく、実効値・yield 済み・破棄件数を部分集計として残す。
            stats["stream"] = True
            stats["effective_batch"] = 2
            stats["effective_workers"] = 1
            stats["stream_yielded"] = len(images)
            stats["stream_dropped"] = 0
        overrides = dict(statuses or {})
        for index, path in enumerate(images):
            status = overrides.get(index, "success")
            yield tagger_engine.StreamItem(
                index=index, path=Path(path), status=status,
                result=(tagger_engine.TagResult(tags=[]) if status == "success" else None))

    monkeypatch.setattr(bench.tagger_engine, "build_tagger", fake_build)
    monkeypatch.setattr(bench.tagger_engine, "iter_tag_results", fake_iter)


def test_collected_from_stream_reorders_by_completion_order():
    images = [Path("a.webp"), Path("b.webp")]
    items = [
        tagger_engine.StreamItem(index=1, path=Path("b.webp"), status="success",
                                 result=tagger_engine.TagResult(tags=[])),
        tagger_engine.StreamItem(index=0, path=Path("a.webp"), status="corrupt"),
    ]
    stats = {"effective_batch": 3, "effective_workers": 2}
    collected = bench._collected_from_stream(items, images, stats)
    assert [status.index for status in collected.statuses] == [0, 1]
    assert collected.results[0] is None
    assert collected.results[1] is not None
    assert collected.errors == 1
    # 実効値は stats から取る。
    assert collected.effective_batch == 3
    assert collected.effective_workers == 2


def test_collected_from_stream_maps_every_status_to_the_batch_vocabulary():
    """success 以外（error / corrupt / cancelled）の写像先も固定する。"""
    images = [Path(f"{name}.webp") for name in ("a", "b", "c", "d")]
    raw = [("success", "written"), ("error", "error"),
           ("corrupt", "corrupt"), ("cancelled", "cancelled")]
    items = [
        tagger_engine.StreamItem(
            index=index, path=images[index], status=stream_status,
            result=(tagger_engine.TagResult(tags=[]) if stream_status == "success" else None))
        for index, (stream_status, _batch_status) in enumerate(raw)
    ]
    collected = bench._collected_from_stream(items, images, {})
    statuses = {status.index: status.status for status in collected.statuses}
    assert statuses == {index: expected for index, (_s, expected) in enumerate(raw)}
    assert collected.written == 1
    assert collected.errors == 3            # error + corrupt + cancelled
    assert collected.results[0] is not None
    assert collected.results[1] is None


def test_run_condition_stream_mode_records_mode_and_first_item(tmp_path, monkeypatch):
    images = _write_images(tmp_path / "imgs", 2)
    _fake_stream(monkeypatch)
    condition = bench.Condition(provider="cpu", batch=1, workers=1, warmup=0, iterations=2)
    run = bench.run_condition(condition, model_id="m", models_root=tmp_path,
                              images=images, mode="stream")
    assert run["ok"] is True
    assert run["mode"] == "stream"
    contract = run["contract"]
    assert contract["condition"]["mode"] == "stream"
    assert len(contract["iterations"]) == 2
    for iteration in contract["iterations"]:
        assert iteration["first_item_s"] is not None
        assert iteration["stream_yielded"] == 2
        assert iteration["stream_dropped"] == 0
    # 一括経路の結果（識別名 → タグ集合＋状態）と同じ形で比較できる。
    assert sorted(contract["results"]) == sorted(p.name for p in images)


def test_run_condition_rejects_unknown_mode(tmp_path):
    try:
        bench.run_condition(bench.Condition(), model_id="m", models_root=tmp_path,
                            images=[], mode="batchy")
    except ValueError as error:
        assert "unknown bench mode" in str(error)
    else:
        raise AssertionError("ValueError was not raised")


def test_stream_mode_is_recorded_in_the_payload_and_resume_refuses_a_mix(tmp_path, monkeypatch):
    images = _write_images(tmp_path / "imgs", 1)
    _fake_stream(monkeypatch)
    condition = bench.Condition(provider="cpu", batch=1, workers=1, warmup=0, iterations=1)
    run = bench.run_condition(condition, model_id="m", models_root=tmp_path,
                              images=images, mode="stream")
    payload = bench.build_payload(
        condition, run, images=images, models_root=tmp_path, model_id="m",
        env_summary=measure.env_summary(run["environment"]),
        order=[condition.key], grouping={condition.key: condition.key})
    assert payload["run"]["mode"] == "stream"
    batch_payload = dict(payload)
    batch_payload["run"] = dict(payload["run"], mode="batch")
    # 同じ条件指紋でも、計測モードが違う payload への再開は resume_check が拒否する。
    ok, reasons = bench.resume_check(payload, batch_payload)
    assert ok is False
    assert any("measurement mode differs" in reason for reason in reasons)
    # 同じモード同士なら再開できる。
    ok_same, reasons_same = bench.resume_check(payload, payload)
    assert ok_same is True and reasons_same == []


def test_resume_check_treats_a_payload_without_a_mode_key_as_batch(tmp_path, monkeypatch):
    """mode キーが無い旧 payload は batch とみなし、stream への再開は拒否する。"""
    images = _write_images(tmp_path / "imgs", 1)
    _fake_stream(monkeypatch)
    condition = bench.Condition(provider="cpu", batch=1, workers=1, warmup=0, iterations=1)
    stream_run = bench.run_condition(condition, model_id="m", models_root=tmp_path,
                                     images=images, mode="stream")
    stream_payload = bench.build_payload(
        condition, stream_run, images=images, models_root=tmp_path, model_id="m",
        env_summary=measure.env_summary(stream_run["environment"]),
        order=[condition.key], grouping={condition.key: condition.key})
    legacy_payload = json.loads(json.dumps(stream_payload))
    legacy_payload["run"].pop("mode")
    # 旧 payload（mode 無し）同士は batch として再開できる。
    legacy_batch = json.loads(json.dumps(legacy_payload))
    legacy_batch["run"]["mode"] = "batch"
    ok, reasons = bench.resume_check(legacy_payload, legacy_batch)
    assert ok is True and reasons == []
    # 旧 payload（batch 扱い）から stream への再開は拒否する。
    ok_mixed, mixed_reasons = bench.resume_check(legacy_payload, stream_payload)
    assert ok_mixed is False
    assert any("measurement mode differs" in reason for reason in mixed_reasons)


def test_run_condition_stream_mode_runs_stream_warmup(tmp_path, monkeypatch):
    """stream モードのウォームアップも iter_tag_results を通る。"""
    images = _write_images(tmp_path / "imgs", 2)
    calls = {"batch": 0, "stream": 0}

    class _Session:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    tagger = SimpleNamespace(session=_Session(), effective_provider="CPUExecutionProvider",
                             model_path=Path("model.onnx"))
    monkeypatch.setattr(bench.tagger_engine, "build_tagger",
                        lambda *a, **k: SimpleNamespace(kind="ok", tagger=tagger,
                                                        model_path=Path("model.onnx")))

    def fake_collect(*args, **kwargs):
        calls["batch"] += 1
        raise AssertionError("batch path must not run in stream mode")

    def fake_iter(*args, **kwargs):
        calls["stream"] += 1
        stats = kwargs.get("stats")
        if stats is not None:
            stats.update({"stream": True, "effective_batch": 1, "effective_workers": 1,
                          "stream_yielded": len(images), "stream_dropped": 0})
        for index, path in enumerate(args[1]):
            yield tagger_engine.StreamItem(
                index=index, path=Path(path), status="success",
                result=tagger_engine.TagResult(tags=[]))

    monkeypatch.setattr(bench.tagger_engine, "collect_tag_results", fake_collect)
    monkeypatch.setattr(bench.tagger_engine, "iter_tag_results", fake_iter)
    condition = bench.Condition(provider="cpu", batch=1, workers=1, warmup=2, iterations=1)
    run = bench.run_condition(condition, model_id="m", models_root=tmp_path,
                              images=images, mode="stream")
    assert run["ok"] is True
    assert calls == {"batch": 0, "stream": 3}   # ウォームアップ 2 回＋本計測 1 回
    assert run["environment"]["warmup_s"] >= 0.0


def test_stream_collected_statuses_use_the_batch_vocabulary(tmp_path, monkeypatch):
    """stream の success は一括経路の written に写像され、legacy 比較が一致する。"""
    images = _write_images(tmp_path / "imgs", 2)
    _fake_stream(monkeypatch)
    condition = bench.Condition(provider="cpu", batch=1, workers=1, warmup=0, iterations=2)
    run = bench.run_condition(condition, model_id="m", models_root=tmp_path,
                              images=images, mode="stream")
    files = run["contract"]["results"]
    assert files and all(entry["status"] == "written" for entry in files.values())
    # 実効値は stats（iter_tag_results が記録した値）から取る。
    assert run["effective_batch"] == 2
    assert run["effective_workers"] == 1

    legacy = {
        "schema": measure.LEGACY_SCHEMA_VERSION,
        "engine_version": tagger_engine.__version__,
        "commit": (run["environment"].get("install", {}) or {}).get("commit") or "unknown",
        "settings_fingerprint": run["contract"]["condition_fingerprint"],
        "fixture_fingerprint": measure.fixture_fingerprint(images),
        "provider": "cpu",
        "results": files,
        "environment": {key: run["environment"].get(key) for key in
                        ("os", "machine", "python", "numpy", "pillow", "onnxruntime")},
        "generated_by": "tagger_engine/bench.py",
    }
    payload = bench.build_payload(
        condition, run, images=images, models_root=tmp_path, model_id="m",
        env_summary=measure.env_summary(run["environment"]),
        order=[condition.key], grouping={condition.key: condition.key})
    comparison = bench.compare(legacy, payload)
    assert comparison["ok"] is True
    assert comparison["comparison"]["status_diff"] == 0
    assert comparison["comparison"]["agreement"] == 1.0


def test_generated_mixed_and_unknown_provider_payloads_validate(tmp_path, monkeypatch):
    """混成・未知 provider の実生成 payload がスキーマ検証を通る。"""
    images = _write_images(tmp_path / "imgs", 1)
    _fake_run(monkeypatch)
    cases = [
        (
            SimpleNamespace(
                session=SimpleNamespace(
                    get_providers=lambda: ["DmlExecutionProvider", "CPUExecutionProvider"]),
                effective_provider="CPUExecutionProvider",
                model_path=Path("model.onnx"),
            ),
            bench.Condition(provider="directml", iterations=1),
        ),
        (
            SimpleNamespace(
                session=SimpleNamespace(get_providers=lambda: ["WeirdEP"]),
                effective_provider="WeirdEP",
                model_path=Path("model.onnx"),
            ),
            bench.Condition(provider="cpu", iterations=1),
        ),
        (
            SimpleNamespace(
                session=SimpleNamespace(get_providers=list),
                effective_provider="WeirdEP",
                model_path=Path("model.onnx"),
            ),
            bench.Condition(provider="auto", iterations=1),
        ),
    ]
    for tagger, condition in cases:
        monkeypatch.setattr(
            bench.tagger_engine, "build_tagger",
            lambda *a, _tagger=tagger, **k: SimpleNamespace(
                kind="ok", tagger=_tagger, model_path=Path("model.onnx")),
        )
        run = bench.run_condition(
            condition, model_id="m", models_root=tmp_path, images=images)
        payload = bench.build_payload(
            condition, run, images=images, models_root=tmp_path, model_id="m",
            env_summary=measure.env_summary(run["environment"]),
            order=[condition.key], grouping={condition.key: condition.key})
        assert payload["provider_state"] in ("mixed", "unknown")
        assert payload["effective"]["cell"] is None
        assert payload["run"]["contract"]["provider_issues"]
        assert measure.validate_result_payload(payload) == []


def test_generated_known_condition_mismatch_payload_validates(tmp_path, monkeypatch):
    """条件 cuda・実効 CPU の known payload は記録済み不一致 issue で受理される。"""
    images = _write_images(tmp_path / "imgs", 1)
    _fake_run(monkeypatch, effective="CPUExecutionProvider")
    condition = bench.Condition(provider="cuda", iterations=1)
    run = bench.run_condition(
        condition, model_id="m", models_root=tmp_path, images=images)
    assert run["provider_state"] == "known"
    assert run["contract"]["cell"] == "cpu"
    expected_issue = "expected cuda but effective is cpu"
    assert expected_issue in run["contract"]["provider_issues"]
    payload = bench.build_payload(
        condition, run, images=images, models_root=tmp_path, model_id="m",
        env_summary=measure.env_summary(run["environment"]),
        order=[condition.key], grouping={condition.key: condition.key})
    assert measure.validate_result_payload(payload) == []
    # 記録済み issue は成功判定ゲートで別途拒否される。
    assert expected_issue in payload["run"]["contract"]["provider_issues"]


def test_coordinator_fallback_aligns_full_accounting_and_preserves_measurement(
        tmp_path, monkeypatch):
    """coordinator_total_s 欠落フォールバックの自己整合性と unmeasured 扱い。"""
    import time

    images = _write_images(tmp_path / "imgs", 1)
    _fake_run(monkeypatch)

    def run_case(setup_stats):
        def fake_collect(tagger_obj, paths, **kwargs):
            stats = kwargs.get("stats")
            if stats is not None:
                setup_stats(stats)
            results = [tagger_engine.TagResult(tags=[]) for _ in paths]
            statuses = [
                tagger_engine.ItemStatus(
                    index=i, path=Path(p), status="written")
                for i, p in enumerate(paths)
            ]
            return SimpleNamespace(
                results=results, statuses=statuses, written=len(paths),
                errors=0, effective_batch=1, effective_workers=1)

        monkeypatch.setattr(
            bench.tagger_engine, "collect_tag_results", fake_collect)
        condition = bench.Condition(
            provider="cpu", batch=1, workers=1, iterations=1, warmup=0)
        run = bench.run_condition(
            condition, model_id="m", models_root=tmp_path, images=images)
        return bench.build_payload(
            condition, run, images=images, models_root=tmp_path, model_id="m",
            env_summary=measure.env_summary(run["environment"]),
            order=[condition.key], grouping={condition.key: condition.key})

    def with_full_accounting(stats):
        state_s = {state: 0.0 for state in measure.COORDINATOR_STATES}
        state_s["wait"] = 1.0
        stats["full_accounting"] = {
            "wall_s": 1.0, "state_s": state_s, "residual_s": 0.0}
        stats["coordinator_full"] = stats["full_accounting"]

    full_payload = run_case(with_full_accounting)
    full_entry = full_payload["run"]["contract"]["stats_per_iteration"][0]
    assert "full_accounting" not in full_entry
    assert "coordinator_full" not in full_entry
    assert measure.validate_result_payload(full_payload) == []

    def with_measured_interval(stats):
        time.sleep(0.005)
        state_s = {state: 0.0 for state in measure.COORDINATOR_STATES}
        state_s["wait"] = 0.001
        stats["measurement"] = measure.CoordinatorClock._measurement_dict(
            state_s, 0.001, 0.0, unmeasured=False, reason=None, closed=True)

    measured_payload = run_case(with_measured_interval)
    measured_entry = measured_payload["run"]["contract"]["stats_per_iteration"][0]
    assert "full_accounting" not in measured_entry
    assert measured_payload["measurement"]["unmeasured"] is False
    assert measure.validate_result_payload(measured_payload) == []
