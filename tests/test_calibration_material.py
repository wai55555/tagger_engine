"""較正材料（テストチャート）の生成・マニフェスト・取得・キャッシュのテスト。"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import tagger_engine
from tagger_engine import (
    CALIBRATION_MATERIAL_PROVENANCES,
    CHART_ALGORITHM_VERSION,
    MATERIAL_MANIFEST_SCHEMA_VERSION,
    CalibrationChartSpec,
    CalibrationContext,
    CalibrationMaterial,
    CalibrationMaterialFetch,
    CalibrationSample,
    default_chart_specs,
    fetch_calibration_material,
    generate_calibration_charts,
    load_calibration_material,
    material_manifest_problems,
    material_source_for_provenance,
    render_calibration_chart,
    run_calibration_sweep,
    verify_material_files,
)
from tagger_engine import calibration_material as material_module

ROOT = Path(__file__).resolve().parent.parent

MANIFEST_URL = (
    "https://example.invalid/releases/download/calibration-material-v1/manifest.json"
)


def _small_specs() -> list[CalibrationChartSpec]:
    return [
        CalibrationChartSpec(width=128, height=96, format="JPEG",
                             compression="jpeg_quality=70", variant=0),
        CalibrationChartSpec(width=128, height=96, format="PNG",
                             compression="png_compress_level=1", variant=0),
        CalibrationChartSpec(width=96, height=64, format="WEBP",
                             compression="webp_quality=70", variant=1),
    ]


def _generate_small(directory: Path, *, version: str = "v1") -> CalibrationMaterial:
    return generate_calibration_charts(
        directory, version=version, specs=_small_specs())


def _server_from_release(
    release_dir: Path,
    manifest_url: str = MANIFEST_URL,
) -> tuple[Any, list[str], dict[str, bytes]]:
    manifest_bytes = (release_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    base_url = manifest_url.rsplit("/", 1)[0]
    mapping: dict[str, bytes] = {manifest_url: manifest_bytes}
    for entry in manifest["files"]:
        mapping[f"{base_url}/{entry['name']}"] = (
            release_dir / entry["name"]).read_bytes()
    calls: list[str] = []

    def fetcher(url: str) -> bytes:
        calls.append(url)
        if url not in mapping:
            raise OSError("offline or not found")
        return mapping[url]

    return fetcher, calls, mapping


# --- 公開面・副作用 ---------------------------------------------------------

def test_material_names_are_reexported_and_import_has_no_side_effects(tmp_path):
    names = (
        "MATERIAL_MANIFEST_SCHEMA_VERSION", "CHART_ALGORITHM_VERSION",
        "CALIBRATION_MATERIAL_PROVENANCES", "CalibrationChartSpec",
        "CalibrationMaterial", "CalibrationMaterialFetch",
        "material_source_for_provenance", "default_chart_specs",
        "render_calibration_chart", "material_manifest_problems",
        "verify_material_files", "generate_calibration_charts",
        "load_calibration_material", "fetch_calibration_material",
    )
    for name in names:
        assert hasattr(tagger_engine, name), name
        assert getattr(tagger_engine, name) is getattr(material_module, name)
        assert name in tagger_engine.__all__
    assert MATERIAL_MANIFEST_SCHEMA_VERSION == 1
    assert CHART_ALGORITHM_VERSION == 1
    assert CALIBRATION_MATERIAL_PROVENANCES == (
        "generated_test_charts", "extracted_real")
    assert material_source_for_provenance("generated_test_charts") == "synthetic"
    assert material_source_for_provenance("extracted_real") == "original"
    with pytest.raises(ValueError):
        material_source_for_provenance("unknown")

    code = (
        "import sys\n"
        "import tagger_engine\n"
        "import tagger_engine.calibration_material\n"
        "print('urllib.request' in sys.modules)\n"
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
    assert proc.stdout.strip().splitlines() == ["False", "False"]
    assert list(tmp_path.iterdir()) == []


def test_default_chart_specs_composition_table():
    specs = default_chart_specs()
    assert len(specs) == 24
    assert {s.format for s in specs} == {"JPEG", "PNG", "WEBP"}
    assert {f"{s.width}x{s.height}" for s in specs} == {
        "640x480", "1024x768", "1280x720", "1600x1200"}
    assert all(min(s.width, s.height) > 448 for s in specs)
    by_format: dict[str, list[str]] = {}
    for spec in specs:
        by_format.setdefault(spec.format, []).append(spec.compression)
    assert sorted(set(by_format["JPEG"])) == ["jpeg_quality=70", "jpeg_quality=92"]
    assert sorted(set(by_format["PNG"])) == [
        "png_compress_level=1", "png_compress_level=9"]
    assert sorted(set(by_format["WEBP"])) == ["webp_quality=70", "webp_quality=92"]


# --- 生成・決定論性・チャート設計 -------------------------------------------

def test_generate_default_charts_manifest_and_verify(tmp_path):
    material = generate_calibration_charts(tmp_path / "charts", version="1")
    assert isinstance(material, CalibrationMaterial)
    assert material.version == "1"
    assert material.provenance == "generated_test_charts"
    assert material.material_source == "synthetic"
    assert material.file_count == 24
    assert len(material.paths) == 24
    assert all(path.is_file() for path in material.paths)
    manifest = material.manifest
    assert manifest["schema_version"] == MATERIAL_MANIFEST_SCHEMA_VERSION
    assert manifest["version"] == "1"
    assert manifest["material_provenance"] == "generated_test_charts"
    assert manifest["material_source"] == "synthetic"
    assert manifest["chart_algorithm_version"] == CHART_ALGORITHM_VERSION
    comp = manifest["composition"]
    assert comp["total_files"] == 24
    assert comp["formats"] == {"JPEG": 8, "PNG": 8, "WEBP": 8}
    assert comp["resolutions"] == {
        "1024x768": 6, "1280x720": 6, "1600x1200": 6, "640x480": 6}
    assert comp["total_bytes"] == sum(
        entry["bytes"] for entry in manifest["files"])
    assert comp["total_bytes"] > 0
    assert material_manifest_problems(manifest) == []
    assert verify_material_files(manifest, material.base_dir) == []
    loaded, problems = load_calibration_material(material.base_dir)
    assert problems == []
    assert loaded is not None
    assert loaded.version == "1"
    assert loaded.material_source == "synthetic"
    assert tuple(str(p.name) for p in loaded.paths) == tuple(
        str(p.name) for p in material.paths)


def test_generation_is_deterministic_for_same_specs(tmp_path):
    first = _generate_small(tmp_path / "a", version="v1")
    second = _generate_small(tmp_path / "b", version="v1")
    assert first.manifest == second.manifest
    assert len(first.paths) == len(second.paths) == 3
    for left, right in zip(first.paths, second.paths):
        assert left.name == right.name
        assert left.read_bytes() == right.read_bytes()
    assert first.manifest_path.read_bytes() == second.manifest_path.read_bytes()


def test_generate_rejects_invalid_specs_and_version(tmp_path):
    for bad_version in ("", ".", "..", "../x", "a/b", "a b", "x" * 101):
        with pytest.raises(ValueError):
            generate_calibration_charts(tmp_path / "bad", version=bad_version)
    with pytest.raises(ValueError):
        generate_calibration_charts(
            tmp_path / "empty", version="v1", specs=[])
    bad_specs: Any = ["not-a-spec"]
    with pytest.raises(TypeError):
        generate_calibration_charts(
            tmp_path / "bad-spec", version="v1", specs=bad_specs)
    for kwargs in (
        {"width": 0, "height": 64, "format": "PNG",
         "compression": "png_compress_level=1"},
        {"width": True, "height": 64, "format": "PNG",
         "compression": "png_compress_level=1"},
        {"width": 64, "height": 9000, "format": "PNG",
         "compression": "png_compress_level=1"},
        {"width": 64, "height": 64, "format": "GIF", "compression": "x"},
        {"width": 64, "height": 64, "format": "JPEG",
         "compression": "png_compress_level=1"},
        {"width": 64, "height": 64, "format": "PNG",
         "compression": "png_compress_level=1", "variant": -1},
        {"width": 64, "height": 64, "format": "PNG",
         "compression": "png_compress_level=1", "variant": True},
    ):
        with pytest.raises(ValueError):
            CalibrationChartSpec(**kwargs)


def test_render_calibration_chart_is_deterministic_structured_test_chart():
    import importlib

    Image = importlib.import_module("PIL.Image")

    first = render_calibration_chart(320, 240, variant=2)
    second = render_calibration_chart(320, 240, variant=2)
    assert isinstance(first, Image.Image)
    assert first.mode == "RGB"
    assert first.size == (320, 240)
    assert first.tobytes() == second.tobytes()
    colors = first.getcolors(maxcolors=1_000_000)
    assert colors is not None and len(colors) > 1000  # 単色・無意味な一様画像ではない
    margin = max(4, int(min(320, 240) * 0.015))
    # 位置合わせバー（左上は赤系、右上は青系）
    assert first.getpixel((margin + 1, margin + 1)) == (230, 30, 30)
    right_x = 320 - margin - max(4, margin * 2) * 3 + 2
    assert first.getpixel((right_x, margin + 1)) == (30, 120, 230)


# --- マニフェスト検証・壊れた材料 -------------------------------------------

def test_manifest_problems_rejects_invalid_values(tmp_path):
    material = _generate_small(tmp_path / "release", version="v1")
    base = material.manifest
    assert material_manifest_problems(base) == []

    def mutated(**top):
        value = copy.deepcopy(base)
        value.update(top)
        return value

    bad_manifests = [
        None, [], "x",
        {k: v for k, v in base.items() if k != "schema_version"},
        mutated(schema_version=MATERIAL_MANIFEST_SCHEMA_VERSION + 1),
        mutated(schema_version=0),
        mutated(schema_version=True),
        mutated(schema_version="1"),
        mutated(version=""),
        mutated(version="../x"),
        mutated(material_provenance="bogus"),
        mutated(material_source="original"),
        mutated(generator=""),
        mutated(chart_algorithm_version=CHART_ALGORITHM_VERSION + 1),
        mutated(files=[]),
        mutated(files="not-a-list"),
        dict(base, unknown="x"),
    ]
    bad_files = [
        {k: v for k, v in base["files"][0].items() if k != "name"},
        dict(base["files"][0], name="../evil.png"),
        dict(base["files"][0], name="a/b.png"),
        dict(base["files"][0], name="chart.png"),  # extension mismatch JPEG
        dict(base["files"][0], format="GIF"),
        dict(base["files"][0], width=0),
        dict(base["files"][0], width=True),
        dict(base["files"][0], height="64"),
        dict(base["files"][0], compression=""),
        dict(base["files"][0], sha256="A" * 64),
        dict(base["files"][0], sha256="0" * 63),
        dict(base["files"][0], sha256="z" * 64),
        dict(base["files"][0], bytes=-1),
        dict(base["files"][0], bytes=True),
        dict(base["files"][0], variant=-1),
        dict(base["files"][0], extra=True),
    ]
    for bad_file in bad_files:
        value = copy.deepcopy(base)
        value["files"] = [bad_file]
        bad_manifests.append(value)
    duplicate = copy.deepcopy(base)
    duplicate["files"] = [copy.deepcopy(base["files"][0]),
                          copy.deepcopy(base["files"][0])]
    bad_manifests.append(duplicate)
    wrong_composition = copy.deepcopy(base)
    wrong_composition["composition"]["total_files"] = 99
    bad_manifests.append(wrong_composition)

    for manifest in bad_manifests:
        assert material_manifest_problems(manifest), manifest


def test_verify_material_files_detects_corruption_missing_and_symlink(tmp_path):
    material = _generate_small(tmp_path / "release", version="v1")
    manifest = material.manifest
    assert verify_material_files(manifest, material.base_dir) == []

    target = material.paths[0]
    original = target.read_bytes()
    target.write_bytes(original[:-1] + bytes([original[-1] ^ 0xFF]))
    problems = verify_material_files(manifest, material.base_dir)
    assert problems
    target.write_bytes(original)

    target.unlink()
    assert verify_material_files(manifest, material.base_dir)
    target.write_bytes(original)

    wrong_dims = copy.deepcopy(manifest)
    wrong_dims["files"][0]["width"] += 1
    wrong_dims["composition"] = material_module._composition_for_files(
        wrong_dims["files"])
    problems = verify_material_files(wrong_dims, material.base_dir)
    assert any("dimension" in p for p in problems)

    if hasattr(os, "symlink"):
        target.unlink()
        other = material.paths[1]
        try:
            os.symlink(other, target)
        except OSError:
            target.write_bytes(original)
            pytest.skip("symlink not permitted")
        problems = verify_material_files(manifest, material.base_dir)
        assert any("symlink" in p for p in problems)
        target.unlink()
        target.write_bytes(original)


def test_load_material_checks_manifest_and_expected_version(tmp_path):
    material = _generate_small(tmp_path / "release", version="v1")
    loaded, problems = load_calibration_material(
        material.base_dir, expected_version="v1")
    assert problems == [] and loaded is not None
    loaded2, problems2 = load_calibration_material(
        material.base_dir, expected_version="v2")
    assert loaded2 is None and problems2

    missing, missing_problems = load_calibration_material(tmp_path / "absent")
    assert missing is None and missing_problems

    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "manifest.json").write_text("{", encoding="utf-8")
    loaded3, problems3 = load_calibration_material(corrupt_dir)
    assert loaded3 is None and problems3

    # キャッシュ済みファイルの破損は load が検出して材料を返さない。
    material.paths[0].write_bytes(b"broken")
    loaded4, problems4 = load_calibration_material(material.base_dir)
    assert loaded4 is None and problems4


# --- 取得・検証・キャッシュ -------------------------------------------------

def test_fetch_downloads_verifies_and_caches_by_version(tmp_path):
    release_v1 = tmp_path / "release-v1"
    material_v1 = _generate_small(release_v1, version="v1")
    fetcher, calls, _ = _server_from_release(release_v1)
    cache_dir = tmp_path / "cache"
    fetched = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1", cache_dir=cache_dir,
        fetcher=fetcher)
    assert isinstance(fetched, CalibrationMaterialFetch)
    assert fetched.status == "ok"
    assert fetched.ok is True
    assert fetched.cached is False
    assert fetched.material is not None
    assert fetched.material.version == "v1"
    assert fetched.material.material_source == "synthetic"
    assert fetched.material.provenance == "generated_test_charts"
    assert fetched.material.file_count == 3
    assert isinstance(fetched.elapsed_s, float) and fetched.elapsed_s >= 0.0
    assert len(calls) == 1 + 3
    cached_dir = cache_dir / "v1"
    assert (cached_dir / "manifest.json").is_file()
    for entry in material_v1.manifest["files"]:
        assert (cached_dir / entry["name"]).read_bytes() == (
            release_v1 / entry["name"]).read_bytes()

    # 同じ版は再取得しない（fetcher が呼ばれても失敗する関数に差し替えても成功）。
    def should_not_fetch(url: str) -> bytes:
        raise AssertionError(f"unexpected refetch: {url}")

    second = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1", cache_dir=cache_dir,
        fetcher=should_not_fetch)
    assert second.status == "cached"
    assert second.ok is True
    assert second.cached is True
    assert second.material is not None
    assert second.material.version == "v1"

    # 版が変わったときだけ再取得する。
    release_v2 = tmp_path / "release-v2"
    _generate_small(release_v2, version="v2")
    fetcher2, calls2, _ = _server_from_release(
        release_v2,
        "https://example.invalid/releases/download/calibration-material-v2/manifest.json")
    fetched2 = fetch_calibration_material(
        manifest_url="https://example.invalid/releases/download/calibration-material-v2/manifest.json",
        version="v2", cache_dir=cache_dir, fetcher=fetcher2)
    assert fetched2.status == "ok"
    assert fetched2.material is not None
    assert fetched2.material.version == "v2"
    assert len(calls2) == 1 + 3
    assert (cache_dir / "v1").is_dir()
    assert (cache_dir / "v2").is_dir()


@pytest.mark.parametrize("failure_mode", [
    "manifest_raises", "manifest_not_bytes", "manifest_invalid_json",
    "manifest_duplicate_keys", "manifest_version_mismatch",
    "manifest_provenance_mismatch", "manifest_material_source_mismatch",
    "file_raises", "file_size_mismatch", "file_hash_mismatch",
])
def test_fetch_failures_return_no_material_and_do_not_use_partial(
    tmp_path, failure_mode,
):
    release = tmp_path / "release"
    _generate_small(release, version="v1")
    fetcher, calls, mapping = _server_from_release(release)
    # manifest JSON を編集したケースを作る。
    manifest_bytes = mapping[MANIFEST_URL]
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    base_url = MANIFEST_URL.rsplit("/", 1)[0]
    if failure_mode == "manifest_raises":
        def fetcher(url: str) -> bytes:
            calls.append(url)
            raise OSError("offline")
    elif failure_mode == "manifest_not_bytes":
        def fetcher(url: str) -> bytes:
            calls.append(url)
            return "not bytes"  # type: ignore[return-value]
    elif failure_mode == "manifest_invalid_json":
        mapping[MANIFEST_URL] = b"{"
    elif failure_mode == "manifest_duplicate_keys":
        mapping[MANIFEST_URL] = (
            b'{"schema_version":1,"version":"v1","version":"v1"}')
    elif failure_mode == "manifest_version_mismatch":
        manifest["version"] = "v2"
        mapping[MANIFEST_URL] = json.dumps(manifest).encode("utf-8")
    elif failure_mode == "manifest_provenance_mismatch":
        manifest["material_provenance"] = "extracted_real"
        manifest["material_source"] = "original"
        mapping[MANIFEST_URL] = json.dumps(manifest).encode("utf-8")
    elif failure_mode == "manifest_material_source_mismatch":
        manifest["material_source"] = "original"
        mapping[MANIFEST_URL] = json.dumps(manifest).encode("utf-8")
    elif failure_mode == "file_raises":
        first_url = f"{base_url}/{manifest['files'][0]['name']}"

        def fetcher(url: str) -> bytes:
            calls.append(url)
            if url == first_url:
                raise OSError("connection dropped")
            return mapping[url]
    elif failure_mode == "file_size_mismatch":
        first_url = f"{base_url}/{manifest['files'][0]['name']}"
        mapping[first_url] = mapping[first_url] + b"extra"
    elif failure_mode == "file_hash_mismatch":
        first_url = f"{base_url}/{manifest['files'][0]['name']}"
        raw = bytearray(mapping[first_url])
        raw[len(raw) // 2] ^= 0xFF
        mapping[first_url] = bytes(raw)

    cache_dir = tmp_path / "cache"
    result = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1", cache_dir=cache_dir,
        fetcher=fetcher)
    assert result.status == "failed"
    assert result.ok is False
    assert result.material is None
    assert result.problems
    assert isinstance(result.elapsed_s, float) and result.elapsed_s >= 0.0
    assert not (cache_dir / "v1").exists()
    if cache_dir.exists():
        assert list(cache_dir.iterdir()) == []


def test_fetch_corrupt_cache_is_not_refetched_and_fails(tmp_path):
    release = tmp_path / "release"
    material = _generate_small(release, version="v1")
    fetcher, calls, _ = _server_from_release(release)
    cache_dir = tmp_path / "cache"
    first = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1", cache_dir=cache_dir,
        fetcher=fetcher)
    assert first.ok is True
    calls_before = len(calls)
    cached_file = cache_dir / "v1" / material.manifest["files"][0]["name"]
    raw = bytearray(cached_file.read_bytes())
    raw[0] ^= 0xFF
    cached_file.write_bytes(bytes(raw))

    def should_not_fetch(url: str) -> bytes:
        raise AssertionError("same version must not be refetched")

    second = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1", cache_dir=cache_dir,
        fetcher=should_not_fetch)
    assert second.status == "failed"
    assert second.material is None
    assert second.problems
    assert len(calls) == calls_before


@pytest.mark.parametrize("kwargs", [
    {"manifest_url": "", "version": "v1", "timeout_s": None},
    {"manifest_url": "no-url", "version": "v1", "timeout_s": None},
    {"manifest_url": MANIFEST_URL, "version": "../v1", "timeout_s": None},
    {"manifest_url": MANIFEST_URL, "version": "v1", "provenance": "bogus",
     "timeout_s": None},
    {"manifest_url": MANIFEST_URL, "version": "v1", "timeout_s": 0},
    {"manifest_url": MANIFEST_URL, "version": "v1", "timeout_s": float("nan")},
    {"manifest_url": MANIFEST_URL, "version": "v1", "timeout_s": float("inf")},
    {"manifest_url": MANIFEST_URL, "version": "v1", "timeout_s": True},
    {"manifest_url": MANIFEST_URL, "version": "v1", "timeout_s": 1.0,
     "fetcher": "not-callable"},
])
def test_fetch_validates_arguments_as_failed_result(tmp_path, kwargs):
    result = fetch_calibration_material(cache_dir=tmp_path / "cache", **kwargs)
    assert result.status == "failed"
    assert result.ok is False
    assert result.material is None
    assert result.problems


# --- 材料インターフェースと掃引への受け渡し ---------------------------------

def test_material_interface_passes_material_source_to_sweep(tmp_path):
    material = _generate_small(tmp_path / "release", version="v1")
    assert material.material_source == "synthetic"
    assert material.provenance == "generated_test_charts"
    assert len(material.paths) == 3
    context = CalibrationContext(
        app="app-a", model_identity="model-1",
        effective_provider="CPUExecutionProvider", onnx_threads=0,
        max_batch=16, fixed_batch_dim=None,
        material_source=material.material_source)

    seen: list[int] = []

    def measure(condition):
        seen.append(len(material.paths))
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers, throughput=10.0)

    result = run_calibration_sweep(
        measure=measure,
        context=context,
        material_source=material,  # 材料インターフェースをそのまま渡せる
        batch_step=1, workers_step=1, batch_ceiling=1, workers_ceiling=1,
        budget_s=120.0, knee_fraction=0.5,
    )
    assert result.status == "ok"
    assert result.payload is not None
    assert result.payload["material_source"] == "synthetic"
    assert seen == [3]

    # 実画像抽出の出所区分（original）も同じインターフェースで保存結果へ残せる。
    extracted = CalibrationMaterial(
        version="real-v1",
        manifest={"material_provenance": "extracted_real"},
        paths=material.paths,
        base_dir=material.base_dir,
        manifest_path=material.manifest_path,
        provenance="extracted_real",
        material_source=material_source_for_provenance("extracted_real"),
    )
    assert extracted.material_source == "original"
    real_context = CalibrationContext(
        app="app-a", model_identity="model-1",
        effective_provider="CPUExecutionProvider", onnx_threads=0,
        max_batch=16, fixed_batch_dim=None, material_source="original")
    real_result = run_calibration_sweep(
        measure=measure, context=real_context, material_source=extracted,
        batch_step=1, workers_step=1, batch_ceiling=1, workers_ceiling=1,
        budget_s=120.0, knee_fraction=0.5)
    assert real_result.status == "ok"
    assert real_result.payload is not None
    assert real_result.payload["material_source"] == "original"


def test_manifest_problems_accepts_extracted_real_provenance(tmp_path):
    material = _generate_small(tmp_path / "release", version="v1")
    manifest = copy.deepcopy(material.manifest)
    manifest["material_provenance"] = "extracted_real"
    manifest["material_source"] = "original"
    assert material_manifest_problems(manifest) == []


# --- 生成 CLI ---------------------------------------------------------------

def test_generate_cli_creates_charts_and_manifest(tmp_path):
    output = tmp_path / "cli-out"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "generate_calibration_charts.py"),
         "--output", str(output), "--version", "cli-v1"],
        cwd=str(tmp_path), capture_output=True, text=True, encoding="utf-8",
        timeout=180, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["version"] == "cli-v1"
    assert payload["material_source"] == "synthetic"
    assert (output / "manifest.json").is_file()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "cli-v1"
    assert manifest["composition"]["total_files"] == 24
    assert len(list(output.glob("chart-*"))) == 24
