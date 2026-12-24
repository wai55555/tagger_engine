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
    assert material_manifest_problems(base, expected_specs=_small_specs()) == []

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
        assert material_manifest_problems(manifest, expected_specs=_small_specs()), manifest


def test_verify_material_files_detects_corruption_missing_and_symlink(tmp_path):
    material = _generate_small(tmp_path / "release", version="v1")
    manifest = material.manifest
    assert verify_material_files(manifest, material.base_dir, expected_specs=_small_specs()) == []

    target = material.paths[0]
    original = target.read_bytes()
    target.write_bytes(original[:-1] + bytes([original[-1] ^ 0xFF]))
    problems = verify_material_files(manifest, material.base_dir, expected_specs=_small_specs())
    assert problems
    target.write_bytes(original)

    target.unlink()
    assert verify_material_files(
        manifest, material.base_dir, expected_specs=_small_specs())
    target.write_bytes(original)

    wrong_dims = copy.deepcopy(manifest)
    wrong_dims["material_provenance"] = "extracted_real"
    wrong_dims["material_source"] = "original"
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
        problems = verify_material_files(manifest, material.base_dir, expected_specs=_small_specs())
        assert any("symlink" in p for p in problems)
        target.unlink()
        target.write_bytes(original)


def test_load_material_checks_manifest_and_expected_version(tmp_path):
    material = _generate_small(tmp_path / "release", version="v1")
    loaded, problems = load_calibration_material(
        material.base_dir, expected_version="v1",
        expected_specs=_small_specs())
    assert problems == [] and loaded is not None
    loaded2, problems2 = load_calibration_material(
        material.base_dir, expected_version="v2",
        expected_specs=_small_specs())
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
    loaded4, problems4 = load_calibration_material(
        material.base_dir, expected_specs=_small_specs())
    assert loaded4 is None and problems4


# --- 取得・検証・キャッシュ -------------------------------------------------

def test_fetch_downloads_verifies_and_caches_by_version(tmp_path):
    release_v1 = tmp_path / "release-v1"
    material_v1 = _generate_small(release_v1, version="v1")
    fetcher, calls, _ = _server_from_release(release_v1)
    cache_dir = tmp_path / "cache"
    fetched = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1", cache_dir=cache_dir,
        fetcher=fetcher, expected_specs=_small_specs())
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
        fetcher=should_not_fetch, expected_specs=_small_specs())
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
        version="v2", cache_dir=cache_dir, fetcher=fetcher2,
        expected_specs=_small_specs())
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
        fetcher=fetcher, expected_specs=_small_specs())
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
        fetcher=fetcher, expected_specs=_small_specs())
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
        fetcher=should_not_fetch, expected_specs=_small_specs())
    assert second.status == "failed"
    assert second.material is None
    assert second.problems
    assert len(calls) == calls_before


@pytest.mark.parametrize("kwargs", [
    {"manifest_url": "", "version": "v1", "timeout_s": None},
    {"manifest_url": "no-url", "version": "v1", "timeout_s": None},
    {"manifest_url": "http://example.invalid/manifest.json", "version": "v1",
     "timeout_s": None},
    {"manifest_url": "file:///tmp/manifest.json", "version": "v1",
     "timeout_s": None},
    {"manifest_url": MANIFEST_URL + "?x=1", "version": "v1", "timeout_s": None},
    {"manifest_url": MANIFEST_URL, "version": "../v1", "timeout_s": None},
    {"manifest_url": MANIFEST_URL, "version": "v1", "provenance": "bogus",
     "timeout_s": None},
    {"manifest_url": MANIFEST_URL, "version": "v1", "timeout_s": 0},
    {"manifest_url": MANIFEST_URL, "version": "v1", "timeout_s": float("nan")},
    {"manifest_url": MANIFEST_URL, "version": "v1", "timeout_s": float("inf")},
    {"manifest_url": MANIFEST_URL, "version": "v1", "timeout_s": True},
    {"manifest_url": MANIFEST_URL, "version": "v1", "max_fetch_s": 0},
    {"manifest_url": MANIFEST_URL, "version": "v1", "max_fetch_s": True},
    {"manifest_url": MANIFEST_URL, "version": "v1", "timeout_s": 1.0,
     "fetcher": "not-callable"},
    {"manifest_url": MANIFEST_URL, "version": "v1",
     "expected_specs": []},
    {"manifest_url": MANIFEST_URL, "version": "v1",
     "expected_specs": ["not-a-spec"]},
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


# --- 取得の上限・期限・構成固定・衝突・検証強化 -------------------------

def test_default_chart_specs_is_exact_product():
    specs = default_chart_specs()
    expected = []
    for variant, (width, height) in enumerate(
            ((640, 480), (1024, 768), (1280, 720), (1600, 1200))):
        for fmt, compressions in (
            ("JPEG", ("jpeg_quality=70", "jpeg_quality=92")),
            ("PNG", ("png_compress_level=1", "png_compress_level=9")),
            ("WEBP", ("webp_quality=70", "webp_quality=92")),
        ):
            for compression in compressions:
                expected.append((width, height, fmt, compression, variant))
    assert [(s.width, s.height, s.format, s.compression, s.variant)
            for s in specs] == expected
    assert len(specs) == 24
    from collections import Counter
    assert Counter(s.compression for s in specs) == {
        "jpeg_quality=70": 4, "jpeg_quality=92": 4,
        "png_compress_level=1": 4, "png_compress_level=9": 4,
        "webp_quality=70": 4, "webp_quality=92": 4,
    }
    assert Counter(s.variant for s in specs) == {0: 6, 1: 6, 2: 6, 3: 6}


def test_render_chart_has_calibration_targets():
    width, height = 640, 480
    image = render_calibration_chart(width, height, variant=0)
    assert image.size == (width, height)
    margin = max(4, int(min(width, height) * 0.015))
    # 四隅の位置合わせバー
    assert image.getpixel((margin + 1, margin + 1)) == (230, 30, 30)
    assert image.getpixel((width - margin - 2, margin + 1)) == (30, 120, 230)
    # カラーチェッカー（先頭パッチは固定パレットの先頭色付近）
    left, top = int(width * 0.04), int(height * 0.05)
    cx, cy = left + 10, top + 10
    pixel = image.getpixel((cx, cy))
    assert pixel != (238, 238, 232)
    # グレースケール段階（16段のうち明暗両端が存在）
    x0, x1 = left, int(width * 0.48)
    y0, y1 = int(height * 0.62), int(height * 0.90)
    dark = image.getpixel((x0 + 2, (y0 + y1) // 2))
    light = image.getpixel((x1 - 3, (y0 + y1) // 2))
    assert max(dark) < 80 and min(light) > 170
    # ジーメンススター中心付近は暗/明の交互パターン
    cx, cy = int(width * 0.74), int(height * 0.60)
    row = [image.getpixel((cx + dx, cy)) for dx in range(0, 40, 2)]
    assert len({p for p in row}) >= 2


def test_generated_material_rejects_non_default_composition(tmp_path):
    release = tmp_path / "release"
    one = [CalibrationChartSpec(
        width=128, height=96, format="PNG",
        compression="png_compress_level=1", variant=0)]
    material = generate_calibration_charts(
        release, version="v1", specs=one)
    # 生成自体は期待仕様明示で可能。
    assert material.file_count == 1
    loaded, problems = load_calibration_material(
        release, expected_specs=one)
    assert problems == [] and loaded is not None
    # 既定構成を要求する入口では 1 ファイルの generated 材料を拒否。
    loaded_default, problems_default = load_calibration_material(release)
    assert loaded_default is None
    assert any("24" in p for p in problems_default)
    assert material_manifest_problems(material.manifest)
    assert verify_material_files(material.manifest, release)
    fetcher, _, _ = _server_from_release(release)
    fetched = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1",
        cache_dir=tmp_path / "cache", fetcher=fetcher)
    assert fetched.status == "failed"
    assert fetched.material is None
    assert any("24" in p for p in fetched.problems)

    # 期待仕様を渡せばその構成で取得成功する。
    fetched_ok = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1",
        cache_dir=tmp_path / "cache2", fetcher=fetcher, expected_specs=one)
    assert fetched_ok.status == "ok"
    assert fetched_ok.material is not None
    # 期待仕様と違う内容は失敗。
    other = [CalibrationChartSpec(
        width=160, height=96, format="PNG",
        compression="png_compress_level=1", variant=0)]
    mismatch = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1",
        cache_dir=tmp_path / "cache3", fetcher=fetcher, expected_specs=other)
    assert mismatch.status == "failed"
    assert mismatch.material is None


def test_manifest_problems_enforces_limits():
    manifest = json.loads(
        (Path("/tmp/mat_recheck") / "manifest.json").read_text(encoding="utf-8"))
    assert material_manifest_problems(manifest) == []
    over_files = copy.deepcopy(manifest)
    entries = over_files["files"]
    while len(entries) <= material_module.MAX_MATERIAL_FILES:
        clone = copy.deepcopy(entries[0])
        clone["name"] = f"chart-extra-{len(entries)}.jpg"
        entries.append(clone)
    assert any("more than" in p for p in material_manifest_problems(over_files))

    over_file_bytes = copy.deepcopy(manifest)
    over_file_bytes["files"][0]["bytes"] = (
        material_module.MAX_MATERIAL_FILE_BYTES + 1)
    assert any("exceeds" in p for p in material_manifest_problems(over_file_bytes))

    over_total = copy.deepcopy(manifest)
    per_file = material_module.MAX_MATERIAL_TOTAL_BYTES // len(
        over_total["files"]) + 1
    assert per_file <= material_module.MAX_MATERIAL_FILE_BYTES
    for entry in over_total["files"]:
        entry["bytes"] = per_file
    over_total["composition"] = material_module._composition_for_files(
        over_total["files"])
    assert any("total file bytes" in p
               for p in material_manifest_problems(over_total))


def test_fetch_rejects_declared_oversize_manifest_and_responses(tmp_path):
    release = tmp_path / "release"
    _generate_small(release, version="v1")
    fetcher, calls, mapping = _server_from_release(release)
    manifest = json.loads(mapping[MANIFEST_URL].decode("utf-8"))
    base_url = MANIFEST_URL.rsplit("/", 1)[0]

    # 宣言された単一ファイルサイズ超過はマニフェスト検証で落ちる。
    big_manifest = copy.deepcopy(manifest)
    big_manifest["files"][0]["bytes"] = (
        material_module.MAX_MATERIAL_FILE_BYTES + 1)
    big_manifest["composition"] = material_module._composition_for_files(
        big_manifest["files"])
    mapping[MANIFEST_URL] = json.dumps(big_manifest).encode("utf-8")
    result = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1",
        cache_dir=tmp_path / "cache", fetcher=fetcher,
        expected_specs=_small_specs())
    assert result.status == "failed"
    assert result.material is None
    assert len(calls) == 1  # ファイルは取得しない

    # 宣言サイズを超える実応答は取得後に打ち切って失敗。
    mapping[MANIFEST_URL] = json.dumps(manifest).encode("utf-8")
    first_url = f"{base_url}/{manifest['files'][0]['name']}"
    original = mapping[first_url]
    mapping[first_url] = original + b"x" * 1024
    result2 = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1",
        cache_dir=tmp_path / "cache", fetcher=fetcher,
        expected_specs=_small_specs())
    assert result2.status == "failed"
    assert result2.material is None
    assert not (tmp_path / "cache" / "v1").exists()


def test_fetch_default_fetcher_stops_reading_at_limit(monkeypatch, tmp_path):
    class HugeResponse:
        def __init__(self):
            self.reads = 0
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.closed = True
            return False

        def read(self, size):
            self.reads += 1
            return b"x" * size

    created = {}
    opened = []

    def fake_urlopen(url, timeout=None):
        response = HugeResponse()
        created["response"] = response
        opened.append((url, timeout))
        return response

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    result = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1",
        cache_dir=tmp_path / "cache")
    assert result.status == "failed"
    assert result.material is None
    # 上限超過で上限までのチャンク数＋1 回読んだ所で打ち切る。
    expected_reads = (
        material_module.MAX_MATERIAL_MANIFEST_BYTES
        // material_module._CHUNK_BYTES + 2)
    assert created["response"].reads <= expected_reads
    assert opened[0][0] == MANIFEST_URL
    assert opened[0][1] == material_module.DEFAULT_MATERIAL_FETCH_TIMEOUT_S
    assert "material fetch failed" in result.problems[0] or result.problems


def test_fetch_custom_fetcher_exceeding_limit_or_deadline_fails(tmp_path):
    release = tmp_path / "release"
    _generate_small(release, version="v1")
    _, _, mapping = _server_from_release(release)

    def huge(url):
        return b"x" * (material_module.MAX_MATERIAL_MANIFEST_BYTES + 1)

    result = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1",
        cache_dir=tmp_path / "c1", fetcher=huge)
    assert result.status == "failed"
    assert result.material is None

    calls = {"n": 0}

    def slow(url):
        calls["n"] += 1
        return mapping[url]

    result2 = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1",
        cache_dir=tmp_path / "c2", fetcher=slow, max_fetch_s=1e-9)
    assert result2.status == "failed"
    assert result2.material is None
    assert any("deadline" in p for p in result2.problems)
    assert calls["n"] == 0


def test_generate_rejects_manifest_name_collision_and_bad_paths(tmp_path):
    specs = _small_specs()
    first_name = material_module._manifest_file_name(specs[0], 1)
    with pytest.raises(ValueError):
        generate_calibration_charts(
            tmp_path / "collide", version="v1", specs=specs,
            manifest_name=first_name)
    # 大小違いでも衝突とみなす。
    with pytest.raises(ValueError):
        generate_calibration_charts(
            tmp_path / "collide-case", version="v1", specs=specs,
            manifest_name=first_name.upper())
    for bad in ("", "a/b.json", "../x.json", "CON", "a.json "):
        with pytest.raises(ValueError):
            generate_calibration_charts(
                tmp_path / "bad-manifest", version="v1", specs=specs,
                manifest_name=bad)
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(ValueError):
        generate_calibration_charts(link, version="v1", specs=specs)
    # 生成後に返却値が実ファイルと一致している（再検証済み）。
    out = tmp_path / "ok"
    material = generate_calibration_charts(out, version="v1", specs=specs)
    assert verify_material_files(
        material.manifest, out, expected_specs=specs) == []
    assert material.manifest_path.read_bytes() == (
        out / "manifest.json").read_bytes()


def test_manifest_problems_rejects_windows_and_case_duplicate_names(tmp_path):
    material = _generate_small(tmp_path / "release", version="v1")
    base = material.manifest
    for bad_name in ("CON.png", "aux.jpg", "a:b.png", "name.png.", " name.png",
                     "chart/evil.png", "chart\\evil.png", "chart\x00.png"):
        value = copy.deepcopy(base)
        value["files"][0]["name"] = bad_name
        value["composition"] = material_module._composition_for_files(
            value["files"])
        assert material_manifest_problems(
            value, expected_specs=_small_specs()), bad_name
    duplicate_case = copy.deepcopy(base)
    duplicate_case["files"][1]["name"] = duplicate_case["files"][0]["name"].upper()
    duplicate_case["composition"] = material_module._composition_for_files(
        duplicate_case["files"])
    assert material_manifest_problems(
        duplicate_case, expected_specs=_small_specs())


def test_verify_rejects_truncated_image_body(tmp_path):
    material = _generate_small(tmp_path / "release", version="v1")
    target = material.paths[0]
    original = target.read_bytes()
    truncated = original[: len(original) // 2]
    # ヘッダは読めるが本体が切り詰められたファイルを作り、マニフェストを
    # その内容に合わせて自己整合させる（ハッシュは一致するがデコード不能）。
    target.write_bytes(truncated)
    manifest = copy.deepcopy(material.manifest)
    manifest["files"][0]["bytes"] = len(truncated)
    manifest["files"][0]["sha256"] = material_module._sha256_bytes(truncated)
    manifest["composition"] = material_module._composition_for_files(
        manifest["files"])
    problems = verify_material_files(
        manifest, material.base_dir, expected_specs=_small_specs())
    assert any("unreadable" in p or "mismatch" in p for p in problems)


def test_load_rejects_unsafe_manifest_name(tmp_path):
    root = tmp_path / "mat"
    root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    for bad in ("../outside.json", "/etc/passwd", "sub/dir.json", "CON", ""):
        material, problems = load_calibration_material(
            root, manifest_name=bad)
        assert material is None and problems


def test_fetch_and_load_extracted_real_end_to_end(tmp_path):
    release = tmp_path / "real-release"
    specs = _small_specs()
    material = generate_calibration_charts(
        release, version="real-v1", specs=specs)
    manifest = copy.deepcopy(material.manifest)
    manifest["material_provenance"] = "extracted_real"
    manifest["material_source"] = "original"
    (release / "manifest.json").write_bytes(
        material_module._manifest_bytes(manifest))
    real_url = (
        "https://example.invalid/releases/download/real-v1/manifest.json")
    fetcher, calls, _ = _server_from_release(
        release, manifest_url=real_url)
    cache_dir = tmp_path / "cache"
    fetched = fetch_calibration_material(
        manifest_url=real_url,
        version="real-v1", cache_dir=cache_dir,
        provenance="extracted_real", fetcher=fetcher,
        expected_specs=specs)
    assert fetched.status == "ok"
    assert fetched.material is not None
    assert fetched.material.provenance == "extracted_real"
    assert fetched.material.material_source == "original"
    assert len(calls) == 1 + len(specs)
    loaded, problems = load_calibration_material(
        cache_dir / "real-v1", expected_specs=specs)
    assert problems == [] and loaded is not None
    assert loaded.material_source == "original"
    # 既定構成は要求しない（extracted_real は柔軟）。
    loaded2, problems2 = load_calibration_material(cache_dir / "real-v1")
    assert problems2 == [] and loaded2 is not None
    # provenance と material_source の不整合は CalibrationMaterial でも拒否。
    with pytest.raises(ValueError):
        CalibrationMaterial(
            version="x", manifest={}, paths=(),
            base_dir=tmp_path, manifest_path=tmp_path / "m.json",
            provenance="extracted_real", material_source="synthetic")
    with pytest.raises(ValueError):
        CalibrationMaterial(
            version="x",
            manifest={"material_provenance": "generated_test_charts"},
            paths=(), base_dir=tmp_path, manifest_path=tmp_path / "m.json",
            provenance="extracted_real", material_source="original")


def test_measure_tool_rejects_missing_empty_and_unreadable(tmp_path):
    import subprocess as sp

    tool = ROOT / "tools" / "measure_calibration_chart_decode.py"
    charts = tmp_path / "charts"
    charts.mkdir()
    real = tmp_path / "real"
    real.mkdir()
    # 空ディレクトリ
    proc = sp.run(
        [sys.executable, str(tool), "--charts-dir", str(charts),
         "--real-dir", str(real)],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert proc.returncode == 2
    assert "no chart images" in proc.stderr
    # 不存在ディレクトリ
    proc2 = sp.run(
        [sys.executable, str(tool), "--charts-dir", str(tmp_path / "absent"),
         "--real-dir", str(real)],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert proc2.returncode == 2
    assert "does not exist" in proc2.stderr
    # 読取不能画像は黙って除外せずエラー
    (charts / "bad.png").write_bytes(b"not an image")
    proc3 = sp.run(
        [sys.executable, str(tool), "--charts-dir", str(charts),
         "--real-dir", str(real)],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert proc3.returncode == 2
    assert "cannot be read" in proc3.stderr

    # 正常系: ms/Mpx の単位と形式別比・解像度分布・環境が返る。
    ok_charts = tmp_path / "ok-charts"
    ok_charts.mkdir()
    import importlib

    Image = importlib.import_module("PIL.Image")
    Image.new("RGB", (64, 48), (10, 20, 30)).save(ok_charts / "a.png")
    ok_real = tmp_path / "ok-real"
    ok_real.mkdir()
    Image.new("RGB", (80, 60), (40, 50, 60)).save(ok_real / "r.png")
    proc4 = sp.run(
        [sys.executable, str(tool), "--charts-dir", str(ok_charts),
         "--real-dir", str(ok_real), "--repeats", "1"],
        capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)
    assert proc4.returncode == 0, proc4.stderr
    payload = json.loads(proc4.stdout)
    charts_stats = payload["charts"]
    assert charts_stats["count"] == 1
    assert charts_stats["resolutions"] == {"64x48": 1}
    assert "PNG" in charts_stats["by_format"]
    assert "PNG" in payload["ratio_by_format"]
    assert payload["environment"]["pillow"]
    # 1 メガピクセル未満の画像で ms/Mpx は ms より大きくなる（単位が ms/Mpx）。
    ms = charts_stats["by_format"]["PNG"]["median_ms_per_megapixel"]
    time_ms = charts_stats["median_time_ms"]
    megapixels = 64 * 48 / 1_000_000.0
    assert abs(ms - time_ms / megapixels) < 1e-6
