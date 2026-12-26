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
                             compression="jpeg_quality=74_progressive_444",
                             variant=0),
        CalibrationChartSpec(width=128, height=96, format="PNG",
                             compression="png_compress_level=8", variant=0),
        CalibrationChartSpec(width=96, height=64, format="WEBP",
                             compression="webp_lossless", variant=1),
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


@pytest.fixture(scope="module")
def default_charts(tmp_path_factory):
    """既定 24 ファイル構成をテストモジュールで 1 回だけ生成して共有する。

    共有 fixture のファイルは読み取り専用として扱う（変更するテストは
    tmp_path に別途生成する）。
    """
    directory = tmp_path_factory.mktemp("default-charts")
    return generate_calibration_charts(directory, version="1")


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
    assert CHART_ALGORITHM_VERSION == 3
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
    assert len(specs) == 18
    assert len(material_module._CHART_DESIGNS) == 18
    assert {s.format for s in specs} == {"JPEG", "PNG", "WEBP"}
    assert {f"{s.width}x{s.height}" for s in specs} == {
        "640x480", "1024x768", "1280x720", "1600x1200"}
    assert all(min(s.width, s.height) > 448 for s in specs)
    # 絵柄は 1 ファイル 1 絵柄（同じ絵柄を条件違いで複製しない）。
    assert sorted(s.variant for s in specs) == list(range(18))
    from collections import Counter
    assert Counter(s.format for s in specs) == {"JPEG": 6, "PNG": 6, "WEBP": 6}
    assert Counter(s.compression for s in specs) == {
        "jpeg_quality=74_progressive_444": 3,
        "jpeg_quality=78_progressive_444": 3,
        "png_compress_level=8": 3, "png_compress_level=9": 3,
        "webp_lossless": 3, "webp_quality=98": 3,
    }
    assert Counter(f"{s.width}x{s.height}" for s in specs) == {
        "640x480": 4, "1024x768": 5, "1280x720": 4, "1600x1200": 5}
    triples = {(s.variant, s.format, s.width, s.height, s.compression)
               for s in specs}
    assert len(triples) == 18


# --- 生成・決定論性・チャート設計 -------------------------------------------

def test_generate_default_charts_manifest_and_verify(default_charts):
    material = default_charts
    assert isinstance(material, CalibrationMaterial)
    assert material.version == "1"
    assert material.provenance == "generated_test_charts"
    assert material.material_source == "synthetic"
    assert material.file_count == 18
    assert len(material.paths) == 18
    assert all(path.is_file() for path in material.paths)
    manifest = material.manifest
    assert manifest["schema_version"] == MATERIAL_MANIFEST_SCHEMA_VERSION
    assert manifest["version"] == "1"
    assert manifest["material_provenance"] == "generated_test_charts"
    assert manifest["material_source"] == "synthetic"
    assert manifest["chart_algorithm_version"] == CHART_ALGORITHM_VERSION
    comp = manifest["composition"]
    assert comp["total_files"] == 18
    assert comp["formats"] == {"JPEG": 6, "PNG": 6, "WEBP": 6}
    assert comp["resolutions"] == {
        "1024x768": 5, "1280x720": 4, "1600x1200": 5, "640x480": 4}
    assert comp["compression"] == {
        "JPEG": {
            "jpeg_quality=74_progressive_444": 3,
            "jpeg_quality=78_progressive_444": 3,
        },
        "PNG": {
            "png_compress_level=8": 3, "png_compress_level=9": 3,
        },
        "WEBP": {
            "webp_lossless": 3, "webp_quality=98": 3,
        },
    }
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
         "compression": "png_compress_level=8"},
        {"width": True, "height": 64, "format": "PNG",
         "compression": "png_compress_level=8"},
        {"width": 64, "height": 9000, "format": "PNG",
         "compression": "png_compress_level=8"},
        {"width": 64, "height": 64, "format": "GIF", "compression": "x"},
        {"width": 64, "height": 64, "format": "JPEG",
         "compression": "png_compress_level=8"},
        {"width": 64, "height": 64, "format": "PNG",
         "compression": "png_compress_level=8", "variant": -1},
        {"width": 64, "height": 64, "format": "PNG",
         "compression": "png_compress_level=8", "variant": True},
    ):
        with pytest.raises(ValueError):
            CalibrationChartSpec(**kwargs)


def test_generate_rejects_unknown_design_variant_before_writing(tmp_path):
    # variant は絵柄 index 0..17。未知 index は全 spec の事前検証で弾き、
    # 部分的な画像・ディレクトリを残さない（書き込み前に拒否）。
    output = tmp_path / "partial"
    specs = [
        CalibrationChartSpec(width=64, height=48, format="PNG",
                             compression="png_compress_level=8", variant=0),
        CalibrationChartSpec(width=64, height=48, format="PNG",
                             compression="png_compress_level=8", variant=99),
    ]
    with pytest.raises(ValueError):
        generate_calibration_charts(output, version="v1", specs=specs)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []
    for bad in (18, 99):
        with pytest.raises(ValueError):
            generate_calibration_charts(
                tmp_path / f"bad-{bad}", version="v1",
                specs=[CalibrationChartSpec(
                    width=32, height=32, format="PNG",
                    compression="png_compress_level=8", variant=bad)])
        assert not (tmp_path / f"bad-{bad}").exists()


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
    # 単色・無意味な一様画像ではない（絵柄 2 は面主体なので色数は少なめ）。
    assert colors is not None and len(colors) >= 16
    margin = max(4, int(min(320, 240) * 0.015))
    # 位置合わせバー（左上は赤系、右上は青系）
    assert first.getpixel((margin + 1, margin + 1)) == (230, 30, 30)
    right_x = 320 - margin - max(4, margin * 2) * 3 + 2
    assert first.getpixel((right_x, margin + 1)) == (30, 120, 230)
    # 18 種の絵柄はすべて異なる画素列を生成し、未知の index は拒否する。
    fingerprints = {
        render_calibration_chart(192, 144, variant=index).tobytes()
        for index in range(18)
    }
    assert len(fingerprints) == 18
    for bad in (18, -1, True):
        with pytest.raises(ValueError):
            render_calibration_chart(64, 64, variant=bad)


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




def test_verify_material_files_rejects_symlink(tmp_path):
    if not hasattr(os, "symlink"):
        pytest.skip("symlink not supported on this platform")
    material = _generate_small(tmp_path / "release", version="v1")
    manifest = material.manifest
    target = material.paths[0]
    other = material.paths[1]
    target.unlink()
    try:
        os.symlink(other, target)
    except (OSError, NotImplementedError):
        pytest.skip("symlink not permitted in this environment")
    problems = verify_material_files(
        manifest, material.base_dir, expected_specs=_small_specs())
    assert any("symlink" in p for p in problems)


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
    assert manifest["composition"]["total_files"] == 18
    assert len(list(output.glob("chart-*"))) == 18


# --- 取得の上限・期限・構成固定・衝突・検証強化 -------------------------

def test_default_chart_specs_is_exact_product():
    specs = default_chart_specs()
    # (design index, width, height, format, compression) の割り当てを固定する。
    expected = (
        (9, 1600, 1200, "JPEG", "jpeg_quality=78_progressive_444"),
        (4, 1280, 720, "JPEG", "jpeg_quality=74_progressive_444"),
        (14, 1600, 1200, "JPEG", "jpeg_quality=74_progressive_444"),
        (17, 1024, 768, "JPEG", "jpeg_quality=78_progressive_444"),
        (5, 1024, 768, "JPEG", "jpeg_quality=74_progressive_444"),
        (7, 640, 480, "JPEG", "jpeg_quality=78_progressive_444"),
        (0, 1024, 768, "PNG", "png_compress_level=8"),
        (1, 640, 480, "PNG", "png_compress_level=9"),
        (10, 1600, 1200, "PNG", "png_compress_level=8"),
        (6, 1280, 720, "PNG", "png_compress_level=9"),
        (8, 1280, 720, "PNG", "png_compress_level=8"),
        (11, 640, 480, "PNG", "png_compress_level=9"),
        (12, 1600, 1200, "WEBP", "webp_lossless"),
        (13, 1280, 720, "WEBP", "webp_quality=98"),
        (16, 1024, 768, "WEBP", "webp_quality=98"),
        (3, 640, 480, "WEBP", "webp_quality=98"),
        (2, 1024, 768, "WEBP", "webp_lossless"),
        (15, 1600, 1200, "WEBP", "webp_lossless"),
    )
    assert [(s.variant, s.width, s.height, s.format, s.compression)
            for s in specs] == list(expected)
    assert list(material_module._CHART_DESIGNS) == [
        "color-checker", "gray-wedge", "flat-shapes", "color-bars",
        "gradient-smooth", "sharp-edges", "text-lines", "line-art",
        "checkerboard", "siemens-star", "halftone-dots",
        "resolution-wedges", "noise-fine", "noise-color",
        "compression-texture", "photo-like", "photo-texture",
        "calibration-board",
    ]

def test_render_chart_has_calibration_targets():
    width, height = 640, 480
    image = render_calibration_chart(width, height, variant=0)
    assert image.size == (width, height)
    margin = max(4, int(min(width, height) * 0.015))
    # 四隅の位置合わせバー（全絵柄共通）
    assert image.getpixel((margin + 1, margin + 1)) == (230, 30, 30)
    assert image.getpixel((width - margin - 2, margin + 1)) == (30, 120, 230)
    # 絵柄 0（color-checker）: チェッカー先頭パッチと 21 段階調の明暗両端。
    left, top = int(width * 0.04), int(height * 0.05)
    pixel = image.getpixel((left + 10, top + 10))
    assert pixel[0] > pixel[2] and pixel != (238, 238, 232)
    right = int(width * 0.96)
    y = int(height * 0.80)
    dark = image.getpixel((left + 2, y))
    light = image.getpixel((right - 3, y))
    assert max(dark) < 80 and min(light) > 170
    # 絵柄 9（siemens-star）: 中心付近は暗/明の交互パターン。
    star = render_calibration_chart(width, height, variant=9)
    cx, cy = width // 2, height // 2 + 1
    row = [star.getpixel((cx + dx, cy)) for dx in range(0, 40, 2)]
    assert len({p for p in row}) >= 2
    # 絵柄 17（calibration-board）: チェッカーとスターを含む。
    board = render_calibration_chart(width, height, variant=17)
    assert board.getpixel((left + 10, top + 10)) != (238, 238, 232)
    assert board.getpixel((int(width * 0.74), int(height * 0.60))) != (
        238, 238, 232)

def test_generated_material_rejects_non_default_composition(tmp_path):
    release = tmp_path / "release"
    one = [CalibrationChartSpec(
        width=128, height=96, format="PNG",
        compression="png_compress_level=8", variant=0)]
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
    assert any("18" in p for p in problems_default)
    assert material_manifest_problems(material.manifest)
    assert verify_material_files(material.manifest, release)
    fetcher, _, _ = _server_from_release(release)
    fetched = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1",
        cache_dir=tmp_path / "cache", fetcher=fetcher)
    assert fetched.status == "failed"
    assert fetched.material is None
    assert any("18" in p for p in fetched.problems)

    # 期待仕様を渡せばその構成で取得成功する。
    fetched_ok = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1",
        cache_dir=tmp_path / "cache2", fetcher=fetcher, expected_specs=one)
    assert fetched_ok.status == "ok"
    assert fetched_ok.material is not None
    # 期待仕様と違う内容は失敗。
    other = [CalibrationChartSpec(
        width=160, height=96, format="PNG",
        compression="png_compress_level=8", variant=0)]
    mismatch = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1",
        cache_dir=tmp_path / "cache3", fetcher=fetcher, expected_specs=other)
    assert mismatch.status == "failed"
    assert mismatch.material is None


def test_manifest_problems_enforces_limits(default_charts):
    manifest = default_charts.manifest
    assert material_manifest_problems(manifest) == []
    over_files = copy.deepcopy(manifest)
    entries = over_files["files"]
    while len(entries) <= material_module.MAX_MATERIAL_FILES:
        clone = copy.deepcopy(entries[0])
        clone["name"] = f"chart-extra-{len(entries)}.jpg"
        entries.append(clone)
    assert any(
        f"more than {material_module.MAX_MATERIAL_FILES}" in p
        for p in material_manifest_problems(over_files))

    over_file_bytes = copy.deepcopy(manifest)
    over_file_bytes["files"][0]["bytes"] = (
        material_module.MAX_MATERIAL_FILE_BYTES + 1)
    assert any(
        f"exceeds {material_module.MAX_MATERIAL_FILE_BYTES} bytes" in p
        for p in material_manifest_problems(over_file_bytes))

    over_total = copy.deepcopy(manifest)
    per_file = material_module.MAX_MATERIAL_TOTAL_BYTES // len(
        over_total["files"]) + 1
    assert per_file <= material_module.MAX_MATERIAL_FILE_BYTES
    for entry in over_total["files"]:
        entry["bytes"] = per_file
    over_total["composition"] = material_module._composition_for_files(
        over_total["files"])
    assert any(
        f"total file bytes exceed {material_module.MAX_MATERIAL_TOTAL_BYTES}" in p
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

    def fake_open(url, timeout=None, deadline=None):
        response = HugeResponse()
        created["response"] = response
        opened.append((url, timeout))
        return response

    monkeypatch.setattr(material_module, "_open_url", fake_open)
    result = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v2",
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
    assert result.problems


def test_fetch_default_fetcher_enforces_overall_deadline_during_drip(
    monkeypatch, tmp_path,
):
    """低速 drip 応答でも読み込み中に全体期限で打ち切る。"""
    clock = {"now": 1000.0}
    monkeypatch.setattr(material_module.time, "monotonic", lambda: clock["now"])

    class FakeSocket:
        def __init__(self):
            self.timeouts = []

        def settimeout(self, value):
            self.timeouts.append(value)

    class DripResponse:
        def __init__(self):
            self.sock = FakeSocket()
            self.reads = 0
            self.closed = False
            self.fp = type("FP", (), {
                "raw": type("RAW", (), {"_sock": self.sock})()})()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.closed = True
            return False

        def read1(self, size):
            self.reads += 1
            # 1 チャンクごとに 40 秒進む低速 drip（timeout より間隔は短い）。
            clock["now"] += 40.0
            return b"x" * 16

    created = {}
    opened = []

    def fake_open(url, timeout=None, deadline=None):
        response = DripResponse()
        created["response"] = response
        opened.append((url, timeout))
        return response

    monkeypatch.setattr(material_module, "_open_url", fake_open)
    result = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v2",
        cache_dir=tmp_path / "cache", max_fetch_s=100.0)
    assert result.status == "failed"
    assert result.material is None
    assert any("deadline" in p for p in result.problems)
    # 100 秒期限なので 3 チャンク前後で終わり、無期限に読み続けない。
    assert created["response"].reads <= 4
    assert created["response"].closed is True
    # 読み込みごとに残り時間がソケット timeout へ反映される（100→60→20）。
    assert created["response"].sock.timeouts[0] == 30.0
    assert created["response"].sock.timeouts[1] == 30.0
    assert abs(created["response"].sock.timeouts[2] - 20.0) < 1e-6
    # urlopen へは既定 timeout と残り時間の小さい方が渡る。
    assert opened[0][1] == material_module.DEFAULT_MATERIAL_FETCH_TIMEOUT_S


def test_fetch_default_fetcher_detects_deadline_after_read_and_timeout_errors(
    monkeypatch, tmp_path,
):
    clock = {"now": 500.0}
    monkeypatch.setattr(material_module.time, "monotonic", lambda: clock["now"])

    class SlowResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read1(self, size):
            clock["now"] += 60.0
            return b"x" * 16

    calls = {"n": 0}

    def fake_open(url, timeout=None, deadline=None):
        calls["n"] += 1
        return SlowResponse()

    monkeypatch.setattr(material_module, "_open_url", fake_open)
    result = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v2",
        cache_dir=tmp_path / "cache", timeout_s=5.0, max_fetch_s=50.0)
    assert result.status == "failed"
    assert result.material is None
    # 1 回の read で期限を超えてもチャンク後チェックで打ち切る。
    assert calls["n"] == 1
    assert any("deadline" in p for p in result.problems)

    # ソケットタイムアウトで deadline を過ぎている場合は deadline として報告。
    clock["now"] = 1000.0

    class TimeoutAtDeadline:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read1(self, size):
            clock["now"] += 100.0
            raise TimeoutError("timed out")

    monkeypatch.setattr(
        material_module, "_open_url",
        lambda url, timeout=None, deadline=None: TimeoutAtDeadline())
    result2 = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v2",
        cache_dir=tmp_path / "cache2", timeout_s=5.0, max_fetch_s=20.0)
    assert result2.status == "failed"
    assert any("deadline" in p for p in result2.problems)


def test_fetch_explicit_timeout_and_remaining_time_propagation(
    monkeypatch, tmp_path,
):
    clock = {"now": 2000.0}
    monkeypatch.setattr(material_module.time, "monotonic", lambda: clock["now"])
    opened = []

    class EmptyResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read1(self, size):
            return b""

    def fake_open(url, timeout=None, deadline=None):
        opened.append((url, timeout))
        return EmptyResponse()

    monkeypatch.setattr(material_module, "_open_url", fake_open)
    result = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v2",
        cache_dir=tmp_path / "cache", timeout_s=7.0, max_fetch_s=100.0)
    # マニフェスト応答が空なので失敗するが、timeout の伝播を確認できる。
    assert result.status == "failed"
    assert opened[0][1] == 7.0

    # 全体期限の残りが timeout_s より短ければ残り時間へ絞る。
    clock["now"] = 3000.0
    opened.clear()
    release = tmp_path / "release-remaining"
    material = _generate_small(release, version="v4")
    manifest_bytes = (release / "manifest.json").read_bytes()
    base_url = MANIFEST_URL.rsplit("/", 1)[0]
    file_map = {
        f"{base_url}/{entry['name']}": (release / entry["name"]).read_bytes()
        for entry in material.manifest["files"]
    }
    file_map[MANIFEST_URL] = manifest_bytes

    class ChunkResponse:
        def __init__(self, data: bytes):
            self.data = data
            self.offset = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read1(self, size):
            chunk = self.data[self.offset:self.offset + size]
            self.offset += len(chunk)
            return chunk

    def advancing_open(url, timeout=None, deadline=None):
        opened.append((url, timeout))
        clock["now"] += 0.4
        return ChunkResponse(file_map[url])

    monkeypatch.setattr(material_module, "_open_url", advancing_open)
    # 期限 1 秒、timeout 30 秒 → open 時の残り 1 秒、後のファイル取得は
    # 0.6 秒 → 0.2 秒と残り時間へ絞られ、3 回目の open 後に期限超過で失敗する。
    result2 = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v4",
        cache_dir=tmp_path / "cache2", max_fetch_s=1.0,
        expected_specs=_small_specs())
    assert result2.status == "failed"
    assert result2.material is None
    assert any("deadline" in p for p in result2.problems)
    assert len(opened) >= 3
    assert opened[0][1] == pytest.approx(1.0)
    assert opened[1][1] == pytest.approx(0.6)
    assert opened[2][1] == pytest.approx(0.2)
    assert all(entry[1] < 1.0 for entry in opened[1:])

def test_fetch_custom_fetcher_exceeding_limit_or_deadline_fails(
    monkeypatch, tmp_path,
):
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

    # 期限切れを実時間の解像度に依存させず、時計を進めて決定的に確認する
    # （Windows の粗い monotonic でも同じ結果になる）。
    clock = {"now": 1000.0}

    def advancing_monotonic():
        clock["now"] += 0.5
        return clock["now"]

    monkeypatch.setattr("time.monotonic", advancing_monotonic)
    calls = {"n": 0}

    def slow(url):
        calls["n"] += 1
        return mapping[url]

    result2 = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v1",
        cache_dir=tmp_path / "c2", fetcher=slow, max_fetch_s=0.1)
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
    # 生成後に返却値が実ファイルと一致している（再検証済み）。
    out = tmp_path / "ok"
    material = generate_calibration_charts(out, version="v1", specs=specs)
    assert verify_material_files(
        material.manifest, out, expected_specs=specs) == []
    assert material.manifest_path.read_bytes() == (
        out / "manifest.json").read_bytes()


def test_generate_rejects_symlink_output_dir(tmp_path):
    if not hasattr(os, "symlink"):
        pytest.skip("symlink not supported on this platform")
    specs = _small_specs()
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlink not permitted in this environment")
    with pytest.raises(ValueError):
        generate_calibration_charts(link, version="v1", specs=specs)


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


def test_https_redirect_handler_rejects_non_https_location():
    import urllib.error
    import urllib.request

    handler = material_module._make_redirect_handler()

    request = urllib.request.Request(MANIFEST_URL)
    for location in (
            "http://example.invalid/evil.json",
            "ftp://example.invalid/evil.json",
            "file:///etc/passwd"):
        with pytest.raises(urllib.error.URLError):
            handler.redirect_request(
                request, None, 302, "Found", {}, location)
    # https へのリダイレクトは許可される（GitHub Release の https→https を壊さない）。
    allowed = handler.redirect_request(
        request, None, 302, "Found", {},
        "https://objects.githubusercontent.com/asset?token=abc")
    assert isinstance(allowed, urllib.request.Request)
    assert allowed.full_url.startswith("https://objects.githubusercontent.com/")


def test_generated_default_composition_rejects_wrong_label_name_or_variant(
    default_charts,
):
    material = default_charts
    base = material.manifest
    assert len(base["files"]) == 18
    assert material_manifest_problems(base) == []

    # 18 件のまま自己整合のまま、圧縮ラベルだけ 1 件差し替え。
    wrong_compression = copy.deepcopy(base)
    first = wrong_compression["files"][0]
    first["compression"] = "jpeg_quality=50"
    wrong_compression["composition"] = material_module._composition_for_files(
        wrong_compression["files"])
    assert any("expected generated chart spec" in p
               for p in material_manifest_problems(wrong_compression))

    # 18 件のまま自己整合のまま、ファイル名だけ差し替え。
    wrong_name = copy.deepcopy(base)
    wrong_name["files"][0]["name"] = "chart-99-640x480-jpeg-jpeg-quality70.jpg"
    wrong_name["composition"] = material_module._composition_for_files(
        wrong_name["files"])
    assert any("expected generated chart spec" in p
               for p in material_manifest_problems(wrong_name))

    # 18 件のまま自己整合のまま、variant だけ差し替え。
    wrong_variant = copy.deepcopy(base)
    wrong_variant["files"][0]["variant"] = 3
    wrong_variant["composition"] = material_module._composition_for_files(
        wrong_variant["files"])
    assert any("expected generated chart spec" in p
               for p in material_manifest_problems(wrong_variant))

    # 形式だけ差し替え（拡張子は形式に合わせて自己整合を保つ）。
    wrong_format = copy.deepcopy(base)
    entry = wrong_format["files"][0]
    entry["format"] = "PNG"
    entry["compression"] = "png_compress_level=8"
    entry["name"] = entry["name"].rsplit(".", 1)[0] + ".png"
    wrong_format["composition"] = material_module._composition_for_files(
        wrong_format["files"])
    assert any("expected generated chart spec" in p
               for p in material_manifest_problems(wrong_format))

    # 期待仕様を明示すればその構成を許可する。
    assert material_manifest_problems(wrong_variant, expected_specs=(
        CalibrationChartSpec(
            width=640, height=480, format="JPEG",
            compression="jpeg_quality=74_progressive_444", variant=0),
    ))  # 件数不一致で拒否


def test_generated_expected_specs_reject_unknown_design_variant(default_charts):
    # generated_test_charts では expected_specs の variant も絵柄 index に
    # 限定する（再生成できない材料を受け入れない）。extracted_real の variant は
    # 呼び出し側の出所識別子なので上限を課さない。
    base = copy.deepcopy(default_charts.manifest)
    assert material_manifest_problems(base) == []
    bad_spec = CalibrationChartSpec(
        width=640, height=480, format="PNG",
        compression="png_compress_level=8", variant=99)
    problems = material_manifest_problems(base, expected_specs=[bad_spec])
    assert any("not a known chart design" in p for p in problems)

    extracted = copy.deepcopy(base)
    extracted["material_provenance"] = "extracted_real"
    extracted["material_source"] = "original"
    entry = extracted["files"][0]
    entry["variant"] = 99
    extracted["composition"] = material_module._composition_for_files(
        extracted["files"])
    allowed_spec = CalibrationChartSpec(
        width=entry["width"], height=entry["height"], format=entry["format"],
        compression=entry["compression"], variant=99)
    # 1 件だけの extracted_real 構成として固定すれば variant=99 を許可する。
    one_file = copy.deepcopy(extracted)
    one_file["files"] = [entry]
    one_file["composition"] = material_module._composition_for_files(
        one_file["files"])
    assert material_manifest_problems(one_file, expected_specs=[allowed_spec]) == []


def test_measure_tool_ratio_values_and_direction_are_pinned(tmp_path):
    import importlib
    import subprocess as sp

    Image = importlib.import_module("PIL.Image")
    tool = ROOT / "tools" / "measure_calibration_chart_decode.py"
    charts = tmp_path / "charts"
    charts.mkdir()
    real = tmp_path / "real"
    real.mkdir()
    # 同じ画像・同じ形式なら比は 1x 方向（charts / real）。
    Image.new("RGB", (64, 48), (10, 20, 30)).save(charts / "a.png")
    Image.new("RGB", (64, 48), (40, 50, 60)).save(real / "r.png")
    proc = sp.run(
        [sys.executable, str(tool), "--charts-dir", str(charts),
         "--real-dir", str(real), "--repeats", "1"],
        capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    ratio = payload["ratio_by_format"]["PNG"]
    assert ratio["chart_count"] == 1
    assert ratio["real_count"] == 1
    assert ratio["ratio_mean_ms_per_megapixel"] is not None
    assert ratio["ratio_median_ms_per_megapixel"] is not None
    chart_ms = payload["charts"]["by_format"]["PNG"]["median_ms_per_megapixel"]
    real_ms = payload["real"]["by_format"]["PNG"]["median_ms_per_megapixel"]
    assert ratio["ratio_median_ms_per_megapixel"] == pytest.approx(
        chart_ms / real_ms)
    assert ratio["ratio_mean_ms_per_megapixel"] == pytest.approx(
        payload["charts"]["by_format"]["PNG"]["mean_ms_per_megapixel"]
        / payload["real"]["by_format"]["PNG"]["mean_ms_per_megapixel"])
    # 比の向きは charts / real。等式 assert は上で固定済みなので範囲 assert は
    # 置かない（単一サンプルの計時ゆらぎで flake するだけのため）。
    assert payload["ratio_median_ms_per_megapixel"] == pytest.approx(
        payload["charts"]["median_ms_per_megapixel"]
        / payload["real"]["median_ms_per_megapixel"])
    assert payload["ratio_mean_ms_per_megapixel"] == pytest.approx(
        payload["charts"]["mean_ms_per_megapixel"]
        / payload["real"]["mean_ms_per_megapixel"])
    env = payload["environment"]
    # cpu は best-effort（取得できない環境では None を許す契約）。空文字列・
    # 0・bool は通さない。
    assert "cpu" in env
    assert env["cpu"] is None or (
        isinstance(env["cpu"], str) and env["cpu"].strip() != "")
    logical = env["logical_cpus"]
    assert logical is None or (
        isinstance(logical, int) and not isinstance(logical, bool) and logical > 0)
    for key in ("pillow", "numpy", "python"):
        assert isinstance(env[key], str) and env[key].strip()

    # charts 側が 4 倍のピクセル数なら ms/Mpx 比は概ね 1x のまま、
    # charts を巨大にした分だけ時間は増えるが画像あたり cost は正規化される。
    big_charts = tmp_path / "big-charts"
    big_charts.mkdir()
    Image.new("RGB", (128, 96), (10, 20, 30)).save(big_charts / "a.png")
    proc2 = sp.run(
        [sys.executable, str(tool), "--charts-dir", str(big_charts),
         "--real-dir", str(real), "--repeats", "1"],
        capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)
    assert proc2.returncode == 0, proc2.stderr
    payload2 = json.loads(proc2.stdout)
    ratio2 = payload2["ratio_by_format"]["PNG"]
    assert ratio2["ratio_median_ms_per_megapixel"] == pytest.approx(
        payload2["charts"]["by_format"]["PNG"]["median_ms_per_megapixel"]
        / payload2["real"]["by_format"]["PNG"]["median_ms_per_megapixel"])
    assert payload2["charts"]["resolutions"] == {"128x96": 1}
    assert payload2["real"]["resolutions"] == {"64x48": 1}


def test_measure_tool_rejects_bad_real_side_inputs(tmp_path):
    import importlib
    import subprocess as sp

    Image = importlib.import_module("PIL.Image")
    tool = ROOT / "tools" / "measure_calibration_chart_decode.py"
    charts = tmp_path / "charts"
    charts.mkdir()
    Image.new("RGB", (64, 48), (10, 20, 30)).save(charts / "a.png")

    # real 側が不存在
    proc = sp.run(
        [sys.executable, str(tool), "--charts-dir", str(charts),
         "--real-dir", str(tmp_path / "absent")],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert proc.returncode == 2
    assert "does not exist" in proc.stderr
    # real 側が空
    empty = tmp_path / "empty-real"
    empty.mkdir()
    proc2 = sp.run(
        [sys.executable, str(tool), "--charts-dir", str(charts),
         "--real-dir", str(empty)],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert proc2.returncode == 2
    assert "no real images" in proc2.stderr
    # real 側が読取不能画像
    bad = tmp_path / "bad-real"
    bad.mkdir()
    (bad / "bad.jpg").write_bytes(b"not an image")
    proc3 = sp.run(
        [sys.executable, str(tool), "--charts-dir", str(charts),
         "--real-dir", str(bad)],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert proc3.returncode == 2
    assert "cannot be read" in proc3.stderr
    # real 側が複数ディレクトリで片方不存在でも失敗
    real = tmp_path / "real"
    real.mkdir()
    Image.new("RGB", (64, 48), (40, 50, 60)).save(real / "r.png")
    proc4 = sp.run(
        [sys.executable, str(tool), "--charts-dir", str(charts),
         "--real-dir", str(real), "--real-dir", str(tmp_path / "absent")],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert proc4.returncode == 2
    assert "does not exist" in proc4.stderr


# --- 形式構成の再配分（デコードコスト同等化）固定 ---------------------------

def test_format_reallocation_pins_compression_and_grain():
    # 形式別の圧縮設定（JPEG 74/78 プログレッシブ 4:4:4、PNG 8/9、
    # WebP lossless+q98）と、絵柄ごとの複雑さ（設計グレイン）を固定する。
    assert material_module._ALLOWED_COMPRESSION == {
        "JPEG": (
            "jpeg_quality=74_progressive_444",
            "jpeg_quality=78_progressive_444",
        ),
        "PNG": ("png_compress_level=8", "png_compress_level=9"),
        "WEBP": ("webp_lossless", "webp_quality=98"),
    }
    assert len(material_module._CHART_DESIGN_GRAIN) == 18
    assert material_module._CHART_DESIGN_GRAIN == (
        0.20, 0.20, 0.20, 0.20, 0.20, 0.20,
        0.12, 0.12, 0.10, 0.10, 0.10, 0.10,
        0.20, 0.20, 0.20, 0.24, 0.20, 0.20,
    )
    assert all(0.0 < g <= material_module._MAX_CHART_GRAIN
               for g in material_module._CHART_DESIGN_GRAIN)
    specs = default_chart_specs()
    formats = [s.format for s in specs]
    assert formats.count("JPEG") == 6
    assert formats.count("PNG") == 6
    assert formats.count("WEBP") == 6
    for s in specs:
        assert s.compression in material_module._ALLOWED_COMPRESSION[s.format]
        assert 0 <= s.variant < 18

def test_render_grain_controls_format_complexity_and_validates():
    import importlib

    Image = importlib.import_module("PIL.Image")
    sharp = render_calibration_chart(160, 120, variant=0, grain=0.0)
    light = render_calibration_chart(160, 120, variant=0, grain=0.5)
    heavy = render_calibration_chart(160, 120, variant=0, grain=1.0)
    assert sharp.tobytes() != light.tobytes()
    assert light.tobytes() != heavy.tobytes()
    # 同じ grain の再描画は同一バイト列（決定論性）。
    assert heavy.tobytes() == render_calibration_chart(
        160, 120, variant=0, grain=1.0).tobytes()
    # grain 差が画素差として現れる（構造ターゲットを除く全面ノイズ）。
    # 脆い色数単調性に依存せず、画素差の大きさで比較する。
    import numpy as _np

    def _pixel_diff(a, b):
        arr_a = _np.asarray(a.convert("RGB"), dtype=_np.int16)
        arr_b = _np.asarray(b.convert("RGB"), dtype=_np.int16)
        return float(_np.abs(arr_a - arr_b).mean())

    assert _pixel_diff(heavy, sharp) > _pixel_diff(light, sharp) > 0
    for bad in (-0.1, 1.01, 10**400, 1e308, float("nan"),
                float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            render_calibration_chart(64, 64, grain=bad)
    for bad in (True, "0.3"):
        with pytest.raises(TypeError):
            render_calibration_chart(64, 64, grain=bad)  # type: ignore[arg-type]
    # 絵柄が違えば同じ解像度・同じ grain でも画素列は異なる。
    assert render_calibration_chart(160, 120, variant=0).tobytes() != (
        render_calibration_chart(160, 120, variant=1).tobytes())
    # 上限ちょうど 1.0 は既定の最大振幅。
    assert render_calibration_chart(64, 64, grain=1.0).tobytes() == (
        render_calibration_chart(64, 64).tobytes())
    assert isinstance(sharp, Image.Image)


def test_render_grain_only_scales_fine_noise_not_structure():
    # 構造ターゲット（色チェッカー・位置合わせバー）は grain で変化しない。
    low = render_calibration_chart(160, 120, variant=0, grain=0.0)
    high = render_calibration_chart(160, 120, variant=0, grain=1.0)
    width, height = 160, 120
    margin = max(4, int(min(width, height) * 0.015))
    # 位置合わせバーは grain の後に描かれるので完全一致。
    for point in ((margin + 1, margin + 1),
                  (width - margin - 2, margin + 1)):
        assert low.getpixel(point) == high.getpixel(point)
    # 全面ノイズは grain で変わる。
    assert low.tobytes() != high.tobytes()


def test_generated_default_charts_use_design_grain(default_charts):
    # 既定生成は絵柄ごとの設計グレイン（grain=1.0）で描画し、生成済み PNG
    # および WebP lossless の復号画素が
    # render_calibration_chart(..., variant=<絵柄>, grain=1.0) と完全一致する
    # ことを固定する（絵柄・grain 配線の取り違えを検出）。
    import importlib

    Image = importlib.import_module("PIL.Image")
    material = default_charts
    by_format: dict[str, list] = {}
    for entry in material.manifest["files"]:
        by_format.setdefault(entry["format"], []).append(entry)
    assert {k: len(v) for k, v in by_format.items()} == {
        "JPEG": 6, "PNG": 6, "WEBP": 6}
    assert material.manifest["chart_algorithm_version"] == 3

    def _decoded(path: Path):
        with Image.open(path) as image:
            image.load()
            return image.convert("RGB").tobytes()

    # 同じ絵柄は 1 ファイルだけ（variant 0..17 が一意）。
    variants = [e["variant"] for e in material.manifest["files"]]
    assert sorted(variants) == list(range(18))
    # lossless 形式（PNG 6 枚と WebP lossless 3 枚）は復号画素が設計どおりの
    # 描画と完全一致する。
    lossless_entries = list(by_format["PNG"]) + [
        e for e in by_format["WEBP"] if e["compression"] == "webp_lossless"]
    assert len(lossless_entries) == 9
    for entry in lossless_entries:
        expected = render_calibration_chart(
            entry["width"], entry["height"], variant=entry["variant"],
            grain=1.0)
        path = Path(material.base_dir) / entry["name"]
        assert _decoded(path) == expected.convert("RGB").tobytes(), entry["name"]
    # 異なる絵柄は同じ解像度でも復号画素が異なる。
    same_res = [e for e in by_format["PNG"]
                if (e["width"], e["height"]) == (1280, 720)]
    assert len(same_res) == 2
    assert (_decoded(Path(material.base_dir) / same_res[0]["name"])
            != _decoded(Path(material.base_dir) / same_res[1]["name"]))
    # JPEG と PNG は同じ絵柄を持たない（割り当てが 1 対 1）。
    assert not ({e["variant"] for e in by_format["JPEG"]}
                & {e["variant"] for e in by_format["PNG"]})
    # ファイル名に絵柄名が含まれる。
    for entry in material.manifest["files"]:
        assert material_module._CHART_DESIGNS[entry["variant"]] in entry["name"]
    # 生成された PNG は lossless の指定どおり、同解像度の他形式より大きい。
    png_bytes = sum(e["bytes"] for e in by_format["PNG"])
    jpeg_bytes = sum(e["bytes"] for e in by_format["JPEG"])
    assert png_bytes > jpeg_bytes > 0
    # 各形式に 2 つの圧縮ラベルが 3 枚ずつ。
    for fmt, entries in by_format.items():
        labels = [e["compression"] for e in entries]
        assert sorted(set(labels)) == sorted(
            material_module._ALLOWED_COMPRESSION[fmt])
        for label in set(labels):
            assert labels.count(label) == 3

def test_save_chart_encoding_markers_match_compression_labels(default_charts):
    # 生成バイトから JPEG の progressive / 4:4:4 サンプリング、WebP の
    # VP8L（lossless）/ VP8（lossy）を確認する（保存引数を落とすと落ちる）。
    import importlib

    Image = importlib.import_module("PIL.Image")
    material = default_charts
    for entry in material.manifest["files"]:
        path = Path(material.base_dir) / entry["name"]
        data = path.read_bytes()
        if entry["format"] == "JPEG":
            assert data[:2] == b"\xff\xd8"
            # Progressive JPEG は SOF2（0xFFC2）を持つ。Baseline は SOF0（0xFFC0）。
            has_sof2 = b"\xff\xc2" in data
            has_sof0 = b"\xff\xc0" in data
            assert has_sof2 and not has_sof0, entry["name"]
            # 4:4:4 はサンプリングファクタ 1x1（Y の水平/垂直が 0x11）。
            with Image.open(path) as image:
                # progressive であることは Pillow の info でも確認できる。
                image.load()
                assert image.size == (entry["width"], entry["height"])
                assert image.format == "JPEG"
                assert image.info.get("progressive") in (1, True)
            sof_idx = data.index(b"\xff\xc2")
            # SOF2 セグメント: FF C2 Lp(2) P(1) Y(2) X(2) Nf(1) その後 Nf*3
            nf = data[sof_idx + 9]
            assert nf == 3
            for component in range(nf):
                offset = sof_idx + 10 + component * 3
                sampling = data[offset + 1]
                assert sampling == 0x11, (entry["name"], sampling)
        elif entry["format"] == "WEBP":
            assert data[:4] == b"RIFF" and data[8:12] == b"WEBP"
            if entry["compression"] == "webp_lossless":
                assert b"VP8L" in data[:64], entry["name"]
                assert b"VP8 " not in data[:64], entry["name"]
            else:
                assert b"VP8 " in data[:64], entry["name"]
                assert b"VP8L" not in data[:64], entry["name"]
        elif entry["format"] == "PNG":
            assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_save_chart_forwards_exact_save_parameters(monkeypatch, tmp_path):
    # 画像ファイルから復元できない PNG level と WebP quality/method は
    # Image.save の引数捕捉で固定する。
    import importlib

    Image = importlib.import_module("PIL.Image")
    image = Image.new("RGB", (16, 16), (1, 2, 3))
    expected = {
        "jpeg_quality=74_progressive_444": {
            "format": "JPEG", "quality": 74, "optimize": False,
            "progressive": True, "subsampling": 0},
        "jpeg_quality=78_progressive_444": {
            "format": "JPEG", "quality": 78, "optimize": False,
            "progressive": True, "subsampling": 0},
        "png_compress_level=8": {
            "format": "PNG", "compress_level": 8, "optimize": False},
        "png_compress_level=9": {
            "format": "PNG", "compress_level": 9, "optimize": False},
        "webp_lossless": {
            "format": "WEBP", "lossless": True, "quality": 80, "method": 4},
        "webp_quality=98": {
            "format": "WEBP", "quality": 98, "method": 4},
    }
    assert set(expected) == set(material_module._SAVE_PARAMS)
    for label, params in expected.items():
        assert material_module._SAVE_PARAMS[label] == params, label
        captured = {}

        def fake_save(path, _captured=captured, **kwargs):
            _captured.update(kwargs)

        monkeypatch.setattr(image, "save", fake_save)
        fmt = params["format"]
        compression = label
        spec = CalibrationChartSpec(
            width=16, height=16, format=fmt, compression=compression)
        material_module._save_chart(image, tmp_path / "x", spec)
        assert captured == params, label
    # 未知ラベルは黙って第2段として符号化せず例外にする。
    unknown = object.__new__(CalibrationChartSpec)
    object.__setattr__(unknown, "width", 16)
    object.__setattr__(unknown, "height", 16)
    object.__setattr__(unknown, "format", "PNG")
    object.__setattr__(unknown, "compression", "png_compress_level=1")
    object.__setattr__(unknown, "variant", 0)
    with pytest.raises(ValueError):
        material_module._save_chart(image, tmp_path / "y", unknown)
    # 形式とラベルの不一致も拒否。
    mismatch = object.__new__(CalibrationChartSpec)
    object.__setattr__(mismatch, "width", 16)
    object.__setattr__(mismatch, "height", 16)
    object.__setattr__(mismatch, "format", "PNG")
    object.__setattr__(mismatch, "compression", "webp_lossless")
    object.__setattr__(mismatch, "variant", 0)
    with pytest.raises(ValueError):
        material_module._save_chart(image, tmp_path / "z", mismatch)


# --- 期限・上限を open/リダイレクト/ヘッダ段階まで効かせる固定 ---------------

def test_opener_registers_https_redirect_and_deadline_connection(monkeypatch):
    import urllib.request

    opener = material_module._make_opener()
    # リダイレクトハンドラが opener に登録され、301/302/303/307/308 が
    # 同じ期限付きリダイレクト処理へ結線される。
    redirect_handler = next(
        handler for handler in opener.handlers
        if isinstance(handler, urllib.request.HTTPRedirectHandler))
    assert type(redirect_handler).__module__ == material_module.__name__
    for attr in ("http_error_301", "http_error_302", "http_error_303",
                 "http_error_307", "http_error_308"):
        assert getattr(redirect_handler, attr).__func__ is (
            redirect_handler.http_error_302.__func__)
    # HTTPS ハンドラが期限付き接続クラスを do_open へ渡していることを
    # 実際の do_open 呼び出しで確認する（deadline を落とす退行を検出）。
    https_handler = next(
        handler for handler in opener.handlers
        if isinstance(handler, urllib.request.HTTPSHandler))
    assert type(https_handler).__module__ == material_module.__name__
    seen = {}

    def fake_do_open(connection_class, req, **kwargs):
        seen["connection_class"] = connection_class
        seen["deadline_kwarg"] = kwargs.get("deadline")
        seen["context"] = kwargs.get("context")
        return "response"

    monkeypatch.setattr(https_handler, "do_open", fake_do_open)
    request = urllib.request.Request(MANIFEST_URL)
    request.deadline = 1234.5  # type: ignore[attr-defined]
    request.timeout = 9.0
    assert https_handler.https_open(request) == "response"
    assert seen["deadline_kwarg"] == 1234.5
    # context はハンドラの _context から渡される。
    assert seen["context"] is https_handler._context  # type: ignore[attr-defined]
    assert seen["connection_class"].__name__ == "_DeadlineHTTPSConnection"
    assert seen["connection_class"].__module__ == material_module.__name__
    # http/ftp/file/data は同じ opener でもブロックされる（https 限定の多層防御）。
    import urllib.error

    blocker = next(
        handler for handler in opener.handlers
        if type(handler).__name__ == "_Blocker")
    # FileHandler/DataHandler（500）より先に呼ばれる dispatch 順序。
    assert blocker.handler_order == 100
    for opener_name in ("http_open", "ftp_open", "file_open", "data_open"):
        with pytest.raises(urllib.error.URLError, match="only https"):
            getattr(blocker, opener_name)(request)

    # プロキシは環境変数だけを使う明示 ProxyHandler で、システムプロキシを見ない。
    from tagger_engine.calibration_material import (
        _make_proxy_handler as make_proxy_handler,
    )

    proxy_handler = make_proxy_handler()
    assert proxy_handler.proxies == urllib.request.getproxies_environment()
    # opener は呼び出しごとに新規構築（プロセスキャッシュなし）。
    assert material_module._make_opener() is not material_module._make_opener()
    # プロキシ環境変数がある場合は opener に環境変数プロキシハンドラが入り、
    # file:/data: も opener 経由で拒否される。
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy",
                 "NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://user:pass@proxy.invalid:8080")
    opener_with_proxy = material_module._make_opener()
    proxy_handlers = [
        h for h in opener_with_proxy.handlers
        if isinstance(h, urllib.request.ProxyHandler)]
    assert len(proxy_handlers) == 1
    assert proxy_handlers[0].proxies.get("https") == (  # type: ignore[attr-defined]
        "http://user:pass@proxy.invalid:8080")
    for blocked_url in ("file:///etc/hostname", "data:text/plain,hi"):
        with pytest.raises(urllib.error.URLError, match="only https"):
            opener_with_proxy.open(urllib.request.Request(blocked_url), timeout=2)


def test_open_url_attaches_deadline_and_clamps_timeout(monkeypatch):
    captured = {}

    class FakeOpener:
        def open(self, request, timeout=None):
            captured["request"] = request
            captured["timeout"] = timeout
            return "response"

    monkeypatch.setattr(material_module, "_make_opener", lambda: FakeOpener())
    clock = {"now": 1000.0}
    monkeypatch.setattr(material_module.time, "monotonic", lambda: clock["now"])
    result = material_module._open_url(MANIFEST_URL, 30.0, 1007.0)
    assert result == "response"
    assert captured["request"].deadline == 1007.0
    assert captured["timeout"] == 7.0
    # 残り時間が timeout_s より長ければ timeout_s を維持。
    captured.clear()
    clock["now"] = 1000.0
    material_module._open_url(MANIFEST_URL, 5.0, 1100.0)
    assert captured["timeout"] == 5.0
    # 期限切れなら open 前に失敗。
    clock["now"] = 2000.0
    with pytest.raises(ValueError, match="deadline"):
        material_module._open_url(MANIFEST_URL, 5.0, 1500.0)


def test_redirect_response_body_is_not_read_and_deadline_is_carried(monkeypatch):
    import urllib.error
    import urllib.request

    handler = material_module._make_redirect_handler()

    class ExplodingFp:
        def __init__(self):
            self.closed = False
            self.reads = 0

        def read(self, *args):
            self.reads += 1
            raise AssertionError("redirect body must not be read")

        def close(self):
            self.closed = True

    class FakeParent:
        def __init__(self):
            self.calls = []

        def open(self, req, timeout=None):
            self.calls.append((req, timeout))
            return "redirected"

    clock = {"now": 1000.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["now"])
    handler.parent = FakeParent()
    request = urllib.request.Request(
        "https://example.invalid/releases/download/v1/manifest.json")
    request.deadline = 1005.0  # type: ignore[attr-defined]
    request.timeout = 30.0
    fp = ExplodingFp()
    headers = {"location": "https://objects.githubusercontent.com/asset"}
    result = handler.http_error_302(
        request, fp, 302, "Found", headers)
    assert result == "redirected"
    # 本文は読まずに閉じ、期限と残り時間を新しいリクエストへ引き継ぐ。
    assert fp.reads == 0
    assert fp.closed is True
    new_request, timeout = handler.parent.calls[0]
    assert new_request.full_url == (
        "https://objects.githubusercontent.com/asset")
    assert new_request.deadline == 1005.0
    assert timeout == 5.0

    # リダイレクト連鎖の途中で期限を過ぎたら追随せず失敗する。
    clock["now"] = 1006.0
    fp2 = ExplodingFp()
    with pytest.raises(urllib.error.URLError):
        handler.http_error_302(
            request, fp2, 302, "Found", headers)
    assert fp2.reads == 0 and fp2.closed is True
    # 非 https へのリダイレクトは拒否し、本文は読まない。
    clock["now"] = 1000.0
    fp3 = ExplodingFp()
    with pytest.raises(urllib.error.URLError):
        handler.http_error_302(
            request, fp3, 302, "Found",
            {"location": "http://example.invalid/plain"})
    assert fp3.reads == 0 and fp3.closed is True
    # https の別ホストへのリダイレクトは許可（GitHub Release 資産）。
    clock["now"] = 1000.0
    fp4 = ExplodingFp()
    handler.http_error_302(
        request, fp4, 302, "Found",
        {"location": "https://release-assets.githubusercontent.com/x"})
    assert handler.parent.calls[-1][0].full_url.startswith(
        "https://release-assets.githubusercontent.com/")
    # Location が無ければ None（通常のエラー応答）で本文も読まない。
    fp5 = ExplodingFp()
    assert handler.http_error_302(request, fp5, 302, "Found", {}) is None
    assert fp5.reads == 0


def test_deadline_reader_enforces_deadline_during_header_and_chunk_lines(monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["now"])
    class FakeSocket:
        def __init__(self, data: bytes):
            self.data = data
            self.offset = 0
            self.timeouts = []
            self.closed = False

        def settimeout(self, value):
            self.timeouts.append(value)

        def recv(self, size):
            # 少しずつ届く低速 drip（1 回 40 秒進む）。
            clock["now"] += 40.0
            if self.offset >= len(self.data):
                return b""
            chunk = self.data[self.offset:self.offset + 16]
            self.offset += len(chunk)
            return chunk

        def close(self):
            self.closed = True

    sock = FakeSocket(b"HTTP/1.1 200 OK\r\n" + b"X: y\r\n" * 20)
    reader = material_module._DeadlineReader(
        sock, deadline=1030.0, base_timeout=30.0, on_close=lambda: None)
    # ヘッダ行の readline でもチャンクごとに期限を確認して打ち切る。
    with pytest.raises(TimeoutError, match="deadline"):
        while True:
            line = reader.readline(65536)
            if not line:
                break
    assert len(sock.timeouts) <= 2
    # 各 recv で残り時間（30 → 残り 30 未満）が timeout へ反映される。
    assert sock.timeouts[0] == pytest.approx(30.0)

    # chunk-size 行・trailer 行も同じ readline 経路で期限打ち切り。
    clock["now"] = 2000.0
    sock2 = FakeSocket(b"5\r\nhello\r\n0\r\nTrailer: slow\r\n")
    reader2 = material_module._DeadlineReader(
        sock2, deadline=2020.0, base_timeout=30.0, on_close=lambda: None)
    with pytest.raises(TimeoutError, match="deadline"):
        while True:
            line = reader2.readline(65536)
            if not line:
                break
    assert sock2.timeouts[0] == pytest.approx(20.000000)

    # 読み込みごとの残り時間が縮む（read1 の本文でも同様）。
    clock["now"] = 3000.0
    sock3 = FakeSocket(b"x" * 100)
    reader3 = material_module._DeadlineReader(
        sock3, deadline=3050.0, base_timeout=30.0, on_close=lambda: None)
    assert reader3.read1(_CHUNK) == b"x" * 16
    # 1 回目は残り 50 秒なので timeout 30 秒、drip で 40 秒進み 2 回目は
    # 残り 10 秒へ絞られ、3 回目は期限超過で TimeoutError。
    assert sock3.timeouts[0] == pytest.approx(30.0)
    assert reader3.read1(_CHUNK) == b"x" * 16
    assert sock3.timeouts[1] == pytest.approx(10.0)
    with pytest.raises(TimeoutError, match="deadline"):
        reader3.read1(_CHUNK)


_CHUNK = 1 << 16


def test_deadline_socket_makefile_and_close_semantics():
    class FakeSocket:
        def __init__(self):
            self.timeouts = []
            self.closed = False

        def settimeout(self, value):
            self.timeouts.append(value)

        def recv(self, size):
            return b""

        def sendall(self, data, *args):
            return None

        def send(self, data, *args):
            return len(data)

        def close(self):
            self.closed = True

    raw = FakeSocket()
    wrapper = material_module._DeadlineSocket(
        raw, deadline=None, base_timeout=30.0)
    reader = wrapper.makefile("rb")
    # リーダが開いている間は close しても実ソケットを閉じない。
    wrapper.close()
    assert raw.closed is False
    reader.close()
    assert raw.closed is True
    # 接続後の sendall は timeout を設定する。
    import time as _time

    raw2 = FakeSocket()
    wrapper2 = material_module._DeadlineSocket(
        raw2, _time.monotonic() + 5.0, 30.0)
    wrapper2.sendall(b"GET")
    assert raw2.timeouts
    # 読み込み専用以外の makefile は拒否。
    with pytest.raises(ValueError):
        wrapper2.makefile("wb")


def test_redirect_and_header_deadline_failures_return_failed_result(
    monkeypatch, tmp_path,
):
    """open/リダイレクト/ヘッダ段階の期限超過が failed になることを固定する。"""
    clock = {"now": 500.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["now"])
    import urllib.error

    def dangling_open(url, timeout=None, deadline=None):
        # ヘッダ待ちで期限を越えて URLError になった状況。
        clock["now"] = 600.0
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr(material_module, "_open_url", dangling_open)
    result = fetch_calibration_material(
        manifest_url=MANIFEST_URL, version="v9",
        cache_dir=tmp_path / "cache", max_fetch_s=50.0)
    assert result.status == "failed"
    assert result.material is None
    assert any("deadline" in p for p in result.problems)

    # リダイレクト応答本文が巨大でも、本文を読まずに閉じて期限超過で失敗。
    class HugeBodyFp:
        def __init__(self):
            self.closed = False
            self.reads = 0

        def read(self, *args):
            self.reads += 1
            return b"x" * (1 << 20)

        def close(self):
            self.closed = True

    handler = material_module._make_redirect_handler()
    import urllib.request

    handled = {}

    class FakeParent:
        def open(self, req, timeout=None):
            handled["request"] = req
            return "ok"

    handler.parent = FakeParent()
    clock["now"] = 1000.0
    request = urllib.request.Request(MANIFEST_URL)
    request.deadline = 1001.0  # type: ignore[attr-defined]
    fp = HugeBodyFp()
    handler.http_error_302(
        request, fp, 302, "Found",
        {"location": "https://objects.githubusercontent.com/big"})
    assert fp.reads == 0
    assert fp.closed is True
    assert handled["request"].deadline == 1001.0


def test_expected_specs_explicit_positive_and_resolution_swap(default_charts):
    # 既定構成の reject は件数不一致だけではない: expected_specs を明示した
    # 陽性ケースと、解像度だけ差し替えた拒否ケースを固定する。
    specs = default_chart_specs()
    # 既定 24 件は既定 spec 明示でも一致する（陽性）。
    assert material_manifest_problems(
        default_charts.manifest, expected_specs=specs) == []
    # 解像度だけを 1 件差し替えた期待 spec では拒否。
    swapped = list(specs)
    swapped[0] = CalibrationChartSpec(
        width=swapped[0].width + 64, height=swapped[0].height,
        format=swapped[0].format, compression=swapped[0].compression,
        variant=swapped[0].variant)
    assert any("expected generated chart spec" in p
               for p in material_manifest_problems(
                   default_charts.manifest, expected_specs=swapped))
    # カスタム 2 spec の generated 構成も expected_specs 明示で陽性。
    custom = [
        CalibrationChartSpec(width=128, height=96, format="PNG",
                             compression="png_compress_level=8", variant=0),
        CalibrationChartSpec(width=128, height=96, format="JPEG",
                             compression="jpeg_quality=74_progressive_444",
                             variant=0),
    ]
    import tempfile as _tempfile

    with _tempfile.TemporaryDirectory() as td:
        generated = generate_calibration_charts(
            Path(td) / "release", version="v1", specs=custom)
        assert material_manifest_problems(
            generated.manifest, expected_specs=custom) == []
        # 1 件だけ解像度を変えた期待 spec では拒否。
        swapped_custom = [
            CalibrationChartSpec(width=160, height=96, format="PNG",
                                 compression="png_compress_level=8", variant=0),
            custom[1],
        ]
        assert any("expected generated chart spec" in p
                   for p in material_manifest_problems(
                       generated.manifest, expected_specs=swapped_custom))


def test_deadline_https_connection_wraps_socket_with_deadline(monkeypatch):
    import http.client

    class FakeRawSocket:
        def __init__(self):
            self.timeouts = []
            self.closed = False

        def settimeout(self, value):
            self.timeouts.append(value)

        def recv(self, size):
            return b""

        def close(self):
            self.closed = True

        def setsockopt(self, *args):
            return None

    connection_class = material_module._make_connection_class()
    raw = FakeRawSocket()

    def fake_connect(self):
        self.sock = raw

    monkeypatch.setattr(http.client.HTTPSConnection, "connect", fake_connect)
    clock = {"now": 1000.0}
    monkeypatch.setattr(material_module.time, "monotonic", lambda: clock["now"])
    conn = connection_class("example.invalid", timeout=30.0, deadline=1010.0)
    conn.connect()
    # 接続後のソケットは期限付きプロキシで包まれ、ヘッダ・本文の読み込みは
    # _DeadlineReader 経由になり、期限が残り時間へ絞られる。
    assert isinstance(conn.sock, material_module._DeadlineSocket)
    reader = conn.sock.makefile("rb")
    assert isinstance(reader, material_module._DeadlineReader)
    # 読み込み前の接続ソケット timeout は残り時間（10 秒）に絞られている。
    assert conn.timeout == pytest.approx(10.0)
    reader.read1(16)
    assert raw.timeouts[-1] == pytest.approx(10.0)

    # 期限省略時は既定 timeout がそのまま使われる。
    raw2 = FakeRawSocket()
    monkeypatch.setattr(
        http.client.HTTPSConnection, "connect",
        lambda self: setattr(self, "sock", raw2))
    conn2 = connection_class("example.invalid", timeout=7.0, deadline=None)
    conn2.connect()
    assert isinstance(conn2.sock, material_module._DeadlineSocket)
    conn2.sock.makefile("rb").read1(1)
    assert raw2.timeouts[0] == pytest.approx(7.0)

    # 期限切れの接続は生成時点で失敗する。
    clock["now"] = 2000.0
    with pytest.raises(TimeoutError):
        connection_class("example.invalid", timeout=30.0, deadline=1500.0)


def test_deadline_reader_through_httpresponse_header_body_boundary(monkeypatch):
    import http.client

    clock = {"now": 4000.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["now"])

    class BoundarySocket:
        """ヘッダ終端と本文先頭が同一 recv に同居する応答を返す。"""

        def __init__(self, data):
            self.data = data
            self.offset = 0
            self.timeouts = []
            self.closed = False

        def settimeout(self, value):
            self.timeouts.append(value)

        def recv(self, size):
            if self.offset >= len(self.data):
                return b""
            clock["now"] += 1.0
            chunk = self.data[self.offset:self.offset + size]
            self.offset += len(chunk)
            return chunk

        def close(self):
            self.closed = True

    raw = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello"
    sock = BoundarySocket(raw)
    reader = material_module._DeadlineReader(
        sock, deadline=4100.0, base_timeout=30.0, on_close=lambda: None
    )

    response = http.client.HTTPResponse.__new__(http.client.HTTPResponse)
    response.fp = reader  # type: ignore[assignment]
    response.debuglevel = 0
    response._method = None  # type: ignore[attr-defined]
    response.headers = response.msg = None  # type: ignore[assignment]
    response.version = 11
    response.status = 200
    response.reason = "OK"
    response.chunked = False
    response.chunk_left = None
    response.length = None
    response.will_close = True
    response.begin()
    assert response.status == 200
    # ヘッダ終端と本文先頭が同じ recv に同居していても本文が欠けない。
    body = b""
    while True:
        chunk = response.read1(3)
        if not chunk:
            break
        body += chunk
    assert body == b"hello"
    # 読み込みごとに残り時間（100→99→...）が timeout へ絞られる。
    assert sock.timeouts
    assert sock.timeouts[0] == pytest.approx(30.0)
    assert all(t <= 30.0 for t in sock.timeouts)


def test_deadline_reader_through_httpresponse_chunked_and_trailer(monkeypatch):
    import http.client

    clock = {"now": 5000.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["now"])

    class ChunkedSocket:
        def __init__(self, data: bytes):
            self.data = data
            self.offset = 0
            self.timeouts = []
            self.closed = False

        def settimeout(self, value):
            self.timeouts.append(value)

        def recv(self, size):
            if self.offset >= len(self.data):
                return b""
            clock["now"] += 1.0
            chunk = self.data[self.offset:self.offset + min(size, 7)]
            self.offset += len(chunk)
            return chunk

        def close(self):
            self.closed = True

    payload = (
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
        b"5\r\nhello\r\n6\r\n world\r\n0\r\nX-Trailer: y\r\n\r\n")
    sock = ChunkedSocket(payload)
    reader = material_module._DeadlineReader(
        sock, deadline=5100.0, base_timeout=30.0, on_close=lambda: None
    )

    response = http.client.HTTPResponse.__new__(http.client.HTTPResponse)
    response.fp = reader  # type: ignore[assignment]
    response.debuglevel = 0
    response._method = None  # type: ignore[attr-defined]
    response.headers = response.msg = None  # type: ignore[assignment]
    response.version = 11
    response.status = 200
    response.reason = "OK"
    response.chunked = False
    response.chunk_left = None
    response.length = None
    response.will_close = True
    response.begin()
    assert response.chunked is True
    body = b""
    while True:
        chunk = response.read1(4)
        if not chunk:
            break
        body += chunk
    assert body == b"hello world"
    # 読み込みごとに残り時間（100→...）が timeout へ絞られる。
    assert sock.timeouts
    assert sock.timeouts[0] == pytest.approx(30.0)
    assert all(t <= 30.0 for t in sock.timeouts)


def test_redirect_handler_limits_location_normalization_and_fallbacks():
    import urllib.error
    import urllib.request

    handler = material_module._make_redirect_handler()
    handler.max_redirections = 2
    handler.max_repeats = 1

    class Fp:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class Parent:
        def __init__(self):
            self.calls = []

        def open(self, req, timeout=None):
            self.calls.append((req, timeout))
            return "ok"

    handler.parent = Parent()
    request = urllib.request.Request(MANIFEST_URL)
    request.redirect_dict = {}  # type: ignore[attr-defined]
    # 空白は %20、非 ASCII は percent-encode される。
    fp = Fp()
    handler.http_error_302(
        request, fp, 302, "Found",
        {"location": "https://example.invalid/a b/日本語.json"})
    url = handler.parent.calls[-1][0].full_url
    assert " " not in url
    assert "日本語" not in url
    assert "%20" in url
    assert fp.closed is True
    # string.punctuation に含まれる unsafe 文字（| < > " 等）は残さず encode する。
    for unsafe in ("|", "<", ">", '"'):
        unsafe_req = urllib.request.Request(MANIFEST_URL)
        unsafe_req.redirect_dict = {}  # type: ignore[attr-defined]
        handler.http_error_302(
            unsafe_req, Fp(), 302, "Found",
            {"location": f"https://example.invalid/x{unsafe}y"})
        encoded_url = handler.parent.calls[-1][0].full_url
        assert unsafe not in encoded_url, (unsafe, encoded_url)
    # uri フォールバックが使われる（別リクエストで独立に検証）。
    request2 = urllib.request.Request(MANIFEST_URL)
    request2.redirect_dict = {}  # type: ignore[attr-defined]
    fp2 = Fp()
    handler.http_error_302(
        request2, fp2, 302, "Found",
        {"uri": "https://example.invalid/asset"})
    assert handler.parent.calls[-1][0].full_url.endswith("/asset")
    assert fp2.closed is True
    # 上限: 同じ URL の繰り返しは max_repeats で拒否され本文は読まない。
    request3 = urllib.request.Request(MANIFEST_URL)
    request3.redirect_dict = {  # type: ignore[attr-defined]
        "https://example.invalid/asset": 1}
    fp4 = Fp()
    with pytest.raises(urllib.error.HTTPError):
        handler.http_error_302(
            request3, fp4, 302, "Found",
            {"location": "https://example.invalid/asset"})
    assert fp4.closed is True
    # 訪問先が max_redirections に達したら拒否。
    handler.max_redirections = 1
    handler.max_repeats = 10
    request4 = urllib.request.Request(MANIFEST_URL)
    request4.redirect_dict = {  # type: ignore[attr-defined]
        "https://other.invalid/one": 1}
    fp6 = Fp()
    with pytest.raises(urllib.error.HTTPError):
        handler.http_error_302(
            request4, fp6, 302, "Found",
            {"location": "https://example.invalid/two"})
    assert fp6.closed is True
    # Location 無しは本文を読まずに閉じて None。
    fp5 = Fp()
    assert handler.http_error_302(request, fp5, 302, "Found", {}) is None
    assert fp5.closed is True


def test_deadline_socket_sendall_loop_enforces_deadline_on_partial_sends(
    monkeypatch,
):
    clock = {"now": 6000.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["now"])

    class SlowSendSocket:
        def __init__(self):
            self.sent = []
            self.timeouts = []

        def settimeout(self, value):
            self.timeouts.append(value)

        def send(self, data):
            clock["now"] += 10.0
            self.sent.append(bytes(data)[:3])
            return min(3, len(data))

    raw = SlowSendSocket()
    expiring = material_module._DeadlineSocket(
        raw, deadline=6015.0, base_timeout=30.0)
    with pytest.raises(TimeoutError, match="deadline"):
        expiring.sendall(b"abcdefghij")
    assert raw.sent[0] == b"abc"
    assert raw.timeouts[0] == pytest.approx(15.0)
    assert raw.timeouts[1] == pytest.approx(5.0)

    raw2 = SlowSendSocket()
    clock["now"] = 7000.0
    wrapper = material_module._DeadlineSocket(
        raw2, deadline=7100.0, base_timeout=30.0)
    wrapper.sendall(b"abcdef")
    assert b"".join(raw2.sent) == b"abcdef"


def test_proxy_handler_uses_environment_only_and_respects_no_proxy(monkeypatch):
    import urllib.request

    # 大小両ケースのプロキシ環境変数を消してから設定する（環境差で誤 failure しない）。
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy",
                 "NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://env-proxy.invalid:8080")
    monkeypatch.setenv("NO_PROXY", "example.invalid")
    handler = material_module._make_proxy_handler()
    assert isinstance(handler, urllib.request.ProxyHandler)
    assert handler.proxies == {  # type: ignore[attr-defined]
        "https": "http://env-proxy.invalid:8080", "no": "example.invalid"}
    # 呼び出し時点の環境変数が使われる（opener はキャッシュされない）。
    request = urllib.request.Request("https://example.invalid/x")
    # NO_PROXY に一致するホストはプロキシを使わない。
    assert handler.proxy_open(request, "http://env-proxy.invalid:8080", "https") is None
    assert request.host == "example.invalid"

    monkeypatch.setenv("HTTPS_PROXY", "http://env-proxy2.invalid:9090")
    handler2 = material_module._make_proxy_handler()
    assert handler2.proxies.get("https") == "http://env-proxy2.invalid:9090"

    # 環境変数を消すとプロキシは空になる（大小・HTTP/ALL 系まで揃えて消す）。
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy",
                 "NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    handler3 = material_module._make_proxy_handler()
    assert handler3.proxies == {}


def test_proxy_auth_stripped_on_no_proxy_bypass_and_redirect(monkeypatch):
    import base64
    import urllib.request

    # 環境差で誤 failure しないよう大小両ケースを消してから設定する。
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy",
                 "NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    # 認証付きプロキシを設定し、NO_PROXY はリダイレクト先ホストに一致させる。
    monkeypatch.setenv("HTTPS_PROXY", "http://user:pass@proxy.invalid:8080")
    monkeypatch.setenv("NO_PROXY", "origin.example")
    handler = material_module._make_proxy_handler()
    request = urllib.request.Request("https://proxy-target.example/x")
    # 非 bypass: set_proxy され Proxy-authorization が付く。
    handler.proxy_open(request, "http://user:pass@proxy.invalid:8080", "https")
    assert request.type == "https"
    assert getattr(request, "host", None) == "proxy.invalid:8080"
    assert request.has_header("Proxy-authorization")
    assert request.get_header("Proxy-authorization") == (
        "Basic " + base64.b64encode(b"user:pass").decode("ascii"))

    # bypass されるリクエスト（NO_PROXY 一致）では既に付いた
    # Proxy-authorization が除去される。
    bypass_req = urllib.request.Request("https://origin.example/y")
    bypass_req.add_header(
        "Proxy-authorization",
        "Basic " + base64.b64encode(b"user:pass").decode("ascii"))
    assert bypass_req.has_header("Proxy-authorization")
    assert handler.proxy_open(
        bypass_req, "http://user:pass@proxy.invalid:8080", "https") is None
    assert not bypass_req.has_header("Proxy-authorization")

    # リダイレクト: プロキシ経由リクエストの Proxy-authorization が
    # リダイレクト先（NO_PROXY ホストを含む）へコピーされない。
    redirect_handler = material_module._make_redirect_handler()

    class Fp:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class Parent:
        def open(self, req, timeout=None):
            return req

    redirect_handler.parent = Parent()
    proxy_request = urllib.request.Request("https://proxy-target.example/a")
    proxy_request.add_header("Proxy-authorization", "Basic dXNlcjpwYXNz")
    proxy_request.add_header("X-Keep", "1")
    assert proxy_request.has_header("Proxy-authorization")
    new_request = redirect_handler.http_error_302(
        proxy_request, Fp(), 302, "Found",
        {"location": "https://origin.example/b"})
    assert isinstance(new_request, urllib.request.Request)
    assert not new_request.has_header("Proxy-authorization")
    assert new_request.get_header("X-keep") == "1"


def test_redirect_chain_does_not_reattach_proxy_auth_and_proxy_reapplies(
    monkeypatch,
):
    import base64
    import urllib.request

    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy",
                 "NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://user:pass@proxy.invalid:8080")
    monkeypatch.setenv("NO_PROXY", "origin.example")

    class Fp:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class Parent:
        def __init__(self):
            self.calls = []

        def open(self, req, timeout=None):
            self.calls.append(req)
            return req

    opener = material_module._make_opener()
    redirect_handler = next(
        h for h in opener.handlers
        if isinstance(h, urllib.request.HTTPRedirectHandler))
    proxy_handler = next(
        h for h in opener.handlers
        if isinstance(h, urllib.request.ProxyHandler))
    parent = Parent()
    redirect_handler.parent = parent  # type: ignore[attr-defined]
    proxy_handler.parent = parent  # type: ignore[attr-defined]

    # 1) プロキシ対象リクエストに認証ヘッダが付き、proxy へ set_proxy される。
    req1 = urllib.request.Request("https://proxy-target.example/a")
    proxy_handler.proxy_open(req1, "http://user:pass@proxy.invalid:8080", "https")
    assert req1.has_header("Proxy-authorization")
    assert req1.host == "proxy.invalid:8080"
    # 2) リダイレクトで認証ヘッダは除去される。
    req2 = redirect_handler.http_error_302(
        req1, Fp(), 302, "Found",  # type: ignore[arg-type]
        {"location": "https://proxy-target.example/b"})  # type: ignore[arg-type]
    assert req2 is not None and not req2.has_header("Proxy-authorization")
    # 3) リダイレクト先が NO_PROXY 一致ホストなら proxy へ書き換えられず、
    #    認証ヘッダも再付与されない。
    req3 = redirect_handler.http_error_302(
        req1, Fp(), 302, "Found",  # type: ignore[arg-type]
        {"location": "https://origin.example/c"})  # type: ignore[arg-type]
    assert req3 is not None and not req3.has_header("Proxy-authorization")
    assert proxy_handler.proxy_open(
        req3, "http://user:pass@proxy.invalid:8080", "https") is None
    assert not req3.has_header("Proxy-authorization")
    assert req3.host == "origin.example"
    # 4) リダイレクト先が再びプロキシ対象なら proxy_open が認証ヘッダを付ける。
    req4 = urllib.request.Request("https://proxy-target.example/d")
    req4.add_header(
        "Proxy-authorization",
        "Basic " + base64.b64encode(b"user:pass").decode("ascii"))
    assert proxy_handler.proxy_open(
        req4, "http://user:pass@proxy.invalid:8080", "https") is None
    assert req4.has_header("Proxy-authorization")
    assert req4.host == "proxy.invalid:8080"


def test_deadline_connect_uses_remaining_time_per_address(monkeypatch):
    import http.client
    import socket as _socket

    clock = {"now": 1000.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["now"])

    created = []

    class FakeSocket:
        def __init__(self, af, socktype, proto):
            self.af = af
            self.timeouts = []
            self.closed = False
            self.connected = None
            created.append(self)

        def settimeout(self, value):
            self.timeouts.append(value)

        def connect(self, addr):
            self.connected = addr
            clock["now"] += 4.0
            if addr[1] == 1:
                raise OSError("first address failed")

        def close(self):
            self.closed = True

        def setsockopt(self, *args):
            return None

        def settimeout_call(self, *args):
            return None

    monkeypatch.setattr(
        _socket, "getaddrinfo",
        lambda host, port, *a, **k: [
            (2, 1, 6, "", ("10.0.0.1", 1)),
            (2, 1, 6, "", ("10.0.0.2", 2)),
        ])
    monkeypatch.setattr(_socket, "socket", lambda af, st, pr: FakeSocket(af, st, pr))
    connection_class = material_module._make_connection_class()

    def fake_super_connect(self):
        self.sock = self._create_connection(
            (self.host, self.port), self.timeout, self.source_address)

    monkeypatch.setattr(
        http.client.HTTPSConnection, "connect", fake_super_connect)
    conn = connection_class("example.invalid", timeout=30.0, deadline=1009.0)
    conn.connect()
    # 1 つ目のアドレスは残り 9 秒、失敗して時間が 4 秒進み、2 つ目は残り 5 秒。
    assert created[0].timeouts[0] == pytest.approx(9.0)
    assert created[1].timeouts[0] == pytest.approx(5.0)
    assert created[0].closed is True
    assert created[1].connected == ("10.0.0.2", 2)
    assert isinstance(conn.sock, material_module._DeadlineSocket)

    # 接続中に期限を過ぎた場合は成功を返さず TimeoutError（ソケットは閉じる）。
    def failing_connect(self):
        self.sock = self._create_connection(
            (self.host, self.port), self.timeout, self.source_address)
        clock["now"] = 4000.0

    monkeypatch.setattr(http.client.HTTPSConnection, "connect", failing_connect)
    conn2 = connection_class("example.invalid", timeout=30.0, deadline=3001.0)
    clock["now"] = 3000.0
    before = len(created)
    with pytest.raises(TimeoutError, match="deadline"):
        conn2.connect()
    assert len(created) > before
    assert created[-1].closed is True


def test_cli_default_version_tracks_chart_algorithm(monkeypatch, tmp_path):
    # CLI の既定材料版は a<chart algorithm version>。フル生成は CI 時間・
    # flaky を避けるため、生成関数を差し替えて渡された version を確認する。
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_clm_tool", ROOT / "tools" / "generate_calibration_charts.py")
    assert spec is not None and spec.loader is not None
    tool_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool_mod)
    captured = {}

    class MinimalMaterial:
        def __init__(self):
            self.base_dir = tmp_path
            self.manifest_path = tmp_path / "manifest.json"
            self.version = ""
            self.provenance = "generated_test_charts"
            self.material_source = "synthetic"
            self.manifest = {"composition": {}}

    def fake_generate(output, *, version):
        captured["version"] = version
        material = MinimalMaterial()
        material.base_dir = output
        material.version = version
        return material

    monkeypatch.setattr(tool_mod, "generate_calibration_charts", fake_generate)
    assert tool_mod.main(["--output", str(tmp_path / "out")]) == 0
    assert captured["version"] == f"a{CHART_ALGORITHM_VERSION}"
    # 明示 --version も渡る。
    assert tool_mod.main(["--output", str(tmp_path / "out"), "--version", "v9"]) == 0
    assert captured["version"] == "v9"


def test_generate_retains_only_one_rendered_image(monkeypatch, tmp_path):
    # 保持する描画画像は直前の 1 枚だけ。同じ絵柄・解像度の連続は再利用し、
    # 絵柄が変わると再描画する（grain は絵柄固有なので係数は常に 1.0）。
    calls = []
    original = material_module.render_calibration_chart

    def counting_render(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(
        material_module, "render_calibration_chart", counting_render)
    specs = [
        CalibrationChartSpec(width=64, height=48, format="PNG",
                             compression="png_compress_level=8", variant=0),
        CalibrationChartSpec(width=64, height=48, format="PNG",
                             compression="png_compress_level=9", variant=0),
        CalibrationChartSpec(width=64, height=48, format="WEBP",
                             compression="webp_lossless", variant=0),
        CalibrationChartSpec(width=64, height=48, format="JPEG",
                             compression="jpeg_quality=74_progressive_444",
                             variant=1),
    ]
    generate_calibration_charts(
        tmp_path / "consecutive", version="v1", specs=specs)
    # 同一絵柄・同一解像度の 3 枚は 1 回描画、絵柄 1 は別描画で計 2 回。
    assert len(calls) == 2
    assert calls[0][1] == {"variant": 0, "grain": 1.0}
    assert calls[1][1] == {"variant": 1, "grain": 1.0}

def test_verify_material_files_accepts_generated_default(default_charts):
    # 生成既定は manifest と実ファイル検証を通る（符号化マーカー追加後も）。
    assert verify_material_files(
        default_charts.manifest, default_charts.base_dir) == []


def _jpeg_sof(marker: int, *, sampling: int = 0x11,
              nf: int = 3, fill: bytes = b"") -> bytes:
    """JPEG SOI + APP0 + SOF セグメントを正しい長さ・nf で組み立てる。"""
    app0_payload = b"JFIF\x00\x00"
    app0 = b"\xff\xe0" + (2 + len(app0_payload)).to_bytes(2, "big") + app0_payload
    comps = bytearray()
    for idx in range(nf):
        comps += bytes([idx + 1, sampling, 0])
    payload = bytes([8, 0, 16, 0, 16, nf]) + bytes(comps)
    sof = b"\xff" + fill + bytes([marker]) + (2 + len(payload)).to_bytes(2, "big") + payload
    return b"\xff\xd8" + app0 + sof


def test_encoding_marker_check_rejects_partial_matches_and_wrong_lossy():
    # 部分一致（圧縮データ中の VP8L 等）では通らず、先頭チャンク／実セグメントで
    # 判定することを固定する。否定分岐（lossless なのに VP8、lossy なのに VP8L、
    # baseline SOF0、4:2:0 サンプリング）も固定する。
    ok_jpeg = _jpeg_sof(0xC2)
    assert material_module._encoding_marker_problems(
        "JPEG", "jpeg_quality=74_progressive_444", ok_jpeg) == []
    baseline = _jpeg_sof(0xC0)
    assert material_module._encoding_marker_problems(
        "JPEG", "jpeg_quality=74_progressive_444", baseline)
    subsampled = _jpeg_sof(0xC2, sampling=0x22)
    assert material_module._encoding_marker_problems(
        "JPEG", "jpeg_quality=74_progressive_444", subsampled)
    wrong_nf = _jpeg_sof(0xC2, nf=2)
    assert material_module._encoding_marker_problems(
        "JPEG", "jpeg_quality=74_progressive_444", wrong_nf)
    filled = _jpeg_sof(0xC2, fill=b"\xff")
    assert material_module._encoding_marker_problems(
        "JPEG", "jpeg_quality=74_progressive_444", filled) == []
    # RIFF ヘッダが VP8L に見えても先頭チャンク FourCC が VP8 なら lossless では拒否。
    lossy = b"RIFF\x00\x00\x00\x00WEBPVP8 " + b"x" * 40
    assert material_module._encoding_marker_problems("WEBP", "webp_lossless", lossy)
    assert material_module._encoding_marker_problems("WEBP", "webp_quality=98", lossy) == []
    lossless = b"RIFF\x00\x00\x00\x00WEBPVP8L" + b"VP8 " + b"x" * 40
    assert material_module._encoding_marker_problems("WEBP", "webp_lossless", lossless) == []
    assert material_module._encoding_marker_problems("WEBP", "webp_quality=98", lossless)
    assert material_module._encoding_marker_problems("WEBP", "webp_lossless", b"not-a-webp" + b"VP8L")

def test_verify_material_files_rejects_wrong_encoding_markers(tmp_path):
    # 生成物の符号化マーカー（progressive/4:4:4、VP8L/VP8）検証を固定する。
    material = _generate_small(tmp_path / "release", version="v1")
    manifest = material.manifest
    jpeg_entry = next(
        e for e in manifest["files"] if e["format"] == "JPEG")
    jpeg_path = Path(material.base_dir) / jpeg_entry["name"]
    # 同じ画素を baseline JPEG として再符号化し、マニフェストを自己整合に
    # 書き換えてもマーカー検証で拒否される。
    import importlib

    Image = importlib.import_module("PIL.Image")
    with Image.open(jpeg_path) as image:
        image.load()
        baseline = image.copy()
    baseline_path = tmp_path / "baseline.jpg"
    baseline.save(baseline_path, format="JPEG", quality=74, progressive=False,
                  subsampling=0)
    raw = baseline_path.read_bytes()
    jpeg_path.write_bytes(raw)
    changed = copy.deepcopy(manifest)
    changed["files"][manifest["files"].index(jpeg_entry)]["bytes"] = len(raw)
    changed["files"][manifest["files"].index(jpeg_entry)]["sha256"] = (
        material_module._sha256_bytes(raw))
    changed["composition"] = material_module._composition_for_files(
        changed["files"])
    problems = verify_material_files(
        changed, material.base_dir, expected_specs=_small_specs())
    assert any("progressive" in p for p in problems), problems

