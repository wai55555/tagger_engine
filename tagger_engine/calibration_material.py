"""較正材料（テストチャート）の生成・検証・取得（層B 配布統合API）。

材料非依存の較正コアから分離した材料スライス。較正専用のテストチャートを
決定論的に生成し、マニフェスト（版・ファイル・SHA256・形式／解像度／圧縮構成）を
出力する。Release 資産 URL からの取得は明示呼び出し時だけ行い、import 時には
ネットワーク・ファイル書き込み・設定読み込みを行わない。

- 生成画像は較正専用のテストチャート（カラーチェッカー、グレースケール段階、
  解像度ウェッジ、ジーメンススター、圧縮ストレス用テクスチャ、細かい較正グレイン、
  位置合わせバー）で、無意味なノイズ画像群ではない。形式は JPEG / PNG / WebP、
  解像度は 640x480 / 1024x768 / 1280x720 / 1600x1200（すべて 448px 級モデル
  入力より大きい原画像帯を含む）、圧縮は形式ごとに 2 段階。
- 取得・検証は結果ファイルではなくマニフェストと各画像の SHA256 を検証し、
  失敗・オフライン・破損時は material=None の失敗を返して較正を判定不能にする
  （呼び出し側は表引き自動値で処理する）。キャッシュは版ごとに分け、同じ版では
  再取得しない。取得・検証の所要時間は ``elapsed_s`` で別途返し、較正本体の
  予算には含めない。
- 材料の出所区分は ``generated_test_charts`` → ``synthetic``、
  ``extracted_real`` → ``original`` に対応し、``CalibrationMaterial.material_source``
  を ``run_calibration_sweep(material_source=...)`` へ渡すことで保存結果へ残る。
  実画像抽出の実装は本モジュールに含まない。
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import re
import shutil
import stat
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .calibration import CALIBRATION_MATERIAL_SOURCES

#: 材料マニフェストのスキーマ版（必須）。
MATERIAL_MANIFEST_SCHEMA_VERSION = 1

#: テストチャート生成アルゴリズムの版（決定論性の識別子）。
CHART_ALGORITHM_VERSION = 1

#: 材料の出所区分（生成テストチャート／実画像抽出）。
CALIBRATION_MATERIAL_PROVENANCES = ("generated_test_charts", "extracted_real")

#: マニフェストの読み取り上限（プロトコル保護）。
MAX_MATERIAL_MANIFEST_BYTES = 1024 * 1024

_SAFE_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")
_FORMAT_EXTENSIONS = {"JPEG": (".jpg", ".jpeg"), "PNG": (".png",), "WEBP": (".webp",)}
_ALLOWED_MANIFEST_KEYS = frozenset({
    "schema_version",
    "version",
    "material_provenance",
    "material_source",
    "generator",
    "chart_algorithm_version",
    "files",
    "composition",
})
_ALLOWED_FILE_KEYS = frozenset({
    "name",
    "format",
    "width",
    "height",
    "compression",
    "sha256",
    "bytes",
    "variant",
})


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _as_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    return None


def _clean_string(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _safe_ascii(value: Any) -> str:
    try:
        return ascii(str(value))
    except Exception:  # noqa: BLE001 - 診断で例外を漏らさない
        try:
            return f"<{type(value).__name__}>"
        except Exception:  # noqa: BLE001
            return "<unknown>"


def _validate_version(version: Any) -> str:
    if not _clean_string(version) or not _SAFE_VERSION.match(version):
        raise ValueError("version must match [A-Za-z0-9][A-Za-z0-9._-]{0,99}")
    if version in (".", ".."):
        raise ValueError("version must not be . or ..")
    return version


def material_source_for_provenance(provenance: str) -> str:
    """出所区分を保存結果の material_source 語彙へ対応付ける。

    ``generated_test_charts`` は ``synthetic``、``extracted_real`` は
    ``original``。未知の区分は ``ValueError``。
    """
    if provenance == "generated_test_charts":
        return "synthetic"
    if provenance == "extracted_real":
        return "original"
    raise ValueError("unknown calibration material provenance")


@dataclass(frozen=True)
class CalibrationChartSpec:
    """テストチャート1ファイル分の生成仕様。"""

    width: int
    height: int
    format: str
    compression: str
    variant: int = 0

    def __post_init__(self) -> None:
        if not _is_int(self.width) or not (16 <= self.width <= 8192):
            raise ValueError("width must be an integer in 16..8192")
        if not _is_int(self.height) or not (16 <= self.height <= 8192):
            raise ValueError("height must be an integer in 16..8192")
        if self.format not in _ALLOWED_FORMATS:
            raise ValueError("format must be JPEG, PNG or WEBP")
        allowed_compression = {
            "JPEG": ("jpeg_quality=70", "jpeg_quality=92"),
            "PNG": ("png_compress_level=1", "png_compress_level=9"),
            "WEBP": ("webp_quality=70", "webp_quality=92"),
        }[self.format]
        if self.compression not in allowed_compression:
            raise ValueError("compression is not supported for the format")
        if not _is_int(self.variant) or self.variant < 0:
            raise ValueError("variant must be a non-negative integer")


def default_chart_specs() -> tuple[CalibrationChartSpec, ...]:
    """既定のテストチャート構成表（4解像度 × 3形式 × 2圧縮 = 24ファイル）。

    解像度: 640x480, 1024x768, 1280x720, 1600x1200（448px級入力より大きい帯を含む）。
    圧縮: JPEG/WebP は quality 70 と 92、PNG は lossless compress_level 1 と 9。
    同一解像度の画像は同じテストチャート画素を各形式・圧縮で符号化したもの。
    """
    resolutions = ((640, 480), (1024, 768), (1280, 720), (1600, 1200))
    specs: list[CalibrationChartSpec] = []
    for variant, (width, height) in enumerate(resolutions):
        for fmt, compressions in (
            ("JPEG", ("jpeg_quality=70", "jpeg_quality=92")),
            ("PNG", ("png_compress_level=1", "png_compress_level=9")),
            ("WEBP", ("webp_quality=70", "webp_quality=92")),
        ):
            for compression in compressions:
                specs.append(CalibrationChartSpec(
                    width=width, height=height, format=fmt,
                    compression=compression, variant=variant))
    return tuple(specs)


def _chart_palette() -> tuple[tuple[int, int, int], ...]:
    return (
        (115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67),
        (133, 128, 177), (103, 189, 170), (214, 126, 44), (80, 91, 166),
        (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
        (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31),
        (187, 86, 149), (8, 133, 161), (242, 243, 242), (200, 200, 200),
        (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52),
    )


def render_calibration_chart(width: int, height: int, *, variant: int = 0) -> Any:
    """テストチャート画像を決定論的に描画して Pillow Image を返す。

    色チェッカー、グレースケール段階、カラーグラデーション、解像度ウェッジ、
    ジーメンススター、圧縮ストレステクスチャ、細かい較正グレイン、位置合わせバーを
    含む、較正専用と分かる構成のチャート。乱数は固定 seed の決定論的生成器だけを
    使う。Pillow/NumPy は呼び出し時に遅延 import する。
    """
    if not _is_int(width) or not (16 <= width <= 8192):
        raise ValueError("width must be an integer in 16..8192")
    if not _is_int(height) or not (16 <= height <= 8192):
        raise ValueError("height must be an integer in 16..8192")
    if not _is_int(variant) or variant < 0:
        raise ValueError("variant must be a non-negative integer")
    np = importlib.import_module("numpy")
    Image = importlib.import_module("PIL.Image")

    yy, xx = np.mgrid[0:height, 0:width]
    arr = np.empty((height, width, 3), dtype=np.float64)
    arr[:] = (238, 238, 232)
    margin = max(4, int(min(width, height) * 0.015))
    arr[:margin, :, :] = 24
    arr[-margin:, :, :] = 24
    arr[:, :margin, :] = 24
    arr[:, -margin:, :] = 24
    inner = np.zeros((height, width), dtype=bool)
    inner[margin:height - margin, margin:width - margin] = True
    grid_period = max(16, int(min(width, height) / 16))
    grid = ((xx % grid_period) < 1) | ((yy % grid_period) < 1)
    arr[grid & inner] = (206, 208, 202)

    left = int(width * 0.04)
    right = int(width * 0.96)
    top = int(height * 0.05)
    bottom = int(height * 0.95)

    # 1) 色チェッカー（6x4 patches, deterministic palette order by variant）
    palette = _chart_palette()
    cols, rows = 6, 4
    x0, y0 = left, top
    x1, y1 = int(width * 0.48), int(height * 0.40)
    cw = max(1, (x1 - x0) // cols)
    ch = max(1, (y1 - y0) // rows)
    for idx in range(cols * rows):
        color = palette[(idx + variant) % len(palette)]
        r, col = divmod(idx, cols)
        ya, yb = y0 + r * ch, y0 + (r + 1) * ch - 1
        xa, xb = x0 + col * cw, x0 + (col + 1) * cw - 1
        arr[ya:yb, xa:xb] = color
        arr[ya:ya + 2, xa:xb] = (20, 20, 20)
        arr[yb - 2:yb, xa:xb] = (20, 20, 20)
        arr[ya:yb, xa:xa + 2] = (20, 20, 20)
        arr[ya:yb, xb - 2:xb] = (20, 20, 20)

    # 2) グレースケール段階とカラーグラデーション
    steps = 16
    x0, x1 = left, int(width * 0.48)
    y0, y1 = int(height * 0.62), int(height * 0.90)
    for step in range(steps):
        value = round(255 * step / (steps - 1))
        xa = x0 + (x1 - x0) * step // steps
        xb = x0 + (x1 - x0) * (step + 1) // steps
        arr[y0:y1, xa:xb] = (value, value, value)
    gy0, gy1 = int(height * 0.43), int(height * 0.57)
    xs = np.linspace(0.0, 1.0, max(1, x1 - x0))
    arr[gy0:gy1, x0:x1, 0] = (255 * xs)[None, :]
    arr[gy0:gy1, x0:x1, 1] = (255 * (1 - xs))[None, :]
    arr[gy0:gy1, x0:x1, 2] = (128 + 127 * np.sin(np.pi * xs))[None, :]

    # 3) 解像度ウェッジ（細かい周期の白黒パターン）とジーメンススター
    xr0, xr1 = int(width * 0.52), right
    yr0 = top
    periods = [2, 3, 4, 6, 8, 12, 16, 24]
    band_h = max(1, (int(height * 0.40) - yr0) // len(periods))
    for bi, period in enumerate(periods):
        ya = yr0 + bi * band_h
        yb = ya + band_h - 1
        pat = (((xx[ya:yb, xr0:xr1] + variant * 3) // max(1, period // 2)) % 2)
        arr[ya:yb, xr0:xr1] = np.where(pat[..., None] == 0, 18.0, 242.0)

    cx = width * 0.74
    cy = height * 0.60
    radius = min(width * 0.20, height * 0.28)
    dx = xx - cx
    dy = yy - cy
    rr = np.sqrt(dx * dx + dy * dy)
    mask = (rr <= radius) & (rr >= radius * 0.04)
    spokes = 48 + variant * 4
    angle = np.arctan2(dy, dx) + variant * 0.13
    star = np.sin(angle * spokes) >= 0
    arr[mask] = (228, 228, 220)
    arr[mask & star] = (15, 15, 15)
    ring = (rr <= radius) & (rr >= radius - 2)
    arr[ring] = (190, 20, 20)

    # 4) 圧縮ストレス用テクスチャパッチ（決定的な粗い粒状パターン）
    tx0, tx1 = int(width * 0.52), right
    ty0, ty1 = int(height * 0.72), bottom
    tw = max(1, tx1 - tx0)
    th = max(1, ty1 - ty0)
    rng = np.random.default_rng(1234 + variant)
    grain = rng.integers(0, 256, size=(max(1, th // 2), max(1, tw // 2)), dtype=np.uint8)
    grain_img = Image.fromarray(grain, mode="L").resize(
        (tw, th), Image.Resampling.NEAREST)
    garr = np.asarray(grain_img, dtype=np.float64)
    arr[ty0:ty1, tx0:tx1, 0] = garr
    arr[ty0:ty1, tx0:tx1, 1] = np.clip(garr * 0.85 + 20, 0, 255)
    arr[ty0:ty1, tx0:tx1, 2] = np.clip(255 - garr * 0.7, 0, 255)

    # 5) 細かい較正グレイン（構造チャートの視認性を保つ範囲の決定論的テクスチャ）
    rng2 = np.random.default_rng(9000 + variant)
    coarse = rng2.integers(-4, 5, size=(height, width, 3), dtype=np.int16)
    channel_shift = rng2.integers(-3, 4, size=(height, width, 1), dtype=np.int16)
    arr = arr + coarse * 0.6 + channel_shift

    # 6) 位置合わせマーカーバー（四隅の向き）
    bar = max(4, margin * 2)
    arr[margin:margin + bar, margin:margin + bar * 3] = (230, 30, 30)
    arr[margin:margin + bar, width - margin - bar * 3:width - margin] = (30, 120, 230)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _save_chart(image: Any, path: Path, spec: CalibrationChartSpec) -> None:
    if spec.format == "JPEG":
        quality = 70 if spec.compression == "jpeg_quality=70" else 92
        image.save(path, format="JPEG", quality=quality, optimize=False, progressive=False)
    elif spec.format == "WEBP":
        quality = 70 if spec.compression == "webp_quality=70" else 92
        image.save(path, format="WEBP", quality=quality, method=4)
    else:
        level = 1 if spec.compression == "png_compress_level=1" else 9
        image.save(path, format="PNG", compress_level=level, optimize=False)


def _composition_for_files(files: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    formats: dict[str, int] = {}
    resolutions: dict[str, int] = {}
    compression: dict[str, dict[str, int]] = {}
    total_bytes = 0
    for entry in files:
        fmt = str(entry["format"])
        formats[fmt] = formats.get(fmt, 0) + 1
        key = f"{int(entry['width'])}x{int(entry['height'])}"
        resolutions[key] = resolutions.get(key, 0) + 1
        comp = str(entry["compression"])
        bucket = compression.setdefault(fmt, {})
        bucket[comp] = bucket.get(comp, 0) + 1
        total_bytes += int(entry["bytes"])
    return {
        "total_files": len(files),
        "total_bytes": total_bytes,
        "formats": dict(sorted(formats.items())),
        "resolutions": dict(sorted(resolutions.items())),
        "compression": {
            fmt: dict(sorted(values.items())) for fmt, values in sorted(compression.items())
        },
    }


def _manifest_file_name(spec: CalibrationChartSpec, index: int) -> str:
    ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[spec.format]
    comp_tag = spec.compression.replace("=", "").replace("_", "-")
    return f"chart-{index:02d}-{spec.width}x{spec.height}-{spec.format.lower()}-{comp_tag}{ext}"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    text = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)
    return (text + "\n").encode("utf-8")


@dataclass(frozen=True)
class CalibrationMaterial:
    """検証済み／生成済みの較正材料インターフェース。

    ``paths`` はテストチャート等の画像パス列。``material_source`` は保存結果の
    材料出所区分（生成チャートは synthetic、実画像抽出は original）で、
    ``provenance`` はより具体的な出所（generated_test_charts / extracted_real）。
    """

    version: str
    manifest: dict[str, Any]
    paths: tuple[Path, ...]
    base_dir: Path
    manifest_path: Path
    provenance: str
    material_source: str

    @property
    def file_count(self) -> int:
        return len(self.paths)


@dataclass(frozen=True)
class CalibrationMaterialFetch:
    """材料取得の結果。取得・検証の所要は elapsed_s で別途返す。"""

    status: str  # "ok"（新規取得）/ "cached" / "failed"
    material: CalibrationMaterial | None
    elapsed_s: float
    problems: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.material is not None and self.status in ("ok", "cached")

    @property
    def cached(self) -> bool:
        return self.status == "cached"


def material_manifest_problems(manifest: Any) -> list[str]:
    """材料マニフェストの構造・意味検証（ファイル実体は見ない）。空なら有効。"""
    if not isinstance(manifest, Mapping):
        return ["manifest is not an object"]
    problems: list[str] = []
    unknown = sorted(
        _safe_ascii(key) for key in manifest if key not in _ALLOWED_MANIFEST_KEYS)
    if unknown:
        problems.append("unknown manifest keys: " + ", ".join(unknown))
    if "schema_version" not in manifest:
        problems.append("schema_version is required")
    else:
        version = _as_int(manifest.get("schema_version"))
        if version is None:
            problems.append("schema_version must be an integer")
        elif version > MATERIAL_MANIFEST_SCHEMA_VERSION:
            problems.append("schema_version is a future version")
        elif version != MATERIAL_MANIFEST_SCHEMA_VERSION:
            problems.append("schema_version is not supported")
    version_value = manifest.get("version")
    if not isinstance(version_value, str) or not _SAFE_VERSION.match(version_value):
        problems.append("version must match [A-Za-z0-9][A-Za-z0-9._-]{0,99}")
    provenance = manifest.get("material_provenance")
    if not isinstance(provenance, str) or provenance not in CALIBRATION_MATERIAL_PROVENANCES:
        problems.append("material_provenance is not a known provenance")
    else:
        expected_source = material_source_for_provenance(provenance)
        material_source = manifest.get("material_source")
        if material_source not in CALIBRATION_MATERIAL_SOURCES or material_source != expected_source:
            problems.append("material_source does not match material_provenance")
    if not _clean_string(manifest.get("generator")):
        problems.append("generator must be a non-empty string")
    algorithm = manifest.get("chart_algorithm_version")
    if not _is_int(algorithm) or algorithm != CHART_ALGORITHM_VERSION:
        problems.append("chart_algorithm_version is not supported")
    files = manifest.get("files")
    if not isinstance(files, Sequence) or isinstance(files, (str, bytes)) or not files:
        problems.append("files must be a non-empty list")
        return problems
    seen_names: set[str] = set()
    valid_files: list[dict[str, Any]] = []
    for index, entry in enumerate(files):
        label = f"files[{index}]"
        if not isinstance(entry, Mapping):
            problems.append(f"{label} is not an object")
            continue
        unknown_file = sorted(
            _safe_ascii(key) for key in entry if key not in _ALLOWED_FILE_KEYS)
        if unknown_file:
            problems.append(f"{label} has unknown keys: " + ", ".join(unknown_file))
        name = entry.get("name")
        if (not isinstance(name, str) or not name or "/" in name or "\\" in name
                or "\x00" in name or name in (".", "..")):
            problems.append(f"{label}.name must be a safe file name")
        elif name in seen_names:
            problems.append(f"{label}.name is duplicated")
        else:
            seen_names.add(name)
        fmt = entry.get("format")
        if fmt not in _ALLOWED_FORMATS:
            problems.append(f"{label}.format must be JPEG, PNG or WEBP")
        elif isinstance(name, str) and not name.lower().endswith(_FORMAT_EXTENSIONS[fmt]):
            problems.append(f"{label}.name extension does not match format")
        width = _as_int(entry.get("width"))
        height = _as_int(entry.get("height"))
        if width is None or not (1 <= width <= 8192):
            problems.append(f"{label}.width must be an integer in 1..8192")
        if height is None or not (1 <= height <= 8192):
            problems.append(f"{label}.height must be an integer in 1..8192")
        if not _clean_string(entry.get("compression")):
            problems.append(f"{label}.compression must be a non-empty string")
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            problems.append(f"{label}.sha256 must be 64 lowercase hex characters")
        size = _as_int(entry.get("bytes"))
        if size is None or size < 0:
            problems.append(f"{label}.bytes must be a non-negative integer")
        variant = _as_int(entry.get("variant"))
        if variant is None or variant < 0:
            problems.append(f"{label}.variant must be a non-negative integer")
        if (isinstance(name, str) and fmt in _ALLOWED_FORMATS
                and width is not None and height is not None
                and _clean_string(entry.get("compression"))
                and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
                and size is not None and variant is not None):
            valid_files.append({
                "name": name, "format": fmt, "width": width, "height": height,
                "compression": entry["compression"], "sha256": digest,
                "bytes": size, "variant": variant,
            })
    composition = manifest.get("composition")
    if not isinstance(composition, Mapping):
        problems.append("composition must be an object")
    elif len(valid_files) == len(files):
        expected = _composition_for_files(valid_files)
        if dict(composition) != expected:
            problems.append("composition does not match files")
    return problems


def verify_material_files(
    manifest: Any,
    base_dir: str | os.PathLike[str],
    *,
    verify_image_headers: bool = True,
) -> list[str]:
    """マニフェストと実ファイル（サイズ・SHA256・形式・寸法）を照合する。"""
    problems = material_manifest_problems(manifest)
    if problems:
        return problems
    assert isinstance(manifest, Mapping)
    root = Path(base_dir)
    result: list[str] = []
    for entry in manifest["files"]:
        name = entry["name"]
        path = root / name
        if path.is_symlink():
            result.append(f"{name}: symlink is not allowed")
            continue
        try:
            st = os.lstat(path)
        except OSError as exc:
            result.append(f"{name}: file is missing or unreadable ({type(exc).__name__})")
            continue
        if not stat.S_ISREG(st.st_mode):
            result.append(f"{name}: not a regular file")
            continue
        if st.st_size != int(entry["bytes"]):
            result.append(f"{name}: byte size mismatch")
            continue
        try:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                while True:
                    chunk = handle.read(1 << 20)
                    if not chunk:
                        break
                    digest.update(chunk)
        except OSError as exc:
            result.append(f"{name}: could not be read ({type(exc).__name__})")
            continue
        if digest.hexdigest() != entry["sha256"]:
            result.append(f"{name}: sha256 mismatch")
            continue
        if verify_image_headers:
            try:
                Image = importlib.import_module("PIL.Image")
                with Image.open(path) as image:
                    actual_format = image.format
                    actual_size = image.size
            except Exception as exc:  # noqa: BLE001 - 破損画像は問題として返す
                result.append(f"{name}: image header is unreadable ({type(exc).__name__})")
                continue
            if actual_format != entry["format"]:
                result.append(f"{name}: format mismatch")
            if actual_size != (int(entry["width"]), int(entry["height"])):
                result.append(f"{name}: dimension mismatch")
    return result


def generate_calibration_charts(
    output_dir: str | os.PathLike[str],
    *,
    version: str,
    specs: Sequence[CalibrationChartSpec] | None = None,
    manifest_name: str = "manifest.json",
) -> CalibrationMaterial:
    """テストチャート群とマニフェストを決定論的に生成する。

    指定ディレクトリへ画像ファイルとマニフェストを書き出す明示的な生成入口。
    マニフェストは版・ファイル一覧（形式・解像度・圧縮・SHA256・バイト数）・
    構成表を含み、同じ入力から同じバイト列的出力を得る（タイムスタンプなし）。
    """
    version_value = _validate_version(version)
    if not _clean_string(manifest_name) or "/" in manifest_name or "\\" in manifest_name:
        raise ValueError("manifest_name must be a safe file name")
    if specs is None:
        spec_list = list(default_chart_specs())
    else:
        spec_list = list(specs)
    if not spec_list:
        raise ValueError("specs must not be empty")
    for spec in spec_list:
        if not isinstance(spec, CalibrationChartSpec):
            raise TypeError("specs must contain CalibrationChartSpec items")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    rendered: dict[tuple[int, int, int], Any] = {}
    entries: list[dict[str, Any]] = []
    paths: list[Path] = []
    for index, spec in enumerate(spec_list, start=1):
        key = (spec.width, spec.height, spec.variant)
        image = rendered.get(key)
        if image is None:
            image = render_calibration_chart(
                spec.width, spec.height, variant=spec.variant)
            rendered[key] = image
        name = _manifest_file_name(spec, index)
        if name in {entry["name"] for entry in entries}:
            raise ValueError("duplicate chart file name")
        path = root / name
        _save_chart(image, path, spec)
        data = path.read_bytes()
        entries.append({
            "name": name,
            "format": spec.format,
            "width": spec.width,
            "height": spec.height,
            "compression": spec.compression,
            "sha256": _sha256_bytes(data),
            "bytes": len(data),
            "variant": spec.variant,
        })
        paths.append(path)
    manifest = {
        "schema_version": MATERIAL_MANIFEST_SCHEMA_VERSION,
        "version": version_value,
        "material_provenance": "generated_test_charts",
        "material_source": material_source_for_provenance("generated_test_charts"),
        "generator": "tagger_engine.calibration_material.test_charts",
        "chart_algorithm_version": CHART_ALGORITHM_VERSION,
        "files": entries,
        "composition": _composition_for_files(entries),
    }
    problems = material_manifest_problems(manifest)
    if problems:
        raise ValueError("invalid generated manifest: " + "; ".join(problems))
    manifest_path = root / manifest_name
    manifest_path.write_bytes(_manifest_bytes(manifest))
    return CalibrationMaterial(
        version=version_value,
        manifest=manifest,
        paths=tuple(paths),
        base_dir=root,
        manifest_path=manifest_path,
        provenance="generated_test_charts",
        material_source=material_source_for_provenance("generated_test_charts"),
    )


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"invalid JSON constant: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {_safe_ascii(key)}")
        result[key] = value
    return result


def _parse_manifest_bytes(data: bytes) -> tuple[Any | None, list[str]]:
    if not isinstance(data, (bytes, bytearray)):
        return None, ["manifest fetch did not return bytes"]
    raw = bytes(data)
    if len(raw) > MAX_MATERIAL_MANIFEST_BYTES:
        return None, ["manifest is too large"]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None, ["manifest is not valid UTF-8"]
    try:
        payload = json.loads(
            text, parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        return None, [f"invalid manifest JSON: {type(exc).__name__}"]
    return payload, []


def load_calibration_material(
    base_dir: str | os.PathLike[str],
    *,
    manifest_name: str = "manifest.json",
    expected_version: str | None = None,
    verify: bool = True,
) -> tuple[CalibrationMaterial | None, list[str]]:
    """ローカルディレクトリの検証済みマニフェストから材料を読み込む。"""
    root = Path(base_dir)
    manifest_path = root / manifest_name
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return None, ["manifest file is missing or not a regular file"]
    try:
        raw = manifest_path.read_bytes()
    except OSError as exc:
        return None, [f"manifest could not be read: {type(exc).__name__}"]
    manifest, parse_problems = _parse_manifest_bytes(raw)
    if parse_problems:
        return None, parse_problems
    problems = material_manifest_problems(manifest)
    if (expected_version is not None and isinstance(manifest, Mapping)
            and manifest.get("version") != expected_version):
        problems.append("manifest version does not match the expected version")
    if problems:
        return None, problems
    assert isinstance(manifest, Mapping)
    if verify:
        problems = verify_material_files(manifest, root)
        if problems:
            return None, problems
    provenance = str(manifest["material_provenance"])
    material = CalibrationMaterial(
        version=str(manifest["version"]),
        manifest=dict(manifest),
        paths=tuple(root / str(entry["name"]) for entry in manifest["files"]),
        base_dir=root,
        manifest_path=manifest_path,
        provenance=provenance,
        material_source=material_source_for_provenance(provenance),
    )
    return material, []


def _default_fetcher(url: str, timeout_s: float | None) -> bytes:
    import urllib.request

    with urllib.request.urlopen(url, timeout=timeout_s) as response:
        return bytes(response.read())


def _fetch_url_bytes(
    fetcher: Callable[[str], Any] | None,
    url: str,
    timeout_s: float | None,
) -> bytes:
    if fetcher is None:
        data = _default_fetcher(url, timeout_s)
    else:
        data = fetcher(url)
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("fetcher did not return bytes")  # noqa: TRY004
    return bytes(data)


def fetch_calibration_material(
    *,
    manifest_url: str,
    version: str,
    cache_dir: str | os.PathLike[str],
    provenance: str = "generated_test_charts",
    fetcher: Callable[[str], Any] | None = None,
    timeout_s: float | None = None,
) -> CalibrationMaterialFetch:
    """Release 資産 URL から材料を取得・検証し、版ごとにキャッシュする。

    - マニフェストと各画像の SHA256／サイズ／形式／寸法を検証し、失敗した材料は
      返さない（``status=failed``・``material=None``）。呼び出し側は較正を判定不能
      として保存せず表引き自動値で処理する。
    - キャッシュは ``cache_dir/<version>/``。同じ版のキャッシュが有効なら取得を
      行わず ``status=cached`` を返す（版が変わったときだけ再取得）。キャッシュが
      破損している場合は同じ版で再取得せず失敗を返す。
    - 取得・検証の所要時間を ``elapsed_s`` で返す（較正本体の約2分予算には含めない）。
    - ``fetcher`` は URL を受け取り bytes を返す callable（テスト・差し替え用）。
      省略時のみ urllib で取得する（import 時・通常の import ではネットワークなし）。
    """
    started = time.perf_counter()
    try:
        if not _clean_string(manifest_url) or "://" not in manifest_url:
            raise ValueError("manifest_url must be a non-empty URL")
        version_value = _validate_version(version)
        if provenance not in CALIBRATION_MATERIAL_PROVENANCES:
            raise ValueError("unknown calibration material provenance")
        expected_source = material_source_for_provenance(provenance)
        if fetcher is not None and not callable(fetcher):
            raise ValueError("fetcher must be callable or None")
        if timeout_s is not None and (
            not isinstance(timeout_s, (int, float)) or isinstance(timeout_s, bool)
            or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0
        ):
            raise ValueError("timeout_s must be a finite positive number or None")
        cache_root = Path(cache_dir)
        target_dir = cache_root / version_value
        # キャッシュがあれば版が同じ限り再取得しない。
        if target_dir.exists():
            material, problems = load_calibration_material(
                target_dir, expected_version=version_value, verify=True)
            if material is None:
                return CalibrationMaterialFetch(
                    status="failed", material=None,
                    elapsed_s=time.perf_counter() - started,
                    problems=tuple(problems or ["cached material is invalid"]))
            if material.provenance != provenance or material.material_source != expected_source:
                return CalibrationMaterialFetch(
                    status="failed", material=None,
                    elapsed_s=time.perf_counter() - started,
                    problems=("cached material provenance does not match the request",))
            return CalibrationMaterialFetch(
                status="cached", material=material,
                elapsed_s=time.perf_counter() - started)
        # 取得（マニフェスト→各ファイル）。失敗時は一時ディレクトリを破棄。
        try:
            manifest_bytes = _fetch_url_bytes(fetcher, manifest_url, timeout_s)
        except Exception as exc:  # noqa: BLE001 - 取得失敗は判定不能として返す
            return CalibrationMaterialFetch(
                status="failed", material=None,
                elapsed_s=time.perf_counter() - started,
                problems=(f"manifest fetch failed: {type(exc).__name__}",))
        manifest, parse_problems = _parse_manifest_bytes(manifest_bytes)
        if parse_problems:
            return CalibrationMaterialFetch(
                status="failed", material=None,
                elapsed_s=time.perf_counter() - started,
                problems=tuple(parse_problems))
        problems = material_manifest_problems(manifest)
        if not problems:
            assert isinstance(manifest, Mapping)
            if manifest.get("version") != version_value:
                problems.append("manifest version does not match the requested version")
            if manifest.get("material_provenance") != provenance:
                problems.append("manifest provenance does not match the requested provenance")
            if manifest.get("material_source") != expected_source:
                problems.append("manifest material_source does not match the requested provenance")
        if problems:
            return CalibrationMaterialFetch(
                status="failed", material=None,
                elapsed_s=time.perf_counter() - started,
                problems=tuple(problems))
        assert isinstance(manifest, Mapping)
        base_url = manifest_url.rsplit("/", 1)[0]
        cache_root.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".{version_value}-", dir=str(cache_root)))
        try:
            entries = list(manifest["files"])
            for entry in entries:
                file_url = f"{base_url}/{entry['name']}"
                try:
                    file_bytes = _fetch_url_bytes(fetcher, file_url, timeout_s)
                except Exception as exc:  # noqa: BLE001
                    return CalibrationMaterialFetch(
                        status="failed", material=None,
                        elapsed_s=time.perf_counter() - started,
                        problems=(f"file fetch failed: {entry['name']} ({type(exc).__name__})",))
                if len(file_bytes) != int(entry["bytes"]):
                    return CalibrationMaterialFetch(
                        status="failed", material=None,
                        elapsed_s=time.perf_counter() - started,
                        problems=(f"file size mismatch: {entry['name']}",))
                if _sha256_bytes(file_bytes) != entry["sha256"]:
                    return CalibrationMaterialFetch(
                        status="failed", material=None,
                        elapsed_s=time.perf_counter() - started,
                        problems=(f"file sha256 mismatch: {entry['name']}",))
                (tmp_dir / entry["name"]).write_bytes(file_bytes)
            file_problems = verify_material_files(manifest, tmp_dir)
            if file_problems:
                return CalibrationMaterialFetch(
                    status="failed", material=None,
                    elapsed_s=time.perf_counter() - started,
                    problems=tuple(file_problems))
            (tmp_dir / "manifest.json").write_bytes(_manifest_bytes(manifest))
            if target_dir.exists():
                # 競合して既に作られていたら既存キャッシュを検証して使う。
                shutil.rmtree(tmp_dir, ignore_errors=True)
                material, load_problems = load_calibration_material(
                    target_dir, expected_version=version_value, verify=True)
                if material is None:
                    return CalibrationMaterialFetch(
                        status="failed", material=None,
                        elapsed_s=time.perf_counter() - started,
                        problems=tuple(load_problems or ["cache appeared but is invalid"]))
                if (material.provenance != provenance
                        or material.material_source != expected_source):
                    return CalibrationMaterialFetch(
                        status="failed", material=None,
                        elapsed_s=time.perf_counter() - started,
                        problems=("cached material provenance does not match the request",))
                return CalibrationMaterialFetch(
                    status="cached", material=material,
                    elapsed_s=time.perf_counter() - started)
            os.replace(tmp_dir, target_dir)
            material, load_problems = load_calibration_material(
                target_dir, expected_version=version_value, verify=True)
            if material is None:
                return CalibrationMaterialFetch(
                    status="failed", material=None,
                    elapsed_s=time.perf_counter() - started,
                    problems=tuple(load_problems or ["downloaded material is invalid"]))
            if material.provenance != provenance or material.material_source != expected_source:
                return CalibrationMaterialFetch(
                    status="failed", material=None,
                    elapsed_s=time.perf_counter() - started,
                    problems=("downloaded material provenance does not match the request",))
            return CalibrationMaterialFetch(
                status="ok", material=material,
                elapsed_s=time.perf_counter() - started)
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001 - 取得・検証失敗は判定不能として返す
        message = str(exc) if isinstance(exc, ValueError) else (
            f"material fetch failed: {type(exc).__name__}")
        return CalibrationMaterialFetch(
            status="failed", material=None,
            elapsed_s=time.perf_counter() - started,
            problems=(message,))
