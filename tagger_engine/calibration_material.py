"""較正材料（テストチャート）の生成・検証・取得（層B 配布統合API）。

材料非依存の較正コアから分離した材料スライス。較正専用のテストチャートを
決定論的に生成し、マニフェスト（版・ファイル・SHA256・形式／解像度／圧縮構成）を
出力する。Release 資産 URL からの取得は明示呼び出し時だけ行い、import 時には
ネットワーク・ファイル書き込み・設定読み込みを行わない。

- 生成画像は較正専用のテストチャートで、無意味なノイズ画像群ではない。18 種の
  異なる絵柄（カラーチェッカー、グレーウェッジ、図形、カラーバー、滑らかな
  グラデーション、シャープなエッジ、文字列風、線画、チェッカー、ジーメンス
  スター、網点、解像度楔、細ノイズ、色ノイズ、圧縮テクスチャ、写真風、写真風の
  質感、総合較正ボード）を 1 ファイル 1 絵柄で形式・解像度・圧縮条件へ 1 対 1 に
  割り当てる。形式は 6 JPEG / 6 PNG / 6 WebP、解像度は 640x480 / 1024x768 /
  1280x720 / 1600x1200（すべて 448px 級モデル入力より大きい原画像帯）、圧縮は
  形式ごとに 2 段階（JPEG は quality 74/78 のプログレッシブ 4:4:4、PNG は
  compress_level 8/9、WebP は lossless と quality 98）を各 3 枚ずつ。微細グレイン
  振幅は形式ではなく絵柄ごとに持ち（``_CHART_DESIGN_GRAIN``、0.10〜0.24）、
  絵柄の内容と合わせて形式別デコードコストを実画像へ寄せる。
- 取得・検証は結果ファイルではなくマニフェストと各画像の SHA256 を検証し、
  失敗・オフライン・破損時は material=None の失敗を返して較正を判定不能にする
  （呼び出し側は表引き自動値で処理する）。キャッシュは版ごとに分け、同じ版では
  再取得しない。取得・検証の所要時間は ``elapsed_s`` で別途返し、較正本体の
  予算には含めない。
- 取得の信頼境界と上限: manifest_url は https のみ（query/fragment なし）で、
  既定 fetcher は https 以外へのリダイレクトも拒否し、https 限定ブロッカーで
  `file:`・`data:` URL も拒否する。既定 opener は内部で毎回構築し
  install_opener を使わない。プロキシは呼び出し時点の環境変数
  （`HTTP_PROXY`/`HTTPS_PROXY`/`NO_PROXY` 等、大小文字無視）だけを使い、OS の
  システムプロキシ設定（Windows レジストリ／macOS sysconf）やアプリ側で install
  した opener は使わない（opener はリクエストごとに構築するため、環境変数の変更は
  次のリクエスト＝同一取得内の次ファイルから反映される）。プロキシ認証情報
  （Proxy-authorization）は NO_PROXY でバイパスするリクエストとリダイレクト先
  リクエストから除去する。ファイル名はマニフェスト側の安全な ASCII 名。ファイル数・
  1ファイル・合計の上限は宣言値と本文の読み込み中に検査する（ヘッダ・リダイレクト
  応答のバイトは本文上限には数えない）。既定 fetcher は接続ソケットを包んだ
  期限付きリーダでリダイレクト・ヘッダ・chunk-size/trailer 行・本文の読み込みに
  残り時間を反映し、全体期限（既定 300 秒）を強制する（1 リクエストの timeout
  既定 30 秒）。接続段階は全体期限で有界ではない: DNS 解決（getaddrinfo）には
  timeout がなく OS リゾルバの待ちで無期限にブロックし得る。OS の TCP 接続・
  プロキシ CONNECT・TLS ハンドシェイクは、開始前に残り時間で絞ったソケット
  timeout を使うが、これは無通信 timeout であり、低速 drip の相手では timeout が
  リセットされて無期限にブロックし得る（wall-clock の全体期限はそれらのブロッキング
  呼び出しの内部では再強制しない。戻った直後に期限を再確認し、期限超過後の成功は
  返さない）。リダイレクト応答本文は読まずに閉じる（ヘッダと同時に recv 済みの
  最大 64KiB のバッファ分だけは保持され得る）。
  カスタム fetcher には timeout を渡さないため、期限管理は呼び出し側の責務。
  マニフェスト自体の署名検証は行わず、完全性はリリース資産の HTTPS 配信と
  SHA256 照合に依存する。検証時は画像を実デコードするため、8192x8192 のような
  大寸法では RGB 画素で約 201MB（RGBA/CMYK は約 268MB）と作業領域を要し、取得中は
  保持する圧縮バイト（マニフェスト最大 1MiB、宣言ファイル最大 64MiB、合計最大
  256MiB）もピークメモリに含まれる（マニフェストの寸法上限は 1 辺 8192、検証は
  1 ファイルずつ順次デコード）。
- ``generated_test_charts`` は構成を固定する（既定 18 絵柄×1 ファイル=18 または
  呼び出し側が ``expected_specs`` で明示）。``extracted_real`` は構成を固定しない。
  ``chart_algorithm_version`` は両方の出所でスキーマ必須項目として同じ値を要求する。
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
CHART_ALGORITHM_VERSION = 3

#: 材料の出所区分（生成テストチャート／実画像抽出）。
CALIBRATION_MATERIAL_PROVENANCES = ("generated_test_charts", "extracted_real")

#: マニフェストの読み取り上限（プロトコル保護）。
MAX_MATERIAL_MANIFEST_BYTES = 1024 * 1024

#: マニフェストが宣言できるファイル数・1ファイル・合計バイト数の上限。
MAX_MATERIAL_FILES = 64
MAX_MATERIAL_FILE_BYTES = 64 * 1024 * 1024
MAX_MATERIAL_TOTAL_BYTES = 256 * 1024 * 1024

#: 既定 fetcher のリクエストごとの timeout と取得全体の期限（秒）。
DEFAULT_MATERIAL_FETCH_TIMEOUT_S = 30.0
DEFAULT_MATERIAL_MAX_FETCH_S = 300.0

_SAFE_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_SAFE_FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_WINDOWS_RESERVED = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})
_CHUNK_BYTES = 1 << 16
_ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")
_FORMAT_EXTENSIONS = {"JPEG": (".jpg", ".jpeg"), "PNG": (".png",), "WEBP": (".webp",)}
_ALLOWED_COMPRESSION = {
    "JPEG": (
        "jpeg_quality=74_progressive_444",
        "jpeg_quality=78_progressive_444",
    ),
    "PNG": ("png_compress_level=8", "png_compress_level=9"),
    "WEBP": ("webp_lossless", "webp_quality=98"),
}
#: チャートの絵柄（デザイン）一覧。添字が ``CalibrationChartSpec.variant``。
#: デコード負荷の観点で意味の異なる 18 種（色/階調/面/グラデーション/エッジ/
#: 文字列/線画/格子/星/網点/解像度楔/ノイズ/圧縮テクスチャ/写真風/総合ボード）。
_CHART_DESIGNS: tuple[str, ...] = (
    "color-checker",
    "gray-wedge",
    "flat-shapes",
    "color-bars",
    "gradient-smooth",
    "sharp-edges",
    "text-lines",
    "line-art",
    "checkerboard",
    "siemens-star",
    "halftone-dots",
    "resolution-wedges",
    "noise-fine",
    "noise-color",
    "compression-texture",
    "photo-like",
    "photo-texture",
    "calibration-board",
)
#: 絵柄ごとの微細グレイン振幅（チャート固有の複雑さ）。形式ではなく絵柄に
#: 属し、``render_calibration_chart`` の ``grain`` 係数で一様にスケールされる。
#: チェッカー・ジーメンススター・網点・解像度楔は構造自体が高周波なので 0.10、
#: 面主体の絵柄は 0.20、写真風は 0.24 にして、絵柄の違いそのものがデコード
#: 負荷の差になるようにする。
_CHART_DESIGN_GRAIN: tuple[float, ...] = (
    0.20,  # color-checker
    0.20,  # gray-wedge
    0.20,  # flat-shapes
    0.20,  # color-bars
    0.20,  # gradient-smooth
    0.20,  # sharp-edges
    0.12,  # text-lines
    0.12,  # line-art
    0.10,  # checkerboard
    0.10,  # siemens-star
    0.10,  # halftone-dots
    0.10,  # resolution-wedges
    0.20,  # noise-fine
    0.20,  # noise-color
    0.20,  # compression-texture
    0.24,  # photo-like
    0.20,  # photo-texture
    0.20,  # calibration-board
)
#: 微細グレイン振幅の上限（既定 1.0 が最大。構造チャートの可視性を保つ範囲）。
_MAX_CHART_GRAIN = 1.0
#: 圧縮ラベル → Pillow 保存引数の明示対応表（未知ラベルは例外にする）。
_SAVE_PARAMS: dict[str, dict[str, Any]] = {
    "jpeg_quality=74_progressive_444": {
        "format": "JPEG", "quality": 74, "optimize": False,
        "progressive": True, "subsampling": 0,
    },
    "jpeg_quality=78_progressive_444": {
        "format": "JPEG", "quality": 78, "optimize": False,
        "progressive": True, "subsampling": 0,
    },
    "png_compress_level=8": {
        "format": "PNG", "compress_level": 8, "optimize": False,
    },
    "png_compress_level=9": {
        "format": "PNG", "compress_level": 9, "optimize": False,
    },
    "webp_lossless": {
        "format": "WEBP", "lossless": True, "quality": 80, "method": 4,
    },
    "webp_quality=98": {
        "format": "WEBP", "quality": 98, "method": 4,
    },
}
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


def _safe_file_name_problem(name: Any, label: str = "name") -> str | None:
    """安全な単一ファイル名かを検証し、問題があれば説明を返す。

    パス区切り・NUL・`.`/`..`・末尾のドット/空白・Windows 予約名を拒否する。
    英数字と `.` `_` `-` のみ許すため、マニフェストのファイル名は URL の
    パス片としてそのまま結合できる。
    """
    if not isinstance(name, str) or not name:
        return f"{label} must be a non-empty string"
    if not _SAFE_FILE_NAME.match(name) or name in (".", ".."):
        return f"{label} must match [A-Za-z0-9][A-Za-z0-9._-]{{0,127}}"
    if name.endswith((".", " ")):
        return f"{label} must not end with a dot or space"
    stem = name.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED:
        return f"{label} is a reserved device name"
    return None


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
        if self.compression not in _ALLOWED_COMPRESSION[self.format]:
            raise ValueError("compression is not supported for the format")
        if not _is_int(self.variant) or self.variant < 0:
            raise ValueError("variant must be a non-negative integer")


def default_chart_specs() -> tuple[CalibrationChartSpec, ...]:
    """既定のテストチャート構成表（絵柄ごとに 1 ファイル、計 18 ファイル）。

    18 種の絵柄へ形式・解像度・圧縮条件を 1 対 1 で割り当てる（同じ絵柄を
    条件違いで複数枚に増やさない）。形式は 6 JPEG / 6 PNG / 6 WebP、圧縮は
    各形式で 2 ラベルを 3 枚ずつ、解像度は 640x480 / 1024x768 / 1280x720 /
    1600x1200 を 4〜5 枚ずつ。割り当ては形式別のデコードコストが実画像の
    形式別実測と 0.8〜1.25 倍に収まるよう、絵柄ごとの複雑さ（詳細量）に
    合わせて決めている（README の構成表を参照）。
    """
    assignment = (
        # (design index, width, height, format, compression)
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
    return tuple(
        CalibrationChartSpec(width=width, height=height, format=fmt,
                             compression=compression, variant=design)
        for design, width, height, fmt, compression in assignment)

def _chart_palette() -> tuple[tuple[int, int, int], ...]:
    return (
        (115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67),
        (133, 128, 177), (103, 189, 170), (214, 126, 44), (80, 91, 166),
        (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
        (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31),
        (187, 86, 149), (8, 133, 161), (242, 243, 242), (200, 200, 200),
        (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52),
    )


def render_calibration_chart(
    width: int,
    height: int,
    *,
    variant: int = 0,
    grain: float = 1.0,
) -> Any:
    """テストチャート画像を絵柄 ``variant`` で決定論的に描画して Pillow Image を返す。

    ``variant`` は ``_CHART_DESIGNS`` の添字（0..17）で、18 種の絵柄
    （カラーチェッカー、グレーウェッジ、図形、カラーバー、滑らかな
    グラデーション、シャープなエッジ、文字列風、線画、チェッカー、ジーメンス
    スター、網点、解像度楔、細ノイズ、色ノイズ、圧縮テクスチャ、写真風の
    柔らかい絵、写真風の質感、総合較正ボード）のいずれかを選ぶ。全絵柄に
    共通の較正用枠（暗い縁・目盛り・四隅の位置合わせバー）を付ける。
    ``grain`` は絵柄固有の微細ノイズ振幅（``_CHART_DESIGN_GRAIN``）に掛かる
    係数（0..1、範囲外・非有限は ValueError、非数値は TypeError）。既定
    1.0 が設計どおりの振幅。``grain`` は構造ターゲットの形状・位置を変えず、
    全面へ加算する微細ノイズだけをスケールする。
    乱数は固定 seed の決定論的生成器だけを使う。Pillow/NumPy は呼び出し時に
    遅延 import する。
    """
    if not _is_int(width) or not (16 <= width <= 8192):
        raise ValueError("width must be an integer in 16..8192")
    if not _is_int(height) or not (16 <= height <= 8192):
        raise ValueError("height must be an integer in 16..8192")
    if not _is_int(variant) or variant < 0 or variant >= len(_CHART_DESIGNS):
        raise ValueError("variant must be a known chart design index")
    if (not isinstance(grain, (int, float)) or isinstance(grain, bool)):
        raise TypeError("grain must be a finite number in 0..1")
    if isinstance(grain, float) and not math.isfinite(grain):
        raise ValueError("grain must be a finite number in 0..1")
    if grain < 0 or grain > _MAX_CHART_GRAIN:
        raise ValueError("grain must be a finite number in 0..1")
    # 上限 8192x8192 は float64 作業配列で数 GB を要する。既定構成は最大
    # 1600x1200（約 46 MB の作業配列）で、8192 級は明示的な大容量環境専用。
    np = importlib.import_module("numpy")
    Image = importlib.import_module("PIL.Image")

    design = _CHART_DESIGNS[variant]
    yy, xx = np.mgrid[0:height, 0:width]
    arr = np.empty((height, width, 3), dtype=np.float64)
    arr[:] = (238, 238, 232)
    left = int(width * 0.04)
    right = int(width * 0.96)
    top = int(height * 0.05)
    bottom = int(height * 0.95)

    if design == "color-checker":
        cols, rows = 6, 4
        palette = _chart_palette()
        cw = max(1, (right - left) // cols)
        ch = max(1, int((bottom - top) * 0.72) // rows)
        for idx in range(cols * rows):
            color = palette[(idx + variant) % len(palette)]
            r, col = divmod(idx, cols)
            ya, yb = top + r * ch, top + (r + 1) * ch
            xa, xb = left + col * cw, left + (col + 1) * cw
            arr[ya:yb, xa:xb] = color
            arr[ya:ya + 2, xa:xb] = (20, 20, 20)
            arr[yb - 2:yb, xa:xb] = (20, 20, 20)
            arr[ya:yb, xa:xa + 2] = (20, 20, 20)
            arr[ya:yb, xb - 2:xb] = (20, 20, 20)
        g0 = top + rows * ch + 4
        steps = 21
        for step in range(steps):
            value = round(255 * step / (steps - 1))
            xa = left + (right - left) * step // steps
            xb = left + (right - left) * (step + 1) // steps
            arr[g0:bottom, xa:xb] = (value, value, value)

    elif design == "gray-wedge":
        steps = 21
        g1 = top + int((bottom - top) * 0.62)
        for step in range(steps):
            value = round(255 * step / (steps - 1))
            xa = left + (right - left) * step // steps
            xb = left + (right - left) * (step + 1) // steps
            arr[top:g1, xa:xb] = (value, value, value)
        gy0, gy1 = g1 + 6, g1 + 6 + int((bottom - g1) * 0.45)
        xs = np.linspace(0.0, 1.0, max(1, right - left))
        vals = (255 * xs)[None, :]
        arr[gy0:gy1, left:right, 0] = vals
        arr[gy0:gy1, left:right, 1] = vals
        arr[gy0:gy1, left:right, 2] = vals
        py0, patches = gy1 + 6, (26, 77, 153, 230)
        pw = max(1, (right - left) // len(patches))
        for i, value in enumerate(patches):
            xa = left + i * pw
            xb = left + (i + 1) * pw
            arr[py0:bottom, xa:xb] = (value, value, value)

    elif design == "flat-shapes":
        arr[top:bottom, left:right] = (236, 236, 230)
        h = bottom - top
        w = right - left
        cx = left + w * 0.32
        cy = top + h * 0.36
        rad = min(w, h) * 0.20
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        arr[rr <= rad] = (200, 40, 40)
        ring = (rr <= rad * 1.55) & (rr >= rad * 1.25)
        arr[ring] = (40, 90, 180)
        arr[top + int(h * 0.14):top + int(h * 0.48),
            left + int(w * 0.60):left + int(w * 0.92)] = (40, 150, 90)
        tri_x0 = left + int(w * 0.58)
        tri_x1 = left + int(w * 0.94)
        tri_y0 = top + int(h * 0.56)
        tri_y1 = top + int(h * 0.92)
        in_tri_y = (yy >= tri_y0) & (yy <= tri_y1)
        frac = (yy - tri_y0) / max(1, tri_y1 - tri_y0)
        tri_cx = (tri_x0 + tri_x1) / 2.0
        half = (tri_x1 - tri_x0) / 2.0 * frac
        arr[in_tri_y & (np.abs(xx - tri_cx) <= half)] = (230, 170, 30)
        band = np.abs((xx - left) - (yy - top) * (w / max(1, h))) < max(4, w * 0.02)
        band &= (xx >= left) & (xx < right) & (yy >= top) & (yy < bottom)
        arr[band] = (120, 60, 150)

    elif design == "color-bars":
        bars = (
            (235, 235, 235), (235, 235, 20), (20, 235, 235), (20, 200, 20),
            (220, 30, 220), (220, 30, 30), (30, 30, 220), (15, 15, 15),
        )
        b1 = top + int((bottom - top) * 0.60)
        bw = max(1, (right - left) // len(bars))
        for i, color in enumerate(bars):
            xa = left + i * bw
            xb = right if i == len(bars) - 1 else left + (i + 1) * bw
            arr[top:b1, xa:xb] = color
        b2 = b1 + int((bottom - b1) * 0.5)
        for i, color in enumerate(reversed(bars)):
            xa = left + i * bw
            xb = right if i == len(bars) - 1 else left + (i + 1) * bw
            arr[b1:b2, xa:xb] = tuple(128 + (c - 128) // 2 for c in color)
        blocks = ((20, 20, 20), (110, 110, 110), (200, 200, 200), (245, 245, 245))
        bw2 = max(1, (right - left) // len(blocks))
        for i, color in enumerate(blocks):
            xa = left + i * bw2
            xb = right if i == len(blocks) - 1 else left + (i + 1) * bw2
            arr[b2 + 2:bottom, xa:xb] = color

    elif design == "gradient-smooth":
        xs = np.linspace(0.0, 1.0, max(1, right - left))[None, :]
        ys = np.linspace(0.0, 1.0, max(1, bottom - top))[:, None]
        arr[top:bottom, left:right, 0] = 255 * xs * np.ones_like(ys)
        arr[top:bottom, left:right, 1] = 255 * ys * np.ones_like(xs)
        arr[top:bottom, left:right, 2] = 128 + 127 * np.sin(
            np.pi * (xs * ys * 2.0))
        hy0 = top + int((bottom - top) * 0.42)
        hy1 = top + int((bottom - top) * 0.58)
        phase = xs * 3.0
        arr[hy0:hy1, left:right, 0] = 128 + 127 * np.sin(2 * np.pi * phase)
        arr[hy0:hy1, left:right, 1] = 128 + 127 * np.sin(
            2 * np.pi * phase + 2.094)
        arr[hy0:hy1, left:right, 2] = 128 + 127 * np.sin(
            2 * np.pi * phase + 4.189)

    elif design == "sharp-edges":
        qx = (left + right) // 2
        qy = (top + bottom) // 2
        arr[top:qy, left:qx] = (245, 245, 245)
        arr[top:qy, qx:right] = (15, 15, 15)
        arr[qy:bottom, left:qx] = (15, 15, 15)
        arr[qy:bottom, qx:right] = (245, 245, 245)
        for i in range(6):
            pad = int(min(qx - left, qy - top) * (0.06 + i * 0.07))
            if pad <= 0:
                continue
            color = (200, 30, 30) if i % 2 == 0 else (15, 15, 15)
            arr[top + pad:qy - pad, left + pad:qx - pad] = color
        cx = (qx + right) / 2.0
        cy = (qy + bottom) / 2.0
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        for i, radius in enumerate((0.42, 0.32, 0.22, 0.12)):
            mask = rr <= radius * min(right - qx, bottom - qy)
            arr[mask] = (30, 120, 220) if i % 2 == 0 else (245, 245, 245)
        cell = max(3, int(min(width, height) * 0.02))
        stripes = (((xx + yy) // cell) % 2 == 0)
        arr[stripes & (xx >= qx) & (yy < qy)] = (230, 180, 30)
        cell2 = max(4, int(min(width, height) * 0.04))
        chk = (((xx - left) // cell2 + (yy - qy) // cell2) % 2 == 0)
        arr[chk & (xx < qx) & (yy >= qy)] = (240, 240, 240)

    elif design == "text-lines":
        arr[top:bottom, left:right] = (250, 250, 248)
        rng = np.random.default_rng(4242 + variant)
        line_h = max(4, int((bottom - top) / 36))
        gap = max(1, line_h // 2)
        step = line_h + gap
        y = top + 4
        row = 0
        while y + line_h <= bottom - 2:
            x = left + 4
            if row % 9 == 0:
                width_px = min(right - left - 8, int((right - left) * 0.45))
                arr[y:y + line_h, x:x + width_px] = (25, 25, 25)
            else:
                while x < right - 8:
                    word = int(rng.integers(18, 90))
                    word = min(word, right - 8 - x)
                    if word > 6:
                        arr[y:y + line_h, x:x + word] = (35, 35, 35)
                    x += word + max(5, word // 3)
            y += step
            row += 1

    elif design == "line-art":
        arr[top:bottom, left:right] = (252, 252, 250)
        stroke = max(1, int(min(width, height) * 0.004))
        for i in range(7):
            pad = int(min(right - left, bottom - top) * (0.03 + i * 0.065))
            xa, xb = left + pad, right - pad
            ya, yb = top + pad, bottom - pad
            if xa >= xb or ya >= yb:
                break
            arr[ya:ya + stroke, xa:xb] = (15, 15, 15)
            arr[yb - stroke:yb, xa:xb] = (15, 15, 15)
            arr[ya:yb, xa:xa + stroke] = (15, 15, 15)
            arr[ya:yb, xb - stroke:xb] = (15, 15, 15)
        period = max(6, int(min(width, height) * 0.035))
        hatch = (((xx + yy) % period) < stroke)
        mask = hatch & (xx < left + (right - left) * 0.42) & (
            yy > top + (bottom - top) * 0.62)
        arr[mask] = (15, 15, 15)
        mid_y = top + (bottom - top) * 0.42
        amp = (bottom - top) * 0.10
        phase = (xx - left) / max(1, right - left) * 6.0 * np.pi
        curve = np.abs(yy - (mid_y + amp * np.sin(phase))) < stroke
        mask = curve & (xx >= left) & (xx < right) & (yy >= top) & (yy < bottom)
        arr[mask] = (15, 15, 15)
        cx = left + (right - left) * 0.72
        cy = top + (bottom - top) * 0.30
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        for radius_frac in (0.16, 0.11, 0.06):
            radius = min(right - left, bottom - top) * radius_frac
            arr[(np.abs(rr - radius) < stroke) & (xx < right)
                & (yy < bottom)] = (15, 15, 15)

    elif design == "checkerboard":
        cell_sizes = (2, 4, 8, 16, 32, 64)
        cols, rows = 3, 2
        bw = (right - left) // cols
        bh = (bottom - top) // rows
        for idx, cell in enumerate(cell_sizes):
            r, col = divmod(idx, cols)
            xa = left + col * bw
            xb = min(right, xa + bw)
            ya = top + r * bh
            yb = min(bottom, ya + bh)
            sub_x = (xx[ya:yb, xa:xb] - xa) // cell
            sub_y = (yy[ya:yb, xa:xb] - ya) // cell
            chk = ((sub_x + sub_y) % 2 == 0)
            arr[ya:yb, xa:xb] = np.where(chk[..., None], 15.0, 242.0)
        for col in range(1, cols):
            xa = left + col * bw
            arr[top:bottom, xa:xa + 2] = (200, 30, 30)
        for r in range(1, rows):
            ya = top + r * bh
            arr[ya:ya + 2, left:right] = (200, 30, 30)

    elif design == "siemens-star":
        arr[top:bottom, left:right] = (240, 240, 236)
        cx = (left + right) / 2.0
        cy = (top + bottom) / 2.0
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        radius = min(right - left, bottom - top) * 0.46
        spokes = 96
        angle = np.arctan2(yy - cy, xx - cx)
        star = np.sin(angle * spokes) >= 0
        mask = (rr <= radius) & (rr >= radius * 0.03)
        arr[mask] = np.where(star[mask][..., None], 15.0, 244.0)
        ring = np.abs(rr - radius) < max(2, radius * 0.01)
        arr[ring] = (200, 30, 30)
        patch = int(min(right - left, bottom - top) * 0.14)
        corners = (
            (left + 6, top + 6, 3),
            (right - 6 - patch, top + 6, 5),
            (left + 6, bottom - 6 - patch, 7),
            (right - 6 - patch, bottom - 6 - patch, 11),
        )
        for xa, ya, period in corners:
            xb = xa + patch
            yb = ya + patch
            if xa < left or ya < top or xb > right or yb > bottom:
                continue
            pat = (((xx[ya:yb, xa:xb] + yy[ya:yb, xa:xb]) // period) % 2 == 0)
            arr[ya:yb, xa:xb] = np.where(pat[..., None], 20.0, 240.0)

    elif design == "halftone-dots":
        h = bottom - top
        w = right - left
        cell = max(4, int(min(width, height) * 0.02))
        xs = np.linspace(0.0, 1.0, w)[None, :]
        ys = np.linspace(0.0, 1.0, h)[:, None]
        coverage = 0.15 + 0.7 * (1.0 - xs) * (0.7 + 0.3 * ys)
        gx = (xx[top:bottom, left:right] - left) // cell
        gy = (yy[top:bottom, left:right] - top) // cell
        cx_cell = left + (gx + 0.5) * cell
        cy_cell = top + (gy + 0.5) * cell
        dist = np.sqrt((xx[top:bottom, left:right] - cx_cell) ** 2
                       + (yy[top:bottom, left:right] - cy_cell) ** 2)
        dots = dist <= coverage * cell * 0.62
        arr[top:bottom, left:right] = np.where(dots[..., None], 15.0, 250.0)
        strip0 = bottom - max(6, int(h * 0.08))
        arr[strip0:bottom, left:right, 0] = 200
        arr[strip0:bottom, left:right, 1] = 40
        arr[strip0:bottom, left:right, 2] = 40

    elif design == "resolution-wedges":
        arr[top:bottom, left:right] = (244, 244, 240)
        periods = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 96)
        band_h = max(1, (bottom - top) // len(periods))
        for bi, period in enumerate(periods):
            ya = top + bi * band_h
            yb = min(bottom, ya + band_h)
            if bi % 2 == 0:
                pat = (((xx[ya:yb, left:right] - left) // max(1, period // 2)) % 2 == 0)
            else:
                pat = (((yy[ya:yb, left:right] - top) // max(1, period // 2)) % 2 == 0)
            arr[ya:yb, left:right] = np.where(pat[..., None], 15.0, 244.0)
            arr[ya:yb, left:left + 3] = (200, 30, 30)

    elif design == "noise-fine":
        rng = np.random.default_rng(7001 + variant)
        noise = rng.integers(
            0, 256, size=(bottom - top, right - left), dtype=np.uint16
        ).astype(np.float64)
        arr[top:bottom, left:right, 0] = noise
        arr[top:bottom, left:right, 1] = noise
        arr[top:bottom, left:right, 2] = noise
        patch = max(6, int(min(width, height) * 0.10))
        for (xa, ya), color in (
                ((left + 4, top + 4), (230, 30, 30)),
                ((right - 4 - patch, top + 4), (30, 120, 230)),
                ((left + 4, bottom - 4 - patch), (240, 240, 240)),
                ((right - 4 - patch, bottom - 4 - patch), (20, 20, 20))):
            arr[ya:ya + patch, xa:xa + patch] = color

    elif design == "noise-color":
        rng = np.random.default_rng(8001 + variant)
        noise = rng.integers(
            0, 256, size=(bottom - top, right - left, 3), dtype=np.uint16
        ).astype(np.float64)
        arr[top:bottom, left:right] = noise
        band_h = max(6, int((bottom - top) * 0.10))
        xs = np.linspace(0.0, 1.0, max(1, right - left))[None, :]
        arr[top:top + band_h, left:right, 0] = 255 * xs
        arr[top:top + band_h, left:right, 1] = 128
        arr[top:top + band_h, left:right, 2] = 255 * (1 - xs)

    elif design == "compression-texture":
        rng = np.random.default_rng(5101 + variant)
        h = bottom - top
        w = right - left
        coarse = rng.integers(
            0, 256, size=(max(1, h // 8), max(1, w // 8), 3), dtype=np.uint8)
        coarse_img = Image.fromarray(coarse, mode="RGB").resize(
            (w, h), Image.Resampling.NEAREST)
        base = np.asarray(coarse_img, dtype=np.float64)
        fine = rng.integers(-24, 25, size=(h, w, 3), dtype=np.int16)
        arr[top:bottom, left:right] = np.clip(base + fine, 0, 255)
        period = max(8, int(min(width, height) * 0.06))
        band = ((xx + yy) // period) % 4
        inside = (xx >= left) & (xx < right) & (yy >= top) & (yy < bottom)
        arr[inside & (band == 0)] = (210, 40, 40)
        arr[inside & (band == 1)] = (30, 90, 200)

    elif design == "photo-like":
        rng = np.random.default_rng(6101 + variant)
        h = bottom - top
        w = right - left
        small = rng.integers(
            0, 256, size=(max(2, h // 24), max(2, w // 24), 3), dtype=np.uint8)
        soft = Image.fromarray(small, mode="RGB").resize(
            (w, h), Image.Resampling.BICUBIC)
        arr[top:bottom, left:right] = np.asarray(soft, dtype=np.float64)
        ys = np.linspace(0.0, 1.0, h)[:, None]
        arr[top:bottom, left:right, 0] = (
            arr[top:bottom, left:right, 0] * 0.55
            + (90 + 120 * (1 - ys)) * 0.45)
        arr[top:bottom, left:right, 1] = (
            arr[top:bottom, left:right, 1] * 0.55
            + (120 + 60 * (1 - ys)) * 0.45)
        arr[top:bottom, left:right, 2] = (
            arr[top:bottom, left:right, 2] * 0.55
            + (170 - 60 * ys) * 0.45)
        cx = left + w * 0.74
        cy = top + h * 0.28
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        rad = min(w, h) * 0.12
        glow = np.clip(1.0 - rr / rad, 0.0, 1.0)[top:bottom, left:right]
        arr[top:bottom, left:right, 0] += glow * 120
        arr[top:bottom, left:right, 1] += glow * 90
        arr[top:bottom, left:right, 2] += glow * 40

    elif design == "photo-texture":
        rng = np.random.default_rng(6201 + variant)
        h = bottom - top
        w = right - left
        base = rng.integers(
            0, 256, size=(max(2, h // 16), max(2, w // 16), 3), dtype=np.uint8)
        mid = Image.fromarray(base, mode="RGB").resize(
            (w, h), Image.Resampling.BILINEAR)
        arr[top:bottom, left:right] = np.asarray(mid, dtype=np.float64)
        tex = rng.integers(
            -40, 41, size=(max(1, h // 3), max(1, w // 3), 1), dtype=np.int16)
        tex_img = Image.fromarray(
            np.clip(tex + 128, 0, 255).astype(np.uint8)[..., 0], mode="L"
        ).resize((w, h), Image.Resampling.NEAREST)
        delta = np.asarray(tex_img, dtype=np.float64) - 128.0
        arr[top:bottom, left:right] = np.clip(
            arr[top:bottom, left:right] + delta[..., None] * 0.9, 0, 255)
        box = max(8, int(min(w, h) * 0.22))
        arr[top + 8:top + 8 + box, right - 8 - box:right - 8] = (20, 20, 20)
        arr[bottom - 8 - box // 2:bottom - 8,
            left + 8:left + 8 + box] = (220, 40, 40)

    elif design == "calibration-board":
        grid_period = max(16, int(min(width, height) / 16))
        grid = ((xx % grid_period) < 1) | ((yy % grid_period) < 1)
        inner_mask = np.zeros((height, width), dtype=bool)
        inner_mask[top:bottom, left:right] = True
        arr[grid & inner_mask] = (206, 208, 202)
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
        xr0, xr1 = int(width * 0.52), right
        yr0 = top
        periods = [2, 3, 4, 6, 8, 12, 16, 24]
        band_h = max(1, (int(height * 0.40) - yr0) // len(periods))
        for bi, period in enumerate(periods):
            ya = yr0 + bi * band_h
            yb = ya + band_h - 1
            pat = (((xx[ya:yb, xr0:xr1] + variant * 3)
                    // max(1, period // 2)) % 2)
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
        tx0, tx1 = int(width * 0.52), right
        ty0, ty1 = int(height * 0.72), bottom
        tw = max(1, tx1 - tx0)
        th = max(1, ty1 - ty0)
        rng = np.random.default_rng(1234 + variant)
        texture = rng.integers(
            0, 256, size=(max(1, th // 2), max(1, tw // 2)), dtype=np.uint8)
        grain_img = Image.fromarray(texture, mode="L").resize(
            (tw, th), Image.Resampling.NEAREST)
        garr = np.asarray(grain_img, dtype=np.float64)
        arr[ty0:ty1, tx0:tx1, 0] = garr
        arr[ty0:ty1, tx0:tx1, 1] = np.clip(garr * 0.85 + 20, 0, 255)
        arr[ty0:ty1, tx0:tx1, 2] = np.clip(255 - garr * 0.7, 0, 255)

    else:  # pragma: no cover - design table and branches are kept in sync
        raise ValueError(f"unknown chart design: {design}")

    # 5) 絵柄ごとの微細ノイズ（``grain`` 係数で一様にスケール）
    rng2 = np.random.default_rng(9000 + variant)
    coarse = rng2.integers(-4, 5, size=(height, width, 3), dtype=np.int16)
    channel_shift = rng2.integers(-3, 4, size=(height, width, 1), dtype=np.int16)
    amplitude = float(_CHART_DESIGN_GRAIN[variant]) * float(grain)
    # 注意: 加算後に uint8 へ切り捨てるため、整数値ベースの絵柄では正の微小
    # デルタが 0、負が -1 に量子化され、振幅差（0.10/0.12/0.20 など）が画素差と
    # してはほぼ現れない。これは生成バイト列とデコード実測を基準にした現行材料の
    # 既知の制限であり、丸めへ変更すると全ファイルの SHA256・サイズ・実測が
    # 変わる（変更する場合は材料の再生成と再計測を一括で行う）。
    arr = arr + amplitude * (coarse * 0.6 + channel_shift)

    # 6) 共通の較正枠（暗い縁・目盛り・四隅の位置合わせバー）
    margin = max(4, int(min(width, height) * 0.015))
    arr[:margin, :, :] = 24
    arr[-margin:, :, :] = 24
    arr[:, :margin, :] = 24
    arr[:, -margin:, :] = 24
    tick = max(3, int(min(width, height) * 0.012))
    arr[margin:margin + tick, margin:margin + 2] = (200, 200, 200)
    arr[margin:margin + tick, width - margin - 2:width - margin] = (200, 200, 200)
    bar = max(4, margin * 2)
    arr[margin:margin + bar, margin:margin + bar * 3] = (230, 30, 30)
    arr[margin:margin + bar, width - margin - bar * 3:width - margin] = (30, 120, 230)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

def _save_chart(image: Any, path: Path, spec: CalibrationChartSpec) -> None:
    params = _SAVE_PARAMS.get(spec.compression)
    if params is None or params.get("format") != spec.format:
        raise ValueError("compression is not supported for the format")
    image.save(path, **params)


def _chart_grain_for_design(variant: int) -> float:
    if not _is_int(variant) or variant < 0 or variant >= len(_CHART_DESIGN_GRAIN):
        raise ValueError("no chart grain is defined for the design")
    return _CHART_DESIGN_GRAIN[variant]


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
    if _is_int(spec.variant) and 0 <= spec.variant < len(_CHART_DESIGNS):
        design = _CHART_DESIGNS[spec.variant]
    else:
        design = f"design{spec.variant}"
    return (f"chart-{index:02d}-{design}-{spec.width}x{spec.height}-"
            f"{spec.format.lower()}-{comp_tag}{ext}")


def _generated_plan(
    specs: Sequence[CalibrationChartSpec],
) -> tuple[tuple[str, str, int, int, str, int], ...]:
    return tuple(
        (_manifest_file_name(spec, index), spec.format, spec.width,
         spec.height, spec.compression, spec.variant)
        for index, spec in enumerate(specs, start=1))


def _expected_generated_plan() -> tuple[tuple[str, str, int, int, str, int], ...]:
    return _generated_plan(default_chart_specs())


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

    def __post_init__(self) -> None:
        if self.provenance not in CALIBRATION_MATERIAL_PROVENANCES:
            raise ValueError("unknown calibration material provenance")
        expected_source = material_source_for_provenance(self.provenance)
        if self.material_source != expected_source:
            raise ValueError("material_source does not match provenance")
        manifest = self.manifest
        if isinstance(manifest, Mapping):
            declared_provenance = manifest.get("material_provenance")
            if (declared_provenance is not None
                    and declared_provenance != self.provenance):
                raise ValueError("manifest provenance does not match the material")
            declared_source = manifest.get("material_source")
            if (declared_source is not None
                    and declared_source != self.material_source):
                raise ValueError("manifest material_source does not match the material")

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


def material_manifest_problems(
    manifest: Any,
    *,
    expected_specs: Sequence[CalibrationChartSpec] | None = None,
) -> list[str]:
    """材料マニフェストの構造・意味検証（ファイル実体は見ない）。空なら有効。

    ``generated_test_charts`` はファイル名・形式・寸法・圧縮・variant が
    ``expected_specs``（省略時は既定構成 18 絵柄×1 ファイル=18 ファイル）と
    完全一致することを要求する。``extracted_real`` は構成を固定しないが、
    明示的に ``expected_specs`` を渡した場合は同じ照合を行う。
    """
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
    if len(files) > MAX_MATERIAL_FILES:
        problems.append(f"files must not contain more than {MAX_MATERIAL_FILES} entries")
        return problems
    seen_names: set[str] = set()
    seen_folded: set[str] = set()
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
        name_problem = _safe_file_name_problem(name, f"{label}.name")
        if name_problem is not None:
            problems.append(name_problem)
        elif isinstance(name, str):
            folded = name.casefold()
            if name in seen_names or folded in seen_folded:
                problems.append(f"{label}.name is duplicated")
            else:
                seen_names.add(name)
                seen_folded.add(folded)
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
        elif size > MAX_MATERIAL_FILE_BYTES:
            problems.append(
                f"{label}.bytes exceeds {MAX_MATERIAL_FILE_BYTES} bytes")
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
    if len(valid_files) == len(files):
        total = sum(int(entry["bytes"]) for entry in valid_files)
        if total > MAX_MATERIAL_TOTAL_BYTES:
            problems.append(
                f"total file bytes exceed {MAX_MATERIAL_TOTAL_BYTES}")
    composition = manifest.get("composition")
    if not isinstance(composition, Mapping):
        problems.append("composition must be an object")
    elif len(valid_files) == len(files):
        expected = _composition_for_files(valid_files)
        if dict(composition) != expected:
            problems.append("composition does not match files")
    if len(valid_files) == len(files) and not problems:
        problems.extend(_generated_composition_problems(manifest, expected_specs))
    return problems


def _generated_composition_problems(
    manifest: Mapping[str, Any],
    expected_specs: Sequence[CalibrationChartSpec] | None,
) -> list[str]:
    """generated_test_charts の構成を既定または呼び出し側の期待仕様へ固定する。

    ``generated_test_charts`` はファイル名も含めて期待仕様と完全一致させる。
    ``extracted_real`` は ``expected_specs`` 省略時は対象外（解像度・形式は柔軟）。
    ``expected_specs`` を渡した場合は順序どおりの形式・寸法・圧縮・variant を
    要求し、ファイル名は固定しない。
    """
    if manifest.get("material_provenance") != "generated_test_charts" and expected_specs is None:
        return []
    specs = default_chart_specs() if expected_specs is None else tuple(expected_specs)
    if not specs or any(not isinstance(spec, CalibrationChartSpec) for spec in specs):
        return ["expected_specs must contain CalibrationChartSpec items"]
    if manifest.get("material_provenance") == "generated_test_charts":
        # 生成チャートは既知の絵柄 index だけを許可する。extracted_real の
        # variant は呼び出し側の出所識別子なので上限を課さない。
        for index, spec in enumerate(specs):
            if not (0 <= spec.variant < len(_CHART_DESIGNS)):
                return [
                    f"expected_specs[{index}].variant is not a known chart design"]
    plan = _generated_plan(specs)
    files = manifest.get("files")
    if not isinstance(files, Sequence) or isinstance(files, (str, bytes)):
        return ["files must be a non-empty list"]
    if len(files) != len(plan):
        return [
            f"generated material must contain {len(plan)} files, got {len(files)}"
        ]
    generated = manifest.get("material_provenance") == "generated_test_charts"
    problems: list[str] = []
    for index, (entry, expected) in enumerate(zip(files, plan)):
        if not isinstance(entry, Mapping):
            problems.append(f"files[{index}] is not an object")
            continue
        expected_name, fmt, width, height, compression, variant = expected
        spec_fields = (
            entry.get("format"), entry.get("width"), entry.get("height"),
            entry.get("compression"), entry.get("variant"),
        )
        name_mismatch = generated and entry.get("name") != expected_name
        if spec_fields != (fmt, width, height, compression, variant) or name_mismatch:
            problems.append(
                f"files[{index}] does not match the expected generated chart spec")
    return problems


def _jpeg_frame_segment(prefix: bytes) -> tuple[int, int] | None:
    """SOI からマーカーを走査し、最初の SOF セグメントの (marker, offset) を返す。"""
    if prefix[:2] != b"\xff\xd8":
        return None
    pos = 2
    length = len(prefix)
    while pos + 3 < length:
        if prefix[pos] != 0xFF:
            return None
        # マーカー前には任意個の 0xFF fill byte が許される（FF FF C2 等）。
        while pos + 1 < length and prefix[pos + 1] == 0xFF:
            pos += 1
        if pos + 1 >= length or pos + 3 >= length:
            return None
        marker = prefix[pos + 1]
        if marker == 0xD9:  # EOI
            return None
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:
            pos += 2
            continue
        if marker == 0xDA:  # SOS: entropy-coded data follows
            return None
        seg_len = (prefix[pos + 2] << 8) | prefix[pos + 3]
        if seg_len < 2:
            return None
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                      0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            return marker, pos
        pos += 2 + seg_len
    return None


def _webp_first_chunk_tag(prefix: bytes) -> bytes | None:
    """RIFF/WEBP の先頭チャンク FourCC（VP8 / VP8L 等）を返す。"""
    if len(prefix) < 16 or prefix[:4] != b"RIFF" or prefix[8:12] != b"WEBP":
        return None
    return prefix[12:16]


def _encoding_marker_problems(
    format_name: str,
    compression: str,
    prefix: bytes,
) -> list[str]:
    """生成材料の符号化マーカー（progressive/4:4:4, VP8L/VP8）を確認する。

    JPEG はセグメント列を走査して SOF マーカーを判定し、WebP は先頭チャンクの
    FourCC を判定する（部分一致による誤判定を避ける）。
    """
    problems: list[str] = []
    if format_name == "JPEG":
        frame = _jpeg_frame_segment(prefix)
        if frame is None:
            problems.append("JPEG frame header is missing")
        else:
            marker, idx = frame
            if marker != 0xC2:
                problems.append("JPEG progressive frame marker is missing")
            if idx + 10 >= len(prefix):
                problems.append("JPEG frame header is truncated")
            else:
                nf = prefix[idx + 9]
                if nf != 3:
                    problems.append("JPEG frame component count is not 3")
                else:
                    for component in range(nf):
                        offset = idx + 10 + component * 3
                        if offset + 1 >= len(prefix):
                            problems.append("JPEG frame header is truncated")
                            break
                        if prefix[offset + 1] != 0x11:
                            problems.append("JPEG sampling is not 4:4:4")
                            break
    elif format_name == "WEBP":
        tag = _webp_first_chunk_tag(prefix)
        if tag is None:
            problems.append("WebP header is invalid")
        elif compression == "webp_lossless":
            if tag != b"VP8L":
                problems.append("WebP lossless (VP8L) chunk is missing")
        else:
            if tag != b"VP8 ":
                problems.append("WebP lossy (VP8) chunk is missing")
    return problems


def verify_material_files(
    manifest: Any,
    base_dir: str | os.PathLike[str],
    *,
    verify_image_headers: bool = True,
    expected_specs: Sequence[CalibrationChartSpec] | None = None,
) -> list[str]:
    """マニフェストと実ファイル（サイズ・SHA256・形式・寸法・デコード）を照合する。

    画像は実際に ``image.load()`` でデコードするため、大寸法画像では RGB 画素
    分のメモリを一時的に要する（1 辺 8192 で RGB 約 201MB、RGBA/CMYK 約 268MB、
    1 ファイルずつ順次）。

    ``generated_test_charts`` では、``verify_image_headers`` の値に関係なく、
    バイト列から符号化マーカー（JPEG はセグメント走査で progressive SOF2 と
    4:4:4 サンプリング、WebP は先頭チャンク FourCC の VP8L/VP8）を検査する
    （ヘッダ検証を省略しても符号化の取り違えは検出する）。
    """
    problems = material_manifest_problems(manifest, expected_specs=expected_specs)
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
        prefix = bytearray()
        try:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                while True:
                    chunk = handle.read(1 << 20)
                    if not chunk:
                        break
                    digest.update(chunk)
                    if len(prefix) < (1 << 20):
                        prefix.extend(chunk[: (1 << 20) - len(prefix)])
        except OSError as exc:
            result.append(f"{name}: could not be read ({type(exc).__name__})")
            continue
        if digest.hexdigest() != entry["sha256"]:
            result.append(f"{name}: sha256 mismatch")
            continue
        if manifest.get("material_provenance") == "generated_test_charts":
            marker_problems = _encoding_marker_problems(
                str(entry["format"]), str(entry["compression"]), bytes(prefix))
            if marker_problems:
                result.extend(f"{name}: {problem}" for problem in marker_problems)
                continue
        if verify_image_headers:
            try:
                Image = importlib.import_module("PIL.Image")
                with Image.open(path) as image:
                    actual_format = image.format
                    actual_size = image.size
                    if actual_format == entry["format"] and actual_size == (
                            int(entry["width"]), int(entry["height"])):
                        # ヘッダだけでは切り詰め画像が通るため実際にデコードする。
                        image.load()
            except Exception as exc:  # noqa: BLE001 - 破損画像は問題として返す
                result.append(f"{name}: image is unreadable ({type(exc).__name__})")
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
    出力先は既存ディレクトリへの追記で、旧ファイルの削除は行わない（利用者の
    既存ファイルを消さないため）。symlink の出力先・チャート・マニフェストは
    拒否し、マニフェストは一時ファイルから置換、返却前にマニフェストと全画像を
    再検証する。画像ファイル群は個別に in-place 書き込みするため集合としての
    原子性はなく、再生成中のクラッシュで旧材料が混在し得る（集合の入れ替えは
    新しいディレクトリへ生成してから行う）。絵柄ごとに 1 回だけ描画し、保持する
    描画画像は直前の 1 枚だけ（同じ解像度・variant ごとに 1 回だけ再利用）。
    variant は絵柄 index 0..17 に限り、書き込み前に全 spec を検証する（未知の
    variant では 1 ファイルも書かずに ValueError）。1 枚の描画作業配列は最大
    8192x8192 で数 GB を要するため、大きなカスタム仕様は大容量環境専用。
    """
    version_value = _validate_version(version)
    name_problem = _safe_file_name_problem(manifest_name, "manifest_name")
    if name_problem is not None:
        raise ValueError(name_problem)
    if specs is None:
        spec_list = list(default_chart_specs())
    else:
        spec_list = list(specs)
    if not spec_list:
        raise ValueError("specs must not be empty")
    for spec in spec_list:
        if not isinstance(spec, CalibrationChartSpec):
            raise TypeError("specs must contain CalibrationChartSpec items")
        if not _is_int(spec.variant) or not (0 <= spec.variant < len(_CHART_DESIGNS)):
            raise ValueError("variant must be a known chart design index")
    chart_names = [
        _manifest_file_name(spec, index)
        for index, spec in enumerate(spec_list, start=1)
    ]
    folded_names = [name.casefold() for name in chart_names]
    if len(set(folded_names)) != len(folded_names):
        raise ValueError("duplicate chart file name")
    if manifest_name.casefold() in folded_names:
        raise ValueError("manifest_name collides with a generated chart file name")
    root = Path(output_dir)
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ValueError("output_dir must be a directory or a non-symlink path")
    root.mkdir(parents=True, exist_ok=True)

    rendered_key: tuple[int, int, int, float] | None = None
    rendered_image: Any = None
    entries: list[dict[str, Any]] = []
    paths: list[Path] = []
    for index, spec in enumerate(spec_list, start=1):
        grain = _chart_grain_for_design(spec.variant)
        key = (spec.width, spec.height, spec.variant, round(grain, 6))
        if rendered_key == key and rendered_image is not None:
            image = rendered_image
        else:
            image = render_calibration_chart(
                spec.width, spec.height, variant=spec.variant, grain=1.0)
            rendered_key = key
            rendered_image = image
        name = chart_names[index - 1]
        path = root / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"chart path is not a regular file: {name}")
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
    problems = material_manifest_problems(manifest, expected_specs=spec_list)
    if problems:
        raise ValueError("invalid generated manifest: " + "; ".join(problems))
    manifest_path = root / manifest_name
    if manifest_path.is_symlink() or (
            manifest_path.exists() and not manifest_path.is_file()):
        raise ValueError("manifest path is not a regular file")
    # マニフェストは一時ファイル経由で置き換え、途中失敗で半端な内容を残さない。
    manifest_data = _manifest_bytes(manifest)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{manifest_name}.", dir=str(root))
    tmp_manifest = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(manifest_data)
        os.replace(tmp_manifest, manifest_path)
    finally:
        if tmp_manifest.exists():
            tmp_manifest.unlink(missing_ok=True)
    # 返却前にマニフェストと実ファイルを照合し、不整合なら壊れた材料を返さない。
    verify_problems = verify_material_files(manifest, root, expected_specs=spec_list)
    if verify_problems:
        raise ValueError(
            "generated material failed verification: " + "; ".join(verify_problems))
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
    expected_specs: Sequence[CalibrationChartSpec] | None = None,
    verify: bool = True,
) -> tuple[CalibrationMaterial | None, list[str]]:
    """ローカルディレクトリの検証済みマニフェストから材料を読み込む。

    ``generated_test_charts`` は ``expected_specs`` 省略時に既定構成と完全一致を
    要求する（カスタム構成を読む場合は期待仕様を明示する）。``extracted_real`` は
    構成を固定しない。マニフェストは安全なファイル名・サイズ上限を確認して読む。
    """
    root = Path(base_dir)
    name_problem = _safe_file_name_problem(manifest_name, "manifest_name")
    if name_problem is not None:
        return None, [name_problem]
    manifest_path = root / manifest_name
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return None, ["manifest file is missing or not a regular file"]
    try:
        st = os.lstat(manifest_path)
    except OSError as exc:
        return None, [f"manifest could not be read: {type(exc).__name__}"]
    if not stat.S_ISREG(st.st_mode):
        return None, ["manifest file is missing or not a regular file"]
    if st.st_size > MAX_MATERIAL_MANIFEST_BYTES:
        return None, ["manifest is too large"]
    try:
        raw = manifest_path.read_bytes()
    except OSError as exc:
        return None, [f"manifest could not be read: {type(exc).__name__}"]
    manifest, parse_problems = _parse_manifest_bytes(raw)
    if parse_problems:
        return None, parse_problems
    specs = expected_specs
    if (specs is None and isinstance(manifest, Mapping)
            and manifest.get("material_provenance") == "generated_test_charts"):
        specs = default_chart_specs()
    problems = material_manifest_problems(manifest, expected_specs=specs)
    if (expected_version is not None and isinstance(manifest, Mapping)
            and manifest.get("version") != expected_version):
        problems.append("manifest version does not match the expected version")
    if problems:
        return None, problems
    assert isinstance(manifest, Mapping)
    if verify:
        problems = verify_material_files(
            manifest, root, expected_specs=specs)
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


class _DeadlineReader:
    """HTTP レスポンスのヘッダ・本文を残り時間付きで読むファイル風オブジェクト。

    ``recv`` のたびにソケット timeout を残り時間へ絞り、ヘッダ行・chunk-size 行・
    trailer 行・本文のいずれでも全体期限を超えたら ``TimeoutError`` で打ち切る。
    すべての読み込みがこのリーダを通る。
    """

    def __init__(
        self,
        sock: Any,
        deadline: float | None,
        base_timeout: float | None,
        on_close: Callable[[], None],
    ) -> None:
        self.raw_socket = sock
        self._sock = sock
        self._deadline = deadline
        self._base_timeout = base_timeout
        self._on_close = on_close
        self._buffer = bytearray()
        self._closed = False
        self._eof = False

    def _prepare(self) -> None:
        if self._deadline is not None:
            remaining = self._deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("material fetch deadline exceeded")
            timeout = remaining if self._base_timeout is None else min(
                self._base_timeout, remaining)
        else:
            timeout = self._base_timeout
        if timeout is not None:
            try:
                self._sock.settimeout(max(0.001, float(timeout)))
            except OSError:
                pass

    def _recv_into_buffer(self, max_size: int = _CHUNK_BYTES) -> bool:
        if self._eof:
            return False
        self._prepare()
        limit = max(1, min(int(max_size), _CHUNK_BYTES))
        try:
            chunk = self._sock.recv(limit)
        except TimeoutError:
            if self._deadline is not None and time.monotonic() >= self._deadline:
                raise TimeoutError("material fetch deadline exceeded") from None
            raise
        if not chunk:
            self._eof = True
            return False
        self._buffer.extend(chunk)
        return True

    def readline(self, size: int = -1) -> bytes:
        if self._closed:
            raise ValueError("I/O operation on closed reader")
        limit = size if size is not None and size >= 0 else None
        while True:
            idx = self._buffer.find(b"\n")
            if idx >= 0:
                end = idx + 1
                if limit is not None and end > limit:
                    end = limit
                line = bytes(self._buffer[:end])
                del self._buffer[:end]
                return line
            if limit is not None and len(self._buffer) >= limit:
                line = bytes(self._buffer[:limit])
                del self._buffer[:limit]
                return line
            if not self._recv_into_buffer():
                if self._buffer:
                    end = len(self._buffer) if limit is None else min(
                        limit, len(self._buffer))
                    line = bytes(self._buffer[:end])
                    del self._buffer[:end]
                    return line
                return b""

    def read1(self, n: int = -1) -> bytes:
        if self._closed:
            raise ValueError("I/O operation on closed reader")
        limit = _CHUNK_BYTES if n is None or n < 0 else max(0, int(n))
        if limit == 0:
            return b""
        if self._buffer:
            take = min(limit, len(self._buffer))
            data = bytes(self._buffer[:take])
            del self._buffer[:take]
            return data
        if self._eof:
            return b""
        self._prepare()
        try:
            chunk = self._sock.recv(min(limit, _CHUNK_BYTES))
        except TimeoutError:
            if self._deadline is not None and time.monotonic() >= self._deadline:
                raise TimeoutError("material fetch deadline exceeded") from None
            raise
        if not chunk:
            self._eof = True
            return b""
        return chunk if isinstance(chunk, bytes) else bytes(chunk)

    def read(self, n: int | None = -1) -> bytes:
        if n is None or n < 0:
            chunks: list[bytes] = []
            while True:
                chunk = self.read1(_CHUNK_BYTES)
                if not chunk:
                    break
                chunks.append(chunk)
            return b"".join(chunks)
        remaining = int(n)
        chunks = []
        while remaining > 0:
            chunk = self.read1(min(remaining, _CHUNK_BYTES))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer).cast("B")
        data = self.read1(len(view))
        view[: len(data)] = data
        return len(data)

    def readable(self) -> bool:
        return True

    def flush(self) -> None:
        return None

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._buffer.clear()
        callback = self._on_close
        self._on_close = lambda: None
        callback()

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class _DeadlineSocket:
    """接続後のソケットを包み、makefile に期限付きリーダを返すプロキシ。

    ``makefile`` で作ったリーダが閉じるまで実ソケットを閉じない参照カウントを
    持つ（urllib の do_open がレスポンス本文を読む前に接続側ハンドルを閉じるため）。
    """

    def __init__(
        self,
        sock: Any,
        deadline: float | None,
        base_timeout: float | None,
    ) -> None:
        self._sock = sock
        self._deadline = deadline
        self._base_timeout = base_timeout
        self._refs = 0
        self._close_when_free = False
        self._closed = False

    def _set_io_timeout(self) -> None:
        if self._deadline is not None:
            remaining = self._deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("material fetch deadline exceeded")
            timeout = remaining if self._base_timeout is None else min(
                self._base_timeout, remaining)
            self._sock.settimeout(max(0.001, float(timeout)))
        elif self._base_timeout is not None:
            self._sock.settimeout(max(0.001, float(self._base_timeout)))

    def _release(self) -> None:
        if self._refs > 0:
            self._refs -= 1
        if self._refs == 0 and self._close_when_free and not self._closed:
            self._closed = True
            try:
                self._sock.close()
            except OSError:
                pass

    def makefile(self, mode: str = "rb", buffering: Any = None, **kwargs: Any) -> Any:
        if "r" not in mode or "w" in mode:
            raise ValueError("unsupported mode for material reader")
        self._refs += 1
        return _DeadlineReader(
            self._sock, self._deadline, self._base_timeout, self._release)

    def settimeout(self, value: float | None) -> None:
        self._base_timeout = value
        try:
            self._sock.settimeout(value)
        except OSError:
            pass

    def sendall(self, data: Any, *args: Any) -> Any:
        view = memoryview(data).cast("B")
        sent_total = 0
        while sent_total < len(view):
            self._set_io_timeout()
            sent = self._sock.send(view[sent_total:], *args)
            if not sent:
                raise OSError("socket connection broken during send")
            sent_total += sent
        return None

    def send(self, data: Any, *args: Any) -> Any:
        self._set_io_timeout()
        return self._sock.send(data, *args)

    def close(self) -> None:
        if self._closed:
            return
        if self._refs > 0:
            self._close_when_free = True
            return
        self._closed = True
        try:
            self._sock.close()
        except OSError:
            pass

    def __bool__(self) -> bool:
        return True

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sock, name)


def _make_connection_class() -> Any:
    import http.client

    class _DeadlineHTTPSConnection(http.client.HTTPSConnection):
        def __init__(
            self,
            host: str,
            timeout: Any = None,
            deadline: float | None = None,
            **kwargs: Any,
        ) -> None:
            effective = timeout
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("material fetch deadline exceeded")
                remaining = max(0.001, remaining)
                if (not isinstance(effective, (int, float))
                        or isinstance(effective, bool)
                        or float(effective) > remaining):
                    effective = remaining
            if not isinstance(effective, (int, float)) or isinstance(effective, bool):
                effective = DEFAULT_MATERIAL_FETCH_TIMEOUT_S
            super().__init__(host, timeout=float(effective), **kwargs)
            self._material_deadline = deadline
            self._material_base_timeout = float(effective)
            # http.client は __init__ で _create_connection をインスタンス属性
            # （socket.create_connection）へ差し替えるため、期限付き版に戻す。
            self._create_connection = self._deadline_create_connection

        def _remaining_timeout(self) -> float:
            if self._material_deadline is None:
                return self._material_base_timeout
            remaining = self._material_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("material fetch deadline exceeded")
            return max(0.001, min(self._material_base_timeout, remaining))

        def _deadline_create_connection(self, address: Any,
                                        timeout: Any = None,
                                        source_address: Any = None) -> Any:
            """アドレスごとに残り時間で timeout を絞って TCP 接続する。"""
            import socket as _socket

            host, port = address
            last_error: OSError | None = None
            for af, socktype, proto, _canon, sockaddr in _socket.getaddrinfo(
                    host, port, 0, _socket.SOCK_STREAM):
                sock = None
                try:
                    effective = self._remaining_timeout()
                    sock = _socket.socket(af, socktype, proto)
                    sock.settimeout(effective)
                    if source_address:
                        sock.bind(source_address)
                    sock.connect(sockaddr)
                    return sock
                except TimeoutError:
                    if sock is not None:
                        sock.close()
                    raise
                except OSError as exc:
                    last_error = exc
                    if sock is not None:
                        sock.close()
                    continue
            if last_error is not None:
                raise last_error
            raise OSError("getaddrinfo returns an empty list")

        def connect(self) -> None:
            self.timeout = self._remaining_timeout()
            super().connect()
            if self._material_deadline is not None and (
                    self._material_deadline - time.monotonic()) <= 0:
                try:
                    self.sock.close()
                except OSError:
                    pass
                raise TimeoutError("material fetch deadline exceeded")
            self.sock = _DeadlineSocket(
                self.sock, self._material_deadline, self._material_base_timeout)

    return _DeadlineHTTPSConnection


#: URL の quote でそのまま残す文字（RFC 3986 の予約文字・非予約文字・% のみ。
#: string.punctuation は `|<>"\\^`{}`` も残すため使わない。
_URL_SAFE_CHARS = "/:?#[]@!$&'()*+,;=-._~%"


def _strip_proxy_authorization(req: Any) -> None:
    """リクエストから Proxy-authorization ヘッダを大小文字無視で除去する。"""
    for attr in ("headers", "unredirected_hdrs"):
        headers = getattr(req, attr, None)
        if isinstance(headers, dict):
            for key in [k for k in headers if str(k).lower() == "proxy-authorization"]:
                headers.pop(key, None)


def _make_redirect_handler() -> Any:
    import urllib.error
    import urllib.parse
    import urllib.request

    class _Handler(urllib.request.HTTPRedirectHandler):
        def redirect_request(
            self, req: Any, fp: Any, code: int, msg: str,
            headers: Any, newurl: str,
        ) -> Any:
            absolute = urllib.parse.urljoin(
                req.full_url, str(newurl).replace(" ", "%20"))
            parsed = urllib.parse.urlsplit(absolute)
            if parsed.scheme.lower() != "https":
                raise urllib.error.URLError(
                    "redirect to a non-https URL is not allowed")
            new = super().redirect_request(
                req, fp, code, msg, headers, absolute)
            if new is not None:
                _strip_proxy_authorization(new)
            return new

        def http_error_302(self, req: Any, fp: Any, code: int, msg: str,
                           headers: Any) -> Any:
            try:
                newurl = None
                if "location" in headers:
                    newurl = headers["location"]
                elif "uri" in headers:
                    newurl = headers["uri"]
                if not newurl:
                    # Location が無いエラー応答も本文は読まずに閉じる。
                    fp.close()
                    return None
                raw = str(newurl).replace(" ", "%20")
                try:
                    raw = urllib.parse.quote(
                        raw, encoding="iso-8859-1", safe=_URL_SAFE_CHARS)
                except UnicodeEncodeError:
                    # ヘッダが ISO-8859-1 で復号できない非 ASCII を含む場合は
                    # UTF-8 として percent-encode する。
                    raw = urllib.parse.quote(
                        raw, encoding="utf-8", safe=_URL_SAFE_CHARS)
                raw = urllib.parse.urljoin(req.full_url, raw)
                new = self.redirect_request(
                    req, fp, code, msg, headers, raw)
                if new is None:
                    return None
                visited = getattr(req, "redirect_dict", None)
                if visited is None:
                    visited = {}
                    req.redirect_dict = visited
                key = new.full_url
                if (visited.get(key, 0) >= self.max_repeats
                        or len(visited) >= self.max_redirections):
                    raise urllib.error.HTTPError(
                        req.full_url, code, self.inf_msg + msg, headers, fp)
                visited[key] = visited.get(key, 0) + 1
                new.redirect_dict = visited
                deadline = getattr(req, "deadline", None)
                timeout = getattr(req, "timeout", None)
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise urllib.error.URLError(
                            "material fetch deadline exceeded")
                    remaining = max(0.001, remaining)
                    if (not isinstance(timeout, (int, float))
                            or isinstance(timeout, bool)
                            or float(timeout) > remaining):
                        timeout = remaining
                    new.deadline = deadline
                new.timeout = timeout
                # リダイレクト応答本文は読まずに閉じる（巨大本文での OOM と
                # 低速 drip での期限超過を防ぐ）。
                fp.close()
                return self.parent.open(new, timeout=timeout)
            except Exception:
                try:
                    fp.close()
                except Exception:  # noqa: BLE001, S110 - close errors are ignored
                    pass
                raise

    _Handler.http_error_301 = _Handler.http_error_302
    _Handler.http_error_303 = _Handler.http_error_302
    _Handler.http_error_307 = _Handler.http_error_302
    _Handler.http_error_308 = _Handler.http_error_302
    return _Handler()


def _make_https_handler() -> Any:
    import urllib.request

    connection_class = _make_connection_class()

    class _Handler(urllib.request.HTTPSHandler):
        def https_open(self, req: Any) -> Any:
            context = getattr(self, "_context", None)
            return self.do_open(
                connection_class, req, context=context,
                deadline=getattr(req, "deadline", None))

    return _Handler()


def _unpack_proxy(parsed_proxy: Any) -> tuple[Any, Any, Any, Any]:
    values = tuple(parsed_proxy)  # type: ignore[arg-type]
    return values[0], values[1], values[2], values[3]


def _make_proxy_handler() -> Any:
    """環境変数プロキシだけを使う ProxyHandler（OS のシステム設定は見ない）。"""
    import base64
    import urllib.parse
    import urllib.request

    bypass = getattr(urllib.request, "proxy_bypass_environment", None)
    parse_proxy = getattr(urllib.request, "_parse_proxy", None)

    class _EnvOnlyProxyHandler(urllib.request.ProxyHandler):
        def proxy_open(self, req: Any, proxy: Any, type: str) -> Any:
            # stdlib の proxy_open と同等だが、NO_PROXY 判定は環境変数だけを
            # 参照し、OS のバイパス一覧（Windows レジストリ等）は見ない。
            orig_type = req.type
            if callable(parse_proxy):
                proxy_type, user, password, hostport = _unpack_proxy(
                    parse_proxy(proxy))
            else:
                proxy_type, user, password, hostport = None, None, None, proxy
            if proxy_type is None:
                proxy_type = orig_type
            host = getattr(req, "host", None)
            proxies = getattr(self, "proxies", {})
            if host and callable(bypass) and bypass(host, proxies):
                # プロキシ資格情報をオリジンへ送らない。
                _strip_proxy_authorization(req)
                return None
            if user and password:
                user_pass = (
                    urllib.parse.unquote(user) + ":"
                    + urllib.parse.unquote(password))
                creds = base64.b64encode(
                    user_pass.encode()).decode("ascii")
                req.add_header("Proxy-authorization", "Basic " + creds)
            hostport = urllib.parse.unquote(str(hostport))
            req.set_proxy(hostport, proxy_type)
            if orig_type == proxy_type or orig_type == "https":
                return None
            return self.parent.open(req, timeout=req.timeout)

    return _EnvOnlyProxyHandler(urllib.request.getproxies_environment())


def _make_opener() -> Any:
    import urllib.request

    return urllib.request.build_opener(
        _make_proxy_handler(),
        _make_redirect_handler(),
        _make_https_handler(),
        _make_https_only_blocker())


def _make_https_only_blocker() -> Any:
    import urllib.error
    import urllib.request

    class _Blocker(urllib.request.BaseHandler):
        # https 以外のスキーム（http/ftp/file/data）を遮断する多層防御。
        # handler_order 100 は既定の FileHandler/DataHandler/FTPHandler（500）より
        # 先に呼ばれるため、file:/data: もここで拒否される。
        handler_order = 100

        def _blocked(self, req: Any) -> Any:
            raise urllib.error.URLError("only https URLs are allowed")

        http_open = _blocked
        ftp_open = _blocked
        file_open = _blocked
        data_open = _blocked

    return _Blocker()


def _open_url(
    url: str,
    timeout_s: float,
    deadline: float | None = None,
) -> Any:
    """https 限定の opener で URL を開く（リダイレクトも https のみ許可）。

    opener はリクエストごとに構築する（環境変数プロキシの変更を次のリクエストから
    反映し、プロセス全体のキャッシュを持たない）。``deadline`` をリクエストへ載せ、
    open・リダイレクト・ヘッダ段階でも残り時間を timeout へ反映する。
    返却されたレスポンスの ``fp`` は ``_DeadlineReader`` で、本文・chunk-size・
    trailer の読み込み中も期限を強制する。
    """
    import urllib.request

    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError("material fetch deadline exceeded")
        remaining = max(0.001, remaining)
        timeout_s = min(timeout_s, remaining)
    request = urllib.request.Request(url)
    request.deadline = deadline  # type: ignore[attr-defined]
    request.timeout = timeout_s
    return _make_opener().open(request, timeout=timeout_s)


def _response_socket(response: Any) -> Any:
    """HTTP 応答の基底ソケットをベストエフォートで取得する。"""
    fp = getattr(response, "fp", None)
    raw_socket = getattr(fp, "raw_socket", None)
    if raw_socket is not None:
        return raw_socket  # type: ignore[no-any-return]
    try:
        return response.fp.raw._sock  # type: ignore[no-any-return]
    except Exception:  # noqa: BLE001 - 実装依存の属性探索
        return None


def _apply_response_timeout(response: Any, timeout_s: float) -> None:
    """読み込みごとの残り時間をソケットのタイムアウトへ反映する。"""
    sock = _response_socket(response)
    if sock is not None:
        try:
            sock.settimeout(max(0.001, timeout_s))
        except Exception:  # noqa: BLE001, S110 - best-effort socket tuning
            pass


def _open_response(
    url: str,
    timeout_s: float,
    deadline: float | None,
) -> Any:
    try:
        return _open_url(url, timeout_s, deadline)
    except ValueError:
        raise
    except Exception as exc:
        if deadline is not None and time.monotonic() >= deadline:
            raise ValueError("material fetch deadline exceeded") from exc
        raise


def _default_fetcher(
    url: str,
    timeout_s: float,
    max_bytes: int,
    deadline: float | None,
) -> bytes:
    """既定 fetcher。リダイレクト・ヘッダ・本文の読み込みで上限と期限を強制する。

    urlopen の timeout はソケットの無通信タイムアウトで、少しずつ届く低速応答
    ではリセットされるため、接続後のソケットを期限付きリーダで包み、ヘッダ行・
    chunk-size 行・trailer 行・本文のどの読み込みでも残り時間をソケット timeout
    へ反映する。接続段階は全体期限で有界ではない（DNS は timeout なし、
    TCP/CONNECT/TLS は無通信 timeout のみで低速 drip では無期限にブロック
    し得る。戻った直後の期限再確認で期限超過後の成功は返さない）。
    リダイレクト応答本文は読まずに閉じる（同時 recv 分の最大 64KiB は保持）。
    上限超過・期限超過は ``ValueError`` で打ち切る。
    """
    chunks: list[bytes] = []
    total = 0
    with _open_response(url, timeout_s, deadline) as response:
        while True:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ValueError("material fetch deadline exceeded")
                _apply_response_timeout(response, min(timeout_s, remaining))
            reader = getattr(response, "read1", None)
            try:
                if callable(reader):
                    raw_chunk = reader(_CHUNK_BYTES)
                else:
                    raw_chunk = response.read(_CHUNK_BYTES)
                if not raw_chunk:
                    chunk = b""
                elif isinstance(raw_chunk, (bytes, bytearray)):
                    chunk = bytes(raw_chunk)
                else:
                    chunk = bytes(raw_chunk)  # type: ignore[arg-type]
            except (TimeoutError, OSError) as exc:
                if deadline is not None and time.monotonic() >= deadline:
                    raise ValueError("material fetch deadline exceeded") from exc
                raise
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("response exceeds the allowed byte limit")
            chunks.append(chunk)
            if deadline is not None and time.monotonic() > deadline:
                raise ValueError("material fetch deadline exceeded")
    return b"".join(chunks)


def _fetch_url_bytes(
    fetcher: Callable[[str], Any] | None,
    url: str,
    timeout_s: float | None,
    max_bytes: int,
    deadline: float | None,
) -> bytes:
    remaining: float | None = None
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError("material fetch deadline exceeded")
    if fetcher is None:
        effective_timeout = (
            DEFAULT_MATERIAL_FETCH_TIMEOUT_S if timeout_s is None else timeout_s)
        if remaining is not None:
            effective_timeout = min(effective_timeout, max(0.001, remaining))
        data = _default_fetcher(url, effective_timeout, max_bytes, deadline)
    else:
        # カスタム fetcher には timeout を渡さない。呼び出し側が自身で期限を
        # 管理する必要がある（モジュール docstring と README に明記）。
        data = fetcher(url)
    if deadline is not None and time.monotonic() > deadline:
        raise ValueError("material fetch deadline exceeded")
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("fetcher did not return bytes")  # noqa: TRY004
    if len(data) > max_bytes:
        raise ValueError("response exceeds the allowed byte limit")
    return bytes(data)


def fetch_calibration_material(
    *,
    manifest_url: str,
    version: str,
    cache_dir: str | os.PathLike[str],
    provenance: str = "generated_test_charts",
    fetcher: Callable[[str], Any] | None = None,
    timeout_s: float | None = None,
    max_fetch_s: float | None = None,
    expected_specs: Sequence[CalibrationChartSpec] | None = None,
) -> CalibrationMaterialFetch:
    """Release 資産 URL から材料を取得・検証し、版ごとにキャッシュする。

    - マニフェストと各画像の SHA256／サイズ／形式／寸法／デコードを検証し、
      失敗した材料は返さない（``status=failed``・``material=None``）。呼び出し側は
      較正を判定不能として保存せず表引き自動値で処理する。
    - ``manifest_url`` は https のみ受け付け、query・fragment を含めない。ファイル名
      はマニフェスト側の安全な ASCII 名だけを結合する。
    - ファイル数（``MAX_MATERIAL_FILES``）・1ファイル（``MAX_MATERIAL_FILE_BYTES``）・
      合計（``MAX_MATERIAL_TOTAL_BYTES``）に上限を置き、宣言超過は取得前に失敗、
      既定 fetcher は本文の読み込み中に上限超過を打ち切り、リダイレクト・ヘッダ・
      chunk-size/trailer 行・本文の読み込み中に期限超過を打ち切る（ヘッダ・
      リダイレクト応答のバイトは本文上限に数えない）。``timeout_s`` 省略時は
      ``DEFAULT_MATERIAL_FETCH_TIMEOUT_S``、全体期限は ``max_fetch_s`` 省略時
      ``DEFAULT_MATERIAL_MAX_FETCH_S`` を使う。接続段階は全体期限で有界ではない
      （DNS は timeout なし、TCP/CONNECT/TLS は無通信 timeout のみで低速 drip では
      無期限にブロックし得る。戻った直後の期限再確認で期限超過後の成功は返さない）。
    - ``fetcher`` は URL を受け取り bytes を返す callable（テスト・差し替え用）。
      省略時のみ urllib で取得する（import 時・通常の import ではネットワークなし）。
      カスタム fetcher には timeout を渡さないため、期限管理は呼び出し側の責務
      （呼び出し後に上限超過・期限超過を検査する）。
    - キャッシュは ``cache_dir/<version>/``。同じ版のキャッシュが有効なら取得を
      行わず ``status=cached`` を返す（版が変わったときだけ再取得）。キャッシュが
      破損している場合は同じ版で再取得せず失敗を返す（復旧は当該ディレクトリを
      削除してから再実行）。
    - ``generated_test_charts`` は ``expected_specs`` 省略時に既定構成と完全一致を
      要求する。``extracted_real`` は構成を固定しない（必要なら ``expected_specs``
      を明示する）。
    - 取得・検証の所要時間を ``elapsed_s`` で返す（較正本体の約2分予算には含めない）。
    """
    started = time.perf_counter()
    started_monotonic = time.monotonic()
    try:
        if not _clean_string(manifest_url) or not manifest_url.startswith("https://"):
            raise ValueError("manifest_url must be an https URL")
        if "?" in manifest_url or "#" in manifest_url:
            raise ValueError("manifest_url must not contain a query or fragment")
        import urllib.parse

        parsed = urllib.parse.urlsplit(manifest_url)
        if parsed.scheme != "https" or not parsed.netloc or not parsed.path:
            raise ValueError("manifest_url must be a valid https URL")
        version_value = _validate_version(version)
        if provenance not in CALIBRATION_MATERIAL_PROVENANCES:
            raise ValueError("unknown calibration material provenance")
        expected_source = material_source_for_provenance(provenance)
        if fetcher is not None and not callable(fetcher):
            raise ValueError("fetcher must be callable or None")
        for name, value in (("timeout_s", timeout_s), ("max_fetch_s", max_fetch_s)):
            if value is not None and (
                not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(float(value)) or float(value) <= 0
            ):
                raise ValueError(f"{name} must be a finite positive number or None")
        if expected_specs is not None:
            if not isinstance(expected_specs, Sequence) or isinstance(
                    expected_specs, (str, bytes)):
                raise ValueError("expected_specs must be a sequence of CalibrationChartSpec")
            if not expected_specs or any(
                    not isinstance(spec, CalibrationChartSpec) for spec in expected_specs):
                raise ValueError("expected_specs must contain CalibrationChartSpec items")
        specs: Sequence[CalibrationChartSpec] | None = expected_specs
        if specs is None and provenance == "generated_test_charts":
            specs = default_chart_specs()
        effective_max_fetch = (
            DEFAULT_MATERIAL_MAX_FETCH_S if max_fetch_s is None else float(max_fetch_s))
        deadline = started_monotonic + effective_max_fetch
        cache_root = Path(cache_dir)
        target_dir = cache_root / version_value
        # キャッシュがあれば版が同じ限り再取得しない。
        if target_dir.exists():
            material, problems = load_calibration_material(
                target_dir, expected_version=version_value,
                expected_specs=specs, verify=True)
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
            manifest_bytes = _fetch_url_bytes(
                fetcher, manifest_url, timeout_s, MAX_MATERIAL_MANIFEST_BYTES,
                deadline)
        except Exception as exc:  # noqa: BLE001 - 取得失敗は判定不能として返す
            detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            return CalibrationMaterialFetch(
                status="failed", material=None,
                elapsed_s=time.perf_counter() - started,
                problems=(f"manifest fetch failed: {detail}",))
        manifest, parse_problems = _parse_manifest_bytes(manifest_bytes)
        if parse_problems:
            return CalibrationMaterialFetch(
                status="failed", material=None,
                elapsed_s=time.perf_counter() - started,
                problems=tuple(parse_problems))
        problems = material_manifest_problems(manifest, expected_specs=specs)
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
                    file_bytes = _fetch_url_bytes(
                        fetcher, file_url, timeout_s, int(entry["bytes"]), deadline)
                except Exception as exc:  # noqa: BLE001
                    detail = (
                        str(exc) if isinstance(exc, ValueError)
                        else type(exc).__name__)
                    return CalibrationMaterialFetch(
                        status="failed", material=None,
                        elapsed_s=time.perf_counter() - started,
                        problems=(f"file fetch failed: {entry['name']} ({detail})",))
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
            file_problems = verify_material_files(
                manifest, tmp_dir, expected_specs=specs)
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
                    target_dir, expected_version=version_value,
                    expected_specs=specs, verify=True)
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
            try:
                os.replace(tmp_dir, target_dir)
            except OSError:
                # 同時取得で既存キャッシュが先に現れた場合は検証して使う。
                if not target_dir.exists():
                    raise
                shutil.rmtree(tmp_dir, ignore_errors=True)
                material, load_problems = load_calibration_material(
                    target_dir, expected_version=version_value,
                    expected_specs=specs, verify=True)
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
            material, load_problems = load_calibration_material(
                target_dir, expected_version=version_value,
                expected_specs=specs, verify=True)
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
