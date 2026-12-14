"""画素バジェットによる入場制御（S2 の暫定導入分）。

公開 API 契約の外にある内部モジュール。前処理を二段に分ける:

1. ヘッダ確認（``probe_image``）: 寸法・形式・mode・EXIF の有無だけを読み、
   デコードしない。ファイルハンドルはすぐ閉じる（FD を保持しない）。
   同一性確認のため、サイズと mtime をヘッダへ記録する。
2. バジェット取得（``MemoryBudget.try_acquire``）: コーディネータが所有し、
   投入順（FIFO）で判定する。取得できてからワーカーがデコード〜正規化を行い、
   完了時に解放する。

設計上の約束:
- 取得判定はコーディネータ側だけで行う（ワーカー側で待たない）。停止時に
  セマフォ待ちの future を取り残さないため。
- 単体で上限を超える画像は「単独実行」として取得させる（後続は解放まで待つ）。
  上限を超える画像があると前進しない、という詰まりを避ける。
- 予約会計（``reserved_bytes``）と役割を分ける: バジェットはデコード〜正規化の
  一時メモリ、予約は準備済みテンソルの滞留。二重計上しない。
- 例外・エラー・停止・取り消しのどの経路でも解放する。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import core as _core

# 推定バイトの換算係数（形式×mode×アスペクト帯で実測して置き換える前提の初期値）。
# 係数は「デコード後の生ピクセル 1 画素あたりのバイト数」に対する倍率。
MODE_BYTES_PER_PIXEL = {
    "1": 1.0,
    "L": 1.0,
    "LA": 2.0,
    "P": 1.0,
    "PA": 2.0,
    "RGB": 3.0,
    "RGBA": 4.0,
    "CMYK": 4.0,
    "YCbCr": 3.0,
    "I": 4.0,
    "I;16": 2.0,
    "I;16B": 2.0,
    "F": 4.0,
}
DEFAULT_BYTES_PER_PIXEL = 4.0
# デコードバッファ・resize 中間・EXIF コピー等の追加倍率（安全率を含む）。
DECODE_OVERHEAD = 2.0
RESIZE_OVERHEAD = 0.6
EXIF_OVERHEAD = 0.25
ALPHA_OVERHEAD = 0.5
SAFETY_FACTOR = 1.25
# 単体超過時の「単独実行」を許すか（許さないと前進しない）。
ALLOW_SINGLE_OVERSIZE = True
# 既定の総量上限（バイト）。タガー属性 / 環境変数で上書きできる。
DEFAULT_BUDGET_BYTES = 1 << 30  # 1 GiB
BUDGET_ENV = "TAGGER_ENGINE_PIXEL_BUDGET_MB"


@dataclass
class ImageHeader:
    """ヘッダ確認の結果（デコードしていない）。"""
    path: Path
    format: str = "unknown"
    mode: str = "unknown"
    width: int = 0
    height: int = 0
    exif_rotation: bool = False
    size: int = 0
    mtime_ns: int = 0
    estimate_bytes: int = 0
    error_kind: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error_kind is None

    def identity_ok(self) -> bool:
        """再 open したファイルがヘッダ確認時と同じか（サイズ・mtime）。"""
        try:
            stat = self.path.stat()
        except OSError:
            return False
        return stat.st_size == self.size and stat.st_mtime_ns == self.mtime_ns


def estimate_decoded_bytes(*, width: int, height: int, mode: str, fmt: str,
                           exif_rotation: bool, alpha: bool) -> int:
    """デコード〜正規化のピーク推定バイト（推定値。実測で係数を置き換える）。"""
    per_pixel = MODE_BYTES_PER_PIXEL.get(mode, DEFAULT_BYTES_PER_PIXEL)
    pixels = max(0, int(width)) * max(0, int(height))
    base = pixels * per_pixel
    total = base * DECODE_OVERHEAD
    total += base * RESIZE_OVERHEAD
    if exif_rotation:
        total += base * EXIF_OVERHEAD
    if alpha:
        total += base * ALPHA_OVERHEAD
    return int(total * SAFETY_FACTOR)


def _is_alpha_mode(mode: str, info: dict | None) -> bool:
    if mode in ("RGBA", "LA", "PA", "La", "RGBa"):
        return True
    return mode == "P" and isinstance(info, dict) and "transparency" in info


def probe_image(path: Path | str) -> ImageHeader:
    """ヘッダだけを読む（デコードしない。ハンドルは即座に閉じる）。

    失敗は ``error_kind="load"`` と文字列の ``error`` で返す（例外オブジェクトや
    traceback を保持しない）。ヘッダ確認の追加コストはここで 1 回 open する分だけで、
    デコードは別 open（同一性はサイズ・mtime で確認する）。
    """
    target = Path(path)
    header = ImageHeader(path=target)
    Image = _core.Image
    if Image is None:  # pragma: no cover - Pillow は必須依存
        header.error_kind = "load"
        header.error = "Pillow is not available"
        return header
    try:
        stat = target.stat()
        header.size = int(stat.st_size)
        header.mtime_ns = int(stat.st_mtime_ns)
    except OSError as exc:
        header.error_kind = "load"
        header.error = f"{type(exc).__name__}: {exc}"
        return header
    # Pillow の DecompressionBombError は Exception 直系で OSError ではない。
    # ヘッダ確認の失敗は 1 件の load エラーとして扱い、全体を落とさない。
    bomb = getattr(Image, "DecompressionBombError", None)
    caught: tuple[type[BaseException], ...] = (OSError, ValueError, SyntaxError)
    if isinstance(bomb, type) and issubclass(bomb, BaseException):
        caught = caught + (bomb,)
    try:
        with Image.open(_core.long_path_str(target)) as opened:
            header.format = str(opened.format or "unknown").upper()
            header.mode = str(opened.mode or "unknown")
            width, height = opened.size
            header.width, header.height = int(width), int(height)
            orientation = None
            try:
                exif = opened.getexif()
                orientation = exif.get(274) if exif is not None else None
            except (AttributeError, OSError, ValueError):
                orientation = None
            header.exif_rotation = orientation in (5, 6, 7, 8)
            alpha = _is_alpha_mode(header.mode, getattr(opened, "info", None))
    except caught as exc:
        header.error_kind = "load"
        header.error = f"{type(exc).__name__}: {exc}"
        return header
    header.estimate_bytes = estimate_decoded_bytes(
        width=header.width, height=header.height, mode=header.mode,
        fmt=header.format, exif_rotation=header.exif_rotation, alpha=alpha)
    return header


class MemoryBudget:
    """コーディネータ所有の画素バジェット（非ブロッキング判定）。"""

    def __init__(self, total_bytes: int | None = None) -> None:
        self.total_bytes = int(total_bytes if total_bytes is not None else resolve_budget_bytes())
        self.reserved_bytes = 0
        self.oversize_active = False
        self.acquired_count = 0
        self.oversize_count = 0
        self.released_count = 0
        self.leaked_bytes = 0  # 解放漏れの検査用（停止・例外経路の門）

    @property
    def enabled(self) -> bool:
        return self.total_bytes > 0

    def try_acquire(self, nbytes: int) -> tuple[bool, bool]:
        """取得を試す。戻り値は ``(取得できたか, 単独超過か)``。"""
        amount = max(0, int(nbytes))
        if not self.enabled:
            self.acquired_count += 1
            self.oversize_count += 1
            self.oversize_active = True
            return True, True
        if amount > self.total_bytes:
            if not ALLOW_SINGLE_OVERSIZE:
                return False, True
            if self.reserved_bytes > 0:
                return False, True
            self.reserved_bytes = self.total_bytes
            self.oversize_active = True
            self.acquired_count += 1
            self.oversize_count += 1
            return True, True
        if self.oversize_active:
            return False, False
        if self.reserved_bytes + amount > self.total_bytes:
            return False, False
        self.reserved_bytes += amount
        self.acquired_count += 1
        return True, False

    def release(self, nbytes: int) -> None:
        amount = max(0, int(nbytes))
        self.reserved_bytes = max(0, self.reserved_bytes - amount)
        self.released_count += 1
        if self.oversize_active and amount >= self.total_bytes:
            self.oversize_active = False

    def as_stats(self) -> dict[str, Any]:
        return {
            "pixel_budget_bytes": self.total_bytes,
            "pixel_budget_reserved_bytes": self.reserved_bytes,
            "pixel_budget_acquired": self.acquired_count,
            "pixel_budget_oversize": self.oversize_count,
            "pixel_budget_released": self.released_count,
            "pixel_budget_leaked_bytes": self.leaked_bytes,
        }


def resolve_budget_bytes(tagger: Any = None) -> int:
    """バジェット総量の決定順（一意化）: タガー属性 → 環境変数 → 既定。

    設定の露出先は「タガー構築時の属性 ``pixel_budget_bytes``」に一本化し、
    環境変数は運用時の一時上書きとしてのみ受ける（実行時引数は増やさない）。
    """
    value = getattr(tagger, "pixel_budget_bytes", None) if tagger is not None else None
    if isinstance(value, (int, float)) and value >= 0:
        return int(value)
    env = os.environ.get(BUDGET_ENV)
    if env:
        try:
            return max(0, int(float(env) * 1024 * 1024))
        except ValueError:
            return DEFAULT_BUDGET_BYTES
    return DEFAULT_BUDGET_BYTES


def budget_capable(tagger: Any) -> bool:
    """二段入口（probe → prepare_probed）を持つタガーか。"""
    return (callable(getattr(tagger, "probe_one", None))
            and callable(getattr(tagger, "prepare_probed", None)))
