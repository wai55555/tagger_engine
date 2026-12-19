"""tagger-engine core: ONNX tagger, inference config, preprocessing, postprocessing.

Qt 非依存。import 時の初期化副作用なし（ライブラリ不足時も import は成功し、
構築時に例外となる）。基底パスは呼び出し側が注入する。
"""
from __future__ import annotations

import csv
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import numpy as np
    import onnxruntime as ort  # type: ignore
    from numpy.typing import NDArray
    from PIL import Image, ImageOps
else:
    # ライブラリごとに分けて拾う（ORTのDLL破損でNumPyまで巻き込まない）。
    try:
        import numpy as np
        from numpy.typing import NDArray
    except (ImportError, OSError):
        np = None  # type: ignore
        NDArray = None  # type: ignore
    try:
        from PIL import Image, ImageOps
    except (ImportError, OSError):
        Image = None  # type: ignore
        ImageOps = None  # type: ignore

from .measure import BATCH_HIST_BUCKETS, SHAPE_HIST_BUCKETS, bump_hist, empty_hist
from .providers import _load_ort, _ort_loaded, make_session, prepare_runtime
from .registry import (
    DEFAULT_CHARACTER_THRESHOLD,
    config_mapping,
    normalize_hidden_onnx_value,
)
from .text_io import long_path_str


def __getattr__(name: str):
    # 旧来のモジュール属性互換（アプリ側シムが _engine_core.ort を参照する）。
    # 属性アクセス時に初めてロードするので、import 自体では ORT を引かない。
    if name == "ort":
        return _load_ort()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class GetString(Protocol):
    def __call__(self, section: str, key: str, **kwargs: Any) -> str: ...


# アプリ側のデバッグログは注入式にする（未注入時は無言）。
_log_fn = None


def set_log_fn(fn) -> None:
    global _log_fn
    _log_fn = fn


def log_dbg(message, *args, **kwargs) -> None:
    if _log_fn is not None:
        _log_fn(message, *args, **kwargs)


_get_string: GetString = lambda section, key, **kwargs: str(key)  # type: ignore[assignment]

# カテゴリ別の最大タグ数が1つも指定されていない場合に適用する出力上限。
DEFAULT_TAG_OUTPUT_CAP = 100

# 透過画像を推論へ渡すときの合成背景（既定は白）。
DEFAULT_ALPHA_BACKGROUND_RGB = (255, 255, 255)




class TagCategory(IntEnum):
    GENERAL = 0
    ARTIST = 1
    RATING = 2
    COPYRIGHT = 3
    CHARACTER = 4
    META = 5
    # cl_tagger exposes "Model" and "Quality" as first-class categories (its defining
    # feature); camie-tagger-v2 exposes "Year". Kept separate from META so each can carry
    # its own threshold / max-count in the per-category dialog.
    MODEL = 6
    QUALITY = 7
    YEAR = 8
    STYLE = 9

# Settings-side category name -> TagCategory. Mirrors app_settings.TAG_CATEGORY_NAMES;
# kept here as a plain dict so tagging_core stays free of an app_settings import.
CATEGORY_NAME_TO_ENUM: dict[str, TagCategory] = {
    "general": TagCategory.GENERAL,
    "character": TagCategory.CHARACTER,
    "rating": TagCategory.RATING,
    "copyright": TagCategory.COPYRIGHT,
    "artist": TagCategory.ARTIST,
    "meta": TagCategory.META,
    "model": TagCategory.MODEL,
    "quality": TagCategory.QUALITY,
    "year": TagCategory.YEAR,
    "style": TagCategory.STYLE,
}

@dataclass(frozen=True)
class TagPrediction:
    name: str
    score: float
    category: TagCategory

@dataclass
class TagResult:
    tags: list[TagPrediction] = field(default_factory=list)
    series_tags: tuple[str, ...] = field(default_factory=tuple)

@dataclass(frozen=True)
class TagMeta:
    name: str
    category: int
    count: int | None = None
    ips: tuple[str, ...] = ()

_CATEGORY_LOOKUP: dict[str, int] = {
    "0": 0, "general": 0,
    "1": 1, "artist": 1,
    "2": 2, "rating": 2,
    "3": 3, "copyright": 3,
    "4": 4, "character": 4,
    "5": 5, "meta": 5,
    "9": 2,           # wd-14 / wd-eva02-large-v3 / wd-eva02-2026-canary use "9" for rating
    "6": 6, "model": 6,     # cl_tagger (Model tags - 25-26 of them)
    "7": 7, "quality": 7,   # cl_tagger / cl_tagger v2 (best/normal/bad/worst quality)
    "8": 8, "year": 8,      # camie-tagger-v2
    "style": 9,
}

TagsCsvFormat = str  # "pixai6col" | "simple3col" | "wd4col" | "idx_json" | "pixai_v1_config" | "camie_metadata_json"

def _resolve_category(category_str: str) -> int | None:
    try:
        return _CATEGORY_LOOKUP[category_str.strip().lower()]
    except KeyError:
        return None


def _resolve_category_keep_row(category_str: str, *, context: str) -> int:
    """Like _resolve_category, but never drops the row: an unrecognized category is
    treated as GENERAL. Every tag loader MUST use this - infer_batch_prepared pairs
    labels with model scores by index (zip(self.tags, scores)), so a single skipped
    row shifts every later tag onto the wrong score."""
    resolved = _resolve_category(category_str)
    if resolved is None:
        log_dbg(f"load_selected_tags[{context}]: unknown category {category_str!r}; "
                f"mapping to GENERAL to keep index alignment")
        return int(TagCategory.GENERAL)
    return resolved

def _category_slot(category_key: Any) -> int | None:
    """閾値／上限の Mapping のキーをカテゴリ ID（int）へ落とす。

    `TagCategory` は IntEnum なので int キーでも同じスロットを指す。解釈できない
    キーは呼び出し側で「使われないキー」として無視する（改修前の辞書引きと同じ挙動）。
    """
    if isinstance(category_key, str):
        # 文字列キー（カテゴリ名）は解決して使う。未知の名前は従来どおり無視する。
        cat = CATEGORY_NAME_TO_ENUM.get(category_key)
        return int(cat) if cat is not None else None
    try:
        return int(category_key)
    except (TypeError, ValueError):
        return None


def _cell(cells: list[str], index: int) -> str:
    """CSV 行から列を取り出す。短い行は空文字で位置を保持する（REQ-A1）。

    infer_batch_prepared はラベルとスコアを index で zip するため、短い行を
    `continue` で飛ばすと以降のタグがすべて別のスコアに結び付く。
    """
    return cells[index] if index < len(cells) else ""


def _is_blank_csv_row(cells: list[str]) -> bool:
    """物理的な空行だけをデータ行でないとみなす（REQ-A1 / PR#38 レビュー指摘）。

    区切り文字だけの行（`,,` や `,,,,,`）は「列を持つ空レコード」であり、落とすと
    以降の行が 1 行ずつずれてスコア対応が壊れる。プレースホルダ（空文字）として
    位置を保つ。空白だけの行も同様に保持する: 末尾に余分な行が増えても `zip(tags,
    scores)` が短い方で切るため、後続の対応はずれない（落とす方が危険）。
    """
    return not cells


def _load_selected_tags_pixai6col(tags_path: Path) -> list[TagMeta]:
    labels: list[TagMeta] = []
    with tags_path.open(encoding="utf-8", newline="") as fp:
        reader = csv.reader(fp)
        try:
            next(reader)
        except StopIteration:
            return []
        for cells in reader:
            if _is_blank_csv_row(cells):
                continue
            tag_name = _cell(cells, 2)
            category = _resolve_category_keep_row(_cell(cells, 3), context="pixai6col")
            count_str = _cell(cells, 4)
            ips_json = _cell(cells, 5)
            try:
                count = int(count_str) if count_str else None
            except ValueError:
                count = None
            ips: tuple[str, ...] = ()
            if ips_json:
                try:
                    parsed = json.loads(ips_json)
                    if isinstance(parsed, list):
                        ips = tuple(str(item) for item in parsed)
                except json.JSONDecodeError:
                    pass
            labels.append(TagMeta(name=tag_name, category=category, count=count, ips=ips))
    return labels

def _load_selected_tags_simple3col(tags_path: Path) -> list[TagMeta]:
    """OppaiOracle: tag_id,name,category (3 columns, no count/ips)."""
    labels: list[TagMeta] = []
    with tags_path.open(encoding="utf-8", newline="") as fp:
        reader = csv.reader(fp)
        try:
            next(reader)
        except StopIteration:
            return []
        for cells in reader:
            if _is_blank_csv_row(cells):
                continue
            category = _resolve_category_keep_row(_cell(cells, 2), context="simple3col")
            labels.append(TagMeta(name=_cell(cells, 1), category=category, count=None, ips=()))
    return labels

def _load_selected_tags_wd4col(tags_path: Path) -> list[TagMeta]:
    """wd-14 / wd-eva02-large-v3 / wd-eva02-2026-canary: tag_id,name,category,count."""
    labels: list[TagMeta] = []
    with tags_path.open(encoding="utf-8", newline="") as fp:
        reader = csv.reader(fp)
        try:
            next(reader)
        except StopIteration:
            return []
        for cells in reader:
            if _is_blank_csv_row(cells):
                continue
            category = _resolve_category_keep_row(_cell(cells, 2), context="wd4col")
            count_str = _cell(cells, 3)
            try:
                count = int(count_str) if count_str else None
            except ValueError:
                count = None
            labels.append(TagMeta(name=_cell(cells, 1), category=category, count=count, ips=()))
    return labels

class _IndexPairsDict(dict):
    """`json.load(object_pairs_hook=...)` の結果。重複キーを記録しておく。

    json は重複キーを後勝ちで潰すため、parse 後の dict からは「重複していた」ことを
    検出できない。インデックスの重複はタグとスコアの対応ずれに直結するので、
    parse 時点で記録して REQ-A2 の検証へ渡す。
    """

    duplicate_keys: tuple[str, ...] = ()


def _index_pairs_hook(pairs: list[tuple[str, Any]]) -> _IndexPairsDict:
    result = _IndexPairsDict()
    duplicates: list[str] = []
    for key, value in pairs:
        if key in result:
            duplicates.append(key)
        result[key] = value
    result.duplicate_keys = tuple(duplicates)
    return result


def _load_index_json(tags_path: Path) -> Any:
    """重複キーを記録しつつ JSON を読む（REQ-A2）。"""
    with tags_path.open(encoding="utf-8") as fp:
        return json.load(fp, object_pairs_hook=_index_pairs_hook)


def _as_index_key(key: Any) -> int | None:
    try:
        return int(key)
    except (TypeError, ValueError):
        return None


def _first_missing_indices(indices: list[int], limit: int = 5) -> list[int]:
    """昇順インデックスの欠番を先頭から最大 `limit` 個返す。

    `set(range(indices[-1] + 1))` を作ると、キーが `"0"` と `"1000000000"` の
    2 件だけでも 10 億要素を確保してメモリ不足で落ちる（PR#38 レビュー指摘）。
    診断目的なので、最初の数個が分かれば十分。
    """
    missing: list[int] = []
    previous: int | None = None
    for value in indices:
        if previous is not None and value > previous + 1:
            for candidate in range(previous + 1, min(value, previous + 1 + (limit - len(missing)))):
                missing.append(candidate)
            if len(missing) >= limit:
                break
        previous = value
    return missing


def _validated_numeric_keys(mapping: Any, *, context: str, tags_path: Path) -> list[str]:
    """インデックス写像の連続性を検証し、数値キーを昇順で返す（REQ-A2）。

    欠け・重複・非連続は「タグとスコアの対応が黙ってずれる」ため、詰めて読まずに
    例外へ倒す（PixAI v1 のローダと同じ振る舞い）。
    """
    if not isinstance(mapping, dict):
        raise ValueError(
            f"load_selected_tags[{context}]: expected an object, got "
            f"{type(mapping).__name__} in {tags_path}"
        )
    numeric = _numeric_keys_sorted(mapping)
    duplicates = sorted({
        index for key in getattr(mapping, "duplicate_keys", ())
        if (index := _as_index_key(key)) is not None
    })
    indices = [int(key) for key in numeric]
    if duplicates or indices != list(range(len(indices))):
        problems: list[str] = []
        if duplicates:
            problems.append(f"duplicate indices {duplicates}")
        if indices:
            missing = _first_missing_indices(indices)
            if missing:
                problems.append(f"missing indices {missing}")
        detail = "; ".join(problems) or f"non-contiguous indices {indices}"
        raise ValueError(f"load_selected_tags[{context}]: {detail} in {tags_path}")
    return numeric


def _numeric_keys_sorted(raw: dict[str, Any]) -> list[str]:
    """Keys that are integer strings, in numeric order. Non-numeric keys (a stray
    version/comment field in the JSON) are logged and skipped instead of raising."""
    numeric: list[str] = []
    for k in raw:
        try:
            int(k)
        except (TypeError, ValueError):
            log_dbg(f"load_selected_tags: ignoring non-numeric mapping key {k!r}")
            continue
        numeric.append(k)
    return sorted(numeric, key=int)


def _load_selected_tags_idx_json(tags_path: Path) -> list[TagMeta]:
    """Index -> tag/category mapping JSON. Handles the shapes seen across cl_tagger:

    * v1 tag_mapping.json:  {"<idx>": {"tag": "...", "category": "General"}}
    * v2 model_vocabulary.json (provisional - gated, not yet verified):
        {"idx_to_tag": {"<idx>": "tag"}, "tag_to_category": {"tag": "General"},
         [optional] "idx_to_category": {"<idx>": "General"}}
    * flat list:  [{"tag"/"name": "...", "category": "..."}, ...]  (order == index)
    """
    raw: Any = _load_index_json(tags_path)
    labels: list[TagMeta] = []

    if isinstance(raw, dict) and "idx_to_tag" in raw:
        idx_to_tag: dict[str, Any] = raw.get("idx_to_tag", {}) or {}
        tag_to_category: dict[str, Any] = raw.get("tag_to_category", {}) or {}
        idx_to_category: dict[str, Any] = raw.get("idx_to_category", {}) or {}
        for idx in _validated_numeric_keys(idx_to_tag, context="idx_json/v2", tags_path=tags_path):
            tag_name = str(idx_to_tag[idx])
            cat_str = str(idx_to_category.get(idx, tag_to_category.get(tag_name, "")))
            category = _resolve_category_keep_row(cat_str, context="idx_json/v2")
            labels.append(TagMeta(name=tag_name, category=category, count=None, ips=()))
        return labels

    if isinstance(raw, dict) and "tags" in raw and isinstance(raw["tags"], list):
        raw = raw["tags"]

    if isinstance(raw, list):
        for entry in raw:
            entry = entry if isinstance(entry, dict) else {}
            name = str(entry.get("tag", entry.get("name", "")))
            category = _resolve_category_keep_row(str(entry.get("category", "")), context="idx_json/list")
            labels.append(TagMeta(name=name, category=category, count=None, ips=()))
        return labels

    # v1 shape: {"<idx>": {"tag": ..., "category": ...}}
    for idx in _validated_numeric_keys(raw, context="idx_json", tags_path=tags_path):
        entry = raw[idx] if isinstance(raw[idx], dict) else {}
        category = _resolve_category_keep_row(str(entry.get("category", "")), context="idx_json")
        labels.append(TagMeta(name=str(entry.get("tag", "")), category=category, count=None, ips=()))
    return labels


def _load_pixai_v1_tags_json(tags_path: Path) -> list[TagMeta]:
    """PixAI Tagger v1.0 config.json: ordered `tags` plus category/count pairs in
    `tags_split`. Keeping this as a dedicated format avoids interpreting the model's
    architecture config as a generic index map.
    """
    with tags_path.open(encoding="utf-8") as fp:
        raw: Any = json.load(fp)

    if not isinstance(raw, dict) or not isinstance(raw.get("tags"), list) or not isinstance(raw.get("tags_split"), list):
        raise ValueError(f"Invalid PixAI v1.0 tag metadata: {tags_path}")

    tags: list[Any] = raw["tags"]
    splits: list[Any] = raw["tags_split"]
    labels: list[TagMeta] = []
    offset = 0
    for split in splits:
        if (not isinstance(split, list) or len(split) != 2 or
                not isinstance(split[0], str) or isinstance(split[1], bool) or
                not isinstance(split[1], int) or split[1] < 0):
            raise ValueError(f"Invalid PixAI v1.0 category split in {tags_path}: {split!r}")
        category_name, count = split
        end = offset + count
        if end > len(tags):
            raise ValueError(f"PixAI v1.0 tag split exceeds tag list in {tags_path}")
        category = _resolve_category_keep_row(category_name, context="pixai_v1_config")
        labels.extend(TagMeta(name=str(name), category=category) for name in tags[offset:end])
        offset = end

    if offset != len(tags):
        raise ValueError(f"PixAI v1.0 tag split covers {offset} of {len(tags)} tags in {tags_path}")
    return labels

def _load_selected_tags_camie_metadata_json(tags_path: Path) -> list[TagMeta]:
    """camie-tagger-v2: camie-tagger-v2-metadata.json -> dataset_info.tag_mapping.{idx_to_tag,tag_to_category}."""
    raw: dict[str, Any] = _load_index_json(tags_path)
    tag_mapping = config_mapping(raw, "dataset_info", "tag_mapping")
    idx_to_tag: dict[str, str] = tag_mapping.get("idx_to_tag", {})
    tag_to_category: dict[str, str] = tag_mapping.get("tag_to_category", {})
    labels: list[TagMeta] = []
    for idx in _validated_numeric_keys(idx_to_tag, context="camie_metadata_json", tags_path=tags_path):
        tag_name = idx_to_tag[idx]
        category = _resolve_category_keep_row(str(tag_to_category.get(tag_name, "")), context="camie_metadata_json")
        labels.append(TagMeta(name=tag_name, category=category, count=None, ips=()))
    return labels

_TAGS_CSV_LOADERS: dict[str, Callable[[Path], list[TagMeta]]] = {
    "pixai6col": _load_selected_tags_pixai6col,
    "simple3col": _load_selected_tags_simple3col,
    "wd4col": _load_selected_tags_wd4col,
    "idx_json": _load_selected_tags_idx_json,
    "pixai_v1_config": _load_pixai_v1_tags_json,
    "camie_metadata_json": _load_selected_tags_camie_metadata_json,
}

# CSV 形式のタグファイルが持つ列数。DL 側（workers）の「取得済みファイルが完全か」の
# 判定に使う（REQ-E3）。ローダーと同じ表をここに置き、列数を二重管理しない。
# 列数が変わるとタグとスコアの対応も変わるので、形式を足すときは両方を確認すること。
TAGS_CSV_COLUMN_COUNTS: dict[str, int] = {
    "pixai6col": 6,
    "simple3col": 3,
    "wd4col": 4,
}

def load_selected_tags(tags_csv: str | Path, csv_format: TagsCsvFormat = "pixai6col") -> list[TagMeta]:
    tags_path = Path(tags_csv)
    if not tags_path.is_file():
        log_dbg(_get_string("TaggerCore", "Tag_CSV_File_Not_Found", tags_csv=str(tags_csv)))
        raise FileNotFoundError(_get_string("TaggerCore", "Tag_CSV_File_Not_Found", tags_csv=str(tags_csv)))
    loader = _TAGS_CSV_LOADERS.get(csv_format)
    if loader is None:
        # REQ-A3(a): 未知の csv_format を PixAI 6列として黙って読むと、別形式の
        # ファイルでタグとスコアの対応がずれる。fallback せず失敗させる。
        log_dbg(f"load_selected_tags: unknown csv_format {csv_format!r} for {tags_path}")
        raise ValueError(f"Unsupported tags csv_format: {csv_format!r}")
    return loader(tags_path)

def discover_labels_csv(model_dir: Path, tags_csv: str | Path | None) -> Path | None:
    if tags_csv:
        candidate = Path(tags_csv)
        return candidate if candidate.exists() else None
    search_dir = model_dir
    candidates: list[Path] = []
    default_names = ("selected_tags.csv", "selected_tags_v3.csv", "selected_tags_v3c.csv")
    for name in default_names:
        candidate = search_dir / name
        if candidate.is_file() and candidate not in candidates:
             candidates.append(candidate)
    for extra in sorted(search_dir.glob("selected_tags*.csv")):
        if extra not in candidates:
            candidates.append(extra)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None

def _sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return 1 / (1 + np.exp(-x))

def _normalize_np_chw(x: NDArray[np.float32], mean, std) -> NDArray[np.float32]:
    x = x.astype(np.float32, copy=False)
    for c in range(3):
        x[c] = (x[c] - mean[c]) / std[c]
    return x


# 許容する resampling 名（公開 resampling_filter の表と同一）。
# build_inference_config の検証もこの表を使い、名前の二重管理を避ける。
_RESAMPLING_NAMES: tuple[str, ...] = (
    "nearest", "bilinear", "bicubic", "lanczos", "box", "hamming",
)


def resampling_filter(name: str, default: str = "lanczos") -> Image.Resampling:
    """設定値のリサンプリング方式名を PIL のフィルタへ変換する。

    未知の名前は `default` に倒す（従来どおり黙って LANCZOS / BILINEAR で動く）。
    タガーの `inference.resampling` と Florence の preprocessor_config.json の
    `resample` が同じ表を使うように、変換をここへ一本化する。
    名前は ``str(name).strip().lower()`` で正規化する（大文字・前後空白を許す）。
    """
    filters = {key: getattr(Image.Resampling, key.upper()) for key in _RESAMPLING_NAMES}
    key = str(name).strip().lower()
    if key in filters:
        return filters[key]
    return filters.get(str(default).strip().lower(), Image.Resampling.LANCZOS)


def flatten_alpha_to_rgb(image: Image.Image, background_rgb: tuple[int, int, int]) -> Image.Image:
    """透過を指定色で平坦化して RGB 画像を返す（REQ-A9）。

    EXIF Orientation の適用は呼び出し側の責務（読み込み時 or 前処理時）。
    alpha を持たない画像は従来どおり `convert("RGB")` だけを行う。
    """
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    if not has_alpha:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (*background_rgb, 255))
    background.alpha_composite(rgba)
    return background.convert("RGB")

def make_cpu_session_options(intra_op_num_threads: int, *, base_dir=None, device=None):
    """Return an ort.SessionOptions that caps intra-op parallelism, or None.

    Driven by config.ini [Behavior] onnx_threads: 0 (the default) returns None, i.e.
    ONNX Runtime keeps its own default of one thread per physical core - byte-for-byte
    the same as before this option existed. A positive N caps intra_op_num_threads at
    N so a large batch does not pin every core (issue: "20k tagging makes the machine
    unusable"). Shared by the tagger and the Florence-2 captioner sessions.
    """
    try:
        n = int(intra_op_num_threads)
    except (TypeError, ValueError):
        return None
    if n <= 0:
        return None  # ORT をロードせずに済む（prepare前の公開APIでも安全）
    if not _ort_loaded():
        prepare_runtime(base_dir, device=device)
    ort_mod = _load_ort()
    if ort_mod is None:
        return None
    so = ort_mod.SessionOptions()
    so.intra_op_num_threads = n
    return so


@dataclass(frozen=True)
class InferenceConfig:
    """
    Per-model preprocessing/postprocessing description (design.md 6.1〜6.5節, 7章).
    Defaults match the original hardcoded PixAI OnnxTagger behavior exactly so that
    OnnxTagger(model_path, tags_csv) with no inference_config is byte-for-byte
    unchanged from before this class existed (NFR-3 regression guarantee).
    """
    input_size: int = 448
    layout: str = "nchw"                 # "nchw" | "nhwc"
    channel_order: str = "rgb"           # "rgb" | "bgr"
    rescale_to_unit: bool = True         # divide by 255 before normalizing
    pad_color_rgb: tuple[int, int, int] = (0, 0, 0)
    normalize_mean: tuple[float, float, float] | None = (0.485, 0.456, 0.406)
    normalize_std: tuple[float, float, float] | None = (0.229, 0.224, 0.225)
    extra_inputs: tuple[str, ...] = ()   # e.g. ("padding_mask",)
    output_name_hint: str | None = None
    output_activation: str = "sigmoid"   # "sigmoid" | "none" (already applied in-graph)
    tags_csv_format: TagsCsvFormat = "pixai6col"
    resampling: str = "lanczos"       # "nearest" | "bilinear" | "bicubic" | "lanczos"
    alpha_background_rgb: tuple[int, int, int] | None = DEFAULT_ALPHA_BACKGROUND_RGB
    # 設定構築時に検出した非対応理由（None は対応）。理由がある設定値は安全な既定値へ
    # 置き換えて保持する。タガー構築時にタガー属性へ複写され、正本はタガー属性。
    unsupported_reason: str | None = None
    # モデルが宣言した provider 分類（"gpu" / "cpu"）ごとの batch 上限。正規化済みの
    # 昇順タプル（例: (("cpu", 1), ("gpu", 2))）。空タプルは上限なし宣言（既存 config
    # はこの既定のまま）。model_config.json の inference.max_batch から構築する。
    max_batch: tuple[tuple[str, int], ...] = ()

# --- ONNX パイプラインの自動値表と算出式 -----------------------------------
# バッチ表は provider 分類×入力サイズ帯（512px以下／513px以上）。
# ワーカー表は provider 分類ごと。初期値は計測で確定するまでの値であり、
# 未計測セルは初期値のまま使う（計測スクリプトが確定値をここへ書き戻す）。
AUTO_BATCH_TABLE: dict[str, dict[str, int]] = {
    "gpu": {"small": 16, "large": 4},
    "cpu": {"small": 4, "large": 4},
}
AUTO_WORKER_TABLE: dict[str, int] = {"gpu": 4, "cpu": 2}
AUTO_BATCH_GRID = (1, 2, 4, 8, 16)
AUTO_WORKER_GRID = (1, 2, 4)
_AUTO_BATCH_MAX = 64
_AUTO_WORKER_MAX = 16
_BYTES_PER_BATCH_BUDGET = 48 * 1024 * 1024


def _snap_down_to_grid(value: int, grid: Sequence[int]) -> int:
    candidates = [g for g in grid if g <= value]
    return max(candidates) if candidates else int(grid[0])


def _tensor_bytes_estimate(input_size: int) -> int:
    """入力テンソル1枚のバイト数（float32、nhwc でも同じ）。"""
    return 3 * int(input_size) * int(input_size) * 4


def _formula_batch(provider_class: str, input_size: int) -> int:
    per_item = _tensor_bytes_estimate(input_size)
    cuda_batch = min(16, max(1, _BYTES_PER_BATCH_BUDGET // per_item)) if per_item > 0 else 16
    if provider_class == "gpu":
        return cuda_batch
    return min(4, cuda_batch)


def auto_batch_value(provider_class: str, input_size: int) -> int:
    """表の値と式の値の小さい方を、計測格子 {1,2,4,8,16} へ切り下げる。"""
    band = "small" if int(input_size) <= 512 else "large"
    table_value = AUTO_BATCH_TABLE[provider_class][band]
    return _snap_down_to_grid(min(table_value, _formula_batch(provider_class, int(input_size))), AUTO_BATCH_GRID)


def _formula_workers(provider_class: str, logical_cores: int, onnx_threads: int) -> int:
    cores = max(1, int(logical_cores or 1))
    if provider_class == "gpu":
        return min(4, max(1, cores - 1))
    if onnx_threads and int(onnx_threads) > 0:
        return min(2, max(1, cores - int(onnx_threads)))
    return 2 if cores >= 8 else 1


def auto_workers_value(provider_class: str, logical_cores: int | None = None, onnx_threads: int = 0) -> int:
    """表の値と式の値の小さい方を、計測格子 {1,2,4} へ切り下げる。"""
    cores = logical_cores if logical_cores is not None else (os.cpu_count() or 1)
    return _snap_down_to_grid(
        min(AUTO_WORKER_TABLE[provider_class], _formula_workers(provider_class, cores, onnx_threads)),
        AUTO_WORKER_GRID,
    )


def _normalize_onnx_threads(value) -> int:
    """ONNX_THREADS を共通正規化関数に通す（文字列・小数・bool・負値は自動=0）。"""
    return normalize_hidden_onnx_value(value, os.cpu_count() or 32)


def resolve_batch_workers(
    *,
    provider_class: str,
    input_size: int,
    batch_setting,
    workers_setting,
    onnx_threads: int = 0,
    logical_cores: int | None = None,
    max_batch: int | None = None,
) -> tuple[int, int]:
    """隠し設定（0=自動）と自動値から実効バッチ／実効ワーカー数を決める。

    ``max_batch`` はモデルが宣言した batch 上限（``InferenceConfig.max_batch`` から
    provider 分類で引いた値）。省略時（None）は上限なしで従来どおり。指定した場合は
    自動値・明示設定のどちらも ``min(batch, max_batch)`` へ切り下げる（明示値が
    上限を超えても拒否せず上限を使う）。作業者数には影響しない。
    """
    batch = normalize_hidden_onnx_value(batch_setting, _AUTO_BATCH_MAX) or auto_batch_value(provider_class, input_size)
    workers = normalize_hidden_onnx_value(workers_setting, _AUTO_WORKER_MAX) or auto_workers_value(provider_class, logical_cores, onnx_threads)
    if isinstance(max_batch, int) and not isinstance(max_batch, bool) and max_batch > 0:
        batch = min(batch, int(max_batch))
    return batch, workers


@dataclass
class PreparedItem:
    """前処理ワーカーが1枚分について返す結果（エラー時は種別付きで返す）。"""
    tensor: Any = None
    extra_inputs: dict[str, Any] = field(default_factory=dict)
    nbytes: int = 0
    error_kind: str | None = None  # "load"（読込失敗）/ "inference"（推論失敗）
    error: BaseException | None = None
    load_s: float = 0.0
    preprocess_s: float = 0.0
    decode_s: float = 0.0
    resize_s: float = 0.0
    normalize_s: float = 0.0


def _shape_key(shape) -> str:
    """入力形状 → ``BxHxW...`` の決定的キー（stats の JSON キー）。"""
    return "x".join(str(int(d)) for d in shape)


class _StageRecorder:
    """infer_prepared の段別・呼出し・ヒストグラム記録（記録責任の一本化）。"""

    STAGES = ("stack", "session_run", "activate", "select")

    def __init__(self, stats) -> None:
        self.stats = stats if isinstance(stats, dict) else None

    def call(self) -> None:
        if self.stats is None:
            return
        self.stats['infer_calls'] = int(self.stats.get('infer_calls', 0)) + 1

    def add(self, stage: str, seconds: float) -> None:
        if self.stats is None:
            return
        value = max(0.0, float(seconds))
        total_key = f"{stage}_s"
        count_key = f"{stage}_n"
        self.stats[total_key] = float(self.stats.get(total_key, 0.0)) + value
        self.stats[count_key] = int(self.stats.get(count_key, 0)) + 1
        self.stats[f"{stage}_max_s"] = max(float(self.stats.get(f"{stage}_max_s", 0.0)), value)

    def fail_stage(self, stage: str) -> None:
        if self.stats is None:
            return
        by_stage = self.stats.get("infer_failed_by_stage")
        if not isinstance(by_stage, dict):
            by_stage = {}
        by_stage[stage] = int(by_stage.get(stage, 0)) + 1
        self.stats["infer_failed_by_stage"] = by_stage

    def finish(self, *, ok: bool, shape_key: str | None, real: int, padded: int) -> None:
        if self.stats is None:
            return
        # inference_s = stack + session_run、postprocess_s = activate + select
        self.stats['inference_s'] = round(
            float(self.stats.get('stack_s', 0.0)) + float(self.stats.get('session_run_s', 0.0)), 6)
        self.stats['postprocess_s'] = round(
            float(self.stats.get('activate_s', 0.0)) + float(self.stats.get('select_s', 0.0)), 6)
        for stage in self.STAGES:
            count = int(self.stats.get(f"{stage}_n", 0))
            if count:
                self.stats[f"{stage}_avg_s"] = round(float(self.stats[f"{stage}_s"]) / count, 6)
        if not ok:
            self.stats['infer_failed_calls'] = int(self.stats.get('infer_failed_calls', 0)) + 1
        batch_hist = self.stats.get('batch_hist')
        if not isinstance(batch_hist, dict):
            batch_hist = empty_hist(BATCH_HIST_BUCKETS)
        bump_hist(batch_hist, 'ok' if ok else 'failed', str(int(real)), 1)
        self.stats['batch_hist'] = batch_hist
        if shape_key is not None:
            shape_hist = self.stats.get('shape_hist')
            if not isinstance(shape_hist, dict):
                shape_hist = empty_hist(SHAPE_HIST_BUCKETS)
            bump_hist(shape_hist, 'real', shape_key, int(real))
            if padded:
                bump_hist(shape_hist, 'padded', shape_key, int(padded))
            self.stats['shape_hist'] = shape_hist


class OnnxTagger:
    # Kept as class constants (matching InferenceConfig's own defaults) purely so any
    # external code that still references OnnxTagger.INPUT_SIZE etc. keeps working.
    INPUT_SIZE = 448
    MODEL_MEAN: NDArray[np.float64] = np.array([0.485, 0.456, 0.406]) if np is not None else None  # type: ignore[assignment]
    MODEL_STD: NDArray[np.float64] = np.array([0.229, 0.224, 0.225]) if np is not None else None  # type: ignore[assignment]
    input_name: str
    output_name: str
    tags: list[TagMeta]
    tag_meta_lookup: dict[str, TagMeta]
    # REQ-1.2: 後処理をベクトル化するためのカテゴリ ID 列（TagMeta.category の int 配列）。
    # self.tags は tag_meta_lookup 等の既存参照のために残す。タグ名の配列は作らない
    # （並べ替えで同点が出た行だけタグ名を引けば足りるため。NFR-4）。
    _tag_category_ids: NDArray[np.intp]
    _category_slots: int
    session: ort.InferenceSession
    # パイプライン用の保持属性。effective_provider は実効 provider の先頭値、
    # input_batch_dim は主入力の固定バッチ次元（動的なら None）、
    # unsupported_reason は非対応理由（対応時は None）。
    effective_provider: str
    session_providers: list[str]
    input_batch_dim: int | None
    unsupported_reason: str | None
    get_string: GetString
    inference_config: InferenceConfig

    model_id: str = ""

    def __init__(
        self,
        model_path: Path,
        tags_csv: Path | None = None,
        get_string: GetString | None = None,
        inference_config: InferenceConfig | None = None,
        intra_op_num_threads: int = 0,
        onnx_device: str = "cpu",
        base_dir: Path | None = None,
    ):
        self.get_string = get_string if get_string else _get_string
        self.inference_config = inference_config if inference_config is not None else InferenceConfig()
        self.unsupported_reason: str | None = self.inference_config.unsupported_reason
        self.model_path = Path(model_path)
        try:
            self.onnx_threads = int(intra_op_num_threads)
        except (TypeError, ValueError):
            self.onnx_threads = 0
        self.input_batch_dim: int | None = None
        self.effective_provider: str = ""
        self.session_providers: list[str] = []
        self._has_unconfigured_session_inputs: bool = False

        if not model_path.is_file():
            log_dbg(self.get_string("TaggerCore", "Model_File_Not_Found", model_path=str(model_path)))
            raise FileNotFoundError(self.get_string("TaggerCore", "Model_File_Not_Found", model_path=str(model_path)))
        # ORT をロードする前に、DirectML コア差し替えを含むランタイム準備を済ませる
        # （ロード後はコア差し替えが効かない。失敗しても構築は続ける＝CPUへ落ちる）。
        prepare_runtime(base_dir, device=onnx_device)
        if _load_ort() is None:
            log_dbg(self.get_string("TaggerCore", "Onnxruntime_Not_Installed"))
            raise ImportError(self.get_string("TaggerCore", "Onnxruntime_Not_Installed"))
        log_dbg(self.get_string("TaggerCore", "Info_ONNX_Session_Creation_Start", model_path=model_path.name))
        sess_options = make_cpu_session_options(intra_op_num_threads)
        if sess_options is not None:
            log_dbg(f"OnnxTagger: intra_op_num_threads capped at {sess_options.intra_op_num_threads} ([Behavior] onnx_threads)")
        self.session = make_session(model_path, sess_options=sess_options,
                                    prefer=onnx_device, base_dir=base_dir, label="OnnxTagger")
        log_dbg(self.get_string("TaggerCore", "Info_ONNX_Session_Created"))
        try:
            self.session_providers = list(self.session.get_providers() or [])
        except Exception:
            self.session_providers = []
        self.effective_provider = self.session_providers[0] if self.session_providers else ""
        # セッション形状等の非対応判定（例外にせず理由だけ保持する）。
        _session_reason = self._detect_pipeline_shape(list(self.session.get_inputs() or []))
        if self.unsupported_reason is None:
            self.unsupported_reason = _session_reason
        model_dir = model_path.parent
        tags_path = discover_labels_csv(model_dir, tags_csv)
        if not tags_path or not tags_path.is_file():
            log_dbg(self.get_string("TaggerCore", "Tag_CSV_File_Not_Found_Check_Dir", model_dir=str(model_dir)))
            raise FileNotFoundError(self.get_string("TaggerCore", "Tag_CSV_File_Not_Found_Check_Dir", model_dir=str(model_dir)))
        self.tags = load_selected_tags(tags_path, self.inference_config.tags_csv_format)
        self.tag_meta_lookup = {tag.name: tag for tag in self.tags}
        # REQ-1.2: 後処理のフィルタ・上限判定を NumPy で回すための事前構築。
        self._build_tag_arrays()
        log_dbg(self.get_string("TaggerCore", "Loaded_Tags_Count", count=len(self.tags), tags_path=tags_path.name))

        inputs: list[Any] = list(self.session.get_inputs()) # type: ignore
        self.input_name = inputs[0].name if inputs else ""

        outputs: list[Any] = list(self.session.get_outputs()) # type: ignore
        output_names: list[str] = [output.name for output in outputs]

        if self.inference_config.output_name_hint and self.inference_config.output_name_hint in output_names:
            self.output_name = self.inference_config.output_name_hint
        elif len(output_names) == 1:
            # A single-output classifier is unambiguous: use it even when the config's
            # output_name hint is absent or stale (e.g. a community re-export that renamed
            # the tensor). Models with several outputs still require an accurate hint.
            self.output_name = output_names[0]
        else:
            preferred_order = ("prediction", "logits")
            for name in preferred_order:
                if name in output_names:
                    self.output_name = name
                    break
            else:
                # 出力を特定できないモデルは例外にせずパイプライン非対応として保持する
                # （理由の優先順位は設定構築＞セッション形状＞出力列数の順）。
                log_dbg(self.get_string("TaggerCore", "ONNX_Prediction_Tensor_NotFound", output_names=str(output_names)))
                self.output_name = ""
                if self.unsupported_reason is None:
                    self.unsupported_reason = "出力テンソルを特定できません"
        if self.output_name and self.unsupported_reason is None:
            _out_meta = next((o for o in outputs if o.name == self.output_name), None)
            _oshape = list(getattr(_out_meta, "shape", []) or []) if _out_meta is not None else []
            if _oshape and len(_oshape) != 2:
                self.unsupported_reason = "出力テンソルの次元が2次元ではありません"
            elif (
                len(_oshape) == 2
                and isinstance(_oshape[1], int) and not isinstance(_oshape[1], bool)
                and 0 < _oshape[1] < len(self.tags)
            ):
                self.unsupported_reason = "出力列数がタグ数より少ないです"
            elif self._output_dtype_reason(_out_meta):
                self.unsupported_reason = self._output_dtype_reason(_out_meta)

    def _prepare_batch_with_timings(
        self,
        images: Sequence[NDArray[np.uint8]],
        timings: dict[str, float] | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, NDArray[Any]], float, float]:
        """RGB 配列列を resize と normalize に分けて計時しつつバッチ化する。"""
        cfg = self.inference_config
        target_size = cfg.input_size
        preprocessed_images: list[NDArray[np.float32]] = []
        padding_masks: list[NDArray[np.bool_]] = []
        needs_padding_mask = "padding_mask" in cfg.extra_inputs
        resampling = resampling_filter(cfg.resampling)
        resize_total = 0.0
        normalize_total = 0.0

        for img_array in images:
            resize_start = perf_counter()
            try:
                image_pil = Image.fromarray(img_array)
                w, h = image_pil.size
                ratio = min(target_size / w, target_size / h)
                # REQ-A6: int() 切り捨てだと極端なアスペクト比（長辺の 1/448 未満）で
                # 短辺が 0 になり PIL が例外を出す。VLM 側と同じ round()＋最小1で揃える。
                new_w = max(1, round(w * ratio))
                new_h = max(1, round(h * ratio))
                resized_image = image_pil.resize((new_w, new_h), resampling)
                canvas = Image.new("RGB", (target_size, target_size), cfg.pad_color_rgb)
                x_offset = (target_size - new_w) // 2
                y_offset = (target_size - new_h) // 2
                canvas.paste(resized_image, (x_offset, y_offset))

                if needs_padding_mask:
                    mask = np.ones((target_size, target_size), dtype=np.bool_)
                    mask[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = False
                    padding_masks.append(mask)

                img_np = np.asarray(canvas, dtype=np.float32)
            finally:
                elapsed = perf_counter() - resize_start
                resize_total += elapsed
                if timings is not None:
                    timings["resize"] = float(timings.get("resize", 0.0)) + elapsed

            normalize_start = perf_counter()
            try:
                if cfg.channel_order == "bgr":
                    img_np = img_np[:, :, ::-1]
                if cfg.rescale_to_unit:
                    img_np = img_np / 255.0

                if cfg.layout == "nhwc":
                    normalized = img_np
                    if cfg.normalize_mean is not None and cfg.normalize_std is not None:
                        mean = np.asarray(cfg.normalize_mean, dtype=np.float32)
                        std = np.asarray(cfg.normalize_std, dtype=np.float32)
                        normalized = (normalized - mean) / std
                    normalized = normalized.astype(np.float32, copy=False)
                else:
                    img_chw = img_np.transpose((2, 0, 1))
                    if cfg.normalize_mean is not None and cfg.normalize_std is not None:
                        mean = np.asarray(cfg.normalize_mean, dtype=np.float32)
                        std = np.asarray(cfg.normalize_std, dtype=np.float32)
                        normalized = _normalize_np_chw(img_chw, mean, std)
                    else:
                        normalized = img_chw.astype(np.float32, copy=False)
                preprocessed_images.append(normalized)
            finally:
                elapsed = perf_counter() - normalize_start
                normalize_total += elapsed
                if timings is not None:
                    timings["normalize"] = float(timings.get("normalize", 0.0)) + elapsed

        extra_input_batches: dict[str, NDArray[Any]] = {}
        stack_start = perf_counter()
        try:
            if not preprocessed_images:
                empty_shape = (0, target_size, target_size, 3) if cfg.layout == "nhwc" else (0, 3, target_size, target_size)
                batch = np.empty(empty_shape, dtype=np.float32)
            else:
                batch = np.stack(preprocessed_images, axis=0)
            if needs_padding_mask:
                extra_input_batches["padding_mask"] = (
                    np.stack(padding_masks, axis=0) if padding_masks else np.empty((0, target_size, target_size), dtype=np.bool_)
                )
        finally:
            elapsed = perf_counter() - stack_start
            normalize_total += elapsed
            if timings is not None:
                timings["normalize"] = float(timings.get("normalize", 0.0)) + elapsed
        return batch, extra_input_batches, resize_total, normalize_total

    def prepare_batch_from_rgb_np(self, images: Sequence[NDArray[np.uint8]]) -> tuple[NDArray[np.float32], dict[str, NDArray[Any]]]:
        batch, extra_inputs, _resize_s, _normalize_s = self._prepare_batch_with_timings(images)
        return batch, extra_inputs

    def infer_batch_prepared(
        self,
        batch: NDArray[np.float32],
        extra_inputs: Mapping[str, NDArray[Any]] | None = None,
        *,
        thresholds: Mapping[TagCategory, float] | None = None,
        max_tags: Mapping[TagCategory, int] | None = None,
    ) -> list[TagResult]:
        if batch.size == 0:
            return []
        input_feed: dict[str, Any] = {self.input_name: batch}
        if extra_inputs:
            input_feed.update(extra_inputs)
        outputs = self.session.run([self.output_name], input_feed) # type: ignore
        output_array = np.asarray(outputs[0], dtype=np.float64)
        if self.inference_config.output_activation == "none":
            scores_batch = output_array
        else:
            scores_batch = _sigmoid(output_array)
        return self._postprocess_scores(scores_batch, thresholds, max_tags)

    def _postprocess_scores(
        self,
        scores_batch,
        thresholds: Mapping[TagCategory, float] | None = None,
        max_tags: Mapping[TagCategory, int] | None = None,
    ) -> list[TagResult]:
        """活性化済みスコア行配列から TagResult 列を作る（後処理の共有部）。"""
        cat_thresholds: Mapping[TagCategory, float] = thresholds if thresholds is not None else {}
        cat_limits: Mapping[TagCategory, int] = max_tags if max_tags is not None else {}

        if not self.tags:
            return [TagResult() for _ in scores_batch]
        recognized_limits: dict[int, int] = {}
        for key, value in sorted(
                cat_limits.items(), key=lambda item: not isinstance(item[0], str)):
            slot = _category_slot(key)
            if slot is not None and 0 <= slot < self._category_slots:
                recognized_limits[slot] = int(value)
        hard_cap = (sum(recognized_limits.values()) if recognized_limits
                    else DEFAULT_TAG_OUTPUT_CAP)
        score_floor = 1e-4
        # REQ-1.3: 閾値は呼び出しごとに変わる引数なので、行ループの外で 1 回だけ
        # カテゴリ ID → 実効閾値のベクトルに落とす。
        threshold_by_category = self._threshold_vector(cat_thresholds)
        limit_by_category = self._limit_vector(cat_limits)
        return [
            TagResult(tags=self._predictions_for_row(
                scores,
                threshold_by_category,
                limit_by_category,
                hard_cap,
                score_floor,
            ))
            for scores in scores_batch
        ]

    def _build_tag_arrays(self) -> None:
        """タグメタデータから後処理用の NumPy 配列を構築する（REQ-1.2）。

        `self.tags` を読み終えた直後に 1 回だけ呼ぶ。13k〜31k 要素の int 配列 1 本だけで、
        タグ数に比例する追加コストは最小限に留める（NFR-4。タグ名の配列は作らない）。
        テストなどで `__init__` を通さずにタグを組み立てる場合も、これを呼べば揃う。
        """
        self._tag_category_ids = np.fromiter(
            (int(tag.category) for tag in self.tags), dtype=np.intp, count=len(self.tags)
        )
        # カテゴリ ID → 閾値／上限の配列長。全メンバーぶんを確保し、未知の ID が
        # 混ざっていても（あり得ないが）インデックスがずれないよう最大値まで広げる。
        max_category_id = int(self._tag_category_ids.max()) + 1 if self.tags else 0
        self._category_slots = max(len(TagCategory), max_category_id)

    def _threshold_vector(self, thresholds: Mapping[TagCategory, float]) -> NDArray[np.float64]:
        """カテゴリ ID → その呼び出しでの実効閾値（float64）を作る。

        フォールバック規則は改修前の `cat_thresholds.get(category,
        cat_thresholds.get(GENERAL, 0.0))` と同一: 指定の無いカテゴリは GENERAL の
        閾値、GENERAL も無ければ 0.0。dtype を float64 にするのは比較の等価性のためで、
        float32 に落とすと Python float の閾値と約 1e-8 ずれ、閾値近傍で採否が反転し得る。
        """
        # TagCategory/enum keys win over string keys regardless of dict order.
        general = 0.0
        for _want_string in (False, True):
            for _key, _value in thresholds.items():
                if isinstance(_key, str) is not _want_string:
                    continue
                if _category_slot(_key) == int(TagCategory.GENERAL):
                    general = float(_value)
                    break
            else:
                continue
            break
        vector = np.full(self._category_slots, general, dtype=np.float64)
        for category_key, value in sorted(
                thresholds.items(), key=lambda item: not isinstance(item[0], str)):
            slot = _category_slot(category_key)
            if slot is not None and 0 <= slot < vector.size:
                # 改修前は辞書引きで「使われないキー」を無視していたので、範囲外・
                # 解釈できないキーも無視して同じ結果にする。
                vector[slot] = float(value)
        return vector

    def _limit_vector(self, limits: Mapping[TagCategory, int]) -> NDArray[np.float64]:
        """カテゴリ ID → カテゴリ別上限を作る（NaN = 上限なし）。

        改修前は `cat_limits.get(category)` が None のカテゴリを無制限として扱っていた。
        判定を `current >= limit` の 1 比較に統一できるよう、無制限は NaN で表す
        （NaN との比較は常に False になるので「上限に達していない」＝無制限になる）。
        別名キー（文字列名と enum / int スロット）が同じカテゴリを指す場合は、
        ``_threshold_vector`` と同じく enum / int キーを優先する（辞書順に依存しない）。
        """
        vector = np.full(self._category_slots, np.nan, dtype=np.float64)
        for category_key, value in sorted(
                limits.items(), key=lambda item: not isinstance(item[0], str)):
            slot = _category_slot(category_key)
            if slot is not None and 0 <= slot < vector.size:
                vector[slot] = float(value)
        return vector

    def _predictions_for_row(
        self,
        scores: NDArray[np.float64],
        threshold_by_category: NDArray[np.float64],
        limit_by_category: NDArray[np.float64],
        hard_cap: int,
        score_floor: float,
    ) -> list[TagPrediction]:
        """1 画像ぶんのスコア行から採用タグを選ぶ（REQ-1.3〜1.5, REQ-1.9）。

        改修前（9e21884 の `infer_batch_prepared` 後段）と同一のセマンティクスを保つ:

        - スコア床・カテゴリ別閾値とも「未満が棄却」（ちょうどは残る）。
        - 並びはスコア降順 → タグ名昇順 → 元のタグ順（安定）。
        - カテゴリ別上限に達したものは飛ばしつつ全体上限 hard_cap で打ち切る。
        - zip と同じく min(len(tags), len(scores)) で打ち切る。

        走査と棄却だけを NumPy で行い、TagPrediction の生成は採用された分に限る。
        """
        count = min(self._tag_category_ids.size, int(scores.size))
        if count == 0 or hard_cap <= 0:
            return []
        row = scores[:count]
        category_ids = self._tag_category_ids[:count]

        # NaN は「床未満」「閾値未満」のどちらも False になるため改修前は通過していた。
        # 通過させる点までは再現できるが、NaN を含むキーの並びは Python の sorted() と
        # NumPy で一致しない（§6 U-1 / REQ-1.10 の判断対象）。勝手にどちらかへ倒さず、
        # NaN を含む行だけ改修前の実装そのものへ委譲して挙動を固定する。
        if np.isnan(row).any():
            return self._predictions_for_row_reference(
                row, threshold_by_category, limit_by_category, hard_cap, score_floor
            )

        keep = ~((row < score_floor) | (row < threshold_by_category[category_ids]))
        candidate_index = np.flatnonzero(keep)
        if candidate_index.size == 0:
            return []
        candidate_scores = row[candidate_index]
        full_index, full_scores = candidate_index, candidate_scores

        # 全体上限まで届く見込みがあるときは、先頭部分（真の並びの接頭辞）だけを確定
        # させる。同点が多いモデルでは候補が数千件になるが、必要なのは先頭 hard_cap 件
        # だけなので、これで並べ替えの対象を減らせる（§1.3 の計測に基づく）。
        # 接頭辞が埋め切れなかった場合は全候補でやり直すので、結果は常に同じになる。
        truncated = candidate_index.size > max(hard_cap * 4, 256)
        if truncated:
            top = np.argpartition(-candidate_scores, hard_cap - 1)[:hard_cap]
            # 境界と同点の候補はどちらが先か決まらないので全部含める。こうすると
            # 選んだ集合は必ず「真の並びの接頭辞」になる（外側はすべてスコアが低い）。
            boundary = float(candidate_scores[top].min())
            prefix_mask = candidate_scores >= boundary
            candidate_index, candidate_scores = self._sort_candidates(
                candidate_index[prefix_mask], candidate_scores[prefix_mask]
            )
        else:
            candidate_index, candidate_scores = self._sort_candidates(candidate_index, candidate_scores)

        taken = self._take_within_caps(
            candidate_index, candidate_scores, category_ids, limit_by_category, hard_cap
        )
        if not truncated or len(taken) >= hard_cap:
            return taken

        # 上限を埋め切れなかった（上限に達していないカテゴリの候補が接頭辞の外にあった）
        # → 全候補でやり直す。ここに来るのはカテゴリ別上限が厳しく効いている行だけ。
        full_index, full_scores = self._sort_candidates(full_index, full_scores)
        return self._take_within_caps(
            full_index, full_scores, category_ids, limit_by_category, hard_cap
        )

    def _sort_candidates(
        self,
        candidate_index: NDArray[np.intp],
        candidate_scores: NDArray[np.float64],
    ) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
        """候補を「スコア降順 → タグ名昇順 → 元のタグ順」に並べる（REQ-1.4）。"""
        # スコア降順。同点は kind="stable" で元のタグ順が保たれる。
        order = np.argsort(-candidate_scores, kind="stable")
        candidate_index = candidate_index[order]
        candidate_scores = candidate_scores[order]
        if candidate_scores.size > 1 and np.any(candidate_scores[1:] == candidate_scores[:-1]):
            # 同点があるときだけタグ名昇順を足す（同点が無ければ argsort で確定）。
            # 第 3 キーの candidate_index が一意なので並びは完全に決まる。
            names = np.array([self.tags[int(tag_index)].name for tag_index in candidate_index])
            tie_order = np.lexsort((candidate_index, names, -candidate_scores))
            candidate_index = candidate_index[tie_order]
            candidate_scores = candidate_scores[tie_order]
        return candidate_index, candidate_scores

    def _take_within_caps(
        self,
        candidate_index: NDArray[np.intp],
        candidate_scores: NDArray[np.float64],
        category_ids: NDArray[np.intp],
        limit_by_category: NDArray[np.float64],
        hard_cap: int,
    ) -> list[TagPrediction]:
        """並び順に走査し、カテゴリ別上限を飛ばしつつ全体上限で打ち切る（§1.1-6）。"""
        taken: list[TagPrediction] = []
        per_category: dict[int, int] = {}
        for position in range(candidate_index.size):
            if len(taken) >= hard_cap:
                break
            tag_index = int(candidate_index[position])
            category_id = int(category_ids[tag_index])
            used = per_category.get(category_id, 0)
            # 無制限は NaN なので比較は False になり、上限判定が効かない。
            if used >= limit_by_category[category_id]:
                continue
            per_category[category_id] = used + 1
            taken.append(TagPrediction(
                name=self.tags[tag_index].name,
                score=float(candidate_scores[position]),
                category=TagCategory(category_id),
            ))
        return taken

    def _predictions_for_row_reference(
        self,
        scores: NDArray[np.float64],
        threshold_by_category: NDArray[np.float64],
        limit_by_category: NDArray[np.float64],
        hard_cap: int,
        score_floor: float,
    ) -> list[TagPrediction]:
        """改修前（9e21884）の後処理そのもの。NaN を含む行のためだけに残す。

        `sorted()` は NaN キーに対して「比較が常に False」という定義外の並びを作る。
        その並びは NumPy のソートと一致しないため、NaN を含む行ではこの実装へ委譲し、
        改修前後で観測可能な出力が変わる余地を残さない（REQ-1.10）。
        """
        raw_predictions: list[TagPrediction] = []
        for tag_meta, score in zip(self.tags, scores):
            if score < score_floor:
                continue
            category = TagCategory(tag_meta.category)
            if float(score) < threshold_by_category[int(category)]:
                continue
            raw_predictions.append(TagPrediction(
                name=tag_meta.name,
                score=float(score),
                category=category
            ))
        ordered = sorted(raw_predictions, key=lambda pred: (-pred.score, pred.name))
        taken: list[TagPrediction] = []
        per_category: dict[TagCategory, int] = {}
        for prediction in ordered:
            if len(taken) >= hard_cap:
                break
            category = prediction.category
            current = per_category.get(category, 0)
            if current >= limit_by_category[int(category)]:
                continue
            per_category[category] = current + 1
            taken.append(prediction)
        return taken

    def infer_batch(self, images: Sequence[Image.Image], *, thresholds: Mapping[TagCategory, float] | None = None, max_tags: Mapping[TagCategory, int] | None = None) -> list[TagResult]:
        rgb_arrays: list[NDArray[np.uint8]] = []
        background_rgb = self.inference_config.alpha_background_rgb
        for image in images:
            # REQ-A9: 既定は白背景。マニフェストが明示的に null を書いた場合だけ
            # 従来の「alpha を捨てる」変換に倒す。
            if background_rgb is None:
                image = image.convert("RGB")
            else:
                image = flatten_alpha_to_rgb(image, background_rgb)
            rgb_arrays.append(np.asarray(image, dtype=np.uint8))
        batch, extra_inputs = self.prepare_batch_from_rgb_np(rgb_arrays)
        return self.infer_batch_prepared(batch, extra_inputs, thresholds=thresholds, max_tags=max_tags)

    def _output_dtype_reason(self, out_meta) -> str | None:
        """選択出力の dtype が確定していて許容集合外の場合に理由を返す。

        許容するのは float32（tensor(float)）・float16・double・整数・bool。
        メタデータで確定しない場合（属性なし・空文字）は判定しない。
        """
        dtype = getattr(out_meta, "dtype", None) or getattr(out_meta, "type", None)
        if not dtype or not isinstance(dtype, str):
            return None
        name = dtype.strip()
        if name.startswith("tensor(") and name.endswith(")"):
            name = name[len("tensor("):-1]
        allowed = {"float", "float16", "double", "bool"}
        if name in allowed or name.startswith("int") or name.startswith("uint"):
            return None
        return "選択出力の型が推論結果として許容できません"

    def _detect_pipeline_shape(self, inputs) -> str | None:
        """セッション形状等からパイプライン非対応の理由と固定バッチ次元を決める。

        例外は出さない。理由の優先順位は設定構築＞この判定＞出力列数であり、
        呼び出し側は既に理由がある場合に上書きしない。F は主入力の第0次元の
        固定値（正の int）で、複数あって一致しない場合は非対応とする。
        """
        self.input_batch_dim = None
        self._has_unconfigured_session_inputs = False
        cfg = self.inference_config

        def _fixed(value) -> int | None:
            return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None

        if not inputs:
            return "セッション入力がありません"
        main = inputs[0]
        names = [str(getattr(i, "name", "")) for i in inputs]
        generated = list(cfg.extra_inputs) if isinstance(cfg.extra_inputs, (list, tuple)) else []
        # セッション側にだけある生成対象外の入力があるか（後追い非対応化の前提）。
        self._has_unconfigured_session_inputs = any(n not in generated for n in names[1:])

        if str(getattr(main, "name", "")) == "padding_mask":
            return "主入力名が padding_mask です"
        shape = list(getattr(main, "shape", []) or [])
        if len(shape) != 4:
            return "主入力の次元が4次元ではありません"
        if isinstance(cfg.input_size, bool) or not isinstance(cfg.input_size, int) or cfg.input_size <= 0:
            return "inference.input_size が正の整数ではありません"
        if cfg.layout == "nhwc":
            channel_dim, spatial_dims = shape[3], (shape[1], shape[2])
        else:
            channel_dim, spatial_dims = shape[1], (shape[2], shape[3])
        fixed_channel = _fixed(channel_dim)
        if fixed_channel is not None and fixed_channel != 3:
            return "主入力のチャネル次元が固定値で3ではありません"
        for dim in spatial_dims:
            fixed_dim = _fixed(dim)
            if fixed_dim is not None and fixed_dim != cfg.input_size:
                return "主入力の空間次元が固定値で input_size と一致しません"
        dtype = getattr(main, "dtype", None) or getattr(main, "type", None)
        if dtype is not None and dtype != "tensor(float)":
            return "主入力の型が tensor(float) ではありません"

        fixed_batch = _fixed(shape[0])
        if fixed_batch is not None and fixed_batch > 64:
            return "主入力の固定バッチ次元が64を超えています"

        main_name = str(getattr(main, "name", ""))
        for name in generated:
            if name == main_name:
                return "追加入力名が主入力名と一致します"
            if name != "padding_mask":
                return "コードが生成できない追加入力が指定されています"
            if name not in names:
                return "生成する追加入力がセッション入力にありません"
            extra = inputs[names.index(name)]
            eshape = list(getattr(extra, "shape", []) or [])
            extra_fixed = _fixed(eshape[0]) if eshape else None
            if extra_fixed is not None and extra_fixed != fixed_batch:
                return "追加入力のバッチ次元が固定バッチと一致しません"
            if name == "padding_mask":
                edtype = getattr(extra, "dtype", None) or getattr(extra, "type", None)
                if edtype is not None and edtype != "tensor(bool)":
                    return "padding_mask の型が tensor(bool) ではありません"
                if len(eshape) != 3:
                    return "padding_mask の次元が3次元ではありません"
                for dim in eshape[1:]:
                    fixed_dim = _fixed(dim)
                    if fixed_dim is not None and fixed_dim != cfg.input_size:
                        return "padding_mask の形状が input_size と一致しません"

        self.input_batch_dim = fixed_batch
        return None

    def prepare_one(self, image_path) -> PreparedItem:
        """1枚分の読込〜正規化済みテンソルを返す（前処理ワーカー用の純粋な入口）。

        処理順序は現行の直列経路と同一（長パス変換して open → EXIF transpose →
        alpha 合成 → resize → 正規化）で、テンソル本体も現行のバッチ前処理を
        1枚分だけ通すため、直列経路の対応行と一致する。エラーは種別付きで
        値として返し、ログ・会計はコーディネータが行う。段別時間として
        decode / resize / normalize も記録する。
        """
        item = PreparedItem()
        load_start = perf_counter()
        try:
            with Image.open(long_path_str(image_path)) as opened_image:
                image = ImageOps.exif_transpose(opened_image)
                image.load()
                image = image.copy()
        except Exception as e:  # 読込・EXIF の失敗は「画像読込失敗」
            item.load_s = perf_counter() - load_start
            item.decode_s = item.load_s
            item.error_kind = "load"
            item.error = e
            return item
        item.load_s = perf_counter() - load_start
        item.decode_s = item.load_s

        preprocess_start = perf_counter()
        timings: dict[str, float] = {"resize": 0.0, "normalize": 0.0}
        try:
            rgb_start = perf_counter()
            background_rgb = self.inference_config.alpha_background_rgb
            if background_rgb is None:
                rgb_image = image.convert("RGB")
            else:
                rgb_image = flatten_alpha_to_rgb(image, background_rgb)
            rgb_array = np.asarray(rgb_image, dtype=np.uint8)
            rgb_elapsed = perf_counter() - rgb_start
            timings["resize"] = timings.get("resize", 0.0) + rgb_elapsed
            batch, extra_inputs, _resize_s, _normalize_s = self._prepare_batch_with_timings(
                [rgb_array], timings)
            item.tensor = batch[0]
            item.extra_inputs = {name: values[0] for name, values in extra_inputs.items()}
            item.nbytes = int(item.tensor.nbytes + sum(v.nbytes for v in item.extra_inputs.values()))
        except Exception as e:  # alpha 合成・resize・正規化の失敗は「推論失敗」
            item.error_kind = "inference"
            item.error = e
        item.resize_s = float(timings.get("resize", 0.0))
        item.normalize_s = float(timings.get("normalize", 0.0))
        item.preprocess_s = perf_counter() - preprocess_start
        return item

    def _stack_prepared(self, prepared_list):
        """準備済みアイテム列をバッチ配列へ束ねる（固定バッチ時は先頭の複製で詰める）。"""
        items = list(prepared_list)
        if not items:
            raise ValueError("prepared list is empty")
        fixed = getattr(self, "input_batch_dim", None)
        if isinstance(fixed, int) and fixed > 0:
            if len(items) > fixed:
                raise ValueError("prepared batch exceeds the fixed batch dimension")
            while len(items) < fixed:
                items.append(items[0])
        batch = np.stack([item.tensor for item in items], axis=0)
        extras: dict[str, Any] = {}
        for name in items[0].extra_inputs:
            extras[name] = np.stack([item.extra_inputs[name] for item in items], axis=0)
        return batch, extras

    def _run_scores(self, batch, extra_inputs: Mapping[str, Any]):
        """stack 済みバッチを1回実行し、活性化前のスコア行配列を返す。"""
        input_feed: dict[str, Any] = {self.input_name: batch}
        if extra_inputs:
            input_feed.update(extra_inputs)
        outputs = self.session.run([self.output_name], input_feed)  # type: ignore
        return np.asarray(outputs[0], dtype=np.float64)

    def _activate_scores(self, output_array):
        if self.inference_config.output_activation == "none":
            return output_array
        return _sigmoid(output_array)

    def _validate_score_shape(self, scores, expected_rows: int) -> None:
        if scores.ndim != 2:
            raise ValueError(f"expected 2D scores, got shape {scores.shape}")
        if scores.shape[0] != expected_rows:
            raise ValueError(f"score rows {scores.shape[0]} != batch rows {expected_rows}")
        if scores.shape[1] < len(self.tags):
            raise ValueError(f"score columns {scores.shape[1]} < tag count {len(self.tags)}")

    def infer_prepared_scores(self, prepared_list) -> Any:
        """準備済み列の生スコア行（活性化後・閾値前）を float64 配列で返す。

        `infer_prepared` と同じ stack・feed・活性化経路を使い、ダミー詰め行は
        破棄する。余分な列はタグ数まで切り捨てる。形状検証失敗は例外。
        """
        items = list(prepared_list)
        if not items:
            return np.empty((0, len(self.tags)), dtype=np.float64)
        batch, extras = self._stack_prepared(items)
        scores = self._activate_scores(self._run_scores(batch, extras))
        self._validate_score_shape(scores, batch.shape[0])
        scores = np.asarray(scores[:, :len(self.tags)], dtype=np.float64)
        return scores[:len(items)]

    def infer_prepared(self, prepared_list, thresholds=None, max_tags=None, stats=None) -> list[TagResult]:
        """準備済み列を1バッチで推論し、後処理まで終えた結果を返す。

        時間の記録責任はこのメソッド（内側）に一本化する。呼び出し側は
        ``stats['inference_s']`` などを加算しない（二重計上禁止）。

        記録するもの:
          - ``inference_s`` = stack ＋ feed 構築 ＋ session.run
          - ``postprocess_s`` = 活性化 ＋ 選別
          - 段別の ``stack_*`` / ``session_run_*`` / ``activate_*`` / ``select_*``
            （``_s`` / ``_n`` / ``_avg_s`` / ``_max_s``）
          - ``infer_calls``（試行回数。失敗も含む）と ``infer_failed_calls``
          - ``batch_hist`` / ``shape_hist``（実在行とダミー詰めを分ける）
        失敗した呼出しも部分時間を記録してから送出する。
        ダミー詰め行の結果は破棄し、返却件数は入力件数と一致させる。
        """
        results, _scores = self._infer_prepared_impl(
            prepared_list, thresholds, max_tags, stats, with_scores=False)
        return results

    def infer_prepared_with_scores(self, prepared_list, thresholds=None, max_tags=None,
                                   stats=None) -> tuple[list[TagResult], Any]:
        """1 回の推論で TagResult 列と生スコア行の両方を返す（二重推論しない）。

        経路・記録は ``infer_prepared`` と同一で、スコアは
        ``infer_prepared_scores`` と同じ float64 行（活性化後・閾値前、
        ダミー詰め行を除いた ``(入力件数, タグ数)`` のコピー）を返す。
        """
        return self._infer_prepared_impl(
            prepared_list, thresholds, max_tags, stats, with_scores=True)

    def _infer_prepared_impl(self, prepared_list, thresholds, max_tags, stats, *,
                             with_scores: bool):
        items = list(prepared_list)
        if not items:
            empty = np.empty((0, len(self.tags)), dtype=np.float64) if with_scores else None
            return [], empty
        stage = _StageRecorder(stats)
        stage.call()
        n_items = len(items)
        shape_key = None
        padded = 0
        scores_out = None
        current_stage = "stack"
        try:
            # 各段は try/finally で測る。段が途中で失敗しても、その段が使った時間を
            # 段別統計と inference_s / postprocess_s に残す（「失敗時も部分時間を
            # 記録」の宣言どおり）。
            t0 = perf_counter()
            try:
                batch, extras = self._stack_prepared(items)
            finally:
                stage.add("stack", perf_counter() - t0)
            shape_key = _shape_key(batch.shape)
            padded = max(0, int(batch.shape[0]) - n_items)
            current_stage = "session_run"
            t0 = perf_counter()
            try:
                raw_scores = self._run_scores(batch, extras)
            finally:
                stage.add("session_run", perf_counter() - t0)
            current_stage = "validate"
            self._validate_score_shape(raw_scores, batch.shape[0])
            scores = raw_scores[:, :len(self.tags)] if raw_scores.shape[1] > len(self.tags) else raw_scores
            current_stage = "activate"
            t0 = perf_counter()
            try:
                activated = self._activate_scores(scores)
            finally:
                stage.add("activate", perf_counter() - t0)
            current_stage = "select"
            t0 = perf_counter()
            try:
                results = self._postprocess_scores(activated, thresholds, max_tags)
            finally:
                stage.add("select", perf_counter() - t0)
            if with_scores:
                # ダミー詰め行を落とし、float64 のコピーとして返す
                # （infer_prepared_scores と同じ行・同じ形状）。
                scores_out = np.array(activated[:n_items], dtype=np.float64, copy=True)
        except BaseException:
            stage.fail_stage(current_stage)
            stage.finish(ok=False, shape_key=shape_key, real=n_items, padded=padded)
            raise
        stage.finish(ok=True, shape_key=shape_key, real=n_items, padded=padded)
        return results[:n_items], (scores_out if with_scores else None)

    # --- 二段入口（S0/S2 暫定） ------------------------------------------
    def probe_one(self, image_path):
        """ヘッダだけを読む（デコードしない）。S2 の二段入口の 1 段目。"""
        from .budget import probe_image

        return probe_image(image_path)

    def probe_batch(self, image_paths):
        """複数枚のヘッダ確認（順序を保つ）。"""
        return [self.probe_one(path) for path in image_paths]

    def prepare_probed(self, header) -> PreparedItem:
        """ヘッダ確認済みの 1 枚をデコード〜正規化する（二段入口の 2 段目）。

        ヘッダ確認から時間が経っているため、ファイル同一性（サイズ・mtime）を
        確認してからデコードする。失敗は種別付きの値で返し、例外オブジェクトや
        traceback を保持しない（文字列化した情報だけを持つ）。
        """
        item = PreparedItem()
        if getattr(header, "error_kind", None) is not None:
            item.error_kind = "load"
            item.error = RuntimeError(str(getattr(header, "error", "header probe failed")))
            return item
        if not header.identity_ok():
            item.error_kind = "load"
            item.error = RuntimeError(
                "file changed between header probe and decode: "
                f"{getattr(header, 'path', '')}")
            return item
        prepared = self.prepare_one(header.path)
        if prepared.error_kind is not None and prepared.error is not None:
            # 例外オブジェクトを持ち回らず、型とメッセージだけの文字列へ落とす。
            message = f"{type(prepared.error).__name__}: {prepared.error}"
            prepared.error = RuntimeError(message)
        return prepared




    def tag_image_file(self, image_path, thresholds=None, max_tags=None) -> TagResult:
        """ファイル1枚をタグ付けする単体推論の公開形。

        一括経路（prepare_one + infer_prepared）と同一の前処理を通す:
        EXIF補正あり、alpha合成・resize・正規化はモデル設定どおり。
        ファイルは前処理内で閉じ、遅延デコードを持ち出さない。
        非対応モデルでは RuntimeError（理由文字列つき）を上げる。
        読込失敗は元の例外をそのまま上げ、推論失敗も例外のまま伝播する
        （一括経路のページ単位error化は呼び出し側の責務）。
        低レベルな infer_batch は EXIF補正をしない点で意味論が異なるため、
        ファイル単位の利用ではこちらを使うこと。
        """
        if getattr(self, "unsupported_reason", None):
            raise RuntimeError(self.unsupported_reason)
        item = self.prepare_one(image_path)
        if item.error_kind is not None:
            raise item.error if item.error is not None else RuntimeError(
                f"failed to prepare image: {image_path}")
        return self.infer_prepared(
            [item], thresholds=thresholds, max_tags=max_tags)[0]

_INFERENCE_ACTIVATIONS = ("sigmoid", "none")
_INFERENCE_LAYOUTS = ("nchw", "nhwc")
_INFERENCE_CHANNEL_ORDERS = ("rgb", "bgr")
_NORMALIZE_VECTOR_LENGTH = 3


def _validated_choice(value: Any, allowed: tuple[str, ...], *, key: str) -> str:
    """model_config.json の列挙値を検証する（REQ-A3(b)）。

    activation のタイプミスで二重 sigmoid、未知 layout が nchw 扱い、未知 channel が
    rgb 扱いになるのを防ぐ。`build_captioner_config` の検証と同じ方針。
    """
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"inference.{key} must be one of {list(allowed)}, got {value!r}")
    return value


def _validated_normalize_vector(value: Any, *, key: str) -> tuple[float, float, float] | None:
    """正規化用の3要素ベクトルであることを検証する（REQ-A3(b)）。

    None は「このモデルは正規化しない」という明示指定として従来どおり許す。
    """
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"inference.{key} must be a list of 3 numbers, got {value!r}")
    if len(value) != _NORMALIZE_VECTOR_LENGTH:
        raise ValueError(
            f"inference.{key} must have exactly {_NORMALIZE_VECTOR_LENGTH} elements, got {len(value)}"
        )
    if not all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value):
        raise ValueError(f"inference.{key} must contain only numbers, got {value!r}")
    return tuple(value)  # type: ignore[return-value]


def build_inference_config(model_config: dict[str, Any]) -> InferenceConfig:
    """
    Builds an InferenceConfig from a model_config.json dict's "inference"/"tags_csv"
    blocks. Any key missing from the dict falls back to InferenceConfig's own
    (PixAI-matching) default, so a partially-specified model_config.json is safe.

    パイプライン対応の検証は tuple() 変換前に行う。対象項目
    （input_size / extra_inputs / pad_color_rgb / alpha_background_rgb /
    normalize_mean / normalize_std / rescale_to_unit / output_name_hint /
    resampling / max_batch）が不正な場合は例外にせず、安全な既定値へ
    置き換えて unsupported_reason へ最初の理由だけを保持する
    （非対応モデルとして扱う）。要素数不正や型・bool 不正など現行どおり
    例外にする項目は従来の検証をそのまま通す。

    - ``resampling`` は ``resampling_filter`` の表と同じ許容集合
      （nearest / bilinear / bicubic / lanczos / box / hamming、大小文字と前後空白は
      正規化して検証）だけを受け付ける。有効値は設定の生の文字列のまま保持する。
      未知の値は黙って lanczos に倒さず理由を残す。
    - ``max_batch`` は正の整数（全 provider 分類に適用）または
      ``{"gpu": n, "cpu": n}`` の対応表（指定した分類だけ上限）。値は
      ``InferenceConfig.max_batch`` へ正規化タプルで入る。キー省略時は上限なし
      （既存 config は従来挙動のまま）。空の対応表 ``{}`` も上限なしとして受理する。
      キーが存在して値が null の場合は不正として理由を残す（省略とは区別する）。
    """
    inference = config_mapping(model_config, "inference")
    tags_csv = config_mapping(model_config, "tags_csv")
    defaults = InferenceConfig()
    reasons: list[str] = []

    def _color_or_none(value, valid_default):
        """None はそのまま（呼び出し側で意味を決める）、不正な色は既定値＋理由。"""
        if value is None:
            return None
        if (
            isinstance(value, (list, tuple))
            and len(value) == 3
            and all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255 for c in value)
        ):
            return tuple(value)
        reasons.append("inference の色指定が不正です")
        return valid_default

    raw_input_size = inference.get("input_size", defaults.input_size)
    if isinstance(raw_input_size, bool) or not isinstance(raw_input_size, int) or raw_input_size <= 0:
        input_size = defaults.input_size
        reasons.append("inference.input_size が正の整数ではありません")
    else:
        input_size = raw_input_size

    raw_extra = inference.get("extra_inputs", list(defaults.extra_inputs))
    if not isinstance(raw_extra, (list, tuple)) or not all(isinstance(x, str) for x in raw_extra):
        extra_inputs = defaults.extra_inputs
        reasons.append("inference.extra_inputs が文字列の一覧ではありません")
    else:
        extra_inputs = tuple(raw_extra)

    pad_color = _color_or_none(inference.get("pad_color_rgb"), (0, 0, 0))
    if pad_color is None:
        pad_color = defaults.pad_color_rgb

    alpha_background = _color_or_none(
        inference.get("alpha_background_rgb", defaults.alpha_background_rgb), (255, 255, 255)
    )

    # 正規化ベクトルの型・要素数の不正は現行どおり例外。非有限・std 非正だけを
    # 非対応として保持し、正規化なし（両方 None）へ倒す。片方だけ None は許容する。
    normalize_mean = _validated_normalize_vector(
        inference.get("normalize_mean", defaults.normalize_mean), key="normalize_mean")
    normalize_std = _validated_normalize_vector(
        inference.get("normalize_std", defaults.normalize_std), key="normalize_std")
    if (
        (normalize_mean is not None and not all(math.isfinite(float(x)) for x in normalize_mean))
        or (normalize_std is not None
            and (not all(math.isfinite(float(x)) for x in normalize_std) or any(float(x) <= 0 for x in normalize_std)))
    ):
        reasons.append("inference.normalize_mean/normalize_std が不正です")
        normalize_mean = None
        normalize_std = None

    raw_rescale = inference.get("rescale_to_unit", defaults.rescale_to_unit)
    if not isinstance(raw_rescale, bool):
        rescale_to_unit = True
        reasons.append("inference.rescale_to_unit が真偽値ではありません")
    else:
        rescale_to_unit = raw_rescale

    raw_hint = inference.get("output_name", defaults.output_name_hint)
    if raw_hint is not None and not isinstance(raw_hint, str):
        output_name_hint = None
        reasons.append("inference.output_name が文字列ではありません")
    else:
        output_name_hint = raw_hint

    raw_resampling = inference.get("resampling", defaults.resampling)
    if isinstance(raw_resampling, str) and raw_resampling.strip().lower() in _RESAMPLING_NAMES:
        # 検証は正規化した名前で行うが、保持する値は設定の生の文字列のまま
        # （大文字・前後空白付きの有効値でも、従来どおり値と挙動は変わらない）。
        resampling = raw_resampling
    else:
        resampling = defaults.resampling
        reasons.append("inference.resampling が未知の値です")

    if "max_batch" not in inference:
        # キー省略 = 上限なし（既存 config の挙動）。
        max_batch: tuple[tuple[str, int], ...] = ()
    else:
        # キーが存在する場合は値も検証する（明示的な null は不正。省略と区別する）。
        parsed_max_batch = _validated_max_batch(inference.get("max_batch"))
        if parsed_max_batch is None:
            max_batch = ()
            reasons.append(
                'inference.max_batch が正の整数または {"gpu": n, "cpu": n} ではありません')
        else:
            max_batch = parsed_max_batch

    return InferenceConfig(
        input_size=input_size,
        layout=_validated_choice(inference.get("layout", defaults.layout), _INFERENCE_LAYOUTS, key="layout"),
        channel_order=_validated_choice(
            inference.get("channel_order", defaults.channel_order),
            _INFERENCE_CHANNEL_ORDERS,
            key="channel_order",
        ),
        rescale_to_unit=rescale_to_unit,
        pad_color_rgb=pad_color,  # type: ignore[arg-type]
        resampling=resampling,
        alpha_background_rgb=alpha_background,  # type: ignore[arg-type]
        normalize_mean=normalize_mean,
        normalize_std=normalize_std,
        extra_inputs=extra_inputs,
        output_name_hint=output_name_hint,
        output_activation=_validated_choice(
            inference.get("output_activation", defaults.output_activation),
            _INFERENCE_ACTIVATIONS,
            key="output_activation",
        ),
        tags_csv_format=tags_csv.get("format", defaults.tags_csv_format),
        unsupported_reason=reasons[0] if reasons else None,
        max_batch=max_batch,
    )


# inference.max_batch が取り得る provider 分類（classify_provider の戻り値と同一）。
_MAX_BATCH_CLASSES: tuple[str, ...] = ("gpu", "cpu")


def _validated_max_batch(raw: Any) -> tuple[tuple[str, int], ...] | None:
    """inference.max_batch を正規化する（不正なら None。理由は呼び出し側が残す）。

    - 正の整数（bool を除く）: すべての provider 分類へ同じ上限を適用。
    - Mapping: キーは ``"gpu"`` / ``"cpu"`` のみ、値は正の整数。指定した分類だけ上限。
    - 空の Mapping は「上限なし」（空タプル）。
    - None を含むその他の型は不正（None を返す。理由は呼び出し側が残す）。
    """
    def _cap(value: Any) -> int | None:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            return None
        return value

    if isinstance(raw, Mapping):
        pairs: list[tuple[str, int]] = []
        for key, value in raw.items():
            if not isinstance(key, str) or key not in _MAX_BATCH_CLASSES:
                return None
            cap = _cap(value)
            if cap is None:
                return None
            pairs.append((key, cap))
        return tuple(sorted(pairs))
    cap = _cap(raw)
    if cap is None:
        return None
    return tuple((name, cap) for name in sorted(_MAX_BATCH_CLASSES))


def _max_batch_for_provider(max_batch: Any, provider_class: str) -> int | None:
    """InferenceConfig.max_batch から provider 分類に該当する上限を引く（無ければ None）。"""
    if not isinstance(max_batch, (tuple, list)):
        return None
    for item in max_batch:
        try:
            name, cap = item
        except (TypeError, ValueError):
            continue
        if (name == provider_class and isinstance(cap, int)
                and not isinstance(cap, bool) and cap > 0):
            return cap
    return None


# モデル切替時のカテゴリ別シード規則（旧 ModelModeController の純粋部）。
# GUI コントローラと計測スクリプトで共有するため、Qt や設定オブジェクトに
# 依存しない純粋関数としてここに置く。計測時は全カテゴリ未 touched の前提で使う。
_FALLBACK_THRESHOLDS = {"general": 0.40,
                        "character": DEFAULT_CHARACTER_THRESHOLD,
                        "rating": 0.50,
                        "copyright": 0.50, "style": 0.50, "artist": 0.50, "meta": 0.50,
                        "model": 0.50, "quality": 0.50, "year": 0.50}
_FALLBACK_LIMITS = {"general": 55, "character": 1, "rating": 0, "copyright": 0, "style": 0,
                    "artist": 0, "meta": 0, "model": 0, "quality": 0, "year": 0}


def model_default_threshold(ui_cfg: dict, category: str) -> float:
    explicit = ui_cfg.get("default_thresholds", {}).get(category)
    if explicit is not None:
        return float(explicit)
    if category == "general":
        return float(ui_cfg.get("default_threshold", _FALLBACK_THRESHOLDS["general"]))
    if category == "character":
        return float(ui_cfg.get("default_character_threshold",
                                ui_cfg.get("default_threshold", _FALLBACK_THRESHOLDS["character"])))
    return float(ui_cfg.get("default_threshold", _FALLBACK_THRESHOLDS.get(category, 0.50)))


def model_default_limit(ui_cfg: dict, category: str) -> int:
    explicit = ui_cfg.get("default_limits", {}).get(category)
    if explicit is not None:
        return int(explicit)
    return int(_FALLBACK_LIMITS.get(category, 0))


def seed_thresholds_limits(ui_cfg: dict, categories=None, *, as_enum: bool = False):
    """モデルの宣言カテゴリについて、カテゴリ別 thresholds/limits のシード値を返す。

    as_enum=True の場合は TagCategory キーで返す。戻り値は遮断済み
    （全カテゴリ1.1/上限0を基に宣言分だけシード）で、そのまま推論へ
    渡せる形にする。as_enum=False（文字列キー）はアプリ設定への反映用で、
    推論へそのまま渡す用途には使わないこと（未宣言カテゴリが漏れる）。
    """
    cats = list(ui_cfg.get("categories", ["general", "character"])) if categories is None else list(categories)
    thresholds: dict = {}
    limits: dict = {}
    if as_enum:
        thresholds = {cat: 1.1 for cat in TagCategory}
        limits = {cat: 0 for cat in TagCategory}
    else:
        # 文字列キー形も遮断済みで返す（そのまま推論へ渡しても漏れない）。
        thresholds = {name: 1.1 for name in CATEGORY_NAME_TO_ENUM}
        limits = {name: 0 for name in CATEGORY_NAME_TO_ENUM}
    for category in cats:
        if not isinstance(category, str):
            continue
        key = CATEGORY_NAME_TO_ENUM.get(category) if as_enum else category
        if as_enum and key is None:
            continue
        thresholds[key] = model_default_threshold(ui_cfg, category)
        limits[key] = model_default_limit(ui_cfg, category)
    return thresholds, limits


def thresholds_limits_for_tagger(ui_cfg: dict, user_thresholds=None, user_limits=None):
    """宣言カテゴリだけを有効化し、他は遮断した TagCategory キーの閾値/上限を作る。

    user_thresholds/user_limits は文字列キーでも TagCategory キーでもよい
    （seed_thresholds_limits の戻り値をそのまま渡せる）。未宣言カテゴリは
    閾値1.1・上限0で遮断する（渡さないと一般閾値へ落ちて無言で漏れるため）。
    """
    def _get(mapping, name, cat):
        # 推論側（``_threshold_vector`` / ``_limit_vector``）と同じ規則:
        # 別名キーが両方あるときは enum / int スロットを優先する。
        if not mapping:
            return None
        if cat in mapping:
            return mapping[cat]
        if name in mapping:
            return mapping[name]
        return None

    thresholds: dict[TagCategory, float] = {cat: 1.1 for cat in TagCategory}
    limits: dict[TagCategory, int] = {cat: 0 for cat in TagCategory}
    for name in ui_cfg.get("categories", ["general", "character"]):
        cat = CATEGORY_NAME_TO_ENUM.get(name) if isinstance(name, str) else None
        if cat is None:
            continue
        tv = _get(user_thresholds, name, cat)
        if tv is not None:
            thresholds[cat] = float(tv)
        lv = _get(user_limits, name, cat)
        if lv is not None:
            limits[cat] = int(lv)
    return thresholds, limits

def filter_tags_by_solo_rule(
    tag_result: TagResult,
    tagger: OnnxTagger,
    enable_solo_limit: bool
) -> tuple[list[TagPrediction], set[str]]:
    """
    if solo tag is available.    
    Returns:
        (final_tags, all_series_tags)
    """
    general_tags = [pred for pred in tag_result.tags if pred.category == TagCategory.GENERAL]
    character_tags = [pred for pred in tag_result.tags if pred.category == TagCategory.CHARACTER]
    # Everything else (rating / copyright / style / artist / meta / model / quality / year) is
    # untouched by the solo rule - it only ever trims character tags. Dropping these here
    # would make the per-category thresholds / max-tag limits have no effect on output.
    other_tags = [pred for pred in tag_result.tags
                  if pred.category not in (TagCategory.GENERAL, TagCategory.CHARACTER)]
    solo_tag_found = any(pred.name.lower() == "solo" for pred in general_tags)
    all_series_tags: set[str] = set()
    final_tags: list[TagPrediction]

    # if solo tag is available, and a character tag exists
    if enable_solo_limit and solo_tag_found and character_tags:
        # Only keep the character tag with the highest score.
        character_tags.sort(key=lambda pred: pred.score, reverse=True)
        best_character_tag = character_tags[0]

        # get series tags from the best character tag
        char_meta = tagger.tag_meta_lookup.get(best_character_tag.name)
        if char_meta and char_meta.ips:
            all_series_tags.update(char_meta.ips)

        final_tags = general_tags + [best_character_tag] + other_tags
    else:
        # if solo tag not found
        for char_pred in character_tags:
            char_meta = tagger.tag_meta_lookup.get(char_pred.name)
            if char_meta and char_meta.ips:
                all_series_tags.update(char_meta.ips)

        final_tags = general_tags + character_tags + other_tags

    return final_tags, all_series_tags

