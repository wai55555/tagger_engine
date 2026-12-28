"""Florence-2 captioner: config validation, manifest file resolution and CPU inference.

ImageTaggerGUI の ``src/caption_core.py`` が持っていた captioner 実装
（``CaptionerConfig`` / ``build_captioner_config`` / ``Florence2Captioner``）を
ライブラリ側へ移したもの。画像列の反復・出力ファイル操作・進捗/停止 UI は
利用側の責務のままで、ここは 1 枚単位の入口（``generate``）だけを提供する。

provider は **CPU のみ**（``CPUExecutionProvider`` 固定）。量子化 Florence-2 は
CUDA でも動くが、実測では CPU より遅く VRAM も増え、caption 内容も CPU と
異なる（詳細は README の対応表を参照）。DirectML は未検証。

``tokenizers`` は optional extra（``tagger_engine[captioner]``）で、import 時には
読み込まない。モデル資産は同梱せず、利用側が配置したディレクトリを読む。
"""
from __future__ import annotations

import contextlib
import copy
import importlib
import importlib.util
import json
import math
import os
import stat
import struct
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, NoReturn

from .core import _RESAMPLING_NAMES as _CORE_RESAMPLING_NAMES
from .core import (
    DEFAULT_ALPHA_BACKGROUND_RGB,
    Image,
    ImageOps,
    _normalize_np_chw,
    _normalize_onnx_threads,
    flatten_alpha_to_rgb,
    log_dbg,
    make_cpu_session_options,
    np,
    resampling_filter,
)
from .providers import (
    _capture_prepare_identity,
    _load_ort,
    _ort_loaded,
    _prepared_ok_state,
    _prepared_safe_state,
    _restore_prepare_identity,
    prepare_failure_reason,
    prepare_runtime,
)
from .registry import ModelEntry, config_mapping, get_model_entry

# captioner の 4 セッション（役割名）。既存アプリの固定配置と同じ順序・同じ既定名。
_CAPTIONER_ROLES: tuple[str, ...] = (
    "vision_encoder",
    "embed_tokens",
    "encoder_model",
    "decoder_model_merged",
)
_DEFAULT_ONNX_NAMES: dict[str, str] = {
    role: f"onnx/{role}_quantized.onnx" for role in _CAPTIONER_ROLES
}
_DEFAULT_TOKENIZER_NAME = "tokenizer.json"
_INT64_MAX = (1 << 63) - 1
_ALLOWED_RESAMPLING = frozenset(_CORE_RESAMPLING_NAMES)
_PREPROCESSOR_CONFIG_MAX_BYTES = 64 * 1024
_KV_SUFFIXES = ("decoder.key", "decoder.value", "encoder.key", "encoder.value")
_KV_INDEX_MAX_DIGITS = 6
_MAX_IMAGE_SIZE = 2048
_MAX_NEW_TOKENS = 4096
_MAX_DECODER_LAYERS = 1_000_000
_MAX_DECODER_ATTENTION_HEADS = 4096
_MAX_DECODER_HEAD_DIM = 4096
_MAX_DECODER_HIDDEN_DIM = 16384
_MAX_DECODER_KV_ELEMENTS = 4_194_304
_MAX_DISPLAY_NAME_LENGTH = 100
_MAX_EXCEPTION_MESSAGE_LENGTH = 500
_MAX_PATH_DISPLAY_LENGTH = 200
_MAX_TOKENIZER_VOCAB_SIZE = 10_000_000
_DYNAMIC_DIM = "dynamic"
_POSITIVE_DIM = "positive"
_CAPTIONER_CONFIG_KEYS = frozenset({
    "image_size",
    "normalize_mean",
    "normalize_std",
    "image_seq_length",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "decoder_start_token_id",
    "max_new_tokens",
    "decoder_layers",
    "decoder_attention_heads",
    "decoder_head_dim",
    "d_model",
    "tasks",
    "default_task",
})


def _default_get_string(section: str, key: str, **kwargs: Any) -> str:
    return str(key)


def _safe_str(value: Any) -> str:
    """例外を漏らさず文字列化する（壊れた __str__ でも診断を落とさない）。"""
    if type(value) is str:
        return value
    text = "<unprintable>"
    with contextlib.suppress(Exception):
        text = value if isinstance(value, str) else str(value)
    return text


def _truncate_name(name: Any, limit: int = _MAX_DISPLAY_NAME_LENGTH) -> str:
    """表示名を制御文字 escape つきで limit 文字以内に切り詰める。

    入力全体を走査・escape してから切るのではなく、上限に達するまでだけを
    走査する（巨大な入力でも走査量と確保量を有界に保つ）。
    """
    if limit <= 0:
        return ""
    text = _safe_str(name)
    text_len = len(text)
    pieces: list[str] = []
    used = 0
    index = 0
    truncated = False
    while index < text_len:
        ch = text[index]
        escaped = ch if ch.isprintable() else ch.encode("unicode_escape").decode("ascii")
        piece_len = len(escaped)
        if used + piece_len > limit:
            truncated = True
            break
        pieces.append(escaped)
        used += piece_len
        index += 1
    result = "".join(pieces)
    if not truncated or limit <= 3:
        return result
    return result[: limit - 3] + "..."


def _format_dim_value(value: Any) -> str:
    """次元・語彙サイズを有界に文字列化する（巨大 int の str 制限を避ける）。"""
    if isinstance(value, int) and not isinstance(value, bool):
        bits = 0
        with contextlib.suppress(Exception):
            bits = value.bit_length()
        if bits > 128:
            return "<large>"
    return _truncate_name(value, 40)


def _type_name(value: Any) -> str:
    """オブジェクトの型名を切り詰めて返す（長大な動的クラス名でも有界）。"""
    cls = value if isinstance(value, type) else type(value)
    name: Any = None
    with contextlib.suppress(Exception):
        name = getattr(cls, "__name__", None)
    if not isinstance(name, str) or not name:
        name = "exception" if isinstance(value, BaseException) else "object"
    return _truncate_name(name)


def _format_exception(
    error: BaseException, limit: int = _MAX_EXCEPTION_MESSAGE_LENGTH,
) -> str:
    detail = _safe_str(error)
    return f"{_type_name(error)}: {_truncate_name(detail, limit)}"


def _raise_invalid_path(field: str) -> NoReturn:
    raise ValueError(f"captioner {field} must be a path")


def _path_from_value(value: Any, field: str) -> Path:
    """引数パスを検証して Path にする（bytes を返す PathLike も拒否）。"""
    if not isinstance(value, (str, os.PathLike)):
        _raise_invalid_path(field)
    fs_value: Any = None
    with contextlib.suppress(Exception):
        fs_value = os.fspath(value)
    if not isinstance(fs_value, str) or not fs_value.strip():
        raise ValueError(f"captioner {field} must be a path (non-empty string)")
    return Path(fs_value)


def _inode_key(file_st: Any) -> tuple[int, int] | None:
    """inode 同一判定に使うキー。st_ino==0 の FS では判定しない。"""
    inode = getattr(file_st, "st_ino", 0)
    dev = getattr(file_st, "st_dev", 0)
    if (isinstance(inode, bool) or not isinstance(inode, int) or inode <= 0
            or isinstance(dev, bool) or not isinstance(dev, int)):
        return None
    return (dev, inode)


def _bounded_localized(
    get_string: Callable[..., str], section: str, key: str, *,
    limit: int = _MAX_DISPLAY_NAME_LENGTH, **kwargs: Any,
) -> str:
    """get_string の例外・非文字列・巨大／改行文字を診断側で有界化する。"""
    text: Any = None
    with contextlib.suppress(Exception):
        text = get_string(section, key, **kwargs)
    if text is None:
        text = _default_get_string(section, key, **kwargs)
    return _truncate_name(_safe_str(text), limit)


def _summarize_names(names: list[str], limit: int = 5) -> str:
    shown = [_truncate_name(name) for name in names[:limit]]
    if len(names) <= limit:
        return ", ".join(shown)
    return f"{', '.join(shown)} (+{len(names) - limit} more)"


def _module_installed(name: str) -> bool:
    """import せずにトップレベルモジュールの存在を調べる。"""
    try:
        if sys.modules.get(name) is not None:
            return True
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _ort_import_failure() -> str:
    """ORT の import 失敗理由を文字列で返す（失敗済みの再試行時のみ呼ぶ）。"""
    try:
        importlib.import_module("onnxruntime")
    except Exception as e:  # noqa: BLE001 - import は任意の例外を投げ得る
        return _format_exception(e)
    return "onnxruntime could not be loaded in this process"


def _require_integer(value: Any, field: str) -> int:
    """整数だけを通す（bool・float の暗黙切り捨てを拒否する）。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"captioner {field} must be an integer")  # noqa: TRY004 - 設定不正は ValueError に統一
    return value


def _normalize_triple(value: Any, field: str, *, nonzero: bool) -> tuple[float, float, float]:
    """長さ 3 の有限数からなる正規化パラメータを検証する。"""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"captioner {field} must be a list of three finite numbers")
    numbers: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(  # noqa: TRY004 - 設定不正は ValueError に統一
                f"captioner {field} must be a list of three finite numbers")
        try:
            number = float(item)
        except OverflowError:
            raise ValueError(
                f"captioner {field} must be a list of three finite numbers") from None
        if not math.isfinite(number):
            raise ValueError(f"captioner {field} must be a list of three finite numbers")
        try:
            float32 = struct.unpack("<f", struct.pack("<f", number))[0]
        except (OverflowError, struct.error):
            float32 = math.inf
        if not math.isfinite(float32):
            raise ValueError(f"captioner {field} must remain finite in float32")
        if nonzero and float32 == 0.0:
            raise ValueError(f"captioner {field} values must be non-zero")
        numbers.append(number)
    return (numbers[0], numbers[1], numbers[2])


def _float32_or_inf(value: float) -> float:
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error):
        return math.inf


def _validate_normalization_range(
    normalize_mean: tuple[float, float, float],
    normalize_std: tuple[float, float, float],
) -> None:
    """x in [0, 1] の float32 正規化結果が有限になることを確認する。"""
    for channel in range(3):
        mean = _float32_or_inf(float(normalize_mean[channel]))
        std = _float32_or_inf(float(normalize_std[channel]))
        if not math.isfinite(mean) or not math.isfinite(std) or std == 0.0:
            raise ValueError(
                "captioner normalize_mean/normalize_std must be finite and non-zero in float32")
        for x in (0.0, 1.0):
            numerator = _float32_or_inf(x - mean)
            quotient = _float32_or_inf(numerator / abs(std))
            if not math.isfinite(numerator) or not math.isfinite(quotient):
                raise ValueError(
                    "captioner normalize_mean/normalize_std would produce "
                    "non-finite float32 output")


class _FrozenDict(dict):
    """読み取り専用の dict（frozen dataclass の tasks を外から変更させない）。"""

    def _readonly(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError("captioner config is frozen; tasks cannot be modified")

    def __setitem__(self, key: Any, value: Any) -> None:
        self._readonly()

    def __delitem__(self, key: Any) -> None:
        self._readonly()

    def clear(self) -> None:
        self._readonly()

    def pop(self, *args: Any) -> Any:
        return self._readonly()

    def popitem(self) -> tuple[Any, Any]:
        return self._readonly()

    def setdefault(self, *args: Any) -> Any:
        return self._readonly()

    def update(self, *args: Any, **kwargs: Any) -> None:
        self._readonly()

    __ior__ = _readonly

    def __copy__(self) -> _FrozenDict:
        return _FrozenDict(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> _FrozenDict:
        return _FrozenDict({
            copy.deepcopy(key, memo): copy.deepcopy(value, memo)
            for key, value in self.items()
        })

    def __reduce__(self):
        return (_FrozenDict, (dict(self),))


@dataclass(frozen=True)
class CaptionerConfig:
    """captioner の設定値。model_dir は Path 必須。構築時に消費フィールドを検証し不正値は ValueError。"""

    model_dir: Path
    image_size: int = 768
    normalize_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    image_seq_length: int = 577
    bos_token_id: int = 0
    eos_token_id: int = 2
    pad_token_id: int = 1
    decoder_start_token_id: int = 2
    max_new_tokens: int = 200
    # Florence-2-base defaults. Custom captioner manifests can override these for
    # decoder graphs with a different KV-cache layout.
    decoder_layers: int = 6
    decoder_attention_heads: int = 12
    decoder_head_dim: int = 64
    tasks: dict[str, str] = field(default_factory=dict)
    default_task: str = "MORE_DETAILED_CAPTION"
    # 配置済み preprocessor_config.json の `resample` から決める補間方式。
    # ファイルが無い場合の既定は Florence2ImageProcessor と同じ BILINEAR。
    resampling: str = "bilinear"

    def __post_init__(self) -> None:
        if not isinstance(self.model_dir, Path):
            raise ValueError(  # noqa: TRY004 - 設定不正は ValueError に統一
                "captioner model_dir must be a pathlib.Path")
        decoder_layers = _require_integer(self.decoder_layers, "decoder_layers")
        attention_heads = _require_integer(
            self.decoder_attention_heads, "decoder_attention_heads")
        if decoder_layers <= 0 or attention_heads <= 0:
            raise ValueError("captioner decoder_layers and decoder_attention_heads must be positive")
        if decoder_layers > _MAX_DECODER_LAYERS:
            raise ValueError(f"captioner decoder_layers must be at most {_MAX_DECODER_LAYERS}")
        if attention_heads > _MAX_DECODER_ATTENTION_HEADS:
            raise ValueError(
                "captioner decoder_attention_heads must be at most "
                f"{_MAX_DECODER_ATTENTION_HEADS}")
        head_dim = _require_integer(self.decoder_head_dim, "decoder_head_dim")
        if head_dim <= 0:
            raise ValueError("captioner decoder_head_dim must be positive")
        if head_dim > _MAX_DECODER_HEAD_DIM:
            raise ValueError(f"captioner decoder_head_dim must be at most {_MAX_DECODER_HEAD_DIM}")
        if attention_heads * head_dim > _MAX_DECODER_HIDDEN_DIM:
            raise ValueError(
                "captioner decoder_attention_heads * decoder_head_dim must be at most "
                f"{_MAX_DECODER_HIDDEN_DIM}")
        if decoder_layers * attention_heads * head_dim > _MAX_DECODER_KV_ELEMENTS:
            raise ValueError(
                "captioner decoder_layers * decoder_attention_heads * decoder_head_dim "
                f"must be at most {_MAX_DECODER_KV_ELEMENTS}")
        image_size = _require_integer(self.image_size, "image_size")
        if image_size <= 0:
            raise ValueError("captioner image_size must be positive")
        if image_size > _MAX_IMAGE_SIZE:
            raise ValueError(f"captioner image_size must be at most {_MAX_IMAGE_SIZE}")
        max_new_tokens = _require_integer(self.max_new_tokens, "max_new_tokens")
        if max_new_tokens <= 0:
            raise ValueError("captioner max_new_tokens must be positive")
        if max_new_tokens > _MAX_NEW_TOKENS:
            raise ValueError(f"captioner max_new_tokens must be at most {_MAX_NEW_TOKENS}")
        normalize_mean = _normalize_triple(
            self.normalize_mean, "normalize_mean", nonzero=False)
        normalize_std = _normalize_triple(
            self.normalize_std, "normalize_std", nonzero=True)
        _validate_normalization_range(normalize_mean, normalize_std)
        object.__setattr__(self, "normalize_mean", normalize_mean)
        object.__setattr__(self, "normalize_std", normalize_std)
        eos_token_id = _require_integer(self.eos_token_id, "eos_token_id")
        if eos_token_id < 0:
            raise ValueError("captioner eos_token_id must be non-negative")
        if eos_token_id > _INT64_MAX:
            raise ValueError("captioner eos_token_id must fit in a signed 64-bit integer")
        decoder_start_token_id = _require_integer(
            self.decoder_start_token_id, "decoder_start_token_id")
        if decoder_start_token_id < 0:
            raise ValueError("captioner decoder_start_token_id must be non-negative")
        if decoder_start_token_id > _INT64_MAX:
            raise ValueError(
                "captioner decoder_start_token_id must fit in a signed 64-bit integer")
        tasks = self.tasks
        if not isinstance(tasks, dict):
            raise ValueError(  # noqa: TRY004 - 設定不正は ValueError に統一
                "captioner tasks must be an object mapping task names to prompt strings")
        for task_key, task_prompt in tasks.items():
            if not isinstance(task_key, str) or not isinstance(task_prompt, str):
                raise ValueError(  # noqa: TRY004 - 設定不正は ValueError に統一
                    "captioner tasks must be an object mapping task names to prompt strings")
            if not task_prompt.strip():
                raise ValueError("captioner tasks prompts must be non-empty strings")
        object.__setattr__(self, "tasks", _FrozenDict(tasks))
        if not isinstance(self.default_task, str):
            raise ValueError("captioner default_task must be a string")  # noqa: TRY004 - 設定不正は ValueError に統一
        if not isinstance(self.resampling, str):
            raise ValueError(  # noqa: TRY004 - 設定不正は ValueError に統一
                "captioner resampling must be one of "
                + ", ".join(sorted(_ALLOWED_RESAMPLING)))
        if self.resampling.strip().lower() not in _ALLOWED_RESAMPLING:
            raise ValueError(
                "captioner resampling must be one of " + ", ".join(sorted(_ALLOWED_RESAMPLING)))

    def __hash__(self) -> int:
        # 未検証フィールド（image_seq_length / bos_token_id / pad_token_id）は
        # 任意値が入り得るため hash 対象に含めない（検証済みフィールドだけを使う）。
        return hash((
            self.model_dir,
            self.image_size,
            self.normalize_mean,
            self.normalize_std,
            self.eos_token_id,
            self.decoder_start_token_id,
            self.max_new_tokens,
            self.decoder_layers,
            self.decoder_attention_heads,
            self.decoder_head_dim,
            tuple(sorted(self.tasks.items())),
            self.default_task,
            self.resampling,
        ))


# torchvision / transformers の PILImageResampling と同じ並び。preprocessor_config.json は
# この整数で `resample` を書く。
_PIL_RESAMPLE_NAMES = {
    0: "nearest",
    1: "lanczos",
    2: "bilinear",
    3: "bicubic",
    4: "box",
    5: "hamming",
}


def _read_preprocessor_resampling(model_dir: Path) -> str:
    """配置済み preprocessor_config.json の補間方式を返す。

    Florence-2 の参照実装（Florence2ImageProcessor）の既定は BILINEAR。ファイルが
    無い・大きすぎる・読めない・値が想定外の場合はこの既定へ倒す。
    generation_config.json は読まない（max_new_tokens は model_config.json の
    captioner 節が正本）。
    """
    path = model_dir / "preprocessor_config.json"
    path_label = _truncate_name(path.name)
    try:
        st = path.stat()
    except OSError:
        log_dbg(f"captioner: {path_label} not found or unreadable; using BILINEAR resampling (Florence-2 default).")
        return "bilinear"
    if not stat.S_ISREG(st.st_mode):
        log_dbg(
            f"captioner: {path_label} is not a regular file; using BILINEAR resampling.")
        return "bilinear"
    if st.st_size > _PREPROCESSOR_CONFIG_MAX_BYTES:
        log_dbg(
            f"captioner: {path_label} is too large ({st.st_size} bytes > "
            f"{_PREPROCESSOR_CONFIG_MAX_BYTES}); using BILINEAR resampling.")
        return "bilinear"
    open_flags = (os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
                  | getattr(os, "O_BINARY", 0))
    try:
        fd = os.open(path, open_flags)
    except OSError as e:
        log_dbg(
            f"captioner: could not open {path_label} ({_format_exception(e)}); "
            "using BILINEAR resampling.")
        return "bilinear"
    try:
        try:
            opened_st = os.fstat(fd)
        except OSError as e:
            log_dbg(
                f"captioner: could not stat opened {path_label} "
                f"({_format_exception(e)}); using BILINEAR resampling.")
            return "bilinear"
        if not stat.S_ISREG(opened_st.st_mode):
            log_dbg(
                f"captioner: opened {path_label} is not a regular file; "
                "using BILINEAR resampling.")
            return "bilinear"
        if opened_st.st_size > _PREPROCESSOR_CONFIG_MAX_BYTES:
            log_dbg(
                f"captioner: opened {path_label} is too large ({opened_st.st_size} bytes > "
                f"{_PREPROCESSOR_CONFIG_MAX_BYTES}); using BILINEAR resampling.")
            return "bilinear"
        chunks: list[bytes] = []
        remaining = _PREPROCESSOR_CONFIG_MAX_BYTES + 1
        try:
            while remaining > 0:
                chunk = os.read(fd, min(remaining, 65536))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
        except OSError as e:
            log_dbg(
                f"captioner: could not read {path_label} "
                f"({_format_exception(e)}); using BILINEAR resampling.")
            return "bilinear"
        raw = b"".join(chunks)
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    if len(raw) > _PREPROCESSOR_CONFIG_MAX_BYTES:
        log_dbg(
            f"captioner: {path_label} exceeds {_PREPROCESSOR_CONFIG_MAX_BYTES} bytes; "
            "using BILINEAR resampling.")
        return "bilinear"
    try:
        data: Any = json.loads(raw.decode("utf-8"))
    except Exception as e:  # noqa: BLE001 - 補助ファイル破損で初期化を落とさない
        # 不正 UTF-8・深いネスト（RecursionError）・巨大整数の桁数制限（ValueError）
        # 等も含めて、補助ファイルの読み取り失敗は BILINEAR へ倒す。
        log_dbg(
            f"captioner: could not parse {path_label} "
            f"({_format_exception(e)}); using BILINEAR resampling.")
        return "bilinear"

    value = data.get("resample") if isinstance(data, dict) else None
    if isinstance(value, int) and not isinstance(value, bool):
        name = _PIL_RESAMPLE_NAMES.get(value)
        if name is not None:
            return name
    if isinstance(value, str):
        name = value.strip().lower()
        if name.startswith("pilimageresampling."):
            name = name.split(".", 1)[1]
        if name in _PIL_RESAMPLE_NAMES.values():
            return name
    log_dbg(
        f"captioner: unexpected resample {_truncate_name(value)!r} in {path_label}; "
        "using BILINEAR resampling.")
    return "bilinear"


def build_captioner_config(model_dir: Path, model_config: dict[str, Any]) -> CaptionerConfig:
    """manifest の ``captioner`` 節と preprocessor_config.json から設定を構築する。

    ``model_dir`` は ``pathlib.Path``、``model_config`` は dict 必須（それ以外は
    ValueError）。``captioner`` 節は dict 必須で未知キーは拒否する。

    実際に推論で消費されるフィールドを検証し、不正値は ValueError にする:
    ``decoder_layers`` / ``decoder_attention_heads`` / ``decoder_head_dim`` /
    ``image_size`` / ``max_new_tokens`` は正の整数（bool・float は拒否）で
    実用上限（layers <= 1000000, heads/head_dim <= 4096, image_size <= 2048,
    max_new_tokens <= 4096、heads * head_dim <= 16384、
    layers * heads * head_dim <= 4194304）以下、``d_model`` を指定する場合は
    正の整数で ``decoder_attention_heads`` で割り切れること
    （``decoder_head_dim`` 併記時も検証し、併記時は
    ``decoder_head_dim == d_model // decoder_attention_heads``。明示 null は
    拒否）、``normalize_mean`` / ``normalize_std`` は長さ 3 の有限数
    （float32 変換後も有限、std は 0 以外、x∈[0,1] の商も float32 で有限）、
    ``eos_token_id`` /
    ``decoder_start_token_id`` は非負の int64、``tasks`` は文字列から空でない
    文字列への dict、``default_task`` は文字列。
    ``captioner`` 節が dict でない場合と、未知のキー（typo 等）は ValueError。
    未使用フィールド（``image_seq_length`` / ``bos_token_id`` / ``pad_token_id``）
    は検証しない。preprocessor_config.json は通常ファイル必須・実読込 64 KiB
    上限（cap+1 バイト読み）とし、欠落・非通常ファイル・過大・解析不能
    （深いネストや巨大整数を含む）は ``bilinear`` にフォールバックする。
    """
    if not isinstance(model_dir, Path):
        raise ValueError("model_dir must be a pathlib.Path")  # noqa: TRY004 - 設定不正は ValueError に統一
    if not isinstance(model_config, dict):
        raise ValueError("model_config must be an object")  # noqa: TRY004 - 設定不正は ValueError に統一
    raw_cap = model_config.get("captioner")
    if "captioner" in model_config and not isinstance(raw_cap, dict):
        raise ValueError("captioner section must be an object")
    cap = raw_cap if isinstance(raw_cap, dict) else {}
    unknown_keys = sorted(str(key) for key in cap if key not in _CAPTIONER_CONFIG_KEYS)
    if unknown_keys:
        raise ValueError(
            "unknown captioner config keys: " + _summarize_names(unknown_keys))
    d = CaptionerConfig(model_dir=model_dir)
    decoder_layers = _require_integer(
        cap.get("decoder_layers", d.decoder_layers), "decoder_layers")
    attention_heads = _require_integer(
        cap.get("decoder_attention_heads", d.decoder_attention_heads), "decoder_attention_heads")
    if decoder_layers <= 0 or attention_heads <= 0:
        raise ValueError("captioner decoder_layers and decoder_attention_heads must be positive")
    if "decoder_head_dim" in cap:
        if cap["decoder_head_dim"] is None:
            raise ValueError("captioner decoder_head_dim must be an integer")
        configured_head_dim: int | None = _require_integer(
            cap["decoder_head_dim"], "decoder_head_dim")
    else:
        configured_head_dim = None
    hidden_size: int | None = None
    if "d_model" in cap:
        if cap["d_model"] is None:
            raise ValueError("captioner d_model must be an integer")
        hidden_size = _require_integer(cap["d_model"], "d_model")
        if hidden_size <= 0:
            raise ValueError("captioner d_model must be positive")
        if hidden_size % attention_heads:
            raise ValueError("captioner d_model must be positive and divisible by decoder_attention_heads")
    if hidden_size is not None:
        derived_head_dim = hidden_size // attention_heads
        if configured_head_dim is not None and configured_head_dim != derived_head_dim:
            raise ValueError(
                "captioner decoder_head_dim must equal d_model // decoder_attention_heads")
        if configured_head_dim is None:
            configured_head_dim = derived_head_dim
    if configured_head_dim is None:
        configured_head_dim = d.decoder_head_dim
    return CaptionerConfig(
        model_dir=model_dir,
        image_size=cap.get("image_size", d.image_size),
        normalize_mean=cap.get("normalize_mean", d.normalize_mean),
        normalize_std=cap.get("normalize_std", d.normalize_std),
        image_seq_length=cap.get("image_seq_length", d.image_seq_length),
        bos_token_id=cap.get("bos_token_id", d.bos_token_id),
        eos_token_id=cap.get("eos_token_id", d.eos_token_id),
        pad_token_id=cap.get("pad_token_id", d.pad_token_id),
        decoder_start_token_id=cap.get("decoder_start_token_id", d.decoder_start_token_id),
        max_new_tokens=cap.get("max_new_tokens", d.max_new_tokens),
        decoder_layers=cap.get("decoder_layers", d.decoder_layers),
        decoder_attention_heads=attention_heads,
        decoder_head_dim=configured_head_dim,
        tasks=cap.get("tasks", {}),
        default_task=cap.get("default_task", d.default_task),
        resampling=_read_preprocessor_resampling(model_dir),
    )


def _load_tokenizer_class():
    """tokenizers.Tokenizer を遅延取得する（optional extra。import 時には触らない）。"""
    try:
        module = importlib.import_module("tokenizers")
        tokenizer_cls = getattr(module, "Tokenizer", None)
        if not callable(getattr(tokenizer_cls, "from_file", None)):
            return None
        return tokenizer_cls
    except Exception:  # noqa: BLE001 - tokenizers は DLL 不足等で任意の例外を投げ得る
        return None


def _tokenizer_import_failure() -> str | None:
    """tokenizers が導入済みなのに import/属性取得に失敗した理由（未導入は None）。"""
    if not _module_installed("tokenizers"):
        return None
    try:
        module = importlib.import_module("tokenizers")
        tokenizer_cls = getattr(module, "Tokenizer", None)
        if tokenizer_cls is None:
            return "AttributeError: module 'tokenizers' has no attribute 'Tokenizer'"
        if not callable(getattr(tokenizer_cls, "from_file", None)):
            return "AttributeError: tokenizers.Tokenizer has no callable from_file"
    except Exception as e:  # noqa: BLE001 - tokenizers は DLL 不足等で任意の例外を投げ得る
        return _format_exception(e)
    return None


class Florence2Captioner:
    """Florence-2 (base-ft, int8/quantized) の CPU 専用 ONNX Runtime 推論。

    ``transformers`` / ``optimum`` の generate() を手書きの greedy デコードで
    置き換えたもの（beam search なし）。1 枚単位の入口は :meth:`generate` で、
    画像列の反復・停止 UI・ファイル書き込みは利用側が持つ。
    config は ``CaptionerConfig`` 必須（duck-typed は ValueError）。``model_files`` は
    4 役割の未知キーと同一解決パス/同一 inode（hardlink）の重複割当を拒否し、
    直接指定のモデルファイル/tokenizer パスの FIFO・デバイスファイルを拒否する。
    ``intra_op_num_threads`` は tagger と同様に正規化・クランプする。構築時に
    tokenizer の語彙範囲と 4 セッションの必須入力名の存在（余剰入力は拒否しない）、
    比較可能な静的 shape/type（hidden 次元・logits 語彙次元を含む。空 shape は
    rank 0 不一致、静的負次元は不一致、symbolic/None は素通し）を照合し、decoder は
    KV 層インデックスを ``decoder_layers`` と両方向・正規表記（ASCII 数字・先行
    ゼロなし・6 桁以下）で照合する。tokenizer の from_file 例外・不正戻り値と
    generate 時の encode/decode 不正戻り値・例外も ImportError に正規化する。
    """

    def __init__(
        self,
        config: CaptionerConfig,
        get_string: Callable[..., str] | None = None,
        intra_op_num_threads: int = 0,
        *,
        model_files: Mapping[str, Path] | None = None,
        tokenizer_path: Path | None = None,
        base_dir: Path | None = None,
    ) -> None:
        if get_string is not None:
            if not callable(get_string):
                raise ValueError("captioner get_string must be callable")
            self.get_string = get_string
        else:
            self.get_string = _default_get_string
        if not isinstance(config, CaptionerConfig):
            raise ValueError(  # noqa: TRY004 - 設定不正は ValueError に統一
                "captioner config must be a CaptionerConfig")
        self.config = config
        # 引数型の検証は依存確認より前にすべて行う（extra 未導入環境でも
        # 不正引数は ImportError ではなく ValueError で返す）。
        base_dir_value = (
            _path_from_value(base_dir, "base_dir") if base_dir is not None else None)
        supplied_model_paths: dict[str, Path] = {}
        if model_files is not None:
            if not isinstance(model_files, Mapping):
                raise ValueError(
                    "captioner model_files must be a mapping of role names to paths")
            unknown_keys = [key for key in model_files if key not in _CAPTIONER_ROLES]
            if unknown_keys:
                names = _summarize_names(sorted(str(key) for key in unknown_keys))
                raise ValueError(
                    f"unknown captioner model_files keys: {names} "
                    f"(expected one of {', '.join(_CAPTIONER_ROLES)})")
            for role in _CAPTIONER_ROLES:
                if role in model_files:
                    supplied_model_paths[role] = _path_from_value(
                        model_files[role], f"model_files[{role}]")
        tokenizer_path_value = (
            _path_from_value(tokenizer_path, "tokenizer_path")
            if tokenizer_path is not None else None)

        # 依存の確認と tokenizer 解析は ORT をロードする前に済ませる
        # （tokenizers 不足や破損 tokenizer で ORT をロード済みにしない）。
        tokenizer_cls = _load_tokenizer_class()
        tokenizer_failure: str | None = None
        missing: list[str] = []
        if tokenizer_cls is None:
            tokenizer_failure = _tokenizer_import_failure()
            missing.append("tokenizers")
        if Image is None or ImageOps is None:
            missing.append("Pillow")
        if np is None:
            missing.append("numpy")
        ort_mod = _load_ort() if _ort_loaded() else None
        if ort_mod is None and not _module_installed("onnxruntime"):
            missing.append("onnxruntime")
        if missing:
            raise ImportError(self._missing_libraries_message(
                missing, tokenizers_import_error=tokenizer_failure))
        if tokenizer_cls is None:  # pragma: no cover - missing would have raised
            raise ImportError(self._missing_libraries_message(
                ["tokenizers"], tokenizers_import_error=tokenizer_failure))

        onnx_dir = config.model_dir / "onnx"
        paths: list[Path] = []
        for role in _CAPTIONER_ROLES:
            if role in supplied_model_paths:
                paths.append(supplied_model_paths[role])
            else:
                paths.append(onnx_dir / f"{role}_quantized.onnx")
        seen_paths: dict[Path, str] = {}
        seen_inodes: dict[tuple[int, int], str] = {}
        for role, path in zip(_CAPTIONER_ROLES, paths):
            resolved_path = path.resolve(strict=False)
            duplicate_role = seen_paths.get(resolved_path)
            if duplicate_role is None:
                try:
                    file_st = path.stat()
                except OSError:
                    file_st = None
                if file_st is not None:
                    if not stat.S_ISREG(file_st.st_mode):
                        raise ValueError(
                            f"captioner {role} model file must be a regular file: "
                            f"{_truncate_name(str(path), _MAX_PATH_DISPLAY_LENGTH)}")
                    inode = _inode_key(file_st)
                    if inode is not None:
                        duplicate_role = seen_inodes.get(inode)
                        if duplicate_role is None:
                            seen_inodes[inode] = role
            if duplicate_role is not None:
                raise ValueError(
                    "captioner model_files assigns the same file to "
                    f"{duplicate_role} and {role}: "
                    f"{_truncate_name(str(path), _MAX_PATH_DISPLAY_LENGTH)}")
            seen_paths[resolved_path] = role
        resolved_tokenizer = (tokenizer_path_value if tokenizer_path_value is not None
                              else config.model_dir / "tokenizer.json")
        resolved_tokenizer_path = resolved_tokenizer.resolve(strict=False)
        duplicate_tokenizer_role = seen_paths.get(resolved_tokenizer_path)
        if duplicate_tokenizer_role is not None:
            raise ValueError(
                "captioner tokenizer_path assigns the same file as "
                f"{duplicate_tokenizer_role}: "
                f"{_truncate_name(str(resolved_tokenizer), _MAX_PATH_DISPLAY_LENGTH)}")
        try:
            tokenizer_st = resolved_tokenizer.stat()
        except OSError:
            tokenizer_st = None
        if tokenizer_st is not None:
            if not stat.S_ISREG(tokenizer_st.st_mode):
                raise ValueError(
                    "captioner tokenizer path must be a regular file: "
                    f"{_truncate_name(str(resolved_tokenizer), _MAX_PATH_DISPLAY_LENGTH)}")
            tokenizer_inode = _inode_key(tokenizer_st)
            if tokenizer_inode is not None:
                duplicate_tokenizer_role = seen_inodes.get(tokenizer_inode)
                if duplicate_tokenizer_role is not None:
                    raise ValueError(
                        "captioner tokenizer_path assigns the same file as "
                        f"{duplicate_tokenizer_role}: "
                        f"{_truncate_name(str(resolved_tokenizer), _MAX_PATH_DISPLAY_LENGTH)}")
        base_error = _bounded_localized(
            self.get_string, "CaptionCore", "Required_Libraries_NotFound")
        # 4 セッションを構築する前に解析し、破損・欠落を fail-fast で報告する。
        # stat 後の FIFO 差し替えで from_file がブロックしないよう、非ブロッキング
        # で開いた fd の fstat と読み取りで実体を確認し、from_buffer があれば
        # そのバイト列から解析する。
        tokenizer_bytes: bytes | None = None
        tokenizer_open_failure: OSError | None = None
        tokenizer_open_flags = (
            os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
        try:
            tokenizer_fd = os.open(resolved_tokenizer, tokenizer_open_flags)
        except OSError as e:
            tokenizer_open_failure = e
        else:
            try:
                opened_tokenizer_st = os.fstat(tokenizer_fd)
                if not stat.S_ISREG(opened_tokenizer_st.st_mode):
                    raise ValueError(
                        "captioner tokenizer path must be a regular file: "
                        f"{_truncate_name(str(resolved_tokenizer), _MAX_PATH_DISPLAY_LENGTH)}")
                tokenizer_chunks: list[bytes] = []
                while True:
                    tokenizer_chunk = os.read(tokenizer_fd, 65536)
                    if not tokenizer_chunk:
                        break
                    tokenizer_chunks.append(tokenizer_chunk)
                tokenizer_bytes = b"".join(tokenizer_chunks)
            except OSError as e:
                tokenizer_open_failure = e
            finally:
                try:
                    os.close(tokenizer_fd)
                except OSError:
                    pass
        if tokenizer_open_failure is not None:
            raise ImportError(
                f"{base_error}: tokenizers failed to load "
                f"{_truncate_name(resolved_tokenizer.name)}: "
                f"{_format_exception(tokenizer_open_failure)}") from tokenizer_open_failure
        tokenizer: Any
        try:
            from_buffer = getattr(tokenizer_cls, "from_buffer", None)
            if tokenizer_bytes is not None and callable(from_buffer):
                tokenizer = from_buffer(tokenizer_bytes)
            else:
                tokenizer = tokenizer_cls.from_file(str(resolved_tokenizer))
        except Exception as e:
            raise ImportError(
                f"{base_error}: tokenizers failed to load "
                f"{_truncate_name(resolved_tokenizer.name)}: {_format_exception(e)}") from e
        required_methods = ("encode", "decode", "get_vocab_size")
        try:
            missing_methods = [
                name for name in required_methods
                if not callable(getattr(tokenizer, name, None))
            ]
        except Exception as e:
            raise ImportError(
                f"{base_error}: tokenizer.from_file returned an invalid object "
                f"({_format_exception(e)})") from e
        if tokenizer is None or missing_methods:
            raise ImportError(
                f"{base_error}: tokenizer.from_file returned an invalid object "
                f"({_type_name(tokenizer)}; missing callable: "
                f"{', '.join(missing_methods) if missing_methods else 'object is None'})")
        try:
            vocab_size = tokenizer.get_vocab_size()
        except Exception as e:
            raise ImportError(
                f"{base_error}: tokenizer.get_vocab_size failed: "
                f"{_format_exception(e)}") from e
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
            raise ImportError(
                f"{base_error}: tokenizer vocabulary size must be a positive integer "
                f"(got {_type_name(vocab_size)})")
        if vocab_size > _MAX_TOKENIZER_VOCAB_SIZE:
            raise ImportError(
                f"{base_error}: tokenizer vocabulary size is too large "
                f"(maximum {_MAX_TOKENIZER_VOCAB_SIZE})")
        self.tokenizer = tokenizer
        self._tokenizer_vocab_size = vocab_size
        for field_name, token_id in (
            ("eos_token_id", config.eos_token_id),
            ("decoder_start_token_id", config.decoder_start_token_id),
        ):
            if token_id >= vocab_size:
                raise ValueError(
                    f"captioner {field_name}={token_id} is outside the tokenizer "
                    f"vocabulary (size={_format_dim_value(vocab_size)})")

        # CPU 専用: このプロセスでまだ成功した prepare がなければ CPU 向け
        # （差し替えコアの復元）を済ませる。既に prepare 済みなら、別 base での
        # 再実行をせずそのまま引き継ぐ。コア状態不明の GPU 失敗後の再試行では
        # 利用側の device/kind/失敗理由を退避・復元する。
        if (ort_mod is None and not _ort_loaded() and not _prepared_ok_state()
                and not _prepared_safe_state()):
            prior_device, prior_kind, prior_failure = _capture_prepare_identity()
            preserve_gpu_identity = (
                prior_device in ("cuda", "directml", "auto")
                or prior_kind in ("cuda", "directml")
            )
            implicit_default = prior_device is None and not preserve_gpu_identity
            prepared = prepare_runtime(base_dir_value, device="cpu")
            if not prepared:
                retry_failure = prepare_failure_reason() or "unknown reason"
                if preserve_gpu_identity:
                    _restore_prepare_identity(prior_device, prior_kind, prior_failure)
                elif implicit_default:
                    _restore_prepare_identity(None, prior_kind, prepare_failure_reason())
                raise RuntimeError(
                    "captioner runtime preparation failed: "
                    f"{_truncate_name(str(retry_failure), _MAX_EXCEPTION_MESSAGE_LENGTH)}")
            if preserve_gpu_identity:
                _restore_prepare_identity(prior_device, prior_kind, prior_failure)
            elif implicit_default:
                # device 省略（暗黙 auto）の選択を cpu 固定で上書きしない。
                _restore_prepare_identity(None, prior_kind, None)
        if ort_mod is None:
            ort_mod = _load_ort()
            if ort_mod is None:
                raise ImportError(self._missing_libraries_message(
                    ["onnxruntime"], onnxruntime_import_error=_ort_import_failure()))

        # config.ini [Behavior] onnx_threads。0 なら None（ORT 既定 = 物理コア数）。
        so = make_cpu_session_options(_normalize_onnx_threads(intra_op_num_threads))
        if so is not None:
            log_dbg(f"Florence2Captioner: intra_op_num_threads capped at {so.intra_op_num_threads} ([Behavior] onnx_threads)")
        log_dbg(_bounded_localized(
            self.get_string, "CaptionCore", "Info_Loading_Sessions",
            limit=_MAX_EXCEPTION_MESSAGE_LENGTH,
            model_dir=_truncate_name(config.model_dir, _MAX_PATH_DISPLAY_LENGTH)))
        (self.vision_encoder, self.embed_tokens,
         self.encoder_model, self.decoder_model_merged) = self._load_sessions(
            paths, so, ort_mod)
        self._decoder_output_names = [o.name for o in self.decoder_model_merged.get_outputs()]
        self._validate_session_inputs()
        self._validate_decoder_contract()
        log_dbg(_bounded_localized(
            self.get_string, "CaptionCore", "Info_Sessions_Loaded",
            limit=_MAX_EXCEPTION_MESSAGE_LENGTH))

    @staticmethod
    def _arg_contract_problems(
        role: str,
        name: str,
        arg: Any,
        *,
        expected_type: str | None = None,
        expected_shape: tuple[int | str | None, ...] | None = None,
    ) -> list[str]:
        problems: list[str] = []
        arg_type = getattr(arg, "type", None)
        if expected_type and isinstance(arg_type, str) and arg_type and arg_type != expected_type:
            problems.append(
                f"{role} {name} has type {_truncate_name(arg_type)} "
                f"(expected {expected_type})")
        shape = getattr(arg, "shape", None)
        if expected_shape is not None and shape is not None:
            if len(shape) != len(expected_shape):
                problems.append(
                    f"{role} {name} has rank {_format_dim_value(len(shape))} "
                    f"(expected {len(expected_shape)})")
            else:
                for position, (actual_dim, expected_dim) in enumerate(zip(shape, expected_shape)):
                    is_static_int = (
                        isinstance(actual_dim, int) and not isinstance(actual_dim, bool))
                    if is_static_int and actual_dim < 0:
                        problems.append(
                            f"{role} {name} dim {position} is "
                            f"{_format_dim_value(actual_dim)} "
                            "(expected non-negative)")
                        continue
                    if expected_dim == _DYNAMIC_DIM:
                        if is_static_int:
                            problems.append(
                                f"{role} {name} dim {position} is "
                                f"{_format_dim_value(actual_dim)} (expected dynamic)")
                        continue
                    if expected_dim == _POSITIVE_DIM:
                        if is_static_int and actual_dim <= 0:
                            problems.append(
                                f"{role} {name} dim {position} is "
                                f"{_format_dim_value(actual_dim)} (expected positive)")
                        continue
                    if expected_dim is None:
                        continue
                    if is_static_int and actual_dim != expected_dim:
                        problems.append(
                            f"{role} {name} dim {position} is "
                            f"{_format_dim_value(actual_dim)} "
                            f"(expected {_format_dim_value(expected_dim)})")
        return problems

    def _validate_session_inputs(self) -> None:
        """decoder 以外の 3 セッションの必須入出力名と静的 shape/type を照合する。

        余剰グラフ入力が任意入力かは ONNX Runtime の Python API から区別できない
        ため、余剰入力名は拒否しない。symbolic/動的次元は照合せず、静的 int 次元と
        宣言された tensor 型だけを照合する。可変長の sequence 次元（prompt 長・
        encoder 長・画像トークン列）は静的な固定値や 0 を受け付けず、symbolic の
        ときだけ通す。3 セッションの出力も同じ形状・型契約で照合する。
        """
        hidden_dim = self.config.decoder_attention_heads * self.config.decoder_head_dim
        required = (
            ("vision_encoder", self.vision_encoder,
             ("pixel_values",),
             (("image_features", "tensor(float)",
               (1, _POSITIVE_DIM, hidden_dim)),)),
            ("embed_tokens", self.embed_tokens,
             ("input_ids",),
             (("inputs_embeds", "tensor(float)",
               (1, _POSITIVE_DIM, hidden_dim)),)),
            ("encoder_model", self.encoder_model,
             ("inputs_embeds", "attention_mask"),
             (("last_hidden_state", "tensor(float)",
               (1, _POSITIVE_DIM, hidden_dim)),)),
        )
        args_by_role: dict[str, dict[str, Any]] = {}
        outputs_by_role: dict[str, dict[str, Any]] = {}
        output_specs_by_role: dict[str, tuple[tuple[str, str, tuple[int | str | None, ...]], ...]] = {}
        for role, session, names, output_specs in required:
            args = {i.name: i for i in (session.get_inputs() or [])}
            args_by_role[role] = args
            missing = [name for name in names if name not in args]
            if missing:
                raise ValueError(
                    f"captioner {role} session is missing required inputs: "
                    f"{', '.join(missing)}")
            outputs = {o.name: o for o in (session.get_outputs() or [])}
            outputs_by_role[role] = outputs
            output_specs_by_role[role] = output_specs
            missing_outputs = [spec[0] for spec in output_specs if spec[0] not in outputs]
            if missing_outputs:
                raise ValueError(
                    f"captioner {role} session is missing required outputs: "
                    f"{', '.join(missing_outputs)}")
        specs = (
            ("vision_encoder", "pixel_values", "tensor(float)",
             (1, 3, self.config.image_size, self.config.image_size)),
            ("embed_tokens", "input_ids", "tensor(int64)",
             (1, _DYNAMIC_DIM)),
            ("encoder_model", "inputs_embeds", "tensor(float)",
             (1, _DYNAMIC_DIM, hidden_dim)),
            ("encoder_model", "attention_mask", "tensor(int64)",
             (1, _DYNAMIC_DIM)),
        )
        problems: list[str] = []
        for role, name, expected_type, expected_shape in specs:
            problems.extend(self._arg_contract_problems(
                role, name, args_by_role[role][name],
                expected_type=expected_type, expected_shape=expected_shape))
        for role, output_specs in output_specs_by_role.items():
            for name, expected_type, expected_shape in output_specs:
                problems.extend(self._arg_contract_problems(
                    role, name, outputs_by_role[role][name],
                    expected_type=expected_type, expected_shape=expected_shape))
        if problems:
            raise ValueError(
                "captioner session contract mismatch: " + _summarize_names(problems))

    @staticmethod
    def _kv_layers(
        names: set[str], prefix: str,
    ) -> tuple[dict[int, set[str]], list[str]]:
        layers: dict[int, set[str]] = {}
        invalid: list[str] = []
        for name in names:
            if not name.startswith(prefix):
                continue
            index_str, sep, suffix = name[len(prefix):].partition(".")
            canonical = (
                sep
                and 1 <= len(index_str) <= _KV_INDEX_MAX_DIGITS
                and index_str.isascii()
                and index_str.isdigit()
                and (index_str == "0" or not index_str.startswith("0"))
            )
            if not canonical or suffix not in _KV_SUFFIXES:
                invalid.append(name)
                continue
            layers.setdefault(int(index_str), set()).add(suffix)
        return layers, invalid

    @staticmethod
    def _first_missing_layers(present: set[int], expected: int, limit: int = 5) -> list[int]:
        examples: list[int] = []
        candidate = 0
        for index in sorted(present):
            while candidate < index and len(examples) < limit:
                examples.append(candidate)
                candidate += 1
            if len(examples) >= limit:
                return examples
            candidate = index + 1
        while candidate < expected and len(examples) < limit:
            examples.append(candidate)
            candidate += 1
        return examples

    def _validate_decoder_contract(self) -> None:
        """decoder の入出力名・KV 層・静的 shape/type を構築時に照合する。"""
        input_args = {i.name: i for i in (self.decoder_model_merged.get_inputs() or [])}
        output_args = {o.name: o for o in (self.decoder_model_merged.get_outputs() or [])}
        input_names = set(input_args)
        output_names = set(self._decoder_output_names)
        parts: list[str] = []
        base_inputs = {
            "encoder_attention_mask",
            "encoder_hidden_states",
            "inputs_embeds",
            "use_cache_branch",
        }
        missing_base_inputs = sorted(base_inputs - input_names)
        if missing_base_inputs:
            parts.append("missing inputs: " + ", ".join(missing_base_inputs))
        if "logits" not in output_names:
            parts.append("missing outputs: logits")
        input_layers, invalid_inputs = self._kv_layers(input_names, "past_key_values.")
        output_layers, invalid_outputs = self._kv_layers(output_names, "present.")
        if invalid_inputs:
            parts.append(
                "invalid inputs: " + _summarize_names(sorted(invalid_inputs)))
        if invalid_outputs:
            parts.append(
                "invalid outputs: " + _summarize_names(sorted(invalid_outputs)))
        static_problems: list[str] = []
        hidden_dim = self.config.decoder_attention_heads * self.config.decoder_head_dim
        vocab_size = getattr(self, "_tokenizer_vocab_size", None)
        expected_vocab_dim = (
            vocab_size
            if isinstance(vocab_size, int) and not isinstance(vocab_size, bool) and vocab_size > 0
            else None
        )
        base_specs = (
            ("encoder_attention_mask", "tensor(int64)", (1, _DYNAMIC_DIM)),
            ("encoder_hidden_states", "tensor(float)",
             (1, _DYNAMIC_DIM, hidden_dim)),
            ("inputs_embeds", "tensor(float)", (1, 1, hidden_dim)),
            ("use_cache_branch", "tensor(bool)", (1,)),
        )
        for name, expected_type, expected_shape in base_specs:
            arg = input_args.get(name)
            if arg is not None:
                static_problems.extend(self._arg_contract_problems(
                    "decoder_model_merged", name, arg,
                    expected_type=expected_type, expected_shape=expected_shape))
        logits_arg = output_args.get("logits")
        if logits_arg is not None:
            static_problems.extend(self._arg_contract_problems(
                "decoder_model_merged", "logits", logits_arg,
                expected_type="tensor(float)",
                expected_shape=(1, 1, expected_vocab_dim)))
        kv_input_shape = (
            1, self.config.decoder_attention_heads, 0, self.config.decoder_head_dim)
        kv_output_shape = (
            1, self.config.decoder_attention_heads, _DYNAMIC_DIM,
            self.config.decoder_head_dim)
        for index in sorted(input_layers):
            for suffix in _KV_SUFFIXES:
                name = f"past_key_values.{index}.{suffix}"
                arg = input_args.get(name)
                if arg is not None:
                    static_problems.extend(self._arg_contract_problems(
                        "decoder_model_merged", name, arg,
                        expected_type="tensor(float)", expected_shape=kv_input_shape))
        for index in sorted(output_layers):
            for suffix in _KV_SUFFIXES:
                name = f"present.{index}.{suffix}"
                arg = output_args.get(name)
                if arg is not None:
                    static_problems.extend(self._arg_contract_problems(
                        "decoder_model_merged", name, arg,
                        expected_type="tensor(float)", expected_shape=kv_output_shape))
        if static_problems:
            parts.append(
                "static shape/type mismatch: " + _summarize_names(static_problems))
        for layer_map, prefix, kind in (
            (input_layers, "past_key_values.", "inputs"),
            (output_layers, "present.", "outputs"),
        ):
            indices = set(layer_map)
            present_below = {index for index in indices if 0 <= index < self.config.decoder_layers}
            missing_count = self.config.decoder_layers - len(present_below)
            if missing_count > 0:
                examples = self._first_missing_layers(present_below, self.config.decoder_layers)
                parts.append(
                    f"{kind}: missing {missing_count} layer(s) (first: "
                    f"{_summarize_names([str(i) for i in examples])})")
            extra = sorted(index for index in indices if index >= self.config.decoder_layers)
            if extra:
                parts.append(
                    f"{kind}: unexpected layer(s): "
                    f"{_summarize_names([str(i) for i in extra])}")
            incomplete: list[str] = []
            for index in sorted(indices):
                if index >= self.config.decoder_layers:
                    continue
                for suffix in _KV_SUFFIXES:
                    if suffix not in layer_map[index]:
                        incomplete.append(f"{prefix}{index}.{suffix}")
            if incomplete:
                parts.append(
                    f"missing {kind}: {_summarize_names(incomplete)}")
        if parts:
            raise ValueError(
                "captioner decoder_model_merged does not match "
                f"decoder_layers={_format_dim_value(self.config.decoder_layers)} "
                f"({'; '.join(parts)})")

    def _missing_libraries_message(
        self, missing_libraries: list[str], *,
        onnxruntime_import_error: str | None = None,
        tokenizers_import_error: str | None = None,
    ) -> str:
        message = (
            f"{_bounded_localized(self.get_string, 'CaptionCore', 'Required_Libraries_NotFound')}: "
        )
        message += f"missing {', '.join(missing_libraries)}"
        if "tokenizers" in missing_libraries:
            if tokenizers_import_error is not None:
                message += (
                    " (tokenizers is installed but failed to import: "
                    f"{tokenizers_import_error})")
            else:
                message += " (tokenizers is provided by the tagger_engine[captioner] extra)"
        if "onnxruntime" in missing_libraries:
            if onnxruntime_import_error is not None:
                message += (
                    " (onnxruntime is installed but failed to import: "
                    f"{onnxruntime_import_error})")
            else:
                message += (
                    " (onnxruntime is provided by the pinned provider extras "
                    "tagger_engine[cpu], tagger_engine[gpu], or tagger_engine[directml]; "
                    "e.g. pip install \"tagger_engine[cpu,captioner]\")")
        return message

    def _tokenizer_runtime_error(self, detail: str) -> ImportError:
        base_error = _bounded_localized(
            self.get_string, "CaptionCore", "Required_Libraries_NotFound")
        return ImportError(
            f"{base_error}: {_truncate_name(detail, _MAX_EXCEPTION_MESSAGE_LENGTH)}")

    def _load_sessions(self, paths: list[Path], sess_options, ort_mod: Any) -> list:
        """Florence-2 の 4 セッションは CPU 固定（CPUExecutionProvider のみ）。

        量子化(int8) Florence-2 は CUDA EP でも動くが、実測では CPU より約 1.6 倍
        遅く（生成 2.4–2.6 秒 vs CPU 1.5–1.7 秒、1 枚）、VRAM が約 1.7 GB 増え、
        caption の文面も CPU と一致しない。ORT は 4 グラフへ多数の Memcpy ノード
        挿入警告（455/90/148/135 ノード）を出す。DirectML は未検証。
        """
        return [ort_mod.InferenceSession(str(p), sess_options=sess_options,
                                         providers=["CPUExecutionProvider"]) for p in paths]

    def _preprocess_image(self, image: Any) -> Any:
        size = self.config.image_size
        image_ops: Any = ImageOps
        numpy: Any = np
        if image_ops is None or numpy is None:
            raise ImportError(_bounded_localized(
                self.get_string, "CaptionCore", "Required_Libraries_NotFound"))
        # VLM 経路と同じく EXIF Orientation を適用し、透過画像はタガーと同じ
        # 既定背景（白）で合成する。
        image = image_ops.exif_transpose(image)
        image = flatten_alpha_to_rgb(image, DEFAULT_ALPHA_BACKGROUND_RGB)
        resized = image.resize(
            (size, size), resampling_filter(self.config.resampling, default="bilinear")
        )
        arr = numpy.asarray(resized, dtype=np.float32) / 255.0
        chw = arr.transpose((2, 0, 1))
        mean = numpy.asarray(self.config.normalize_mean, dtype=np.float32)
        std = numpy.asarray(self.config.normalize_std, dtype=np.float32)
        normalized = _normalize_np_chw(chw, mean, std)
        return numpy.expand_dims(normalized, axis=0)

    def generate(
        self,
        image: Any,
        task_prompt: str,
        stop_checker: Callable[[], bool] | None = None,
    ) -> tuple[str, bool]:
        """画像 1 枚から caption を生成し ``(text, cancelled)`` を返す。

        1. vision_encoder(pixel_values) -> image_features
        2. embed_tokens(task_prompt tokens) -> text_embeds
        3. concat(image_features, text_embeds) -> encoder_model -> encoder_hidden_states
        4. greedy autoregressive decode with decoder_model_merged (KV cache)

        ``stop_checker`` を渡すと 1 トークン生成ごとに 1 回呼ばれる。True を返すと
        デコードを打ち切り ``cancelled=True`` を返す。そのときの ``text`` は途中までの
        断片なので、既存の caption ファイルへ書き込んではならない。
        """
        if not isinstance(task_prompt, str) or not task_prompt.strip():
            raise ValueError(
                "captioner task_prompt must be a non-empty string encoding to at least one token")
        try:
            encoded = self.tokenizer.encode(task_prompt)
            raw_ids = encoded.ids
        except Exception as e:
            raise self._tokenizer_runtime_error(
                f"tokenizer.encode failed: {_format_exception(e)}") from e
        if not isinstance(raw_ids, (list, tuple)):
            raise self._tokenizer_runtime_error(
                "tokenizer.encode returned invalid ids type "
                f"{_type_name(raw_ids)}")
        vocab_size = self._tokenizer_vocab_size
        prompt_ids: list[int] = []
        for token_id in raw_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise self._tokenizer_runtime_error(
                    "tokenizer.encode returned a non-integer token id")
            if token_id < 0 or token_id >= vocab_size or token_id > _INT64_MAX:
                try:
                    id_text = _truncate_name(str(token_id), 40)
                except Exception:  # noqa: BLE001 - 巨大 int の文字列化失敗
                    id_text = "<unprintable>"
                raise self._tokenizer_runtime_error(
                    f"tokenizer.encode returned out-of-range token id {id_text}")
            prompt_ids.append(token_id)
        if not prompt_ids:
            raise ValueError("captioner task_prompt must encode to at least one token")
        pixel_values = self._preprocess_image(image)
        image_features = self.vision_encoder.run(None, {"pixel_values": pixel_values})[0]
        input_ids = np.array([prompt_ids], dtype=np.int64)
        text_embeds = self.embed_tokens.run(None, {"input_ids": input_ids})[0]

        combined_embeds = np.concatenate([image_features, text_embeds], axis=1).astype(np.float32)
        combined_attention_mask = np.ones((1, combined_embeds.shape[1]), dtype=np.int64)

        encoder_hidden_states = self.encoder_model.run(None, {
            "inputs_embeds": combined_embeds,
            "attention_mask": combined_attention_mask,
        })[0]

        generated_ids, cancelled = self._greedy_decode(
            encoder_hidden_states, combined_attention_mask, stop_checker)
        for token_id in generated_ids:
            if (isinstance(token_id, bool) or not isinstance(token_id, int)
                    or token_id < 0 or token_id >= self._tokenizer_vocab_size
                    or token_id > _INT64_MAX):
                raise self._tokenizer_runtime_error(
                    "tokenizer generated an out-of-range token id")
        try:
            text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        except Exception as e:
            raise self._tokenizer_runtime_error(
                f"tokenizer.decode failed: {_format_exception(e)}") from e
        if not isinstance(text, str):
            raise self._tokenizer_runtime_error(
                f"tokenizer.decode returned non-string {_type_name(text)}")
        return text.strip(), cancelled

    def _greedy_decode(
        self,
        encoder_hidden_states: Any,
        encoder_attention_mask: Any,
        stop_checker: Callable[[], bool] | None = None,
    ) -> tuple[list[int], bool]:
        batch_size = encoder_hidden_states.shape[0]
        current_token = self.config.decoder_start_token_id
        generated: list[int] = []

        # First pass: use_cache_branch=False, so the graph computes cross-attention KV
        # fresh from encoder_hidden_states. The past_key_values.* inputs are still
        # required by the graph even though unused on this branch, so feed zero-length
        # placeholders for all of them.
        past_kv: dict[str, Any] = {}
        empty = np.zeros((batch_size, self.config.decoder_attention_heads, 0,
                          self.config.decoder_head_dim), dtype=np.float32)
        for i in range(self.config.decoder_layers):
            past_kv[f"past_key_values.{i}.decoder.key"] = empty
            past_kv[f"past_key_values.{i}.decoder.value"] = empty
            past_kv[f"past_key_values.{i}.encoder.key"] = empty
            past_kv[f"past_key_values.{i}.encoder.value"] = empty

        use_cache_branch = np.array([False])

        for step in range(self.config.max_new_tokens):
            if stop_checker and stop_checker():
                return generated, True
            input_ids = np.array([[current_token]], dtype=np.int64)
            inputs_embeds = self.embed_tokens.run(None, {"input_ids": input_ids})[0]

            feed: dict[str, Any] = {
                "encoder_attention_mask": encoder_attention_mask,
                "encoder_hidden_states": encoder_hidden_states,
                "inputs_embeds": inputs_embeds,
                "use_cache_branch": use_cache_branch,
            }
            feed.update(past_kv)

            outputs = self.decoder_model_merged.run(self._decoder_output_names, feed)
            output_map = dict(zip(self._decoder_output_names, outputs))

            logits = output_map["logits"]
            logits_dims: tuple[int, ...] = ()
            with contextlib.suppress(AttributeError, TypeError, ValueError, OverflowError):
                logits_dims = tuple(int(dim) for dim in logits.shape)
            expected_logits_shape = (1, 1, self._tokenizer_vocab_size)
            if logits_dims != expected_logits_shape:
                raise self._tokenizer_runtime_error(
                    "decoder logits had an invalid shape "
                    f"{_truncate_name(getattr(logits, 'shape', None), 100)} "
                    f"(expected (1, 1, {_format_dim_value(self._tokenizer_vocab_size)}))")
            next_token = int(np.argmax(logits[0, -1, :]))
            if (next_token < 0 or next_token >= self._tokenizer_vocab_size
                    or next_token > _INT64_MAX):
                raise self._tokenizer_runtime_error(
                    f"decoder generated an out-of-range token id {next_token}")

            if next_token == self.config.eos_token_id:
                break
            generated.append(next_token)

            new_past_kv: dict[str, Any] = {}
            for i in range(self.config.decoder_layers):
                new_past_kv[f"past_key_values.{i}.decoder.key"] = output_map[f"present.{i}.decoder.key"]
                new_past_kv[f"past_key_values.{i}.decoder.value"] = output_map[f"present.{i}.decoder.value"]
                if step == 0:
                    # Cross-attention KV only needs to be computed once; reuse verbatim afterwards.
                    new_past_kv[f"past_key_values.{i}.encoder.key"] = output_map[f"present.{i}.encoder.key"]
                    new_past_kv[f"past_key_values.{i}.encoder.value"] = output_map[f"present.{i}.encoder.value"]
                else:
                    new_past_kv[f"past_key_values.{i}.encoder.key"] = past_kv[f"past_key_values.{i}.encoder.key"]
                    new_past_kv[f"past_key_values.{i}.encoder.value"] = past_kv[f"past_key_values.{i}.encoder.value"]
            past_kv = new_past_kv
            use_cache_branch = np.array([True])
            current_token = next_token

        return generated, False


class _UnsafeCaptionerFileName(ValueError):
    pass


class _AmbiguousCaptionerFileName(ValueError):
    pass


def _safe_relative_path(name: Any) -> Path | None:
    """manifest の相対パスを安全に解決する（絶対パス・親参照・ドライブ指定を拒否）。"""
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        return None
    if any(part in ("", ".", "..") for part in name.split("/")):
        return None
    posix = PurePosixPath(name)
    if posix.is_absolute():
        return None
    return Path(*posix.parts)


def _resolve_captioner_files(entry: ModelEntry) -> tuple[dict[str, Path], Path]:
    """manifest の ``network.files`` から 4 つの ONNX と tokenizer を解決する。

    役割候補は basename が ``.onnx`` で終わり、役割名
    （vision_encoder / embed_tokens / encoder_model / decoder_model_merged）を
    ちょうど 1 つだけ含むエントリを対象にする（複数役割名を含む統合版ファイル等は
    候補から外す）。同一役割に候補が複数ある場合は既定名
    ``<role>_quantized.onnx`` がちょうど 1 件ならそれを選び、それ以外は曖昧さと
    して error にする。同じファイルが 2 役割に選ばれた場合も error。tokenizer は
    basename が ``tokenizer.json`` の候補からモデル直下（パス区切りなし）の 1 件を
    優先し、複数候補が残る場合は error。候補が無い役割・tokenizer は従来の固定
    配置へフォールバックする。
    """
    files = config_mapping(entry.config, "network", "files")
    candidates: dict[str, list[str]] = {role: [] for role in _CAPTIONER_ROLES}
    tokenizer_candidates: list[str] = []
    for manifest_name in files:
        name = str(manifest_name)
        base = PurePosixPath(name).name.lower()
        if base.endswith(".onnx"):
            matched_roles = [role for role in _CAPTIONER_ROLES if role in base]
            if len(matched_roles) == 1:
                candidates[matched_roles[0]].append(name)
        if base == _DEFAULT_TOKENIZER_NAME:
            tokenizer_candidates.append(name)

    for role in _CAPTIONER_ROLES:
        for name in candidates[role]:
            if _safe_relative_path(name) is None:
                raise _UnsafeCaptionerFileName(name)
    for name in tokenizer_candidates:
        if _safe_relative_path(name) is None:
            raise _UnsafeCaptionerFileName(name)

    selected: dict[str, str] = {}
    for role in _CAPTIONER_ROLES:
        role_candidates = candidates[role]
        if not role_candidates:
            selected[role] = _DEFAULT_ONNX_NAMES[role]
            continue
        if len(role_candidates) == 1:
            selected[role] = role_candidates[0]
            continue
        default_basename = PurePosixPath(_DEFAULT_ONNX_NAMES[role]).name.lower()
        defaults = [name for name in role_candidates
                    if PurePosixPath(name).name.lower() == default_basename]
        if len(defaults) == 1:
            selected[role] = defaults[0]
            continue
        raise _AmbiguousCaptionerFileName(
            "ambiguous captioner file name for "
            f"{role}: {_summarize_names(sorted(role_candidates))}")

    if not tokenizer_candidates:
        tokenizer_name = _DEFAULT_TOKENIZER_NAME
    elif len(tokenizer_candidates) == 1:
        tokenizer_name = tokenizer_candidates[0]
    else:
        root_candidates = [name for name in tokenizer_candidates
                           if len(PurePosixPath(name).parts) == 1]
        if len(root_candidates) == 1:
            tokenizer_name = root_candidates[0]
        else:
            raise _AmbiguousCaptionerFileName(
                "ambiguous captioner tokenizer file name: "
                f"{_summarize_names(sorted(tokenizer_candidates))}")

    paths: dict[str, Path] = {}
    selected_roles: dict[Path, str] = {}
    for role in _CAPTIONER_ROLES:
        rel = _safe_relative_path(selected[role])
        if rel is None:
            raise _UnsafeCaptionerFileName(selected[role])
        if rel in selected_roles:
            raise _AmbiguousCaptionerFileName(
                f"captioner file {_truncate_name(selected[role])!r} is selected for both "
                f"{selected_roles[rel]} and {role}")
        selected_roles[rel] = role
        paths[role] = entry.model_dir / rel
    tokenizer_rel = _safe_relative_path(tokenizer_name)
    if tokenizer_rel is None:
        raise _UnsafeCaptionerFileName(tokenizer_name)
    return paths, entry.model_dir / tokenizer_rel


@dataclass
class CaptionerBuildResult:
    """``build_captioner`` の戻り値。構築失敗は例外ではなく理由として返す。

    kind は機械可読な種別（使えるのは "ok" のときだけ）:
      "ok"（構築成功）/
      "missing"（必要ファイル欠落、または entry 確定後の構築時 FileNotFoundError。
        entry が確定していれば entry と model_dir は設定される）/
      "unknown_model"（未知ID。captioner と entry と model_dir は None）/
      "unsupported"（非 captioner モデル、または captioner 設定が不正。
        非 captioner の場合 captioner は None で model_dir も None、
        設定不正の場合は captioner は None で entry / model_dir が設定される）/
      "error"（その他。安全でない・曖昧なファイル名、依存パッケージ不足、
        構築時例外。entry が確定していれば entry と model_dir を設定する）。
    reason は表示用の詳細文字列。
    """
    captioner: Florence2Captioner | None
    entry: ModelEntry | None
    reason: str | None = None
    model_dir: Path | None = None
    kind: str = "error"


def build_captioner(
    model_id: str,
    models_root,
    *,
    onnx_threads: int = 0,
    resource_root=None,
    get_string=None,
    base_dir=None,
) -> CaptionerBuildResult:
    """モデルIDと置き場から captioner を構築する（CPU 専用）。

    レジストリ登録（``model_type="captioner"``）と manifest の ``network.files``
    から 4 つの ONNX と tokenizer を解決する。モデル資産は同梱しないため、
    利用側が配置したディレクトリを読む（ダウンロードは利用側の責務）。
    構築失敗は例外にせず kind / reason で返す。provider は CPU 固定で、
    デコードのループ所有・画像列の反復・ファイル書き込みは利用側に残る。

    引数:
      ``onnx_threads``: 4 セッションの intra_op_num_threads 上限（0 は ORT 既定）。
      ``resource_root``: ``models_root`` の後に検索する同梱モデルルート。
      ``get_string``: メッセージ差し替え（依存不足の ImportError 等）。
      ``base_dir``: ORT をロードする前の ``prepare_runtime`` に渡す基準ディレクトリ。
        Captioner は CPU 専用のため、このプロセスでまだ成功した prepare が無く、
        かつ GPU 未整備でコア安全に終わった prepare も無いときだけ CPU 向け
        （差し替えコアの復元）を呼ぶ。過去の prepare がコア状態不明で失敗して
        いた場合は再試行し、それも失敗すれば準備失敗理由を付けて構築を失敗させる。
        成功済み、または GPU 未整備のコア安全な失敗なら別 base でも再実行せず
        利用側の device 選択と失敗理由を保持する。
    """
    entry: ModelEntry | None = None
    model_dir: Path | None = None
    try:
        models_root = _path_from_value(models_root, "models_root")
        roots = [models_root]
        if resource_root is not None:
            roots.append(_path_from_value(resource_root, "resource_root"))
        pixai_model_dir = models_root / "pixai-tagger-v0.9"
        entry = get_model_entry(model_id, roots, pixai_model_dir, include_missing_pixai=True)
        if entry is None:
            return CaptionerBuildResult(
                captioner=None, entry=None,
                reason=f"unknown model_id: {_truncate_name(str(model_id))}",
                kind="unknown_model")
        if entry.model_type != "captioner":
            return CaptionerBuildResult(
                captioner=None, entry=entry,
                reason=f"model_type={_truncate_name(str(entry.model_type))} is not a captioner",
                kind="unsupported")
        model_dir = entry.model_dir
        try:
            onnx_paths, tokenizer_path = _resolve_captioner_files(entry)
        except _UnsafeCaptionerFileName as e:
            return CaptionerBuildResult(
                captioner=None, entry=entry, model_dir=model_dir,
                reason=f"unsafe captioner file name: {_truncate_name(str(e))!r}",
                kind="error")
        except _AmbiguousCaptionerFileName as e:
            return CaptionerBuildResult(
                captioner=None, entry=entry, model_dir=model_dir,
                reason=str(e), kind="error")
        try:
            captioner_config = build_captioner_config(entry.model_dir, entry.config)
        except (TypeError, ValueError) as e:
            return CaptionerBuildResult(
                captioner=None, entry=entry, reason=_format_exception(e),
                model_dir=model_dir, kind="unsupported")
        for path in (*onnx_paths.values(), tokenizer_path):
            try:
                file_st = path.stat()
            except FileNotFoundError:
                return CaptionerBuildResult(
                    captioner=None, entry=entry,
                    reason="captioner model file not found: "
                    f"{_truncate_name(str(path), _MAX_PATH_DISPLAY_LENGTH)}",
                    model_dir=model_dir, kind="missing")
            except OSError as e:
                return CaptionerBuildResult(
                    captioner=None, entry=entry,
                    reason="could not inspect captioner model file: "
                    f"{_truncate_name(str(path), _MAX_PATH_DISPLAY_LENGTH)} "
                    f"({_format_exception(e)})",
                    model_dir=model_dir, kind="error")
            if not stat.S_ISREG(file_st.st_mode):
                return CaptionerBuildResult(
                    captioner=None, entry=entry,
                    reason="captioner model file must be a regular file: "
                    f"{_truncate_name(str(path), _MAX_PATH_DISPLAY_LENGTH)}",
                    model_dir=model_dir, kind="error")
        captioner = Florence2Captioner(
            captioner_config,
            get_string=get_string,
            intra_op_num_threads=_normalize_onnx_threads(onnx_threads),
            model_files=onnx_paths,
            tokenizer_path=tokenizer_path,
            base_dir=(
                _path_from_value(base_dir, "base_dir") if base_dir is not None else None),
        )
        return CaptionerBuildResult(
            captioner=captioner, entry=entry, reason=None,
            model_dir=model_dir, kind="ok")
    except FileNotFoundError as e:
        return CaptionerBuildResult(
            captioner=None, entry=entry, model_dir=model_dir,
            reason=_format_exception(e), kind="missing")
    except Exception as e:
        return CaptionerBuildResult(
            captioner=None, entry=entry, model_dir=model_dir,
            reason=_format_exception(e), kind="error")
