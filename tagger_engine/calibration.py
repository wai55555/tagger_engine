"""較正の材料非依存コア（層B 配布統合API）。

このモジュールはサンプル画像の取得・実画像抽出・実測値の確定・UI を持たない。
選択規則、保存形式、較正値の注入点、提案抑止判定、保存層の遷移だけを純粋な
関数として提供する。import 時の副作用（ファイル書き込み・設定読み込み・
デバイス探査・ONNX Runtime の読み込み）はない。

数値の実測待ち基準（膝点の割合など）は固定値を持たず、引数で受け取って
値域を検証する。
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from .core import (
    _AUTO_BATCH_MAX,
    _AUTO_WORKER_MAX,
    _normalize_onnx_threads,
    auto_batch_value,
    auto_workers_value,
    resolve_batch_workers,
)
from .registry import normalize_hidden_onnx_value

#: 保存形式のスキーマ版（必須フィールド）。未来の版は適用しない。
CALIBRATION_SCHEMA_VERSION = 1

#: 材料の出所区分（取得経路や画像形式ではなく、材料の由来分類だけを表す）。
CALIBRATION_MATERIAL_SOURCES = (
    "original",
    "augmented",
    "synthetic",
    "mixed",
    "unknown",
)

#: 構成の由来。合成構成は全体確認を通るまで保存しない。
CALIBRATION_COMPOSITIONS = ("measured", "synthetic", "safe_fallback")

_BATCH_MIN = 1
_WORKERS_MIN = 1
# onnx_threads / 上限値に許す整数の上限（64bit 符号付き最大）。
_MAX_INT_VALUE = (1 << 63) - 1

_ALLOWED_SAMPLE_KEYS = frozenset({"batch", "workers", "throughput", "failed"})

_ALLOWED_PAYLOAD_KEYS = frozenset({
    "schema_version",
    "app",
    "model_identity",
    "effective_provider",
    "onnx_threads",
    "material_source",
    "batch",
    "workers",
    "composition",
    "full_verification",
})


def _as_int_value(value: Any) -> int | None:
    """int ならその値、bool や他の型なら None（bool は int のサブクラス）。"""
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    return None

def _is_clean_string(value: Any) -> bool:
    """文字列かつ UTF-8 で符号化できる（孤立サロゲートを含まない）こと。"""
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True

def _safe_type_name(value: Any) -> str:
    try:
        return str(type(value).__name__)
    except Exception:  # noqa: BLE001 - 型名取得も失敗したら固定文字列
        return "unknown"


def _safe_ascii_key(key: Any) -> str:
    """未知キー名を UTF-8 安全な診断文字列へ（str が例外を投げても漏らさない）。"""
    try:
        text = str(key)
    except Exception:  # noqa: BLE001 - __str__ 例外は型名へ落とす
        return f"<{_safe_type_name(key)}>"
    try:
        return ascii(text)
    except Exception:  # noqa: BLE001 - repr 例外も型名へ落とす
        return f"<{_safe_type_name(key)}>"


def _as_float_value(value: Any) -> float | None:
    """有限の実数なら float、bool・文字列・NaN・無限大なら None。"""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            result = float(value)
        except OverflowError:
            return None
        if math.isfinite(result):
            return result
    return None

def _validate_limit(value: Any, name: str, *, maximum: int | None = None) -> int | None:
    if value is None:
        return None
    parsed = _as_int_value(value)
    if parsed is None or parsed <= 0:
        raise ValueError(f"{name} must be a positive integer or None")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{name} must be in 1..{maximum}")
    return parsed

def _validate_fraction(value: Any) -> float:
    fraction_value = _as_float_value(value)
    if fraction_value is None:
        raise ValueError("knee_fraction must be a finite number in (0, 1]")
    if not (0.0 < fraction_value <= 1.0):
        raise ValueError("knee_fraction must be in (0, 1]")
    return fraction_value

@dataclass(frozen=True)
class CalibrationValues:
    """較正で得た自動値。明示設定（batch_setting/workers_setting）とは別の型で渡す。"""

    batch: int | None
    workers: int | None

    def __post_init__(self) -> None:
        for name, value, upper in (
            ("batch", self.batch, _AUTO_BATCH_MAX),
            ("workers", self.workers, _AUTO_WORKER_MAX),
        ):
            if value is None:
                continue
            parsed = _as_int_value(value)
            if parsed is None or parsed < _BATCH_MIN or parsed > upper:
                raise ValueError(f"{name} must be an integer in 1..{upper}")


@dataclass(frozen=True)
class CalibrationSample:
    """1条件の計測結果（スループットまたは失敗）。"""

    batch: int
    workers: int
    throughput: float | None = None
    failed: bool = False


@dataclass(frozen=True)
class CalibrationSelection:
    """膝点選択の結果。values が None のときは判定不能で採用しない。"""

    values: CalibrationValues | None
    reason: str
    max_throughput: float | None = None
    threshold: float | None = None

    @property
    def adopted(self) -> bool:
        return self.values is not None


@dataclass(frozen=True)
class CalibrationAutoResolution:
    """自動値の解決結果（表引き・安全側フォールバック・明示・較正の別）。"""

    values: CalibrationValues
    batch_source: str
    workers_source: str
    safe_fallback: bool = False
    reason: str = ""


@dataclass(frozen=True)
class CalibrationContext:
    """現在の適用条件。無効化キーの照合に使う。"""

    app: str
    model_identity: str
    effective_provider: str
    onnx_threads: int = 0
    max_batch: int | None = None
    fixed_batch_dim: int | None = None
    material_source: str | None = None


@dataclass(frozen=True)
class CalibrationApplication:
    """保存結果の適用判定。problems が空でなければ適用せず表引きへ戻る。"""

    values: CalibrationValues | None
    problems: tuple[str, ...]

    @property
    def applied(self) -> bool:
        return self.values is not None and not self.problems


@dataclass(frozen=True)
class CalibrationTransition:
    """保存層の遷移結果（更新・旧有効結果の保持・破棄）。"""

    payload: dict[str, Any] | None
    action: str
    problems: tuple[str, ...] = ()


def _sample_condition(sample: Any) -> tuple[int, int] | None:
    """サンプルから妥当な条件 (batch, workers) を取り出す。不正なら None。

    条件の妥当性（batch 1..64、workers 1..16）だけを見る。Mapping のキー検査は
    :func:`select_calibration` が成功サンプルにだけ適用する。失敗サンプル
    （``failed`` が真値）は診断用の未知キー（``error`` など）が付いていても、
    条件が妥当なら失敗条件として剪定に記録する。
    """
    if isinstance(sample, Mapping):
        raw_batch = sample.get("batch")
        raw_workers = sample.get("workers")
    else:
        raw_batch = getattr(sample, "batch", None)
        raw_workers = getattr(sample, "workers", None)
    batch = _as_int_value(raw_batch)
    workers = _as_int_value(raw_workers)
    if batch is None or workers is None:
        return None
    if not (_BATCH_MIN <= batch <= _AUTO_BATCH_MAX):
        return None
    if not (_WORKERS_MIN <= workers <= _AUTO_WORKER_MAX):
        return None
    return batch, workers

def _sample_failed(sample: Any) -> bool:
    """失敗フラグを真値で判定する（fail-closed）。

    ``True`` / ``1`` / 非空文字列など真値はすべて失敗として扱い、失敗条件と
    その条件以上の構成を候補から除外する。``False`` / ``0`` / 空文字列 / 欠落は
    失敗ではない。
    """
    try:
        if isinstance(sample, Mapping):
            raw = sample.get("failed", False)
        else:
            raw = getattr(sample, "failed", False)
    except Exception:  # noqa: BLE001 - 取得できない失敗フラグは失敗側へ倒す
        return True
    try:
        return bool(raw)
    except Exception:  # noqa: BLE001 - 真値判定が例外を投げる値も失敗側へ倒す
        return True


def _sample_throughput(sample: Any) -> float | None:
    if isinstance(sample, Mapping):
        value = sample.get("throughput")
    else:
        value = getattr(sample, "throughput", None)
    throughput = _as_float_value(value)
    if throughput is None or throughput <= 0.0:
        return None
    return throughput

def _mapping_has_unknown_sample_keys(sample: Mapping) -> bool:
    """Mapping の未知キー走査。列挙が例外を投げる Mapping も不正として扱う。"""
    try:
        return any(key not in _ALLOWED_SAMPLE_KEYS for key in sample)
    except Exception:  # noqa: BLE001 - 読めない Mapping は不正サンプル
        return True


def select_calibration(
    samples: Iterable[CalibrationSample | Mapping[str, Any]],
    *,
    knee_fraction: float,
    max_batch: int | None = None,
    fixed_batch_dim: int | None = None,
) -> CalibrationSelection:
    """計測結果から膝点の構成を選ぶ（最大スループットは採用しない）。

    - サンプルは ``CalibrationSample`` または Mapping（認めるキーは ``batch`` /
      ``workers`` / ``throughput`` / ``failed`` のみ）。範囲外の条件
      （batch 1..64、workers 1..16 の外）はクランプせず除外する。
    - 成功サンプル（``failed`` が偽値）の Mapping に未知キー（``cancelled`` /
      ``error`` など）があれば、そのサンプルは候補から除外する（fail-closed）。
    - 失敗・キャンセル・エラーは ``failed`` の真値で表す規約。失敗サンプルは
      条件が妥当なら未知キーの有無に関係なく失敗条件として剪定に記録する
      （未知キーの失敗サンプルでも条件以上の構成を除外し、安全側を外さない）。
    - 固定 batch 次元 (fixed_batch_dim) が指定された場合はその次元だけを候補とし、
      モデル宣言上限 (max_batch) を超えていても保持する（固定次元優先）。固定次元が
      無いときだけ batch を max_batch 以下に制限する。
    - 失敗条件とその条件以上（batch/workers の両方が同じか大きい条件）は
      候補から除外する。失敗フラグは真値で判定する（fail-closed。真値判定が例外を
      投げる値も失敗として扱う）。
    - 同一条件の重複計測は最大スループットへ集約する。失敗が 1 件でもある条件は
      失敗として扱う。
    - 採用は最大スループットの knee_fraction 倍以上に届く最小構成。構成の
      大きさは (batch * workers, batch, workers) の昇順で比べる。
    - 判定不能（有効な候補なし・スループット不正など）では採用を返さない。
    """
    fraction = _validate_fraction(knee_fraction)
    max_limit = _validate_limit(max_batch, "max_batch")
    fixed_dim = _validate_limit(fixed_batch_dim, "fixed_batch_dim", maximum=_AUTO_BATCH_MAX)

    failed_conditions: list[tuple[int, int]] = []
    throughputs: dict[tuple[int, int], float] = {}
    for sample in samples:
        try:
            condition = _sample_condition(sample)
        except Exception:  # noqa: BLE001 - 読めない条件は不正サンプル
            condition = None
        if condition is None:
            continue
        try:
            failed = _sample_failed(sample)
        except Exception:  # noqa: BLE001 - 判定不能な失敗フラグは失敗側
            failed = True
        if failed:
            failed_conditions.append(condition)
            continue
        if isinstance(sample, Mapping) and _mapping_has_unknown_sample_keys(sample):
            continue
        try:
            throughput = _sample_throughput(sample)
        except Exception:  # noqa: BLE001 - 読めないスループットは不正
            throughput = None
        if throughput is None:
            continue
        previous = throughputs.get(condition)
        if previous is None or throughput > previous:
            throughputs[condition] = throughput

    def _dominated(condition: tuple[int, int]) -> bool:
        batch, workers = condition
        return any(batch >= fb and workers >= fw for fb, fw in failed_conditions)

    candidates: dict[tuple[int, int], float] = {}
    for condition, throughput in throughputs.items():
        batch = condition[0]
        if fixed_dim is not None:
            if batch != fixed_dim:
                continue
        elif max_limit is not None and batch > max_limit:
            continue
        if _dominated(condition):
            continue
        candidates[condition] = throughput

    if not candidates:
        return CalibrationSelection(values=None, reason="undetermined")

    max_throughput = max(candidates.values())
    threshold = max_throughput * fraction
    qualified = [
        (condition, throughput)
        for condition, throughput in candidates.items()
        if throughput >= threshold
    ]
    if not qualified:
        return CalibrationSelection(
            values=None, reason="undetermined", max_throughput=max_throughput,
            threshold=threshold,
        )
    condition, _throughput = min(
        qualified,
        key=lambda item: (
            item[0][0] * item[0][1],
            item[0][0],
            item[0][1],
        ),
    )
    return CalibrationSelection(
        values=CalibrationValues(batch=condition[0], workers=condition[1]),
        reason="knee",
        max_throughput=max_throughput,
        threshold=threshold,
    )


def resolve_auto_calibration(
    *,
    provider_class: str,
    input_size: int,
    onnx_threads: int = 0,
    logical_cores: int | None = None,
    max_batch: int | None = None,
    fixed_batch_dim: int | None = None,
) -> CalibrationAutoResolution:
    """表引きの自動値を解決し、表引き自体が失敗したら安全側候補を採用する。

    ``provider_class`` は :func:`tagger_engine.providers.classify_provider` が返す
    分類語彙 ``"gpu"`` / ``"cpu"`` のいずれか。それ以外（例えば ``"directml"``）を
    渡すと表引きが失敗し、安全側候補へ倒れる。

    安全側候補は (batch=1, workers=1)。固定 batch 次元があれば batch 固定を
    優先する（固定次元はモデル宣言上限を超えても保持する）。安全側採用は全体確認
    より優先し、保存判定でも全体確認を要求しない。reason は成功時 ``"ok"``、
    表引き失敗時 ``"table_failed_safe"``。batch_source は固定次元が優先される
    ため、固定次元があれば table 経路でも ``"fixed"`` になる。
    """
    max_limit = _validate_limit(max_batch, "max_batch")
    fixed_dim = _validate_limit(fixed_batch_dim, "fixed_batch_dim", maximum=_AUTO_BATCH_MAX)
    normalized_threads = _normalize_onnx_threads(onnx_threads)

    safe_batch = fixed_dim if fixed_dim is not None else 1
    try:
        raw_table_batch = auto_batch_value(provider_class, input_size)
        raw_table_workers = auto_workers_value(provider_class, logical_cores, normalized_threads)
        checked_batch = _as_int_value(raw_table_batch)
        checked_workers = _as_int_value(raw_table_workers)
        if (
            checked_batch is None or not (_BATCH_MIN <= checked_batch <= _AUTO_BATCH_MAX)
            or checked_workers is None or not (_WORKERS_MIN <= checked_workers <= _AUTO_WORKER_MAX)
        ):
            raise ValueError("table returned an out-of-range automatic value")
        table_batch, table_workers = checked_batch, checked_workers
    except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError, OverflowError):
        return CalibrationAutoResolution(
            values=CalibrationValues(batch=safe_batch, workers=1),
            batch_source="fixed" if fixed_dim is not None else "safe_fallback",
            workers_source="safe_fallback",
            safe_fallback=True,
            reason="table_failed_safe",
        )

    batch = table_batch
    if fixed_dim is not None:
        batch = fixed_dim
        batch_source = "fixed"
    else:
        if max_limit is not None:
            batch = min(batch, max_limit)
        batch_source = "table"
    return CalibrationAutoResolution(
        values=CalibrationValues(batch, workers=table_workers),
        batch_source=batch_source,
        workers_source="table",
        safe_fallback=False,
        reason="ok",
    )

def resolve_batch_workers_with_calibration(
    *,
    provider_class: str,
    input_size: int,
    batch_setting: Any = 0,
    workers_setting: Any = 0,
    onnx_threads: int = 0,
    logical_cores: int | None = None,
    max_batch: int | None = None,
    fixed_batch_dim: int | None = None,
    calibration: CalibrationValues | None = None,
) -> CalibrationAutoResolution:
    """明示設定・較正値・表引きを合成して実効 batch/workers を返す注入点。

    ``provider_class`` は :func:`tagger_engine.providers.classify_provider` が返す
    分類語彙 ``"gpu"`` / ``"cpu"`` のいずれか。それ以外（``"directml"`` など）は
    表引き失敗として扱い、表引きを必要とする自動項目に安全側候補を使う。

    較正値は明示設定と区別できる ``CalibrationValues`` としてだけ受け取る。
    明示設定（正の値）は較正値で上書きしない（固定 batch 次元は較正値とは別の
    より高優先の制約で、明示設定を含む batch を上書きする）。較正は自動（0）の
    項目にだけ効く。表引きが失敗し、かつ表引きの結果を必要とする自動項目が
    ある場合だけ安全側候補を採用する。優先順位は batch が「固定 batch 次元 >
    明示設定 > 較正値 > 表引き（max_batch でクランプ）> 安全側候補」、workers が
    「明示設定 > 較正値 > 表引き > 安全側候補」。固定次元は max_batch を超えて
    も保持する。reason は安全側採用時 ``"table_failed_safe"``、それ以外
    ``"ok"``。
    """
    if calibration is not None and not isinstance(calibration, CalibrationValues):
        raise TypeError("calibration must be CalibrationValues or None")
    max_limit = _validate_limit(max_batch, "max_batch")
    fixed_dim = _validate_limit(fixed_batch_dim, "fixed_batch_dim", maximum=_AUTO_BATCH_MAX)
    normalized_threads = _normalize_onnx_threads(onnx_threads)

    explicit_batch = normalize_hidden_onnx_value(batch_setting, _AUTO_BATCH_MAX)
    explicit_workers = normalize_hidden_onnx_value(workers_setting, _AUTO_WORKER_MAX)

    table_error = False
    table_batch, table_workers = 1, 1
    try:
        raw_table_batch, raw_table_workers = resolve_batch_workers(
            provider_class=provider_class,
            input_size=input_size,
            batch_setting=0,
            workers_setting=0,
            onnx_threads=normalized_threads,
            logical_cores=logical_cores,
            max_batch=max_limit,
        )
        checked_batch = _as_int_value(raw_table_batch)
        checked_workers = _as_int_value(raw_table_workers)
        if (
            checked_batch is None or not (_BATCH_MIN <= checked_batch <= _AUTO_BATCH_MAX)
            or checked_workers is None or not (_WORKERS_MIN <= checked_workers <= _AUTO_WORKER_MAX)
        ):
            raise ValueError("table returned an out-of-range automatic value")
        table_batch, table_workers = checked_batch, checked_workers
    except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError, OverflowError):
        table_error = True
        table_batch, table_workers = 1, 1

    if explicit_batch > 0:
        batch = explicit_batch
        batch_source = "explicit"
    elif calibration is not None and calibration.batch is not None:
        batch = calibration.batch
        batch_source = "calibration"
    else:
        batch = table_batch
        batch_source = "safe_fallback" if table_error else "table"

    if explicit_workers > 0:
        workers = explicit_workers
        workers_source = "explicit"
    elif calibration is not None and calibration.workers is not None:
        workers = calibration.workers
        workers_source = "calibration"
    else:
        workers = table_workers
        workers_source = "safe_fallback" if table_error else "table"

    if fixed_dim is not None:
        batch = fixed_dim
        batch_source = "fixed"
    elif max_limit is not None:
        batch = min(batch, max_limit)
    workers = min(max(_WORKERS_MIN, workers), _AUTO_WORKER_MAX)

    safe_fallback = table_error and (
        batch_source in ("table", "safe_fallback")
        or workers_source in ("table", "safe_fallback")
    )
    return CalibrationAutoResolution(
        values=CalibrationValues(batch=batch, workers=workers),
        batch_source=batch_source,
        workers_source=workers_source,
        safe_fallback=safe_fallback,
        reason="table_failed_safe" if safe_fallback else "ok",
    )


def _context_problems(context: Any) -> list[str]:
    if not isinstance(context, CalibrationContext):
        return ["context is not a CalibrationContext"]
    problems: list[str] = []
    for name in ("app", "model_identity", "effective_provider"):
        value = getattr(context, name)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"context.{name} must be a non-empty string")
    onnx_threads = _as_int_value(context.onnx_threads)
    if onnx_threads is None or onnx_threads < 0 or onnx_threads > _MAX_INT_VALUE:
        problems.append("context.onnx_threads must be a non-negative integer in range")
    max_batch = _as_int_value(context.max_batch) if context.max_batch is not None else None
    if context.max_batch is not None and (max_batch is None or max_batch <= 0):
        problems.append("context.max_batch must be a positive integer or None")
    fixed_dim = _as_int_value(context.fixed_batch_dim) if context.fixed_batch_dim is not None else None
    if context.fixed_batch_dim is not None and (
        fixed_dim is None or not (_BATCH_MIN <= fixed_dim <= _AUTO_BATCH_MAX)
    ):
        problems.append("context.fixed_batch_dim must be an integer in 1..64 or None")
    if context.material_source is not None and context.material_source not in CALIBRATION_MATERIAL_SOURCES:
        problems.append("context.material_source is not a known category")
    return problems


def _payload_base_problems(payload: Any) -> list[str]:
    if not isinstance(payload, Mapping):
        return ["payload is not an object"]
    problems: list[str] = []
    try:
        payload_keys = list(payload)
    except Exception:  # noqa: BLE001 - 列挙できない Mapping は不正
        return ["payload keys are not readable"]
    unknown_keys: list[str] = []
    for key in payload_keys:
        try:
            allowed = key in _ALLOWED_PAYLOAD_KEYS
        except Exception:  # noqa: BLE001 - 比較できないキーも未知扱い
            allowed = False
        if not allowed:
            unknown_keys.append(_safe_ascii_key(key))
    unknown_keys.sort()
    if unknown_keys:
        problems.append("unknown keys: " + ", ".join(unknown_keys))

    if "schema_version" not in payload:
        problems.append("schema_version is required")
    else:
        version = _as_int_value(payload.get("schema_version"))
        if version is None:
            problems.append("schema_version must be an integer")
        elif version > CALIBRATION_SCHEMA_VERSION:
            problems.append("schema_version is a future version")
        elif version != CALIBRATION_SCHEMA_VERSION:
            problems.append("schema_version is not supported")

    for key in ("app", "model_identity", "effective_provider"):
        if key not in payload:
            problems.append(f"{key} is required")
            continue
        value = payload.get(key)
        if not isinstance(value, str) or not _is_clean_string(value) or not value.strip():
            problems.append(f"{key} must be a non-empty UTF-8 string")

    if "onnx_threads" not in payload:
        problems.append("onnx_threads is required")
    else:
        onnx_threads = _as_int_value(payload.get("onnx_threads"))
        if onnx_threads is None or onnx_threads < 0 or onnx_threads > _MAX_INT_VALUE:
            problems.append("onnx_threads must be a non-negative integer in range")

    if "material_source" not in payload:
        problems.append("material_source is required")
    else:
        material_source = payload.get("material_source")
        if not isinstance(material_source, str) or material_source not in CALIBRATION_MATERIAL_SOURCES:
            problems.append("material_source is not a known category")

    if "batch" not in payload:
        problems.append("batch is required")
    else:
        batch = _as_int_value(payload.get("batch"))
        if batch is None or not (_BATCH_MIN <= batch <= _AUTO_BATCH_MAX):
            problems.append(f"batch must be an integer in 1..{_AUTO_BATCH_MAX}")

    if "workers" not in payload:
        problems.append("workers is required")
    else:
        workers = _as_int_value(payload.get("workers"))
        if workers is None or not (_WORKERS_MIN <= workers <= _AUTO_WORKER_MAX):
            problems.append(f"workers must be an integer in 1..{_AUTO_WORKER_MAX}")

    if "composition" not in payload:
        problems.append("composition is required")
    else:
        composition = payload.get("composition")
        if not isinstance(composition, str) or composition not in CALIBRATION_COMPOSITIONS:
            problems.append("composition is not a known value")

    if "full_verification" not in payload:
        problems.append("full_verification is required")
    else:
        if not isinstance(payload.get("full_verification"), bool):
            problems.append("full_verification must be a boolean")

    return problems


def calibration_payload_problems(
    payload: Any,
    *,
    context: CalibrationContext | None = None,
) -> list[str]:
    """保存形式の意味的な検証。空なら有効。

    ``payload`` は dict でもその JSON 文字列でも受け取る（文字列は解釈できなければ
    不正として problems を返す）。context を渡すと無効化キー（アプリ・モデル
    同一性・実効 provider・onnx_threads、指定時は材料の出所区分）と、モデル宣言
    上限・固定 batch 次元との整合も検証する。固定 batch 次元は max_batch より
    優先する（固定次元が上限を超えても矛盾にしない）。不正値は適用しない判断に
    使う（表引きへ戻る）。この関数は形式のみで、合成構成の全体確認ゲートは
    :func:`calibration_save_problems` が見る。
    """
    if isinstance(payload, str):
        parsed, parse_problems = _parse_json_payload(payload)
        if parse_problems:
            return parse_problems
        payload = parsed
    try:
        problems = _payload_base_problems(payload)
    except Exception:  # noqa: BLE001 - 敵対的 Mapping でも problems へ倒す
        return ["payload is not a readable object"]
    if context is None:
        return problems

    context_problems = _context_problems(context)
    problems.extend(context_problems)
    if context_problems or not isinstance(payload, Mapping):
        return problems

    def _text_equal(key: str, expected: str) -> None:
        value = payload.get(key)
        if isinstance(value, str) and value != expected:
            problems.append(f"{key} does not match the current context")

    _text_equal("app", context.app)
    _text_equal("model_identity", context.model_identity)
    _text_equal("effective_provider", context.effective_provider)

    payload_threads = _as_int_value(payload.get("onnx_threads"))
    if payload_threads is not None and payload_threads != context.onnx_threads:
        problems.append("onnx_threads does not match the current context")

    if context.material_source is not None:
        material_source = payload.get("material_source")
        if isinstance(material_source, str) and material_source != context.material_source:
            problems.append("material_source does not match the current context")

    payload_batch = _as_int_value(payload.get("batch"))
    if payload_batch is not None:
        max_batch = context.max_batch
        fixed_dim = context.fixed_batch_dim
        if fixed_dim is not None:
            if payload_batch != fixed_dim:
                problems.append("batch conflicts with fixed_batch_dim")
        elif max_batch is not None and payload_batch > max_batch:
            problems.append("batch exceeds declared max_batch")
    return problems

def calibration_save_problems(
    payload: Any,
    *,
    context: CalibrationContext | None = None,
) -> list[str]:
    """保存してよいかの判定（dict でも JSON 文字列でも受け取る）。

    - 合成構成（synthetic）は全体確認（full_verification=True）がなければ保存しない。
    - 安全側採用（safe_fallback）は全体確認より優先するため全体確認を要求しないが、
      値は安全側候補の定義（workers=1、batch=1。固定 batch 次元がある文脈では
      batch=固定次元・workers=1）と一致しなければ保存しない。固定次元の値は
      ``context.fixed_batch_dim`` からのみ分かるため、固定次元付きの
      ``safe_fallback``（batch=固定次元）は ``context`` を渡したときだけ保存・
      適用・提案抑止を通る（context 省略時は batch=1 の安全側候補だけが通る）。
    - 未知キーは不正として拒否する（未知キー名は ASCII エスケープした診断文字列で
      返し、孤立サロゲートを含んでも UTF-8 で扱える）。
    - ``context=None`` は条件照合の省略（形式と合成構成・安全側候補の既定値だけを
      見る）。``CalibrationContext`` でない値も例外を漏らさず problems を返す
      （安全側採用の値制約は既定の安全側候補で判定する）。
    """
    if isinstance(payload, str):
        parsed, parse_problems = _parse_json_payload(payload)
        if parse_problems:
            return parse_problems
        payload = parsed
    problems = calibration_payload_problems(payload, context=context)
    if not isinstance(payload, Mapping):
        return problems
    try:
        composition = payload.get("composition")
        full_verification = payload.get("full_verification")
        workers_value = _as_int_value(payload.get("workers"))
        batch_value = _as_int_value(payload.get("batch"))
    except Exception:  # noqa: BLE001 - 読めない payload は problem 化
        if "payload is not a readable object" not in problems:
            problems.append("payload is not a readable object")
        return problems
    if composition == "synthetic" and full_verification is not True:
        problems.append("synthetic composition requires full_verification")
    if composition == "safe_fallback":
        expected_batch = 1
        if isinstance(context, CalibrationContext):
            context_fixed = _as_int_value(context.fixed_batch_dim)
            if context_fixed is not None and context_fixed > 0:
                expected_batch = context_fixed
        if workers_value != 1:
            problems.append("safe_fallback requires workers == 1")
        if batch_value != expected_batch:
            problems.append(f"safe_fallback requires batch == {expected_batch}")
    return problems
def make_calibration_payload(
    *,
    app: str,
    model_identity: str,
    effective_provider: str,
    onnx_threads: int,
    material_source: str,
    batch: int,
    workers: int,
    composition: str = "measured",
    full_verification: bool = False,
) -> dict[str, Any]:
    """保存用の dict を作る（形式検証に通らなければ ValueError）。

    形式検証だけを行い、合成構成の全体確認ゲートや安全側採用の値制約は見ない。
    戻り値がそのまま保存可能であることを意味しない。保存可否は
    :func:`calibration_save_problems` または :func:`serialize_calibration` で判定する。
    """
    payload = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "app": app,
        "model_identity": model_identity,
        "effective_provider": effective_provider,
        "onnx_threads": onnx_threads,
        "material_source": material_source,
        "batch": batch,
        "workers": workers,
        "composition": composition,
        "full_verification": full_verification,
    }
    problems = calibration_payload_problems(payload)
    if problems:
        raise ValueError("invalid calibration payload: " + "; ".join(problems))
    return payload


def serialize_calibration(
    payload: Any,
    *,
    context: CalibrationContext | None = None,
) -> str:
    """保存可能な payload を JSON 文字列へ直列化する。

    ``payload`` は dict でもその JSON 文字列でも受け取る（文字列は解釈して dict を
    直列化するため、二重エンコードしない）。保存ゲートに通らない入力、および
    UTF-8 で符号化できない文字列（孤立サロゲート等）は ``ValueError`` にする。
    """
    if isinstance(payload, str):
        parsed, parse_problems = _parse_json_payload(payload)
        if parse_problems:
            raise ValueError("calibration payload is not saveable: " + "; ".join(parse_problems))
        payload = parsed
    problems = calibration_save_problems(payload, context=context)
    if problems:
        raise ValueError("calibration payload is not saveable: " + "; ".join(problems))
    if not isinstance(payload, Mapping):
        raise ValueError(  # noqa: TRY004 - 契約上 serialize の不正入力は ValueError に統一
            "calibration payload is not saveable: payload is not an object")
    text = json.dumps(dict(payload), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"calibration payload is not saveable: {type(exc).__name__}") from exc
    return text


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"invalid JSON constant: {value}")

def _parse_json_payload(text: Any) -> tuple[Any | None, list[str]]:
    """JSON 文字列を解釈する（不正・深すぎる入れ子も例外を外へ出さない）。"""
    if not isinstance(text, str):
        return None, ["calibration payload must be an object or JSON string"]
    try:
        return json.loads(text, parse_constant=_reject_json_constant), []
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        return None, [f"invalid JSON: {type(exc).__name__}"]


def deserialize_calibration(text: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """JSON 文字列を保存形式として読み込む（不正なら (None, problems)）。

    深くネストした JSON や桁あふれを含む入力を含め、例外を外へ出さず
    ``(None, problems)`` に倒す。形式検証のみで、保存可否（合成構成の全体確認・
    安全側採用の値制約）は :func:`calibration_save_problems` が見る。
    """
    if not isinstance(text, str):
        return None, ["calibration text must be a string"]
    parsed, parse_problems = _parse_json_payload(text)
    if parse_problems:
        return None, parse_problems
    problems = calibration_payload_problems(parsed)
    if problems or not isinstance(parsed, dict):
        return None, problems or ["payload is not an object"]
    return parsed, []
def apply_calibration(
    payload: Any,
    *,
    context: CalibrationContext,
) -> CalibrationApplication:
    """保存結果を現在の条件に照らして適用する。無効なら適用しない。

    ``payload`` は dict でもその JSON 文字列でも受け取る。``context`` は必須で
    ``CalibrationContext`` だけを受理する（``None`` や非 context は条件照合を
    省略せず problems 付きの不適用にする）。解釈不能・深すぎる入れ子・意味的に
    不正な値・条件不一致はすべて不適用（values=None, problems 付き）に倒し、
    呼び出し側は表引きへ戻る。
    """
    if not isinstance(context, CalibrationContext):
        return CalibrationApplication(
            values=None, problems=("context must be a CalibrationContext",))
    if isinstance(payload, str):
        parsed, parse_problems = _parse_json_payload(payload)
        if parse_problems:
            return CalibrationApplication(values=None, problems=tuple(parse_problems))
        payload = parsed
    problems = calibration_save_problems(payload, context=context)
    if problems:
        return CalibrationApplication(values=None, problems=tuple(problems))
    if not isinstance(payload, Mapping):
        return CalibrationApplication(values=None, problems=("payload is not an object",))
    values = CalibrationValues(batch=payload["batch"], workers=payload["workers"])
    return CalibrationApplication(values=values, problems=())
def calibration_proposal_suppressed(
    *,
    payload: Any = None,
    context: CalibrationContext | None = None,
    batch_setting: Any = 0,
    workers_setting: Any = 0,
) -> bool:
    """較正提案を抑止するかの純粋判定。

    有効な保存結果（dict またはその JSON 文字列）があるか、明示設定（正の
    batch/workers 設定）があれば True。不正・条件不一致の保存結果や解釈できない
    文字列は抑止に使わない。
    """
    if (
        normalize_hidden_onnx_value(batch_setting, _AUTO_BATCH_MAX) > 0
        or normalize_hidden_onnx_value(workers_setting, _AUTO_WORKER_MAX) > 0
    ):
        return True
    if payload is None:
        return False
    if context is None:
        return not calibration_save_problems(payload)
    return not calibration_save_problems(payload, context=context)
def _normalize_stored_payload(
    value: Any,
    context: CalibrationContext,
) -> tuple[dict[str, Any] | None, list[str]]:
    """保存層へ入る値（dict または JSON 文字列）を検証して dict に揃える。"""
    if value is None:
        return None, []
    if isinstance(value, str):
        parsed, parse_problems = _parse_json_payload(value)
        if parse_problems:
            return None, parse_problems
        value = parsed
    problems = calibration_save_problems(value, context=context)
    if problems:
        return None, problems
    if not isinstance(value, Mapping):
        return None, ["payload is not an object"]
    return dict(value), []


def transition_calibration_storage(
    existing: Any,
    new: Any,
    *,
    context: CalibrationContext,
) -> CalibrationTransition:
    """再較正の結果を保存層へ反映する遷移。

    - 新しい結果が保存可能なら更新する。
    - 再較正が失敗（None または保存不可）なら、条件が変わっていない旧い有効結果を
      保持する。条件変化で無効化された旧結果は保持しない（破棄する）。
    - ``existing`` / ``new`` は dict でもその JSON 文字列でも受け取る。
      戻り値の ``payload`` は常に dict（または None）へ揃える。
    - 呼び出し側の規約: 較正の実行が失敗・キャンセル・判定不能だったときは
      ``new`` に ``None`` を渡す（``safe_fallback`` などの代替 payload を渡すと
      正当な新結果として旧結果を上書きし、提案抑止が効く状態になる）。
    - ``context`` は必須で ``CalibrationContext`` だけを受理する。``None`` や
      非 context では条件照合を省略せず、新旧どちらの結果も保持・更新せず
      ``dropped``（payload=None、problems 付き）に倒す。
    """
    if not isinstance(context, CalibrationContext):
        return CalibrationTransition(
            payload=None,
            action="dropped",
            problems=("context must be a CalibrationContext",),
        )
    new_payload, new_problems = _normalize_stored_payload(new, context)
    if new_payload is not None:
        return CalibrationTransition(payload=new_payload, action="updated", problems=())

    old_payload, old_problems = _normalize_stored_payload(existing, context)
    if old_payload is not None:
        return CalibrationTransition(
            payload=old_payload,
            action="kept_previous",
            problems=tuple(new_problems),
        )
    return CalibrationTransition(
        payload=None,
        action="dropped",
        problems=tuple(new_problems) if new is not None else tuple(old_problems),
    )
