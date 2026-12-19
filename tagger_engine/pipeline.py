"""tagger-engine pipeline: preprocessing pool + single-session batch inference.

コーディネータ（呼び出し側のワーカースレッド）で適格判定・回収・推論・
最終処分を行う。進捗・停止・書込はコールバックで受け、コールバックは
コーディネータスレッドから呼ばれる。前処理ワーカーはエンジン側が所有し、
実行終了時に必ず閉じる。
"""
from __future__ import annotations

import inspect
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor
from concurrent.futures import wait as _futures_wait
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

from . import measure as _measure
from .budget import MemoryBudget, budget_capable, resolve_budget_bytes
from .core import (
    PreparedItem,
    TagResult,
    _max_batch_for_provider,
    _normalize_onnx_threads,
    _tensor_bytes_estimate,
    log_dbg,
    resolve_batch_workers,
)
from .core import np as _np
from .providers import classify_provider

PROGRESS_SIGNAL_BUDGET = 200


def _progress_step_for(total: int, budget: int = PROGRESS_SIGNAL_BUDGET) -> int:
    if total <= 0:
        return 1
    return max(1, -(-total // max(1, budget)))


@dataclass
class EngineItemContext:
    """1件ぶんの文脈。書込コールバックへそのまま渡される。"""
    index: int
    total: int
    image_path: Path
    output_path: Path
    mode: str = "overwrite"
    existed: bool = False
    decision: str | None = None
    relative_path: Any = None


@dataclass(frozen=True)
class ItemStatus:
    """1ページ分の最終状態。status は success 系と区別できる語彙で返す。"""
    index: int
    path: Path
    status: str  # written / unchanged / corrupt / error / skipped_duplicate / skipped_existing / cancelled
    reason: str = ""


@dataclass
class PipelineResult:
    """パイプライン1回分の集計とページ単位の状態。"""
    total: int
    changes: list = field(default_factory=list)
    failed: list = field(default_factory=list)
    items: list = field(default_factory=list)
    written: int = 0
    skipped: int = 0
    unchanged: int = 0
    errors: int = 0
    stopped_at: int | None = None
    effective_batch: int = 0
    effective_workers: int = 0

    @property
    def appended(self) -> int:
        return sum(1 for change in self.changes if getattr(change, "was_append", False))


@dataclass
class PipelineHooks:
    """呼び出し側が注入する結線。書込・ダイアログ・既存判定はアプリ側の責務。

    フック契約:
    - 全フックはコーディネータスレッドから直列に呼ばれる（スレッドセーフな
      共有状態は呼び出し側の責務。エンジン内部状態は触らないこと）。
    - ``write_fn(ctx, tag_result, account)`` は書込完了後に ``account(change)``
      を最大1回呼んでよい（二重呼出しは無視される）。戻り値の kind は
      "written" / "unchanged" / "error" のいずれか。未知の kind は error 扱い。
      通常の例外はその1件の error として会計される（MemoryError と
      BaseException は致命的経路へ伝播する）。
    - ``progress_cb`` は最終処分後に予算間引きで呼ばれる（コーディネータ
      スレッド）。例外は致命的として伝播するが、計上済み件は二重計上しない。
    - ``resolve_ask_fn`` は ASK flush 時点でのみ呼ばれる。戻り値は
      "skip" / "overwrite" / "append"。
    """
    output_path_for: Callable[[Path], Path]
    relative_path_for: Callable[[Path], Any]
    exists_fn: Callable[[Path], bool]
    write_fn: Callable[[EngineItemContext, TagResult, Callable[[Any], None]], tuple[str, Any]]
    mode: str = "overwrite"  # ask / overwrite / skip / append
    ask_target_fn: Callable[[Path], bool] | None = None
    resolve_ask_fn: Callable[[Path], str | None] | None = None  # "skip" / "overwrite" / "append"
    log_fn: Callable[[str, str], None] | None = None
    localize: Callable[..., str] | None = None
    on_accounted: Callable[[Any], None] | None = None
    # 重複判定のキー比較を大文字小文字無視にするか（txt衝突対策の既定は True）。
    # 結果列API（collect_tag_results）は入力キーそのもので判定するため False を渡す。
    duplicate_casefold: bool = True


def _duplicate_indices(image_paths, output_path_for, *, casefold: bool = True) -> dict[int, int]:
    first_seen: dict[str, int] = {}
    duplicates: dict[int, int] = {}
    for index, image_path in enumerate(image_paths):
        key = str(output_path_for(image_path))
        if casefold:
            key = key.casefold()
        first = first_seen.setdefault(key, index)
        if first != index:
            duplicates[index] = first
    return duplicates


def duplicate_output_indices(image_paths, output_path_for, *,
                             casefold: bool = True) -> dict[int, int]:
    """同じ出力先へ書こうとする入力を検出する（書込フックから切り離した純関数）。

    戻り値は ``{重複した index: 最初に現れた index}``。書込の要否・重複の処分
    （skip するか、別名にするか、そのまま書くか）は利用側の責任で、ここでは
    何も書かない・何もスキップしない。``output_path_for`` は 1 引数の callable。
    ``casefold=False`` は出力パスの大文字小文字を区別する（同名別拡張子の
    テキスト出力を別物として扱う場合）。
    """
    return _duplicate_indices(image_paths, output_path_for, casefold=casefold)


@dataclass(frozen=True)
class StreamItem:
    """``iter_tag_results`` が完了順に返す 1 件。

    ``status`` は ``"success"``（タグ付け完了）／``"corrupt"``（画像読込失敗）／
    ``"error"``（推論失敗・非対応モデル）／``"cancelled"``（停止で推論しなかった）。
    ``result`` は成功時のみ ``TagResult``。``scores`` は ``raw_scores=True`` の
    ときだけ、``infer_prepared_scores`` の対応する行の float64 コピー
    （長さ＝タグ数）が入る。``error`` は例外オブジェクトではなく
    ``"型名: メッセージ"`` の文字列だけを持つ（例外を保持しない）。
    """
    index: int
    path: Path
    status: str
    result: Any = None
    scores: Any = None
    error: str = ""


def _describe_error(cause) -> str:
    """例外を保持せずに済む文字列化（型名とメッセージだけ）。"""
    if cause is None:
        return ""
    return f"{type(cause).__name__}: {cause}"


@dataclass
class _WriteOutcome:
    kind: str
    change: Any = None


def _entry_signature_problems(tagger) -> list[str]:
    """パイプライン経路が要求する呼び出し形を満たさない箇所を列挙する。

    ``_pipeline_compatible`` と同じ ``inspect.signature().bind`` で判定する
    （引数の数だけでは位置専用・キーワード専用・必須キーワードを見逃す）。
    """
    problems: list[str] = []
    sentinel = object()
    for label, method in (("prepare_one", "prepare_one"),
                          ("infer_prepared_scores", "infer_prepared_scores")):
        func = getattr(tagger, method, None)
        if not callable(func):
            continue
        try:
            inspect.signature(func).bind(sentinel)
        except (TypeError, ValueError) as exc:
            problems.append(f"{label}(...) is not callable with one positional argument "
                            f"({type(exc).__name__})")
    infer = getattr(tagger, "infer_prepared", None)
    if callable(infer):
        try:
            inspect.signature(infer).bind(
                [], thresholds=None, max_tags=None, stats=None)
        except (TypeError, ValueError) as exc:
            problems.append("infer_prepared(items, thresholds=..., max_tags=..., stats=...) "
                            f"cannot be bound ({type(exc).__name__})")
    return problems


def _pipeline_entry_problem(tagger) -> str | None:
    """パイプライン入口の移行判定（S2 の二段入口を含む）。

    ``prepare_one`` が呼べるのに他の要件・シグネチャが欠ける場合は「直列へ
    静かに落とす」のではなく明示的に失敗させる（外部タガーが無言で直列化される
    形を禁止）。``prepare_one`` 自体が無い／None の場合は、直列経路の明示的な
    選択とみなす。
    """
    prepare = getattr(tagger, "prepare_one", None)
    if not callable(prepare):
        return None
    missing: list[str] = []
    for attr in ("session", "inference_config", "tags", "tag_meta_lookup",
                 "effective_provider", "input_batch_dim", "unsupported_reason"):
        if not hasattr(tagger, attr):
            missing.append(attr)
    for method in ("infer_prepared", "infer_prepared_scores"):
        if not callable(getattr(tagger, method, None)):
            missing.append(method)
    missing.extend(_entry_signature_problems(tagger))
    if missing:
        return ("tagger has a callable prepare_one but is missing the pipeline "
                f"interface ({', '.join(sorted(missing))}); refusing to fall back to "
                "the serial path silently")
    return None


def _pipeline_compatible(tagger) -> bool:
    """タガーがパイプライン経路に必要なインターフェースを全て持つか。

    属性 session / inference_config / tags / tag_meta_lookup /
    effective_provider / input_batch_dim / unsupported_reason を持ち、
    ``prepare_one`` / ``infer_prepared`` / ``infer_prepared_scores`` が
    パイプラインと同じ呼び出し形で束縛できる場合だけ True。
    シグネチャ判定は ``_entry_signature_problems`` と共通（同じ規則）。
    """
    for attr in ("session", "inference_config", "tags", "tag_meta_lookup",
                 "effective_provider", "input_batch_dim", "unsupported_reason"):
        if not hasattr(tagger, attr):
            return False
    for method in ("prepare_one", "infer_prepared", "infer_prepared_scores"):
        if not callable(getattr(tagger, method, None)):
            return False
    return not _entry_signature_problems(tagger)


class _PipelineStop(Exception):
    """停止チェックポイントで停止を検出した内部シグナル。"""


class _PipelineFixedFailure(Exception):
    """固定バッチ推論が失敗し、残りも推論せず error 化する内部シグナル。"""

    def __init__(self, batch_indices, cause):
        super().__init__(str(cause))
        self.batch_indices = list(batch_indices)
        self.cause = cause


class _PipelineUnsupportedNow(Exception):
    """生成対象外入力のまま初回推論も失敗し、後発で非対応化する内部シグナル。"""

    def __init__(self, batch_indices, cause, reason):
        super().__init__(reason)
        self.batch_indices = list(batch_indices)
        self.cause = cause
        self.reason = reason


def measure_stats(clock, budget, queue_depth_max: int,
                  leaked_bytes: int | None = None, *,
                  workers: int | None = None,
                  stage_stats: dict[str, Any] | None = None) -> dict:
    """S0 の計測 stats（コーディネータ時間・深度・バジェット）を 1 つにまとめる。

    ``leaked_bytes`` は「後始末の安全解放の前」に測った漏れ（完了済みなのに
    解放されていない取得分＋解放呼び出し自体が無く残量と追跡分が食い違う分）。
    実行中の future が保持している分は漏れではない。渡されない場合は残量で
    代用する（後方互換）。``workers`` と ``stage_stats`` を渡すと、計測区間の
    二重判定（第二指標・段内訳・閾値照合）まで完成させて ``measurement`` に入れる。
    """
    stats = clock.as_stats()
    stats["queue_depth_max"] = int(queue_depth_max)
    if budget is not None:
        budget_stats = budget.as_stats()
        budget_stats["pixel_budget_leaked_bytes"] = (
            int(leaked_bytes) if leaked_bytes is not None else int(budget.reserved_bytes))
        stats.update(budget_stats)
        stats["pixel_budget_oversize_active"] = bool(
            getattr(budget, "oversize_active", False))
    stage_source = stage_stats if isinstance(stage_stats, dict) else stats
    base_measurement = stats.get("measurement")
    if isinstance(base_measurement, dict):
        completed = _measure.complete_measurement(
            base_measurement,
            stage_stats=stage_source,
            workers=workers,
            preprocess_worker_s=float(stage_source.get("preprocess_worker_s", 0.0) or 0.0),
            queue_depth_max=int(queue_depth_max),
            head_blocked_s=float(stats.get("head_blocked_s", 0.0) or 0.0),
        )
        stats["measurement"] = completed
    return stats


class _TaggingPipeline:
    """タグ付けパイプラインのコーディネータ（単一ワーカースレッドで動く）。

    適格判定 → 前処理プールへの投入 → 入力順の回収 → バッチ推論 →
    書込・会計・進捗を全てここで行う。各 index は入力順に最終処分され、
    カウンタ加算は最終処分への遷移時に一度だけ行う。
    """

    def __init__(self, *, tagger, image_paths, thresholds, max_tags,
                 batch_setting, workers_setting, onnx_threads_setting, hooks,
                 progress_cb, stop_checker, failed_paths, stats, unsupported_reason=None,
                 detect_duplicates: bool = True):
        self.tagger = tagger
        self.hooks = hooks
        self.thresholds = thresholds
        self.max_tags = max_tags
        self.image_paths = list(image_paths)
        self.decision_resolver = hooks.resolve_ask_fn
        self.log_gui_cb = hooks.log_fn
        self.stop_checker = stop_checker
        self.get_string_fn = hooks.localize if hooks.localize else (lambda section, key, **kw: str(key))
        self.progress_cb = progress_cb
        self.failed_paths = failed_paths
        self.changes_out = None  # 外部リストへの追記は on_accounted フック経由で行う
        self.stats = stats
        if hooks.mode not in ("ask", "overwrite", "skip", "append"):
            raise ValueError(f"unknown pipeline mode: {hooks.mode!r}")
        self.mode: str = hooks.mode
        self.total = len(self.image_paths)
        self.step = _progress_step_for(self.total) if self.total else 1
        self.result = PipelineResult(total=self.total)
        # 重複検出は「同じ出力先へ書くか」の判定。書込を持たない入口
        # （iter_tag_results）は同じ入力パスでも別件として扱うため切れる。
        self.duplicates = (
            _duplicate_indices(self.image_paths, self._output_for,
                               casefold=hooks.duplicate_casefold)
            if detect_duplicates else {})
        self.seen_failed: set[Path] = set(failed_paths or ())

        self.contexts: dict[int, EngineItemContext] = {}
        # 保持中の最終処分（kind: duplicate / existing_skip / error）
        self.dispositions: dict[int, tuple[str, EngineItemContext, Any]] = {}
        self.head = 0            # 次に最終処分する index
        self.elig_ptr = 0        # 次に適格判定する index
        self.ask_pending: int | None = None
        self.answered_single: set[int] = set()
        self.pending_submit: deque[int] = deque()
        self.futures: dict[int, Any] = {}
        self.prepared: dict[int, PreparedItem] = {}
        self.reservations: dict[int, int] = {}
        self.reserved_bytes = 0
        self.executor = None
        self.first_submit_at: float | None = None
        self.last_collect_at: float | None = None
        self.last_result_at: float | None = None
        self.stop_logged = False
        self._any_inference_success = False
        self._accounted_written: set[int] = set()
        self._accounted_finalized: set[int] = set()
        self.inference_disabled_reason = unsupported_reason
        self.inference_disabled: bool = bool(unsupported_reason)
        # S0: コーディネータの排他的時間会計。
        self.clock = _measure.CoordinatorClock()
        self.queue_depth_max = 0
        self._budget_wait_since: float | None = None
        # S2 暫定: 画素バジェット（二段入口を持つタガーだけが対象）。
        self.budget = (MemoryBudget(resolve_budget_bytes(tagger))
                       if (budget_capable(tagger) and not unsupported_reason) else None)
        self.probes: dict[int, Any] = {}
        self.budget_held: dict[int, int] = {}
        self._budget_waiting = False
        self._budget_leaked: int | None = None
        # stats を使い回す呼び出しでも内数が前 run 分を含まないよう、開始時の
        # core 記録を控える。
        if isinstance(stats, dict):
            self._stats_at_start = {
                key: ({inner_key: (dict(inner_value)
                                  if isinstance(inner_value, dict) else inner_value)
                       for inner_key, inner_value in value.items()}
                      if isinstance(value, dict) else value)
                for key, value in stats.items()
            }
        else:
            self._stats_at_start = {}
        self.fixed_dim = getattr(tagger, "input_batch_dim", None)
        if not isinstance(self.fixed_dim, int) or isinstance(self.fixed_dim, bool) or self.fixed_dim <= 0:
            self.fixed_dim = None

        cfg = getattr(tagger, "inference_config", None)
        size = getattr(cfg, "input_size", 448)
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            size = 448
        self.input_size = size
        extra_names = getattr(cfg, "extra_inputs", ()) or ()
        self.item_bytes_estimate = _tensor_bytes_estimate(size)
        if "padding_mask" in extra_names:
            self.item_bytes_estimate += size * size * 4

        provider_class = classify_provider(str(getattr(tagger, "effective_provider", "") or ""))
        self.provider_class = provider_class
        # モデルが宣言した batch 上限（inference.max_batch の正規化タプルから
        # 現在の provider 分類ぶんを引く。宣言が無ければ None で従来どおり）。
        self.model_max_batch = _max_batch_for_provider(
            getattr(cfg, "max_batch", ()), provider_class)
        onnx_threads = _normalize_onnx_threads(onnx_threads_setting)
        self.onnx_threads_setting = onnx_threads
        # 入力順の先頭閉塞を計測するか（ストリーミング版は False）。
        self.report_head_blocked = True
        if unsupported_reason:
            # 非対応モデルでは自動値計算を行わず、基準バッチは1に固定する
            # （適格判定差の上限もこの基準で決まる）。
            resolved_batch, resolved_workers = 1, 1
        else:
            resolved_batch, resolved_workers = resolve_batch_workers(
                provider_class=provider_class,
                input_size=size,
                batch_setting=batch_setting,
                workers_setting=workers_setting,
                onnx_threads=onnx_threads,
                max_batch=self.model_max_batch,
            )
        self.base_batch = self.fixed_dim if self.fixed_dim else resolved_batch
        self.workers = resolved_workers
        self.result.effective_batch = self.base_batch
        self.result.effective_workers = self.workers
        self.cap = self.base_batch
        self.byte_cap = max(128 * 1024 * 1024, self.base_batch * self.item_bytes_estimate)
        self.window_cap = self.base_batch * 2
        self.gap_cap = self.base_batch * 3

        if self.stats is not None:
            if unsupported_reason:
                self.stats['final_cap'] = 0
            elif self.fixed_dim:
                self.stats['final_cap'] = self.fixed_dim
            else:
                self.stats['final_cap'] = self.cap
            self.stats['effective_batch'] = int(self.base_batch)
            self.stats['effective_workers'] = int(self.workers)
            self.stats['fixed_batch_dim'] = self.fixed_dim
        if not unsupported_reason:
            # 実効値のデバッグログ（GUI には出さない。新規言語キーは追加しない）。
            log_dbg(
                f"onnx pipeline: effective provider={getattr(tagger, 'effective_provider', '')!r} "
                f"class={provider_class} batch={self.base_batch} workers={self.workers} "
                f"onnx_threads={onnx_threads}"
            )

    # --- 基本部品 ---------------------------------------------------------
    def _output_for(self, path: Path) -> Path:
        return self.hooks.output_path_for(path)

    def _msg(self, key: str, plain: str, **kw) -> str:
        # ローカライズが注入されていれば従来キーで、なければ素の英語文で出す
        # （エンジン単体ではアプリの言語キーを前提にしない）。
        if self.hooks.localize:
            return self.hooks.localize("TaggerCore", key, **kw)
        return plain.format(**kw) if kw else plain

    def _log_gui(self, message: str, color: str = "black") -> None:
        if self.log_gui_cb:
            self.log_gui_cb(message, color)

    def _index_str(self, ctx: EngineItemContext) -> str:
        return f"[{ctx.index + 1}/{ctx.total}]"

    def _stopped(self) -> bool:
        return bool(self.stop_checker and self.stop_checker())

    def _emit_stop_once(self) -> None:
        if not self.stop_logged:
            self.stop_logged = True
            self._log_gui(self._msg("Tagging_Process_Aborted_By_User", "Tagging process aborted by user"), "red")
            log_dbg(self._msg("Tagging_Process_Aborted_By_User_Debug", "Tagging process aborted by user (debug)"))

    def _mark_failed(self, path: Path) -> None:
        if path in self.seen_failed:
            return
        self.seen_failed.add(path)
        self.result.failed.append(path)
        if self.failed_paths is not None:
            self.failed_paths.append(path)

    def _emit_progress(self, done: int) -> None:
        if self.progress_cb and (done % self.step == 0 or done == self.total):
            self.progress_cb(done, self.total)

    def _has_unemitted_cancelled_sweep(self) -> bool:
        """順序保証版は掃引 cancelled を持たないため常に False。"""
        return False

    def _note_result_fixed(self) -> None:
        """最後の結果が確定した時点で計測区間を閉じる。"""
        if self.head >= self.total and self.first_submit_at is not None:
            now = perf_counter()
            if self.last_result_at is None:
                self.last_result_at = now
            if self.clock.measurement_active():
                self.clock.mark_measure_end(now=now)

    def _add_prep_stats(self, item: PreparedItem) -> None:
        if self.stats is None:
            return
        self.stats['load_s'] = float(self.stats.get('load_s', 0.0)) + item.load_s
        self.stats['preprocess_worker_s'] = float(self.stats.get('preprocess_worker_s', 0.0)) + item.preprocess_s
        decode_s = float(getattr(item, 'decode_s', 0.0) or 0.0)
        if decode_s <= 0.0:
            decode_s = float(item.load_s)
        resize_s = float(getattr(item, 'resize_s', 0.0) or 0.0)
        normalize_s = float(getattr(item, 'normalize_s', 0.0) or 0.0)
        # 内訳が無い旧フェイク等で preprocess_s を resize/normalize に捏造しない。
        _measure.record_stage_stat(self.stats, 'decode', decode_s)
        _measure.record_stage_stat(self.stats, 'resize', resize_s)
        _measure.record_stage_stat(self.stats, 'normalize', normalize_s)

    def _run_local_stats(self) -> dict[str, Any]:
        """今回 run の増分だけの段別 stats（使い回し dict の前 run 分を除く）。"""
        current = self.stats if isinstance(self.stats, dict) else {}
        previous = self._stats_at_start if isinstance(self._stats_at_start, dict) else {}

        def _num(source: dict[str, Any], key: str) -> float:
            value = source.get(key, 0.0)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return 0.0
            return float(value)

        local: dict[str, Any] = {}
        for stage in _measure.STAGE_NAMES:
            key = f"{stage}_s"
            local[key] = max(0.0, _num(current, key) - _num(previous, key))
            nkey = f"{stage}_n"
            current_n = int(max(0.0, _num(current, nkey)))
            previous_n = int(max(0.0, _num(previous, nkey)))
            local[nkey] = max(0, current_n - previous_n)
        for key in ("load_s", "preprocess_worker_s", "preprocess_s",
                    "inference_s", "postprocess_s", "write_s", "eligibility_s",
                    "infer_calls", "infer_failed_calls", "inference_errors"):
            local[key] = max(0.0, _num(current, key) - _num(previous, key))
        current_hist = current.get("batch_hist")
        previous_hist = previous.get("batch_hist")
        hist: dict[str, dict[str, int]] = {}
        for bucket in _measure.BATCH_HIST_BUCKETS:
            bucket_data = current_hist.get(bucket) if isinstance(current_hist, dict) else None
            prev_data = previous_hist.get(bucket) if isinstance(previous_hist, dict) else None
            out_bucket: dict[str, int] = {}
            keys = set()
            if isinstance(bucket_data, dict):
                keys.update(str(k) for k in bucket_data)
            if isinstance(prev_data, dict):
                keys.update(str(k) for k in prev_data)
            for key in sorted(keys):
                cur_count = 0
                prev_count = 0
                if isinstance(bucket_data, dict):
                    cur_count = int(max(0.0, _num(bucket_data, key)))
                if isinstance(prev_data, dict):
                    prev_count = int(max(0.0, _num(prev_data, key)))
                diff = cur_count - prev_count
                if diff > 0:
                    out_bucket[key] = diff
            hist[bucket] = out_bucket
        local["batch_hist"] = hist
        current_fail = current.get("infer_failed_by_stage")
        previous_fail = previous.get("infer_failed_by_stage")
        failed_by_stage: dict[str, int] = {}
        if isinstance(current_fail, dict):
            for key in current_fail:
                cur_val = int(max(0.0, _num(current_fail, str(key))))
                prev_val = 0
                if isinstance(previous_fail, dict):
                    prev_val = int(max(0.0, _num(previous_fail, str(key))))
                diff = cur_val - prev_val
                if diff > 0:
                    failed_by_stage[str(key)] = diff
        local["infer_failed_by_stage"] = failed_by_stage
        local["failed_items"] = int(self.result.errors)
        return local

    def _release_reservation(self, idx: int) -> None:
        amount = self.reservations.pop(idx, 0)
        self.reserved_bytes -= amount

    # --- 最終処分 ---------------------------------------------------------
    def _record_status(self, idx: int, status: str, reason: str = "") -> None:
        self.result.items.append(ItemStatus(index=idx, path=self.image_paths[idx], status=status, reason=reason))

    def _finalize_disposition(self, idx: int, *, emit_progress: bool = True) -> None:
        self._release_budget(idx)
        self.answered_single.discard(idx)
        # ログ例外で中断しても再計上しないための印（計上はこの後の分岐で行う）。
        self._accounted_finalized.add(idx)
        kind, ctx, payload = self.dispositions.pop(idx)
        current_index_str = self._index_str(ctx)
        if kind == "duplicate":
            self.result.skipped += 1
            self._record_status(idx, "skipped_duplicate",
                                reason=f"duplicate of index {self.duplicates.get(idx)}")
            log_dbg(f"tagging: {ctx.image_path} shares {ctx.output_path.name} with an "
                    f"earlier image in this batch; skipping it.")
            self._log_gui(self._msg(
                "Tag_Skipped_Duplicate_Output",
                "skipped duplicate output {output_path_name} at {current_index_str}",
                current_index_str=current_index_str, output_path_name=ctx.output_path.name), "orange")
        elif kind == "existing_skip":
            self.result.skipped += 1
            self._record_status(idx, "skipped_existing", reason="existing txt")
            log_dbg(self._msg(
                "Tag_Output_Skipped_Existing_File",
                "skipped existing file at {current_index_str}: {relative_path}",
                current_index_str=current_index_str, relative_path=str(ctx.relative_path)))
        else:  # error
            self.result.errors += 1
            _prep0 = payload.get("prep") if isinstance(payload, dict) else None
            self._record_status(idx, "corrupt" if (_prep0 is not None and getattr(_prep0, "error_kind", None) == "load") else "error")
            self._mark_failed(ctx.image_path)
            prep: PreparedItem | None = payload.get("prep") if isinstance(payload, dict) else None
            if prep is not None:
                self._add_prep_stats(prep)
            cause = payload.get("cause") if isinstance(payload, dict) else None
            if cause is not None and prep is not None and prep.error_kind == "load":
                log_dbg(self._msg(
                    "Image_Load_Failed",
                    "image load failed at {current_index_str}: {relative_path} ({type_e_name}: {e})",
                    current_index_str=current_index_str,
                    relative_path=str(ctx.relative_path), type_e_name=type(cause).__name__, e=str(cause)))
                self._log_gui(self._msg(
                    "Image_Load_Failed_Short",
                    "failed to load {relative_path_name} at {current_index_str}",
                    current_index_str=current_index_str,
                    relative_path_name=ctx.relative_path.name), "red")
            else:
                log_dbg(self._msg(
                    "Tag_Inference_Failed",
                    "inference failed at {current_index_str}: {relative_path} ({type_e_name}: {e})",
                    current_index_str=current_index_str,
                    relative_path=str(ctx.relative_path),
                    type_e_name=type(cause).__name__ if cause else "RuntimeError",
                    e=str(cause) if cause else "inference unavailable"))
                self._log_gui(self._msg(
                    "Tag_Inference_Failed_Short",
                    "inference failed for {relative_path_name} at {current_index_str}",
                    current_index_str=current_index_str,
                    relative_path_name=ctx.relative_path.name), "red")
        self._release_reservation(idx)
        self.head = idx + 1
        self._note_result_fixed()
        if emit_progress:
            self._emit_progress(self.head)

    def _finalize_write_outcome(self, idx: int, outcome: _WriteOutcome, *, emit_progress: bool = True) -> None:
        self._release_budget(idx)
        # 書込直前の再確認（_write_item）で既存SKIPへ回された場合は、
        # 書込結果ではなく既存側の処分として数える。
        if idx in self.dispositions:
            self._finalize_disposition(idx, emit_progress=emit_progress)
            return
        self.answered_single.discard(idx)
        ctx = self.contexts[idx]
        if idx in self._accounted_written:
            self._record_status(idx, "written")
        elif outcome.kind == "written":
            self._on_written_account(idx, outcome.change)
            self._record_status(idx, "written")
        elif outcome.kind == "unchanged":
            self.result.unchanged += 1
            self._record_status(idx, "unchanged")
        elif outcome.kind == "error" and idx in self._accounted_written:
            self._record_status(idx, "written")
        elif outcome.kind == "error":
            self._record_status(idx, "error")
            self.result.errors += 1
            self._mark_failed(ctx.image_path)
        self.head = idx + 1
        self._note_result_fixed()
        if emit_progress:
            self._emit_progress(self.head)

    def _on_written_account(self, idx: int, change) -> None:
        # 書込直後（成功ログ・進捗より先）に結果とカウンタを確定させる。
        # account コールバックは1件につき最大1回だけ効く（二重呼出しは無視）。
        if idx in self._accounted_written:
            return
        self.result.written += 1
        self.result.changes.append(change)
        self._accounted_written.add(idx)
        if self.hooks.on_accounted is not None:
            try:
                self.hooks.on_accounted(change)
            except MemoryError:
                raise
            except Exception as cb_error:
                log_dbg(f"onnx pipeline: on_accounted callback failed for index {idx}: {cb_error!r}")

    def _write_item(self, idx: int, tag_result) -> _WriteOutcome:
        with self.clock.state("write"):
            return self._write_item_inner(idx, tag_result)

    def _write_item_inner(self, idx: int, tag_result) -> _WriteOutcome:
        ctx = self.contexts[idx]
        write_start = perf_counter()
        try:
            # 先読み時に不在だった出力先が、推論完了までに作られている場合がある。
            # 先読み時の existed/decision のまま書くと、SKIP は既存ファイルを
            # 上書きし、ASK は確認せず、APPEND は追記せず置き換えてしまう。
            # 書込直前に再確認し、現在の状態へモード規則を適用し直す。
            if ctx.existed and not self.hooks.exists_fn(ctx.output_path):
                # 既存だったファイルが推論中に消えた場合は、新規書込として扱う。
                ctx.existed = False
                ctx.decision = None
            if not ctx.existed and self.hooks.exists_fn(ctx.output_path):
                if self.mode == "skip":
                    self.dispositions[idx] = ("existing_skip", ctx, None)
                    return _WriteOutcome(kind="unchanged", change=None)
                if self.mode == "ask":
                    if self.hooks.resolve_ask_fn is None:
                        self.dispositions[idx] = ("existing_skip", ctx, None)
                        return _WriteOutcome(kind="unchanged", change=None)
                    if self._stopped():
                        raise _PipelineStop()
                    decision = self.hooks.resolve_ask_fn(ctx.output_path)
                    if decision not in ("skip", "overwrite", "append"):
                        log_dbg(f"onnx pipeline: resolve_ask_fn returned {decision!r}; treating as skip")
                        decision = "skip"
                    if decision == "skip":
                        self.dispositions[idx] = ("existing_skip", ctx, None)
                        return _WriteOutcome(kind="unchanged", change=None)
                    ctx.decision = decision
                elif self.mode == "append":
                    ctx.decision = "append"
                ctx.existed = True
            kind, change = self.hooks.write_fn(
                ctx, tag_result, lambda ch: self._on_written_account(idx, ch))
            if kind not in ("written", "unchanged", "error"):
                log_dbg(f"onnx pipeline: write_fn returned unknown kind {kind!r} for index {idx}; treating as error")
                kind, change = "error", None
            return _WriteOutcome(kind=kind, change=change)
        except _PipelineStop:
            raise
        except MemoryError:
            raise
        except Exception as write_error:
            # 書込側の想定外例外はその1件のerrorとして会計し、全体は止めない。
            # （MemoryError と BaseException は致命的経路へそのまま伝播する。）
            log_dbg(f"onnx pipeline: write_fn failed for index {idx}: {write_error!r}")
            return _WriteOutcome(kind="error", change=None)
        finally:
            if self.stats is not None:
                self.stats['write_s'] = float(self.stats.get('write_s', 0.0)) + (perf_counter() - write_start)

    # --- 適格判定 ---------------------------------------------------------
    def _eligibility(self, idx: int) -> str:
        """1件の適格判定を行う。戻り値は duplicate/existing/ask/eligible/error。"""
        with self.clock.state("eligibility"):
            return self._eligibility_inner(idx)

    def _eligibility_inner(self, idx: int) -> str:
        started = perf_counter()
        try:
            ctx = EngineItemContext(
                index=idx, total=self.total, image_path=self.image_paths[idx],
                output_path=self._output_for(self.image_paths[idx]), mode=self.mode,
            )
            self.contexts[idx] = ctx
            if idx in self.duplicates:
                self.dispositions[idx] = ("duplicate", ctx, None)
                return "duplicate"
            # 相対パス計算は既存判定より前に行う（現行どおり。例外は致命的）。
            ctx.relative_path = Path(self.hooks.relative_path_for(ctx.image_path))
            ctx.existed = bool(self.hooks.exists_fn(ctx.output_path))
            if ctx.existed:
                if self.mode == "skip":
                    self.dispositions[idx] = ("existing_skip", ctx, None)
                    return "existing"
                if self.mode == "ask" and self.hooks.resolve_ask_fn is None:
                    self.dispositions[idx] = ("existing_skip", ctx, None)
                    return "existing"
                if self.inference_disabled:
                    self.dispositions[idx] = ("error", ctx, {"cause": RuntimeError(str(self.inference_disabled_reason)), "prep": None})
                    return "error"
                if self.hooks.resolve_ask_fn is not None and (
                        self.hooks.ask_target_fn is None
                        or self.hooks.ask_target_fn(ctx.output_path)):
                    return "ask"
            ctx.decision = (
                "overwrite" if self.mode == "overwrite"
                else "append" if self.mode == "append"
                else None
            )
            if self.inference_disabled:
                self.dispositions[idx] = ("error", ctx, {"cause": RuntimeError(str(self.inference_disabled_reason)), "prep": None})
                return "error"
            return "eligible"
        finally:
            if self.stats is not None:
                self.stats['eligibility_s'] = float(self.stats.get('eligibility_s', 0.0)) + (perf_counter() - started)

    # --- 前処理プール -----------------------------------------------------
    def _window_count(self) -> int:
        return len(self.futures) + len(self.prepared) + len(self.pending_submit)

    def _window_allows(self) -> bool:
        return (
            self._window_count() < self.window_cap
            and self.reserved_bytes + self.item_bytes_estimate <= self.byte_cap
        )

    def _ensure_executor(self):
        if self.executor is None:
            self.executor = ThreadPoolExecutor(
                max_workers=max(1, self.workers), thread_name_prefix="onnx-preprocess")
        return self.executor

    def _note_budget_wait(self) -> None:
        """バジェット待ちの状態を立てる（実測は待ち状態の中だけで行う）。"""
        self._budget_waiting = True

    def _settle_budget_wait(self) -> None:
        self._budget_waiting = False

    def _prepare_gate(self, idx: int) -> str:
        """投入前の門: ヘッダ確認 → バジェット取得。

        戻り値は ``"ok"``（投入可）／``"budget_wait"``（取得できず待つ）／
        ``"error"``（ヘッダ確認失敗を処分済み）。
        """
        if self.budget is None:
            return "ok"
        path = self.contexts[idx].image_path
        with self.clock.state("eligibility"):
            probe = self.probes.get(idx)
            if probe is None:
                probe = self.tagger.probe_one(path)
                self.probes[idx] = probe
        if getattr(probe, "error_kind", None) is not None:
            # ヘッダ確認自体の失敗は load エラーとして順序を保って処分する。
            # 最終処分は prep.error_kind == "load" を見て corrupt を選ぶため、
            # prep=None にせず load エラーを表す PreparedItem を渡す（経路で
            # 状態が error/corrupt に分かれない）。
            cause = RuntimeError(str(getattr(probe, "error", "header probe failed")))
            prep = PreparedItem()
            prep.error_kind = "load"
            prep.error = cause
            self.dispositions[idx] = ("error", self.contexts[idx],
                                      {"cause": cause, "prep": prep})
            self.probes.pop(idx, None)
            return "error"
        estimate = int(getattr(probe, "estimate_bytes", 0) or 0)
        acquired, _oversize = self.budget.try_acquire(estimate)
        if not acquired:
            self._note_budget_wait()
            return "budget_wait"
        self._settle_budget_wait()
        self.budget_held[idx] = estimate
        return "ok"

    def _release_budget(self, idx: int) -> None:
        """取得済みバジェットを解放する（何度呼んでも 1 回だけ効く）。"""
        amount = self.budget_held.pop(idx, None)
        if amount is None:
            return
        if self.budget is not None:
            self.budget.release(amount)

    def _submit(self, idx: int) -> None:
        executor = self._ensure_executor()
        self.reservations[idx] = self.item_bytes_estimate
        self.reserved_bytes += self.item_bytes_estimate
        if self.first_submit_at is None:
            self.first_submit_at = perf_counter()
            self.clock.mark_measure_start(now=self.first_submit_at)
        probe = self.probes.pop(idx, None)
        if probe is not None:
            self.futures[idx] = executor.submit(self.tagger.prepare_probed, probe)
        else:
            self.futures[idx] = executor.submit(self.tagger.prepare_one,
                                                self.contexts[idx].image_path)
        self.queue_depth_max = max(self.queue_depth_max,
                                   len(self.futures) + len(self.prepared))

    def _collect_done(self) -> None:
        if not self.futures:
            return
        done = [idx for idx, fut in self.futures.items() if fut.done()]
        for idx in done:
            fut = self.futures.pop(idx)
            self._release_budget(idx)  # デコード〜正規化が終わったので解放する
            prepared = fut.result()  # ワーカー例外は致命的として伝播する
            self.last_collect_at = perf_counter()
            if prepared.error_kind is None and prepared.tensor is None:
                prepared.error_kind = "inference"
                prepared.error = RuntimeError("prepared item has no tensor")
            if prepared.error_kind is not None:
                # 前処理エラーは最終処分まで予約を保持し、順序を保って処分する。
                self.dispositions[idx] = ("error", self.contexts[idx], {"cause": prepared.error, "prep": prepared})
            else:
                self.prepared[idx] = prepared

    def _cancel_if_stopped(self) -> None:
        """停止中なら未開始の前処理futureを取り消す（実行中は完了を待つ）。

        窓が満杯だと投入フェーズの停止チェックを通らないまま _wait_some を
        繰り返し、キュー済みの前処理が開始されてしまう。ここで止める。
        ASK回答済みの1件（answered_single）は取り消さず完了させる。
        """
        if not self._stopped():
            return
        for idx, fut in list(self.futures.items()):
            if idx not in self.answered_single and fut.cancel():
                # 実行中で取り消せなかった future はデコードが続くため、解放は
                # 後始末（executor shutdown 後）まで待つ（予算の過小計上を避ける）。
                self._release_budget(idx)
        if not self.answered_single:
            raise _PipelineStop()

    def _wait_some_checked(self) -> None:
        self._cancel_if_stopped()
        self._wait_some()
        self._cancel_if_stopped()

    def _wait_some(self) -> None:
        if self.futures:
            # 先頭閉塞は入力順に処分する入口だけの概念（ストリーミング版は
            # 完了順に返すため計上しない）。
            head_blocked = bool(self.report_head_blocked
                                and self.prepared and self.head not in self.prepared)
            budget_blocked = bool(getattr(self, "_budget_waiting", False))
            wait_start = perf_counter()
            try:
                with self.clock.state("wait"):
                    _futures_wait(list(self.futures.values()), timeout=0.05,
                                  return_when=FIRST_COMPLETED)
                    self._collect_done()
            finally:
                # 例外（ワーカー例外・フック例外）で抜けても、待っていた時間の
                # 内数は記録する（最終窓分が未精算で消えないように）。
                waited = perf_counter() - wait_start
                if head_blocked or budget_blocked:
                    if head_blocked:
                        self.clock.record_subset("head_blocked", waited)
                    if budget_blocked:
                        # 取得できるまで待っていた時間。推論・書込は含めない。
                        self.clock.record_subset("budget_wait", waited)

    # --- バッチ形成 -------------------------------------------------------
    def _collect_batch(self) -> list[int]:
        batch: list[int] = []
        idx = self.head
        while idx < self.total:
            if idx in self.dispositions:
                idx += 1
                continue
            if self.ask_pending is not None and idx >= self.ask_pending:
                break
            if idx >= self.elig_ptr and idx not in self.contexts:
                break
            if idx in self.answered_single:
                if idx in self.prepared:
                    return [idx]
                break
            if idx in self.prepared:
                batch.append(idx)
                if len(batch) >= self.cap:
                    break
                idx += 1
                continue
            # 未準備の適格件（投入済み・投入待ち・未判定）は先行できない。
            break
        return batch

    def _flush_allowed(self, batch: list[int]) -> bool:
        if not batch:
            return False
        if len(batch) >= self.cap:
            return True
        if self.answered_single and batch[0] in self.answered_single:
            return True
        if self.elig_ptr >= self.total and not self.futures and not self.pending_submit:
            return True
        if self.ask_pending is not None:
            return True
        if self.elig_ptr - self.head >= self.gap_cap:
            return True
        window_full = self._window_count() >= self.window_cap or self.reserved_bytes >= self.byte_cap
        return bool(window_full and not self.futures)

    # --- 推論と書込 -------------------------------------------------------
    def _discard_next_window(self, keep: set[int]) -> None:
        """MemoryError での半減時、次ウィンドウの準備済み分を破棄して再投入待ちへ戻す。

        既知の制限: 実行中の前処理 future には届かず、完了後に準備済みとして
        保持される場合がある。また部分バッチ（上限未満）の MemoryError では
        破棄を行わず、再試行側でそのまま使う。挙動ではなく記録として残す。
        """
        for idx in list(self.prepared):
            if idx in keep:
                continue
            del self.prepared[idx]
            self._release_reservation(idx)
            self.pending_submit.appendleft(idx)
        # 破棄分は適格判定結果を保持したまま QUEUED へ戻すため、投入順は元順に寄せる。
        self.pending_submit = deque(sorted(self.pending_submit))

    def _attempt_infer(self, batch: list[int], *, force: bool = False) -> None:
        """1バッチ分の推論を試み、成功時は書込・最終処分まで行う。"""
        if self._stopped() and not force:
            raise _PipelineStop()
        items = [self.prepared.pop(idx) for idx in batch]
        for idx in batch:
            self._release_reservation(idx)
        # 分割再試行はexcept節を抜けてから行う。節の中で再帰すると例外の
        # トレースバックがこのフレーム（items配列を保持）を保持し続ける。
        retry: tuple[list[int], bool] | None = None
        retry_discard_memory = False
        try:
            with self.clock.state("inference"):
                results, scores = self._run_inference(items)
            if len(results) != len(items):
                raise ValueError(f"infer_prepared returned {len(results)} results for {len(items)} items")
        except Exception as e:
            # 推論時間は core.infer_prepared（内側）が単独で記録する。ここでは
            # 失敗回数だけを数え、二重計上しない。
            if self.stats is not None:
                self.stats['inference_errors'] = int(self.stats.get('inference_errors', 0)) + 1
            if (not self._any_inference_success
                    and getattr(self.tagger, "_has_unconfigured_session_inputs", False)
                    and (self.fixed_dim or len(batch) == 1)):
                reason = "生成対象外の必須セッション入力があり推論できません"
                if getattr(self.tagger, "unsupported_reason", None) is None:
                    try:
                        self.tagger.unsupported_reason = reason
                    except Exception as _set_error:
                        log_dbg(f"onnx pipeline: could not set unsupported_reason on tagger: {_set_error!r}")
                if self.stats is not None:
                    self.stats['final_cap'] = 0
                raise _PipelineUnsupportedNow(batch, e, reason) from e
            if self.fixed_dim:
                for _item in items:
                    self._add_prep_stats(_item)
                raise _PipelineFixedFailure(batch, e) from e
            if len(batch) == 1:
                if (not self._any_inference_success
                        and getattr(self.tagger, "_has_unconfigured_session_inputs", False)):
                    reason = "生成対象外の必須セッション入力があり推論できません"
                    if getattr(self.tagger, "unsupported_reason", None) is None:
                        try:
                            self.tagger.unsupported_reason = reason
                        except Exception:
                            pass
                    if self.stats is not None:
                        self.stats['final_cap'] = 0
                    raise _PipelineUnsupportedNow(batch, e, reason) from e
                self._deliver_failure(batch[0], e, items[0])
                return
            # 分割して再試行するため、準備済みアイテムを戻す（前処理統計は
            # 成功した消費時・最終処分時にだけ数える）。再試行自体はexcept
            # 節を抜けてから行う（上記コメント参照）。
            for pos, idx in enumerate(batch):
                self.prepared[idx] = items[pos]
            if len(batch) >= self.cap:
                self.cap = max(1, (self.cap + 1) // 2)
                if self.stats is not None:
                    self.stats['halved'] = True
                    self.stats['final_cap'] = self.cap
                log_dbg("onnx pipeline: inference failed at full batch; halving the effective cap")
                retry_discard_memory = isinstance(e, MemoryError)
            retry = (batch, retry_discard_memory)
        if retry is not None:
            retry_batch, retry_memory_error = retry
            if retry_memory_error:
                self._discard_next_window(set(retry_batch))
            mid = (len(retry_batch) + 1) // 2
            self._attempt_infer(retry_batch[:mid])
            # 半減後の後半も、書き切る前に停止が入れば残りは未推論として止まる。
            self._attempt_infer(retry_batch[mid:])
            return

        # 成功: 配送（順序保証版は入力順に書込、ストリーミング版は即時に返す）。
        self._any_inference_success = True
        for _item in items:
            self._add_prep_stats(_item)
        self._deliver_outcomes(batch, results, items, scores)

    # --- 配送の差し替え点 ---------------------------------------------------
    def _run_inference(self, items):
        """1 バッチ分の推論を実行する（戻り値は ``(結果列, スコア行 or None)``）。

        ストリーミング版は ``raw_scores`` のときに 1 回の推論で両方を取る。
        """
        return (self.tagger.infer_prepared(
            items,
            thresholds=self.thresholds,
            max_tags=self.max_tags,
            stats=self.stats,
        ), None)

    def _deliver_failure(self, idx: int, cause, prep) -> None:
        """1 件分の推論失敗を処分する（順序保証版は入力順の保留へ積む）。"""
        self.dispositions[idx] = ("error", self.contexts[idx], {"cause": cause, "prep": prep})

    def _deliver_outcomes(self, batch, results, items, scores) -> None:
        """成功した推論結果を配送する（順序保証版は入力順に書込から最終処分まで）。"""
        outcomes = {idx: results[pos] for pos, idx in enumerate(batch)}
        idx = self.head
        last = batch[-1]
        while idx <= last:
            if idx in self.dispositions:
                self._finalize_disposition(idx)
            elif idx in outcomes:
                outcome = self._write_item(idx, outcomes.pop(idx))
                self._finalize_write_outcome(idx, outcome)
            else:  # pragma: no cover - バッチ形成の不変条件で到達しない
                raise RuntimeError(f"pipeline lost track of item {idx}")
            idx = self.head

    # --- ASK --------------------------------------------------------------
    def _handle_ask(self) -> None:
        with self.clock.state("ask"):
            self._handle_ask_inner()

    def _handle_ask_inner(self) -> None:
        idx = self.ask_pending
        assert idx is not None
        ctx = self.contexts[idx]
        # チェックポイント1相当: resolver 呼び出し前に停止していれば呼ばない。
        if self._stopped():
            raise _PipelineStop()
        self.ask_pending = None
        if not self.hooks.exists_fn(ctx.output_path):
            # flush 直前に既存txtが消えていれば、ダイアログを出さず適格として扱う。
            # It was not answered by the user, so do not force it past a stop.
            ctx.existed = False
            ctx.decision = "overwrite"
            self.pending_submit.append(idx)
            return
        decision = self.hooks.resolve_ask_fn(ctx.output_path)  # 例外は致命的として伝播
        if decision not in ("skip", "overwrite", "append"):
            log_dbg(f"onnx pipeline: resolve_ask_fn returned {decision!r}; treating as skip")
            decision = "skip"
        if decision == "skip":
            self.dispositions[idx] = ("existing_skip", ctx, None)
            return
        ctx.decision = decision
        self.answered_single.add(idx)
        self.pending_submit.append(idx)

    # --- 停止時の残件処理 ---------------------------------------------------
    def _sweep_stop(self) -> None:
        for idx in list(self.budget_held):
            self._release_budget(idx)
        self.result.stopped_at = self.head
        while self.head < self.total:
            idx = self.head
            if idx in self.dispositions:
                self._finalize_disposition(idx, emit_progress=False)
                continue
            if idx in self.contexts:
                # 適格判定済みだが未推論（ASK未回答・投入済み・準備済み含む）は error。
                ctx = self.contexts[idx]
                if idx in self.prepared:
                    self._add_prep_stats(self.prepared.pop(idx))
                self._release_reservation(idx)
                self.result.errors += 1
                self._record_status(idx, "cancelled", reason="stopped")
                self._mark_failed(ctx.image_path)
                self.head = idx + 1
                continue
            # 未到達分は相対パスを計算せずに分類する。
            if idx in self.duplicates:
                # skipped の計上は _finalize_disposition が行う（二重計上しない）。
                fake = EngineItemContext(index=idx, total=self.total, image_path=self.image_paths[idx],
                                   output_path=self._output_for(self.image_paths[idx]), mode=self.mode)
                self.contexts[idx] = fake
                self.dispositions[idx] = ("duplicate", fake, None)
                self._finalize_disposition(idx, emit_progress=False)
                continue
            output_path = self._output_for(self.image_paths[idx])
            if self.mode == "skip" and self.hooks.exists_fn(output_path):
                self.result.skipped += 1
                self._record_status(idx, "skipped_existing", reason="existing txt")
                self.head = idx + 1
                continue
            if (self.mode == "ask" and self.hooks.resolve_ask_fn is None
                    and self.hooks.exists_fn(output_path)):
                self.result.skipped += 1
                self._record_status(idx, "skipped_existing", reason="existing txt")
                self.head = idx + 1
                continue
            self.result.errors += 1
            self._record_status(idx, "cancelled", reason="stopped")
            self._mark_failed(self.image_paths[idx])
            self.head = idx + 1
        # 停止しても進捗は最後まで到達させる（残件を処分した後の最終通知）。
        self._emit_progress(self.head)

    # --- 致命的例外時の後片付け ---------------------------------------------
    def _fatal_cleanup(self) -> None:
        """保持分を入力順に会計してから例外を伝播する（wrapper が使う）。

        新規の推論は始めない。推論済みで書き切る途中のバッチの残りも、
        未推論の適格件も failed へ寄せるだけに留める。現在 index の
        failed 計上は適格判定側で行い済みのため、ここでは二重に数えない。
        未到達（PENDING）分には触れない。
        """
        while self.head < self.total and (
                self.head in self.dispositions or self.head in self.contexts):
            idx = self.head
            if idx in self._accounted_written:
                # 書込直後に計上済み（ログ例外等で中断した件）。二重計上しない。
                self.head = idx + 1
                continue
            if idx in self._accounted_finalized and idx not in self.dispositions:
                self.head = idx + 1
                continue
            if idx in self.dispositions:
                self._finalize_disposition(idx, emit_progress=False)
                continue
            ctx = self.contexts[idx]
            if idx in self.prepared:
                self._add_prep_stats(self.prepared.pop(idx))
            self._release_reservation(idx)
            self.result.errors += 1
            self._record_status(idx, "error")
            self._mark_failed(ctx.image_path)
            self.head = idx + 1

    # --- メインループ -------------------------------------------------------
    def run(self) -> list:
        _fatal = False
        self.clock.start()
        self.clock.push("other")
        try:
            self._run_loop()
        except _PipelineStop:
            self._emit_stop_once()
            with self.clock.state("other"):
                self._sweep_stop()
        except BaseException:
            _fatal = True
            raise
        finally:
            self._teardown(fatal=_fatal)
        return self.result.changes

    def _teardown(self, *, fatal: bool = False) -> None:
        """実行資源の解放と計測の確定（1 回だけ・複数入口で共用）。"""
        if getattr(self, "_torn_down", False):
            return
        self._torn_down = True
        if self.clock.measurement_active():
            # 最後の結果確定まで到達しなかった（停止・致命的失敗）。区間は閉じるが
            # 未計測として扱う。
            force_reason = (getattr(self, "_stream_incomplete_reason", None)
                            or getattr(self, "_measurement_force_unmeasured_reason", None))
            if force_reason is None and self._has_unemitted_cancelled_sweep():
                force_reason = getattr(self, "_pending_sweep_reason", None)
            if (force_reason is None and hasattr(self, "_pending_sweep_reason")
                    and self._stopped()):
                force_reason = "stream_stopped"
            if force_reason is None:
                force_reason = "teardown_before_last_result"
            self.clock.mark_measure_end(reason=force_reason)
        with self.clock.state("teardown"):
            if self.executor is not None:
                # 停止・致命的例外では未実行 future を捨てる。正常終了時は全て完了済み。
                stopped = self.result.stopped_at is not None
                cancel_pending = bool(getattr(self, "_cancel_pending", False))
                self.executor.shutdown(wait=True,
                                       cancel_futures=stopped or fatal or cancel_pending)
                self.executor = None
            # デコードが終わった時点で漏れを数える（安全解放の前に測る）。
            #   (a) 完了済み（future から消えた）のに解放記録が無い取得分
            #   (b) 解放呼び出し自体が無く、バジェット側の残量が追跡分より多い分
            # 実行中の future は正当な保持なので漏れではない。
            unreleased_done = sum(
                int(amount) for idx, amount in self.budget_held.items()
                if idx not in self.futures)
            untracked = 0
            if self.budget is not None:
                tracked = sum(int(amount) for amount in self.budget_held.values())
                untracked = max(0, int(self.budget.reserved_bytes) - tracked)
            self._budget_leaked = unreleased_done + untracked
            for idx in list(self.budget_held):
                self._release_budget(idx)
            if self.budget is not None:
                # 台帳が合わない分はもう追えないので、run 終了時に残量を捨てる。
                self.budget.reserved_bytes = 0
        if self.stats is not None:
            if self.first_submit_at is not None:
                end_at = (self.last_collect_at
                          if self.last_collect_at is not None
                          else perf_counter())
                self.stats['preprocess_wall_s'] = max(
                    0.0, end_at - self.first_submit_at)
            else:
                self.stats['preprocess_wall_s'] = 0.0
            if self.budget is None:
                for budget_key in [
                        key for key in self.stats
                        if isinstance(key, str) and key.startswith("pixel_budget")]:
                    self.stats.pop(budget_key, None)
            local_stats = self._run_local_stats()
            self.stats["failed_items"] = int(self.result.errors)
            local_stats["failed_items"] = int(self.result.errors)
            # 後処理は排他状態 postprocess へ付け替える（core が測った
            # postprocess_s のこの run の増分）。合計は変えない。
            postprocess_delta = max(0.0, float(local_stats.get("postprocess_s", 0.0) or 0.0))
            if postprocess_delta > 0.0:
                self.clock.reclassify(from_state="inference", to_state="postprocess",
                                      seconds=postprocess_delta)
            # exclusive inference は core の stack + session.run に揃える。
            core_inference = max(0.0, float(local_stats.get("inference_s", 0.0) or 0.0))
            if core_inference > 0.0:
                current_inference = float(self.clock.totals.get("inference", 0.0))
                excess = max(0.0, current_inference - core_inference)
                if excess > 1e-9:
                    self.clock.reclassify(from_state="inference", to_state="other",
                                          seconds=excess)
            merged = measure_stats(self.clock, self.budget, self.queue_depth_max,
                                   leaked_bytes=getattr(self, "_budget_leaked", None),
                                   workers=self.workers, stage_stats=local_stats)
            merged["coordinator_postprocess_s"] = round(
                float(merged.get("coordinator_postprocess_s", 0.0)), 6)
            self.stats.update(merged)

    def _run_loop(self) -> None:
        while self.head < self.total:
            # --- 投入フェーズ ---
            while True:
                if self.pending_submit and self._window_allows():
                    idx = self.pending_submit[0]
                    force = idx in self.answered_single
                    if self._stopped() and not force:
                        raise _PipelineStop()
                    # 再投入（ASK 回答済み等）も同じ門を通す: ヘッダ確認と
                    # バジェット取得を飛ばして投入しない。
                    gate = self._prepare_gate(idx)
                    if gate == "budget_wait":
                        break
                    self.pending_submit.popleft()
                    if gate == "ok":
                        self._submit(idx)
                    continue
                if self.ask_pending is not None:
                    break
                if self.answered_single:
                    # ASK 回答済み件は即時 flush する。後続の適格判定（停止チェックを
                    # 伴う）へ進む前に、この1件の推論・書込を終える。
                    break
                if self.elig_ptr >= self.total:
                    break
                if self.elig_ptr - self.head >= self.gap_cap:
                    break
                if not self._window_allows() and not self.inference_disabled:
                    break
                if self._stopped():
                    raise _PipelineStop()
                idx = self.elig_ptr
                try:
                    outcome = self._eligibility(idx)
                except Exception:
                    # 現在 index の failed 計上は後片付けで入力順に行う
                    # （ここで入れると先行件より前に並んで順序が壊れる）。
                    raise
                self.elig_ptr += 1
                if outcome == "ask":
                    self.ask_pending = idx
                    break
                if outcome == "eligible":
                    if self._stopped():
                        raise _PipelineStop()
                    gate = self._prepare_gate(idx)
                    if gate == "budget_wait":
                        # 取得できるまで待つ（占有は解放時に戻る）。
                        self.pending_submit.appendleft(idx)
                        break
                    if gate == "ok":
                        self._submit(idx)
                # duplicate/existing/error は保持分として次周で処分する。
            # --- 最終処分フェーズ ---
            if self.head in self.dispositions:
                self._finalize_disposition(self.head)
                continue
            if self.ask_pending is not None and self.head == self.ask_pending:
                self._handle_ask()
                continue
            self._collect_done()
            if self.head in self.dispositions:
                self._finalize_disposition(self.head)
                continue
            batch = self._collect_batch()
            if batch and self._flush_allowed(batch):
                self._attempt_infer(batch, force=batch[0] in self.answered_single)
                continue
            if self.futures:
                self._wait_some_checked()
                continue
            if self.pending_submit and self._window_allows():
                continue  # 次周の投入フェーズへ（停止チェックを経由する）
            if batch:
                # flush 条件に当たらないが前進手段がない場合は部分flushで進める。
                self._attempt_infer(batch, force=batch[0] in self.answered_single)
                continue
            if self.elig_ptr < self.total and not self.futures and not self.prepared:
                # ウィンドウが塞がれて前進できない異常系。保持分を処分して先へ進める。
                if self.head in self.dispositions:
                    self._finalize_disposition(self.head)
                    continue
                raise RuntimeError("onnx pipeline made no progress")
            if self.futures:
                self._wait_some_checked()
                continue
            # 残りは保持分だけのはず。先頭から処分する。
            if self.head in self.dispositions:
                self._finalize_disposition(self.head)
                continue
            break


def _pipeline_errorize_remaining(pipeline, batch_indices, cause, disabled_reason) -> None:
    """固定バッチ失敗・後発非対応化の残り処理。

    対象バッチと残りの適格分を推論なしで error 化して会計を閉じる。
    適格判定は最後まで通常どおり行い（重複・既存SKIPは skipped）、
    ASK 対象分はダイアログを出さず error とする。
    """
    pipeline.inference_disabled = True
    pipeline.inference_disabled_reason = disabled_reason or "inference failed"
    for idx in batch_indices:
        if idx >= pipeline.head and idx not in pipeline.dispositions:
            prep = pipeline.prepared.pop(idx, None)
            pipeline.dispositions[idx] = (
                "error", pipeline.contexts[idx], {"cause": cause, "prep": prep})
    for idx in list(pipeline.futures):
        pipeline.futures.pop(idx)
    for idx in list(pipeline.pending_submit):
        pipeline.pending_submit.remove(idx)
    for idx in list(pipeline.prepared):
        prep = pipeline.prepared.pop(idx)
        pipeline.dispositions[idx] = (
            "error", pipeline.contexts[idx], {"cause": cause, "prep": prep})
    for idx in list(pipeline.contexts):
        if idx >= pipeline.head and idx not in pipeline.dispositions:
            pipeline.dispositions[idx] = (
                "error", pipeline.contexts[idx], {"cause": cause, "prep": None})
    pipeline.answered_single.clear()
    pipeline.ask_pending = None
    while pipeline.head < pipeline.total and pipeline.head in pipeline.dispositions:
        pipeline._finalize_disposition(pipeline.head)
    while pipeline.elig_ptr < pipeline.total:
        idx = pipeline.elig_ptr
        outcome = pipeline._eligibility(idx)
        pipeline.elig_ptr += 1
        if outcome == "ask":
            pipeline.ask_pending = None
            pipeline.dispositions[idx] = (
                "error", pipeline.contexts[idx], {"cause": cause, "prep": None})
        if idx in pipeline.dispositions and pipeline.head == idx:
            pipeline._finalize_disposition(idx)
    while pipeline.head < pipeline.total and pipeline.head in pipeline.dispositions:
        pipeline._finalize_disposition(pipeline.head)
    if pipeline.executor is not None:
        pipeline.executor.shutdown(wait=True, cancel_futures=True)
        pipeline.executor = None


def run_tagging(
    tagger,
    image_paths,
    *,
    thresholds=None,
    max_tags=None,
    batch_setting=0,
    workers_setting=0,
    onnx_threads_setting=0,
    hooks: PipelineHooks,
    progress_cb=None,
    stop_checker=None,
    failed_paths=None,
    stats=None,
    unsupported_reason=None,
) -> PipelineResult:
    """一括タグ付けの公開入口。

    パイプライン用インターフェースを持つタガーはプール＋バッチ推論で、
    持たないタガーは直列の infer_batch へ落とす。非対応理由がある場合は
    推論せず、適格判定（重複・既存・ASKの分類）だけを行って残りを
    error 化する。コールバックはコーディネータスレッドから呼ばれる。
    """
    _reset_per_run_stats(stats)
    reason = unsupported_reason or getattr(tagger, "unsupported_reason", None)
    if reason or _pipeline_compatible(tagger):
        pipeline = _TaggingPipeline(
            tagger=tagger, image_paths=image_paths,
            thresholds=thresholds, max_tags=max_tags,
            batch_setting=batch_setting, workers_setting=workers_setting,
            onnx_threads_setting=onnx_threads_setting, hooks=hooks,
            progress_cb=progress_cb, stop_checker=stop_checker,
            failed_paths=failed_paths, stats=stats,
            unsupported_reason=str(reason) if reason else None,
        )
        try:
            pipeline.run()
            return pipeline.result
        except _PipelineFixedFailure as fixed:
            try:
                _pipeline_errorize_remaining(pipeline, fixed.batch_indices, fixed.cause, str(fixed.cause))
            except BaseException:
                try:
                    pipeline._fatal_cleanup()
                finally:
                    if pipeline.executor is not None:
                        pipeline.executor.shutdown(wait=True, cancel_futures=True)
                        pipeline.executor = None
                raise
            return pipeline.result
        except _PipelineUnsupportedNow as unsupported_now:
            try:
                _pipeline_errorize_remaining(
                    pipeline, unsupported_now.batch_indices, unsupported_now.cause, unsupported_now.reason)
            except BaseException:
                try:
                    pipeline._fatal_cleanup()
                finally:
                    if pipeline.executor is not None:
                        pipeline.executor.shutdown(wait=True, cancel_futures=True)
                        pipeline.executor = None
                raise
            return pipeline.result
        except BaseException:
            try:
                pipeline._fatal_cleanup()
            finally:
                if pipeline.executor is not None:
                    pipeline.executor.shutdown(wait=True, cancel_futures=True)
                    pipeline.executor = None
            raise
    entry_problem = _pipeline_entry_problem(tagger)
    if entry_problem:
        raise TypeError(entry_problem)
    return _run_serial(
        tagger, image_paths, thresholds=thresholds, max_tags=max_tags,
        hooks=hooks, progress_cb=progress_cb, stop_checker=stop_checker,
        failed_paths=failed_paths, stats=stats,
    )


def _reset_per_run_stats(stats: dict | None) -> None:
    """前 run の公開統計・予算・measurement を持ち越さないよう初期化する。

    非文字列キーは安全に素通しする。ステージ累計・試行・分布などの公開表面も
    すべてクリアし、現在 run の値だけが残るようにする（measurement の差分化は
    リセット後のスナップショットから行う）。
    """
    if not isinstance(stats, dict):
        return
    stats["preprocess_wall_s"] = 0.0
    stats["effective_batch"] = 0
    stats["effective_workers"] = 0
    stats["final_cap"] = 0
    stats["failed_items"] = 0
    stats["fixed_batch_dim"] = None
    removable = {
        "measurement", "full_accounting", "head_blocked_s",
        "budget_wait_s", "queue_depth_max", "stopped_at", "stream",
        "halved", "onnx_threads_setting", "onnx_threads_session",
        "load_s", "preprocess_worker_s", "preprocess_s", "preprocess_total_s",
        "inference_s", "postprocess_s", "write_s", "eligibility_s",
        "infer_calls", "infer_failed_calls", "inference_errors",
        "batch_hist", "shape_hist", "infer_failed_by_stage",
    }
    prefixes = (
        "coordinator_", "pixel_budget", "stream_",
        "decode_", "resize_", "normalize_", "stack_", "session_run_",
        "activate_", "select_",
    )
    for key in list(stats):
        if not isinstance(key, str):
            continue
        if key in removable or key.startswith(prefixes):
            stats.pop(key, None)


def _reset_stream_stats(stats: dict, *, raw_scores: bool) -> None:
    """ストリーミングの stats キーを開始状態へ戻す（dict 再利用時の残留を消す）。"""
    stats["stream"] = True
    stats["stream_raw_scores"] = bool(raw_scores)
    stats["stream_yielded"] = 0
    stats["stream_errors"] = 0
    stats["stream_cancelled"] = 0
    stats["stream_dropped"] = 0
    stats["stream_onnx_threads_mismatch"] = False
    stats.pop("onnx_threads_setting", None)
    stats.pop("onnx_threads_session", None)


def _stream_hooks() -> PipelineHooks:
    """ストリーミング用のフック（書込・ASK・既存判定を持たない）。

    出力先・既存判定・書込を一切使わないため、``exists_fn`` は常に False、
    ``write_fn`` は呼ばれない（呼ばれても書かない）。重複検出は「同じ出力先へ
    書くか」の判定なので、書込を持たないこの入口では無効化する
    （同じ入力パスを 2 回渡しても 2 件として返す）。
    """
    def _unused_write(ctx, tag_result, account):
        raise RuntimeError("iter_tag_results does not write outputs")

    return PipelineHooks(
        output_path_for=lambda p: Path(p),
        relative_path_for=lambda p: Path(p).name,
        exists_fn=lambda p: False,
        write_fn=_unused_write,
        mode="overwrite",
        duplicate_casefold=False,
    )


def _infer_with_scores(tagger, items, thresholds, max_tags, stats):
    """1 回の推論で TagResult 列とスコア行の両方を取る（二重推論しない）。"""
    combined: Any = getattr(tagger, "infer_prepared_with_scores", None)
    if callable(combined):
        outcome: Any = combined(
            items, thresholds=thresholds, max_tags=max_tags, stats=stats)
        results = list(outcome[0])
        scores = _np.asarray(outcome[1], dtype=_np.float64)
    else:
        scores_fn: Any = getattr(tagger, "infer_prepared_scores", None)
        post: Any = getattr(tagger, "_postprocess_scores", None)
        if not (callable(scores_fn) and callable(post)):
            raise TypeError(
                "raw_scores=True needs a tagger that returns the score rows from the same "
                "inference (infer_prepared_with_scores, or infer_prepared_scores together "
                "with _postprocess_scores); refusing to run the model twice")
        # 生スコア入口と選別だけを持つタガーも、推論 1 回で両方を出せる。
        scores = _np.asarray(scores_fn(items), dtype=_np.float64)
        selected: Any = post(scores, thresholds, max_tags)
        results = list(selected)
    if getattr(scores, "ndim", 0) != 2 or int(scores.shape[0]) != len(items):
        # 行数が合わないスコアは 1 件ずつ紐づけられない。IndexError で全体を
        # 落とさず、結果件数不一致と同じ「推論失敗」として送出する。
        raise ValueError(
            f"inference returned {getattr(scores, 'shape', None)} scores for {len(items)} items")
    return results, scores


def _scores_capable(tagger) -> bool:
    if callable(getattr(tagger, "infer_prepared_with_scores", None)):
        return True
    return (callable(getattr(tagger, "infer_prepared_scores", None))
            and callable(getattr(tagger, "_postprocess_scores", None)))


class _StreamingPipeline(_TaggingPipeline):
    """完了順ストリーミングのコーディネータ（順序保証版と核を共有する）。

    順序保証版（``_TaggingPipeline.run``）と**共有する核**（同じ実装をそのまま
    呼ぶ。二重実装しない）:
      - 適格判定（``_eligibility``）と投入前の門（``_prepare_gate``）
      - 前処理プール（``_submit`` / ``_collect_done``）と実行資源の後片付け
        （``_teardown`` / ``measure_stats``）
      - 1 バッチ分の推論試行（``_attempt_infer``）: 失敗時の分割再試行、上限の
        半減（``cap``）、固定バッチ失敗・後発非対応化の分類
      - 画素バジェットの取得・解放の順序（投入時に取得、デコード完了で解放、
        停止・例外では ``_teardown`` が残りを解放）
      - 1 件分のエラー分類（読込失敗 → ``corrupt``、推論失敗 → ``error``、
        例外オブジェクトは保持せず文字列だけを持つ）

    **分岐する状態機械**（このクラスで定義する。不変条件は順序保証版と同じ）:
      - バッチ形成: 先頭 index の連続区間ではなく、準備済みの任意の index から
        ``cap`` 件まで（先頭件が遅くても後続が先に推論される）。
        1 件の index は 1 回だけ推論され、1 回だけ返る。
      - flush 条件: ``cap`` 到達 / 前処理がもう増えない / ウィンドウが塞がった。
      - 背圧: 未配送分が残っている間は新規推論を始めない。前処理の投入は順序
        保証版と同じウィンドウ上限（件数 ``window_cap`` と推定バイト数
        ``byte_cap``）で止まり、入力全件は保持しない（保持するのは入力列と
        ウィンドウ内の準備済み・実行中の分だけ）。
      - エラー処分: 件単位で ``status`` として返し、全体を止めない。
      - 予約解放: 投入時に予約し、回収・配送・破棄の各経路で 1 回だけ解放する
        （``_release_reservation`` / ``_release_budget`` は冪等）。
      - 停止掃引: ``stop_checker`` が真なら新規投入と推論を止め、未配送分を
        ``cancelled`` として 1 回ずつ返す。残件は ``_ready`` に積まず
        ``stream()`` が 1 件ずつ生成する（初回 yield までの走査・保持を有界に
        保つ）。未開始の future は取り消し、実行中だけを完了まで待つ。
      - 致命的例外時の後片付け: ``MemoryError`` 等は ``_teardown`` で実行中の
        前処理を完了させてから解放し、そのまま呼び出し側へ伝播する
        （順序保証版と同じ意味論。新しい意味論は作らない）。
      - ``close()`` / ``break`` / 消費側例外: 新規投入を止め、実行中の前処理の
        完了を待ち、後片付けしてから未 yield 分を破棄する（件数だけ記録）。
    """

    def __init__(self, *, raw_scores: bool = False, **kwargs):
        super().__init__(detect_duplicates=False, **kwargs)
        if raw_scores and not _scores_capable(self.tagger):
            # 途中まで返してから落ちないよう、最初の一歩で明示的に失敗させる。
            raise TypeError(
                "raw_scores=True needs a tagger that returns the score rows from the "
                "same inference (infer_prepared_with_scores, or infer_prepared_scores "
                "together with _postprocess_scores); refusing to run the model twice")
        self.raw_scores = bool(raw_scores)
        self._ready: deque[StreamItem] = deque()
        # 配送済みの印は 1 件 1 バイトの配列で持つ（index ごとの集合を残さない）。
        self._delivered = bytearray(self.total)
        self._delivered_count = 0
        self._yielded = 0
        self._error_items = 0
        self._cancelled_items = 0
        self._finished = False
        self._cancel_pending = False
        # 停止・errorize の残件はここから 1 件ずつ生成する（全件を積まない）。
        self._sweep_status: str | None = None
        self._sweep_error = ""
        self._sweep_cursor = 0
        self._sweep_skip: set[int] = set()
        self._stream_incomplete_reason: str | None = None
        self._measurement_force_unmeasured_reason: str | None = None
        self._pending_sweep_reason: str | None = None
        # 配送済みの先頭からの連続区間（掃引 cursor の開始位置。走査をやり直さない）。
        self._prefix = 0
        self.report_head_blocked = False
        if self.stats is not None:
            _reset_stream_stats(self.stats, raw_scores=self.raw_scores)
            self.stats["effective_batch"] = self.base_batch
            self.stats["effective_workers"] = self.workers
            session_threads = getattr(self.tagger, "onnx_threads", None)
            setting = int(self.onnx_threads_setting)
            if session_threads is not None:
                try:
                    session_threads = int(session_threads)
                except (TypeError, ValueError):
                    session_threads = None
            # 設定値はセッションのスレッド数を変えない（構築済みの値のまま）。
            # ここでは「自動ワーカー数の入力」として使われた値との不一致だけを
            # 記録する（セッションを作り直さない）。詳細キーは不一致のときだけ
            # 置く（前回の値を残さない）。
            if session_threads is not None and setting != session_threads:
                self.stats["stream_onnx_threads_mismatch"] = True
                self.stats["onnx_threads_setting"] = setting
                self.stats["onnx_threads_session"] = session_threads

    # --- 分岐点: バッチ形成と flush ----------------------------------------
    def _collect_batch(self) -> list[int]:
        if not self.prepared:
            return []
        return sorted(self.prepared)[:self.cap]

    def _submission_exhausted(self) -> bool:
        """新規投入がもう無い（全件を投入済みで、投入待ちも空）か。"""
        return self.elig_ptr >= self.total and not self.pending_submit

    def _flush_allowed(self, batch: list[int]) -> bool:
        """ストリーミングの flush 条件。

        - ``cap`` に到達した（満杯のバッチで推論する）
        - 前処理がもう増えない（``futures`` が空）
        - 末尾: 新規投入がもう無く、準備済み＋実行中の合計が ``cap`` 以下
          （待っても満杯にできないので、準備済みを塞がずに返す）

        ウィンドウが満杯というだけでは flush しない（前処理律速の通常条件で
        バッチが 1 件ずつに潰れるため）。待てば ``cap`` まで溜まる局面では待つ。
        """
        if not batch:
            return False
        if len(batch) >= self.cap:
            return True
        if not self.futures:
            # これ以上は増えない（投入待ちや適格判定待ちが残っていても、
            # 前処理が動いていない以上ここで出さないと止まる）。
            return True
        # 末尾: 満杯のバッチはもう作れない。先頭の遅い 1 件を待たずに返す。
        return bool(self._submission_exhausted()
                    and len(self.prepared) + len(self.futures) <= self.cap)

    # --- 分岐点: 配送 -------------------------------------------------------
    def _run_inference(self, items):
        if not self.raw_scores:
            return super()._run_inference(items)
        if not callable(getattr(self.tagger, "infer_prepared_with_scores", None)):
            self._measurement_force_unmeasured_reason = "raw_scores_fallback_uninstrumented"
        return _infer_with_scores(self.tagger, items, self.thresholds, self.max_tags, self.stats)

    def _deliver_failure(self, idx: int, cause, prep) -> None:
        self._push_error(idx, cause, prep)

    def _deliver_outcomes(self, batch, results, items, scores) -> None:
        for pos, idx in enumerate(batch):
            row = None
            if scores is not None:
                # infer_prepared_scores の対応する行と同じ値の float64 コピー。
                row = _np.array(scores[pos], dtype=_np.float64, copy=True)
            self.contexts.pop(idx, None)
            self._ready.append(StreamItem(
                index=idx, path=self.image_paths[idx], status="success",
                result=results[pos], scores=row))

    def _push_error(self, idx: int, cause, prep=None) -> None:
        if prep is not None:
            self._add_prep_stats(prep)
        self._mark_failed(self.image_paths[idx])
        status = "corrupt" if (prep is not None and prep.error_kind == "load") else "error"
        self.contexts.pop(idx, None)
        self._ready.append(StreamItem(
            index=idx, path=self.image_paths[idx], status=status,
            error=_describe_error(cause)))

    def _drain_dispositions(self) -> None:
        """分類済みの保留（重複・既存・非対応）を配送キューへ移す。"""
        for idx in sorted(self.dispositions):
            kind, _ctx, payload = self.dispositions.pop(idx)
            if kind == "duplicate":
                self._ready.append(StreamItem(
                    index=idx, path=self.image_paths[idx], status="skipped_duplicate",
                    error=f"duplicate of index {self.duplicates.get(idx)}"))
            elif kind == "existing_skip":
                self._ready.append(StreamItem(
                    index=idx, path=self.image_paths[idx], status="skipped_existing",
                    error="existing txt"))
            else:
                prep = payload.get("prep") if isinstance(payload, dict) else None
                cause = payload.get("cause") if isinstance(payload, dict) else None
                self._push_error(idx, cause, prep)
            self.contexts.pop(idx, None)
            self._release_reservation(idx)

    # --- 停止・致命的例外の掃引 --------------------------------------------
    def _mark_failed(self, path: Path) -> None:
        """ストリーミングは失敗パスの一覧を返さない（index ごとの蓄積をしない）。"""
        return

    def _cancel_pending_futures(self) -> None:
        """未開始の前処理 future を取り消し、実行中だけを残す（close 経路と同じ）。

        実行中の future は ``self.futures`` に残す（teardown が完了を待ち、
        その間の予約は漏れとして数えない）。取り消せた分だけ予約を解放する。
        """
        self._cancel_pending = True
        for idx, fut in list(self.futures.items()):
            if fut.cancel():
                self.futures.pop(idx)
                self._release_budget(idx)

    def _harvest_done_futures(self) -> None:
        """既に完了している前処理の結果だけ回収する（待たない）。

        停止時、推論中に完了していた読込失敗などを ``corrupt`` のまま残すため、
        ブロックせずに完了済み future だけを分類する。ワーカー例外は通常の
        回収経路（``_collect_done``）と同じく致命的としてそのまま伝播する
        （分類済みの ``error_kind`` 付きの値だけを corrupt/error に残す）。
        """
        for idx, fut in list(self.futures.items()):
            if fut.cancelled() or not fut.done():
                continue
            self.futures.pop(idx)
            self._release_budget(idx)
            # ワーカー例外は _collect_done と同じ扱い（種類を問わず致命的として
            # 伝播する）。分類済み（error_kind 付き）の値だけを corrupt/error に残す。
            prepared = fut.result()
            if prepared.error_kind is not None:
                self._push_error(idx, prepared.error, prepared)
            else:
                # 推論はしない（停止済み）。前処理統計だけ数えて cancelled に回す。
                self._add_prep_stats(prepared)

    def _stop_and_sweep(self) -> None:
        """停止時に未配送分を確定する（計算済み・分類済みはそのまま返す）。

        既に推論が終わった分（配送待ち）と分類済みのエラー・スキップは順序
        保証版と同じくその状態のまま返し、推論していない分だけを ``cancelled``
        にする（README の「推論前に停止した」の定義と一致）。未開始の前処理は
        取り消し、実行中だけを完了まで待つ。残りは ``_ready`` に積まず、
        ``stream()`` が 1 件ずつ生成する（走査・保持を有界に保つ）。
        """
        self._pending_sweep_reason = "stream_stopped"
        self.result.stopped_at = self.elig_ptr
        if self.stats is not None:
            # 直列経路と同じく、停止したことを stats にも残す（インデックス）。
            self.stats["stopped_at"] = int(self.elig_ptr)
        # 推論中に完了していた前処理は分類してから止める（待たない）。
        self._harvest_done_futures()
        self._cancel_pending_futures()
        for idx in list(self.prepared):
            self.prepared.pop(idx)
            self._release_reservation(idx)
        self.pending_submit.clear()
        self._drain_dispositions()
        self._sweep_status = "cancelled"
        self._sweep_error = "stopped"
        self._sweep_skip = {item.index for item in self._ready}
        self._sweep_cursor = self._prefix
        self._finished = True

    def _next_sweep_item(self) -> StreamItem | None:
        """掃引の残件を 1 件だけ作る（残り全件は材料化しない）。

        cursor は配送済み接頭辞の前進に追随させる（停止後に ``_ready`` を
        排水して接頭辞が伸びても、配送済み区間を走査し直さない）。
        """
        self._sweep_cursor = max(self._sweep_cursor, self._prefix)
        skip = self._sweep_skip
        while self._sweep_cursor < self.total:
            idx = self._sweep_cursor
            self._sweep_cursor += 1
            if self._delivered[idx] or idx in skip:
                continue
            status = self._sweep_status or "cancelled"
            if status == "cancelled" and self._stream_incomplete_reason is None:
                self._stream_incomplete_reason = (
                    self._pending_sweep_reason or "stream_stopped")
            return StreamItem(index=idx, path=self.image_paths[idx],
                              status=status, error=self._sweep_error)
        return None

    def _errorize_remaining(self, batch_indices, cause, reason: str) -> None:
        """後発の推論不能（固定バッチ失敗・非対応化）で残りを error にする。"""
        self._stream_incomplete_reason = "stream_errorized"
        self._pending_sweep_reason = "stream_errorized"
        self.inference_disabled = True
        self.inference_disabled_reason = reason or "inference failed"
        dropped: dict[int, Any] = {}
        for idx in list(self.prepared):
            dropped[idx] = self.prepared.pop(idx)
            self._release_reservation(idx)
        # 取り消しで futures から消える前に対象 index を全部拾う。
        for idx in list(self.futures):
            dropped.setdefault(idx, None)
        # 未開始の前処理は取り消す。実行中は teardown が完了を待つ（結果は使わない）。
        self._cancel_pending_futures()
        for idx in list(self.pending_submit):
            dropped.setdefault(idx, None)
        self.pending_submit.clear()
        for idx in batch_indices:
            dropped.setdefault(idx, None)
        self._drain_dispositions()
        for idx in sorted(dropped):
            if self._delivered[idx]:
                continue
            self._push_error(idx, cause, dropped[idx])
        # 未判定の残りは error として 1 件ずつ生成する（全件を走査・保持しない）。
        # この入口には重複判定・既存判定のフックが無いので、残りはすべて同じ
        # 理由の error になる（適格判定を回すのと同じ結果）。
        self.elig_ptr = self.total
        self._drain_dispositions()
        self._sweep_status = "error"
        self._sweep_error = _describe_error(cause)
        self._sweep_skip = {item.index for item in self._ready}
        self._sweep_cursor = self._prefix
        self._finished = True

    # --- 進行 ---------------------------------------------------------------
    def _complete(self) -> bool:
        return (self._finished
                or (self.elig_ptr >= self.total and not self.futures
                    and not self.prepared and not self.pending_submit
                    and not self.dispositions))

    def _advance(self) -> None:
        """1 ステップだけ進める（投入 → 適格判定 → 回収 → 推論）。

        配送待ち（``_ready``）ができたら走査を止めて返す。分類だけの項目
        （非対応モデル・ヘッダ確認失敗）でも 1 回の ``next()`` で入力全件を
        走査しない（背圧は投入ウィンドウだけでなく配送待ちにも効く）。
        停止が立っていれば、配送待ちがあっても先に掃引へ入る（待ちの前処理を
        起動しない）。
        """
        if self._stopped():
            raise _PipelineStop()
        while True:
            if self._ready:
                break
            self._drain_dispositions()
            if self._ready:
                break
            if self.pending_submit and self._window_allows():
                idx = self.pending_submit[0]
                if self._stopped():
                    raise _PipelineStop()
                gate = self._prepare_gate(idx)
                if gate == "budget_wait":
                    break
                self.pending_submit.popleft()
                if gate == "ok":
                    self._submit(idx)
                continue
            if self._stopped():
                raise _PipelineStop()
            if self.elig_ptr >= self.total:
                break
            if not self._window_allows() and not self.inference_disabled:
                break
            idx = self.elig_ptr
            self._eligibility(idx)
            self.elig_ptr += 1
            if idx in self.dispositions:
                continue
            gate = self._prepare_gate(idx)
            if gate == "budget_wait":
                self.pending_submit.appendleft(idx)
                break
            if gate == "ok":
                self._submit(idx)
        self._drain_dispositions()
        self._collect_done()
        self._drain_dispositions()
        if self._ready:
            # 分類済み（読込失敗など）の配送待ちがある。推論を待たずに先に返す。
            return
        batch = self._collect_batch()
        if batch and self._flush_allowed(batch):
            self._attempt_infer(batch)
            self._drain_dispositions()
            return
        if self.futures:
            self._wait_some_checked()
            self._drain_dispositions()
            return
        if self.pending_submit and self._window_allows():
            return
        if self._ready:
            # 配送待ちに積んだ分を先に返す。
            return
        if not self.prepared and not self.futures and not self.pending_submit:
            if self.elig_ptr >= self.total:
                return
            raise RuntimeError("streaming pipeline made no progress")

    def stream(self):
        """完了順に ``StreamItem`` を返すジェネレータ。

        ``close()``（消費側の ``break`` / 例外 / ``GeneratorExit``）では、
        新規投入を止め、実行中の前処理の完了を待ってから後片付けし、
        未 yield 分は破棄して ``stats`` に件数だけ残す。停止・errorize の
        残件は ``_ready`` に積まず、ここで 1 件ずつ生成して返す。
        """
        _fatal = False
        self.clock.start()
        self.clock.push("other")
        try:
            while True:
                try:
                    if self._ready:
                        # 停止が立っていれば、配送待ちを出す前に掃引へ入る
                        # （待ちの前処理を起動しない）。掃引後は配送待ちをそのまま返す。
                        if self._sweep_status is None and self._stopped():
                            raise _PipelineStop()
                        yield self._emit(self._ready.popleft())
                        self._note_stream_delivery_consumed()
                        continue
                    if self._sweep_status is not None:
                        item = self._next_sweep_item()
                        if item is None:
                            self._sweep_status = None
                            continue
                        yield self._emit(item)
                        self._note_stream_delivery_consumed()
                        continue
                    if self._complete():
                        break
                    self._advance()
                except _PipelineStop:
                    self._emit_stop_once()
                    with self.clock.state("other"):
                        self._stop_and_sweep()
                except (_PipelineFixedFailure, _PipelineUnsupportedNow) as stalled:
                    cause = getattr(stalled, "cause", None) or stalled
                    reason = getattr(stalled, "reason", None) or str(cause)
                    with self.clock.state("other"):
                        self._errorize_remaining(
                            getattr(stalled, "batch_indices", []), cause, reason)
        except BaseException:
            _fatal = True
            raise
        finally:
            self._finalize_stream_interval_if_complete()
            self._teardown(fatal=_fatal)
            if self.stats is not None:
                # 部分集計: yield 済み分までを確定し、残りは破棄件数として残す。
                self.stats["stream_yielded"] = self._yielded
                self.stats["stream_errors"] = self._error_items
                self.stats["stream_cancelled"] = self._cancelled_items
                self.stats["stream_dropped"] = max(0, self.total - self._delivered_count)

    def _emit(self, item: StreamItem) -> StreamItem:
        """配送 1 件分の会計（index ごとの集合は持たず、1 バイトの印だけ残す）。

        ``_prefix``（配送済みの先頭からの連続区間）の前進は run 全体で合計
        O(total)。1 回の配送で既に配送済みの連続区間を跨ぐように伸びることが
        あるため、単一の ``next()`` だけを見ると O(total) になりうる。
        """
        self._delivered[item.index] = 1
        self._delivered_count += 1
        while self._prefix < self.total and self._delivered[self._prefix]:
            self._prefix += 1
        self._yielded += 1
        if item.status in ("error", "corrupt"):
            self._error_items += 1
        elif item.status == "cancelled":
            self._cancelled_items += 1
        return item

    def _has_unemitted_cancelled_sweep(self) -> bool:
        """停止後、まだ生成していない cancelled 掃引項目が残っているか。"""
        if self._pending_sweep_reason != "stream_stopped":
            return False
        for index in range(self.total):
            if not self._delivered[index] and index not in self._sweep_skip:
                return True
        return False

    def _finalize_stream_interval_if_complete(self) -> None:
        """全件配送済みなら区間を閉じる（next 再開でも close 経路でも同じ）。"""
        if (self._delivered_count < self.total or self.first_submit_at is None
                or self.last_result_at is not None):
            return
        now = perf_counter()
        self.last_result_at = now
        if self.clock.measurement_active():
            reason = (self._stream_incomplete_reason
                      or self._measurement_force_unmeasured_reason)
            self.clock.mark_measure_end(now=now, reason=reason)

    def _note_stream_delivery_consumed(self) -> None:
        """最後の配送が消費者へ渡り切った時点で計測区間を閉じる。

        ストリーミングは yield で消費者へ制御を移すため、消費者が最後の 1 件を
        処理して次の next() を呼んだ時点で区間を閉じる（最後の 1 件だけ消費者
        時間が区間外になる非対称を防ぐ）。停止・errorize 掃引で閉じた場合は
        それぞれの理由で未計測にする。追加 next() を呼ばずに close / break /
        islice された場合は finally から同じ完了判定を通す。
        """
        self._finalize_stream_interval_if_complete()


def _iter_serial_results(tagger, paths, *, thresholds, max_tags, stop_checker, stats):
    """パイプライン非対応タガー向けのストリーミング（1 件ずつ直列に処理する）。

    並列化はしないが、1 件処理するたびに返すので全件をメモリに貯めない。
    分類（``corrupt`` / ``error``）と停止時の ``cancelled`` は直列の一括経路と
    同じ規則。
    """
    total = len(paths)
    if stats is not None:
        _reset_per_run_stats(stats)
        _reset_stream_stats(stats, raw_scores=False)
        stats["effective_batch"] = 1
        stats["effective_workers"] = 1
        stats["final_cap"] = 1
        stats.pop("stopped_at", None)
    yielded = 0
    errors = 0
    cancelled = 0
    stopped_at: int | None = None
    try:
        for idx, path in enumerate(paths):
            if stop_checker and stop_checker():
                stopped_at = idx
                for rest in range(idx, total):
                    cancelled += 1
                    yielded += 1
                    yield StreamItem(index=rest, path=paths[rest], status="cancelled",
                                     error="stopped")
                return
            tag_result, error_kind, cause = _serial_infer_one(
                tagger, path, thresholds=thresholds, max_tags=max_tags)
            yielded += 1
            if tag_result is None:
                errors += 1
                yield StreamItem(
                    index=idx, path=path,
                    status="corrupt" if error_kind == "load" else "error",
                    error=_describe_error(cause))
            else:
                yield StreamItem(index=idx, path=path, status="success", result=tag_result)
    finally:
        if stats is not None:
            stats["stream_yielded"] = yielded
            stats["stream_errors"] = errors
            stats["stream_cancelled"] = cancelled
            stats["stream_dropped"] = max(0, total - yielded)
            stats["failed_items"] = int(errors + cancelled)
            if stopped_at is not None:
                stats["stopped_at"] = stopped_at


def iter_tag_results(
    tagger,
    image_paths,
    *,
    thresholds=None,
    max_tags=None,
    batch_setting=0,
    workers_setting=0,
    onnx_threads_setting=0,
    stop_checker=None,
    raw_scores=False,
    stats=None,
):
    """完了順に 1 件ずつ返すストリーミング入口（イテレータを返す）。

    入力は**列**（``len()`` が取れる形）だけを受ける。総数が分からない一般の
    イテラブルは受け付けない（最初の ``next()`` で ``TypeError``）。返すのは
    ``StreamItem`` で、``index`` / ``path`` / ``status`` / ``result`` /
    ``scores`` / ``error`` を持つ。順序は**完了順**で、入力順は保証しない。
    各 ``index`` は正確に 1 回だけ返る（停止時は残りが ``cancelled`` として
    返り、``close()`` 時は返らずに破棄される）。

    ``stats`` はこの呼び出し時点で前回の値を消して初期化し（未開始のまま
    ``close()`` しても、入力エラーや能力不足で ``TypeError`` になっても前回の
    件数・mismatch 詳細・実効値・``stopped_at`` は残らない）、終了または
    ``close()`` 時に yield 済み分で確定する。``stream_yielded`` /
    ``stream_errors`` / ``stream_cancelled`` / ``stream_dropped`` を追加する。
    一度も ``next()`` されずに ``close()`` した場合は 1 件も配送していないので、
    ``stream_dropped`` は入力総数になる（入力型エラーで ``TypeError`` になる場合は
    総数が未定義なので 0 のまま）。停止した場合は ``stopped_at`` も記録する。
    意味論は順序保証版（``run_tagging`` / ``collect_tag_results``）と同じ核を
    共有する。この入口だけが異なるのは「いつ返すか」と、書込・ASK・会計の
    フックを持たないこと。``onnx_threads_setting`` はセッションを作り直さず、
    自動ワーカー数の入力としてだけ使う（構築時の値と食い違えば
    ``stream_onnx_threads_mismatch`` を立てる）。同じタガーへの並行呼び出しは
    既存の公開 API 契約どおり保証外。
    """
    if stats is not None:
        _reset_per_run_stats(stats)
        _reset_stream_stats(stats, raw_scores=raw_scores)
        stats["effective_batch"] = 0
        stats["effective_workers"] = 0
        stats["final_cap"] = 0
        stats.pop("stopped_at", None)
    total: int | None = None
    if not (isinstance(image_paths, (str, bytes, bytearray, Mapping))
            or not hasattr(image_paths, "__len__")
            or not hasattr(image_paths, "__getitem__")):
        # 入力が列として妥当なら、未開始 close の破棄件数を総数で確定できる。
        # （入力型エラーは総数未定義なので対象外。）
        try:
            total = len(image_paths)
        except TypeError:  # pragma: no cover - 長さが取れない列
            total = None
    return _StreamResultIterator(
        _iter_tag_results_impl(
            tagger, image_paths, thresholds=thresholds, max_tags=max_tags,
            batch_setting=batch_setting, workers_setting=workers_setting,
            onnx_threads_setting=onnx_threads_setting, stop_checker=stop_checker,
            raw_scores=raw_scores, stats=stats),
        stats=stats, total=total)


class _StreamResultIterator:
    """``iter_tag_results`` の戻り値（内部ジェネレータの薄いラッパー）。

    目的は 1 つだけで、**一度も ``next()`` されずに ``close()`` された場合**も
    ``stats`` の破棄件数（``stream_dropped``）を入力総数で確定すること
    （ジェネレータは未開始のまま閉じると本体が走らず、リセット値のままになる）。
    それ以外は内部ジェネレータへそのまま委譲する。
    """

    __slots__ = ("_gen", "_started", "_stats", "_total")

    def __init__(self, gen, *, stats, total: int | None):
        self._gen = gen
        self._stats = stats
        self._total = total
        self._started = False

    def __iter__(self):
        return self

    def __next__(self):
        self._started = True
        return next(self._gen)

    def send(self, value):
        self._started = True
        return self._gen.send(value)

    def throw(self, *args):
        self._started = True
        return self._gen.throw(*args)

    def close(self) -> None:
        if not self._started and self._stats is not None and self._total is not None:
            # 1 件も要求されていない＝全件が未配送。総数を破棄件数として確定する。
            self._stats["stream_yielded"] = 0
            self._stats["stream_errors"] = 0
            self._stats["stream_cancelled"] = 0
            self._stats["stream_dropped"] = int(self._total)
        self._gen.close()


def _iter_tag_results_impl(
    tagger,
    image_paths,
    *,
    thresholds=None,
    max_tags=None,
    batch_setting=0,
    workers_setting=0,
    onnx_threads_setting=0,
    stop_checker=None,
    raw_scores=False,
    stats=None,
):
    # 公開説明は ``iter_tag_results`` 側に置く（実体はその内部ジェネレータ）。
    if (isinstance(image_paths, (str, bytes, bytearray, Mapping))
            or not hasattr(image_paths, "__len__")
            or not hasattr(image_paths, "__getitem__")):
        # 文字列・バイト列・マッピング・集合・一般のイテラブルは「列」ではない
        # （総数が分かっても 1 件ずつ index で引ける形に限る）。
        raise TypeError(
            "image_paths must be a sized sequence of paths (indexable; not str/bytes/"
            "mapping/set/generator); wrap a general iterable in a list first")
    paths = list(image_paths)
    reason = getattr(tagger, "unsupported_reason", None)
    serial_path = not reason and not _pipeline_compatible(tagger)
    if raw_scores and serial_path:
        # 直列経路（infer_batch）は同じ推論からスコア行を取り出せない。
        # 能力の有無に関わらず拒否する（無言で scores=None を返さない）。
        raise TypeError(
            "raw_scores=True is not available on the serial fallback path "
            "(a tagger without the pipeline interface calls infer_batch and "
            "cannot return the score rows from the same inference)")
    if raw_scores and not _scores_capable(tagger):
        # パイプライン経路でも、1 推論でスコア行を出せないタガーは拒否する。
        raise TypeError(
            "raw_scores=True needs a tagger that returns the score rows from the "
            "same inference (infer_prepared_with_scores, or infer_prepared_scores "
            "together with _postprocess_scores); refusing to run the model twice")
    if serial_path:
        entry_problem = _pipeline_entry_problem(tagger)
        if entry_problem:
            raise TypeError(entry_problem)
        yield from _iter_serial_results(
            tagger, paths, thresholds=thresholds, max_tags=max_tags,
            stop_checker=stop_checker, stats=stats)
        return
    pipeline = _StreamingPipeline(
        tagger=tagger, image_paths=paths, thresholds=thresholds, max_tags=max_tags,
        batch_setting=batch_setting, workers_setting=workers_setting,
        onnx_threads_setting=onnx_threads_setting, hooks=_stream_hooks(),
        progress_cb=None, stop_checker=stop_checker, failed_paths=None, stats=stats,
        unsupported_reason=str(reason) if reason else None,
        raw_scores=raw_scores,
    )
    yield from pipeline.stream()


def _serial_infer_one(tagger, path, *, thresholds, max_tags):
    """直列経路の 1 件分（読込 → EXIF → 推論）。

    戻り値は ``(TagResult, None, None)`` か ``(None, error_kind, cause)``。
    ``error_kind`` は ``"load"``（open / EXIF / copy の失敗）か
    ``"inference"``（``infer_batch`` の失敗）。例外はその場で値に落とし、
    呼び出し側（直列の一括経路・ストリーミング経路）が同じ分類で処分する。
    """
    from PIL import Image as _PILImage
    from PIL import ImageOps as _PILImageOps

    from .text_io import long_path_str as _lps

    try:
        with _PILImage.open(_lps(path)) as opened:
            image = _PILImageOps.exif_transpose(opened)
            image.load()
            image = image.copy()
    except Exception as e:
        return None, "load", e
    try:
        results = tagger.infer_batch([image], thresholds=thresholds, max_tags=max_tags)
        if len(results) != 1:
            raise ValueError(f"infer_batch returned {len(results)} results for 1 image")
        return results[0], None, None
    except Exception as e:
        return None, "inference", e


def _run_serial(tagger, image_paths, *, thresholds, max_tags, hooks,
                progress_cb, stop_checker, failed_paths, stats) -> PipelineResult:
    """インターフェースを持たないタガー向けの直列フォールバック（外部利用者向け）。

    パイプライン経路と同じフック契約に揃える: 重複はスキップ、既存ファイルの
    モード判定とASK解決、write_fnの例外はその1件のerror（MemoryErrorは伝播）、
    未知kindはerror、account/on_accountedは1件1回まで。
    """
    _reset_per_run_stats(stats)
    if isinstance(stats, dict):
        stats["effective_batch"] = 1
        stats["effective_workers"] = 1
        stats["final_cap"] = 1
    paths = list(image_paths)
    total = len(paths)
    result = PipelineResult(total=total, effective_batch=1, effective_workers=1)
    try:
        seen: set[Path] = set(failed_paths or ())

        def _mark_failed(path):
            if path in seen:
                return
            seen.add(path)
            result.failed.append(path)
            if failed_paths is not None:
                failed_paths.append(path)

        duplicates = _duplicate_indices(paths, hooks.output_path_for,
                                        casefold=hooks.duplicate_casefold)
        step = _progress_step_for(total) if total else 1
        for idx, path in enumerate(paths):
            ctx = EngineItemContext(
                index=idx, total=total, image_path=path,
                output_path=hooks.output_path_for(path), mode=hooks.mode,
            )
            if stop_checker and stop_checker():
                result.errors += 1
                result.items.append(ItemStatus(index=idx, path=path, status="cancelled", reason="stopped"))
                _mark_failed(path)
                for rest in range(idx + 1, total):
                    result.errors += 1
                    result.items.append(ItemStatus(index=rest, path=paths[rest], status="cancelled", reason="stopped"))
                    _mark_failed(paths[rest])
                result.stopped_at = idx
                break
            if idx in duplicates:
                result.skipped += 1
                result.items.append(ItemStatus(
                    index=idx, path=path, status="skipped_duplicate",
                    reason=f"duplicate of index {duplicates[idx]}"))
                if progress_cb and ((idx + 1) % step == 0 or idx == total - 1):
                    progress_cb(idx + 1, total)
                continue
            try:
                ctx.relative_path = Path(hooks.relative_path_for(path))
            except Exception:
                result.errors += 1
                result.items.append(ItemStatus(index=idx, path=path, status="error"))
                _mark_failed(path)
                if progress_cb and ((idx + 1) % step == 0 or idx == total - 1):
                    progress_cb(idx + 1, total)
                continue
            ctx.existed = bool(hooks.exists_fn(ctx.output_path)) if hooks.exists_fn else False
            if ctx.existed:
                if hooks.mode == "skip":
                    result.skipped += 1
                    result.items.append(ItemStatus(index=idx, path=path, status="skipped_existing", reason="existing txt"))
                    if progress_cb and ((idx + 1) % step == 0 or idx == total - 1):
                        progress_cb(idx + 1, total)
                    continue
                if hooks.mode == "ask":
                    if hooks.resolve_ask_fn is None:
                        result.skipped += 1
                        result.items.append(ItemStatus(index=idx, path=path, status="skipped_existing", reason="existing txt"))
                        if progress_cb and ((idx + 1) % step == 0 or idx == total - 1):
                            progress_cb(idx + 1, total)
                        continue
                    _is_target = hooks.ask_target_fn(ctx.output_path) if hooks.ask_target_fn else True
                    if _is_target:
                        _decision = hooks.resolve_ask_fn(ctx.output_path)
                        if _decision == "skip" or _decision not in ("overwrite", "append"):
                            result.skipped += 1
                            result.items.append(ItemStatus(index=idx, path=path, status="skipped_existing", reason="existing txt"))
                            if progress_cb and ((idx + 1) % step == 0 or idx == total - 1):
                                progress_cb(idx + 1, total)
                            continue
                        ctx.decision = _decision
                elif hooks.mode == "overwrite":
                    ctx.decision = "overwrite"
                elif hooks.mode == "append":
                    ctx.decision = "append"
            tag_result, error_kind, _cause = _serial_infer_one(
                tagger, path, thresholds=thresholds, max_tags=max_tags)
            if tag_result is None:
                # 読込失敗は corrupt、推論失敗は error（直列経路の従来の分類）。
                result.errors += 1
                result.items.append(ItemStatus(
                    index=idx, path=path, status="corrupt" if error_kind == "load" else "error"))
                _mark_failed(path)
            else:
                # Re-check existence immediately before writing, as in the pipeline.
                write_skip = False
                if hooks.exists_fn and ctx.existed and not hooks.exists_fn(ctx.output_path):
                    ctx.existed = False
                    ctx.decision = None
                if hooks.exists_fn and not ctx.existed and hooks.exists_fn(ctx.output_path):
                    if hooks.mode == "skip":
                        write_skip = True
                    elif hooks.mode == "ask":
                        if hooks.resolve_ask_fn is None:
                            write_skip = True
                        elif stop_checker and stop_checker():
                            result.errors += 1
                            result.items.append(ItemStatus(index=idx, path=path, status="cancelled", reason="stopped"))
                            _mark_failed(path)
                            for rest in range(idx + 1, total):
                                result.errors += 1
                                result.items.append(ItemStatus(index=rest, path=paths[rest], status="cancelled", reason="stopped"))
                                _mark_failed(paths[rest])
                            result.stopped_at = idx
                            break
                        else:
                            _decision = hooks.resolve_ask_fn(ctx.output_path)
                            if _decision not in ("overwrite", "append"):
                                write_skip = True
                            else:
                                ctx.decision = _decision
                    elif hooks.mode == "append":
                        ctx.decision = "append"
                    elif hooks.mode == "overwrite":
                        ctx.decision = "overwrite"
                    ctx.existed = True
                if write_skip:
                    result.skipped += 1
                    result.items.append(ItemStatus(index=idx, path=path, status="skipped_existing", reason="existing txt"))
                else:
                    _accounted: list = []

                    def _account(change, _acc=_accounted, _idx=idx):
                        if _idx in _acc:
                            return
                        _acc.append(_idx)
                        result.changes.append(change)
                        if hooks.on_accounted is not None:
                            try:
                                hooks.on_accounted(change)
                            except MemoryError:
                                raise
                            except Exception as _cb_error:
                                log_dbg(f"onnx serial: on_accounted callback failed for index {_idx}: {_cb_error!r}")

                    try:
                        kind, _change = hooks.write_fn(ctx, tag_result, _account)
                    except MemoryError:
                        raise
                    except Exception as _write_error:
                        log_dbg(f"onnx serial: write_fn failed for index {idx}: {_write_error!r}")
                        kind, _change = "error", None
                    if kind not in ("written", "unchanged", "error"):
                        kind = "error"
                    if idx in _accounted:
                        result.written += 1
                        result.items.append(ItemStatus(index=idx, path=path, status="written"))
                    elif kind == "written":
                        result.written += 1
                        result.changes.append(_change)
                        if hooks.on_accounted is not None:
                            try:
                                hooks.on_accounted(_change)
                            except MemoryError:
                                raise
                            except Exception as _cb_error:
                                log_dbg(f"onnx serial: on_accounted callback failed for index {idx}: {_cb_error!r}")
                        result.items.append(ItemStatus(index=idx, path=path, status="written"))
                    elif kind == "unchanged":
                        result.unchanged += 1
                        result.items.append(ItemStatus(index=idx, path=path, status="unchanged"))
                    else:
                        result.errors += 1
                        result.items.append(ItemStatus(index=idx, path=path, status="error"))
                        _mark_failed(path)
            if progress_cb and ((idx + 1) % step == 0 or idx == total - 1):
                progress_cb(idx + 1, total)
    finally:
        if isinstance(stats, dict):
            stats["effective_batch"] = 1
            stats["effective_workers"] = 1
            stats["final_cap"] = 1
            stats["failed_items"] = int(result.errors)
    return result


@dataclass
class TaggingResults:
    """結果列を返す入口（collect_tag_results）の戻り値。"""
    results: list = field(default_factory=list)  # 入力順の TagResult|None
    statuses: list = field(default_factory=list)  # ItemStatus 列（入力順）
    failed: list = field(default_factory=list)
    written: int = 0
    skipped: int = 0
    unchanged: int = 0
    errors: int = 0
    stopped_at: int | None = None
    effective_batch: int = 0
    effective_workers: int = 0


def collect_tag_results(
    tagger,
    image_paths,
    *,
    thresholds=None,
    max_tags=None,
    batch_setting: int = 0,
    workers_setting: int = 0,
    onnx_threads_setting: int = 0,
    progress_cb=None,
    stop_checker=None,
    failed_paths=None,
    stats=None,
) -> TaggingResults:
    """txt 書出しを前提としない一括タグ付け（結果列を返す入口）。

    入力順の TagResult 列（失敗・スキップ・キャンセルは None）と
    ページ単位の状態を返す。入力は一度だけ list 化して使い回す
    （ジェネレータ入力でも結果列が空にならない）。重複判定は入力キー
    そのもの（大文字小文字を区別する）基準のため、同名で拡張子違いの
    入力も欠落しない。既存ファイルの扱いは行わない
    （mode="overwrite" 固定で exists 判定も行わない）。
    """
    _reset_per_run_stats(stats)
    paths = list(image_paths)
    captured: dict[int, TagResult] = {}

    def _write(ctx, tag_result, account):
        captured[ctx.index] = tag_result
        account(tag_result)
        return "written", tag_result

    hooks = PipelineHooks(
        output_path_for=lambda p: Path(p),
        relative_path_for=lambda p: Path(p.name),
        exists_fn=lambda p: False,
        write_fn=_write,
        mode="overwrite",
        duplicate_casefold=False,
    )
    result = run_tagging(
        tagger, paths, thresholds=thresholds, max_tags=max_tags,
        batch_setting=batch_setting, workers_setting=workers_setting,
        onnx_threads_setting=onnx_threads_setting, hooks=hooks,
        progress_cb=progress_cb, stop_checker=stop_checker,
        failed_paths=failed_paths, stats=stats,
    )
    return TaggingResults(
        results=[captured.get(i) for i in range(len(paths))],
        statuses=list(result.items),
        failed=list(result.failed),
        written=result.written, skipped=result.skipped,
        unchanged=result.unchanged, errors=result.errors,
        stopped_at=result.stopped_at,
        effective_batch=result.effective_batch,
        effective_workers=result.effective_workers,
    )
