"""S0 計測基盤（エンジン向けベンチの定義と補助）。

このモジュールは公開 API 契約（層A / 層B）の外にある。ベンチ・計測・再開・
環境記録の「定義」をここに固定し、ベンチ CLI とパイプライン stats の双方から
使う。数値の意味をここ 1 箇所で決めることで、後段スライスの比較条件が
ぶれないようにする。

含むもの:
- コーディネータの排他的状態と時間会計（``CoordinatorClock``）
- 段別時間の件数・平均・最大（``StageTimer``）
- stats の JSON 表現（ヒストグラムのキー形式）
- 環境メタデータ（``collect_environment``）
- fixture の層別メタデータ（``collect_fixture_metadata``）
- チェックポイント再開キーと条件指紋の照合（``resume_key`` ほか）
- provider 三値（cuda / directml / cpu）の分類・混成検出・セル写像
- 時間予算の見積りと条件計画（§4.5）
- legacy 比較データ契約（§4.1 legacy 比較データ契約）
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

S0_SCHEMA_VERSION = 4

# --- コーディネータの排他的状態 ---------------------------------------------
# 時間はこの 8 状態のどれか 1 つに必ず属する（後処理も独立した排他状態）。
# 計測区間は「最初のアイテム投入」から「最後の結果確定」までで、区間合計が
# 区間壁時計と一致しない場合・other が OTHER_MAX_RATIO を超える場合は
# 「未計測」として判定に使わない。
COORDINATOR_STATES = (
    "eligibility",  # 適格判定（重複・既存・ASK 対象・ヘッダ確認）
    "inference",    # 推論（stack + session.run）
    "postprocess",  # 後処理（活性化 + 選別）
    "write",        # 書込
    "wait",         # future 完了待ち（ポーリング間隔を含む）
    "ask",          # ASK の解決待ち（resolver 呼び出し）
    "other",        # 上記以外（明示的に計上した区間のみ。残差では定義しない）
    "teardown",     # 終了処理（executor の shutdown 等）
)
# 排他状態の内数（合計には足さない）。
COORDINATOR_SUBSET_STATES = (
    "head_blocked",   # wait の内数
    "budget_wait",    # wait の内数
)

PREPROCESS_STAGES = ("decode", "resize", "normalize")
INFERENCE_STAGES = ("stack", "session_run")
POSTPROCESS_STAGES = ("activate", "select")
STAGE_NAMES = PREPROCESS_STAGES + INFERENCE_STAGES + POSTPROCESS_STAGES

# イベント → 状態の対応表。ここに無いイベントは other に落とすのではなく
# 「未計測」にする（残差定義を避けるため）。
EVENT_STATES: dict[str, str] = {
    "eligibility_start": "eligibility",
    "eligibility_end": "eligibility",
    "infer_start": "inference",
    "infer_end": "inference",
    "postprocess_start": "postprocess",
    "postprocess_end": "postprocess",
    "write_start": "write",
    "write_end": "write",
    "wait_start": "wait",
    "wait_end": "wait",
    "ask_start": "ask",
    "ask_end": "ask",
    "teardown_start": "teardown",
    "teardown_end": "teardown",
    "other_start": "other",
    "other_end": "other",
}

# other の上限比率。超えたら合計を「未計測」にする（内訳が信用できない）。
OTHER_MAX_RATIO = 0.05
# 区間合計の許容差は「区間壁時計の 1%」と「6 桁丸め＋境界計時の微小ゆらぎ」の
# 大きい方に統一する。
INTERVAL_SUM_TOLERANCE_RATIO = 0.01
ROUNDING_ALLOWANCE_S = 0.0001
# 後方互換の別名。全体・区間・スキーマの許容は interval_sum_tolerance_s に統一。
RESIDUAL_TOLERANCE_S = ROUNDING_ALLOWANCE_S
# 比率判定を始める最小の合計時間。境界（ちょうど 50ms）から判定する。
MIN_TOTAL_FOR_RATIO = 0.05
# 第二指標の異常値（負値・巨大値）を弾く上限。
MAX_SECOND_INDICATOR = 10.0
# 実効 workers の上限（core の _AUTO_WORKER_MAX と同じ）。非対応モデルは 1 固定。
MAX_EFFECTIVE_WORKERS = 16
# 実効 batch の上限（core の _AUTO_BATCH_MAX と同じ。固定入力次元がある場合は
# その値が優先される）。
MAX_EFFECTIVE_BATCH = 64
# 失敗段帰属として生成側が記録しうる段名。
ALLOWED_FAILED_STAGES = ("stack", "session_run", "validate", "activate", "select")
# 未計測理由として生成側が記録しうる値（任意文字列を拒否する）。
MEASUREMENT_UNMEASURED_REASONS = frozenset({
    "no_submission",
    "interval_incomplete",
    "residual",
    "other_ratio",
    "reclassify_overflow",
    "teardown_before_last_result",
    "stream_stopped",
    "stream_errorized",
    "raw_scores_fallback_uninstrumented",
    "missing_stage_stats",
    "unbalanced_pop",
})


def interval_sum_tolerance_s(wall_s: float) -> float:
    """区間合計の許容差（壁時計の 1% と 6 桁丸め余裕の大きい方）。"""
    return max(abs(float(wall_s)) * INTERVAL_SUM_TOLERANCE_RATIO, ROUNDING_ALLOWANCE_S)

# 支配段判定の閾値（前処理は第二指標、推論・後処理は排他比で判定する）。
STAGE_THRESHOLDS = {
    "inference_min": 0.70,
    "preprocess_plus_postprocess_max": 0.15,
    "preprocess_alone_max_s1_before": 0.25,
    "preprocess_alone_max_s1_after": 0.20,
}

REPRESENTATIVE_DEFINITION = {
    "rule": "median_if_ge_3_else_larger",
    "iterations_1": "only",
    "iterations_2": "larger_wall_s",
    "iterations_ge_3": "closest_to_median_wall_s",
    "even_median": "average_of_two_middle_wall_values_then_closest_index",
    "tie_break": "earliest_index",
    "stage_source": "selected_representative_iteration",
}


def stats_totals_key(state: str) -> str:
    """状態 → stats キー（``coordinator_<state>_s``）。

    既存の stats キー（``inference_s`` / ``postprocess_s`` など）と衝突させない
    ため、コーディネータ状態は必ず ``coordinator_`` 前置きにする。
    """
    return f"coordinator_{state}_s"


def record_stage_stat(stats: dict[str, Any] | None, stage: str, seconds: float) -> None:
    """段別時間を既存の ``<stage>_s/_n/_avg_s/_max_s`` 形式で加算する。"""
    if stats is None:
        return
    value = max(0.0, float(seconds))
    total_key = f"{stage}_s"
    count_key = f"{stage}_n"
    stats[total_key] = float(stats.get(total_key, 0.0)) + value
    stats[count_key] = int(stats.get(count_key, 0)) + 1
    stats[f"{stage}_max_s"] = max(float(stats.get(f"{stage}_max_s", 0.0)), value)
    stats[f"{stage}_avg_s"] = round(float(stats[total_key]) / int(stats[count_key]), 6)


class CoordinatorClock:
    """コーディネータの排他的状態を積み上げる時計（スタック方式）。

    ループ骨格を ``other`` で包み、その内側で実作業の状態を push/pop する。
    時間は常にスタック先頭の状態へ計上されるため、合計は壁時計と一致する。
    ``mark_measure_start`` / ``mark_measure_end`` で計測区間（最初の投入から
    最後の結果確定まで）を切ると、区間内の排他状態別秒数と区間壁時計を
    別建てで保持する。``as_stats()`` は従来の全区間会計に加えて
    ``measurement``（区間別秒数・全体秒数・排他比・other 比率・未計測理由）を返す。
    """

    def __init__(self, *, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self.started_at: float | None = None
        self._stack: list[tuple[str, float]] = []
        self.totals: dict[str, float] = {state: 0.0 for state in COORDINATOR_STATES}
        self.head_blocked_s = 0.0
        self.budget_wait_s = 0.0
        self.unmeasured_reason: str | None = None
        # 計測区間（最初のアイテム投入〜最後の結果確定）の会計。
        self.measure_totals: dict[str, float] = {state: 0.0 for state in COORDINATOR_STATES}
        self.measurement_started_at: float | None = None
        self.measurement_ended_at: float | None = None
        self.measurement_end_reason: str | None = None
        self._measurement_active = False
        self.reclassify_overflow_full = False
        self.reclassify_overflow_measurement = False

    # -- 基本操作 ---------------------------------------------------------
    def start(self) -> None:
        if self.started_at is None:
            self.started_at = float(self._clock())

    def _settle(self, now: float) -> None:
        if not self._stack:
            return
        state, since = self._stack[-1]
        elapsed = max(0.0, now - since)
        self.totals[state] += elapsed
        if self._measurement_active:
            self.measure_totals[state] += elapsed
        self._stack[-1] = (state, now)

    def _pause_top(self) -> None:
        self._settle(float(self._clock()))

    def push(self, state: str) -> None:
        if state not in COORDINATOR_STATES:
            raise ValueError(f"unknown coordinator state: {state!r}")
        self.start()
        now = float(self._clock())
        # まだ何も計上していない最初の状態開始では、start() から push() までの
        # 微小な無状態ギャップを残差にしない（start を最初の状態開始へ揃える）。
        if (not self._stack
                and all(value == 0.0 for value in self.totals.values())
                and self.measurement_started_at is None):
            self.started_at = now
        self._settle(now)
        self._stack.append((state, now))

    def _pop_at(self, now: float) -> None:
        if not self._stack:
            self.unmeasured_reason = self.unmeasured_reason or "unbalanced_pop"
            return
        state, since = self._stack.pop()
        elapsed = max(0.0, now - since)
        self.totals[state] += elapsed
        if self._measurement_active:
            self.measure_totals[state] += elapsed
        if self._stack:
            self._stack[-1] = (self._stack[-1][0], now)

    def pop(self) -> None:
        self._pop_at(float(self._clock()))

    def mark_measure_start(self, now: float | None = None) -> None:
        """計測区間の開始（最初のアイテム投入時点）を記録する。"""
        if self._measurement_active or self.measurement_started_at is not None:
            return
        self.start()
        moment = float(self._clock()) if now is None else float(now)
        self._settle(moment)
        self.measure_totals = {state: 0.0 for state in COORDINATOR_STATES}
        self.measurement_started_at = moment
        self.measurement_ended_at = None
        self.measurement_end_reason = None
        self._measurement_active = True

    def mark_measure_end(self, now: float | None = None, *, reason: str | None = None) -> None:
        """計測区間の終了（最後の結果確定時点）を記録する。"""
        if not self._measurement_active:
            return
        moment = float(self._clock()) if now is None else float(now)
        self._settle(moment)
        self.measurement_ended_at = moment
        self.measurement_end_reason = reason
        self._measurement_active = False

    def measurement_active(self) -> bool:
        return self._measurement_active

    def measurement_wall_s(self) -> float:
        if self.measurement_started_at is None:
            return self.wall_s()
        end = self.measurement_ended_at
        if end is None:
            end = float(self._clock())
        return max(0.0, end - self.measurement_started_at)

    def reclassify(self, *, from_state: str, to_state: str, seconds: float) -> float:
        """排他状態間で時間を付け替える（合計は変えない）。

        core が計測した postprocess 時間を inference 状態から postprocess 状態へ
        移すために使う。要求量が移動元の実測時間を超えた場合は黙って切り捨てず、
        全体会計と区間会計を別々に overflow として記録する。戻り値は実際に
        動かせた秒数（最大値）。
        """
        if from_state not in COORDINATOR_STATES or to_state not in COORDINATOR_STATES:
            raise ValueError("unknown coordinator state")
        amount = max(0.0, float(seconds))
        if amount <= 0:
            return 0.0
        moved = 0.0
        for scope, totals in (("full", self.totals), ("measurement", self.measure_totals)):
            available = float(totals.get(from_state, 0.0))
            if amount > available + 1e-9:
                if scope == "full":
                    self.reclassify_overflow_full = True
                elif self.measurement_started_at is not None:
                    self.reclassify_overflow_measurement = True
            take = min(amount, available)
            if take <= 0:
                continue
            totals[from_state] = available - take
            totals[to_state] = float(totals.get(to_state, 0.0)) + take
            moved = max(moved, take)
        return moved

    def state(self, name: str):
        """``with clock.state("wait"):`` の形で使う文脈管理器。"""
        clock = self

        class _Ctx:
            def __enter__(self):
                clock.push(name)
                return clock

            def __exit__(self, *exc_info):
                clock.pop()
                return False

        return _Ctx()

    def record_subset(self, name: str, seconds: float) -> None:
        """待ち時間の内数を記録する（合計には足さない＝二重計上しない）。"""
        if seconds <= 0:
            return
        if name == "head_blocked":
            self.head_blocked_s += float(seconds)
        elif name == "budget_wait":
            self.budget_wait_s += float(seconds)
        else:  # pragma: no cover - 呼び出し側の誤り
            raise ValueError(f"unknown subset timer: {name!r}")

    # -- 集計 -------------------------------------------------------------
    def wall_s(self) -> float:
        if self.started_at is None:
            return 0.0
        return max(0.0, float(self._clock()) - self.started_at)

    @staticmethod
    def _measurement_dict(
        state_s: dict[str, float],
        wall: float,
        residual: float,
        *,
        unmeasured: bool,
        reason: str | None,
        closed: bool,
    ) -> dict[str, Any]:
        rounded_wall = round(float(wall), 6)
        rounded_state = {state: round(float(state_s.get(state, 0.0)), 6)
                         for state in COORDINATOR_STATES}
        rounded_residual = round(max(0.0, float(residual)), 6)
        ratios = {
            state: (round(rounded_state[state] / rounded_wall, 6)
                    if rounded_wall > 0 else 0.0)
            for state in COORDINATOR_STATES
        }
        other_ratio = ((rounded_state["other"] + rounded_residual) / rounded_wall
                       if rounded_wall > 0 else 0.0)
        return {
            "wall_s": rounded_wall,
            "state_s": rounded_state,
            "exclusive_ratio": ratios,
            "other_ratio": round(other_ratio, 6),
            "residual_s": rounded_residual,
            "interval_closed": bool(closed),
            "other_ratio_check_applies": bool(rounded_wall >= MIN_TOTAL_FOR_RATIO),
            "unmeasured": bool(unmeasured),
            "unmeasured_reason": reason,
        }

    def as_stats(self) -> dict[str, Any]:
        """stats へ足し込める形。

        全体会計（起動〜終了）は ``full_accounting`` に別キーで常に公開し、
        ``measurement`` の未計測判定は計測区間（最初の投入〜最後の結果確定）
        だけで決める。投入が一度も無い場合は区間を作らず ``no_submission`` と
        して未計測にし、``coordinator_unmeasured`` も同じ判定に揃える。
        """
        now = float(self._clock())
        while self._stack:
            self._pop_at(now)
        total = max(0.0, now - self.started_at) if self.started_at is not None else 0.0
        measured = sum(self.totals.values())
        residual = max(0.0, total - measured)
        full_mismatch = abs(total - measured)
        rounded_total = round(total, 6)
        full_other_ratio = (
            round((round(self.totals["other"], 6) + round(residual, 6))
                  / rounded_total, 6)
            if rounded_total > 0 else 0.0)
        full_reason = self.unmeasured_reason
        if full_reason is None:
            if full_mismatch > interval_sum_tolerance_s(total):
                full_reason = "residual"
            elif (rounded_total >= MIN_TOTAL_FOR_RATIO
                  and full_other_ratio > OTHER_MAX_RATIO):
                full_reason = "other_ratio"
            elif self.reclassify_overflow_full:
                full_reason = "reclassify_overflow"
        full_block = self._measurement_dict(
            self.totals, total, residual,
            unmeasured=full_reason is not None, reason=full_reason, closed=True)

        if self.measurement_started_at is None:
            measure_wall = 0.0
            measure_state = {state: 0.0 for state in COORDINATOR_STATES}
            measure_residual = 0.0
            closed = False
            measurement_reason: str | None = "no_submission"
        else:
            end = self.measurement_ended_at if self.measurement_ended_at is not None else now
            measure_wall = max(0.0, end - self.measurement_started_at)
            measure_state = dict(self.measure_totals)
            measure_sum = sum(measure_state.values())
            measure_residual = max(0.0, measure_wall - measure_sum)
            measure_mismatch = abs(measure_wall - measure_sum)
            rounded_measure_wall = round(measure_wall, 6)
            measure_other_ratio = (
                round((round(measure_state["other"], 6) + round(measure_residual, 6))
                      / rounded_measure_wall, 6)
                if rounded_measure_wall > 0 else 0.0)
            closed = self.measurement_ended_at is not None
            measurement_reason = None
            if not closed:
                measurement_reason = "interval_incomplete"
            elif self.measurement_end_reason:
                measurement_reason = self.measurement_end_reason
            elif self.reclassify_overflow_measurement:
                measurement_reason = "reclassify_overflow"
            elif measure_mismatch > interval_sum_tolerance_s(measure_wall):
                measurement_reason = "residual"
            elif (rounded_measure_wall >= MIN_TOTAL_FOR_RATIO
                  and measure_other_ratio > OTHER_MAX_RATIO):
                measurement_reason = "other_ratio"
        base_measurement = self._measurement_dict(
            measure_state, measure_wall, measure_residual,
            unmeasured=measurement_reason is not None,
            reason=measurement_reason, closed=closed)
        base_measurement["threshold_checks"] = evaluate_stage_thresholds(base_measurement)

        top_reason = measurement_reason
        stats: dict[str, Any] = {
            "coordinator_total_s": round(total, 6),
            "head_blocked_s": round(self.head_blocked_s, 6),
            "budget_wait_s": round(self.budget_wait_s, 6),
            "coordinator_other_s": round(self.totals["other"], 6),
            "coordinator_unmeasured": top_reason is not None,
            "coordinator_unmeasured_reason": top_reason,
            "measurement": base_measurement,
            "full_accounting": full_block,
            "coordinator_full": full_block,
            "coordinator_full_unmeasured": full_reason is not None,
            "coordinator_full_unmeasured_reason": full_reason,
        }
        stats.update({stats_totals_key(state): round(self.totals[state], 6)
                      for state in COORDINATOR_STATES})
        stats["coordinator_postprocess_s"] = stats[stats_totals_key("postprocess")]
        return stats


class StageTimer:
    """段別時間の合計・件数・平均・最大。キーは ``<prefix><stage>_s`` 系。"""

    def __init__(self, prefix: str = "") -> None:
        self.prefix = prefix
        self.total: dict[str, float] = {}
        self.count: dict[str, int] = {}
        self.max: dict[str, float] = {}

    def add(self, stage: str, seconds: float) -> None:
        value = max(0.0, float(seconds))
        self.total[stage] = self.total.get(stage, 0.0) + value
        self.count[stage] = self.count.get(stage, 0) + 1
        self.max[stage] = max(self.max.get(stage, 0.0), value)

    def as_stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {}
        for stage, total in self.total.items():
            count = self.count.get(stage, 0)
            stats[f"{self.prefix}{stage}_s"] = round(total, 6)
            stats[f"{self.prefix}{stage}_n"] = count
            if count:
                stats[f"{self.prefix}{stage}_avg_s"] = round(total / count, 6)
            stats[f"{self.prefix}{stage}_max_s"] = round(self.max.get(stage, 0.0), 6)
        return stats


# --- stats の JSON 表現（キー形式を固定する） -------------------------------
BATCH_HIST_KEY = "batch_hist"      # {"ok": {"1": n, ...}, "failed": {"1": n, ...}}
SHAPE_HIST_KEY = "shape_hist"      # {"real": {"BxHxW": n}, "padded": {"BxHxW": n}}
QUEUE_DEPTH_MAX_KEY = "queue_depth_max"
INFER_CALLS_KEY = "infer_calls"    # 失敗試行を含む（定義：試行回数）
INFER_FAILED_KEY = "infer_failed_calls"


def shape_key(shape: Any) -> str:
    """入力形状 → ``BxHxW...`` の決定的キー（JSON のキーに使う）。"""
    dims = [int(d) for d in shape]
    return "x".join(str(d) for d in dims)


def bump_hist(hist: dict[str, dict[str, int]], bucket: str, key: str, count: int = 1) -> None:
    """ヒストグラムへ 1 件足す（bucket は ``ok`` / ``failed`` / ``real`` / ``padded``）。"""
    bucket_hist = hist.setdefault(bucket, {})
    bucket_hist[key] = bucket_hist.get(key, 0) + int(count)


def empty_hist(buckets: tuple[str, ...]) -> dict[str, dict[str, int]]:
    return {bucket: {} for bucket in buckets}


BATCH_HIST_BUCKETS = ("ok", "failed")
SHAPE_HIST_BUCKETS = ("real", "padded")


def merge_hist(target: dict[str, dict[str, int]], source: dict[str, dict[str, int]]) -> None:
    """stats のヒストグラムを統合する（JSON 往復後も同じ形に保つ）。"""
    for bucket, counts in (source or {}).items():
        for key, value in (counts or {}).items():
            bump_hist(target, bucket, str(key), int(value))


# --- 環境メタデータ ---------------------------------------------------------
def _cpu_model() -> str:
    """CPU 型番（取得できなければ ``"unavailable"``）。"""
    try:
        if sys.platform.startswith("linux"):
            text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            match = re.search(r"(?m)^model name\s*:\s*(.+)$", text)
            if match:
                return match.group(1).strip()
        if sys.platform == "darwin":
            return platform.processor() or "unavailable"
        if sys.platform.startswith("win"):
            return os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or "unavailable"
    except OSError:
        pass
    return "unavailable"


def physical_core_count() -> tuple[int | None, str]:
    """物理コア数と取得手段（§4.1 / U-5 の前提）。

    取得できなければ ``(None, reason)``。論理コア数や affinity 数で代用しない
    （SMT 無効機・ハイブリッド CPU でずれるため）。affinity は「この
    プロセスが使える範囲」として別キーに記録し、上限式の分母には使わない。
    """
    try:
        if sys.platform.startswith("linux"):
            text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            cores = {m.group(1) for m in re.finditer(r"(?m)^cpu cores\s*:\s*(\d+)$", text)}
            pairs = re.findall(
                r"(?ms)^physical id\s*:\s*(\d+).*?^cpu cores\s*:\s*(\d+)", text)
            if pairs:
                # 論理 CPU ブロックごとに同じ組が繰り返されるため、physical id
                # ごとに 1 回だけ数える（全ブロック合計だと論理コア数倍に膨らむ）。
                per_package: dict[str, int] = {}
                for physical_id, count in pairs:
                    per_package[physical_id] = max(per_package.get(physical_id, 0), int(count))
                return sum(per_package.values()), "proc_cpuinfo_physical_id_x_cpu_cores"
            if cores:
                return sum(int(c) for c in cores), "proc_cpuinfo_cpu_cores"
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.physicalcpu"], capture_output=True,
                                 text=True, timeout=3, check=False)
            if out.returncode == 0 and out.stdout.strip().isdigit():
                return int(out.stdout.strip()), "sysctl_hw.physicalcpu"
        if sys.platform.startswith("win"):
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum"],
                capture_output=True, text=True, timeout=10, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if out.returncode == 0 and out.stdout.strip().isdigit():
                return int(out.stdout.strip()), "cim_win32_processor_numberofcores"
    except (OSError, ValueError, subprocess.SubprocessError):  # pragma: no cover - 環境依存
        return None, "unavailable"
    return None, "unavailable"


def affinity_cpu_count() -> int | None:
    """このプロセスが使える論理 CPU 数（affinity）。記録専用で上限式には使わない。"""
    try:
        return len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return None


def _gpu_identification() -> dict[str, Any]:
    """GPU 同定情報（取得できる範囲で。取れなければ unavailable）。"""
    info: dict[str, Any] = {"name": "unavailable", "driver": "unavailable",
                            "vram_mb": None, "cuda_components": "unavailable"}
    try:
        if sys.platform.startswith("win"):
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 ("Get-CimInstance Win32_VideoController | "
                  "Select-Object -First 1 Name,DriverVersion,AdapterRAM | "
                  "ConvertTo-Json -Compress")],
                capture_output=True, text=True, timeout=10, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if out.returncode == 0 and out.stdout.strip():
                data = json.loads(out.stdout)
                if isinstance(data, dict):
                    info["name"] = str(data.get("Name") or "unavailable")
                    info["driver"] = str(data.get("DriverVersion") or "unavailable")
                    ram = data.get("AdapterRAM")
                    info["vram_mb"] = ram // (1024 * 1024) if isinstance(ram, int) else None
    except (OSError, ValueError, subprocess.SubprocessError):  # pragma: no cover - 環境依存
        pass
    return info


def collect_environment(*, ort_module: Any = None) -> dict[str, Any]:
    """環境メタデータ（計測区間外の値も含む）。

    ``session_create_s`` / ``warmup_s`` は計測区間外として **別キー** に置き、
    推論時間へ混ぜない。物理コア数は取得手段つきで返し、取得不能なら
    ``None`` ＋ ``"unavailable"``（論理コアで代用しない）。
    """
    from . import core as _core  # 遅延 import（core → measure の循環を避ける）

    logical = os.cpu_count()
    physical, physical_source = physical_core_count()
    numpy_version: str | None = getattr(_core.np, "__version__", None)
    pillow_version: str | None = None
    try:
        pillow_version = importlib.metadata.version("Pillow")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover - 依存は必須
        pillow_version = None
    ort_version = None
    ort_providers: list[str] = []
    try:
        if ort_module is not None:
            ort_version = str(getattr(ort_module, "__version__", "") or None)
            ort_providers = sorted(ort_module.get_available_providers())
        else:
            from .providers import _installed_ort_version

            ort_version = _installed_ort_version()
    except (ImportError, AttributeError, OSError):  # pragma: no cover - 環境依存
        pass
    return {
        "schema": S0_SCHEMA_VERSION,
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "ram_mb": _ram_mb(),
        "logical_cpu": logical,
        "physical_cpu": physical,
        "physical_cpu_source": physical_source,
        "affinity_cpu": affinity_cpu_count(),
        "cpu_model": _cpu_model(),
        "numpy": numpy_version,
        "pillow": pillow_version,
        "onnxruntime": ort_version,
        "providers": ort_providers,
        "gpu": _gpu_identification(),
        "session_create_s": None,  # 計測区間外。ベンチが埋める。
        "warmup_s": None,          # 計測区間外。ベンチが埋める。
        "startup_s": None,         # 計測区間外。起動〜条件実行前。ベンチが埋める。
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _ram_mb() -> int | None:
    try:
        if sys.platform.startswith("linux"):
            text = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
            match = re.search(r"(?m)^MemTotal:\s*(\d+) kB", text)
            if match:
                return int(match.group(1)) // 1024
        if sys.platform == "darwin":  # pragma: no cover - macOS
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                 text=True, timeout=3, check=False)
            if out.returncode == 0 and out.stdout.strip().isdigit():
                return int(out.stdout.strip()) // (1024 * 1024)
    except (OSError, ValueError, subprocess.SubprocessError):  # pragma: no cover
        return None
    return None


# --- fixture の層別メタデータ -----------------------------------------------
AUGMENTATION_RATIO_MAX = 0.25


def _percentile(values: list[int], fraction: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def collect_fixture_metadata(paths: Any, *, augmented: set | None = None) -> dict[str, Any]:
    """fixture の層別メタデータ（§4.1）。

    ``augmented`` に増強で生成したパスを渡すと、増強前後を分けて記録し、
    増強比率が ``AUGMENTATION_RATIO_MAX`` を超えたら ``unmeasured`` を立てる
    （増強分は層別判定から除外するが、全体秒数・段別時間には含まれるため）。
    """
    from . import core as _core  # 遅延 import（core → measure の循環を避ける）

    Image = _core.Image
    if Image is None:  # pragma: no cover - Pillow は必須依存
        raise RuntimeError("Pillow is required for fixture metadata")
    # DecompressionBombError は Exception 直系。1 件の読めないファイルとして
    # 数え、fixture 全体の収集を落とさない。
    bomb = getattr(Image, "DecompressionBombError", None)
    caught: tuple[type[BaseException], ...] = (OSError, ValueError)
    if isinstance(bomb, type) and issubclass(bomb, BaseException):
        caught = caught + (bomb,)

    augmented = set(augmented or ())
    formats: dict[str, int] = {}
    pixels: list[int] = []
    with_alpha = 0
    exif_rotated = 0
    unreadable = 0
    augmented_count = 0
    originals_formats: dict[str, int] = {}
    originals_pixels: list[int] = []
    for raw in paths:
        path = Path(raw)
        is_augmented = path in augmented
        try:
            with Image.open(path) as opened:
                width, height = opened.size
                image_format = str(opened.format or "unknown").upper()
                mode = opened.mode
                orientation = None
                try:
                    exif = opened.getexif()
                    orientation = exif.get(274) if exif is not None else None
                except (AttributeError, OSError, ValueError):
                    orientation = None
            rotated = orientation in (5, 6, 7, 8)
        except caught:
            unreadable += 1
            if is_augmented:
                augmented_count += 1
            continue
        pixels.append(width * height)
        formats[image_format] = formats.get(image_format, 0) + 1
        if mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in opened.info):
            with_alpha += 1
        if rotated:
            exif_rotated += 1
        if is_augmented:
            augmented_count += 1
        else:
            originals_formats[image_format] = originals_formats.get(image_format, 0) + 1
            originals_pixels.append(width * height)
    total = len(list(paths))
    ratio = (augmented_count / total) if total else 0.0
    metadata = {
        "schema": S0_SCHEMA_VERSION,
        "count": total,
        "unreadable": unreadable,
        "formats": dict(sorted(formats.items())),
        "pixels_median": _percentile(pixels, 0.5),
        "pixels_p90": _percentile(pixels, 0.9),
        "pixels_max": max(pixels) if pixels else None,
        "alpha": with_alpha,
        "exif_rotated": exif_rotated,
        "augmented": augmented_count,
        "augmented_ratio": round(ratio, 4),
        "originals": {
            "count": max(0, total - augmented_count),
            "formats": dict(sorted(originals_formats.items())),
            "pixels_median": _percentile(originals_pixels, 0.5),
            "pixels_p90": _percentile(originals_pixels, 0.9),
            "pixels_max": max(originals_pixels) if originals_pixels else None,
        },
    }
    if augmented_count and ratio > AUGMENTATION_RATIO_MAX:
        metadata["unmeasured"] = True
        metadata["unmeasured_reason"] = "augmentation_ratio"
    return metadata


# --- チェックポイント（再開キーと条件指紋） ---------------------------------
CONDITION_SCHEMA_VERSION = 1
ENV_MATCH_RULE = "exact"
# 環境要約のうち許容差で比べるキー（負荷・熱の差を吸収するため）。
ENV_TOLERANCE = {
    "session_create_s": 0.25,  # 相対差
    "warmup_s": 0.25,
    "startup_s": 0.25,
}


def file_fingerprint(path: str | Path, *, chunk: int = 1 << 20) -> str:
    """ファイル指紋（サイズ＋先頭/末尾 1MiB の sha256）。"""
    p = Path(path)
    digest = hashlib.sha256()
    try:
        size = p.stat().st_size
    except OSError:
        return "unavailable"
    digest.update(str(size).encode("utf-8"))
    try:
        with p.open("rb") as handle:
            digest.update(handle.read(chunk))
            if size > chunk:
                handle.seek(max(0, size - chunk))
                digest.update(handle.read(chunk))
    except OSError:
        return "unavailable"
    return digest.hexdigest()[:32]


def content_fingerprint(value: Any) -> str:
    """値（dict 等）の内容指紋。ファイル配置に依らず内容差を検出する。"""
    import json as _json

    payload = _json.dumps(_stable(value), sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()[:32]


def model_fingerprint(model_path: str | Path) -> str:
    return file_fingerprint(model_path)


def fixture_fingerprint(paths: Any, *, root: str | Path | None = None) -> str:
    """fixture 指紋（識別名＋内容指紋）。

    名前の連結だけだと内容の差し替えや配置変更を検出できないため、各ファイルの
    内容指紋（サイズ＋先頭/末尾 1MiB の sha256）も混ぜる。``root`` を渡すと
    その配下の相対パスを識別名に使う（作業ディレクトリ差で変わらない）。
    """
    digest = hashlib.sha256()
    entries: list[tuple[str, str]] = []
    for raw in paths:
        path = Path(raw)
        name = path.name
        if root is not None:
            try:
                name = path.relative_to(Path(root)).as_posix()
            except ValueError:
                name = path.name
        entries.append((name, file_fingerprint(path)))
    for name, content in sorted(entries):
        digest.update(f"{name}\0{content}\n".encode())
    return digest.hexdigest()[:32]


def condition_fingerprint(
    *,
    batch: int,
    workers: int,
    provider: str,
    onnx_threads: int,
    warmup: int,
    iterations: int,
    thresholds: Any = None,
    max_tags: Any = None,
    model_config_fingerprint: str = "unavailable",
    tags_csv_fingerprint: str = "unavailable",
    effective_provider: str = "unavailable",
    budget_bytes: int | None = None,
    provisional_limits: Any = None,
    provider_options: Any = None,
) -> str:
    """条件指紋。ここに含まれない条件で分割再開すると値が混ざる。"""
    payload = {
        "schema": CONDITION_SCHEMA_VERSION,
        "batch": int(batch),
        "workers": int(workers),
        "provider": _normalize_provider(provider),
        "onnx_threads": int(onnx_threads),
        "warmup": int(warmup),
        "iterations": int(iterations),
        "thresholds": _stable(threshables(thresholds)),
        "max_tags": _stable(threshables(max_tags)),
        "model_config": model_config_fingerprint,
        "tags_csv": tags_csv_fingerprint,
        "effective_provider": str(effective_provider),
        "budget_bytes": budget_bytes,
        "provisional_limits": _stable(threshables(provisional_limits)),
        "provider_options": _stable(provider_options),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:32]


def threshables(mapping: Any) -> dict[str, Any]:
    """閾値/上限マップを JSON 化できる形へ（enum / int キーは文字列化）。"""
    if not mapping:
        return {}
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        name = getattr(key, "name", None)
        out[str(name if name is not None else key)] = value
    return dict(sorted(out.items()))


def _stable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _stable(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_stable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def resume_key(
    *,
    engine_version: str,
    commit: str,
    model_fingerprint: str,
    fixture_fingerprint: str,
    condition_schema: int = CONDITION_SCHEMA_VERSION,
    env_summary: dict[str, Any] | None = None,
    order: Any = None,
    grouping: Any = None,
) -> dict[str, Any]:
    """再開キー（エンジン版・コミット・指紋・条件スキーマ・環境要約・順序）。"""
    return {
        "schema": S0_SCHEMA_VERSION,
        "engine_version": engine_version,
        "commit": commit,
        "model_fingerprint": model_fingerprint,
        "fixture_fingerprint": fixture_fingerprint,
        "condition_schema": int(condition_schema),
        "env_summary": _stable(env_summary or {}),
        "order": _stable(list(order or ())),
        "grouping": _stable(grouping or {}),
    }


ENV_SUMMARY_KEYS = (
    "os", "machine", "python", "ram_mb", "logical_cpu", "physical_cpu",
    "numpy", "pillow", "onnxruntime", "providers",
)


def env_summary(environment: dict[str, Any]) -> dict[str, Any]:
    """再開キー用の環境要約（計測区間外の時間は許容差で比べる）。"""
    summary = {key: environment.get(key) for key in ENV_SUMMARY_KEYS}
    summary["session_create_s"] = environment.get("session_create_s")
    summary["warmup_s"] = environment.get("warmup_s")
    summary["startup_s"] = environment.get("startup_s")
    return _stable(summary)


def _relative_close(a: Any, b: Any, tolerance: float) -> bool:
    if a is None and b is None:
        return True
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return a == b
    if a == b:
        return True
    base = max(abs(float(a)), abs(float(b)), 1e-9)
    return abs(float(a) - float(b)) / base <= tolerance


def checkpoint_mismatches(stored: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """再開キー／条件指紋の不一致理由（空なら再開可）。"""
    reasons: list[str] = []
    for key in ("engine_version", "commit", "model_fingerprint", "fixture_fingerprint",
                "condition_schema", "order", "grouping"):
        if stored.get(key) != current.get(key):
            reasons.append(f"{key} differs")
    stored_env = stored.get("env_summary") or {}
    current_env = current.get("env_summary") or {}
    for key in sorted(str(name) for name in set(stored_env) | set(current_env)):
        lhs, rhs = stored_env.get(key), current_env.get(key)
        tolerance = ENV_TOLERANCE.get(key)
        if tolerance is not None and _relative_close(lhs, rhs, tolerance):
            continue
        if lhs != rhs:
            reasons.append(f"env.{key} differs")
    for key in ("condition", "condition_fingerprint"):
        if stored.get(key) != current.get(key):
            reasons.append(f"{key} differs")
    return reasons


def split_grouping_ok(grouping: Any, order: Any) -> tuple[bool, str]:
    """分割実行の grouping と順序統制が成立しているか。

    同一条件群（grouping）が分割を跨いで混ざる形、順序入れ替え統制を壊す
    混ぜ方を禁止する。
    """
    grouping = grouping or {}
    order = list(order or ())
    seen: dict[str, str] = {}
    for condition, group in grouping.items():
        if not isinstance(group, str) or not group:
            return False, f"grouping for {condition!r} is not a group id"
        other = seen.setdefault(group, condition)
        if other != condition and group == other:
            return False, f"group id reused across conditions: {group!r}"
    # 順序統制: order は条件の全集合と一致し、重複しない。
    if len(set(order)) != len(order):
        return False, "order contains duplicates"
    if set(order) != set(grouping):
        return False, "order and grouping cover different conditions"
    # 分割の境界が group を跨いでいないこと（分割は group 単位）。
    return True, "ok"


# --- provider 三値と混成検出 -----------------------------------------------
PROVIDER_CLASSES = ("cuda", "directml", "cpu")
PROVIDER_DISPLAY = {
    "CUDAExecutionProvider": "cuda",
    "TensorrtExecutionProvider": "cuda",
    "TensorRTExecutionProvider": "cuda",
    "DmlExecutionProvider": "directml",
    "CPUExecutionProvider": "cpu",
}
# 計測値のセル。DirectML は既存セル（cuda / gpu）へ書き戻さない。
PROVIDER_CELLS = ("cuda", "directml", "cpu")


def _normalize_provider(provider: Any) -> str | None:
    """provider 値を三値へ寄せる（未知・空は ``None``＝未計測。CPU へ寄せない）。"""
    text = str(provider or "").strip()
    if text in PROVIDER_CLASSES:
        return text
    return PROVIDER_DISPLAY.get(text)


def classify_provider_tristate(provider: Any) -> str | None:
    """provider 値（cuda/directml/cpu も EP 名も受ける）を三値へ寄せる。

    解釈できない値は ``None``（不明）を返す。CPU セルへ勝手に入れない。
    """
    return _normalize_provider(provider)


def node_assignment(providers_seen: list[str]) -> dict[str, Any]:
    """セッションの provider 列から「混成実行」を判定できる範囲で要約する。

    現行の ONNX Runtime では EP 別ノード数 API が使えない。``get_providers()`` は
    ノード割当てではなく EP の列で、CUDA / DirectML の候補列は設計上
    ``[GPU, CPU]`` になる（CPU はフォールバック先として並ぶだけ）。したがって
    「CPU が列にある」ことは混成の証拠にしない。混成とみなすのは:

    - 実効 provider（先頭）が CPU なのに GPU クラスも同居している（GPU が
      効いていないのに GPU セッションとして数えられかねない）、または
    - 異なる GPU クラスが同居している（CUDA と DirectML の同時列挙）。

    ノード単位の混成（グラフ分割で CPU へ落ちたノード）はこの API では取得
    できないため、計測区間外のプロファイリング等で別途確認する前提とする。
    """
    classes = [classify_provider_tristate(name) for name in providers_seen]
    known = [name for name in classes if name is not None]
    gpu = sorted({name for name in known if name in ("cuda", "directml")})
    effective = known[0] if known else None
    mixed = bool(gpu) and (effective == "cpu" or len(gpu) > 1)
    return {
        "providers": list(providers_seen),
        "classes": classes,
        "effective_class": effective,
        "has_cpu_fallback": "cpu" in known,
        "gpu_classes": gpu,
        "unknown_classes": [name for name, cls in zip(providers_seen, classes) if cls is None],
        "mixed": mixed,
    }


def detect_provider_mixing(expected: str, effective: str, assignment: dict[str, Any]) -> list[str]:
    """期待 provider と実効 provider の混入を検出する（空なら整合）。

    ``expected`` が ``auto`` など三値に落ちない値のときは「特定の provider を
    要求していない」とみなし、実効側の混成・不明だけを見る。
    """
    issues: list[str] = []
    exp = classify_provider_tristate(expected)
    eff = classify_provider_tristate(effective)
    if eff is None:
        issues.append(f"unknown effective provider: {effective!r}")
    if exp is not None:
        if exp != eff:
            issues.append(f"expected {exp} but effective is {eff}")
        for name in assignment.get("gpu_classes", ()):
            if name != exp:
                issues.append(f"unexpected gpu class in session: {name}")
    if assignment.get("mixed"):
        issues.append("mixed execution: a gpu class and cpu are both in effect")
    return issues


def provider_cell(provider: str, *, mixed: bool = False) -> str | None:
    """計測値の書き込み先セル。混成実行・不明 provider は ``None``（未計測）。"""
    if mixed:
        return None
    normalized = classify_provider_tristate(provider)
    return normalized if normalized in PROVIDER_CELLS else None


FROZEN_SELF_AGREEMENT = 0.95


def freeze_decision(*, cell: str | None, self_agreement: float | None,
                    legacy_ratio: float | None, legacy_threshold: float) -> dict[str, Any]:
    """共有セルへ書き込んでよいかの判定（現行の凍結規則を維持）。

    自己一致率が不安定閾値（既定 0.95）未満、または legacy 比が閾値未満なら
    「門を下げる」のではなく未計測にする。DirectML は既存セルへ書き戻さない。
    """
    if cell is None:
        return {"write": False, "unmeasured": True, "reason": "mixed or unknown provider"}
    if self_agreement is not None and self_agreement < FROZEN_SELF_AGREEMENT:
        return {"write": False, "unmeasured": True,
                "reason": f"self agreement {self_agreement:.3f} < {FROZEN_SELF_AGREEMENT}"}
    if legacy_ratio is not None and legacy_ratio < legacy_threshold:
        return {"write": False, "unmeasured": True,
                "reason": f"legacy ratio {legacy_ratio:.3f} < {legacy_threshold}"}
    return {"write": True, "unmeasured": False, "reason": "ok"}


# --- 時間予算（§4.5） -------------------------------------------------------
# 子プロセス起動・セッション生成・ウォームアップの初期係数（実測で置き換える）。
CHILD_STARTUP_S = 5.0
SESSION_CREATE_S = 3.0
WARMUP_PER_ITERATION_S = 0.2  # 1 枚あたりのウォームアップ係数
# 必須セル（支配段判定に最低限必要な条件集合）。落としたら未計測。
MANDATORY_CELLS = (
    ("cpu", 1, 1),
    ("cpu", 4, 1),
    ("cpu", 1, 8),
)


def estimate_fixed_seconds(
    *,
    fixture_count: int,
    per_image_s: float = 0.05,
    legacy_iterations: int = 1,
    score_compare_s: float = 0.0,
) -> float:
    """1 実行あたりの固定費（子プロセス起動・セッション生成・legacy 反復・比較）。

    条件数に依らない部分。条件ごとの評価は :func:`estimate_condition_seconds` を
    使い、合計を二重計上しない。
    """
    fixed = CHILD_STARTUP_S + SESSION_CREATE_S
    fixed += int(legacy_iterations) * int(fixture_count) * float(per_image_s)
    fixed += float(score_compare_s)
    return round(fixed, 3)


def estimate_condition_seconds(
    condition: Any, *,
    fixture_count: int,
    per_image_s: float = 0.05,
    iterations: int = 1,
) -> float:
    """1 条件ぶんの周辺費用（ウォームアップ＋反復）。固定費は含めない。"""
    images = int(fixture_count)
    workers = int(getattr(condition, "workers", 1) or 1)
    repetitions = int(getattr(condition, "iterations", iterations) or iterations)
    warmup = int(getattr(condition, "warmup", 0) or 0)
    parallel = max(1, workers)
    cost = (images / parallel) * float(per_image_s) * repetitions
    # ウォームアップも同じ前処理プールを通るので、同じ並列度で割る。
    cost += float(warmup) * (images / parallel) * float(per_image_s)
    return round(cost, 3)


def estimate_run_seconds(
    conditions: Any, *,
    fixture_count: int,
    per_image_s: float = 0.05,
    iterations: int = 1,
    legacy_iterations: int = 1,
    score_compare_s: float = 0.0,
) -> float:
    """1 実行の見積り（固定費＋条件ごとの周辺費用）。固定費は 1 回だけ数える。"""
    total = estimate_fixed_seconds(
        fixture_count=fixture_count, per_image_s=per_image_s,
        legacy_iterations=legacy_iterations, score_compare_s=score_compare_s)
    for condition in conditions:
        total += estimate_condition_seconds(
            condition, fixture_count=fixture_count, per_image_s=per_image_s,
            iterations=iterations)
    return round(total, 3)


@dataclass
class ConditionPlan:
    """条件計画（落とした条件は未計測として記録する）。"""
    scheduled: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    estimated_s: float = 0.0
    fixed_s: float = 0.0
    budget_s: float = 0.0
    within_budget: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "scheduled": [getattr(item, "key", str(item)) for item in self.scheduled],
            "dropped_unmeasured": [getattr(item, "key", str(item)) for item in self.dropped],
            "estimated_s": self.estimated_s,
            "fixed_s": self.fixed_s,
            "budget_s": self.budget_s,
            "within_budget": self.within_budget,
        }


def plan_conditions(conditions: Any, *, budget_s: float, mandatory: Any = MANDATORY_CELLS,
                    estimate: Callable[[Any], float] | None = None,
                    fixed_s: float = 0.0) -> ConditionPlan:
    """予算内に収まるよう条件を絞る（削減順序: 反復削減→条件除外）。

    ``estimate`` は **条件 1 件あたりの周辺費用**を返す関数（固定費を含めない）。
    固定費は ``fixed_s`` として 1 回だけ足す（条件数分の多重計上をしない）。
    必須セルの下限が予算を超える場合は ``within_budget=False`` とし、どの条件も
    黙って落とさない（落とした条件は未計測として明示する）。分割実行した
    総計は予算と比較しない（予算は 1 実行あたり。分割の合計は別記録）。
    """
    items = list(conditions)
    per_condition = estimate or (lambda item: 1.0)
    fixed_s = float(fixed_s)
    # 削減順序の 1 段目: 反復を 1 に落とす（条件そのものは落とさない）。
    # 判定には固定費も含める（含めないと「削減すれば収まる」条件が落ちる）。
    total_now = fixed_s + sum(float(per_condition(item)) for item in items)
    if total_now > budget_s:
        reduced = [reduce_iterations(item) for item in items]
        total_reduced = fixed_s + sum(float(per_condition(item)) for item in reduced)
        if total_reduced < total_now:
            items = reduced
    mandatory_keys = {tuple(m) for m in mandatory}
    mandatory_items = [c for c in items if _condition_key(c) in mandatory_keys]
    optional_items = [c for c in items if _condition_key(c) not in mandatory_keys]
    plan = ConditionPlan(budget_s=float(budget_s), fixed_s=round(fixed_s, 3))
    total = fixed_s
    for condition in mandatory_items:
        total += float(per_condition(condition))
        plan.scheduled.append(condition)
    plan.estimated_s = round(total, 3)
    if total > budget_s:
        # 必須セルだけで予算超過: 何も落とさず未計測として扱う。
        plan.within_budget = False
        for condition in optional_items:
            plan.dropped.append(condition)
        return plan
    for condition in optional_items:
        cost = float(per_condition(condition))
        if total + cost <= budget_s:
            total += cost
            plan.scheduled.append(condition)
        else:
            plan.dropped.append(condition)
    plan.estimated_s = round(total, 3)
    plan.within_budget = True
    return plan


def reduce_iterations(condition: Any) -> Any:
    """反復回数だけを 1 に落とした条件を返す（条件の同一性は key で保つ）。"""
    try:
        current = int(getattr(condition, "iterations", 1) or 1)
    except (TypeError, ValueError):
        return condition
    if current <= 1:
        return condition
    try:
        from dataclasses import replace

        return replace(condition, iterations=1)
    except (TypeError, ValueError):  # pragma: no cover - dataclass でない条件
        return SimpleNamespace(**{**vars(condition), "iterations": 1})


def _condition_key(condition: Any) -> tuple:
    if isinstance(condition, (tuple, list)):
        return tuple(condition)
    return (
        classify_provider_tristate(getattr(condition, "provider", "cpu")),
        int(getattr(condition, "workers", 1) or 1),
        int(getattr(condition, "batch", 1) or 1),
    )


# --- legacy 比較データ契約（§4.1） ------------------------------------------
LEGACY_SCHEMA_VERSION = 1
LEGACY_REQUIRED_ITEMS = (
    "schema",            # legacy 結果 JSON のスキーマ版
    "engine_version",    # 生成時のエンジン版
    "commit",            # 生成時のコミット
    "settings_fingerprint",  # アプリ設定の指紋
    "fixture_fingerprint",   # fixture の指紋
    "provider",          # cuda / directml / cpu
    "results",           # ファイル単位の結果（タグ集合・スコア）
    "generated_by",      # 生成責任（GUI 側）
)


def validate_legacy_payload(payload: Any) -> list[str]:
    """legacy 結果 JSON の必須項目を検証し、不足・版ずれを返す。"""
    problems: list[str] = []
    if not isinstance(payload, dict):
        return ["legacy payload is not an object"]
    for key in LEGACY_REQUIRED_ITEMS:
        if key not in payload:
            problems.append(f"missing {key}")
    if payload.get("schema") != LEGACY_SCHEMA_VERSION:
        problems.append(f"schema {_safe_repr(payload.get('schema'))} != {LEGACY_SCHEMA_VERSION}")
    provider = payload.get("provider")
    if classify_provider_tristate(provider) is None:
        # null・不明値は provider 不明＝未計測。比較の土台にしない。
        problems.append(f"provider {_safe_repr(provider)} is not cuda/directml/cpu")
    elif provider != classify_provider_tristate(provider):
        problems.append(f"provider {_safe_repr(provider)} is not the schema value cuda/directml/cpu")
    if "results" in payload and not isinstance(payload.get("results"), (dict, list)):
        problems.append("results must be an object or list")
    return problems


def effective_agreement_gate(self_agreement: float | None, *,
                             cap: float = 0.99, unstable_threshold: float = FROZEN_SELF_AGREEMENT
                             ) -> dict[str, Any]:
    """一致率門の実効値。

    自己一致率が不安定閾値未満なら「門を下げる」のではなく未計測。
    それ以外は ``min(cap, self_agreement)``。
    """
    if self_agreement is None:
        return {"gate": None, "unmeasured": True, "reason": "self agreement unavailable"}
    if self_agreement < unstable_threshold:
        return {"gate": None, "unmeasured": True,
                "reason": f"self agreement {self_agreement:.3f} < {unstable_threshold}"}
    return {"gate": min(cap, self_agreement), "unmeasured": False, "reason": "ok"}


def _scores_equal(left: Any, right: Any, *, tolerance: float = 1e-6,
                  require_present: bool = False) -> bool:
    """丸めたスコアの一致（両方にあるタグだけを比べる）。

    ``require_present`` が True のとき、両側ともスコアが空なら「一致」ではなく
    「検証不能」として False を返す（legacy 比較では欠落を一致にしない）。
    """
    if require_present and (left is None or right is None):
        # 片側に scores 自体が無い＝比較不能（空 dict は「タグ無し」の正当な結果）。
        return False
    left = left if isinstance(left, dict) else {}
    right = right if isinstance(right, dict) else {}
    for tag, value in left.items():
        other = right.get(tag)
        if other is None:
            return False
        try:
            if abs(float(value) - float(other)) > tolerance:
                return False
        except (TypeError, ValueError):
            if value != other:
                return False
    for tag in right:
        if tag not in left:
            return False
    return True


def compare_legacy(legacy: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """legacy 結果と現行結果の比較（ファイル単位の一致率＋差分の内訳）。

    一致の定義: タグ集合が同じ **かつ** 丸めたスコアが同じ（順序は問わない）。
    スコアだけ違う場合も ``score_diff`` として数える。対象ファイルが 0 件なら
    ``agreement`` は ``None``（未計測）で、1.0 とみなさない。
    """
    legacy_results = legacy.get("results") or {}
    current_results = current.get("results") or {}
    if isinstance(legacy_results, list):
        legacy_results = {item.get("path"): item for item in legacy_results if isinstance(item, dict)}
    if isinstance(current_results, list):
        current_results = {item.get("path"): item for item in current_results if isinstance(item, dict)}
    paths = sorted(str(path) for path in set(legacy_results) | set(current_results) if path)
    same = 0
    tag_set_diff = 0
    score_diff = 0
    threshold_cross = 0
    status_diff = 0
    for path in paths:
        left = legacy_results.get(path) or {}
        right = current_results.get(path) or {}
        left_tags = set(left.get("tags") or ())
        right_tags = set(right.get("tags") or ())
        left_status = left.get("status")
        right_status = right.get("status")
        status_matches = bool(left_status) == bool(right_status) and left_status == right_status
        if not status_matches:
            status_diff += 1
        if left_tags == right_tags:
            if status_matches and _scores_equal(left.get("scores"), right.get("scores"),
                                              require_present=True):
                same += 1
            else:
                score_diff += 1
        else:
            tag_set_diff += 1
            left_scores = left.get("scores") or {}
            right_scores = right.get("scores") or {}
            for tag in left_tags ^ right_tags:
                if tag in left_scores and tag in right_scores:
                    score_diff += 1
                else:
                    threshold_cross += 1
    agreement = (same / len(paths)) if paths else None
    return {
        "files": len(paths),
        "agreement": None if agreement is None else round(agreement, 6),
        "tag_set_diff": tag_set_diff,
        "score_diff": score_diff,
        "threshold_cross": threshold_cross,
        "status_diff": status_diff,
    }


# 版所有: ORT だけでなく NumPy / Pillow も版を揃える。不一致は「門を落とす」の
# ではなく「未計測」にする（判定を弱めない）。
VERSION_PINNED_KEYS = ("numpy", "pillow", "onnxruntime")


def version_mismatch_policy() -> dict[str, Any]:
    """版の許容範囲と不一致時の扱い（固定）。"""
    return {"rule": "exact", "on_mismatch": "unmeasured", "keys": list(VERSION_PINNED_KEYS)}


def version_compatibility(legacy_env: Any, current_env: Any) -> list[str]:
    """legacy と現行の版（NumPy / Pillow / ORT）の不一致理由。空なら整合。"""
    problems: list[str] = []
    left = legacy_env if isinstance(legacy_env, dict) else {}
    right = current_env if isinstance(current_env, dict) else {}
    # キーごとに照合する。片側でも欠けていれば「その版は確かめられない」ので
    # 通さない（版所有のゲートを fail-open にしない）。
    for key in VERSION_PINNED_KEYS:
        before, after = left.get(key), right.get(key)
        if before and after:
            if before != after:
                problems.append(f"{key} differs: {before} != {after}")
        elif before:
            problems.append(f"{key} cannot be verified (missing in the current payload)")
        elif after:
            problems.append(f"{key} cannot be verified (missing in the legacy payload)")
        else:
            problems.append(f"{key} cannot be verified (missing on both sides)")
    return problems


def warmup_symmetry(*, legacy_warmup: int, pipeline_warmup: int,
                    legacy_order: Any, pipeline_order: Any) -> list[str]:
    """legacy と pipeline のウォームアップ量・実行順の非対称を検出する。"""
    problems: list[str] = []
    if int(legacy_warmup) != int(pipeline_warmup):
        problems.append(f"warmup differs: legacy={legacy_warmup} pipeline={pipeline_warmup}")
    if list(legacy_order or ()) != list(pipeline_order or ()):
        problems.append("execution order differs between legacy and pipeline")
    return problems


# --- 計測区間の二重判定・閾値・代表値 -------------------------------------
MEASUREMENT_REQUIRED_KEYS = (
    "wall_s",
    "state_s",
    "exclusive_ratio",
    "second_indicator",
    "preprocess_worker_s",
    "preprocess_total_s",
    "workers",
    "stage_breakdown",
    "condition_fingerprint",
    "fixture_fingerprint",
    "environment_summary",
    "batch_distribution",
    "batch_hist",
    "queue_depth_max",
    "head_blocked_s",
    "failed_attempts",
    "representative_definition",
    "threshold_checks",
    "interval_closed",
    "other_ratio_check_applies",
    "unmeasured",
    "unmeasured_reason",
)

RESULT_REQUIRED_KEYS = (
    "schema",
    "generated_by",
    "model_id",
    "condition_model",
    "fixed_batch_dim",
    "requested_condition",
    "applied_condition",
    "condition_clamped",
    "applied_condition_model",
    "condition_fingerprint",
    "fixture_fingerprint",
    "environment_summary",
    "representative_definition",
    "representative",
    "measurement",
    "fixture",
    "environment",
    "effective",
    "run",
    "resume_key",
)


def failed_attempts_from_stats(stats: dict[str, Any] | None) -> dict[str, Any]:
    """失敗試行の帰属（試行回数・失敗回数・段別内訳）。"""
    source = stats if isinstance(stats, dict) else {}
    by_stage_raw = source.get("infer_failed_by_stage")
    by_stage: dict[str, int] = {}
    if isinstance(by_stage_raw, dict):
        for key, value in by_stage_raw.items():
            try:
                by_stage[str(key)] = int(value)
            except (TypeError, ValueError):
                continue
    return {
        "infer_calls": int(source.get("infer_calls", 0) or 0),
        "infer_failed_calls": int(source.get("infer_failed_calls", 0) or 0),
        "inference_errors": int(source.get("inference_errors", 0) or 0),
        "failed_items": int(source.get("failed_items", 0) or 0),
        "by_stage": by_stage,
    }


def evaluate_stage_thresholds(measurement: dict[str, Any]) -> dict[str, Any]:
    """排他比と第二指標から支配段の閾値照合を返す（未計測なら判定しない）。"""
    ratios = measurement.get("exclusive_ratio") if isinstance(measurement, dict) else None
    ratios = ratios if isinstance(ratios, dict) else {}
    inference_num = _number_value(ratios.get("inference"))
    postprocess_num = _number_value(ratios.get("postprocess"))
    second_num = _number_value(
        measurement.get("second_indicator") if isinstance(measurement, dict) else None)
    pre_plus_post: float | None = None
    if second_num is not None and postprocess_num is not None:
        pre_plus_post = round(second_num + postprocess_num, 6)
    unmeasured = bool(measurement.get("unmeasured")) if isinstance(measurement, dict) else True
    judged = bool(not unmeasured and second_num is not None and inference_num is not None)
    reason = measurement.get("unmeasured_reason") if isinstance(measurement, dict) else "missing"

    def _check(value: float | None, threshold: float, operator: str) -> dict[str, Any]:
        passed: bool | None = None
        if judged and value is not None:
            passed = (value >= threshold) if operator == ">=" else (value <= threshold)
        return {
            "value": (round(value, 6) if value is not None else None),
            "threshold": threshold,
            "operator": operator,
            "pass": passed,
        }

    checks = {
        "inference_min_70": {
            "metric": "exclusive_ratio.inference",
            **_check(inference_num, STAGE_THRESHOLDS["inference_min"], ">="),
        },
        "preprocess_plus_postprocess_max_15": {
            "metric": "second_indicator + exclusive_ratio.postprocess",
            **_check(pre_plus_post, STAGE_THRESHOLDS["preprocess_plus_postprocess_max"], "<="),
        },
        "preprocess_alone_max_25_s1_before": {
            "metric": "second_indicator",
            **_check(second_num, STAGE_THRESHOLDS["preprocess_alone_max_s1_before"], "<="),
        },
        "preprocess_alone_max_20_s1_after": {
            "metric": "second_indicator",
            **_check(second_num, STAGE_THRESHOLDS["preprocess_alone_max_s1_after"], "<="),
        },
    }
    return {
        "judged": judged,
        "unmeasured_reason": (reason if unmeasured else None),
        "checks": checks,
    }


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _number_value(value: Any) -> float | None:
    return _safe_float(value)


def complete_measurement(
    measurement: dict[str, Any] | None,
    *,
    stage_stats: dict[str, Any] | None = None,
    workers: int | None = None,
    preprocess_worker_s: float | None = None,
    queue_depth_max: int = 0,
    head_blocked_s: float | None = None,
    failed_attempts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """区間会計に段内訳・第二指標・分布・失敗帰属・閾値照合を足す。"""
    base = dict(measurement or {})
    stages = stage_stats if isinstance(stage_stats, dict) else {}
    wall = float(base.get("wall_s", 0.0) or 0.0)
    raw_state_s = base.get("state_s")
    state_s: dict[str, Any] = raw_state_s if isinstance(raw_state_s, dict) else {}
    raw_ratios = base.get("exclusive_ratio")
    ratios: dict[str, Any] = raw_ratios if isinstance(raw_ratios, dict) else {}
    pre_worker = float(
        preprocess_worker_s if preprocess_worker_s is not None
        else stages.get("preprocess_worker_s", 0.0) or 0.0
    )
    stage_seconds: dict[str, float] = {}
    for name in STAGE_NAMES:
        key = f"{name}_s"
        value = stages.get(key, 0.0)
        stage_seconds[key] = round(float(value), 6) if _is_number(value) else 0.0
    # 前処理の第二指標は decode を含む（decode + resize/normalize）。
    preprocess_total = round(stage_seconds.get("decode_s", 0.0) + pre_worker, 6)
    worker_count = int(workers if workers is not None else stages.get("effective_workers", 0) or 0)
    second_indicator: float | None = None
    if wall > 0 and worker_count > 0:
        second_indicator = round((preprocess_total / worker_count) / wall, 6)
    stage_ratios = {
        key: (round(value / wall, 6) if wall > 0 else 0.0)
        for key, value in stage_seconds.items()
    }
    stage_counts: dict[str, int] = {}
    for name in STAGE_NAMES:
        count_value = stages.get(f"{name}_n", 0)
        stage_counts[f"{name}_n"] = (
            int(count_value) if _is_number(count_value) and int(count_value) >= 0 else 0)
    pre_worker_rounded = round(pre_worker, 6)
    preprocess_total_rounded = round(preprocess_total, 6)
    inference_rounded = round(float(stages.get("inference_s", 0.0) or 0.0), 6)
    postprocess_rounded = round(float(stages.get("postprocess_s", 0.0) or 0.0), 6)
    stage_breakdown = {
        **stage_seconds,
        "counts": stage_counts,
        "preprocess_worker_s": pre_worker_rounded,
        "preprocess_total_s": preprocess_total_rounded,
        "inference_s": inference_rounded,
        "postprocess_s": postprocess_rounded,
        "ratio_to_wall": {
            **stage_ratios,
            "preprocess_worker_s": (round(pre_worker_rounded / wall, 6) if wall > 0 else 0.0),
            "preprocess_total_s": (round(preprocess_total_rounded / wall, 6) if wall > 0 else 0.0),
            "inference_s": (round(inference_rounded / wall, 6) if wall > 0 else 0.0),
            "postprocess_s": (round(postprocess_rounded / wall, 6) if wall > 0 else 0.0),
        },
    }
    batch_raw = stages.get("batch_hist")
    if isinstance(batch_raw, dict):
        batch_distribution = {
            bucket: {str(k): int(v) for k, v in (batch_raw.get(bucket) or {}).items()}
            for bucket in BATCH_HIST_BUCKETS
        }
    else:
        batch_distribution = empty_hist(BATCH_HIST_BUCKETS)
    failed = failed_attempts if isinstance(failed_attempts, dict) else failed_attempts_from_stats(stages)
    result = {
        **base,
        "state_s": {state: float(state_s.get(state, 0.0) or 0.0) for state in COORDINATOR_STATES},
        "exclusive_ratio": {state: float(ratios.get(state, 0.0) or 0.0) for state in COORDINATOR_STATES},
        "second_indicator": second_indicator,
        "second_metric": second_indicator,
        "preprocess_worker_s": round(pre_worker, 6),
        "preprocess_total_s": round(preprocess_total, 6),
        "workers": worker_count,
        "stage_breakdown": stage_breakdown,
        "batch_distribution": batch_distribution,
        "batch_hist": batch_distribution,
        "queue_depth_max": int(queue_depth_max),
        "queue_depth": int(queue_depth_max),
        "head_blocked_s": round(
            float(head_blocked_s if head_blocked_s is not None
                  else stages.get("head_blocked_s", 0.0) or 0.0), 6),
        "failed_attempts": failed,
        "outside_interval": {},
    }
    if "other_ratio_check_applies" not in result:
        result["other_ratio_check_applies"] = bool(round(wall, 6) >= MIN_TOTAL_FOR_RATIO)
    result["threshold_checks"] = evaluate_stage_thresholds(result)
    if result.get("unmeasured") is None:
        result["unmeasured"] = False
    if "unmeasured_reason" not in result:
        result["unmeasured_reason"] = None
    return result


def attach_measurement_context(
    measurement: dict[str, Any],
    *,
    condition_fingerprint: str,
    fixture_fingerprint: str,
    environment_summary: dict[str, Any],
    representative_definition: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """結果 JSON 用に指紋・環境要約・代表値定義を計測ブロックへ付ける。"""
    out = dict(measurement or {})
    out["condition_fingerprint"] = str(condition_fingerprint)
    out["fixture_fingerprint"] = str(fixture_fingerprint)
    out["environment_summary"] = dict(environment_summary or {})
    out["representative_definition"] = dict(
        representative_definition or REPRESENTATIVE_DEFINITION)
    outside = out.get("outside_interval")
    outside = dict(outside) if isinstance(outside, dict) else {}
    for key in ("session_create_s", "warmup_s", "startup_s"):
        if key in out["environment_summary"]:
            outside.setdefault(key, out["environment_summary"].get(key))
    out["outside_interval"] = outside
    out["unmeasured"] = bool(out.get("unmeasured", False))
    out.setdefault("unmeasured_reason", None)
    out.setdefault("threshold_checks", evaluate_stage_thresholds(out))
    return out


def representative_index(walls: list[float]) -> int:
    """代表反復の添字（1回=その回、2回=大きい方、3回以上=中央値に最も近い回）。"""
    values = [float(v) for v in walls]
    if not values:
        raise ValueError("no iterations")
    if len(values) == 1:
        return 0
    if len(values) == 2:
        return 0 if values[0] >= values[1] else 1
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        median = ordered[middle]
    else:
        median = (ordered[middle - 1] + ordered[middle]) / 2.0
    return min(range(len(values)), key=lambda index: (abs(values[index] - median), index))


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def sweep_shape_limits(*, fixture_count: int, batch: int) -> tuple[int, int]:
    """掃引縮小規則: batch <= 枚数、worker上限 <= floor(枚数 / batch)。"""
    count = _positive_int(fixture_count, "fixture_count")
    requested = _positive_int(batch, "batch")
    batch_value = min(requested, count)
    worker_limit = max(1, count // batch_value)
    return batch_value, worker_limit


def clamp_sweep_values(*, fixture_count: int, batch: int, workers: int) -> tuple[int, int]:
    """要求 batch/workers を枚数に基づく掃引上限へ収める。"""
    requested_workers = _positive_int(workers, "workers")
    batch_value, worker_limit = sweep_shape_limits(fixture_count=fixture_count, batch=batch)
    worker_value = min(requested_workers, worker_limit)
    return batch_value, worker_value


def _safe_float(value: Any) -> float | None:
    if not _is_number(value):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _finite_number(value: Any) -> bool:
    return _safe_float(value) is not None


def _finite_int(value: Any) -> bool:
    return (isinstance(value, int) and not isinstance(value, bool)
            and _safe_float(value) is not None)


def _safe_int_text(value: int) -> str | None:
    try:
        return str(value)
    except (ValueError, OverflowError):
        return None


def _safe_repr(value: Any, limit: int = 120) -> str:
    if isinstance(value, str):
        if len(value) > limit:
            return f"'<str len={len(value)}>'"
        return repr(value)
    if value is None or isinstance(value, bool):
        return repr(value)
    if isinstance(value, (int, float)):
        text = _safe_int_text(value) if isinstance(value, int) else str(value)
        if text is None:
            return f"<{type(value).__name__}>"
        if len(text) > limit:
            return f"<{type(value).__name__} len={len(text)}>"
        return text
    if isinstance(value, (list, tuple, dict, set, frozenset)):
        return f"<{type(value).__name__} len={len(value)}>"
    return f"<{type(value).__name__}>"


def _iter_nonfinite(value: Any, path: str = "payload", depth: int = 0):
    if isinstance(value, float):
        if not math.isfinite(value):
            yield path
        return
    if depth > 24:
        return
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _iter_nonfinite(item, f"{path}.{_safe_repr(key)}", depth + 1)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _iter_nonfinite(item, f"{path}[{index}]", depth + 1)


def _compare_check_value(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is None and right is None
    if _finite_number(left) and _finite_number(right):
        return abs(float(left) - float(right)) <= 1e-6
    return left == right


def _parse_condition_model(model: Any, label: str, problems: list[str]) -> tuple[str, int, int] | None:
    if not isinstance(model, str) or not model:
        problems.append(f"{label} must be a non-empty string")
        return None
    match = re.match(r"^(?P<provider>.+)-b(?P<batch>\d+)-w(?P<workers>\d+)$", model)
    if match is None:
        problems.append(f"{label} must be <provider>-b<batch>-w<workers>")
        return None
    try:
        batch = int(match.group("batch"))
        workers = int(match.group("workers"))
    except (ValueError, OverflowError):
        problems.append(f"{label} contains an out-of-range integer")
        return None
    return match.group("provider"), batch, workers


def _validate_condition_records(payload: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    requested = payload.get("requested_condition")
    applied = payload.get("applied_condition")
    blocks_ok = True
    for name, block in (("requested_condition", requested), ("applied_condition", applied)):
        if not isinstance(block, dict):
            problems.append(f"{name} must be an object")
            blocks_ok = False
            continue
        for field_name in ("batch", "workers"):
            value = block.get(field_name)
            if (isinstance(value, bool) or not isinstance(value, int)
                    or not _finite_int(value) or value <= 0):
                problems.append(f"{name}.{field_name} must be a positive integer")
                blocks_ok = False
    clamped = payload.get("condition_clamped")
    if not isinstance(clamped, bool):
        problems.append("condition_clamped must be a boolean")
        clamped = None
    model_parsed = _parse_condition_model(
        payload.get("condition_model"), "condition_model", problems)
    applied_model_parsed = _parse_condition_model(
        payload.get("applied_condition_model"), "applied_condition_model", problems)
    if model_parsed is not None and blocks_ok:
        assert isinstance(requested, dict)
        _, model_batch, model_workers = model_parsed
        if model_batch != requested["batch"] or model_workers != requested["workers"]:
            problems.append("condition_model does not match requested_condition")
    if applied_model_parsed is not None and blocks_ok:
        assert isinstance(applied, dict)
        _, applied_batch, applied_workers = applied_model_parsed
        if applied_batch != applied["batch"] or applied_workers != applied["workers"]:
            problems.append("applied_condition_model does not match applied_condition")
    if blocks_ok:
        assert isinstance(requested, dict) and isinstance(applied, dict)
        expected_clamped = (requested["batch"] != applied["batch"]
                            or requested["workers"] != applied["workers"])
        if clamped is not None and clamped != expected_clamped:
            problems.append("condition_clamped does not match requested/applied conditions")
    contract = (payload.get("run") or {}).get("contract") if isinstance(payload.get("run"), dict) else None
    if isinstance(contract, dict):
        cond = contract.get("condition")
        if not isinstance(cond, dict):
            problems.append("run.contract.condition is required")
        else:
            req_b = cond.get("requested_batch")
            req_w = cond.get("requested_workers")
            app_b = cond.get("batch")
            app_w = cond.get("workers")
            cond_clamped = cond.get("clamped")
            cond_provider = cond.get("provider")
            if not isinstance(cond_provider, str) or not cond_provider:
                problems.append("run.contract.condition.provider must be a non-empty string")
                cond_provider = None
            for field_name, value in (("requested_batch", req_b),
                                      ("requested_workers", req_w),
                                      ("batch", app_b), ("workers", app_w)):
                if (isinstance(value, bool) or not isinstance(value, int)
                        or not _finite_int(value) or value <= 0):
                    problems.append(
                        f"run.contract.condition.{field_name} must be a positive integer")
            if not isinstance(cond_clamped, bool):
                problems.append("run.contract.condition.clamped must be a boolean")
            if blocks_ok:
                assert isinstance(requested, dict) and isinstance(applied, dict)
                if req_b != requested["batch"] or req_w != requested["workers"]:
                    problems.append("run.contract.condition requested values differ")
                if app_b != applied["batch"] or app_w != applied["workers"]:
                    problems.append("run.contract.condition applied values differ")
                if isinstance(cond_clamped, bool) and clamped is not None and cond_clamped != clamped:
                    problems.append("run.contract.condition.clamped differs")
            if cond_provider is not None:
                for parsed, label in ((model_parsed, "condition_model"),
                                      (applied_model_parsed, "applied_condition_model")):
                    if parsed is not None and parsed[0] != cond_provider:
                        problems.append(
                            f"{label} provider differs from run.contract.condition.provider")
    if (model_parsed is not None and applied_model_parsed is not None
            and model_parsed[0] != applied_model_parsed[0]):
        problems.append("applied_condition_model provider differs from condition_model")
    return problems


def validate_result_payload(payload: Any) -> list[str]:
    """結果 JSON の必須キー・形状・数値・区間整合・閾値整合を検証する。"""
    problems: list[str] = []
    if not isinstance(payload, dict):
        return ["payload is not an object"]
    nonfinite = list(_iter_nonfinite(payload))
    if nonfinite:
        problems.append("non-finite number at " + ", ".join(nonfinite[:5]))
    for key in RESULT_REQUIRED_KEYS:
        if key not in payload:
            problems.append(f"missing top-level key: {key}")
    if payload.get("schema") != S0_SCHEMA_VERSION:
        problems.append(f"schema {_safe_repr(payload.get('schema'))} != {S0_SCHEMA_VERSION}")
    for key in ("condition_fingerprint", "fixture_fingerprint"):
        value = payload.get(key)
        if not isinstance(value, str) or not value:
            problems.append(f"{key} must be a non-empty string")
    top_condition_fp = payload.get("condition_fingerprint")
    top_fixture_fp = payload.get("fixture_fingerprint")
    top_fixed_batch_dim: int | None = None
    if "fixed_batch_dim" in payload:
        fixed_raw = payload.get("fixed_batch_dim")
        if fixed_raw is not None:
            if (isinstance(fixed_raw, bool) or not isinstance(fixed_raw, int)
                    or not _finite_int(fixed_raw) or fixed_raw <= 0):
                problems.append("fixed_batch_dim must be a positive integer or null")
            else:
                top_fixed_batch_dim = fixed_raw
    if not isinstance(payload.get("environment_summary"), dict):
        problems.append("environment_summary must be an object")
    rep_def = payload.get("representative_definition")
    if not isinstance(rep_def, dict):
        problems.append("representative_definition must be an object")
    elif rep_def != REPRESENTATIVE_DEFINITION:
        problems.append("representative_definition differs from canonical definition")
    problems.extend(_validate_condition_records(payload))
    applied_block = payload.get("applied_condition")
    applied_workers = (applied_block.get("workers")
                       if isinstance(applied_block, dict) else None)
    if (isinstance(applied_workers, bool) or not isinstance(applied_workers, int)
            or not _finite_int(applied_workers) or applied_workers <= 0):
        applied_workers = None
    applied_batch = (applied_block.get("batch")
                     if isinstance(applied_block, dict) else None)
    if (isinstance(applied_batch, bool) or not isinstance(applied_batch, int)
            or not _finite_int(applied_batch) or applied_batch <= 0):
        applied_batch = None
    fixture_meta = payload.get("fixture")
    fixture_count: int | None = None
    if not isinstance(fixture_meta, dict):
        problems.append("fixture must be an object")
    else:
        fixture_count_raw = fixture_meta.get("count")
        if (isinstance(fixture_count_raw, bool)
                or not isinstance(fixture_count_raw, int)
                or not _finite_int(fixture_count_raw) or fixture_count_raw < 0):
            problems.append("fixture.count must be a non-negative integer")
        else:
            fixture_count = fixture_count_raw
    effective_block = payload.get("effective")
    top_effective_workers: int | None = None
    top_effective_batch: int | None = None
    if not isinstance(effective_block, dict):
        problems.append("effective must be an object")
    else:
        top_effective_raw = effective_block.get("workers")
        if (isinstance(top_effective_raw, bool) or not isinstance(top_effective_raw, int)
                or not _finite_int(top_effective_raw) or top_effective_raw <= 0):
            problems.append("effective.workers must be a positive integer")
        else:
            top_effective_workers = top_effective_raw
            if (applied_workers is not None
                    and top_effective_workers > min(applied_workers, MAX_EFFECTIVE_WORKERS)):
                problems.append(
                    "effective.workers exceeds min(applied_condition.workers, "
                    f"{MAX_EFFECTIVE_WORKERS})")
        top_effective_batch_raw = effective_block.get("batch")
        if (isinstance(top_effective_batch_raw, bool)
                or not isinstance(top_effective_batch_raw, int)
                or not _finite_int(top_effective_batch_raw)
                or top_effective_batch_raw <= 0):
            problems.append("effective.batch must be a positive integer")
        else:
            top_effective_batch = top_effective_batch_raw
            if top_fixed_batch_dim is not None:
                if top_effective_batch != top_fixed_batch_dim:
                    problems.append(
                        "effective.batch must equal fixed_batch_dim when fixed_batch_dim is set")
            elif (applied_batch is not None
                    and top_effective_batch > min(applied_batch, MAX_EFFECTIVE_BATCH)):
                problems.append(
                    "effective.batch exceeds min(applied_condition.batch, "
                    f"{MAX_EFFECTIVE_BATCH})")
        eff_provider = effective_block.get("provider")
        if not isinstance(eff_provider, str) or not eff_provider:
            problems.append("effective.provider must be a non-empty string")
            eff_provider_class: str | None = None
        else:
            eff_provider_class = classify_provider_tristate(eff_provider)
        if "cell" not in effective_block:
            problems.append("effective.cell is required")
        eff_cell = effective_block.get("cell")
        if eff_cell is not None and eff_cell not in ("cpu", "cuda", "directml"):
            problems.append("effective.cell must be cpu/cuda/directml or null")
        provider_state = payload.get("provider_state")
        if "provider_state" in payload:
            if provider_state not in ("known", "mixed", "unknown"):
                problems.append("provider_state must be known/mixed/unknown")
        else:
            if eff_provider_class is None:
                provider_state = "unknown"
            elif eff_cell is None:
                provider_state = "mixed"
            else:
                provider_state = "known"
        if provider_state == "known":
            if eff_provider_class is None:
                problems.append("provider_state known requires a known effective.provider")
            if eff_cell is None:
                problems.append("effective.cell must be non-null for a known provider")
            elif eff_provider_class is not None and eff_cell != eff_provider_class:
                problems.append("effective.cell does not match effective.provider")
        elif provider_state == "mixed":
            if eff_provider_class is None:
                problems.append("provider_state mixed requires a known effective.provider")
            if eff_cell is not None:
                problems.append("provider_state mixed requires null effective.cell")
        elif provider_state == "unknown":
            if eff_provider_class is not None:
                problems.append("provider_state unknown requires an unknown effective.provider")
            if eff_cell is not None:
                problems.append("provider_state unknown requires null effective.cell")

    measurement = payload.get("measurement")
    problems.extend(_validate_measurement(
        measurement, prefix="measurement", fixture_count=fixture_count,
        effective_batch=top_effective_batch))
    if isinstance(measurement, dict):
        if measurement.get("condition_fingerprint") != top_condition_fp:
            problems.append("measurement.condition_fingerprint differs from top-level")
        if measurement.get("fixture_fingerprint") != top_fixture_fp:
            problems.append("measurement.fixture_fingerprint differs from top-level")
        if (top_effective_workers is not None
                and measurement.get("workers") != top_effective_workers):
            problems.append("measurement.workers does not match effective.workers")

    run = payload.get("run")
    if not isinstance(run, dict):
        problems.append("run must be an object")
        contract = None
    else:
        contract = run.get("contract")
        if not isinstance(contract, dict):
            problems.append("run.contract must be an object")
            contract = None
        if "fixed_batch_dim" not in run:
            if top_fixed_batch_dim is not None:
                problems.append("run.fixed_batch_dim is required")
        else:
            run_fixed_raw = run.get("fixed_batch_dim")
            if run_fixed_raw is None:
                if top_fixed_batch_dim is not None:
                    problems.append("run.fixed_batch_dim differs from top-level")
            elif (isinstance(run_fixed_raw, bool) or not isinstance(run_fixed_raw, int)
                  or not _finite_int(run_fixed_raw) or run_fixed_raw <= 0):
                problems.append("run.fixed_batch_dim must be a positive integer or null")
            elif run_fixed_raw != top_fixed_batch_dim:
                problems.append("run.fixed_batch_dim differs from top-level")
    iterations: list[Any] = []
    if isinstance(effective_block, dict):
        eff_provider = effective_block.get("provider")
        eff_cell = effective_block.get("cell")
        if isinstance(run, dict):
            run_eff_provider = run.get("effective_provider")
            if not isinstance(run_eff_provider, str) or not run_eff_provider:
                problems.append("run.effective_provider is required")
            elif (isinstance(eff_provider, str) and eff_provider
                    and eff_provider != run_eff_provider):
                problems.append("effective.provider does not match run.effective_provider")
        environment = payload.get("environment")
        if not isinstance(environment, dict):
            problems.append("environment must be an object")
        else:
            env_provider = environment.get("effective_provider")
            if not isinstance(env_provider, str) or not env_provider:
                problems.append("environment.effective_provider is required")
            elif (isinstance(eff_provider, str) and eff_provider
                    and eff_provider != env_provider):
                problems.append("effective.provider does not match environment.effective_provider")
        if isinstance(run, dict):
            if "provider_state" in run:
                if run.get("provider_state") != provider_state:
                    problems.append(
                        "run.provider_state differs from top-level/provider/cell state")
            elif "provider_state" in payload:
                problems.append("run.provider_state is required")
        if contract is not None:
            contract_state = contract.get("provider_state")
            if "provider_state" in contract:
                if contract_state not in ("known", "mixed", "unknown"):
                    problems.append(
                        "run.contract.provider_state must be known/mixed/unknown")
                elif contract_state != provider_state:
                    problems.append(
                        "run.contract.provider_state differs from top-level/provider/cell state")
            elif ("provider_state" in payload
                  or isinstance(contract.get("node_assignment"), dict)):
                problems.append("run.contract.provider_state is required")
            issues_raw = contract.get("provider_issues")
            issues_list: list[Any] | None = None
            if "provider_issues" in contract:
                if not isinstance(issues_raw, list):
                    problems.append("run.contract.provider_issues must be a list")
                else:
                    issues_list = issues_raw
                    for issue in issues_raw:
                        if not isinstance(issue, str) or not issue:
                            problems.append(
                                "run.contract.provider_issues entries must be non-empty strings")
                            break
            if (provider_state in ("mixed", "unknown")
                    and (issues_list is None or not issues_list)):
                problems.append(
                    "provider_state mixed/unknown requires non-empty "
                    "run.contract.provider_issues")
            if (provider_state == "known" and isinstance(issues_list, list)
                    and any(isinstance(issue, str)
                            and issue.startswith("mixed execution")
                            for issue in issues_list)):
                problems.append(
                    "provider_state known conflicts with mixed execution provider issue")
            assignment = contract.get("node_assignment")
            if assignment is not None:
                if not isinstance(assignment, dict):
                    problems.append("run.contract.node_assignment must be an object")
                else:
                    assign_mixed = assignment.get("mixed")
                    unknown_classes = assignment.get("unknown_classes")
                    assign_eff = assignment.get("effective_class")
                    if not isinstance(assign_mixed, bool):
                        problems.append(
                            "run.contract.node_assignment.mixed must be a boolean")
                    if not isinstance(unknown_classes, list):
                        problems.append(
                            "run.contract.node_assignment.unknown_classes must be a list")
                        unknown_classes = []
                    else:
                        for unknown_name in unknown_classes:
                            if (not isinstance(unknown_name, str)
                                    or classify_provider_tristate(unknown_name) is not None):
                                problems.append(
                                    "run.contract.node_assignment.unknown_classes "
                                    "entries must be unknown provider strings")
                                break
                    if "providers" not in assignment:
                        problems.append(
                            "run.contract.node_assignment.providers is required")
                    else:
                        providers_raw = assignment.get("providers")
                        if (not isinstance(providers_raw, list)
                                or any(not isinstance(name, str)
                                       for name in providers_raw)):
                            problems.append(
                                "run.contract.node_assignment.providers must be "
                                "a list of strings")
                        else:
                            recomputed_assignment = node_assignment(providers_raw)
                            for assignment_key in (
                                    "providers", "classes", "effective_class",
                                    "has_cpu_fallback", "gpu_classes",
                                    "unknown_classes", "mixed"):
                                if (assignment_key not in assignment
                                        or assignment.get(assignment_key)
                                        != recomputed_assignment[assignment_key]):
                                    problems.append(
                                        "run.contract.node_assignment."
                                        f"{assignment_key} does not match providers")
                    if assign_eff is not None and assign_eff not in (
                            "cpu", "cuda", "directml"):
                        problems.append(
                            "run.contract.node_assignment.effective_class must be "
                            "cpu/cuda/directml or null")
                    eff_provider_raw = (
                        effective_block.get("provider")
                        if isinstance(effective_block, dict) else None)
                    eff_class_now = (
                        classify_provider_tristate(eff_provider_raw)
                        if isinstance(eff_provider_raw, str) else None)
                    if provider_state == "known":
                        if assign_mixed is True:
                            problems.append(
                                "provider_state known conflicts with node_assignment.mixed")
                        if unknown_classes:
                            problems.append(
                                "provider_state known conflicts with "
                                "node_assignment.unknown_classes")
                        if (isinstance(assign_eff, str)
                                and eff_class_now is not None
                                and assign_eff != eff_class_now):
                            problems.append(
                                "node_assignment.effective_class does not match "
                                "effective.provider")
                    elif provider_state == "mixed":
                        mismatch_evidence = (
                            isinstance(assign_eff, str)
                            and eff_class_now is not None
                            and assign_eff != eff_class_now)
                        if not (assign_mixed is True or bool(unknown_classes)
                                or mismatch_evidence):
                            problems.append(
                                "provider_state mixed requires mixed or mismatched "
                                "node_assignment evidence")
            if "cell" not in contract:
                problems.append("run.contract.cell is required")
            elif eff_cell != contract.get("cell"):
                problems.append("effective.cell does not match run.contract.cell")
            cond = contract.get("condition")
            if isinstance(cond, dict):
                cond_class = classify_provider_tristate(cond.get("provider"))
                eff_provider_raw = (
                    effective_block.get("provider") if isinstance(effective_block, dict) else None)
                eff_class = (classify_provider_tristate(eff_provider_raw)
                             if isinstance(eff_provider_raw, str) else None)
                if (cond_class is not None and eff_class is not None
                        and cond_class != eff_class):
                    issues_list = contract.get("provider_issues")
                    expected_issue = (
                        f"expected {cond_class} but effective is {eff_class}")
                    mismatch_recorded = (
                        isinstance(issues_list, list)
                        and any(isinstance(issue, str) and issue == expected_issue
                                for issue in issues_list))
                    if not mismatch_recorded:
                        problems.append(
                            "condition provider class does not match effective provider class")
    if contract is not None:
        cond_fp = contract.get("condition_fingerprint")
        if not isinstance(cond_fp, str) or not cond_fp:
            problems.append("run.contract.condition_fingerprint is required")
        elif cond_fp != top_condition_fp:
            problems.append("run.contract.condition_fingerprint differs from top-level")
        fix_fp = contract.get("fixture_fingerprint")
        if not isinstance(fix_fp, str) or not fix_fp:
            problems.append("run.contract.fixture_fingerprint is required")
        elif fix_fp != top_fixture_fp:
            problems.append("run.contract.fixture_fingerprint differs from top-level")
        raw_iterations = contract.get("iterations")
        stats_per_iteration = contract.get("stats_per_iteration")
        if "stats_per_iteration" in contract:
            if not isinstance(stats_per_iteration, list):
                problems.append("run.contract.stats_per_iteration must be a list")
            elif isinstance(raw_iterations, list) and len(stats_per_iteration) != len(raw_iterations):
                problems.append(
                    "run.contract.stats_per_iteration length must match iterations")
        if not isinstance(raw_iterations, list):
            problems.append("run.contract.iterations must be a list")
        elif not raw_iterations:
            problems.append("run.contract.iterations must not be empty")
        else:
            iterations = raw_iterations
            for index, iteration in enumerate(iterations):
                prefix = f"iterations[{index}]"
                if not isinstance(iteration, dict):
                    problems.append(f"{prefix} must be an object")
                    continue
                wall_num = _number_value(iteration.get("wall_s"))
                if wall_num is None or wall_num < 0:
                    problems.append(f"{prefix}.wall_s must be a finite non-negative number")
                iter_files = iteration.get("files")
                iter_file_count: int | None = None
                if not isinstance(iter_files, dict):
                    problems.append(f"{prefix}.files must be an object")
                else:
                    iter_file_count = len(iter_files)
                    if fixture_count is not None and iter_file_count != fixture_count:
                        problems.append(f"{prefix}.files count does not match fixture.count")
                iter_full_wall: float | None = None
                entry_stats: Any = None
                if isinstance(stats_per_iteration, list) and index < len(stats_per_iteration):
                    entry_stats = stats_per_iteration[index]
                    if not isinstance(entry_stats, dict):
                        problems.append(
                            f"{prefix}.stats_per_iteration entry must be an object")
                    else:
                        if "coordinator_total_s" not in entry_stats:
                            problems.append(
                                f"{prefix}.stats_per_iteration.coordinator_total_s is required")
                        else:
                            iter_full_wall = _number_value(
                                entry_stats.get("coordinator_total_s"))
                            if iter_full_wall is None or iter_full_wall < 0:
                                problems.append(
                                    f"{prefix}.stats_per_iteration.coordinator_total_s "
                                    "must be a finite non-negative number")
                                iter_full_wall = None
                        if "fixed_batch_dim" not in entry_stats:
                            if top_fixed_batch_dim is not None:
                                problems.append(
                                    f"{prefix}.stats_per_iteration.fixed_batch_dim is required")
                        else:
                            stats_fixed_raw = entry_stats.get("fixed_batch_dim")
                            if stats_fixed_raw is not None:
                                if (isinstance(stats_fixed_raw, bool)
                                        or not isinstance(stats_fixed_raw, int)
                                        or not _finite_int(stats_fixed_raw)
                                        or stats_fixed_raw <= 0):
                                    problems.append(
                                        f"{prefix}.stats_per_iteration.fixed_batch_dim "
                                        "must be a positive integer or null")
                                elif stats_fixed_raw != top_fixed_batch_dim:
                                    problems.append(
                                        f"{prefix}.stats_per_iteration.fixed_batch_dim "
                                        "differs from top-level")
                            elif top_fixed_batch_dim is not None:
                                problems.append(
                                    f"{prefix}.stats_per_iteration.fixed_batch_dim "
                                    "differs from top-level")
                if iter_full_wall is not None:
                    if wall_num is not None and iter_full_wall < wall_num - 1e-6:
                        problems.append(
                            f"{prefix}.coordinator_total_s is smaller than wall_s")
                    coord_total = 0.0
                    coord_ok = True
                    coord_state_values: dict[str, float] = {}
                    if isinstance(entry_stats, dict):
                        for state in COORDINATOR_STATES:
                            state_value = _number_value(
                                entry_stats.get(stats_totals_key(state)))
                            if state_value is None or state_value < 0:
                                problems.append(
                                    f"{prefix}.stats_per_iteration."
                                    f"{stats_totals_key(state)} is required")
                                coord_ok = False
                            else:
                                coord_state_values[state] = state_value
                                coord_total += state_value
                    residual_for_anchor = 0.0
                    if isinstance(entry_stats, dict) and "full_accounting" in entry_stats:
                        full_acct = entry_stats.get("full_accounting")
                        if not isinstance(full_acct, dict):
                            problems.append(
                                f"{prefix}.stats_per_iteration.full_accounting must be an object")
                        else:
                            full_wall = _number_value(full_acct.get("wall_s"))
                            full_res = _number_value(full_acct.get("residual_s"))
                            full_states = full_acct.get("state_s")
                            if full_wall is None or full_wall < 0:
                                problems.append(
                                    f"{prefix}.stats_per_iteration.full_accounting.wall_s "
                                    "must be a finite non-negative number")
                            elif abs(full_wall - iter_full_wall) > max(
                                    1e-6, abs(iter_full_wall) * 1e-6):
                                problems.append(
                                    f"{prefix}.stats_per_iteration.full_accounting.wall_s "
                                    "differs from coordinator_total_s")
                            if full_res is None or full_res < 0:
                                problems.append(
                                    f"{prefix}.stats_per_iteration.full_accounting.residual_s "
                                    "must be a finite non-negative number")
                            else:
                                residual_for_anchor = full_res
                                full_sum = 0.0
                                full_ok = isinstance(full_states, dict)
                                full_state_values: dict[str, float] = {}
                                if not isinstance(full_states, dict):
                                    problems.append(
                                        f"{prefix}.stats_per_iteration.full_accounting.state_s "
                                        "must be an object")
                                else:
                                    for state in COORDINATOR_STATES:
                                        sv = _number_value(full_states.get(state))
                                        if sv is None or sv < 0:
                                            problems.append(
                                                f"{prefix}.stats_per_iteration.full_accounting."
                                                f"state_s.{state} is required")
                                            full_ok = False
                                        else:
                                            full_state_values[state] = sv
                                            full_sum += sv
                                if (full_ok and full_wall is not None
                                        and abs(full_sum + full_res - full_wall)
                                        > interval_sum_tolerance_s(full_wall)):
                                    problems.append(
                                        f"{prefix}.stats_per_iteration.full_accounting "
                                        "state sum + residual does not match wall_s")
                                if full_ok and coord_ok:
                                    for state in COORDINATOR_STATES:
                                        if abs(full_state_values[state]
                                               - coord_state_values[state]) > 1e-6:
                                            problems.append(
                                                f"{prefix}.stats_per_iteration."
                                                f"full_accounting.state_s.{state} differs "
                                                f"from coordinator_{state}_s")
                    if coord_ok and abs(
                            coord_total + residual_for_anchor - iter_full_wall
                    ) > interval_sum_tolerance_s(iter_full_wall):
                        problems.append(
                            f"{prefix}.coordinator_total_s does not match "
                            "coordinator state sum + residual")
                raw_wall_num = _number_value(iteration.get("raw_wall_s"))
                if raw_wall_num is None or raw_wall_num < 0:
                    problems.append(f"{prefix}.raw_wall_s must be a finite non-negative number")
                elif wall_num is not None and raw_wall_num < wall_num - 1e-6:
                    problems.append(f"{prefix}.raw_wall_s is smaller than interval wall_s")
                elif iter_full_wall is not None:
                    if raw_wall_num < iter_full_wall - 1e-6:
                        problems.append(
                            f"{prefix}.raw_wall_s is smaller than full-run coordinator_total_s")
                    elif raw_wall_num > iter_full_wall + max(2.0, iter_full_wall * 0.5) + 1e-6:
                        problems.append(
                            f"{prefix}.raw_wall_s exceeds full-run coordinator_total_s "
                            "+ max(2s, 50%)")
                elif (wall_num is not None
                      and raw_wall_num > wall_num + max(2.0, wall_num * 0.5) + 1e-6):
                    problems.append(
                        f"{prefix}.raw_wall_s exceeds interval wall_s + max(2s, 50%)")
                iter_fixed_raw = iteration.get("fixed_batch_dim")
                iter_fixed_batch_dim: int | None = None
                if "fixed_batch_dim" not in iteration:
                    problems.append(f"{prefix}.fixed_batch_dim is required")
                elif iter_fixed_raw is not None:
                    if (isinstance(iter_fixed_raw, bool)
                            or not isinstance(iter_fixed_raw, int)
                            or not _finite_int(iter_fixed_raw)
                            or iter_fixed_raw <= 0):
                        problems.append(
                            f"{prefix}.fixed_batch_dim must be a positive integer or null")
                    else:
                        iter_fixed_batch_dim = iter_fixed_raw
                        if iter_fixed_batch_dim != top_fixed_batch_dim:
                            problems.append(
                                f"{prefix}.fixed_batch_dim differs from top-level")
                elif top_fixed_batch_dim is not None:
                    problems.append(f"{prefix}.fixed_batch_dim differs from top-level")
                iter_effective_batch_raw = iteration.get("effective_batch")
                iter_effective_batch: int | None = None
                if (isinstance(iter_effective_batch_raw, bool)
                        or not isinstance(iter_effective_batch_raw, int)
                        or not _finite_int(iter_effective_batch_raw)
                        or iter_effective_batch_raw <= 0):
                    problems.append(f"{prefix}.effective_batch must be a positive integer")
                else:
                    iter_effective_batch = iter_effective_batch_raw
                    if iter_fixed_batch_dim is not None:
                        if iter_effective_batch != iter_fixed_batch_dim:
                            problems.append(
                                f"{prefix}.effective_batch must equal fixed_batch_dim")
                    elif (applied_batch is not None
                            and iter_effective_batch > min(applied_batch, MAX_EFFECTIVE_BATCH)):
                        problems.append(
                            f"{prefix}.effective_batch exceeds "
                            f"min(applied_condition.batch, {MAX_EFFECTIVE_BATCH})")
                iter_effective_raw = iteration.get("effective_workers")
                iter_effective: int | None = None
                if (isinstance(iter_effective_raw, bool)
                        or not isinstance(iter_effective_raw, int)
                        or not _finite_int(iter_effective_raw)
                        or iter_effective_raw <= 0):
                    problems.append(f"{prefix}.effective_workers must be a positive integer")
                else:
                    iter_effective = iter_effective_raw
                    if (applied_workers is not None
                            and iter_effective > min(applied_workers, MAX_EFFECTIVE_WORKERS)):
                        problems.append(
                            f"{prefix}.effective_workers exceeds "
                            f"min(applied_condition.workers, {MAX_EFFECTIVE_WORKERS})")
                if "measurement" not in iteration:
                    problems.append(f"{prefix} missing measurement")
                    continue
                iter_measurement = iteration.get("measurement")
                count_bound = fixture_count
                if iter_file_count is not None:
                    count_bound = (iter_file_count if count_bound is None
                                   else min(count_bound, iter_file_count))
                problems.extend(_validate_measurement(
                    iter_measurement, prefix=f"{prefix}.measurement",
                    fixture_count=count_bound,
                    effective_batch=iter_effective_batch))
                if isinstance(iter_measurement, dict):
                    meas_wall = _number_value(iter_measurement.get("wall_s"))
                    if (wall_num is not None and meas_wall is not None
                            and abs(wall_num - meas_wall) > max(1e-6, abs(wall_num) * 1e-6)):
                        problems.append(f"{prefix}.wall_s does not match measurement.wall_s")
                    if iter_measurement.get("condition_fingerprint") != top_condition_fp:
                        problems.append(f"{prefix}.measurement.condition_fingerprint differs")
                    if iter_measurement.get("fixture_fingerprint") != top_fixture_fp:
                        problems.append(f"{prefix}.measurement.fixture_fingerprint differs")
                    if (iter_effective is not None
                            and iter_measurement.get("workers") != iter_effective):
                        problems.append(
                            f"{prefix}.measurement.workers does not match effective_workers")

    representative = payload.get("representative")
    if not isinstance(representative, dict):
        problems.append("representative must be an object")
    else:
        rep_index = representative.get("index")
        if (isinstance(rep_index, bool) or not isinstance(rep_index, int)
                or not _finite_int(rep_index)
                or rep_index < 0 or (iterations and rep_index >= len(iterations))):
            problems.append("representative.index must be a valid iteration index")
            rep_iteration = None
        else:
            rep_iteration = iterations[rep_index] if iterations and rep_index < len(iterations) else None
        rep_wall_num = _number_value(representative.get("wall_s"))
        if rep_wall_num is None or rep_wall_num < 0:
            problems.append("representative.wall_s must be a finite non-negative number")
        elif isinstance(rep_iteration, dict):
            expected_wall = _number_value(rep_iteration.get("wall_s"))
            if (expected_wall is not None
                    and abs(rep_wall_num - expected_wall) > max(1e-6, abs(expected_wall) * 1e-6)):
                problems.append("representative.wall_s does not match selected iteration")
        if isinstance(rep_iteration, dict) and top_effective_batch is not None:
            rep_eff_batch = rep_iteration.get("effective_batch")
            if (isinstance(rep_eff_batch, int) and not isinstance(rep_eff_batch, bool)
                    and _finite_int(rep_eff_batch)
                    and rep_eff_batch > 0 and rep_eff_batch != top_effective_batch):
                problems.append(
                    "effective.batch does not match representative iteration effective_batch")
        if not isinstance(rep_index, bool) and isinstance(rep_index, int) and iterations:
            walls = [_number_value(it.get("wall_s")) if isinstance(it, dict) else None
                     for it in iterations]
            if all(value is not None for value in walls):
                expected_index = representative_index(
                    [float(value) for value in walls if value is not None])
                if rep_index != expected_index:
                    problems.append("representative.index does not match representative rule")
        if representative.get("definition") != REPRESENTATIVE_DEFINITION:
            problems.append("representative.definition differs from canonical definition")
        if "measurement" not in representative:
            problems.append("representative missing measurement")
        else:
            rep_measurement = representative.get("measurement")
            rep_count_bound = fixture_count
            if isinstance(rep_iteration, dict) and isinstance(rep_iteration.get("files"), dict):
                rep_files_count = len(rep_iteration["files"])
                rep_count_bound = (rep_files_count if rep_count_bound is None
                                   else min(rep_count_bound, rep_files_count))
            rep_effective_batch: int | None = None
            if isinstance(rep_iteration, dict):
                raw_rep_batch = rep_iteration.get("effective_batch")
                if (isinstance(raw_rep_batch, int)
                        and not isinstance(raw_rep_batch, bool)
                        and _finite_int(raw_rep_batch) and raw_rep_batch > 0):
                    rep_effective_batch = raw_rep_batch
            problems.extend(_validate_measurement(
                rep_measurement, prefix="representative.measurement",
                fixture_count=rep_count_bound,
                effective_batch=rep_effective_batch))
            if isinstance(rep_measurement, dict):
                if rep_measurement.get("condition_fingerprint") != top_condition_fp:
                    problems.append("representative.measurement.condition_fingerprint differs")
                if rep_measurement.get("fixture_fingerprint") != top_fixture_fp:
                    problems.append("representative.measurement.fixture_fingerprint differs")
                rep_effective_raw = (
                    rep_iteration.get("effective_workers")
                    if isinstance(rep_iteration, dict) else None)
                if (isinstance(rep_effective_raw, bool)
                        or not isinstance(rep_effective_raw, int)
                        or not _finite_int(rep_effective_raw)
                        or rep_effective_raw <= 0):
                    problems.append(
                        "representative iteration effective_workers must be a positive integer")
                else:
                    if (top_effective_workers is not None
                            and rep_effective_raw != top_effective_workers):
                        problems.append(
                            "effective.workers does not match representative "
                            "iteration effective_workers")
                    if rep_measurement.get("workers") != rep_effective_raw:
                        problems.append(
                            "representative.measurement.workers does not match "
                            "effective_workers")
                if (isinstance(rep_iteration, dict)
                        and isinstance(rep_iteration.get("measurement"), dict)
                        and rep_measurement != rep_iteration.get("measurement")):
                    problems.append("representative.measurement differs from selected iteration")
                if isinstance(measurement, dict) and measurement != rep_measurement:
                    problems.append("measurement differs from representative.measurement")
    return problems


def _validate_measurement(measurement: Any, *, prefix: str,
                          fixture_count: int | None = None,
                          effective_batch: int | None = None) -> list[str]:
    problems: list[str] = []
    if not isinstance(measurement, dict):
        return [f"{prefix} must be an object"]
    for key in MEASUREMENT_REQUIRED_KEYS:
        if key not in measurement:
            problems.append(f"{prefix} missing required key: {key}")
    wall = measurement.get("wall_s")
    state_s = measurement.get("state_s")
    wall_value = _number_value(wall) if _finite_number(wall) else None
    if wall_value is None or wall_value < 0:
        problems.append(f"{prefix}.wall_s must be a finite non-negative number")
        wall_value = None
    state_total = 0.0
    state_ok = True
    if not isinstance(state_s, dict):
        problems.append(f"{prefix}.state_s must be an object")
        state_ok = False
    else:
        for state in COORDINATOR_STATES:
            value_num = _number_value(state_s.get(state)) if _finite_number(state_s.get(state)) else None
            if value_num is None or value_num < 0:
                problems.append(f"{prefix}.state_s.{state} must be a finite non-negative number")
                state_ok = False
            else:
                state_total += value_num
        if wall_value is not None:
            tolerance = interval_sum_tolerance_s(wall_value)
            if abs(state_total - wall_value) > tolerance:
                problems.append(
                    f"{prefix} interval sum mismatch: state_s total {state_total:.6f} "
                    f"!= wall_s {wall_value:.6f} (tolerance {tolerance:.6f})")
    ratios = measurement.get("exclusive_ratio")
    if not isinstance(ratios, dict):
        problems.append(f"{prefix}.exclusive_ratio must be an object")
    else:
        ratio_sum = 0.0
        ratio_ok = True
        for state in COORDINATOR_STATES:
            ratio_num = _number_value(ratios.get(state)) if _finite_number(ratios.get(state)) else None
            if ratio_num is None:
                problems.append(f"{prefix}.exclusive_ratio.{state} must be a finite number")
                ratio_ok = False
                continue
            ratio_sum += ratio_num
            if wall_value is not None and wall_value > 0:
                if ratio_num < -1e-9 or ratio_num > 1.0 + 1e-4:
                    problems.append(f"{prefix}.exclusive_ratio.{state} out of range")
                if state_ok and isinstance(state_s, dict):
                    state_value = _number_value(state_s.get(state, 0.0)) or 0.0
                    expected_ratio = state_value / wall_value
                    if abs(ratio_num - expected_ratio) > max(1e-4, abs(expected_ratio) * 1e-4):
                        problems.append(
                            f"{prefix}.exclusive_ratio.{state} does not match state_s/wall_s")
            elif ratio_num != 0.0:
                problems.append(f"{prefix}.exclusive_ratio.{state} must be 0 when wall_s is 0")
        if ratio_ok and wall_value is not None and wall_value > 0:
            ratio_tol = max(0.01, interval_sum_tolerance_s(wall_value) / wall_value)
            if abs(ratio_sum - 1.0) > ratio_tol:
                problems.append(f"{prefix}.exclusive_ratio total {ratio_sum:.6f} != 1")
    residual = measurement.get("residual_s")
    residual_value = _number_value(residual) if _finite_number(residual) else None
    if residual_value is None or residual_value < 0:
        problems.append(f"{prefix}.residual_s must be a finite non-negative number")
    elif wall_value is not None and state_ok:
        expected_residual = round(max(0.0, wall_value - state_total), 6)
        # 6 桁丸めの上限: wall 0.5e-6 + 8 状態 4e-6 + residual 0.5e-6
        # + expected の丸め 0.5e-6 = 5.5e-6。
        residual_tol = 5.5e-6
        if abs(residual_value - expected_residual) > residual_tol:
            problems.append(
                f"{prefix}.residual_s does not match wall_s - state_s total")
    other_ratio = measurement.get("other_ratio")
    other_value = _number_value(other_ratio) if _finite_number(other_ratio) else None
    recomputed_other_value: float | None = None
    if other_value is None or other_value < 0:
        problems.append(f"{prefix}.other_ratio must be a finite non-negative number")
    elif (wall_value is not None and wall_value > 0 and state_ok
          and residual_value is not None and isinstance(state_s, dict)):
        other_state = _number_value(state_s.get("other", 0.0)) or 0.0
        expected_other = round((other_state + residual_value) / wall_value, 6)
        recomputed_other_value = expected_other
        if abs(other_value - expected_other) > 2e-6:
            problems.append(f"{prefix}.other_ratio does not match (other + residual) / wall_s")
    unmeasured = measurement.get("unmeasured")
    if not isinstance(unmeasured, bool):
        problems.append(f"{prefix}.unmeasured must be a boolean")
        unmeasured = None
    reason = measurement.get("unmeasured_reason")
    if reason is not None and not isinstance(reason, str):
        problems.append(f"{prefix}.unmeasured_reason must be a string or null")
    if unmeasured is False and reason is not None:
        problems.append(f"{prefix}.unmeasured_reason must be null when unmeasured is false")
    elif unmeasured is True:
        if not isinstance(reason, str) or not reason:
            problems.append(
                f"{prefix}.unmeasured_reason must be a non-empty string when unmeasured=true")
        elif reason not in MEASUREMENT_UNMEASURED_REASONS:
            problems.append(
                f"{prefix}.unmeasured_reason {_safe_repr(reason)} is not an allowed reason")
    interval_closed = measurement.get("interval_closed")
    if not isinstance(interval_closed, bool):
        problems.append(f"{prefix}.interval_closed must be a boolean")
    elif interval_closed is False and unmeasured is False:
        problems.append(f"{prefix}.interval_closed=false requires unmeasured=true")
    flag = measurement.get("other_ratio_check_applies")
    if not isinstance(flag, bool):
        problems.append(f"{prefix}.other_ratio_check_applies must be a boolean")
    if wall_value is not None:
        expected_applies = wall_value >= MIN_TOTAL_FOR_RATIO
        if isinstance(flag, bool) and flag != expected_applies:
            problems.append(
                f"{prefix}.other_ratio_check_applies does not match wall_s boundary")
        other_rule_applies = expected_applies
    else:
        other_rule_applies = flag if isinstance(flag, bool) else True
    if (other_rule_applies and other_value is not None and other_value > OTHER_MAX_RATIO
            and unmeasured is False):
        problems.append(
            f"{prefix}.other_ratio {other_value:.6f} > {OTHER_MAX_RATIO} requires unmeasured=true")
    if (other_rule_applies and unmeasured is True and reason == "other_ratio"
            and other_value is not None and other_value <= OTHER_MAX_RATIO):
        problems.append(f"{prefix}.other_ratio <= {OTHER_MAX_RATIO} but reason is other_ratio")
    if (other_rule_applies and recomputed_other_value is not None
            and recomputed_other_value > OTHER_MAX_RATIO and unmeasured is False):
        problems.append(
            f"{prefix}.recomputed other_ratio {recomputed_other_value:.6f} > "
            f"{OTHER_MAX_RATIO} requires unmeasured=true")
    if unmeasured is True:
        if reason == "interval_incomplete" and interval_closed is not False:
            problems.append(
                f"{prefix}.unmeasured_reason interval_incomplete requires interval_closed=false")
        elif reason == "no_submission":
            if interval_closed is not False:
                problems.append(
                    f"{prefix}.unmeasured_reason no_submission requires interval_closed=false")
            if wall_value is not None and wall_value != 0.0:
                problems.append(
                    f"{prefix}.unmeasured_reason no_submission requires wall_s=0")
        elif reason == "other_ratio":
            if (not other_rule_applies or other_value is None
                    or other_value <= OTHER_MAX_RATIO
                    or (recomputed_other_value is not None
                        and recomputed_other_value <= OTHER_MAX_RATIO)):
                problems.append(
                    f"{prefix}.unmeasured_reason other_ratio requires other_ratio > 5%")
        elif reason == "residual" and (
                wall_value is None or not state_ok
                or abs(wall_value - state_total) <= interval_sum_tolerance_s(wall_value)):
            problems.append(
                f"{prefix}.unmeasured_reason residual requires interval sum mismatch "
                "beyond tolerance")

    second = measurement.get("second_indicator")
    second_value: float | None = None
    if second is not None:
        if not _finite_number(second):
            problems.append(f"{prefix}.second_indicator must be a finite number or null")
        else:
            second_value = float(second)
            if second_value < 0 or second_value > MAX_SECOND_INDICATOR:
                problems.append(f"{prefix}.second_indicator out of range")
    workers = measurement.get("workers")
    workers_value: int | None = None
    if (isinstance(workers, bool) or not isinstance(workers, int)
            or not _finite_int(workers) or workers <= 0):
        problems.append(f"{prefix}.workers must be a positive integer")
    else:
        workers_value = workers
    pre_total = measurement.get("preprocess_total_s")
    pre_total_value = _number_value(pre_total) if _finite_number(pre_total) else None
    if pre_total_value is None or pre_total_value < 0:
        problems.append(f"{prefix}.preprocess_total_s must be a finite non-negative number")
    if wall_value is not None and wall_value > 0 and workers_value and pre_total_value is not None:
        expected_second = (pre_total_value / workers_value) / wall_value
        if second_value is None:
            problems.append(f"{prefix}.second_indicator must be numeric for a measured interval")
        elif abs(second_value - expected_second) > max(1e-4, abs(expected_second) * 1e-4):
            problems.append(f"{prefix}.second_indicator does not match preprocess_total/workers/wall")
    elif (wall_value is not None and (wall_value == 0 or not workers_value)
          and second_value is not None):
        problems.append(f"{prefix}.second_indicator must be null without wall/workers")
    failed = measurement.get("failed_attempts")
    failed_valid = True
    failed_by_stage: dict[str, int] = {}
    infer_failed_value: int | None = None
    if not isinstance(failed, dict):
        problems.append(f"{prefix}.failed_attempts must be an object")
        failed_valid = False
    else:
        for key in ("infer_calls", "infer_failed_calls", "inference_errors", "failed_items"):
            value = failed.get(key)
            if (isinstance(value, bool) or not isinstance(value, int)
                    or not _finite_int(value) or value < 0):
                problems.append(f"{prefix}.failed_attempts.{key} must be a non-negative integer")
                failed_valid = False
            elif key == "infer_failed_calls":
                infer_failed_value = value
        by_stage = failed.get("by_stage")
        if not isinstance(by_stage, dict):
            problems.append(f"{prefix}.failed_attempts.by_stage must be an object")
            failed_valid = False
        else:
            for key, value in by_stage.items():
                if key not in ALLOWED_FAILED_STAGES:
                    problems.append(
                        f"{prefix}.failed_attempts.by_stage.{_safe_repr(key)} "
                        "is not a known failed stage")
                    failed_valid = False
                elif (isinstance(value, bool) or not isinstance(value, int)
                        or not _finite_int(value) or value < 0):
                    problems.append(
                        f"{prefix}.failed_attempts.by_stage.{_safe_repr(key)} "
                        "must be a non-negative integer")
                    failed_valid = False
                else:
                    failed_by_stage[str(key)] = value
            if (failed_valid and infer_failed_value is not None
                    and sum(failed_by_stage.values()) != infer_failed_value):
                problems.append(
                    f"{prefix}.failed_attempts.by_stage total does not match "
                    "infer_failed_calls")
                failed_valid = False
    batch_raw = measurement.get("batch_distribution")
    batch_hist_raw = measurement.get("batch_hist")
    batch_valid = False
    batch_ok = 0
    batch_failed = 0
    batch_total = 0
    batch_weighted = 0
    if not isinstance(batch_raw, dict):
        problems.append(f"{prefix}.batch_distribution must be an object")
    else:
        if set(batch_raw.keys()) != set(BATCH_HIST_BUCKETS):
            problems.append(
                f"{prefix}.batch_distribution buckets must be exactly "
                f"{list(BATCH_HIST_BUCKETS)}")
        batch_valid = True
        for bucket in BATCH_HIST_BUCKETS:
            bucket_hist = batch_raw.get(bucket)
            if not isinstance(bucket_hist, dict):
                problems.append(f"{prefix}.batch_distribution.{bucket} must be an object")
                batch_valid = False
                continue
            for key, count in bucket_hist.items():
                if not isinstance(key, str) or re.fullmatch(r"[1-9][0-9]*", key) is None:
                    problems.append(
                        f"{prefix}.batch_distribution.{bucket} key {_safe_repr(key)} "
                        "must be a positive decimal integer string")
                    batch_valid = False
                    continue
                batch_bound = (
                    effective_batch if effective_batch is not None and effective_batch > 0
                    else MAX_EFFECTIVE_BATCH)
                bound_text = _safe_int_text(batch_bound)
                if bound_text is None:
                    problems.append(
                        f"{prefix}.batch_distribution.{bucket} key "
                        "exceeds effective batch")
                    batch_valid = False
                    continue
                if (len(key) > len(bound_text)
                        or (len(key) == len(bound_text) and key > bound_text)):
                    problems.append(
                        f"{prefix}.batch_distribution.{bucket} key "
                        f"exceeds effective batch {bound_text}")
                    batch_valid = False
                    continue
                batch_size = int(key)
                if (isinstance(count, bool) or not isinstance(count, int)
                        or not _finite_int(count) or count < 0):
                    problems.append(
                        f"{prefix}.batch_distribution.{bucket}.{key} "
                        "must be a non-negative integer")
                    batch_valid = False
                    continue
                if bucket == "ok":
                    batch_ok += count
                else:
                    batch_failed += count
                batch_weighted += batch_size * count
        batch_total = batch_ok + batch_failed
    if not isinstance(batch_hist_raw, dict):
        problems.append(f"{prefix}.batch_hist must be an object")
    elif isinstance(batch_raw, dict) and batch_hist_raw != batch_raw:
        problems.append(f"{prefix}.batch_distribution differs from batch_hist")
    if (failed_valid and batch_valid and infer_failed_value is not None
            and batch_failed != infer_failed_value):
        problems.append(
            f"{prefix}.batch_distribution failed total does not match infer_failed_calls")
        failed_valid = False
    stage = measurement.get("stage_breakdown")
    if not isinstance(stage, dict):
        problems.append(f"{prefix}.stage_breakdown must be an object")
    else:
        stage_ok = True
        for name in STAGE_NAMES:
            key = f"{name}_s"
            value_num = _number_value(stage.get(key))
            if value_num is None or value_num < 0:
                problems.append(f"{prefix}.stage_breakdown.{key} must be a finite non-negative number")
                stage_ok = False
        for key in ("preprocess_worker_s", "preprocess_total_s", "inference_s", "postprocess_s"):
            value_num = _number_value(stage.get(key))
            if value_num is None or value_num < 0:
                problems.append(f"{prefix}.stage_breakdown.{key} must be a finite non-negative number")
                stage_ok = False
        decode_value = _number_value(stage.get("decode_s"))
        worker_value = _number_value(stage.get("preprocess_worker_s"))
        resize_value = _number_value(stage.get("resize_s"))
        normalize_value = _number_value(stage.get("normalize_s"))
        stack_value = _number_value(stage.get("stack_s"))
        session_value = _number_value(stage.get("session_run_s"))
        activate_value = _number_value(stage.get("activate_s"))
        select_value = _number_value(stage.get("select_s"))
        inference_stage = _number_value(stage.get("inference_s"))
        postprocess_stage = _number_value(stage.get("postprocess_s"))
        if unmeasured is True and reason == "missing_stage_stats":
            missing_times = {
                "decode_s": decode_value,
                "resize_s": resize_value,
                "normalize_s": normalize_value,
                "stack_s": stack_value,
                "session_run_s": session_value,
                "activate_s": activate_value,
                "select_s": select_value,
                "preprocess_worker_s": worker_value,
                "preprocess_total_s": pre_total_value,
                "stage_preprocess_total_s": _number_value(
                    stage.get("preprocess_total_s")),
                "inference_s": inference_stage,
                "postprocess_s": postprocess_stage,
            }
            if any(value is not None and value > 0
                   for value in missing_times.values()):
                problems.append(
                    f"{prefix}.unmeasured_reason missing_stage_stats requires "
                    "zero stage times")
        if (stage_ok and pre_total_value is not None
                and decode_value is not None and worker_value is not None):
            expected_total = decode_value + worker_value
            if abs(pre_total_value - expected_total) > 1e-4:
                problems.append(
                    f"{prefix}.preprocess_total_s does not equal decode_s + preprocess_worker_s")
        if stage_ok:
            assert (worker_value is not None and resize_value is not None
                    and normalize_value is not None and stack_value is not None
                    and session_value is not None and activate_value is not None
                    and select_value is not None and inference_stage is not None
                    and postprocess_stage is not None)
            counts_raw = stage.get("counts")
            counts: dict[str, Any] = {}
            if not isinstance(counts_raw, dict):
                problems.append(f"{prefix}.stage_breakdown.counts is required")
            else:
                counts = counts_raw
                required_count_keys = [f"{name}_n" for name in STAGE_NAMES]
                if set(counts.keys()) != set(required_count_keys):
                    problems.append(
                        f"{prefix}.stage_breakdown.counts keys must be exactly "
                        f"{sorted(required_count_keys)}")
                counts_valid = True
                for count_key in required_count_keys:
                    count_val = counts.get(count_key)
                    if (isinstance(count_val, bool) or not isinstance(count_val, int)
                            or not _finite_int(count_val) or count_val < 0):
                        problems.append(
                            f"{prefix}.stage_breakdown.counts.{count_key} "
                            "must be a non-negative integer")
                        counts_valid = False
                if counts_valid:
                    decode_n = counts["decode_n"]
                    resize_n = counts["resize_n"]
                    normalize_n = counts["normalize_n"]
                    if not (decode_n == resize_n == normalize_n):
                        problems.append(
                            f"{prefix}.stage_breakdown.counts decode/resize/normalize must match")
                    if fixture_count is not None:
                        for count_key in ("decode_n", "resize_n", "normalize_n"):
                            if counts[count_key] > fixture_count:
                                problems.append(
                                    f"{prefix}.stage_breakdown.counts.{count_key} "
                                    "exceeds fixture count")
                    stack_n = counts["stack_n"]
                    session_n = counts["session_run_n"]
                    activate_n = counts["activate_n"]
                    select_n = counts["select_n"]
                    if (unmeasured is True and reason == "missing_stage_stats"
                            and any(counts[key] != 0 for key in required_count_keys)):
                        problems.append(
                            f"{prefix}.unmeasured_reason missing_stage_stats requires "
                            "zero stage counts")
                    if (unmeasured is True and reason == "missing_stage_stats"
                            and failed_valid and isinstance(failed, dict)):
                        if failed.get("infer_calls") != 0:
                            problems.append(
                                f"{prefix}.unmeasured_reason missing_stage_stats requires "
                                "infer_calls=0")
                        for failed_key in ("infer_failed_calls",
                                           "inference_errors", "failed_items"):
                            if failed.get(failed_key) != 0:
                                problems.append(
                                    f"{prefix}.unmeasured_reason missing_stage_stats "
                                    f"requires {failed_key}=0")
                    if (unmeasured is True and reason == "raw_scores_fallback_uninstrumented"
                            and (any(counts[key] != 0 for key in
                                     ("stack_n", "session_run_n", "activate_n", "select_n"))
                                 or bool(inference_stage) or bool(postprocess_stage))):
                        problems.append(
                            f"{prefix}.unmeasured_reason raw_scores_fallback_uninstrumented "
                            "requires zero inference/postprocess stages")
                    skip_attempt_relation = (
                        unmeasured is True and reason == "missing_stage_stats")
                    if not skip_attempt_relation and failed_valid:
                        infer_calls_value = failed.get("infer_calls") if isinstance(failed, dict) else None
                        if (isinstance(infer_calls_value, int)
                                and not isinstance(infer_calls_value, bool)
                                and stack_n != infer_calls_value):
                            problems.append(
                                f"{prefix}.stage_breakdown.counts.stack_n "
                                "does not match failed_attempts.infer_calls")
                        if session_n != stack_n - failed_by_stage.get("stack", 0):
                            problems.append(
                                f"{prefix}.stage_breakdown.counts.session_run_n "
                                "does not match stack_n minus stack failures")
                        pre_activate_fail = sum(
                            failed_by_stage.get(key, 0)
                            for key in ("stack", "session_run", "validate"))
                        if activate_n != stack_n - pre_activate_fail:
                            problems.append(
                                f"{prefix}.stage_breakdown.counts.activate_n "
                                "does not match attempts before activate")
                        if select_n != activate_n - failed_by_stage.get("activate", 0):
                            problems.append(
                                f"{prefix}.stage_breakdown.counts.select_n "
                                "does not match activate_n minus activate failures")
                    if batch_valid:
                        if stack_n != batch_total:
                            problems.append(
                                f"{prefix}.stage_breakdown.counts.stack_n does not match "
                                "batch_distribution total")
                        if batch_failed == 0 and (
                                activate_n != batch_ok or select_n != activate_n):
                            problems.append(
                                f"{prefix}.stage_breakdown.counts activate/select "
                                "do not match batch_distribution ok total")
                        if failed_valid and infer_failed_value is not None:
                            if infer_failed_value == 0:
                                if batch_weighted > decode_n:
                                    problems.append(
                                        f"{prefix}.batch_distribution weighted sum "
                                        "exceeds decode_n")
                            elif (effective_batch is not None
                                  and batch_weighted > decode_n
                                  + infer_failed_value * effective_batch):
                                problems.append(
                                    f"{prefix}.batch_distribution weighted sum "
                                    "exceeds decode_n plus retry allowance")
            resize_count = counts.get("resize_n", 1)
            resize_count_val = (
                resize_count
                if isinstance(resize_count, int)
                and not isinstance(resize_count, bool)
                and _finite_int(resize_count) and resize_count > 0 else 1)
            preprocess_tol = max(1e-4, 0.0001 * resize_count_val + 5e-5)
            if abs(worker_value - (resize_value + normalize_value)) > preprocess_tol:
                problems.append(
                    f"{prefix}.stage_breakdown.preprocess_worker_s != resize_s + normalize_s")
            if abs(inference_stage - (stack_value + session_value)) > max(
                    1e-4, abs(inference_stage) * 1e-5):
                problems.append(
                    f"{prefix}.stage_breakdown.inference_s != stack_s + session_run_s")
            if abs(postprocess_stage - (activate_value + select_value)) > max(
                    1e-4, abs(postprocess_stage) * 1e-5):
                problems.append(
                    f"{prefix}.stage_breakdown.postprocess_s != activate_s + select_s")
            ratio_map = stage.get("ratio_to_wall")
            if not isinstance(ratio_map, dict):
                problems.append(f"{prefix}.stage_breakdown.ratio_to_wall must be an object")
            else:
                ratio_keys = [f"{name}_s" for name in STAGE_NAMES] + [
                    "preprocess_worker_s", "preprocess_total_s",
                    "inference_s", "postprocess_s"]
                for ratio_key in ratio_keys:
                    ratio_val = _number_value(ratio_map.get(ratio_key))
                    if ratio_val is None or ratio_val < 0:
                        problems.append(
                            f"{prefix}.stage_breakdown.ratio_to_wall.{ratio_key} invalid")
                        continue
                    source_val = _number_value(stage.get(ratio_key))
                    if wall_value is not None and wall_value > 0 and source_val is not None:
                        expected_ratio = source_val / wall_value
                        if abs(ratio_val - expected_ratio) > max(
                                1e-4, abs(expected_ratio) * 1e-4):
                            problems.append(
                                f"{prefix}.stage_breakdown.ratio_to_wall.{ratio_key} "
                                "does not match stage seconds / wall_s")
                    elif ratio_val != 0.0:
                        problems.append(
                            f"{prefix}.stage_breakdown.ratio_to_wall.{ratio_key} must be 0")
            skip_state_stage = (
                unmeasured is True and reason == "raw_scores_fallback_uninstrumented")
            if not skip_state_stage and isinstance(state_s, dict):
                state_inference = _number_value(state_s.get("inference"))
                state_post = _number_value(state_s.get("postprocess"))
                if (state_inference is not None
                        and abs(state_inference - inference_stage) > max(
                            1e-4, abs(inference_stage) * 1e-4)):
                    problems.append(
                        f"{prefix}.state_s.inference does not match stage_breakdown.inference_s")
                if (state_post is not None
                        and abs(state_post - postprocess_stage) > max(
                            1e-4, abs(postprocess_stage) * 1e-4)):
                    problems.append(
                        f"{prefix}.state_s.postprocess does not match "
                        "stage_breakdown.postprocess_s")
    queue_depth_value = _number_value(measurement.get("queue_depth_max"))
    if queue_depth_value is None or queue_depth_value < 0:
        problems.append(f"{prefix}.queue_depth_max must be a finite non-negative number")
    head_blocked_value = _number_value(measurement.get("head_blocked_s"))
    if head_blocked_value is None or head_blocked_value < 0:
        problems.append(f"{prefix}.head_blocked_s must be a finite non-negative number")
    checks = measurement.get("threshold_checks")
    if not isinstance(checks, dict):
        problems.append(f"{prefix}.threshold_checks must be an object")
    else:
        expected_checks = evaluate_stage_thresholds(measurement)
        if checks.get("judged") != expected_checks["judged"]:
            problems.append(f"{prefix}.threshold_checks.judged is inconsistent")
        got_checks = checks.get("checks")
        if not isinstance(got_checks, dict):
            problems.append(f"{prefix}.threshold_checks.checks must be an object")
        else:
            for name, expected in expected_checks["checks"].items():
                got = got_checks.get(name)
                if not isinstance(got, dict):
                    problems.append(f"{prefix}.threshold_checks.checks.{name} missing")
                    continue
                for check_field in ("metric", "operator"):
                    if got.get(check_field) != expected.get(check_field):
                        problems.append(
                            f"{prefix}.threshold_checks.checks.{name}.{check_field} is inconsistent")
                if not _compare_check_value(got.get("value"), expected.get("value")):
                    problems.append(
                        f"{prefix}.threshold_checks.checks.{name}.value is inconsistent")
                if got.get("threshold") != expected.get("threshold"):
                    problems.append(
                        f"{prefix}.threshold_checks.checks.{name}.threshold is inconsistent")
                if got.get("pass") != expected.get("pass"):
                    problems.append(
                        f"{prefix}.threshold_checks.checks.{name}.pass is inconsistent")
        if unmeasured is False and not expected_checks["judged"]:
            problems.append(f"{prefix} is measured but thresholds are not judged")
        if unmeasured is True and expected_checks["judged"]:
            problems.append(f"{prefix} is unmeasured but thresholds are judged")
    for key in ("condition_fingerprint", "fixture_fingerprint"):
        if not isinstance(measurement.get(key), str) or not measurement.get(key):
            problems.append(f"{prefix}.{key} must be a non-empty string")
    if not isinstance(measurement.get("environment_summary"), dict):
        problems.append(f"{prefix}.environment_summary must be an object")
    if measurement.get("representative_definition") != REPRESENTATIVE_DEFINITION:
        problems.append(
            f"{prefix}.representative_definition differs from canonical definition")
    return problems


# --- stats の形状（JSON 表現の固定） ---------------------------------------
def stats_schema() -> dict[str, Any]:
    """ベンチ結果 JSON の stats 形状（テストとベンチで共有する定義）。"""
    return {
        "schema": S0_SCHEMA_VERSION,
        "coordinator": {
            "keys": [stats_totals_key(state) for state in COORDINATOR_STATES]
                    + ["coordinator_total_s", "coordinator_other_s",
                       "head_blocked_s", "budget_wait_s",
                       "coordinator_unmeasured"],
            "nested": {"head_blocked_s": "coordinator_wait_s の内数",
                       "budget_wait_s": "coordinator_wait_s の内数"},
            "states": COORDINATOR_STATES,
            "other_max_ratio": OTHER_MAX_RATIO,
            "residual_tolerance_s": RESIDUAL_TOLERANCE_S,
            "interval_sum_tolerance_ratio": INTERVAL_SUM_TOLERANCE_RATIO,
            "rounding_allowance_s": ROUNDING_ALLOWANCE_S,
            "min_total_for_ratio": MIN_TOTAL_FOR_RATIO,
        },
        "stage_prefixes": tuple(f"{name}_" for name in STAGE_NAMES),
        "preprocess_stages": PREPROCESS_STAGES,
        "inference_stages": INFERENCE_STAGES,
        "postprocess_stages": POSTPROCESS_STAGES,
        "measurement": {
            "required_keys": MEASUREMENT_REQUIRED_KEYS,
            "states": COORDINATOR_STATES,
            "other_max_ratio": OTHER_MAX_RATIO,
            "interval_sum_tolerance_ratio": INTERVAL_SUM_TOLERANCE_RATIO,
            "rounding_allowance_s": ROUNDING_ALLOWANCE_S,
            "min_total_for_ratio": MIN_TOTAL_FOR_RATIO,
            "max_second_indicator": MAX_SECOND_INDICATOR,
            "max_effective_workers": MAX_EFFECTIVE_WORKERS,
            "unmeasured_reasons": sorted(MEASUREMENT_UNMEASURED_REASONS),
            "thresholds": STAGE_THRESHOLDS,
            "representative_definition": REPRESENTATIVE_DEFINITION,
        },
        "batch_hist": {"buckets": BATCH_HIST_BUCKETS, "key": "バッチサイズ（10進文字列）"},
        "shape_hist": {"buckets": SHAPE_HIST_BUCKETS, "key": "BxHxW（実在行とダミー詰めを分ける）"},
        "infer_calls": "試行回数（失敗を含む）",
        "infer_failed_calls": "うち失敗した試行",
        "failed_attempts": "試行回数・失敗回数・失敗段別内訳・失敗 item 数",
        "queue_depth_max": "準備済み＋実行中 future の最大深度（投入/完了時にサンプル）",
    }
