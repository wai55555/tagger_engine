"""エンジン向けベンチ（S0 計測基盤）。実行は ``python -m tagger_engine.bench``。

公開 API（``build_tagger`` / ``collect_tag_results``）だけでエンジンを測る。
txt 書出しは行わないため、一致率は **TagResult の直列化**（ファイルごとの
タグ集合とスコア）で定義する。legacy 一致率の生成責任は GUI 側にあり、この
ツールは legacy JSON を **入力として読む**（``--legacy``）ほか、比較用の
スキーマで書き出す（``--write-legacy``。GUI 側の生成物を置き換えるものではない）。

現行ベンチの concurrent / score モードは GUI 側に残す（DirectML 条件では
concurrent 比較を行わない）。このツールは batch / workers を明示指定する
単一条件の計測と、条件計画・比較・再開判定だけを担う。

使い方::

    python -m tagger_engine.bench run --models-root models --model-id MODEL_ID \
        --images inputs --limit 4 --provider cpu --batch 1 --workers 1 \
        --warmup 1 --iterations 1 --output bench.json
    python -m tagger_engine.bench compare --legacy legacy.json --current bench.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

import tagger_engine
from tagger_engine import budget as budget_mod
from tagger_engine import measure

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")


# --- 条件 -------------------------------------------------------------------
@dataclass
class Condition:
    provider: str = "cpu"
    batch: int = 1
    workers: int = 1
    onnx_threads: int = 0
    warmup: int = 0
    iterations: int = 1
    thresholds: dict | None = None
    max_tags: dict | None = None

    def __post_init__(self) -> None:
        for name in ("batch", "workers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

    @property
    def key(self) -> str:
        return f"{self.provider}-b{self.batch}-w{self.workers}"


def _condition_spec(condition: Condition) -> dict[str, Any]:
    return {
        "provider": condition.provider,
        "batch": condition.batch,
        "workers": condition.workers,
        "onnx_threads": condition.onnx_threads,
        "warmup": condition.warmup,
        "iterations": condition.iterations,
        "thresholds": measure.threshables(condition.thresholds),
        "max_tags": measure.threshables(condition.max_tags),
    }


def clamp_condition_for_fixture(condition: Condition, fixture_count: int) -> Condition:
    """掃引縮小規則（batch <= 枚数、workers <= floor(枚数 / batch)）を適用する。"""
    batch, workers = measure.clamp_sweep_values(
        fixture_count=fixture_count, batch=condition.batch, workers=condition.workers)
    if batch == condition.batch and workers == condition.workers:
        return condition
    return Condition(
        provider=condition.provider,
        batch=batch,
        workers=workers,
        onnx_threads=condition.onnx_threads,
        warmup=condition.warmup,
        iterations=condition.iterations,
        thresholds=condition.thresholds,
        max_tags=condition.max_tags,
    )


def parse_pairs(text: str | None, *, cast=float) -> dict:
    """``general=0.3,character=0.5`` を dict へ。未指定は空（＝空マッピング）。"""
    if not text:
        return {}
    out: dict = {}
    for chunk in str(text).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(f"expected key=value, got {chunk!r}")
        key, value = chunk.split("=", 1)
        out[key.strip()] = cast(value.strip())
    return out


def collect_images(images: str | Path, *, limit: int | None = None) -> list[Path]:
    """画像ディレクトリ（または単一ファイル）から fixture を集める。

    目標枚数は **下限** ではなく上限として扱う（``limit`` を必ず適用する）。
    """
    path = Path(images)
    if path.is_file():
        found = [path]
    else:
        found = sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if limit is not None:
        found = found[: max(0, int(limit))]
    return found


# --- 実行 -------------------------------------------------------------------
def _install_fingerprint() -> dict[str, Any]:
    """実行コードの前提（固定タグ・非 editable・clean tree）を記録する。"""
    info: dict[str, Any] = {"editable": None, "dirty": None, "commit": None, "tag": None}
    try:
        from importlib.metadata import PackageNotFoundError, distribution

        dist = distribution("tagger_engine")
        direct_url = dist.read_text("direct_url.json")
        if direct_url:
            data = json.loads(direct_url)
            info["editable"] = bool(data.get("dir_info", {}).get("editable"))
    except (PackageNotFoundError, OSError, ValueError):  # pragma: no cover - 未インストール環境
        pass

    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                                 text=True, timeout=10, check=False,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.SubprocessError):  # pragma: no cover
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    info["commit"] = _git("rev-parse", "HEAD")
    info["tag"] = _git("describe", "--tags", "--exact-match")
    status = _git("status", "--porcelain")
    info["dirty"] = None if status is None else bool(status)
    return info


def peak_memory_mb() -> dict[str, Any]:
    """ピークメモリ（取得方式つき）。サンプラの摂動は行わない（nvidia-smi を呼ばない）。"""
    if sys.platform.startswith("linux"):
        try:
            text = Path("/proc/self/status").read_text(encoding="utf-8", errors="replace")
            for line in text.splitlines():
                if line.startswith("VmHWM:"):
                    return {"method": "proc_status_VmHWM", "peak_mb": int(line.split()[1]) // 1024}
        except OSError:  # pragma: no cover
            pass
    return {"method": "unavailable", "peak_mb": None}


def _serialize_result(result) -> dict[str, Any]:
    """TagResult を比較可能な形へ（一致率の定義をここで固定する）。"""
    tags = list(getattr(result, "tags", []) or [])
    return {
        "tags": [tag.name for tag in tags],
        "scores": {tag.name: round(float(tag.score), 6) for tag in tags},
    }


def _serialize_results(collected, images: list, *, root: Path | None) -> dict[str, Any]:
    """結果列を「識別名 → タグ集合＋スコア＋状態」へ変換する。

    キーは basename ではなく、``root`` 配下の相対パス（無い場合は入力パス）を
    使う。別ディレクトリの同名ファイルが後勝ちで消えない。
    """
    # 識別名の基準: 明示 root → 画像の共通親 → 与えられたパス。
    if root is None and images:
        try:
            root = Path(os.path.commonpath([str(Path(p).parent) for p in images]))
        except ValueError:  # pragma: no cover - 異なるドライブ等
            root = None
    per_file: dict[str, Any] = {}
    for index, status in enumerate(collected.statuses):
        path = Path(status.path)
        key = path.as_posix()
        if root is not None:
            try:
                key = path.relative_to(root).as_posix()
            except ValueError:
                # root 外はフルパスで一意化する（basename へ落とすと同名衝突が戻る）。
                key = path.resolve().as_posix()
        result = collected.results[index] if index < len(collected.results) else None
        entry = _serialize_result(result) if result is not None else {"tags": [], "scores": {}}
        # タグ順序は一致判定に使わない（集合として比べる）。
        entry["tags"] = sorted(entry["tags"])
        entry["status"] = status.status
        per_file[key] = entry
    return per_file


def _files_agree(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """一致の定義: タグ集合・状態・丸めたスコアが同じ（順序は問わない）。"""
    if set(left.get("tags") or ()) != set(right.get("tags") or ()):
        return False
    if left.get("status") != right.get("status"):
        return False
    return measure._scores_equal(left.get("scores"), right.get("scores"),
                                 require_present=True)


def _model_config(model_path: Path | None) -> dict[str, Any]:
    """モデルディレクトリの model_config.json（読めなければ空）。"""
    if model_path is None:
        return {}
    try:
        data = json.loads((model_path.parent / "model_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):  # pragma: no cover - 破損モデル
        return {}
    return data if isinstance(data, dict) else {}


def _tags_csv_fingerprint(model_path: Path | None) -> str:
    """実際に使われるタグ CSV の指紋（特定できなければ ``"unavailable"``）。

    ``build_tagger`` は model_config.json の ``tags_csv.file_name`` を優先して読む
    ため、``selected_tags*.csv`` の再探索だけではカスタム名の差し替えを見逃す。
    設定が指すファイルを先に、無ければ既定探索を使う。
    """
    if model_path is None:
        return "unavailable"
    config = _model_config(model_path)
    name = None
    try:
        from tagger_engine.registry import config_mapping

        name = config_mapping(config, "tags_csv").get("file_name")
    except (ImportError, AttributeError, TypeError):  # pragma: no cover - 内部API変更時
        name = None
    if isinstance(name, str) and name:
        candidate = model_path.parent / name
        if _is_safe_name(name) and candidate.is_file():
            return measure.file_fingerprint(candidate)
    try:
        discovered = tagger_engine.discover_labels_csv(model_path.parent, None)
    except (OSError, ValueError):  # pragma: no cover - 破損モデル
        return "unavailable"
    if not discovered:
        return "unavailable"
    return measure.file_fingerprint(discovered)


def _is_safe_name(name: str) -> bool:
    return bool(name) and name not in (".", "..") and "/" not in name and "\\" not in name


def _model_config_fingerprint(model_path: Path | None) -> str:
    """model_config.json の内容指紋（resource 側にあっても内容で照合する）。"""
    config = _model_config(model_path)
    if not config:
        return "unavailable"
    return measure.content_fingerprint(config)


# ストリーミングの status を一括経路（collect_tag_results）の語彙へ写像する。
# 一括経路は書込フックの戻り値で "written" を返すため、同じ「結果が出た」を
# 表す語に揃えないと legacy 比較が全件 status 不一致になる。
_STREAM_STATUS_TO_BATCH = {
    "success": "written",
    "written": "written",
    "corrupt": "corrupt",
    "error": "error",
    "cancelled": "cancelled",
}


def _collected_from_stream(items, images: list, stats: dict | None = None):
    """ストリーミング結果を比較用の ``TaggingResults`` と同じ形へ詰め替える。

    完了順に届く ``StreamItem`` を入力 index で並べ直し、
    ``_serialize_results``（識別名 → タグ集合＋状態）をそのまま使えるようにする。
    状態は一括経路の語彙へ写像し（``success`` → ``written``）、実効バッチ・
    実効ワーカー数は ``stats`` から取る（ストリーミング自身が記録した値）。
    """
    results: list = [None] * len(images)
    statuses: list = []
    written = errors = cancelled = 0
    for item in items:
        index = int(getattr(item, "index", -1))
        if 0 <= index < len(results):
            results[index] = getattr(item, "result", None)
        raw_status = str(getattr(item, "status", ""))
        status = _STREAM_STATUS_TO_BATCH.get(raw_status, raw_status)
        if status == "written":
            written += 1
        elif status in ("error", "corrupt"):
            errors += 1
        elif status == "cancelled":
            cancelled += 1
        statuses.append(tagger_engine.ItemStatus(
            index=index, path=Path(getattr(item, "path", "")), status=status))
    statuses.sort(key=lambda status: status.index)
    stats = stats or {}
    return tagger_engine.TaggingResults(
        results=results,
        statuses=statuses,
        written=written,
        errors=errors + cancelled,
        stopped_at=None if not cancelled else len(images) - cancelled,
        effective_batch=stats.get("effective_batch") or 0,
        effective_workers=stats.get("effective_workers") or 0,
    )


def run_condition(condition: Condition, *, model_id: str, models_root: Path,
                  images: list, base_dir: Path | None = None,
                  resource_root: Path | None = None,
                  fallback_model_path: Path | None = None,
                  images_root: Path | None = None,
                  mode: str = "batch") -> dict[str, Any]:
    """1 条件を公開 API で計測し、条件・結果・stats を返す。

    ``condition.onnx_threads`` はタガー構築と一括 API の両方へ実際に渡す
    （記録だけして実行に反映しない、を避ける）。``mode="stream"`` は
    ``iter_tag_results`` 経由で計測する（完了順に受け取り、最初の 1 件までの
    時間も記録する）。``mode`` が違う run 同士は同じ条件として比較しない。
    """
    if mode not in ("batch", "stream"):
        raise ValueError(f"unknown bench mode: {mode!r}")
    startup_started = time.perf_counter()
    fixture_count = len(images)
    applied_condition = clamp_condition_for_fixture(condition, fixture_count) if fixture_count else condition
    build_started = time.perf_counter()
    startup_s = build_started - startup_started
    built = tagger_engine.build_tagger(
        model_id, models_root,
        device=condition.provider,
        onnx_threads=condition.onnx_threads,
        resource_root=resource_root,
        fallback_model_path=fallback_model_path,
        base_dir=base_dir,
    )
    session_create_s = time.perf_counter() - build_started
    if built.kind != "ok":
        return {"ok": False, "kind": built.kind, "reason": built.reason}
    tagger = built.tagger
    assert tagger is not None
    session = getattr(tagger, "session", None)
    providers_seen: list[str] = []
    try:
        getter = getattr(session, "get_providers", None)
        providers_seen = [str(name) for name in (getter() if getter else []) or []]
    except (AttributeError, OSError):  # pragma: no cover - フェイク
        providers_seen = [str(getattr(tagger, "effective_provider", "") or "")]
    effective = str(getattr(tagger, "effective_provider", "") or "")
    assignment = measure.node_assignment(providers_seen)
    # セッションの先頭 provider と tagger の effective_provider が食い違う場合は
    # セルに入れない（どちらが実効か決められない＝混成相当）。
    effective_class = measure.classify_provider_tristate(effective)
    session_class = assignment.get("effective_class")
    mixed = bool(assignment["mixed"]) or bool(
        session_class is not None and effective_class is not None
        and session_class != effective_class)
    if assignment.get("unknown_classes"):
        # 未知の EP がセッションに並んでいる場合は、どのセルへ入れるか決められない。
        mixed = True
    issues = measure.detect_provider_mixing(
        condition.provider, effective, {**assignment, "mixed": mixed})
    if assignment.get("unknown_classes"):
        issues.append("unknown execution provider(s) in session: "
                      + ", ".join(str(name) for name in assignment["unknown_classes"]))
    if session_class is not None and effective_class is not None and session_class != effective_class:
        issues.append(
            f"tagger effective_provider is {effective_class} but the session's first "
            f"provider is {session_class}")
    cell = measure.provider_cell(effective, mixed=mixed)
    if effective_class is None:
        provider_state = "unknown"
    elif mixed:
        provider_state = "mixed"
    else:
        provider_state = "known"

    warmup_start = time.perf_counter()
    for _ in range(max(0, int(condition.warmup))):
        if mode == "stream":
            for _item in tagger_engine.iter_tag_results(
                    tagger, images, thresholds=condition.thresholds,
                    max_tags=condition.max_tags,
                    batch_setting=applied_condition.batch, workers_setting=applied_condition.workers,
                    onnx_threads_setting=condition.onnx_threads):
                pass
        else:
            tagger_engine.collect_tag_results(
                tagger, images, thresholds=condition.thresholds, max_tags=condition.max_tags,
                batch_setting=applied_condition.batch, workers_setting=applied_condition.workers,
                onnx_threads_setting=condition.onnx_threads,
            )
    warmup_s = time.perf_counter() - warmup_start

    iterations: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}
    stats_per_iteration: list[dict[str, Any]] = []
    for _ in range(max(1, int(condition.iterations))):
        stats = {}
        first_item_s = None
        started = time.perf_counter()
        if mode == "stream":
            streamed = []
            for item in tagger_engine.iter_tag_results(
                    tagger, images, thresholds=condition.thresholds,
                    max_tags=condition.max_tags,
                    batch_setting=applied_condition.batch, workers_setting=applied_condition.workers,
                    onnx_threads_setting=condition.onnx_threads, stats=stats):
                if first_item_s is None:
                    first_item_s = time.perf_counter() - started
                streamed.append(item)
            collected = _collected_from_stream(streamed, images, stats)
        else:
            collected = tagger_engine.collect_tag_results(
                tagger, images, thresholds=condition.thresholds, max_tags=condition.max_tags,
                batch_setting=applied_condition.batch, workers_setting=applied_condition.workers,
                onnx_threads_setting=condition.onnx_threads,
                stats=stats,
            )
        wall_s = time.perf_counter() - started
        per_file = _serialize_results(collected, images, root=images_root)
        iteration_wall_s = round(wall_s, 6)
        measurement_block = stats.get("measurement") if isinstance(stats, dict) else None
        if isinstance(measurement_block, dict) and isinstance(
                measurement_block.get("wall_s"), (int, float)) and not isinstance(
                measurement_block.get("wall_s"), bool):
            iteration_wall_s = round(float(measurement_block["wall_s"]), 6)
        iteration_fixed_dim = (stats.get("fixed_batch_dim")
                               if isinstance(stats, dict) else None)
        if iteration_fixed_dim is not None and (
                isinstance(iteration_fixed_dim, bool)
                or not isinstance(iteration_fixed_dim, int)
                or iteration_fixed_dim <= 0):
            iteration_fixed_dim = None
        stats_copy = (
            json.loads(json.dumps(stats)) if isinstance(stats, dict) else {})
        if "fixed_batch_dim" not in stats_copy:
            stats_copy["fixed_batch_dim"] = iteration_fixed_dim
        if "coordinator_total_s" not in stats_copy:
            # 外部計測入口のフォールバック: 区間 wall と整合する合成 coordinator
            # 会計を置き、元の full_accounting は状態配分が食い違うため落とす。
            fallback_total = round(iteration_wall_s, 6)
            stats_copy["coordinator_total_s"] = fallback_total
            for state in measure.COORDINATOR_STATES:
                stats_copy[measure.stats_totals_key(state)] = (
                    fallback_total if state == "other" else 0.0)
            for full_key in ("full_accounting", "coordinator_full",
                             "coordinator_full_unmeasured",
                             "coordinator_full_unmeasured_reason"):
                stats_copy.pop(full_key, None)
        stats_per_iteration.append(stats_copy)
        iteration = {
            "wall_s": iteration_wall_s,
            "raw_wall_s": round(wall_s, 6),
            "fixed_batch_dim": iteration_fixed_dim,
            "written": collected.written,
            "errors": collected.errors,
            "effective_batch": collected.effective_batch,
            "effective_workers": collected.effective_workers,
            "files": per_file,
        }
        if mode == "stream":
            # 最初の 1 件までの時間と、yield 済み・破棄件数（部分集計の確認用）。
            iteration["first_item_s"] = (round(first_item_s, 6)
                                         if first_item_s is not None else None)
            iteration["stream_yielded"] = stats.get("stream_yielded")
            iteration["stream_dropped"] = stats.get("stream_dropped")
        iterations.append(iteration)

    # 自己一致率: 反復が 2 回以上あるときだけ定義できる（無ければ未計測）。
    self_agreement = None
    if len(iterations) >= 2:
        base_files = iterations[0]["files"]
        matches = 0
        total = 0
        for later in iterations[1:]:
            for name, entry in base_files.items():
                other = later["files"].get(name) or {}
                if _files_agree(entry, other):
                    matches += 1
                total += 1
        self_agreement = (matches / total) if total else None

    model_path = Path(built.model_path) if built.model_path else None
    # モデル設定は内容で指紋を取る（resource 側に config がある配置でも効く）。
    model_config_fingerprint = _model_config_fingerprint(model_path)
    environment = measure.collect_environment()
    # セッション生成時間は計測区間外としてここで実測値を入れる。
    environment["session_create_s"] = round(session_create_s, 6)
    environment["warmup_s"] = round(warmup_s, 6)
    environment["startup_s"] = round(startup_s, 6)
    environment["providers"] = providers_seen
    environment["effective_provider"] = effective
    environment["peak_memory"] = peak_memory_mb()
    environment["install"] = _install_fingerprint()
    fixture_fp = measure.fixture_fingerprint(images, root=images_root) if images else "unavailable"
    env_summary = measure.env_summary(environment)
    condition_fp = measure.condition_fingerprint(
        batch=applied_condition.batch, workers=applied_condition.workers,
        provider=condition.provider,
        onnx_threads=condition.onnx_threads, warmup=condition.warmup,
        iterations=condition.iterations, thresholds=condition.thresholds,
        max_tags=condition.max_tags,
        model_config_fingerprint=model_config_fingerprint,
        tags_csv_fingerprint=_tags_csv_fingerprint(model_path),
        effective_provider=effective,
        budget_bytes=budget_mod.resolve_budget_bytes(tagger),
    )
    contract = {
        "schema": measure.S0_SCHEMA_VERSION,
        "cell": cell,
        "provider_issues": issues,
        "node_assignment": assignment,
        "provider_state": provider_state,
        "condition": {
            "provider": condition.provider,
            "batch": applied_condition.batch,
            "workers": applied_condition.workers,
            "requested_batch": condition.batch,
            "requested_workers": condition.workers,
            "clamped": (
                applied_condition.batch != condition.batch
                or applied_condition.workers != condition.workers),
            "onnx_threads": condition.onnx_threads,
            "warmup": condition.warmup,
            "iterations": condition.iterations,
            "thresholds": measure.threshables(condition.thresholds),
            "max_tags": measure.threshables(condition.max_tags),
            # 一括（collect）とストリーミング（iter）は別の計測モード。
            # 条件指紋を変えない代わりにここへ記録し、混在比較を避ける。
            "mode": mode,
        },
        "condition_fingerprint": condition_fp,
        "fixture_fingerprint": fixture_fp,
        "environment_summary": env_summary,
        "representative_definition": measure.REPRESENTATIVE_DEFINITION,
        "results": iterations[-1]["files"] if iterations else {},
        "iterations": iterations,
        "self_agreement": self_agreement,
        "stats": stats,
        "stats_per_iteration": stats_per_iteration,
        "stats_schema": measure.stats_schema(),
    }
    # 各反復へ計測ブロック（排他比・第二指標・段内訳・閾値照合等）を付ける。
    # パイプライン stats が無いフェイク入口でも必須キーを落とさず、未計測として
    # 記録する（スキーマ検証は必須キーの有無と区間合計を見る）。
    for iteration, iteration_stats in zip(iterations, stats_per_iteration):
        base = iteration_stats.get("measurement") if isinstance(iteration_stats, dict) else None
        if not isinstance(base, dict):
            wall_s = max(0.0, float(iteration.get("wall_s") or 0.0))
            state_s = {state: 0.0 for state in measure.COORDINATOR_STATES}
            state_s["other"] = wall_s
            base = {
                "wall_s": round(wall_s, 6),
                "state_s": state_s,
                "exclusive_ratio": {
                    state: (round(state_s[state] / wall_s, 6) if wall_s > 0 else 0.0)
                    for state in measure.COORDINATOR_STATES
                },
                "other_ratio": 1.0 if wall_s > 0 else 0.0,
                "residual_s": 0.0,
                "interval_closed": True,
                "unmeasured": True,
                "unmeasured_reason": "missing_stage_stats",
            }
            base = measure.complete_measurement(
                base,
                stage_stats={},
                workers=iteration.get("effective_workers") or condition.workers or 1,
                preprocess_worker_s=0.0,
                queue_depth_max=int((iteration_stats or {}).get("queue_depth_max", 0) or 0),
                head_blocked_s=float((iteration_stats or {}).get("head_blocked_s", 0.0) or 0.0),
            )
        else:
            base = measure.complete_measurement(
                base,
                stage_stats=iteration_stats,
                workers=iteration.get("effective_workers") or iteration_stats.get("effective_workers")
                or applied_condition.workers or 1,
                preprocess_worker_s=float(iteration_stats.get("preprocess_worker_s", 0.0) or 0.0),
                queue_depth_max=int(iteration_stats.get("queue_depth_max", 0) or 0),
                head_blocked_s=float(iteration_stats.get("head_blocked_s", 0.0) or 0.0),
            )
        iteration["measurement"] = measure.attach_measurement_context(
            base,
            condition_fingerprint=condition_fp,
            fixture_fingerprint=fixture_fp,
            environment_summary=env_summary,
            representative_definition=measure.REPRESENTATIVE_DEFINITION,
        )
    walls = [float(item.get("wall_s") or 0.0) for item in iterations]
    rep_index = measure.representative_index(walls) if walls else 0
    representative = {
        "index": rep_index,
        "definition": measure.REPRESENTATIVE_DEFINITION,
        "wall_s": iterations[rep_index].get("wall_s") if iterations else None,
        "images_per_s": (
            round(len(images) / float(iterations[rep_index]["wall_s"]), 6)
            if iterations and float(iterations[rep_index].get("wall_s") or 0.0) > 0 else None
        ),
        "measurement": iterations[rep_index].get("measurement") if iterations else None,
    }
    contract["representative"] = representative
    contract["failed_attempts"] = measure.failed_attempts_from_stats(stats)
    representative_iteration = iterations[rep_index] if iterations else {}
    return {
        "ok": True,
        "kind": built.kind,
        "model_id": model_id,
        "model_path": str(built.model_path) if built.model_path else None,
        "provider": condition.provider,
        "mode": mode,
        "effective_provider": effective,
        "provider_state": provider_state,
        "effective_batch": representative_iteration.get("effective_batch"),
        "effective_workers": representative_iteration.get("effective_workers"),
        "fixed_batch_dim": representative_iteration.get("fixed_batch_dim"),
        "requested_batch": condition.batch,
        "requested_workers": condition.workers,
        "applied_batch": applied_condition.batch,
        "applied_workers": applied_condition.workers,
        "clamped": (applied_condition.batch != condition.batch
                    or applied_condition.workers != condition.workers),
        "environment": environment,
        "contract": contract,
    }


# --- 保存・再開 -------------------------------------------------------------
def build_payload(condition: Condition, run: dict[str, Any], *, images: list,
                  models_root: Path, model_id: str, env_summary: dict[str, Any],
                  order: list, grouping: dict,
                  images_root: Path | None = None) -> dict[str, Any]:
    contract = run.get("contract") or {}
    fixture_fp = measure.fixture_fingerprint(images, root=images_root)
    condition_fp = str(contract.get("condition_fingerprint") or "")
    representative = contract.get("representative") or {}
    measurement = representative.get("measurement")
    if not isinstance(measurement, dict):
        iterations = contract.get("iterations") or []
        if iterations and isinstance(iterations[-1], dict):
            measurement = iterations[-1].get("measurement")
    if isinstance(measurement, dict):
        measurement = measure.attach_measurement_context(
            measurement,
            condition_fingerprint=condition_fp,
            fixture_fingerprint=fixture_fp,
            environment_summary=env_summary,
            representative_definition=measure.REPRESENTATIVE_DEFINITION,
        )
    else:
        measurement = {}
    condition_info = contract.get("condition") or {}
    requested_batch = int(condition_info.get("requested_batch", condition.batch))
    requested_workers = int(condition_info.get("requested_workers", condition.workers))
    applied_batch = int(condition_info.get("batch", run.get("applied_batch", condition.batch)))
    applied_workers = int(condition_info.get("workers", run.get("applied_workers", condition.workers)))
    requested_condition_block = {"batch": requested_batch, "workers": requested_workers}
    applied_condition_block = {"batch": applied_batch, "workers": applied_workers}
    clamped_flag = bool(condition_info.get(
        "clamped",
        run.get("clamped", requested_batch != applied_batch or requested_workers != applied_workers)))
    applied_condition_model = f"{condition.provider}-b{applied_batch}-w{applied_workers}"
    payload = {
        "schema": measure.S0_SCHEMA_VERSION,
        "generated_by": "tagger_engine/bench.py",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_id": model_id,
        "condition_model": condition.key,
        "fixed_batch_dim": run.get("fixed_batch_dim"),
        "provider_state": run.get("provider_state"),
        "condition_fingerprint": condition_fp or str(
            (run.get("contract") or {}).get("condition_fingerprint") or ""),
        "requested_condition": requested_condition_block,
        "applied_condition": applied_condition_block,
        "condition_clamped": clamped_flag,
        "applied_condition_model": applied_condition_model,
        "fixture_fingerprint": fixture_fp,
        "environment_summary": dict(env_summary or {}),
        "representative_definition": measure.REPRESENTATIVE_DEFINITION,
        "measurement": measurement,
        "representative": representative,
        "fixture": measure.collect_fixture_metadata(images),
        "environment": run.get("environment"),
        "effective": {
            "batch": run.get("effective_batch"),
            "workers": run.get("effective_workers"),
            "provider": run.get("effective_provider"),
            "cell": (run.get("contract") or {}).get("cell"),
        },
        "run": run,
        "resume_key": measure.resume_key(
            engine_version=tagger_engine.__version__,
            commit=(run.get("environment", {}).get("install", {}) or {}).get("commit") or "unknown",
            model_fingerprint=measure.model_fingerprint(
                Path(run["model_path"])) if run.get("model_path") else "unavailable",
            fixture_fingerprint=fixture_fp,
            env_summary=env_summary,
            order=order,
            grouping=grouping,
        ),
    }
    return payload


def save_payload(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_payload(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_payload(payload: Any) -> list[str]:
    """結果 JSON のスキーマ検証（必須キー・区間合計 1% 一致）。"""
    return measure.validate_result_payload(payload)


validate_result_payload = validate_payload


def resume_check(stored: dict[str, Any], current: dict[str, Any]) -> tuple[bool, list[str]]:
    """再開可否（不一致なら拒否理由を返す。混ぜて再開しない）。

    比べるのは保存済みペイロードと今回のペイロードの**再開キー同士**と条件指紋。
    """
    reasons = measure.checkpoint_mismatches(stored.get("resume_key") or {},
                                            current.get("resume_key") or {})
    stored_condition = (stored.get("run") or {}).get("contract", {}).get("condition_fingerprint")
    current_condition = (current.get("run") or {}).get("contract", {}).get("condition_fingerprint")
    if stored_condition != current_condition:
        reasons.append("condition_fingerprint differs")
    # 一括（collect）とストリーミング（iter）は別の計測モード（同じ条件指紋でも
    # 値が混ざる）。古い payload には mode が無いので batch とみなす。
    stored_mode = (stored.get("run") or {}).get("mode", "batch")
    current_mode = (current.get("run") or {}).get("mode", "batch")
    if stored_mode != current_mode:
        reasons.append(f"measurement mode differs (stored {stored_mode!r}, "
                       f"current {current_mode!r})")
    return (not reasons), reasons


def current_results(payload: dict[str, Any]) -> dict[str, Any]:
    """現行ペイロードから比較用のファイル結果を取り出す。"""
    if "results" in payload:
        return payload.get("results") or {}
    contract = (payload.get("run") or {}).get("contract") or {}
    return contract.get("results") or {}


def compare(legacy: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """legacy と現行の比較（契約検証つき）。

    ``ok`` は「legacy 契約が満たされ、版が照合でき、一致率が門以上」のときだけ
    True。未計測（自己一致率なし・不安定・対象 0 件）や版不明は成功扱いにしない。
    """
    problems = measure.validate_legacy_payload(legacy)
    results = measure.compare_legacy({"results": legacy.get("results") or {}},
                                     {"results": current_results(current)})
    contract = (current.get("run") or {}).get("contract") or {}
    self_agreement = current.get("self_agreement", contract.get("self_agreement"))
    gate = measure.effective_agreement_gate(self_agreement)
    version_problems = measure.version_compatibility(
        legacy.get("environment"), current.get("environment"))
    if version_problems:
        # 版所有（NumPy / Pillow / ORT）の不一致・照合不能は未計測。門は下げない。
        gate = {"gate": None, "unmeasured": True,
                "reason": "version mismatch: " + "; ".join(version_problems)}
    failures: list[str] = []
    if problems:
        failures.append("legacy contract problems: " + "; ".join(problems))
    if results["files"] == 0:
        failures.append("no files to compare")
    if gate.get("unmeasured"):
        failures.append(f"agreement is unmeasured: {gate.get('reason')}")
    elif results["agreement"] is not None and results["agreement"] < float(gate["gate"]):
        failures.append(f"agreement {results['agreement']:.3f} < gate {gate['gate']:.3f}")
    return {"ok": not failures, "failures": failures, "legacy_problems": problems,
            "comparison": results, "version_problems": version_problems,
            "agreement_gate": gate}


# --- CLI --------------------------------------------------------------------
def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models-root", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--provider", default="cpu",
                        choices=["cpu", "cuda", "directml", "auto"])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--onnx-threads", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--thresholds", default=None)
    parser.add_argument("--max-tags", default=None)
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--resource-root", default=None)
    parser.add_argument("--fallback-model-path", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--legacy", default=None)
    parser.add_argument("--write-legacy", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--budget-min", type=float, default=30.0)


def _condition_from(args: argparse.Namespace) -> Condition:
    return Condition(
        provider=args.provider, batch=args.batch, workers=args.workers,
        onnx_threads=args.onnx_threads, warmup=args.warmup, iterations=args.iterations,
        thresholds=parse_pairs(args.thresholds, cast=float),
        max_tags=parse_pairs(args.max_tags, cast=int),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="tagger_engine bench (S0)")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="1 条件を計測する")
    _add_common(run_parser)
    run_parser.add_argument(
        "--stream", action="store_true",
        help="iter_tag_results 経由で計測する（完了順・最初の1件までの時間も記録）")
    compare_parser = sub.add_parser("compare", help="legacy と比較する")
    compare_parser.add_argument("--legacy", required=True)
    compare_parser.add_argument("--current", required=True)
    plan_parser = sub.add_parser("plan", help="条件計画（予算内に収める）")
    plan_parser.add_argument("--conditions", required=True)
    plan_parser.add_argument("--budget-min", type=float, default=30.0)
    plan_parser.add_argument("--fixture-count", type=int, default=100)

    args = parser.parse_args(argv)
    if args.command == "compare":
        legacy_payload = load_payload(Path(args.legacy))
        current_payload = load_payload(Path(args.current))
        schema_problems = measure.validate_result_payload(current_payload)
        if schema_problems:
            print("result schema validation failed: " + "; ".join(schema_problems),
                  file=sys.stderr)
            print(json.dumps({"ok": False, "schema_errors": schema_problems},
                             ensure_ascii=False, indent=2))
            return 4
        result = compare(legacy_payload, current_payload)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["ok"] else 1
    if args.command == "plan":
        if args.fixture_count <= 0:
            print("fixture-count must be a positive integer", file=sys.stderr)
            return 2
        try:
            raw_items = json.loads(Path(args.conditions).read_text(encoding="utf-8"))
            if not isinstance(raw_items, list):
                raise TypeError("conditions must be a JSON list")
            requested = [Condition(**item) for item in raw_items]
        except (OSError, ValueError, TypeError) as exc:
            print(f"invalid conditions: {exc}", file=sys.stderr)
            return 2
        mapping: list[dict[str, Any]] = []
        applied_unique: list[Condition] = []
        seen_specs: dict[str, int] = {}
        for index, requested_condition in enumerate(requested):
            applied = clamp_condition_for_fixture(requested_condition, args.fixture_count)
            req_spec = _condition_spec(requested_condition)
            app_spec = _condition_spec(applied)
            identity = json.dumps(app_spec, sort_keys=True, ensure_ascii=False)
            duplicate_of = seen_specs.get(identity)
            excluded = duplicate_of is not None
            if not excluded:
                seen_specs[identity] = index
                applied_unique.append(applied)
            mapping.append({
                "index": index,
                "requested": req_spec,
                "applied": app_spec,
                "clamped": (applied.batch != requested_condition.batch
                            or applied.workers != requested_condition.workers),
                "excluded_duplicate": excluded,
                "duplicate_of": duplicate_of,
            })

        def estimate_one(condition: Condition, *, count: int = args.fixture_count) -> float:
            # 条件 1 件あたりの周辺費用（固定費は fixed_s で 1 回だけ足す）。
            return measure.estimate_condition_seconds(condition, fixture_count=count)

        fixed_s = measure.estimate_fixed_seconds(fixture_count=args.fixture_count)
        plan = measure.plan_conditions(applied_unique, budget_s=args.budget_min * 60.0,
                                       estimate=estimate_one, fixed_s=fixed_s)
        out = plan.as_dict()
        out["requested_conditions"] = [entry["requested"] for entry in mapping]
        out["applied_conditions"] = [entry["applied"] for entry in mapping]
        out["condition_mapping"] = mapping
        out["duplicates"] = [entry for entry in mapping if entry["excluded_duplicate"]]
        out["duplicate_count"] = len(out["duplicates"])
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if plan.within_budget else 1

    try:
        condition = _condition_from(args)
    except ValueError as exc:
        print(f"invalid condition: {exc}", file=sys.stderr)
        return 2
    images = collect_images(args.images, limit=args.limit)
    if not images:
        print("no images found", file=sys.stderr)
        return 2
    effective_condition = clamp_condition_for_fixture(condition, len(images))
    models_root = Path(args.models_root)
    estimated_s = measure.estimate_run_seconds([effective_condition], fixture_count=len(images))
    budget_s = float(args.budget_min) * 60.0
    if estimated_s > budget_s:
        print(f"estimated {estimated_s:.1f}s exceeds the {budget_s:.0f}s budget; "
              "reduce iterations or conditions (dropped conditions must be recorded "
              "as unmeasured)", file=sys.stderr)
        return 2
    images_root = Path(args.images) if Path(args.images).is_dir() else None
    resume_payload: dict[str, Any] | None = None
    if args.resume:
        try:
            resume_payload = load_payload(Path(args.resume))
        except (OSError, ValueError) as exc:
            print(f"could not load resume payload: {exc}", file=sys.stderr)
            return 4
        resume_problems = measure.validate_result_payload(resume_payload)
        if resume_problems:
            print("resume payload schema validation failed: " + "; ".join(resume_problems),
                  file=sys.stderr)
            print(json.dumps({"ok": False, "schema_errors": resume_problems},
                             ensure_ascii=False, indent=2))
            return 4
    run = run_condition(
        condition, model_id=args.model_id, models_root=models_root, images=images,
        images_root=images_root,
        base_dir=Path(args.base_dir) if args.base_dir else None,
        resource_root=Path(args.resource_root) if args.resource_root else None,
        fallback_model_path=(Path(args.fallback_model_path)
                             if args.fallback_model_path else None),
        mode="stream" if args.stream else "batch",
    )
    if not run.get("ok"):
        print(json.dumps(run, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    env_summary = measure.env_summary(run["environment"])
    payload = build_payload(condition, run, images=images, models_root=models_root,
                            model_id=args.model_id, env_summary=env_summary,
                            order=[condition.key], grouping={condition.key: condition.key},
                            images_root=images_root)
    schema_problems = measure.validate_result_payload(payload)
    if schema_problems:
        print("result schema validation failed: " + "; ".join(schema_problems),
              file=sys.stderr)
        print(json.dumps({"ok": False, "schema_errors": schema_problems},
                         ensure_ascii=False, indent=2))
        return 4
    if args.resume:
        assert resume_payload is not None
        ok, reasons = resume_check(resume_payload, payload)
        if not ok:
            print("refusing to resume: " + "; ".join(reasons), file=sys.stderr)
            return 3
        payload["resumed_from"] = str(args.resume)
    legacy = {
        "schema": measure.LEGACY_SCHEMA_VERSION,
        "engine_version": tagger_engine.__version__,
        "commit": (run["environment"].get("install", {}) or {}).get("commit") or "unknown",
        "settings_fingerprint": run["contract"]["condition_fingerprint"],
        "fixture_fingerprint": payload["resume_key"]["fixture_fingerprint"],
        "provider": measure.classify_provider_tristate(run["effective_provider"]),
        "results": run["contract"]["results"],
        # 版所有の照合に使えるよう、legacy 側にも環境（版）を残す。
        "environment": {
            key: run["environment"].get(key)
            for key in ("os", "machine", "python", "numpy", "pillow", "onnxruntime")
        },
        "generated_by": "tagger_engine/bench.py",
    }
    # 成功判定: provider 不一致・セル不明・エラーは成功扱いにしない。判定は
    # 全反復を見る（前段の反復だけ全件エラーで最終反復が正常、を通さない）。
    iterations = run["contract"]["iterations"]
    failures: list[str] = []
    if run["contract"]["provider_issues"]:
        failures.append("provider issues: " + "; ".join(run["contract"]["provider_issues"]))
    if run["contract"]["cell"] is None:
        failures.append("no measurement cell (mixed or unknown provider)")
    if not iterations:
        failures.append("no iteration was recorded")
    for index, iteration in enumerate(iterations):
        if not iteration.get("written"):
            failures.append(f"iteration {index + 1}: no file was written")
        if iteration.get("errors"):
            failures.append(f"iteration {index + 1}: {iteration['errors']} item error(s)")
    self_agreement = run["contract"]["self_agreement"]
    if self_agreement is not None and self_agreement < measure.FROZEN_SELF_AGREEMENT:
        # 自己一致率が不安定なら、legacy 比較の有無に関わらず未計測として扱う。
        failures.append(
            f"self agreement {self_agreement:.3f} < {measure.FROZEN_SELF_AGREEMENT}")
    comparison = None
    if args.legacy:
        # 指定された legacy と必ず比較する（受理だけして無視しない）。
        legacy_payload = load_payload(Path(args.legacy))
        comparison = compare(legacy_payload, payload)
        if not comparison["ok"]:
            failures.extend(comparison["failures"])
    ok = not failures
    last = iterations[-1] if iterations else {}
    summary = {
        "ok": ok,
        "failures": failures,
        "cell": run["contract"]["cell"],
        "provider": run["effective_provider"],
        "provider_issues": run["contract"]["provider_issues"],
        "effective": payload.get("effective"),
        "requested_condition": payload.get("requested_condition"),
        "applied_condition": payload.get("applied_condition"),
        "condition_clamped": payload.get("condition_clamped"),
        "requested_batch": (payload.get("requested_condition") or {}).get("batch"),
        "requested_workers": (payload.get("requested_condition") or {}).get("workers"),
        "applied_batch": (payload.get("applied_condition") or {}).get("batch"),
        "applied_workers": (payload.get("applied_condition") or {}).get("workers"),
        "files": len(images),
        "iterations": len(iterations),
        "wall_s": last.get("wall_s"),
        "written": last.get("written"),
        "errors": last.get("errors"),
        "self_agreement": self_agreement,
        "mode": run.get("mode", "batch"),
        "stats_keys": sorted(run["contract"]["stats"]),
        "estimated_s": estimated_s,
        "representative": run["contract"].get("representative"),
        "measurement": payload.get("measurement"),
        "schema_valid": True,
        "comparison": comparison,
        "saved": {},
        "environment": {key: run["environment"].get(key) for key in
                        ("python", "numpy", "pillow", "onnxruntime", "physical_cpu",
                         "physical_cpu_source", "providers", "session_create_s")},
    }
    # 成果物は成功判定を通ったときだけ保存する（失敗 run で legacy 基準を
    # 上書きしない）。失敗時は候補パスを残して、必要な人が明示的に保存する。
    if ok:
        if args.output:
            save_payload(payload, Path(args.output))
            summary["saved"]["payload"] = str(args.output)
        if args.write_legacy:
            save_payload(legacy, Path(args.write_legacy))
            summary["saved"]["legacy"] = str(args.write_legacy)
    else:
        summary["not_saved"] = [path for path in (args.output, args.write_legacy) if path]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
