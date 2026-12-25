"""較正の子プロセス監督と掃引オーケストレーション（層B 配布統合API）。

材料非依存の部分だけを扱う。サンプル画像の取得・構成・検証、実画像抽出、
UI、実測値の確定は持たない。

- 子プロセス監督: 実行識別子（run_id）付きの子プロセスを起動し、結果は専用の
  結果ファイル経由でのみ受け取る（標準出力・標準エラーは使わない）。部分結果・
  古い実行の結果・識別子不一致・条件不一致は採用しない。条件単位タイムアウトと
  キャンセルでは子を終了させ、回収不能でも待ち続けない上限を持つ。
  POSIX では spawn が返す subprocess.Popen について pgid == pid のときだけ
  プロセスグループを捕捉し、タイムアウト・キャンセル・リーダー終了後の残存
  グループを終了・回収確認する（残存した正常終了は invalid）。pgid を検証できない
  場合（子が回収済み、pgid 不一致、非 Popen ラッパー等）はグループ信号を使わず
  recovered=False・problems 付きで採用しない。捕捉グループから setsid/setpgid で
  離脱した孫は検出できない。subreaper 下のゾンビ孫はグループ生存確認に残り
  grace+recovery を使い切ることがある（fail-safe で孤児化はしない）。Windows では
  子プロセスの直接終了のみで、孫プロセスを含むツリー終了は保証しない。
- 掃引: 測定の実行は呼び出し側が渡す callable で受け、小さな条件から昇順に
  測る。失敗条件とその条件以上を除外して残りで継続し、予算超過は判定不能として
  保存しない。合成構成の保存ゲートと安全側採用の優先は較正コアの判定を再利用する。
- 数値（刻み・天井・タイムアウト・余裕幅・予算）は固定値を持たず引数で受け、
  値域を検証する。
"""
from __future__ import annotations

import json
import math
import os
import signal
import stat
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .calibration import (
    CALIBRATION_COMPOSITIONS,
    CALIBRATION_MATERIAL_SOURCES,
    CalibrationContext,
    CalibrationSample,
    CalibrationSelection,
    calibration_payload_problems,
    calibration_save_problems,
    make_calibration_payload,
    select_calibration,
)

#: 子プロセス結果ファイルのスキーマ版（必須）。
SUPERVISION_SCHEMA_VERSION = 1

#: 結果ファイルの読み取り上限（プロトコル保護のための固定上限）。
MAX_SUPERVISION_RESULT_BYTES = 1024 * 1024

_ENV_RUN_ID = "TAGGER_ENGINE_CALIBRATION_RUN_ID"
_ENV_RESULT_PATH = "TAGGER_ENGINE_CALIBRATION_RESULT_PATH"
_ENV_BATCH = "TAGGER_ENGINE_CALIBRATION_BATCH"
_ENV_WORKERS = "TAGGER_ENGINE_CALIBRATION_WORKERS"

_ALLOWED_RESULT_KEYS = frozenset({
    "schema_version",
    "run_id",
    "batch",
    "workers",
    "complete",
    "status",
    "throughput",
    "error",
})
_RESULT_STATUSES = ("ok", "failed")
_ALLOWED_SAMPLE_KEYS = frozenset({"batch", "workers", "throughput", "failed"})
_ALLOWED_MEASUREMENT_KEYS = frozenset({"batch", "workers", "throughput", "failed", "error"})


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _as_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    return None


def _as_positive_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            return None
        if math.isfinite(number) and number > 0.0:
            return number
    return None


def _validate_positive_int(value: Any, name: str, *, maximum: int | None = None) -> int:
    if not _is_int(value) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be in 1..{maximum}")
    return int(value)


def _validate_positive_number(value: Any, name: str) -> float:
    number = _as_positive_float(value)
    if number is None:
        raise ValueError(f"{name} must be a finite positive number")
    return number


def _validate_fraction(value: Any, name: str = "knee_fraction") -> float:
    number = _as_positive_float(value)
    if number is None or number > 1.0:
        raise ValueError(f"{name} must be a finite number in (0, 1]")
    return number


def _clean_string(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _safe_key_label(key: Any) -> str:
    try:
        return ascii(str(key))
    except Exception:  # noqa: BLE001 - 診断で元の例外を漏らさない
        try:
            return f"<{type(key).__name__}>"
        except Exception:  # noqa: BLE001
            return "<unknown>"


def _mapping_items(payload: Any) -> tuple[dict[Any, Any] | None, list[str]]:
    if not isinstance(payload, Mapping):
        return None, ["result payload is not an object"]
    try:
        items = list(payload.items())
    except Exception:  # noqa: BLE001 - 読めない Mapping は不正
        return None, ["result payload is not readable"]
    result: dict[Any, Any] = {}
    try:
        for key, value in items:
            if key in result:
                return None, ["result payload has duplicate keys"]
            result[key] = value
    except Exception:  # noqa: BLE001
        return None, ["result payload is not readable"]
    return result, []


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"invalid JSON constant: {value}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {_safe_key_label(key)}")
        result[key] = value
    return result


def _read_result_file(path: Path) -> tuple[Any | None, list[str]]:
    try:
        if path.is_symlink():
            return None, ["result path must not be a symlink"]
        lst = os.lstat(path)
    except FileNotFoundError:
        return None, ["result file is missing"]
    except OSError as exc:
        return None, [f"result file could not be read: {type(exc).__name__}"]
    if not stat.S_ISREG(lst.st_mode):
        return None, ["result path must be a regular file"]
    if os.name == "nt":
        attrs = getattr(lst, "st_file_attributes", 0)
        if attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400):
            return None, ["result path must not be a reparse point"]
    flags = os.O_RDONLY
    flags |= int(getattr(os, "O_BINARY", 0))
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError:
        return None, ["result file is missing"]
    except OSError as exc:
        return None, [f"result file could not be read: {type(exc).__name__}"]
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None, ["result path must be a regular file"]
        if st.st_size > MAX_SUPERVISION_RESULT_BYTES:
            return None, ["result file is too large"]
        chunks: list[bytes] = []
        total = 0
        limit = MAX_SUPERVISION_RESULT_BYTES + 1
        while total < limit:
            try:
                chunk = os.read(fd, min(65536, limit - total))
            except OSError as exc:
                return None, [f"result file could not be read: {type(exc).__name__}"]
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        data = b"".join(chunks)
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    if total > MAX_SUPERVISION_RESULT_BYTES:
        return None, ["result file is too large"]
    if not data:
        return None, ["result file is empty"]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None, ["result file is not valid UTF-8"]
    try:
        payload = json.loads(
            text, parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys)
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        return None, [f"invalid result JSON: {type(exc).__name__}"]
    return payload, []


@dataclass(frozen=True)
class SweepCondition:
    """掃引の1条件（batch/workers）。範囲外は構築時に拒否する。"""

    batch: int
    workers: int

    def __post_init__(self) -> None:
        if not _is_int(self.batch) or not (1 <= self.batch <= 64):
            raise ValueError("batch must be an integer in 1..64")
        if not _is_int(self.workers) or not (1 <= self.workers <= 16):
            raise ValueError("workers must be an integer in 1..16")


@dataclass(frozen=True)
class SupervisionResult:
    """子プロセス監督の結果。status は ok / failed / timeout / cancelled / invalid。"""

    run_id: str
    batch: int
    workers: int
    status: str
    payload: dict[str, Any] | None = None
    problems: tuple[str, ...] = ()
    returncode: int | None = None
    recovered: bool = True
    pid: int | None = None

    @property
    def adopted(self) -> bool:
        try:
            status = getattr(self, "status", None)
            payload = getattr(self, "payload", None)
            problems = getattr(self, "problems", None)
            recovered = getattr(self, "recovered", None)
            returncode = getattr(self, "returncode", None)
            run_id = getattr(self, "run_id", None)
            batch = getattr(self, "batch", None)
            workers = getattr(self, "workers", None)
            if (status != "ok" or not isinstance(payload, Mapping)
                    or not isinstance(problems, tuple) or problems != ()
                    or recovered is not True
                    or not _is_int(returncode) or returncode != 0
                    or not _is_int(batch) or not _is_int(workers)
                    or not _clean_string(run_id)):
                return False
            return not supervision_payload_problems(
                payload, run_id=run_id, batch=batch, workers=workers)
        except Exception:  # noqa: BLE001 - 属性欠落・敵対的值でも例外を外へ出さない
            return False

    @property
    def failed(self) -> bool:
        try:
            status = getattr(self, "status", None)
            return status in ("failed", "timeout", "invalid")
        except Exception:  # noqa: BLE001
            return True


@dataclass(frozen=True)
class SweepResult:
    """掃引オーケストレーションの結果。

    status:
      - ``ok``: 選択が採用され、保存可能な payload を返す
      - ``undetermined``: 判定不能（候補なし・予算超過など）。payload は返さない
      - ``rejected``: 選択は得られたが保存ゲートに通らない（合成未確認など）
      - ``cancelled``: キャンセルで中断。payload は返さない
    """

    status: str
    reason: str
    selection: CalibrationSelection
    samples: tuple[CalibrationSample, ...] = ()
    measured: tuple[tuple[int, int], ...] = ()
    skipped: tuple[tuple[int, int], ...] = ()
    payload: dict[str, Any] | None = None
    problems: tuple[str, ...] = ()
    budget_exceeded: bool = False

    @property
    def adopted(self) -> bool:
        try:
            status = getattr(self, "status", None)
            payload = getattr(self, "payload", None)
            selection = getattr(self, "selection", None)
            problems = getattr(self, "problems", None)
            if (status != "ok" or not isinstance(payload, Mapping)
                    or not isinstance(problems, tuple) or problems != ()
                    or selection is None or not getattr(selection, "adopted", False)):
                return False
            selected = getattr(selection, "values", None)
            if selected is None or not _is_int(selected.batch) or not _is_int(selected.workers):
                return False
            if calibration_payload_problems(payload):
                return False
            return (payload.get("batch") == selected.batch
                    and payload.get("workers") == selected.workers)
        except Exception:  # noqa: BLE001
            return False


def supervision_payload_problems(
    payload: Any,
    *,
    run_id: str | None = None,
    batch: int | None = None,
    workers: int | None = None,
) -> list[str]:
    """子プロセス結果ファイルの内容を検証する。空なら採用可能。

    必須項目は schema_version / run_id / batch / workers / complete / status /
    throughput。``complete`` は ``True`` でなければ部分結果として拒否する。
    識別子・条件が指定された場合は一致を要求する。
    """
    data, read_problems = _mapping_items(payload)
    if data is None:
        return read_problems
    problems: list[str] = []
    unknown = sorted(
        _safe_key_label(key) for key in data if key not in _ALLOWED_RESULT_KEYS
    )
    if unknown:
        problems.append("unknown result keys: " + ", ".join(unknown))

    if "schema_version" not in data:
        problems.append("schema_version is required")
    else:
        version = _as_int(data.get("schema_version"))
        if version is None:
            problems.append("schema_version must be an integer")
        elif version > SUPERVISION_SCHEMA_VERSION:
            problems.append("schema_version is a future version")
        elif version != SUPERVISION_SCHEMA_VERSION:
            problems.append("schema_version is not supported")

    result_run_id = data.get("run_id")
    if not _clean_string(result_run_id):
        problems.append("run_id must be a non-empty UTF-8 string")
    elif run_id is not None and result_run_id != run_id:
        problems.append("run_id does not match the expected run")

    result_batch = _as_int(data.get("batch"))
    if result_batch is None or not (1 <= result_batch <= 64):
        problems.append("batch must be an integer in 1..64")
    elif batch is not None and result_batch != batch:
        problems.append("batch does not match the expected condition")

    result_workers = _as_int(data.get("workers"))
    if result_workers is None or not (1 <= result_workers <= 16):
        problems.append("workers must be an integer in 1..16")
    elif workers is not None and result_workers != workers:
        problems.append("workers does not match the expected condition")

    if data.get("complete") is not True:
        problems.append("result is partial or incomplete (complete must be true)")

    status = data.get("status")
    if not isinstance(status, str) or status not in _RESULT_STATUSES:
        problems.append("status must be ok or failed")
        status = None

    throughput = data.get("throughput")
    if status == "ok":
        if _as_positive_float(throughput) is None:
            problems.append("ok result requires a finite positive throughput")
    elif status == "failed" and throughput is not None:
        problems.append("failed result must not carry throughput")

    error_value = data.get("error")
    if "error" in data and error_value is not None and not _clean_string(error_value):
        problems.append("error must be a non-empty UTF-8 string or null")
    elif status == "ok" and error_value is not None:
        problems.append("ok result must not carry error")
    return problems


def write_supervision_result(
    result_path: str | os.PathLike[str],
    *,
    run_id: str,
    batch: int,
    workers: int,
    status: str,
    throughput: Any = None,
    error: str | None = None,
) -> Path:
    """子プロセスが結果ファイルを原子的に書くためのヘルパー。

    一時ファイルへ書いてから ``os.replace`` で置き換えるため、完了前の内容が
    結果ファイルとして見えない。形式が不正なら ``ValueError``。
    """
    if not isinstance(result_path, (str, os.PathLike)):
        raise ValueError("result_path must be a path")  # noqa: TRY004
    path = Path(result_path)
    if not str(path):
        raise ValueError("result_path must not be empty")
    payload: dict[str, Any] = {
        "schema_version": SUPERVISION_SCHEMA_VERSION,
        "run_id": run_id,
        "batch": batch,
        "workers": workers,
        "complete": True,
        "status": status,
        "throughput": throughput,
    }
    if error is not None:
        payload["error"] = error
    problems = supervision_payload_problems(
        payload, run_id=run_id, batch=batch, workers=workers)
    if problems:
        raise ValueError("invalid supervision result: " + "; ".join(problems))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".tagger-calibration-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


def _safe_now(clock: Callable[[], float]) -> float | None:
    try:
        value = float(clock())
    except Exception:  # noqa: BLE001 - 時計不能は有限性チェックで失敗側へ
        return None
    if not math.isfinite(value):
        return None
    return value


def _deadline_after(clock: Callable[[], float], seconds: float) -> float | None:
    now = _safe_now(clock)
    if now is None:
        return None
    return now + seconds


def _pid_of(process: Any) -> int | None:
    try:
        pid = getattr(process, "pid", None)
    except Exception:  # noqa: BLE001
        return None
    pid_int = _as_int(pid)
    if pid_int is not None and pid_int > 0:
        return pid_int
    return None


def _process_group_id(process: Any) -> tuple[int | None, str | None]:
    """POSIX の実 Popen についてだけ、pgid == pid のときだけグループを採用する。"""
    if os.name != "posix" or not isinstance(process, subprocess.Popen):
        return None, None
    pid = _pid_of(process)
    if pid is None:
        return None, "child pid unavailable; process group signalling disabled"
    try:
        pgid = int(os.getpgid(pid))
    except ProcessLookupError:
        # 子がすでに回収された場合、pgid==pid のグループが残っていれば捕捉する。
        # 残っていなくても pgid を検証できないため問題として記録する
        # （spawn が wait して返した場合に監督者グループの孫を見落とさない）。
        if _group_alive(pid):
            return pid, None
        return None, (
            f"child process group could not be verified after reaping (pid={pid}); "
            "group signalling disabled")
    except Exception:  # noqa: BLE001 - 検証できないグループは使わない
        return None, f"child process group could not be verified (pid={pid}); group signalling disabled"
    if pgid != pid:
        return None, (
            f"child process group mismatch (pid={pid}, pgid={pgid}); "
            "group signalling disabled")
    return pid, None


def _group_alive(process_group_id: int | None) -> bool:
    if os.name != "posix" or process_group_id is None:
        return False
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _signal_process(process: Any, process_group_id: int | None, *, kill: bool) -> None:
    if os.name == "posix" and process_group_id is not None:
        sig = getattr(signal, "SIGKILL", signal.SIGTERM) if kill else signal.SIGTERM
        try:
            os.killpg(process_group_id, sig)
        except Exception:  # noqa: BLE001, S110 - 直接プロセスへのフォールバックへ
            pass
    try:
        if kill:
            process.kill()
        else:
            process.terminate()
    except Exception:  # noqa: BLE001, S110 - 既に終了・未回収でも親を止めない
        pass


def _wait_until(
    process: Any,
    *,
    process_group_id: int | None,
    deadline: float | None,
    poll_interval_s: float,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> bool:
    """子の終了とプロセスグループの空を deadline まで待つ。"""
    while True:
        direct_done = _safe_poll(process) is not None
        group_done = not _group_alive(process_group_id)
        if direct_done and group_done:
            return True
        now = _safe_now(clock)
        if deadline is None or now is None or now >= deadline:
            return False
        sleep(min(poll_interval_s, max(0.0, deadline - now)))


def _stop_process(
    process: Any,
    *,
    process_group_id: int | None,
    terminate_grace_s: float,
    recovery_timeout_s: float,
    poll_interval_s: float,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> bool:
    _signal_process(process, process_group_id, kill=False)
    interrupted: BaseException | None = None
    try:
        if _wait_until(
            process, process_group_id=process_group_id,
            deadline=_deadline_after(clock, terminate_grace_s),
            poll_interval_s=poll_interval_s, clock=clock, sleep=sleep,
        ):
            return True
    except BaseException as exc:  # noqa: BLE001 - 待機中の中断は kill へ進めて再送出
        interrupted = exc
    _signal_process(process, process_group_id, kill=True)
    try:
        recovered = _wait_until(
            process, process_group_id=process_group_id,
            deadline=_deadline_after(clock, recovery_timeout_s),
            poll_interval_s=poll_interval_s, clock=clock, sleep=sleep,
        )
    except BaseException as exc:  # noqa: BLE001
        if interrupted is None:
            interrupted = exc
        recovered = False
    if interrupted is not None:
        raise interrupted
    return recovered


def _remove_result_file(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _safe_poll(process: Any) -> int | None:
    try:
        return process.poll()
    except Exception:  # noqa: BLE001 - poll 不能は未終了として扱う
        return None


def _default_spawn(command: Sequence[str], **kwargs: Any) -> Any:
    return subprocess.Popen(list(command), **kwargs)


def run_supervised_condition(
    *,
    run_id: str,
    command: Sequence[str],
    batch: int,
    workers: int,
    result_path: str | os.PathLike[str],
    timeout_s: float,
    terminate_grace_s: float,
    recovery_timeout_s: float,
    poll_interval_s: float,
    cancel_checker: Callable[[], bool] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
    spawn: Callable[..., Any] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> SupervisionResult:
    """条件1件を子プロセスで監督し、結果ファイル経由で結果を回収する。

    - ``run_id`` と条件（batch/workers）を環境変数と結果ファイルの両方で照合する。
      ``run_id`` は実行者が一意に発行し、``result_path`` は同時実行で共有しない
      排他パスとする契約。
    - 結果は ``result_path`` の通常ファイルだけで受け取り、標準出力・標準エラーは
      使わない（DEVNULL へ捨てる）。symlink・FIFO・デバイス・上限超過・重複 JSON
      キー・非 UTF-8 は採用しない。``result_path`` は開始時に絶対パス化する。
    - ``shell=False`` で起動し、補助プロセスは作らない。子は孫プロセスを作らない
      契約。``spawn`` は start_new_session / shell / env / cwd / stdin/stdout/stderr
      の kwargs を遵守する契約とし、子生成後に例外を投げる場合は spawn 側が子を
      後始末する（監督者はハンドルを受け取れないため後始末できない）。
    - POSIX では spawn 時にプロセスグループを捕捉し（pgid == pid の場合だけ採用。
      カスタム spawn が kwargs を無視して pgid が一致しない場合はグループ信号を
      使わず直接プロセスのみを終了し、problems に明記する）、タイムアウト／
      キャンセル時はグループへ SIGTERM → grace 後 SIGKILL を行い、リーダー終了後も
      グループ残存を確認する。正常終了でもグループが残存していれば終了させたうえで
      invalid（不採用）にする。このグループ検査は捕捉したプロセスグループに残る
      子孫だけが対象で、孫が setsid/setpgid でグループを離脱した場合は検出できない
      （そのような孫が残っていても ok になり得る）。監督者が subreaper の場合、
      死んだ孫がゾンビとしてグループに残り killpg(pgid, 0) が成功し続けて
      grace+recovery を使い切ることがある（fail-safe 側で孤児化はしない）。
      Windows は直接の子の terminate/kill のみで、孫プロセスを含むツリー終了は
      保証しない。
    - 起動前に同じパスにある古い結果ファイルを削除し、古い実行の結果を採用しない。
    - 条件単位タイムアウトとキャンセルでは子（POSIX はグループ）を終了させ、
      回収できない場合は problems に明記する。時計が NaN/無限大を返す場合も
      タイムアウト側へ倒して無限待ちしない。
    - spawn 後の例外（KeyboardInterrupt を含む）でも子を止め、結果ファイルを
      削除してから例外を再送出する。
    - ``env`` を指定した場合は環境を丸ごと置換する（``os.environ`` は継承しない）。
      ``run_id`` / 結果パス / 条件の環境変数は上書き付与する。
    - 数値はすべて引数で受け、有限正数・整数範囲を検証する（既定値なし）。
    """
    if not _clean_string(run_id):
        raise ValueError("run_id must be a non-empty UTF-8 string")
    condition = SweepCondition(batch, workers)
    timeout = _validate_positive_number(timeout_s, "timeout_s")
    grace = _validate_positive_number(terminate_grace_s, "terminate_grace_s")
    recovery = _validate_positive_number(recovery_timeout_s, "recovery_timeout_s")
    poll_interval = _validate_positive_number(poll_interval_s, "poll_interval_s")
    if isinstance(command, (str, bytes)) or not isinstance(command, Sequence):
        raise ValueError("command must be a sequence of strings")  # noqa: TRY004
    try:
        command_list = list(command)
    except Exception:  # noqa: BLE001 - 列挙できない command は不正
        raise ValueError("command must be a non-empty sequence of non-empty strings") from None
    if not command_list or not all(_clean_string(part) for part in command_list):
        raise ValueError("command must be a non-empty sequence of non-empty strings")
    if not isinstance(result_path, (str, os.PathLike)):
        raise ValueError("result_path must be a path")  # noqa: TRY004
    if isinstance(result_path, str) and not result_path:
        raise ValueError("result_path must not be empty")
    raw_result_path = Path(result_path)
    if not raw_result_path.name or raw_result_path.name in (".", ".."):
        raise ValueError("result_path must name a result file")
    result_file = raw_result_path.parent.resolve() / raw_result_path.name
    if cwd is not None and not isinstance(cwd, (str, os.PathLike)):
        raise ValueError("cwd must be a path or None")
    env_copy: dict[str, str] | None = None
    if env is not None:
        if not isinstance(env, Mapping):
            raise ValueError("env must be a mapping of strings to strings")
        try:
            env_items = list(env.items())
            env_copy = {}
            for key, value in env_items:
                if not isinstance(key, str) or not isinstance(value, str):
                    raise ValueError(  # noqa: TRY004
                        "env must be a mapping of strings to strings")
                env_copy[key] = value
        except ValueError:
            raise
        except Exception:  # noqa: BLE001 - 読めない Mapping は不正
            raise ValueError("env must be a mapping of strings to strings") from None
    if spawn is not None and not callable(spawn):
        raise ValueError("spawn must be callable or None")
    if cancel_checker is not None and not callable(cancel_checker):
        raise ValueError("cancel_checker must be callable or None")
    if not callable(clock) or not callable(sleep):
        raise ValueError("clock and sleep must be callable")  # noqa: TRY004

    def _cancelled() -> bool:
        if cancel_checker is None:
            return False
        try:
            return bool(cancel_checker())
        except Exception:  # noqa: BLE001 - 判定不能なキャンセルは安全側（キャンセル）
            return True

    stale_cleanup_failed = False
    if result_file.is_symlink() or result_file.exists():
        try:
            result_file.unlink()
        except OSError:
            stale_cleanup_failed = True
    if _cancelled():
        _remove_result_file(result_file)
        return SupervisionResult(
            run_id=run_id, batch=condition.batch, workers=condition.workers,
            status="cancelled", payload=None, problems=("cancelled",),
            returncode=None, recovered=True, pid=None)
    if stale_cleanup_failed:
        return SupervisionResult(
            run_id=run_id, batch=condition.batch, workers=condition.workers,
            status="invalid", payload=None,
            problems=("stale result file could not be cleared",),
            returncode=None, recovered=True, pid=None)

    child_env = dict(os.environ if env_copy is None else env_copy)
    child_env[_ENV_RUN_ID] = run_id
    child_env[_ENV_RESULT_PATH] = str(result_file)
    child_env[_ENV_BATCH] = str(condition.batch)
    child_env[_ENV_WORKERS] = str(condition.workers)
    spawn_kwargs: dict[str, Any] = {
        "env": child_env,
        "cwd": str(cwd) if cwd is not None else None,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "shell": False,
    }
    if os.name == "posix":
        spawn_kwargs["start_new_session"] = True
    elif hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
        spawn_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    spawn_fn = _default_spawn if spawn is None else spawn
    try:
        process = spawn_fn(command_list, **spawn_kwargs)
    except Exception as exc:  # noqa: BLE001 - 起動失敗は条件の失敗として返す
        return SupervisionResult(
            run_id=run_id, batch=condition.batch, workers=condition.workers,
            status="invalid", payload=None,
            problems=(f"spawn failed: {type(exc).__name__}",),
            returncode=None, recovered=True, pid=None)

    process_group_id, group_problem = _process_group_id(process)
    process_pid = _pid_of(process)

    def _with_group_problem(problems: tuple[str, ...] | list[str]) -> tuple[str, ...]:
        values = list(problems)
        if group_problem:
            values.append(group_problem)
        return tuple(values)

    try:
        start_now = _safe_now(clock)
        deadline = None if start_now is None else start_now + timeout
        while True:
            if _cancelled():
                recovered = _stop_process(
                    process, process_group_id=process_group_id,
                    terminate_grace_s=grace, recovery_timeout_s=recovery,
                    poll_interval_s=poll_interval, clock=clock, sleep=sleep)
                _remove_result_file(result_file)
                problems = ["cancelled"]
                if not recovered:
                    problems.append("process did not exit within the recovery bound")
                return SupervisionResult(
                    run_id=run_id, batch=condition.batch, workers=condition.workers,
                    status="cancelled", payload=None,
                    problems=_with_group_problem(problems),
                    returncode=_safe_poll(process),
                    recovered=recovered and group_problem is None, pid=process_pid)
            returncode = _safe_poll(process)
            if returncode is not None:
                break
            now = _safe_now(clock)
            if deadline is None or now is None or now >= deadline:
                recovered = _stop_process(
                    process, process_group_id=process_group_id,
                    terminate_grace_s=grace, recovery_timeout_s=recovery,
                    poll_interval_s=poll_interval, clock=clock, sleep=sleep)
                _remove_result_file(result_file)
                problems = ["condition timed out"]
                if not recovered:
                    problems.append("process did not exit within the recovery bound")
                return SupervisionResult(
                    run_id=run_id, batch=condition.batch, workers=condition.workers,
                    status="timeout", payload=None,
                    problems=_with_group_problem(problems),
                    returncode=_safe_poll(process) if recovered else None,
                    recovered=recovered and group_problem is None, pid=process_pid)
            sleep(min(poll_interval, max(0.0, deadline - now)))

        if _cancelled():
            recovered = _stop_process(
                process, process_group_id=process_group_id,
                terminate_grace_s=grace, recovery_timeout_s=recovery,
                poll_interval_s=poll_interval, clock=clock, sleep=sleep)
            _remove_result_file(result_file)
            problems = ["cancelled"]
            if not recovered:
                problems.append("process did not exit within the recovery bound")
            return SupervisionResult(
                run_id=run_id, batch=condition.batch, workers=condition.workers,
                status="cancelled", payload=None,
                problems=_with_group_problem(problems),
                returncode=returncode,
                recovered=recovered and group_problem is None, pid=process_pid)

        if _group_alive(process_group_id):
            recovered = _stop_process(
                process, process_group_id=process_group_id,
                terminate_grace_s=grace, recovery_timeout_s=recovery,
                poll_interval_s=poll_interval, clock=clock, sleep=sleep)
            _remove_result_file(result_file)
            problems = ["descendant processes remained after the child exited"]
            if not recovered:
                problems.append("descendant processes did not exit within the recovery bound")
            return SupervisionResult(
                run_id=run_id, batch=condition.batch, workers=condition.workers,
                status="invalid", payload=None,
                problems=_with_group_problem(problems),
                returncode=returncode,
                recovered=recovered and group_problem is None, pid=process_pid)

        raw_payload, read_problems = _read_result_file(result_file)
        if read_problems:
            return SupervisionResult(
                run_id=run_id, batch=condition.batch, workers=condition.workers,
                status="invalid", payload=None,
                problems=_with_group_problem(read_problems),
                returncode=returncode, recovered=group_problem is None,
                pid=process_pid)
        payload_problems = supervision_payload_problems(
            raw_payload, run_id=run_id, batch=condition.batch,
            workers=condition.workers)
        if payload_problems:
            return SupervisionResult(
                run_id=run_id, batch=condition.batch, workers=condition.workers,
                status="invalid", payload=None,
                problems=_with_group_problem(payload_problems),
                returncode=returncode, recovered=group_problem is None,
                pid=process_pid)
        assert isinstance(raw_payload, dict)
        child_status = raw_payload.get("status")
        if child_status == "failed":
            error = raw_payload.get("error")
            base_problems = (error,) if isinstance(error, str) and error else ()
            return SupervisionResult(
                run_id=run_id, batch=condition.batch, workers=condition.workers,
                status="failed", payload=raw_payload,
                problems=_with_group_problem(base_problems),
                returncode=returncode, recovered=group_problem is None,
                pid=process_pid)
        if returncode != 0:
            return SupervisionResult(
                run_id=run_id, batch=condition.batch, workers=condition.workers,
                status="invalid", payload=None,
                problems=_with_group_problem([f"child exited with code {returncode}"]),
                returncode=returncode, recovered=group_problem is None,
                pid=process_pid)
        return SupervisionResult(
            run_id=run_id, batch=condition.batch, workers=condition.workers,
            status="ok", payload=raw_payload,
            problems=_with_group_problem([]),
            returncode=returncode, recovered=group_problem is None,
            pid=process_pid)
    except BaseException:
        try:
            _stop_process(
                process, process_group_id=process_group_id,
                terminate_grace_s=grace, recovery_timeout_s=recovery,
                poll_interval_s=poll_interval, clock=clock, sleep=sleep)
        except BaseException:  # noqa: BLE001, S110 - 後始末の失敗より元の例外を優先
            pass
        _remove_result_file(result_file)
        raise


def _condition_result(
    condition: SweepCondition,
    outcome: Any,
) -> tuple[str, CalibrationSample | None, tuple[str, ...]]:
    """測定実行体の戻り値を (ok/failed/cancelled/aborted, サンプル, problems) に正規化する。"""
    if isinstance(outcome, SupervisionResult):
        if outcome.status == "cancelled":
            return "cancelled", None, outcome.problems or ("cancelled",)
        if outcome.recovered is not True:
            return "aborted", None, outcome.problems or ("process was not recovered",)
        if (outcome.status == "ok" and outcome.adopted
                and _is_int(outcome.returncode) and outcome.returncode == 0
                and _as_int(outcome.batch) == condition.batch
                and _as_int(outcome.workers) == condition.workers
                and isinstance(outcome.payload, Mapping)):
            payload_problems = supervision_payload_problems(
                outcome.payload, run_id=outcome.run_id,
                batch=condition.batch, workers=condition.workers)
            if not payload_problems:
                throughput = _as_positive_float(outcome.payload.get("throughput"))
                if throughput is not None:
                    return "ok", CalibrationSample(
                        batch=condition.batch, workers=condition.workers,
                        throughput=throughput), ()
        return "failed", CalibrationSample(
            batch=condition.batch, workers=condition.workers, failed=True), outcome.problems

    if isinstance(outcome, CalibrationSample):
        if (_as_int(outcome.batch) != condition.batch
                or _as_int(outcome.workers) != condition.workers):
            return "failed", CalibrationSample(
                batch=condition.batch, workers=condition.workers, failed=True), ()
        try:
            failed_value = outcome.failed
        except Exception:  # noqa: BLE001 - 敵対的サンプルも失敗側へ
            failed_value = None
        failed = failed_value if isinstance(failed_value, bool) else True
        try:
            throughput = _as_positive_float(outcome.throughput)
        except Exception:  # noqa: BLE001
            throughput = None
        if failed or throughput is None:
            return "failed", CalibrationSample(
                batch=condition.batch, workers=condition.workers, failed=True), ()
        return "ok", CalibrationSample(
            batch=condition.batch, workers=condition.workers,
            throughput=throughput), ()

    if isinstance(outcome, Mapping):
        try:
            items = list(outcome.items())
            data: dict[Any, Any] = {}
            for key, value in items:
                if key in data:
                    return "failed", CalibrationSample(
                        batch=condition.batch, workers=condition.workers, failed=True), ()
                data[key] = value
        except Exception:  # noqa: BLE001
            return "failed", CalibrationSample(
                batch=condition.batch, workers=condition.workers, failed=True), ()
        raw_failed = data.get("failed", False)
        failed = raw_failed if isinstance(raw_failed, bool) else True
        if failed:
            return "failed", CalibrationSample(
                batch=condition.batch, workers=condition.workers, failed=True), ()
        if any(key not in _ALLOWED_MEASUREMENT_KEYS for key in data):
            return "failed", CalibrationSample(
                batch=condition.batch, workers=condition.workers, failed=True), ()
        if "error" in data and data.get("error") is not None:
            return "failed", CalibrationSample(
                batch=condition.batch, workers=condition.workers, failed=True), ()
        outcome_batch = _as_int(data.get("batch", condition.batch))
        outcome_workers = _as_int(data.get("workers", condition.workers))
        if outcome_batch != condition.batch or outcome_workers != condition.workers:
            return "failed", CalibrationSample(
                batch=condition.batch, workers=condition.workers, failed=True), ()
        throughput = _as_positive_float(data.get("throughput"))
        if throughput is None:
            return "failed", CalibrationSample(
                batch=condition.batch, workers=condition.workers, failed=True), ()
        return "ok", CalibrationSample(
            batch=condition.batch, workers=condition.workers,
            throughput=throughput), ()

    return "failed", CalibrationSample(
        batch=condition.batch, workers=condition.workers, failed=True), ()


def _sweep_conditions(
    *,
    batch_step: int,
    workers_step: int,
    batch_ceiling: int,
    workers_ceiling: int,
    max_batch: int | None,
    fixed_batch_dim: int | None,
) -> list[SweepCondition]:
    if fixed_batch_dim is not None:
        if fixed_batch_dim > batch_ceiling:
            batches: list[int] = []
        else:
            batches = [fixed_batch_dim]
    else:
        limit = batch_ceiling
        if max_batch is not None:
            limit = min(limit, max_batch)
        batches = list(range(1, min(limit, 64) + 1, batch_step))
    workers = list(range(1, min(workers_ceiling, 16) + 1, workers_step))
    conditions = [
        SweepCondition(batch=batch, workers=worker)
        for batch in batches for worker in workers
    ]
    conditions.sort(key=lambda c: (c.batch * c.workers, c.batch, c.workers))
    return conditions


def run_calibration_sweep(
    *,
    measure: Callable[[SweepCondition], Any],
    context: CalibrationContext,
    material_source: Any,
    batch_step: int,
    workers_step: int,
    batch_ceiling: int,
    workers_ceiling: int,
    budget_s: float,
    knee_fraction: float,
    max_batch: int | None = None,
    fixed_batch_dim: int | None = None,
    composition: str = "measured",
    full_verification: bool = False,
    cancel_checker: Callable[[], bool] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> SweepResult:
    """小さな条件から掃引し、膝点選択と保存判定まで行うオーケストレーション。

    測定の実行は ``measure(condition)``（呼び出し側の callable）だけで行い、
    材料の取得・構成・検証は行わない。``measure`` は ``CalibrationSample``、
    ``SupervisionResult``、または ``batch``/``workers``/``throughput``/``failed``/
    ``error`` を持つ Mapping を返す。``failed`` は bool のみ受理し（非 bool は
    失敗）、``error`` はキー自体は受理するが非 None（空文字を含む）なら失敗と
    する。

    - 条件は batch/workers を 1 から刻みで昇順（batch*workers, batch, workers）に
      並べ、大きい条件から測ったり上限へ跳んだりしない。
    - 失敗条件（例外・失敗結果・タイムアウト・不正結果）とその条件以上
      （batch/workers の両方が同じか大きい）を候補から外し、残りで継続する。
    - ``budget_s`` を超えたら判定不能として payload を返さない（保存しない）。
    - 選択後、``make_calibration_payload`` と ``calibration_save_problems`` の
      保存ゲートを通した payload だけを返す。合成構成は全体確認がないと保存せず、
      安全側採用（safe_fallback）は全体確認より優先して保存可否を判定する。
    - ``cancel_checker`` や測定のキャンセル結果では payload を返さない。
    - ``material_source`` は保存結果の材料出所区分（文字列）または
      ``CalibrationMaterial`` 等の ``material_source`` 属性を持つ材料インターフェース。
      生成テストチャートは ``"synthetic"``、実画像抽出は ``"original"`` に対応し、
      保存 payload の ``material_source`` と ``context.material_source`` の照合に
      そのまま使われる。
    - 数値はすべて引数で受け、値域を検証する（既定値なし）。
    """
    if not callable(measure):
        raise ValueError("measure must be callable")  # noqa: TRY004
    if not isinstance(context, CalibrationContext):
        raise ValueError("context must be a CalibrationContext")  # noqa: TRY004
    if not isinstance(material_source, str):
        material_source = getattr(material_source, "material_source", None)
    if material_source not in CALIBRATION_MATERIAL_SOURCES:
        raise ValueError("material_source is not a known category")
    if composition not in CALIBRATION_COMPOSITIONS:
        raise ValueError("composition is not a known value")
    if not isinstance(full_verification, bool):
        raise ValueError("full_verification must be a boolean")  # noqa: TRY004
    if cancel_checker is not None and not callable(cancel_checker):
        raise ValueError("cancel_checker must be callable or None")
    if not callable(clock):
        raise ValueError("clock must be callable")  # noqa: TRY004

    batch_step_value = _validate_positive_int(batch_step, "batch_step")
    workers_step_value = _validate_positive_int(workers_step, "workers_step")
    batch_ceiling_value = _validate_positive_int(batch_ceiling, "batch_ceiling", maximum=64)
    workers_ceiling_value = _validate_positive_int(
        workers_ceiling, "workers_ceiling", maximum=16)
    if batch_step_value > batch_ceiling_value:
        raise ValueError("batch_step must not exceed batch_ceiling")
    if workers_step_value > workers_ceiling_value:
        raise ValueError("workers_step must not exceed workers_ceiling")
    budget = _validate_positive_number(budget_s, "budget_s")
    fraction = _validate_fraction(knee_fraction)
    max_batch_value = None
    if max_batch is not None:
        max_batch_value = _validate_positive_int(max_batch, "max_batch")
    fixed_dim_value = None
    if fixed_batch_dim is not None:
        fixed_dim_value = _validate_positive_int(fixed_batch_dim, "fixed_batch_dim", maximum=64)

    effective_fixed_dim = fixed_dim_value
    if effective_fixed_dim is None:
        effective_fixed_dim = context.fixed_batch_dim

    # 文脈と材料区分の整合を、測定を始める前に較正コアの検証で確かめる。
    probe_batch = effective_fixed_dim if effective_fixed_dim is not None else 1
    probe = make_calibration_payload(
        app=context.app,
        model_identity=context.model_identity,
        effective_provider=context.effective_provider,
        onnx_threads=context.onnx_threads,
        material_source=material_source,
        batch=probe_batch,
        workers=1,
        composition="measured",
        full_verification=False,
    )
    probe_problems = calibration_payload_problems(probe, context=context)
    if probe_problems:
        raise ValueError("invalid calibration context: " + "; ".join(probe_problems))

    max_candidates = [value for value in (max_batch_value, context.max_batch)
                      if value is not None]
    effective_max_batch = min(max_candidates) if max_candidates else None

    conditions = _sweep_conditions(
        batch_step=batch_step_value,
        workers_step=workers_step_value,
        batch_ceiling=batch_ceiling_value,
        workers_ceiling=workers_ceiling_value,
        max_batch=effective_max_batch,
        fixed_batch_dim=effective_fixed_dim,
    )

    def _cancelled() -> bool:
        if cancel_checker is None:
            return False
        try:
            return bool(cancel_checker())
        except Exception:  # noqa: BLE001 - 判定不能は安全側（キャンセル）
            return True

    def _budget_exceeded(start_time: float | None) -> bool:
        if start_time is None:
            return True
        now = _safe_now(clock)
        if now is None:
            return True
        return now - start_time > budget

    def _cancelled_result(samples: list[CalibrationSample],
                          measured: list[tuple[int, int]],
                          skipped: list[tuple[int, int]],
                          problems: tuple[str, ...]) -> SweepResult:
        return SweepResult(
            status="cancelled",
            reason="cancelled",
            selection=CalibrationSelection(values=None, reason="undetermined"),
            samples=tuple(samples),
            measured=tuple(measured),
            skipped=tuple(skipped),
            payload=None,
            problems=problems,
        )

    start = _safe_now(clock)
    samples: list[CalibrationSample] = []
    measured: list[tuple[int, int]] = []
    skipped: list[tuple[int, int]] = []
    failed_conditions: list[tuple[int, int]] = []

    for condition in conditions:
        if _cancelled():
            return _cancelled_result(samples, measured, skipped, ("cancelled",))
        if _budget_exceeded(start):
            return SweepResult(
                status="undetermined",
                reason="budget_exceeded",
                selection=CalibrationSelection(values=None, reason="undetermined"),
                samples=tuple(samples),
                measured=tuple(measured),
                skipped=tuple(skipped),
                payload=None,
                problems=("budget exceeded",),
                budget_exceeded=True,
            )
        if any(condition.batch >= fb and condition.workers >= fw
               for fb, fw in failed_conditions):
            skipped.append((condition.batch, condition.workers))
            continue
        measured.append((condition.batch, condition.workers))
        try:
            outcome = measure(condition)
        except Exception:  # noqa: BLE001 - 測定失敗は条件の失敗として継続
            outcome = None
        if _budget_exceeded(start):
            return SweepResult(
                status="undetermined",
                reason="budget_exceeded",
                selection=CalibrationSelection(values=None, reason="undetermined"),
                samples=tuple(samples),
                measured=tuple(measured),
                skipped=tuple(skipped),
                payload=None,
                problems=("budget exceeded",),
                budget_exceeded=True,
            )
        if _cancelled():
            return _cancelled_result(samples, measured, skipped, ("cancelled",))
        try:
            state, sample, measurement_problems = _condition_result(condition, outcome)
        except Exception:  # noqa: BLE001 - 敵対的な測定結果も失敗として継続
            state, sample, measurement_problems = "failed", CalibrationSample(
                batch=condition.batch, workers=condition.workers, failed=True), ()
        if state == "cancelled":
            return _cancelled_result(
                samples, measured, skipped, measurement_problems or ("cancelled",))
        if state == "aborted":
            return SweepResult(
                status="undetermined",
                reason="unrecovered_process",
                selection=CalibrationSelection(values=None, reason="undetermined"),
                samples=tuple(samples),
                measured=tuple(measured),
                skipped=tuple(skipped),
                payload=None,
                problems=measurement_problems or ("process was not recovered",),
            )
        assert sample is not None
        samples.append(sample)
        if state != "ok":
            failed_conditions.append((condition.batch, condition.workers))

    selection = select_calibration(
        samples,
        knee_fraction=fraction,
        max_batch=effective_max_batch,
        fixed_batch_dim=effective_fixed_dim,
    )
    if selection.values is None:
        reason = "no_candidates" if not samples else selection.reason
        return SweepResult(
            status="undetermined",
            reason=reason,
            selection=selection,
            samples=tuple(samples),
            measured=tuple(measured),
            skipped=tuple(skipped),
            payload=None,
        )

    selected = selection.values
    assert selected is not None
    selected_batch = selected.batch
    selected_workers = selected.workers
    if selected_batch is None or selected_workers is None:
        return SweepResult(
            status="undetermined",
            reason="no_selection",
            selection=selection,
            samples=tuple(samples),
            measured=tuple(measured),
            skipped=tuple(skipped),
            payload=None,
        )
    try:
        payload = make_calibration_payload(
            app=context.app,
            model_identity=context.model_identity,
            effective_provider=context.effective_provider,
            onnx_threads=context.onnx_threads,
            material_source=material_source,
            batch=selected_batch,
            workers=selected_workers,
            composition=composition,
            full_verification=full_verification,
        )
    except ValueError as exc:
        return SweepResult(
            status="rejected",
            reason="invalid_payload",
            selection=CalibrationSelection(values=None, reason="not_saveable"),
            samples=tuple(samples),
            measured=tuple(measured),
            skipped=tuple(skipped),
            payload=None,
            problems=(str(exc),),
        )
    save_problems = calibration_save_problems(payload, context=context)
    if save_problems:
        return SweepResult(
            status="rejected",
            reason="not_saveable",
            selection=CalibrationSelection(values=None, reason="not_saveable"),
            samples=tuple(samples),
            measured=tuple(measured),
            skipped=tuple(skipped),
            payload=None,
            problems=tuple(save_problems),
        )
    return SweepResult(
        status="ok",
        reason="knee",
        selection=selection,
        samples=tuple(samples),
        measured=tuple(measured),
        skipped=tuple(skipped),
        payload=payload,
    )
