"""較正の子プロセス監督と掃引オーケストレーションのテスト。

実子プロセスを使うテストは最小限（1件）にし、監督プロトコルと掃引規則の大半は
偽のプロセス・偽の時計・偽の実行体で固定する。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import tagger_engine
from tagger_engine import (
    SUPERVISION_SCHEMA_VERSION,
    CalibrationContext,
    CalibrationSample,
    CalibrationSelection,
    SupervisionResult,
    SweepCondition,
    SweepResult,
    run_calibration_sweep,
    run_supervised_condition,
    supervision_payload_problems,
    write_supervision_result,
)
from tagger_engine import calibration_sweep as sweep_module

ROOT = Path(__file__).resolve().parent.parent

ENV_RUN_ID = "TAGGER_ENGINE_CALIBRATION_RUN_ID"
ENV_RESULT_PATH = "TAGGER_ENGINE_CALIBRATION_RESULT_PATH"
ENV_BATCH = "TAGGER_ENGINE_CALIBRATION_BATCH"
ENV_WORKERS = "TAGGER_ENGINE_CALIBRATION_WORKERS"


def _context(**overrides: Any) -> CalibrationContext:
    values: dict[str, Any] = {
        "app": "app-a",
        "model_identity": "model-1:weights-1:tags-1",
        "effective_provider": "CPUExecutionProvider",
        "onnx_threads": 0,
        "max_batch": 16,
        "fixed_batch_dim": None,
        "material_source": "original",
    }
    values.update(overrides)
    return CalibrationContext(**values)


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += max(0.0, seconds)


class _FakeProcess:
    def __init__(
        self,
        *,
        exit_after_polls: int | None = 1,
        returncode: int = 0,
        ignore_terminate: bool = False,
        ignore_kill: bool = False,
        pid: int | None = None,
    ) -> None:
        self.exit_after_polls = exit_after_polls
        self.returncode = returncode
        self.ignore_terminate = ignore_terminate
        self.ignore_kill = ignore_kill
        self.alive = True
        self.polls = 0
        self.terminate_calls = 0
        self.kill_calls = 0
        self.poll_exception = False
        self.pid = pid

    def poll(self) -> int | None:
        if self.poll_exception:
            raise RuntimeError("poll exploded")
        self.polls += 1
        if (
            self.alive
            and self.exit_after_polls is not None
            and self.polls >= self.exit_after_polls
        ):
            self.alive = False
        return None if self.alive else self.returncode

    def terminate(self) -> None:
        self.terminate_calls += 1
        if not self.ignore_terminate:
            self.alive = False
            self.returncode = -15

    def kill(self) -> None:
        self.kill_calls += 1
        if not self.ignore_kill:
            self.alive = False
            self.returncode = -9


def _spawn_recording(
    records: list[dict[str, Any]],
    *,
    process: _FakeProcess | None = None,
    payload: dict[str, Any] | None = None,
    raw_text: str | None = None,
):
    def spawn(command: Any, **kwargs: Any) -> Any:
        records.append({"command": list(command), "kwargs": kwargs})
        result_path = Path(kwargs["env"][ENV_RESULT_PATH])
        if raw_text is not None:
            result_path.write_text(raw_text, encoding="utf-8")
        elif payload is not None:
            result_path.write_text(json.dumps(payload), encoding="utf-8")
        return process if process is not None else _FakeProcess()

    return spawn


def _result_payload(
    *,
    run_id: str = "run-1",
    batch: int = 2,
    workers: int = 1,
    complete: Any = True,
    status: str = "ok",
    throughput: Any = 42.0,
    error: Any = None,
    schema_version: Any = SUPERVISION_SCHEMA_VERSION,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": schema_version,
        "run_id": run_id,
        "batch": batch,
        "workers": workers,
        "complete": complete,
        "status": status,
        "throughput": throughput,
    }
    if error is not None:
        payload["error"] = error
    return payload


def _supervise(
    tmp_path: Path,
    *,
    spawn: Any,
    run_id: str = "run-1",
    batch: int = 2,
    workers: int = 1,
    clock: _Clock | None = None,
    cancel_checker: Any = None,
    timeout_s: float = 5.0,
    terminate_grace_s: float = 1.0,
    recovery_timeout_s: float = 1.0,
    poll_interval_s: float = 0.25,
    result_name: str = "result.json",
) -> SupervisionResult:
    clock = clock or _Clock()
    return run_supervised_condition(
        run_id=run_id,
        command=["fake-child"],
        batch=batch,
        workers=workers,
        result_path=tmp_path / result_name,
        timeout_s=timeout_s,
        terminate_grace_s=terminate_grace_s,
        recovery_timeout_s=recovery_timeout_s,
        poll_interval_s=poll_interval_s,
        cancel_checker=cancel_checker,
        spawn=spawn,
        clock=clock.time,
        sleep=clock.sleep,
    )


# --- 公開面と副作用 ---------------------------------------------------------

def test_supervision_names_are_reexported_and_import_has_no_side_effects(tmp_path):
    names = (
        "SUPERVISION_SCHEMA_VERSION", "SweepCondition", "SweepResult",
        "SupervisionResult", "supervision_payload_problems",
        "write_supervision_result", "run_supervised_condition",
        "run_calibration_sweep",
    )
    for name in names:
        assert hasattr(tagger_engine, name), name
        assert getattr(tagger_engine, name) is getattr(sweep_module, name)
        assert name in tagger_engine.__all__
    assert SUPERVISION_SCHEMA_VERSION == 1

    code = (
        "import sys\n"
        "import tagger_engine\n"
        "import tagger_engine.calibration_sweep\n"
        "print('onnxruntime' in sys.modules)\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(tmp_path), env=env,
        capture_output=True, text=True, encoding="utf-8", timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("False")
    assert list(tmp_path.iterdir()) == []


# --- 子プロセス監督 ---------------------------------------------------------

def test_supervisor_adopts_complete_result_file_with_matching_ids(tmp_path):
    records: list[dict[str, Any]] = []

    def spawn(command: Any, **kwargs: Any) -> Any:
        records.append({"command": list(command), "kwargs": kwargs})
        env = kwargs["env"]
        write_supervision_result(
            env[ENV_RESULT_PATH],
            run_id=env[ENV_RUN_ID],
            batch=int(env[ENV_BATCH]),
            workers=int(env[ENV_WORKERS]),
            status="ok",
            throughput=123.5,
        )
        return _FakeProcess()

    result = _supervise(tmp_path, spawn=spawn)
    assert result.status == "ok"
    assert result.adopted is True
    assert result.failed is False
    assert result.payload is not None
    assert result.payload["throughput"] == 123.5
    assert result.run_id == "run-1"
    assert result.batch == 2
    assert result.workers == 1
    assert result.returncode == 0

    assert len(records) == 1
    kwargs = records[0]["kwargs"]
    assert records[0]["command"] == ["fake-child"]
    assert kwargs["shell"] is False
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["stdout"] is subprocess.DEVNULL
    assert kwargs["stderr"] is subprocess.DEVNULL
    assert kwargs["env"][ENV_RUN_ID] == "run-1"
    assert kwargs["env"][ENV_RESULT_PATH] == str(tmp_path / "result.json")
    assert kwargs["env"][ENV_BATCH] == "2"
    assert kwargs["env"][ENV_WORKERS] == "1"
    if os.name == "posix":
        assert kwargs["start_new_session"] is True


@pytest.mark.parametrize("case", [
    "partial_complete_false", "missing_complete", "truncated_json", "empty_file",
    "missing_file", "run_id_mismatch", "batch_mismatch", "workers_mismatch",
    "future_schema", "unknown_key",
])
def test_supervisor_rejects_partial_mismatched_and_invalid_results(tmp_path, case):
    payload = _result_payload()
    raw_text: str | None = None
    write_payload = True
    if case == "partial_complete_false":
        payload = _result_payload(complete=False)
    elif case == "missing_complete":
        payload.pop("complete")
    elif case == "truncated_json":
        raw_text = '{"run_id":"run-1","complete":'
        write_payload = False
    elif case == "empty_file":
        raw_text = ""
        write_payload = False
    elif case == "missing_file":
        write_payload = False
    elif case == "run_id_mismatch":
        payload = _result_payload(run_id="other-run")
    elif case == "batch_mismatch":
        payload = _result_payload(batch=3)
    elif case == "workers_mismatch":
        payload = _result_payload(workers=2)
    elif case == "future_schema":
        payload = _result_payload(schema_version=SUPERVISION_SCHEMA_VERSION + 1)
    elif case == "unknown_key":
        payload = dict(_result_payload(), extra="x")
    records: list[dict[str, Any]] = []
    spawn = _spawn_recording(
        records,
        payload=payload if write_payload else None,
        raw_text=raw_text,
    )
    result = _supervise(tmp_path, spawn=spawn)
    assert result.adopted is False
    assert result.payload is None
    assert result.status == "invalid"
    assert result.failed is True
    assert result.problems
    for problem in result.problems:
        problem.encode("utf-8")


def test_supervisor_clears_stale_result_file_before_spawn(tmp_path):
    result_path = tmp_path / "result.json"
    write_supervision_result(
        result_path, run_id="old-run", batch=2, workers=1,
        status="ok", throughput=999.0)
    records: list[dict[str, Any]] = []

    def spawn(command: Any, **kwargs: Any) -> Any:
        records.append({"kwargs": kwargs})
        assert not Path(kwargs["env"][ENV_RESULT_PATH]).exists()
        return _FakeProcess()

    result = _supervise(tmp_path, spawn=spawn)
    assert result.adopted is False
    assert result.payload is None
    assert result.status == "invalid"
    assert "missing" in " ".join(result.problems).lower()
    assert len(records) == 1


def test_supervisor_rejects_nonzero_exit_and_adopts_only_child_failure_status(tmp_path):
    records: list[dict[str, Any]] = []
    spawn_ok_nonzero = _spawn_recording(
        records, process=_FakeProcess(returncode=1), payload=_result_payload())
    nonzero = _supervise(tmp_path, spawn=spawn_ok_nonzero)
    assert nonzero.status == "invalid"
    assert nonzero.adopted is False
    assert nonzero.payload is None
    assert "1" in " ".join(nonzero.problems)

    spawn_failed = _spawn_recording(
        records,
        process=_FakeProcess(returncode=0),
        payload=_result_payload(status="failed", throughput=None, error="OOM"),
    )
    failed = _supervise(tmp_path, spawn=spawn_failed)
    assert failed.status == "failed"
    assert failed.failed is True
    assert failed.adopted is False
    assert failed.payload is not None
    assert failed.problems == ("OOM",)


def test_supervisor_spawn_failure_and_poll_failure_do_not_leak(tmp_path):
    def bad_spawn(command: Any, **kwargs: Any) -> Any:
        raise OSError("cannot spawn")

    bad = _supervise(tmp_path, spawn=bad_spawn)
    assert bad.status == "invalid"
    assert bad.adopted is False
    assert bad.payload is None
    assert "OSError" in " ".join(bad.problems)

    process = _FakeProcess(exit_after_polls=None, ignore_terminate=True, ignore_kill=True)
    process.poll_exception = True
    clock = _Clock()
    records: list[dict[str, Any]] = []
    spawn = _spawn_recording(records, process=process)
    result = _supervise(
        tmp_path, spawn=spawn, clock=clock,
        timeout_s=0.5, terminate_grace_s=0.5, recovery_timeout_s=0.5, poll_interval_s=0.25)
    assert result.status == "timeout"
    assert result.adopted is False
    assert clock.now <= 1.5 + 1e-9


def test_supervisor_timeout_terminates_child_and_removes_partial_result(tmp_path):
    process = _FakeProcess(exit_after_polls=None)
    records: list[dict[str, Any]] = []
    clock = _Clock()
    spawn = _spawn_recording(
        records, process=process,
        raw_text='{"run_id":"run-1","complete":')
    result = _supervise(
        tmp_path, spawn=spawn, clock=clock,
        timeout_s=1.0, terminate_grace_s=0.5, recovery_timeout_s=0.5, poll_interval_s=0.25)
    assert result.status == "timeout"
    assert result.failed is True
    assert result.adopted is False
    assert result.payload is None
    assert "timed out" in " ".join(result.problems)
    assert process.terminate_calls == 1
    assert process.kill_calls == 0
    assert clock.now <= 1.5 + 1e-9
    assert not (tmp_path / "result.json").exists()


def test_supervisor_unreapable_child_respects_recovery_bound(tmp_path):
    process = _FakeProcess(
        exit_after_polls=None, ignore_terminate=True, ignore_kill=True)
    records: list[dict[str, Any]] = []
    clock = _Clock()
    spawn = _spawn_recording(records, process=process)
    result = _supervise(
        tmp_path, spawn=spawn, clock=clock,
        timeout_s=0.5, terminate_grace_s=0.5, recovery_timeout_s=0.5, poll_interval_s=0.25)
    assert result.status == "timeout"
    assert result.adopted is False
    assert result.payload is None
    assert result.returncode is None
    assert process.terminate_calls == 1
    assert process.kill_calls == 1
    assert any("recovery bound" in problem for problem in result.problems)
    # timeout + grace + recovery を待ち続けない（sleep は有限回で終わる）。
    assert clock.now <= 1.5 + 0.25 + 1e-9
    assert len(clock.sleeps) <= 8


def test_supervisor_cancel_terminates_child_and_discards_result(tmp_path):
    records: list[dict[str, Any]] = []
    process = _FakeProcess(exit_after_polls=None)
    clock = _Clock()
    spawn = _spawn_recording(records, process=process, payload=_result_payload())
    result = _supervise(
        tmp_path, spawn=spawn, clock=clock,
        cancel_checker=lambda: clock.now >= 0.5,
        timeout_s=5.0, terminate_grace_s=0.5, recovery_timeout_s=0.5,
        poll_interval_s=0.25)
    assert result.status == "cancelled"
    assert result.adopted is False
    assert result.payload is None
    assert process.terminate_calls == 1
    assert not (tmp_path / "result.json").exists()

    # 起動前キャンセルは子を起動しない。
    records.clear()

    def should_not_spawn(command: Any, **kwargs: Any) -> Any:
        records.append({"command": command})
        return _FakeProcess()

    before = _supervise(
        tmp_path, spawn=should_not_spawn, cancel_checker=lambda: True)
    assert before.status == "cancelled"
    assert before.payload is None
    assert records == []


def test_write_supervision_result_is_validated_and_atomic(tmp_path):
    target = tmp_path / "nested" / "result.json"
    written = write_supervision_result(
        target, run_id="run-1", batch=2, workers=1, status="ok", throughput=3.5)
    assert written == target
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == SUPERVISION_SCHEMA_VERSION
    assert loaded["run_id"] == "run-1"
    assert loaded["complete"] is True
    assert supervision_payload_problems(
        loaded, run_id="run-1", batch=2, workers=1) == []
    assert [p.name for p in target.parent.iterdir()] == ["result.json"]

    invalid_target = tmp_path / "invalid.json"
    for kwargs in (
        {"run_id": "", "batch": 2, "workers": 1, "status": "ok", "throughput": 1.0},
        {"run_id": "r", "batch": 0, "workers": 1, "status": "ok", "throughput": 1.0},
        {"run_id": "r", "batch": 2, "workers": 17, "status": "ok", "throughput": 1.0},
        {"run_id": "r", "batch": 2, "workers": 1, "status": "weird", "throughput": 1.0},
        {"run_id": "r", "batch": 2, "workers": 1, "status": "ok", "throughput": float("nan")},
        {"run_id": "r", "batch": 2, "workers": 1, "status": "failed", "throughput": 1.0},
    ):
        with pytest.raises(ValueError):
            write_supervision_result(invalid_target, **kwargs)
    assert not invalid_target.exists()


def test_supervision_payload_problems_rejects_bad_values():
    good = _result_payload()
    assert supervision_payload_problems(good, run_id="run-1", batch=2, workers=1) == []
    assert supervision_payload_problems(None)
    for bad in (
        _result_payload(schema_version=2),
        _result_payload(schema_version=True),
        _result_payload(run_id="\ud800"),
        _result_payload(batch=0),
        _result_payload(workers=17),
        _result_payload(complete=1),
        _result_payload(throughput=True),
        _result_payload(throughput=10**400),
        _result_payload(status="failed", throughput=1.0),
        _result_payload(error=3),
        dict(good, extra="x"),
    ):
        problems = supervision_payload_problems(bad, run_id="run-1", batch=2, workers=1)
        assert problems, bad
        for problem in problems:
            problem.encode("utf-8")


def test_supervisor_real_child_process_writes_only_result_file(tmp_path):
    code = (
        "import json, os, pathlib, sys\n"
        "sys.stdout.write('not-json-output\\n')\n"
        "sys.stderr.write('not-json-error\\n')\n"
        "path = pathlib.Path(os.environ['TAGGER_ENGINE_CALIBRATION_RESULT_PATH'])\n"
        "payload = {\n"
        "    'schema_version': 1,\n"
        "    'run_id': os.environ['TAGGER_ENGINE_CALIBRATION_RUN_ID'],\n"
        "    'batch': int(os.environ['TAGGER_ENGINE_CALIBRATION_BATCH']),\n"
        "    'workers': int(os.environ['TAGGER_ENGINE_CALIBRATION_WORKERS']),\n"
        "    'complete': True,\n"
        "    'status': 'ok',\n"
        "    'throughput': 42.0,\n"
        "}\n"
        "tmp = path.with_suffix('.tmp')\n"
        "tmp.write_text(json.dumps(payload), encoding='utf-8')\n"
        "os.replace(tmp, path)\n"
    )
    result = run_supervised_condition(
        run_id="real-run-1",
        command=[sys.executable, "-c", code],
        batch=2,
        workers=1,
        result_path=tmp_path / "result.json",
        timeout_s=30.0,
        terminate_grace_s=1.0,
        recovery_timeout_s=1.0,
        poll_interval_s=0.05,
    )
    assert result.status == "ok"
    assert result.adopted is True
    assert result.payload is not None
    assert result.payload["throughput"] == 42.0
    assert result.returncode == 0
    assert result.problems == ()
    assert result.recovered is True


# --- 掃引オーケストレーション -----------------------------------------------

def _sweep(
    measure: Any,
    *,
    clock: Any = None,
    context: CalibrationContext | None = None,
    **overrides: Any,
) -> SweepResult:
    clock = clock or _Clock()
    clock_fn = clock if callable(clock) else clock.time
    kwargs: dict[str, Any] = {
        "measure": measure,
        "context": context or _context(),
        "material_source": "original",
        "batch_step": 1,
        "workers_step": 1,
        "batch_ceiling": 2,
        "workers_ceiling": 2,
        "budget_s": 120.0,
        "knee_fraction": 0.8,
        "clock": clock_fn,
    }
    kwargs.update(overrides)
    return run_calibration_sweep(**kwargs)


def test_sweep_measures_ascending_from_smallest_and_never_jumps_to_ceiling():
    calls: list[tuple[int, int]] = []

    def measure(condition: SweepCondition) -> CalibrationSample:
        calls.append((condition.batch, condition.workers))
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers,
            throughput=float(condition.batch * condition.workers * 10))

    result = _sweep(
        measure, batch_ceiling=4, workers_ceiling=2, knee_fraction=1.0)
    assert result.status == "ok"
    assert calls[0] == (1, 1)
    keys = [(b * w, b, w) for b, w in calls]
    assert keys == sorted(keys)
    assert calls[0] != (4, 2)
    # 上限へ跳ぶ（いきなり最大条件を測る）掃引ではない。
    assert calls.index((2, 1)) < calls.index((4, 1))
    assert result.selection.values is not None


@pytest.mark.parametrize("failure_kind", ["exception", "sample_failed", "timeout", "invalid", "mapping_failed"])
def test_sweep_prunes_failed_condition_and_above_then_continues(failure_kind):
    calls: list[tuple[int, int]] = []

    def measure(condition: SweepCondition) -> Any:
        calls.append((condition.batch, condition.workers))
        if (condition.batch, condition.workers) == (2, 1):
            if failure_kind == "exception":
                raise RuntimeError("measure failed")
            if failure_kind == "sample_failed":
                return CalibrationSample(batch=2, workers=1, failed=True)
            if failure_kind == "timeout":
                return SupervisionResult(
                    run_id="r", batch=2, workers=1, status="timeout",
                    payload=None, problems=("condition timed out",))
            if failure_kind == "invalid":
                return SupervisionResult(
                    run_id="r", batch=2, workers=1, status="invalid",
                    payload=None, problems=("bad result",))
            return {"batch": 2, "workers": 1, "failed": "true", "error": "OOM"}
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers,
            throughput=float(condition.batch * 10 + condition.workers))

    result = _sweep(
        measure, batch_ceiling=3, workers_ceiling=3, knee_fraction=0.5)
    assert (2, 1) in calls
    # (2,1) の失敗で batch>=2 かつ workers>=1 の条件は測定せず除外される。
    assert (3, 1) not in calls
    assert (2, 2) not in calls
    assert (3, 2) not in calls
    # 劣位でない (1,3) は残って継続する。
    assert (1, 3) in calls
    failed_samples = [s for s in result.samples if s.failed]
    assert [(s.batch, s.workers) for s in failed_samples] == [(2, 1)]
    assert (2, 1) not in result.skipped  # 失敗条件自身は測定済みで skipped ではない
    assert (3, 1) in result.skipped
    assert (2, 2) in result.skipped
    assert (1, 3) not in result.skipped


def test_sweep_budget_exceeded_is_undetermined_and_returns_no_payload():
    clock = _Clock()
    calls: list[tuple[int, int]] = []

    def measure(condition: SweepCondition) -> CalibrationSample:
        calls.append((condition.batch, condition.workers))
        clock.now += 6.0
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers,
            throughput=float(condition.batch * 10 + condition.workers))

    result = _sweep(
        measure, clock=clock, batch_ceiling=3, workers_ceiling=1,
        budget_s=10.0, knee_fraction=0.5)
    assert result.status == "undetermined"
    assert result.reason == "budget_exceeded"
    assert result.budget_exceeded is True
    assert result.payload is None
    assert result.adopted is False
    assert result.selection.values is None
    assert len(calls) == 2
    assert result.measured == ((1, 1), (2, 1))
    assert len(result.samples) == 1  # 2回目の結果は予算超過のため未採用


def test_sweep_cancel_checker_and_supervision_cancel_return_no_payload():
    calls: list[tuple[int, int]] = []

    def measure(condition: SweepCondition) -> CalibrationSample:
        calls.append((condition.batch, condition.workers))
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers, throughput=10.0)

    before = _sweep(measure, cancel_checker=lambda: True)
    assert before.status == "cancelled"
    assert before.payload is None
    assert before.adopted is False
    assert calls == []

    calls.clear()
    state = {"count": 0}

    def measure_once(condition: SweepCondition) -> CalibrationSample:
        calls.append((condition.batch, condition.workers))
        state["count"] += 1
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers, throughput=10.0)

    during = _sweep(measure_once, cancel_checker=lambda: state["count"] >= 1)
    assert during.status == "cancelled"
    assert during.payload is None
    assert len(calls) == 1

    calls.clear()
    cancelled_measure = lambda condition: SupervisionResult(
        run_id="r", batch=condition.batch, workers=condition.workers,
        status="cancelled", payload=None, problems=("cancelled",))
    from_result = _sweep(cancelled_measure)
    assert from_result.status == "cancelled"
    assert from_result.payload is None


def test_sweep_accepts_calibration_sample_mapping_and_supervision_result():
    def measure(condition: SweepCondition) -> Any:
        throughput = float(condition.batch * 100 + condition.workers)
        if (condition.batch, condition.workers) == (1, 1):
            return CalibrationSample(batch=1, workers=1, throughput=throughput)
        if (condition.batch, condition.workers) == (1, 2):
            return {"batch": 1, "workers": 2, "throughput": throughput}
        return SupervisionResult(
            run_id="r", batch=condition.batch, workers=condition.workers,
            status="ok",
            payload=_result_payload(
                run_id="r", batch=condition.batch, workers=condition.workers,
                throughput=throughput),
            returncode=0,
        )

    result = _sweep(
        measure, batch_ceiling=2, workers_ceiling=2, knee_fraction=1.0)
    assert result.status == "ok"
    assert len(result.samples) == 4
    for sample in result.samples:
        assert sample.throughput == float(sample.batch * 100 + sample.workers)


@pytest.mark.parametrize("bad_outcome", [
    None,
    "nonsense",
    CalibrationSample(batch=9, workers=1, throughput=10.0),
    CalibrationSample(batch=1, workers=1, throughput=None),
    CalibrationSample(batch=1, workers=1, throughput=float("nan")),
    CalibrationSample(batch=1, workers=1, throughput=0.0),
    {"batch": 1, "workers": 1, "throughput": 10.0, "unknown": 1},
    {"batch": 1, "workers": 1, "throughput": 10.0, "batch_note": "x"},
    {"batch": 1, "workers": 1, "throughput": True},
    {"batch": 2, "workers": 1, "throughput": 10.0},
    SupervisionResult(
        run_id="r", batch=1, workers=1, status="ok", payload=None),
    SupervisionResult(
        run_id="r", batch=1, workers=1, status="ok",
        payload=_result_payload(batch=2, workers=1)),
    SupervisionResult(
        run_id="r", batch=1, workers=1, status="invalid",
        payload=None, problems=("bad",)),
])
def test_sweep_invalid_measure_results_are_failed_and_not_adopted(bad_outcome):
    calls: list[tuple[int, int]] = []

    def measure(condition: SweepCondition) -> Any:
        calls.append((condition.batch, condition.workers))
        return bad_outcome

    result = _sweep(measure, batch_ceiling=1, workers_ceiling=1)
    assert result.status == "undetermined"
    assert result.payload is None
    assert result.adopted is False
    assert calls == [(1, 1)]
    assert result.samples and result.samples[0].failed is True


def test_sweep_payload_save_gate_and_composition_rules():
    def measure(condition: SweepCondition) -> CalibrationSample:
        # (1,1)=10, (2,1)=100 -> knee_fraction 0.5 で (2,1) が選ばれる。
        throughput = 10.0 if (condition.batch, condition.workers) == (1, 1) else 100.0
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers, throughput=throughput)

    measured = _sweep(
        measure, batch_ceiling=2, workers_ceiling=1, knee_fraction=0.5)
    assert measured.status == "ok"
    assert measured.adopted is True
    assert measured.selection.values is not None
    assert measured.selection.values.batch == 2
    assert measured.selection.values.workers == 1
    assert measured.payload is not None
    assert measured.payload["composition"] == "measured"
    assert measured.payload["batch"] == 2
    assert measured.payload["workers"] == 1
    assert tagger_engine.calibration_save_problems(
        measured.payload, context=_context()) == []

    synthetic_unverified = _sweep(
        measure, batch_ceiling=2, workers_ceiling=1, knee_fraction=0.5,
        composition="synthetic", full_verification=False)
    assert synthetic_unverified.status == "rejected"
    assert synthetic_unverified.payload is None
    assert synthetic_unverified.adopted is False
    assert any("full_verification" in p for p in synthetic_unverified.problems)

    synthetic_verified = _sweep(
        measure, batch_ceiling=2, workers_ceiling=1, knee_fraction=0.5,
        composition="synthetic", full_verification=True)
    assert synthetic_verified.status == "ok"
    assert synthetic_verified.payload is not None
    assert synthetic_verified.payload["full_verification"] is True

    def safe_only(condition: SweepCondition) -> CalibrationSample:
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers, throughput=100.0)

    safe = _sweep(
        safe_only, batch_ceiling=1, workers_ceiling=1,
        composition="safe_fallback", full_verification=False)
    assert safe.status == "ok"
    assert safe.payload is not None
    assert safe.payload["composition"] == "safe_fallback"
    assert safe.payload["batch"] == 1
    assert safe.payload["workers"] == 1

    safe_not_candidate = _sweep(
        measure, batch_ceiling=2, workers_ceiling=1, knee_fraction=0.5,
        composition="safe_fallback", full_verification=False)
    assert safe_not_candidate.status == "rejected"
    assert safe_not_candidate.payload is None
    assert safe_not_candidate.problems


def test_sweep_failure_pruning_and_no_candidates_return_no_payload():
    def always_fail(condition: SweepCondition) -> CalibrationSample:
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers, failed=True)

    result = _sweep(always_fail, batch_ceiling=2, workers_ceiling=2)
    assert result.status == "undetermined"
    assert result.payload is None
    assert result.adopted is False
    # (1,1) の失敗が全条件を支配するので測定は (1,1) の1回だけ。
    assert result.measured == ((1, 1),)
    assert (2, 1) in result.skipped
    assert (1, 2) in result.skipped
    assert (2, 2) in result.skipped


def test_sweep_respects_max_batch_and_fixed_batch_dimension():
    calls: list[tuple[int, int]] = []

    def measure(condition: SweepCondition) -> CalibrationSample:
        calls.append((condition.batch, condition.workers))
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers, throughput=10.0)

    _sweep(
        measure, batch_ceiling=4, workers_ceiling=1, max_batch=2,
        knee_fraction=1.0)
    assert calls == [(1, 1), (2, 1)]

    calls.clear()
    fixed_context = _context(max_batch=2, fixed_batch_dim=4)
    result = _sweep(
        measure, context=fixed_context, batch_ceiling=4, workers_ceiling=1,
        knee_fraction=1.0)
    assert calls == [(4, 1)]
    assert result.status == "ok"
    assert result.payload is not None
    assert result.payload["batch"] == 4

    calls.clear()
    beyond_ceiling = _sweep(
        measure, context=_context(fixed_batch_dim=8), batch_ceiling=4,
        workers_ceiling=1, knee_fraction=1.0)
    assert calls == []
    assert beyond_ceiling.status == "undetermined"
    assert beyond_ceiling.payload is None


@pytest.mark.parametrize("overrides", [
    {"batch_step": 0}, {"batch_step": -1}, {"batch_step": True}, {"batch_step": 1.5},
    {"workers_step": 0}, {"workers_step": True},
    {"batch_ceiling": 0}, {"batch_ceiling": 65}, {"batch_ceiling": False},
    {"workers_ceiling": 0}, {"workers_ceiling": 17},
    {"budget_s": 0}, {"budget_s": -1}, {"budget_s": float("nan")},
    {"budget_s": float("inf")}, {"budget_s": True}, {"budget_s": "120"},
    {"knee_fraction": 0}, {"knee_fraction": 1.1}, {"knee_fraction": float("nan")},
    {"knee_fraction": True}, {"knee_fraction": 10**400},
    {"max_batch": 0}, {"max_batch": True}, {"fixed_batch_dim": 0},
    {"fixed_batch_dim": 65}, {"fixed_batch_dim": False},
    {"material_source": "bogus"}, {"composition": "bogus"},
    {"full_verification": 1}, {"context": {"app": "a"}},
    {"measure": None}, {"cancel_checker": 3},
])
def test_sweep_validates_arguments_before_measuring(overrides):
    calls: list[tuple[int, int]] = []

    def measure(condition: SweepCondition) -> CalibrationSample:
        calls.append((condition.batch, condition.workers))
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers, throughput=10.0)

    kwargs: dict[str, Any] = {
        "measure": measure,
        "context": _context(),
        "material_source": "original",
        "batch_step": 1,
        "workers_step": 1,
        "batch_ceiling": 2,
        "workers_ceiling": 1,
        "budget_s": 120.0,
        "knee_fraction": 0.5,
    }
    kwargs.update(overrides)
    with pytest.raises(ValueError):
        run_calibration_sweep(**kwargs)
    assert calls == []


def test_sweep_condition_validates_range():
    assert SweepCondition(batch=1, workers=1) == SweepCondition(batch=1, workers=1)
    for bad in ((0, 1), (65, 1), (1, 0), (1, 17), (True, 1), (1, False)):
        with pytest.raises(ValueError):
            SweepCondition(batch=bad[0], workers=bad[1])


def test_sweep_response_types_have_pinned_shapes():
    selection = CalibrationSelection(values=None, reason="undetermined")
    sweep_result = SweepResult(status="undetermined", reason="none", selection=selection)
    assert sweep_result.adopted is False
    assert sweep_result.payload is None
    supervision = SupervisionResult(
        run_id="r", batch=1, workers=1, status="cancelled", payload=None)
    assert supervision.adopted is False
    assert supervision.failed is False
    timeout = SupervisionResult(
        run_id="r", batch=1, workers=1, status="timeout", payload=None)
    assert timeout.failed is True
    assert timeout.adopted is False


# --- レビュー指摘（P1/P2/P3）の回帰テスト -----------------------------------

def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_pid_gone(pid: int, timeout: float = 3.0) -> bool:
    import time as _time
    deadline = _time.monotonic() + timeout
    while _time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        # ゾンビは消滅扱い（PID1 の回収待ち）。
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8") as handle:
                fields = handle.read().split()
            if len(fields) > 2 and fields[2] == "Z":
                return True
        except OSError:
            return True
        _time.sleep(0.05)
    return not _pid_alive(pid)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process group test")
def test_supervisor_timeout_kills_sigterm_ignoring_grandchild(tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    result_path = tmp_path / "result.json"
    code = (
        "import os, pathlib, signal, subprocess, sys, time\n"
        "gc = subprocess.Popen([sys.executable, '-c', "
        "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
        "pathlib.Path(os.environ['GC_PID_FILE']).write_text(str(gc.pid), encoding='utf-8')\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "time.sleep(60)\n"
    )
    env = dict(os.environ)
    env["GC_PID_FILE"] = str(pid_file)
    result = run_supervised_condition(
        run_id="grandchild-timeout",
        command=[sys.executable, "-c", code],
        batch=1,
        workers=1,
        result_path=result_path,
        timeout_s=1.5,
        terminate_grace_s=0.3,
        recovery_timeout_s=1.0,
        poll_interval_s=0.05,
        env=env,
    )
    assert result.status == "timeout"
    assert result.adopted is False
    assert result.payload is None
    assert result.recovered is True
    assert result.pid is not None
    assert not result_path.exists()
    assert pid_file.exists()
    grandchild_pid = int(pid_file.read_text(encoding="utf-8"))
    assert _wait_pid_gone(grandchild_pid), "grandchild survived timeout cleanup"


@pytest.mark.skipif(os.name != "posix", reason="POSIX process group test")
def test_supervisor_kills_leftover_grandchild_after_normal_exit(tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    result_path = tmp_path / "result.json"
    code = (
        "import json, os, pathlib, subprocess, sys\n"
        "gc = subprocess.Popen([sys.executable, '-c', "
        "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
        "pathlib.Path(os.environ['GC_PID_FILE']).write_text(str(gc.pid), encoding='utf-8')\n"
        "path = pathlib.Path(os.environ['TAGGER_ENGINE_CALIBRATION_RESULT_PATH'])\n"
        "payload = {\n"
        "    'schema_version': 1,\n"
        "    'run_id': os.environ['TAGGER_ENGINE_CALIBRATION_RUN_ID'],\n"
        "    'batch': int(os.environ['TAGGER_ENGINE_CALIBRATION_BATCH']),\n"
        "    'workers': int(os.environ['TAGGER_ENGINE_CALIBRATION_WORKERS']),\n"
        "    'complete': True, 'status': 'ok', 'throughput': 12.0,\n"
        "}\n"
        "path.write_text(json.dumps(payload), encoding='utf-8')\n"
    )
    env = dict(os.environ)
    env["GC_PID_FILE"] = str(pid_file)
    result = run_supervised_condition(
        run_id="grandchild-normal-exit",
        command=[sys.executable, "-c", code],
        batch=1,
        workers=1,
        result_path=result_path,
        timeout_s=10.0,
        terminate_grace_s=0.3,
        recovery_timeout_s=1.0,
        poll_interval_s=0.05,
        env=env,
    )
    assert result.status == "invalid"
    assert result.adopted is False
    assert result.payload is None
    assert result.recovered is True
    assert any("descendant" in p for p in result.problems)
    assert not result_path.exists()
    grandchild_pid = int(pid_file.read_text(encoding="utf-8"))
    assert _wait_pid_gone(grandchild_pid), "grandchild survived normal-exit cleanup"


def test_supervisor_keyboard_interrupt_stops_child_and_reraises(tmp_path):
    result_path = tmp_path / "result.json"
    records: list[dict[str, Any]] = []
    process = _FakeProcess(
        exit_after_polls=None, ignore_terminate=True, ignore_kill=True, pid=777)
    clock = _Clock()

    def spawn(command: Any, **kwargs: Any) -> Any:
        records.append({"kwargs": kwargs})
        Path(kwargs["env"][ENV_RESULT_PATH]).write_text("partial", encoding="utf-8")
        return process

    def sleep(seconds: float) -> None:
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        run_supervised_condition(
            run_id="ki-run",
            command=["fake-child"],
            batch=1,
            workers=1,
            result_path=result_path,
            timeout_s=5.0,
            terminate_grace_s=0.5,
            recovery_timeout_s=0.5,
            poll_interval_s=0.25,
            spawn=spawn,
            clock=clock.time,
            sleep=sleep,
        )
    assert process.terminate_calls >= 1
    assert process.kill_calls >= 1
    assert not result_path.exists()


def test_supervisor_clock_nan_and_exception_do_not_wait_forever(tmp_path):
    for clock in (lambda: float("nan"), lambda: float("inf")):
        process = _FakeProcess(
            exit_after_polls=None, ignore_terminate=True, ignore_kill=True, pid=555)
        records: list[dict[str, Any]] = []
        spawn = _spawn_recording(records, process=process)
        clock_obj = _Clock()
        result = run_supervised_condition(
            run_id="nan-clock",
            command=["fake-child"],
            batch=1,
            workers=1,
            result_path=tmp_path / "result.json",
            timeout_s=1.0,
            terminate_grace_s=0.5,
            recovery_timeout_s=0.5,
            poll_interval_s=0.25,
            spawn=spawn,
            clock=clock,
            sleep=clock_obj.sleep,
        )
        assert result.status == "timeout"
        assert result.adopted is False
        assert result.recovered is False
        assert process.terminate_calls >= 1
        assert process.kill_calls >= 1
        assert len(clock_obj.sleeps) <= 2

    def raising_clock() -> float:
        raise RuntimeError("clock failed")

    process = _FakeProcess(exit_after_polls=None, ignore_terminate=True, ignore_kill=True)
    records = []
    spawn = _spawn_recording(records, process=process)
    result = run_supervised_condition(
        run_id="raising-clock",
        command=["fake-child"],
        batch=1,
        workers=1,
        result_path=tmp_path / "result2.json",
        timeout_s=1.0,
        terminate_grace_s=0.5,
        recovery_timeout_s=0.5,
        poll_interval_s=0.25,
        spawn=spawn,
        clock=raising_clock,
        sleep=_Clock().sleep,
    )
    assert result.status == "timeout"
    assert result.adopted is False
    assert result.recovered is False
    assert process.terminate_calls >= 1
    assert process.kill_calls >= 1


def test_sweep_rejects_error_bearing_ok_results_and_nonzero_returncode(tmp_path):
    # (a) mapping with non-empty error and no failed flag is a failure.
    def error_mapping(condition: SweepCondition) -> Any:
        return {"batch": condition.batch, "workers": condition.workers,
                "throughput": 10.0, "error": "OOM"}

    mapping_result = _sweep(error_mapping, batch_ceiling=1, workers_ceiling=1)
    assert mapping_result.status == "undetermined"
    assert mapping_result.payload is None
    assert mapping_result.samples and mapping_result.samples[0].failed is True

    # (b) supervision payload with status ok and error is invalid.
    ok_with_error = _result_payload(error="OOM")
    assert supervision_payload_problems(
        ok_with_error, run_id="run-1", batch=2, workers=1)
    records: list[dict[str, Any]] = []
    spawn = _spawn_recording(records, payload=ok_with_error)
    supervised = _supervise(tmp_path, spawn=spawn)
    assert supervised.status == "invalid"
    assert supervised.adopted is False
    assert supervised.payload is None

    # (c) SupervisionResult with returncode != 0 (or None) is not adopted.
    for returncode in (1, None):
        def bad_returncode(condition: SweepCondition, rc: int | None = returncode) -> SupervisionResult:
            return SupervisionResult(
                run_id="r", batch=condition.batch, workers=condition.workers,
                status="ok",
                payload=_result_payload(
                    run_id="r", batch=condition.batch, workers=condition.workers,
                    throughput=10.0),
                returncode=rc,
            )
        sweep_result = _sweep(bad_returncode, batch_ceiling=1, workers_ceiling=1)
        assert sweep_result.status == "undetermined"
        assert sweep_result.payload is None
        assert sweep_result.samples and sweep_result.samples[0].failed is True


def test_sweep_max_batch_argument_only_tightens_context_cap():
    calls: list[tuple[int, int]] = []

    def measure(condition: SweepCondition) -> CalibrationSample:
        calls.append((condition.batch, condition.workers))
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers, throughput=10.0)

    result = _sweep(
        measure, context=_context(max_batch=2), batch_ceiling=4,
        workers_ceiling=1, max_batch=64, knee_fraction=1.0)
    assert calls == [(1, 1), (2, 1)]
    assert result.status == "ok"
    assert result.payload is not None
    assert result.payload["batch"] <= 2


@pytest.mark.skipif(os.name == "nt" or not hasattr(os, "mkfifo"), reason="POSIX FIFO test")
def test_supervisor_rejects_fifo_result_without_blocking(tmp_path):
    result_path = tmp_path / "result.json"

    def spawn(command: Any, **kwargs: Any) -> Any:
        os.mkfifo(kwargs["env"][ENV_RESULT_PATH])
        return _FakeProcess()

    result = run_supervised_condition(
        run_id="fifo-run",
        command=["fake-child"],
        batch=1,
        workers=1,
        result_path=result_path,
        timeout_s=2.0,
        terminate_grace_s=0.5,
        recovery_timeout_s=0.5,
        poll_interval_s=0.05,
        spawn=spawn,
    )
    assert result.status == "invalid"
    assert result.adopted is False
    assert result.payload is None
    assert any("regular file" in problem for problem in result.problems)


@pytest.mark.skipif(not Path("/dev/zero").exists(), reason="needs /dev/zero")
def test_supervisor_rejects_symlink_device_result(tmp_path):
    def symlink_spawn(command: Any, **kwargs: Any) -> Any:
        os.symlink("/dev/zero", kwargs["env"][ENV_RESULT_PATH])
        return _FakeProcess()

    symlinked = run_supervised_condition(
        run_id="symlink-run", command=["fake-child"], batch=1, workers=1,
        result_path=tmp_path / "symlink.json", timeout_s=2.0,
        terminate_grace_s=0.5, recovery_timeout_s=0.5, poll_interval_s=0.05,
        spawn=symlink_spawn)
    assert symlinked.status == "invalid"
    assert symlinked.adopted is False
    assert symlinked.payload is None


def test_supervisor_rejects_oversized_result_any_platform(tmp_path):
    oversized_path = tmp_path / "oversized.json"

    def oversized_spawn(command: Any, **kwargs: Any) -> Any:
        Path(kwargs["env"][ENV_RESULT_PATH]).write_bytes(
            b"{" + b" " * (sweep_module.MAX_SUPERVISION_RESULT_BYTES + 1) + b"}")
        return _FakeProcess()

    oversized = run_supervised_condition(
        run_id="big-run", command=["fake-child"], batch=1, workers=1,
        result_path=oversized_path, timeout_s=2.0,
        terminate_grace_s=0.5, recovery_timeout_s=0.5, poll_interval_s=0.05,
        spawn=oversized_spawn)
    assert oversized.status == "invalid"
    assert oversized.adopted is False
    assert oversized.payload is None
    assert any("too large" in problem for problem in oversized.problems)


def test_supervisor_cancel_recovery_failure_is_reported_with_pid(tmp_path):
    process = _FakeProcess(
        exit_after_polls=None, ignore_terminate=True, ignore_kill=True, pid=4321)
    records: list[dict[str, Any]] = []
    clock = _Clock()
    spawn = _spawn_recording(records, process=process, payload=_result_payload())
    result = run_supervised_condition(
        run_id="cancel-unrecovered",
        command=["fake-child"],
        batch=2,
        workers=1,
        result_path=tmp_path / "result.json",
        timeout_s=10.0,
        terminate_grace_s=0.5,
        recovery_timeout_s=0.5,
        poll_interval_s=0.25,
        cancel_checker=lambda: clock.now >= 0.25,
        spawn=spawn,
        clock=clock.time,
        sleep=clock.sleep,
    )
    assert result.status == "cancelled"
    assert result.adopted is False
    assert result.payload is None
    assert result.recovered is False
    assert result.pid == 4321
    assert any("recovery bound" in problem for problem in result.problems)
    assert process.terminate_calls >= 1
    assert process.kill_calls >= 1
    assert not (tmp_path / "result.json").exists()


def test_supervisor_validation_errors_before_spawn(tmp_path):
    calls: list[Any] = []

    def spawn(command: Any, **kwargs: Any) -> Any:
        calls.append(command)
        return _FakeProcess()

    base: dict[str, Any] = {
        "run_id": "run-1",
        "command": ["fake-child"],
        "batch": 1,
        "workers": 1,
        "result_path": tmp_path / "result.json",
        "timeout_s": 1.0,
        "terminate_grace_s": 0.5,
        "recovery_timeout_s": 0.5,
        "poll_interval_s": 0.25,
        "spawn": spawn,
    }
    cases = [
        {"timeout_s": 0}, {"timeout_s": -1}, {"timeout_s": float("nan")},
        {"timeout_s": float("inf")}, {"timeout_s": True}, {"timeout_s": "1"},
        {"terminate_grace_s": 0}, {"terminate_grace_s": float("nan")},
        {"recovery_timeout_s": 0}, {"recovery_timeout_s": float("inf")},
        {"poll_interval_s": 0}, {"poll_interval_s": float("nan")},
        {"poll_interval_s": True},
        {"run_id": ""}, {"run_id": "\ud800"},
        {"command": "python"}, {"command": []}, {"command": [""]},
        {"env": {"A": 1}}, {"env": ["x"]}, {"result_path": ""},
        {"spawn": 3}, {"cancel_checker": 3}, {"clock": 3}, {"sleep": "x"},
    ]
    for override in cases:
        kwargs = dict(base)
        kwargs.update(override)
        with pytest.raises(ValueError):
            run_supervised_condition(**kwargs)
    assert calls == []


def test_sweep_step_grid_ceiling_and_step_validation():
    calls: list[tuple[int, int]] = []

    def measure(condition: SweepCondition) -> CalibrationSample:
        calls.append((condition.batch, condition.workers))
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers, throughput=10.0)

    # 刻み2・天井4では 1,3 のみ（4 は格子に届かないが天井は上限として扱う）。
    result = _sweep(
        measure, batch_step=2, workers_step=2, batch_ceiling=4,
        workers_ceiling=4, knee_fraction=1.0)
    assert sorted(calls) == [(1, 1), (1, 3), (3, 1), (3, 3)]
    assert result.status == "ok"
    calls.clear()
    with pytest.raises(ValueError):
        _sweep(measure, batch_step=5, batch_ceiling=4)
    with pytest.raises(ValueError):
        _sweep(measure, workers_step=5, workers_ceiling=4)
    assert calls == []


def test_sweep_pruning_final_selection_and_payload_are_asserted():
    calls: list[tuple[int, int]] = []

    def measure(condition: SweepCondition) -> Any:
        calls.append((condition.batch, condition.workers))
        if (condition.batch, condition.workers) == (2, 1):
            return {"batch": 2, "workers": 1, "failed": True}
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers,
            throughput=float(condition.batch * 10 + condition.workers))

    result = _sweep(
        measure, batch_ceiling=3, workers_ceiling=3, knee_fraction=0.5)
    assert result.status == "ok"
    assert result.adopted is True
    assert result.selection.values is not None
    assert (result.selection.values.batch, result.selection.values.workers) == (1, 1)
    assert result.payload is not None
    assert result.payload["batch"] == 1
    assert result.payload["workers"] == 1
    assert (2, 1) in calls
    assert (3, 1) not in calls
    assert (1, 3) in calls


def test_supervisor_timeout_discards_complete_result_file(tmp_path):
    process = _FakeProcess(exit_after_polls=None)
    records: list[dict[str, Any]] = []
    clock = _Clock()
    spawn = _spawn_recording(records, process=process, payload=_result_payload())
    result = _supervise(
        tmp_path, spawn=spawn, clock=clock, timeout_s=0.5,
        terminate_grace_s=0.25, recovery_timeout_s=0.25, poll_interval_s=0.25)
    assert result.status == "timeout"
    assert result.adopted is False
    assert result.payload is None
    assert not (tmp_path / "result.json").exists()


def test_supervisor_cancel_checker_exception_and_cancel_after_exit(tmp_path):
    calls: list[Any] = []

    def spawn(command: Any, **kwargs: Any) -> Any:
        calls.append(command)
        return _FakeProcess()

    def raising_cancel() -> bool:
        raise RuntimeError("cancel check failed")

    result = _supervise(
        tmp_path, spawn=spawn, cancel_checker=raising_cancel)
    assert result.status == "cancelled"
    assert result.payload is None
    assert calls == []

    process = _FakeProcess()
    records: list[dict[str, Any]] = []
    spawn2 = _spawn_recording(records, process=process, payload=_result_payload())
    state = {"checks": 0}

    def cancel_after_exit() -> bool:
        state["checks"] += 1
        return state["checks"] >= 3

    exited = _supervise(
        tmp_path, spawn=spawn2, cancel_checker=cancel_after_exit)
    assert exited.status == "cancelled"
    assert exited.payload is None
    assert exited.adopted is False
    assert not (tmp_path / "result.json").exists()


def test_supervisor_stale_cleanup_failure_is_invalid(tmp_path):
    result_path = tmp_path / "result.json"
    result_path.mkdir()
    calls: list[Any] = []

    def spawn(command: Any, **kwargs: Any) -> Any:
        calls.append(command)
        return _FakeProcess()

    result = _supervise(tmp_path, spawn=spawn)
    assert result.status == "invalid"
    assert result.payload is None
    assert result.adopted is False
    assert calls == []
    assert any("stale" in problem for problem in result.problems)


def test_sweep_budget_boundary_and_pre_measure_check():
    clock = _Clock()
    calls: list[tuple[int, int]] = []

    def measure(condition: SweepCondition) -> CalibrationSample:
        calls.append((condition.batch, condition.workers))
        clock.now += 5.0
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers,
            throughput=float(condition.batch * 10 + condition.workers))

    # 経過 == budget は超過ではない。2回目で超過し payload を返さない。
    result = _sweep(
        measure, clock=clock, batch_ceiling=2, workers_ceiling=1,
        budget_s=5.0, knee_fraction=0.5)
    assert result.status == "undetermined"
    assert result.reason == "budget_exceeded"
    assert result.budget_exceeded is True
    assert result.payload is None
    assert calls == [(1, 1), (2, 1)]
    assert len(result.samples) == 1

    # 測定前の予算判定: cancel_checker の副作用で時計が進み超過する。
    clock2 = _Clock()
    calls2: list[tuple[int, int]] = []

    def measure2(condition: SweepCondition) -> CalibrationSample:
        calls2.append((condition.batch, condition.workers))
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers, throughput=10.0)

    def advance_cancel() -> bool:
        clock2.now += 6.0
        return False

    pre = _sweep(
        measure2, clock=clock2, cancel_checker=advance_cancel,
        batch_ceiling=2, workers_ceiling=1, budget_s=5.0, knee_fraction=0.5)
    assert pre.status == "undetermined"
    assert pre.reason == "budget_exceeded"
    assert pre.payload is None
    assert calls2 == []

    # clock が NaN の場合は予算超過として即判定不能。
    nan_result = _sweep(
        measure2, clock=lambda: float("nan"), batch_ceiling=2,
        workers_ceiling=1, budget_s=5.0, knee_fraction=0.5)
    assert nan_result.status == "undetermined"
    assert nan_result.budget_exceeded is True
    assert nan_result.payload is None


def test_supervisor_env_cwd_and_result_path_resolution(tmp_path, monkeypatch):
    child_cwd = tmp_path / "child-cwd"
    child_cwd.mkdir()
    monkeypatch.chdir(tmp_path)
    records: list[dict[str, Any]] = []

    def spawn(command: Any, **kwargs: Any) -> Any:
        records.append({"command": list(command), "kwargs": kwargs})
        env = kwargs["env"]
        write_supervision_result(
            env[ENV_RESULT_PATH],
            run_id=env[ENV_RUN_ID],
            batch=int(env[ENV_BATCH]),
            workers=int(env[ENV_WORKERS]),
            status="ok",
            throughput=7.0,
        )
        return _FakeProcess()

    # 相対 result_path は開始時に絶対パス化され、子の cwd に依らず同じファイルになる。
    result = run_supervised_condition(
        run_id="env-run",
        command=["fake-child"],
        batch=1,
        workers=1,
        result_path="relative-result.json",
        timeout_s=2.0,
        terminate_grace_s=0.5,
        recovery_timeout_s=0.5,
        poll_interval_s=0.1,
        cwd=child_cwd,
        env={"CUSTOM": "1", ENV_RUN_ID: "old-run", ENV_BATCH: "99"},
        spawn=spawn,
    )
    assert result.status == "ok"
    assert result.adopted is True
    kwargs = records[0]["kwargs"]
    env = kwargs["env"]
    assert env[ENV_RUN_ID] == "env-run"
    assert env[ENV_BATCH] == "1"
    assert env[ENV_WORKERS] == "1"
    assert env["CUSTOM"] == "1"
    assert env[ENV_RESULT_PATH] == str((tmp_path / "relative-result.json").resolve())
    assert Path(env[ENV_RESULT_PATH]).is_absolute()
    assert "PATH" not in env  # env 指定時は環境を丸ごと置換
    assert kwargs["cwd"] == str(child_cwd)

    # env 未指定時は os.environ を継承する。
    monkeypatch.setenv("TAGGER_ENGINE_TEST_SENTINEL", "yes")
    records.clear()
    result2 = run_supervised_condition(
        run_id="env-inherit",
        command=["fake-child"],
        batch=1,
        workers=1,
        result_path=tmp_path / "result2.json",
        timeout_s=2.0,
        terminate_grace_s=0.5,
        recovery_timeout_s=0.5,
        poll_interval_s=0.1,
        spawn=spawn,
    )
    assert result2.status == "ok"
    assert records[0]["kwargs"]["env"]["TAGGER_ENGINE_TEST_SENTINEL"] == "yes"


def test_supervisor_result_payload_edge_cases_and_duplicate_json(tmp_path):
    for bad in (
        _result_payload(schema_version=0),
        _result_payload(schema_version=-1),
        ["not", "object"],
        "string",
        123,
    ):
        assert supervision_payload_problems(bad)

    # NaN 定数・重複キー・非 UTF-8 は読み取りで invalid になる。
    cases: list[bytes] = [
        (b'{"schema_version":1,"run_id":"run-1","batch":1,"workers":1,'
         b'"complete":true,"status":"ok","throughput":NaN}'),
        (b'{"schema_version":1,"run_id":"run-1","run_id":"run-2","batch":1,'
         b'"workers":1,"complete":true,"status":"ok","throughput":1.0}'),
        (b'{"schema_version":1,"run_id":"run-1","run_id":"run-1","batch":1,'
         b'"workers":1,"complete":true,"status":"ok","throughput":1.0}'),
        b"\xff\xfe\x00not-utf8",
    ]
    for index, raw in enumerate(cases):
        def spawn(command: Any, _raw: bytes = raw, **kwargs: Any) -> Any:
            Path(kwargs["env"][ENV_RESULT_PATH]).write_bytes(_raw)
            return _FakeProcess()
        result = run_supervised_condition(
            run_id="run-1", command=["fake-child"], batch=1, workers=1,
            result_path=tmp_path / f"edge-{index}.json", timeout_s=2.0,
            terminate_grace_s=0.5, recovery_timeout_s=0.5, poll_interval_s=0.05,
            spawn=spawn)
        assert result.status == "invalid"
        assert result.adopted is False
        assert result.payload is None


def test_sweep_rejected_clears_selection_and_unrecovered_aborts(tmp_path):
    def measure(condition: SweepCondition) -> CalibrationSample:
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers, throughput=100.0)

    rejected = _sweep(
        measure, batch_ceiling=1, workers_ceiling=1,
        composition="synthetic", full_verification=False)
    assert rejected.status == "rejected"
    assert rejected.payload is None
    assert rejected.selection.adopted is False
    assert rejected.selection.values is None
    assert rejected.adopted is False

    calls: list[tuple[int, int]] = []

    def unrecovered(condition: SweepCondition) -> SupervisionResult:
        calls.append((condition.batch, condition.workers))
        return SupervisionResult(
            run_id="r", batch=condition.batch, workers=condition.workers,
            status="timeout", payload=None,
            problems=("condition timed out", "process did not exit within the recovery bound"),
            recovered=False, pid=999)

    aborted = _sweep(
        unrecovered, batch_ceiling=2, workers_ceiling=1, knee_fraction=0.5)
    assert aborted.status == "undetermined"
    assert aborted.reason == "unrecovered_process"
    assert aborted.payload is None
    assert aborted.selection.adopted is False
    assert calls == [(1, 1)]


def test_sweep_mapping_bool_batch_is_not_accepted_as_one():
    def bool_batch(condition: SweepCondition) -> Any:
        return {"batch": True, "workers": 1, "throughput": 10.0}

    result = _sweep(bool_batch, batch_ceiling=1, workers_ceiling=1)
    assert result.status == "undetermined"
    assert result.payload is None
    assert result.samples and result.samples[0].failed is True


def test_supervisor_does_not_delete_symlink_target(tmp_path):
    if not hasattr(os, "symlink"):
        pytest.skip("symlink unsupported")
    target = tmp_path / "target.json"
    target.write_text("keep-this", encoding="utf-8")
    link = tmp_path / "result.json"
    try:
        os.symlink(target, link)
    except OSError:
        pytest.skip("symlink not permitted")
    records: list[dict[str, Any]] = []

    def spawn(command: Any, **kwargs: Any) -> Any:
        records.append({"kwargs": kwargs})
        env = kwargs["env"]
        # 古い symlink はリンク自体が消え、リンク先は保持されている。
        link_path = Path(env[ENV_RESULT_PATH])
        assert not link_path.is_symlink()
        assert target.read_text(encoding="utf-8") == "keep-this"
        assert Path(env[ENV_RESULT_PATH]) == Path(link).parent.resolve() / Path(link).name
        write_supervision_result(
            link_path,
            run_id=env[ENV_RUN_ID],
            batch=int(env[ENV_BATCH]),
            workers=int(env[ENV_WORKERS]),
            status="ok",
            throughput=5.0,
        )
        return _FakeProcess()

    result = run_supervised_condition(
        run_id="symlink-target",
        command=["fake-child"],
        batch=1,
        workers=1,
        result_path=link,
        timeout_s=2.0,
        terminate_grace_s=0.5,
        recovery_timeout_s=0.5,
        poll_interval_s=0.05,
        spawn=spawn,
    )
    assert result.status == "ok"
    assert result.adopted is True
    assert target.read_text(encoding="utf-8") == "keep-this"
    assert target.exists()
    assert link.exists() and not link.is_symlink()
    assert records


@pytest.mark.skipif(os.name != "posix", reason="POSIX process group test")
def test_supervisor_disables_group_signalling_on_pgid_mismatch(tmp_path):
    def ignoring_spawn(command: Any, **kwargs: Any) -> Any:
        # start_new_session 等の kwargs を意図的に無視し、監督者と同じグループで起動する。
        return subprocess.Popen(
            list(command), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    result = run_supervised_condition(
        run_id="pgid-mismatch",
        command=[sys.executable, "-c", "import time; time.sleep(30)"],
        batch=1,
        workers=1,
        result_path=tmp_path / "result.json",
        timeout_s=0.2,
        terminate_grace_s=0.3,
        recovery_timeout_s=0.3,
        poll_interval_s=0.05,
        spawn=ignoring_spawn,
    )
    # 監督者自身のグループへ killpg していれば pytest ごと落ちる。ここまで来れば生存。
    assert result.status == "timeout"
    assert result.adopted is False
    assert any("group signalling disabled" in p for p in result.problems)
    assert result.recovered is False


def test_supervision_result_adopted_is_strict():
    valid_payload = _result_payload(run_id="r", batch=2, workers=1, throughput=10.0)
    good = SupervisionResult(
        run_id="r", batch=2, workers=1, status="ok", payload=valid_payload,
        returncode=0, recovered=True)
    assert good.adopted is True

    # ok + error はプロパティ単体でも不採用。
    error_payload = _result_payload(
        run_id="r", batch=2, workers=1, throughput=10.0, error="OOM")
    error_result = SupervisionResult(
        run_id="r", batch=2, workers=1, status="ok", payload=error_payload,
        returncode=0, recovered=True)
    assert error_result.adopted is False

    for kwargs in (
        {"returncode": False},
        {"returncode": True},
        {"returncode": 1},
        {"returncode": None},
        {"returncode": 0, "recovered": False},
        {"returncode": 0, "recovered": "false"},
        {"returncode": 0, "recovered": 1},
        {"returncode": 0, "problems": ("warning",)},
        {"returncode": 0, "payload": None},
        {"returncode": 0, "status": "failed"},
    ):
        base = {
            "run_id": "r", "batch": 2, "workers": 1, "status": "ok",
            "payload": valid_payload, "returncode": 0, "recovered": True,
        }
        base.update(kwargs)
        assert SupervisionResult(**base).adopted is False, kwargs

    # スイープの採用判定も戻り値の型・真偽値を厳密に扱う。
    def bool_returncode(condition: SweepCondition) -> SupervisionResult:
        return SupervisionResult(
            run_id="r", batch=condition.batch, workers=condition.workers,
            status="ok",
            payload=_result_payload(
                run_id="r", batch=condition.batch, workers=condition.workers,
                throughput=10.0),
            returncode=False,
        )

    bool_result = _sweep(bool_returncode, batch_ceiling=1, workers_ceiling=1)
    assert bool_result.status == "undetermined"

    def str_recovered(condition: SweepCondition) -> SupervisionResult:
        bad_recovered: Any = "false"
        return SupervisionResult(
            run_id="r", batch=condition.batch, workers=condition.workers,
            status="ok",
            payload=_result_payload(
                run_id="r", batch=condition.batch, workers=condition.workers,
                throughput=10.0),
            returncode=0, recovered=bad_recovered,
        )

    str_recovered_result = _sweep(str_recovered, batch_ceiling=1, workers_ceiling=1)
    assert str_recovered_result.status == "undetermined"
    assert str_recovered_result.reason == "unrecovered_process"


@pytest.mark.parametrize("bad_failed", [[], "", 0, 1, None, "false"])
def test_sweep_mapping_and_sample_failed_require_bool(bad_failed):
    def measure_mapping(condition: SweepCondition) -> Any:
        return {"batch": condition.batch, "workers": condition.workers,
                "throughput": 10.0, "failed": bad_failed}

    mapping = _sweep(measure_mapping, batch_ceiling=1, workers_ceiling=1)
    assert mapping.status == "undetermined"
    assert mapping.payload is None
    assert mapping.samples and mapping.samples[0].failed is True

    def measure_sample(condition: SweepCondition) -> CalibrationSample:
        sample = CalibrationSample(
            batch=condition.batch, workers=condition.workers, throughput=10.0)
        object.__setattr__(sample, "failed", bad_failed)
        return sample

    from_sample = _sweep(measure_sample, batch_ceiling=1, workers_ceiling=1)
    assert from_sample.status == "undetermined"
    assert from_sample.payload is None
    assert from_sample.samples and from_sample.samples[0].failed is True


@pytest.mark.parametrize("error_value", ["", "OOM", 0, False, []])
def test_sweep_mapping_any_present_error_is_failed(error_value):
    def measure(condition: SweepCondition) -> Any:
        return {"batch": condition.batch, "workers": condition.workers,
                "throughput": 10.0, "error": error_value}

    result = _sweep(measure, batch_ceiling=1, workers_ceiling=1)
    assert result.status == "undetermined"
    assert result.payload is None
    assert result.samples and result.samples[0].failed is True


def test_sweep_mapping_failed_false_and_absent_error_still_adopted():
    def measure(condition: SweepCondition) -> Any:
        return {"batch": condition.batch, "workers": condition.workers,
                "throughput": 10.0, "failed": False, "error": None}

    result = _sweep(measure, batch_ceiling=1, workers_ceiling=1)
    assert result.status == "ok"
    assert result.adopted is True


# --- 追加レビュー指摘（P2/P3）の回帰テスト -----------------------------------

@pytest.mark.skipif(os.name != "posix", reason="POSIX process group test")
def test_supervisor_rejects_reaped_child_that_left_grandchild(tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    result_path = tmp_path / "result.json"
    code = (
        "import json, os, pathlib, subprocess, sys\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "pathlib.Path(os.environ['GC_PID_FILE']).write_text(str(gc.pid), encoding='utf-8')\n"
        "path = pathlib.Path(os.environ['TAGGER_ENGINE_CALIBRATION_RESULT_PATH'])\n"
        "payload = {\n"
        "    'schema_version': 1,\n"
        "    'run_id': os.environ['TAGGER_ENGINE_CALIBRATION_RUN_ID'],\n"
        "    'batch': int(os.environ['TAGGER_ENGINE_CALIBRATION_BATCH']),\n"
        "    'workers': int(os.environ['TAGGER_ENGINE_CALIBRATION_WORKERS']),\n"
        "    'complete': True, 'status': 'ok', 'throughput': 12.0,\n"
        "}\n"
        "path.write_text(json.dumps(payload), encoding='utf-8')\n"
    )
    env = dict(os.environ)
    env["GC_PID_FILE"] = str(pid_file)

    def waiting_ignoring_spawn(command: Any, **kwargs: Any) -> Any:
        child_kwargs = dict(kwargs)
        child_kwargs.pop("start_new_session", None)
        child_kwargs.pop("creationflags", None)
        proc = subprocess.Popen(list(command), **child_kwargs)
        proc.wait()  # 子を回収してから返す（pgid を検証できない）
        return proc

    result = run_supervised_condition(
        run_id="reaped-child",
        command=[sys.executable, "-c", code],
        batch=1,
        workers=1,
        result_path=result_path,
        timeout_s=10.0,
        terminate_grace_s=0.3,
        recovery_timeout_s=0.3,
        poll_interval_s=0.05,
        env=env,
        spawn=waiting_ignoring_spawn,
    )
    grandchild_pid = int(pid_file.read_text(encoding="utf-8"))
    try:
        assert result.status == "ok"
        assert result.adopted is False
        assert result.recovered is False
        assert any("group signalling disabled" in p for p in result.problems)
    finally:
        try:
            os.kill(grandchild_pid, 9)
        except ProcessLookupError:
            pass
        _wait_pid_gone(grandchild_pid)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process group test")
def test_group_signalling_disabled_propagates_on_ok_cancel_and_sweep(tmp_path):
    def ignoring_spawn(command: Any, **kwargs: Any) -> Any:
        child_kwargs = dict(kwargs)
        child_kwargs.pop("start_new_session", None)
        child_kwargs.pop("creationflags", None)
        return subprocess.Popen(list(command), **child_kwargs)

    ok_code = (
        "import json, os, pathlib\n"
        "path = pathlib.Path(os.environ['TAGGER_ENGINE_CALIBRATION_RESULT_PATH'])\n"
        "payload = {\n"
        "    'schema_version': 1,\n"
        "    'run_id': os.environ['TAGGER_ENGINE_CALIBRATION_RUN_ID'],\n"
        "    'batch': int(os.environ['TAGGER_ENGINE_CALIBRATION_BATCH']),\n"
        "    'workers': int(os.environ['TAGGER_ENGINE_CALIBRATION_WORKERS']),\n"
        "    'complete': True, 'status': 'ok', 'throughput': 10.0,\n"
        "}\n"
        "path.write_text(json.dumps(payload), encoding='utf-8')\n"
    )
    ok_result = run_supervised_condition(
        run_id="pgid-ok",
        command=[sys.executable, "-c", ok_code],
        batch=1,
        workers=1,
        result_path=tmp_path / "ok.json",
        timeout_s=5.0,
        terminate_grace_s=0.5,
        recovery_timeout_s=0.5,
        poll_interval_s=0.05,
        spawn=ignoring_spawn,
    )
    assert ok_result.status == "ok"
    assert ok_result.adopted is False
    assert ok_result.recovered is False
    assert any("group signalling disabled" in p for p in ok_result.problems)

    # cancel 経路でも problems と recovered=False が伝播する。
    checks = {"count": 0}

    def cancel_second() -> bool:
        checks["count"] += 1
        return checks["count"] >= 2

    cancel_result = run_supervised_condition(
        run_id="pgid-cancel",
        command=[sys.executable, "-c", "import time; time.sleep(30)"],
        batch=1,
        workers=1,
        result_path=tmp_path / "cancel.json",
        timeout_s=5.0,
        terminate_grace_s=0.5,
        recovery_timeout_s=0.5,
        poll_interval_s=0.05,
        cancel_checker=cancel_second,
        spawn=ignoring_spawn,
    )
    assert cancel_result.status == "cancelled"
    assert cancel_result.recovered is False
    assert any("group signalling disabled" in p for p in cancel_result.problems)

    # グループ信号無効の SupervisionResult を返す測定は掃引を中断する。
    calls: list[tuple[int, int]] = []

    def measure(condition: SweepCondition) -> SupervisionResult:
        calls.append((condition.batch, condition.workers))
        return ok_result

    from_ok = _sweep(measure, batch_ceiling=2, workers_ceiling=1, knee_fraction=0.5)
    assert from_ok.status == "undetermined"
    assert from_ok.reason == "unrecovered_process"
    assert from_ok.payload is None
    assert calls == [(1, 1)]


def test_supervision_result_adopted_rejects_bad_field_types_and_missing_attrs():
    payload = _result_payload(run_id="r", batch=2, workers=1, throughput=10.0)
    base = {
        "run_id": "r", "batch": 2, "workers": 1, "status": "ok",
        "payload": payload, "returncode": 0, "recovered": True,
    }
    for overrides in (
        {"batch": True},
        {"batch": 1.0},
        {"workers": 1.0},
        {"problems": 0},
        {"problems": []},
        {"problems": ""},
        {"problems": None},
        {"run_id": ""},
    ):
        kwargs = dict(base)
        kwargs.update(overrides)
        assert SupervisionResult(**kwargs).adopted is False, overrides

    empty = object.__new__(SupervisionResult)
    assert empty.adopted is False
    assert empty.failed is False

    empty_sweep = object.__new__(SweepResult)
    assert empty_sweep.adopted is False


def test_sweep_result_adopted_validates_payload_and_selection():
    def measure(condition: SweepCondition) -> CalibrationSample:
        return CalibrationSample(
            batch=condition.batch, workers=condition.workers, throughput=10.0)

    result = _sweep(measure, batch_ceiling=1, workers_ceiling=1)
    assert result.adopted is True
    assert result.payload is not None
    bad_payloads = [
        {"x": 1},
        dict(result.payload, batch=2),
        dict(result.payload, workers=2),
        dict(result.payload, composition="bogus"),
    ]
    for payload in bad_payloads:
        constructed = SweepResult(
            status="ok", reason="knee", selection=result.selection,
            payload=payload, problems=())
        assert constructed.adopted is False
    wrong_problems = SweepResult(
        status="ok", reason="knee", selection=result.selection,
        payload=result.payload, problems=0)  # type: ignore[arg-type]
    assert wrong_problems.adopted is False


def test_calibration_sample_failed_property_exception_is_recorded_as_failure():
    class _BadSample(CalibrationSample):
        @property
        def failed(self):
            raise RuntimeError("failed property exploded")

    sample = object.__new__(_BadSample)
    object.__setattr__(sample, "batch", 1)
    object.__setattr__(sample, "workers", 1)
    object.__setattr__(sample, "throughput", 10.0)

    def measure(condition: SweepCondition) -> Any:
        return sample

    result = _sweep(measure, batch_ceiling=1, workers_ceiling=1)
    assert result.status == "undetermined"
    assert result.payload is None
    assert result.samples and result.samples[0].failed is True


def test_custom_mapping_duplicate_keys_rejected():
    class _DuplicateMeasurement(dict):
        def items(self):
            return [
                ("batch", 1), ("workers", 1), ("throughput", 10.0),
                ("failed", True), ("failed", False),
            ]

    def measure(condition: SweepCondition) -> Any:
        return _DuplicateMeasurement()

    result = _sweep(measure, batch_ceiling=1, workers_ceiling=1)
    assert result.status == "undetermined"
    assert result.payload is None
    assert result.samples and result.samples[0].failed is True

    class _DuplicatePayload(dict):
        def items(self):
            return [("batch", 1), ("batch", 2), ("workers", 1)]

    assert supervision_payload_problems(_DuplicatePayload())


def test_process_group_id_branches(monkeypatch):
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    if os.name != "posix":
        gid, problem = sweep_module._process_group_id(proc)
        assert gid is None and problem is None
        return
    monkeypatch.setattr(sweep_module, "_group_alive", lambda gid: True)
    monkeypatch.setattr(sweep_module.os, "getpgid", lambda pid: 1 / 0 if False else (_ for _ in ()).throw(ProcessLookupError()))
    gid, problem = sweep_module._process_group_id(proc)
    assert gid == proc.pid and problem is None

    monkeypatch.setattr(sweep_module, "_group_alive", lambda gid: False)
    gid, problem = sweep_module._process_group_id(proc)
    assert gid is None
    assert problem is not None and "after reaping" in problem

    monkeypatch.setattr(sweep_module.os, "getpgid", lambda pid: (_ for _ in ()).throw(OSError("x")))
    gid, problem = sweep_module._process_group_id(proc)
    assert gid is None and problem is not None and "could not be verified" in problem

    monkeypatch.setattr(sweep_module, "_pid_of", lambda process: None)
    gid, problem = sweep_module._process_group_id(proc)
    assert gid is None and problem is not None and "pid unavailable" in problem


def test_result_path_must_name_a_file(tmp_path):
    spawn_calls: list[Any] = []

    def spawn(command: Any, **kwargs: Any) -> Any:
        spawn_calls.append(command)
        return _FakeProcess()

    for bad in (".", "..", str(tmp_path / "dir" / "..")):
        with pytest.raises(ValueError):
            run_supervised_condition(
                run_id="bad-path",
                command=["fake-child"],
                batch=1,
                workers=1,
                result_path=bad,
                timeout_s=1.0,
                terminate_grace_s=0.5,
                recovery_timeout_s=0.5,
                poll_interval_s=0.25,
                spawn=spawn,
            )
    assert spawn_calls == []


def test_supervisor_dangling_and_directory_symlink_result_paths(tmp_path):
    if not hasattr(os, "symlink"):
        pytest.skip("symlink unsupported")

    # dangling symlink: リンクだけを削除し、存在しないリンク先は触らない。
    missing_target = tmp_path / "missing-target.json"
    dangling_link = tmp_path / "dangling.json"
    try:
        os.symlink(missing_target, dangling_link)
    except OSError:
        pytest.skip("symlink not permitted")
    records: list[dict[str, Any]] = []
    dangling = run_supervised_condition(
        run_id="dangling",
        command=["fake-child"],
        batch=1,
        workers=1,
        result_path=dangling_link,
        timeout_s=1.0,
        terminate_grace_s=0.3,
        recovery_timeout_s=0.3,
        poll_interval_s=0.05,
        spawn=_spawn_recording(records),
    )
    assert dangling.status == "invalid"
    assert not missing_target.exists()
    assert not dangling_link.exists() and not dangling_link.is_symlink()

    # directory symlink: リンクだけを削除し、リンク先ディレクトリと中身は保持。
    target_dir = tmp_path / "target-dir"
    target_dir.mkdir()
    (target_dir / "sentinel").write_text("keep", encoding="utf-8")
    dir_link = tmp_path / "dir-link.json"
    try:
        os.symlink(target_dir, dir_link, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlink not permitted")
    records.clear()
    dir_result = run_supervised_condition(
        run_id="dir-symlink",
        command=["fake-child"],
        batch=1,
        workers=1,
        result_path=dir_link,
        timeout_s=1.0,
        terminate_grace_s=0.3,
        recovery_timeout_s=0.3,
        poll_interval_s=0.05,
        spawn=_spawn_recording(records),
    )
    assert dir_result.status == "invalid"
    assert target_dir.is_dir()
    assert (target_dir / "sentinel").read_text(encoding="utf-8") == "keep"
    assert not dir_link.exists() and not dir_link.is_symlink()


def test_supervision_result_adopted_checks_payload_identity_fields():
    payload = _result_payload(run_id="r", batch=2, workers=1, throughput=10.0)
    good = SupervisionResult(
        run_id="r", batch=2, workers=1, status="ok",
        payload=payload, returncode=0, recovered=True)
    assert good.adopted is True
    for mismatch in (
        {"run_id": "other"},
        {"batch": 3},
        {"workers": 2},
    ):
        kwargs = {
            "run_id": "r", "batch": 2, "workers": 1, "status": "ok",
            "payload": payload, "returncode": 0, "recovered": True,
        }
        kwargs.update(mismatch)
        assert SupervisionResult(**kwargs).adopted is False
