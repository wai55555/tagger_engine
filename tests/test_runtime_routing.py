"""ランタイム振り分け（CUDA/DirectML/CPU）の単体テスト。"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest

from tagger_engine import providers as prov

_DISPLAY_CLASS_GUID = "{4d36e968-e325-11ce-bfc1-08002be10318}"
_DISPLAY_ADAPTER_CLASS_KEY = (
    r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
)
_PCI_ENUM_KEY = r"SYSTEM\CurrentControlSet\Enum\PCI"


def test_route_from_vendor_ids():
    assert prov.route_from_vendor_ids([0x10DE]) == "cuda"
    assert prov.route_from_vendor_ids([0x1002, 0x8086]) == "directml"
    assert prov.route_from_vendor_ids([]) == "directml"
    assert prov.route_from_vendor_ids(None) == "directml"


def test_resolve_runtime_route_manual_overrides(monkeypatch):
    # auto の判定は実機の NVIDIA 有無に依るため、ベンダー列挙の検証として固定する。
    monkeypatch.setattr(prov, "has_nvidia_gpu", lambda: False)
    assert prov.resolve_runtime_route("cuda", [0x1002]) == "cuda"
    assert prov.resolve_runtime_route("directml", [0x10DE]) == "directml"
    assert prov.resolve_runtime_route("cpu", [0x10DE]) == "cpu"
    assert prov.resolve_runtime_route("auto", [0x10DE]) == "cuda"
    assert prov.resolve_runtime_route("auto", [0x1002]) == "directml"
    assert prov.resolve_runtime_route("bogus", [0x10DE]) == "cuda"


def test_resolve_runtime_route_auto_uses_enumeration(monkeypatch):
    monkeypatch.setattr(prov, "has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(prov, "enumerate_gpu_vendor_ids", lambda: [0x1002])
    assert prov.resolve_runtime_route("auto") == "directml"
    monkeypatch.setattr(prov, "enumerate_gpu_vendor_ids", lambda: None)
    assert prov.resolve_runtime_route("auto") == "directml"


class _FakeOrt:
    def __init__(self, available):
        self._available = available
        self.session_providers = None

    def get_available_providers(self):
        return list(self._available)

    def InferenceSession(self, model_path, sess_options=None, providers=None):
        requested = list(providers or [])
        # 候補は (名前, option) タプルでも来る。実 ORT と同じく名前だけを数える。
        self.session_providers = [p[0] if isinstance(p, tuple) else p for p in requested]
        if "DmlExecutionProvider" in self.session_providers and "FAIL_DML" in self._available:
            raise RuntimeError("dml session exploded")
        outer = self

        class _Sess:
            def get_providers(self):
                return outer.session_providers

        return _Sess()


def test_resolve_providers_directml_explicit(monkeypatch):
    ort = _FakeOrt(["DmlExecutionProvider", "CPUExecutionProvider"])
    # DirectML 経路はアダプタ候補（高性能 → device_id 0）→ CPU の順で返す。
    assert prov.resolve_providers("directml", ort_module=ort) == [
        ("DmlExecutionProvider", {"performance_preference": "high_performance"}),
        ("DmlExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ]


def test_resolve_providers_auto_amd_requires_ready_component(monkeypatch):
    ort = _FakeOrt(["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(prov, "gpu_runtime_ready", lambda *a, **k: False)
    assert prov.resolve_providers("auto", ort_module=ort) == ["CPUExecutionProvider"]
    monkeypatch.setattr(prov, "gpu_runtime_ready", lambda *a, **k: True)
    # auto では列挙結果で振り分けるため、列挙を差し替える。
    monkeypatch.setattr(prov, "has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(prov, "enumerate_gpu_vendor_ids", lambda: [0x1002])
    assert prov.resolve_providers("auto", ort_module=ort) == [
        ("DmlExecutionProvider", {"performance_preference": "high_performance"}),
        ("DmlExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ]


def test_make_session_directml_failure_falls_back_to_cpu(monkeypatch):
    ort = _FakeOrt(["DmlExecutionProvider", "CPUExecutionProvider", "FAIL_DML"])
    session = prov.make_session(Path("x.onnx"), prefer="directml", ort_module=ort)
    assert session.get_providers() == ["CPUExecutionProvider"]


class _FakeSessionOptions:
    def __init__(self):
        self.enable_mem_pattern = True
        self.execution_mode = "ORT_PARALLEL"
        self.intra_op_num_threads = 4


class _FakeAdapterOrt:
    """DirectML の候補ごとに実効 provider を切り替える偽 ORT。

    ``plan`` は InferenceSession 呼び出し順の期待結果で、"dml" / "cpu" / "raise"。
    """

    __version__ = "1.23.0"
    SessionOptions = _FakeSessionOptions

    class ExecutionMode:
        ORT_SEQUENTIAL = "ORT_SEQUENTIAL"
        ORT_PARALLEL = "ORT_PARALLEL"

    def __init__(self, plan, error=None):
        self.plan = list(plan)
        self.calls = []
        self.options_seen = []
        self.error = error or RuntimeError("adapter session exploded")

    def get_available_providers(self):
        return ["DmlExecutionProvider", "CPUExecutionProvider"]

    def InferenceSession(self, model_path, sess_options=None, providers=None):
        requested = list(providers or [])
        self.calls.append((requested, sess_options))
        self.options_seen.append(None if sess_options is None else (
            sess_options.enable_mem_pattern,
            sess_options.execution_mode,
            sess_options.intra_op_num_threads,
        ))
        step = self.plan[min(len(self.calls) - 1, len(self.plan) - 1)]
        if step == "raise":
            raise self.error

        class _Sess:
            def get_providers(self):
                if step == "dml":
                    return ["DmlExecutionProvider", "CPUExecutionProvider"]
                return ["CPUExecutionProvider"]

        return _Sess()


def test_directml_high_performance_success_is_not_retried():
    ort = _FakeAdapterOrt(["dml"])
    session = prov.make_session(Path("x.onnx"), prefer="directml", ort_module=ort)
    assert session.get_providers()[0] == "DmlExecutionProvider"
    assert [call[0] for call in ort.calls] == [
        [("DmlExecutionProvider", {"performance_preference": "high_performance"})]]
    assert prov.last_runtime_fallback_reason() is None


def test_directml_silent_cpu_retries_with_device_zero():
    """.get_providers() が DML でない静かな CPU 落ちは次の候補で作り直す。"""
    ort = _FakeAdapterOrt(["cpu", "dml"])
    session = prov.make_session(Path("x.onnx"), prefer="directml", ort_module=ort)
    assert session.get_providers()[0] == "DmlExecutionProvider"
    assert [call[0] for call in ort.calls] == [
        [("DmlExecutionProvider", {"performance_preference": "high_performance"})],
        [("DmlExecutionProvider", {"device_id": 0})],
    ]
    assert prov.last_runtime_fallback_reason() is None


def test_directml_both_candidates_silently_cpu_returns_cpu_session():
    ort = _FakeAdapterOrt(["cpu", "cpu"])
    session = prov.make_session(Path("x.onnx"), prefer="directml", ort_module=ort)
    assert session.get_providers() == ["CPUExecutionProvider"]
    assert len(ort.calls) == 3
    assert ort.calls[-1][0] == ["CPUExecutionProvider"]
    reason = prov.last_runtime_fallback_reason()
    assert reason and "no DirectML adapter is in effect" in reason


def test_directml_exception_moves_to_next_candidate():
    ort = _FakeAdapterOrt(["raise", "dml"])
    session = prov.make_session(Path("x.onnx"), prefer="directml", ort_module=ort)
    assert session.get_providers()[0] == "DmlExecutionProvider"
    assert [call[0] for call in ort.calls] == [
        [("DmlExecutionProvider", {"performance_preference": "high_performance"})],
        [("DmlExecutionProvider", {"device_id": 0})],
    ]


def test_directml_all_candidates_raising_falls_back_to_cpu():
    ort = _FakeAdapterOrt(["raise", "raise", "cpu"])
    session = prov.make_session(Path("x.onnx"), prefer="directml", ort_module=ort)
    assert session.get_providers() == ["CPUExecutionProvider"]
    assert len(ort.calls) == 3
    assert ort.calls[-1][0] == ["CPUExecutionProvider"]


def test_directml_final_cpu_failure_propagates():
    class _FakeOrtCpuFails(_FakeAdapterOrt):
        def InferenceSession(self, model_path, sess_options=None, providers=None):
            requested = list(providers or [])
            self.calls.append((requested, sess_options))
            if requested == ["CPUExecutionProvider"]:
                raise RuntimeError("cpu session exploded")
            raise RuntimeError("adapter session exploded")

    with pytest.raises(RuntimeError, match="cpu session exploded"):
        prov.make_session(Path("x.onnx"), prefer="directml", ort_module=_FakeOrtCpuFails([]))


def test_directml_session_options_are_hardened_only_while_trying():
    """補正は DirectML 試行中だけで、呼び出し側のオブジェクトは元の値に戻る。"""
    options = _FakeSessionOptions()
    ort = _FakeAdapterOrt(["dml"])
    prov.make_session(Path("x.onnx"), sess_options=options, prefer="directml", ort_module=ort)
    # 試行時は補正済み（他項目は保持）。
    assert ort.options_seen[0] == (
        False, _FakeAdapterOrt.ExecutionMode.ORT_SEQUENTIAL, 4)
    # 戻った後は呼び出し側の値が元のまま。
    assert options.enable_mem_pattern is True
    assert options.execution_mode == "ORT_PARALLEL"
    assert options.intra_op_num_threads == 4


def test_directml_cpu_fallback_uses_original_session_options():
    """両候補が失敗したときの CPU 生成は呼び出し側の元の値で行い、書き換えない。"""
    options = _FakeSessionOptions()
    ort = _FakeAdapterOrt(["cpu", "cpu"])
    session = prov.make_session(
        Path("x.onnx"), sess_options=options, prefer="directml", ort_module=ort)
    assert session.get_providers() == ["CPUExecutionProvider"]
    assert len(ort.calls) == 3
    # 2 候補は補正済み、最終 CPU は元の値。
    assert ort.options_seen[:2] == [
        (False, _FakeAdapterOrt.ExecutionMode.ORT_SEQUENTIAL, 4)] * 2
    assert ort.options_seen[2] == (True, "ORT_PARALLEL", 4)
    assert options.enable_mem_pattern is True
    assert options.execution_mode == "ORT_PARALLEL"
    assert options.intra_op_num_threads == 4


def test_directml_cpu_fallback_after_exceptions_uses_original_session_options():
    options = _FakeSessionOptions()
    ort = _FakeAdapterOrt(["raise", "raise", "cpu"])
    session = prov.make_session(
        Path("x.onnx"), sess_options=options, prefer="directml", ort_module=ort)
    assert session.get_providers() == ["CPUExecutionProvider"]
    assert ort.options_seen[2] == (True, "ORT_PARALLEL", 4)
    assert options.enable_mem_pattern is True
    assert options.execution_mode == "ORT_PARALLEL"


def test_auto_route_fallback_reason_survives_directml_success(monkeypatch):
    """cuda から directml へ落ちた経路理由は、候補成功で消さない。"""
    monkeypatch.setattr(prov, "gpu_runtime_ready", lambda *a, **k: True)
    monkeypatch.setattr(prov, "has_nvidia_gpu", lambda: True)
    monkeypatch.setattr(prov, "enumerate_gpu_vendor_ids", lambda: [0x10DE])
    ort = _FakeAdapterOrt(["dml"])
    session = prov.make_session(Path("x.onnx"), prefer="auto", ort_module=ort)
    assert session.get_providers()[0] == "DmlExecutionProvider"
    reason = prov.last_runtime_fallback_reason()
    assert reason and "auto fell back from cuda to directml" in reason


def test_directml_candidate_raising_unexpected_error_moves_on():
    """RuntimeError 以外（ここでは KeyError）でも次候補へ進む。"""
    ort = _FakeAdapterOrt(["raise", "dml"], error=KeyError("unexpected"))
    session = prov.make_session(Path("x.onnx"), prefer="directml", ort_module=ort)
    assert session.get_providers()[0] == "DmlExecutionProvider"
    assert len(ort.calls) == 2


def test_directml_final_reason_includes_last_failure():
    ort = _FakeAdapterOrt(["raise", "raise", "cpu"], error=RuntimeError("adapter exploded"))
    prov.make_session(Path("x.onnx"), prefer="directml", ort_module=ort)
    reason = prov.last_runtime_fallback_reason()
    assert reason and "no DirectML adapter is in effect" in reason
    assert "last failure" in reason and "adapter exploded" in reason


def test_directml_restores_duck_typed_session_options_exactly():
    """属性を持たない duck-typed オブジェクトでも、補正した属性は残さない。"""
    class _DuckOptions:
        def __init__(self):
            self.intra_op_num_threads = 4

    options = _DuckOptions()
    ort = _FakeAdapterOrt(["dml"])
    prov.make_session(Path("x.onnx"), sess_options=options, prefer="directml", ort_module=ort)

    assert ort.options_seen[0][:2] == (False, _FakeAdapterOrt.ExecutionMode.ORT_SEQUENTIAL)
    assert not hasattr(options, "enable_mem_pattern")
    assert not hasattr(options, "execution_mode")
    assert options.intra_op_num_threads == 4


def test_directml_option_override_failure_is_rolled_back():
    """補正の途中失敗（execution_mode setter 例外）でも元の値へ戻す。"""

    class _ExplodingMode:
        def __init__(self):
            self.enable_mem_pattern = True
            self.intra_op_num_threads = 4

        @property
        def execution_mode(self):
            return "ORT_PARALLEL"

        @execution_mode.setter
        def execution_mode(self, value):
            raise RuntimeError("setter exploded")

    options = _ExplodingMode()
    ort = _FakeAdapterOrt(["dml"])
    try:
        prov.make_session(Path("x.onnx"), sess_options=options, prefer="directml",
                          ort_module=ort)
    except RuntimeError as exc:
        assert "setter exploded" in str(exc)
    else:  # pragma: no cover - 例外が伝播しないなら失敗
        raise AssertionError("expected the setter failure to propagate")
    # 途中まで適用した enable_mem_pattern は元の True に戻っている。
    assert options.enable_mem_pattern is True
    assert options.execution_mode == "ORT_PARALLEL"
    assert options.intra_op_num_threads == 4


def test_directml_restores_property_backed_duck_attributes():
    """property が値を保持する duck でも、補正した値を元へ戻す。"""

    class _PropertyDuck:
        def __init__(self):
            self.enable_mem_pattern = True
            self._mode = "ORT_PARALLEL"
            self.intra_op_num_threads = 4

        @property
        def execution_mode(self):
            return self._mode

        @execution_mode.setter
        def execution_mode(self, value):
            self._mode = value

    options = _PropertyDuck()
    ort = _FakeAdapterOrt(["dml"])
    prov.make_session(Path("x.onnx"), sess_options=options, prefer="directml", ort_module=ort)
    assert options.execution_mode == "ORT_PARALLEL"
    assert options.enable_mem_pattern is True
    assert options.intra_op_num_threads == 4


def test_directml_restores_class_level_duck_attributes():
    """クラス属性としてだけ存在する duck でも、追加したインスタンス属性を残さない。"""

    class _ClassDuck:
        enable_mem_pattern = True
        intra_op_num_threads = 4

    options = _ClassDuck()
    ort = _FakeAdapterOrt(["dml"])
    prov.make_session(Path("x.onnx"), sess_options=options, prefer="directml", ort_module=ort)
    assert vars(options) == {}  # インスタンス側に補正の痕跡を残さない
    assert options.enable_mem_pattern is True
    assert options.intra_op_num_threads == 4


def test_directml_creates_session_options_when_none():
    ort = _FakeAdapterOrt(["dml"])
    prov.make_session(Path("x.onnx"), prefer="directml", ort_module=ort)
    used = ort.calls[0][1]
    assert isinstance(used, _FakeSessionOptions)
    assert used.enable_mem_pattern is False
    assert used.execution_mode == _FakeAdapterOrt.ExecutionMode.ORT_SEQUENTIAL


def test_cpu_route_providers_stay_names_only():
    ort = _FakeOrt(["DmlExecutionProvider", "CPUExecutionProvider"])
    assert prov.resolve_providers("cpu", ort_module=ort) == ["CPUExecutionProvider"]


def test_cuda_route_providers_stay_names_only():
    ort = _FakeOrt(["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert prov.resolve_providers("cuda", ort_module=ort) == [
        "CUDAExecutionProvider", "CPUExecutionProvider"]
    session = prov.make_session(Path("x.onnx"), prefer="cuda", ort_module=ort)
    assert session.get_providers() == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert prov.last_runtime_fallback_reason() is None


def test_prompt_kind_for_device():
    assert prov.prompt_kind_for_device("cpu", [0x10DE], has_nvidia=True) is None
    assert prov.prompt_kind_for_device("cpu", [], has_nvidia=False) is None
    assert prov.prompt_kind_for_device("cuda", None, has_nvidia=False) == "cuda"
    assert prov.prompt_kind_for_device("cuda", [0x1002], has_nvidia=True) == "cuda"
    # 明示directmlは列挙に依らず提案する。
    assert prov.prompt_kind_for_device("directml", None, has_nvidia=False) == "directml"
    assert prov.prompt_kind_for_device("directml", [0x10DE], has_nvidia=True) == "directml"
    assert prov.prompt_kind_for_device("auto", [0x1002], has_nvidia=False) == "directml"
    assert prov.prompt_kind_for_device("auto", [0x8086], has_nvidia=False) == "directml"
    assert prov.prompt_kind_for_device("auto", None, has_nvidia=False) == "directml"
    assert prov.prompt_kind_for_device("auto", [], has_nvidia=False) == "directml"
    assert prov.prompt_kind_for_device("auto", [0x10DE], has_nvidia=False) == "cuda"
    assert prov.prompt_kind_for_device("auto", None, has_nvidia=True) == "cuda"
    assert prov.prompt_kind_for_device("auto", [], has_nvidia=True) == "cuda"


def test_resolve_runtime_route_skips_enumeration_when_nvidia_smi_wins(monkeypatch):
    monkeypatch.setattr(prov, "has_nvidia_gpu", lambda: True)
    monkeypatch.setattr(
        prov, "enumerate_gpu_vendor_ids",
        lambda: (_ for _ in ()).throw(AssertionError("must not enumerate")))
    assert prov.resolve_runtime_route("auto") == "cuda"


def test_has_nvidia_gpu_uses_nvidia_smi_and_caches(monkeypatch):
    calls = []

    class _Proc:
        returncode = 0
        stdout = "GPU 0: NVIDIA GeForce RTX 4070\n"

    def fake_run(args, *a, **kwargs):
        calls.append((list(args), dict(kwargs)))
        return _Proc()

    monkeypatch.setattr(prov, "_NVIDIA_GPU_CACHE", prov._UNSET)
    monkeypatch.setattr(prov.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert prov.has_nvidia_gpu() is True
    assert calls and calls[0][0][0] == "nvidia-smi"
    assert calls[0][1].get("timeout")
    # 2回目はキャッシュを返し、nvidia-smi を再実行しない。
    assert prov.has_nvidia_gpu() is True
    assert len(calls) == 1

    fail_calls = {"n": 0}

    def fail_run(*a, **kwargs):
        fail_calls["n"] += 1
        raise OSError("nvidia-smi missing")

    monkeypatch.setattr(prov, "_NVIDIA_GPU_CACHE", prov._UNSET)
    monkeypatch.setattr(subprocess, "run", fail_run)
    assert prov.has_nvidia_gpu() is False
    assert prov.has_nvidia_gpu() is False
    assert fail_calls["n"] == 1


def test_has_nvidia_gpu_custom_runner_bypasses_cache(monkeypatch):
    class _Proc:
        returncode = 0
        stdout = "GPU 0: NVIDIA\n"

    monkeypatch.setattr(prov, "_NVIDIA_GPU_CACHE", False)
    assert prov.has_nvidia_gpu(run=lambda *a, **k: _Proc()) is True
    assert prov._NVIDIA_GPU_CACHE is False


def test_enumeration_reuses_cached_nvidia_probe(monkeypatch):
    _use_windows_detection(monkeypatch)
    _use_fake_registry(monkeypatch, _build_reg_tree())
    calls = _fake_detection_subprocess(
        monkeypatch,
        cim_returncode=1,
        nvidia_returncode=0,
        nvidia_stdout="GPU 0: NVIDIA GeForce RTX 4070\n",
        pnputil_returncode=1,
    )
    assert prov.has_nvidia_gpu() is True
    assert [a[0] for a, _ in calls].count("nvidia-smi") == 1
    assert prov.enumerate_gpu_vendor_ids() == [0x10DE]
    assert [a[0] for a, _ in calls].count("nvidia-smi") == 1


class _RegNode:
    def __init__(self, values=None, children=None):
        self.values = dict(values or {})
        self.children = dict(children or {})


class _RegHandle:
    def __init__(self, node, path):
        self.node = node
        self.path = path


class _FakeWinreg:
    HKEY_LOCAL_MACHINE = object()

    def __init__(self, tree):
        self.tree = tree
        self.opened = []
        self.closed = []

    def OpenKey(self, root, path):
        if root is self.HKEY_LOCAL_MACHINE:
            node = self.tree
            full_path = path
        else:
            node = root.node
            full_path = root.path + "\\" + path
        for part in path.split("\\"):
            if part not in node.children:
                raise FileNotFoundError(full_path)
            node = node.children[part]
        handle = _RegHandle(node, full_path)
        self.opened.append(full_path)
        return handle

    def EnumKey(self, key, index):
        names = list(key.node.children)
        if index >= len(names):
            raise OSError("no more subkeys")
        return names[index]

    def QueryValueEx(self, key, name):
        if name not in key.node.values:
            raise FileNotFoundError(name)
        return key.node.values[name], 1

    def EnumValue(self, key, index):
        items = list(key.node.values.items())
        if index >= len(items):
            raise OSError("no more values")
        name, value = items[index]
        return name, value, 1

    def CloseKey(self, key):
        self.closed.append(key)


def _build_reg_tree(display_adapters=None, pci_devices=None):
    root = _RegNode()

    def ensure(path):
        node = root
        for part in path.split("\\"):
            node = node.children.setdefault(part, _RegNode())
        return node

    display_node = ensure(_DISPLAY_ADAPTER_CLASS_KEY)
    for name, values in (display_adapters or {}).items():
        display_node.children[name] = _RegNode(values=values)
    pci_node = ensure(_PCI_ENUM_KEY)
    for name, spec in (pci_devices or {}).items():
        node = _RegNode()
        if "__values__" in spec:
            node.values = dict(spec["__values__"])
            children = spec.get("__children__", {})
        else:
            children = spec
        for child_name, child_values in children.items():
            node.children[child_name] = _RegNode(values=child_values)
        pci_node.children[name] = node
    return root


class _ProcResult:
    def __init__(self, returncode=0, stdout=""):
        self.returncode = returncode
        self.stdout = stdout


def _fake_detection_subprocess(
    monkeypatch,
    *,
    cim_stdout="",
    cim_returncode=1,
    cim_exception=None,
    nvidia_stdout="",
    nvidia_returncode=1,
    nvidia_exception=None,
    pnputil_stdout="",
    pnputil_returncode=1,
    pnputil_exception=None,
):
    calls = []

    def fake_run(args, *a, **kwargs):
        calls.append((list(args), dict(kwargs)))
        command = args[0]
        if command == "powershell":
            if cim_exception is not None:
                raise cim_exception
            return _ProcResult(cim_returncode, cim_stdout)
        if command == "nvidia-smi":
            if nvidia_exception is not None:
                raise nvidia_exception
            return _ProcResult(nvidia_returncode, nvidia_stdout)
        if command == "pnputil":
            if pnputil_exception is not None:
                raise pnputil_exception
            return _ProcResult(pnputil_returncode, pnputil_stdout)
        raise AssertionError(f"unexpected subprocess: {args!r}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def _use_fake_registry(monkeypatch, tree):
    fake = _FakeWinreg(tree)
    monkeypatch.setattr(prov, "winreg", None)
    monkeypatch.setitem(sys.modules, "winreg", fake)
    return fake


def _use_windows_detection(monkeypatch):
    monkeypatch.setattr(prov.sys, "platform", "win32")
    monkeypatch.setattr(prov, "_VENDOR_IDS_CACHE", prov._UNSET)
    monkeypatch.setattr(prov, "_NVIDIA_GPU_CACHE", prov._UNSET)


def test_get_winreg_uses_sys_modules_without_override(monkeypatch):
    fake = _FakeWinreg(_build_reg_tree())
    monkeypatch.setattr(prov, "winreg", None)
    monkeypatch.setitem(sys.modules, "winreg", fake)
    assert prov._get_winreg() is fake


def test_get_winreg_prefers_explicit_override(monkeypatch):
    override = object()
    monkeypatch.setattr(prov, "winreg", override)
    monkeypatch.setitem(sys.modules, "winreg", object())
    assert prov._get_winreg() is override


def test_get_winreg_falls_back_to_import_without_override(monkeypatch):
    monkeypatch.setattr(prov, "winreg", None)
    monkeypatch.setattr(prov, "_winreg", None)
    monkeypatch.delitem(sys.modules, "winreg", raising=False)
    resolved = prov._get_winreg()
    if sys.platform.startswith("win"):
        assert resolved is not None
        assert hasattr(resolved, "OpenKey")
    else:
        assert resolved is None


def test_prompt_kind_windows_only_contract_is_documented():
    doc = prov.prompt_kind_for_device.__doc__ or ""
    assert "Windows 向けの" in doc
    assert "DirectML は Windows 専用" in doc
    root = Path(__file__).resolve().parent.parent
    english = (root / "README.md").read_text(encoding="utf-8")
    japanese = (root / "README_ja.md").read_text(encoding="utf-8")
    assert "Windows setup-prompt contract" in english
    assert "Windows 向けの起動プロンプト契約" in japanese


@pytest.mark.parametrize("vendor_id", [0x1002, 0x8086, 0x10DE])
def test_display_registry_fallback_extracts_vendors(monkeypatch, vendor_id):
    _use_windows_detection(monkeypatch)
    fake = _use_fake_registry(monkeypatch, _build_reg_tree(display_adapters={
        "0000": {
            "MatchingDeviceId":
                f"PCI\\VEN_{vendor_id:04X}&DEV_0001"
        },
    }))
    calls = _fake_detection_subprocess(monkeypatch, cim_returncode=1)
    assert prov.enumerate_gpu_vendor_ids() == [vendor_id]
    assert "pnputil" in [args[0] for args, _ in calls]
    assert not any(path.startswith(_PCI_ENUM_KEY) for path in fake.opened)


def test_display_registry_reads_configured_values_and_ignores_others(monkeypatch):
    _use_windows_detection(monkeypatch)
    _use_fake_registry(monkeypatch, _build_reg_tree(display_adapters={
        "0000": {
            "HardwareID": ["PCI\\VEN_1002&DEV_0001"],
            "CompatibleIDs": b"PCI\\VEN_8086&DEV_0002",
            "DriverDesc": "PCI\\VEN_1234&DEV_0003",
        },
        "0001": {"MatchingDeviceId": "PCI\\VEN_10DE&DEV_0004"},
    }))
    _fake_detection_subprocess(monkeypatch, cim_returncode=1)
    assert prov.enumerate_gpu_vendor_ids() == [0x1002, 0x8086, 0x10DE]


@pytest.mark.parametrize("vendor_id", [0x1002, 0x8086, 0x10DE])
def test_pci_registry_fallback_extracts_display_class_vendors(
    monkeypatch, vendor_id
):
    _use_windows_detection(monkeypatch)
    fake = _use_fake_registry(monkeypatch, _build_reg_tree(pci_devices={
        f"VEN_{vendor_id:04X}&DEV_0001": {
            "0000": {"ClassGUID": _DISPLAY_CLASS_GUID},
        },
        # ディスプレイクラスでない PCI デバイスは無視する。
        "VEN_10DE&DEV_9999": {
            "0000": {"ClassGUID": "{00000000-0000-0000-0000-000000000000}"},
        },
    }))
    calls = _fake_detection_subprocess(monkeypatch, cim_returncode=1)
    assert prov.enumerate_gpu_vendor_ids() == [vendor_id]
    assert "pnputil" in [args[0] for args, _ in calls]
    display_open = any(
        path.startswith(_DISPLAY_ADAPTER_CLASS_KEY) for path in fake.opened)
    pci_open = any(path.startswith(_PCI_ENUM_KEY) for path in fake.opened)
    assert display_open and pci_open


def test_pci_registry_fallback_accepts_class_guid_on_device_key(monkeypatch):
    _use_windows_detection(monkeypatch)
    _use_fake_registry(monkeypatch, _build_reg_tree(pci_devices={
        "VEN_1002&DEV_1234": {
            "__values__": {"ClassGUID": _DISPLAY_CLASS_GUID},
        },
    }))
    _fake_detection_subprocess(monkeypatch, cim_returncode=1)
    assert prov.enumerate_gpu_vendor_ids() == [0x1002]


def test_pci_registry_fallback_extracts_multiple_display_vendors(monkeypatch):
    _use_windows_detection(monkeypatch)
    _use_fake_registry(monkeypatch, _build_reg_tree(pci_devices={
        "VEN_1002&DEV_0001": {
            "0000": {"ClassGUID": _DISPLAY_CLASS_GUID},
        },
        "VEN_8086&DEV_0002": {
            "0000": {"ClassGUID": _DISPLAY_CLASS_GUID.upper()},
        },
    }))
    _fake_detection_subprocess(monkeypatch, cim_returncode=1)
    assert prov.enumerate_gpu_vendor_ids() == [0x1002, 0x8086]


def test_nvidia_smi_fallback_extracts_nvidia_and_skips_pnputil(monkeypatch):
    _use_windows_detection(monkeypatch)
    _use_fake_registry(monkeypatch, _build_reg_tree())
    calls = _fake_detection_subprocess(
        monkeypatch,
        cim_returncode=1,
        nvidia_returncode=0,
        nvidia_stdout="GPU 0: NVIDIA GeForce RTX 4070\n",
        pnputil_returncode=0,
        pnputil_stdout="PCI\\VEN_10DE&DEV_0001\n",
    )
    assert prov.enumerate_gpu_vendor_ids() == [0x10DE]
    commands = [args[0] for args, _ in calls]
    assert "nvidia-smi" in commands
    assert "pnputil" not in commands


@pytest.mark.parametrize("vendor_id", [0x1002, 0x8086, 0x10DE])
def test_pnputil_fallback_extracts_vendors(monkeypatch, vendor_id):
    _use_windows_detection(monkeypatch)
    fake = _use_fake_registry(monkeypatch, _build_reg_tree())
    calls = _fake_detection_subprocess(
        monkeypatch,
        cim_returncode=1,
        pnputil_returncode=0,
        pnputil_stdout=f"Instance ID: PCI\\VEN_{vendor_id:04X}&DEV_0001\n",
    )
    assert prov.enumerate_gpu_vendor_ids() == [vendor_id]
    assert fake.opened == []
    pnputil_calls = [
        (args, kwargs) for args, kwargs in calls if args[0] == "pnputil"]
    assert len(pnputil_calls) == 1
    args, kwargs = pnputil_calls[0]
    assert args == [
        "pnputil", "/enum-devices", "/connected", "/class", "Display"]
    assert kwargs.get("timeout")


def test_nonzero_probe_output_is_ignored(monkeypatch):
    _use_windows_detection(monkeypatch)
    _use_fake_registry(monkeypatch, _build_reg_tree(display_adapters={
        "0000": {"MatchingDeviceId": "PCI\\VEN_1002&DEV_0001"},
    }))
    calls = _fake_detection_subprocess(
        monkeypatch,
        cim_returncode=2,
        cim_stdout="PCI\\VEN_10DE&DEV_0001\n",
        pnputil_returncode=2,
        pnputil_stdout="PCI\\VEN_10DE&DEV_0002\n",
    )
    assert prov.enumerate_gpu_vendor_ids() == [0x1002]
    assert [args[0] for args, _ in calls].count("pnputil") == 1


def test_timeout_probe_failures_fall_through_to_next_path(monkeypatch):
    _use_windows_detection(monkeypatch)
    _use_fake_registry(monkeypatch, _build_reg_tree(display_adapters={
        "0000": {"MatchingDeviceId": "PCI\\VEN_1002&DEV_0001"},
    }))
    calls = _fake_detection_subprocess(
        monkeypatch,
        cim_exception=subprocess.TimeoutExpired("powershell", 10),
        pnputil_exception=subprocess.TimeoutExpired("pnputil", 10),
    )
    assert prov.enumerate_gpu_vendor_ids() == [0x1002]
    commands = [args[0] for args, _ in calls]
    assert "powershell" in commands and "pnputil" in commands


def test_cim_success_skips_all_fallback_paths(monkeypatch):
    _use_windows_detection(monkeypatch)
    fake = _use_fake_registry(monkeypatch, _build_reg_tree(display_adapters={
        "0000": {"MatchingDeviceId": "PCI\\VEN_1002&DEV_0001"},
    }))
    calls = _fake_detection_subprocess(
        monkeypatch,
        cim_returncode=0,
        cim_stdout="PCI\\VEN_10DE&DEV_0001\n",
    )
    assert prov.enumerate_gpu_vendor_ids() == [0x10DE]
    assert fake.opened == []
    assert [args[0] for args, _ in calls] == ["powershell"]


def test_display_registry_success_skips_pci_registry(monkeypatch):
    _use_windows_detection(monkeypatch)
    fake = _use_fake_registry(monkeypatch, _build_reg_tree(
        display_adapters={
            "0000": {"MatchingDeviceId": "PCI\\VEN_1002&DEV_0001"},
        },
        pci_devices={
            "VEN_10DE&DEV_0002": {
                "0000": {"ClassGUID": _DISPLAY_CLASS_GUID},
            },
        },
    ))
    calls = _fake_detection_subprocess(monkeypatch, cim_returncode=1)
    assert prov.enumerate_gpu_vendor_ids() == [0x1002]
    assert not any(path.startswith(_PCI_ENUM_KEY) for path in fake.opened)
    assert "pnputil" in [args[0] for args, _ in calls]


def test_connected_pnputil_success_skips_registry_paths(monkeypatch):
    _use_windows_detection(monkeypatch)
    fake = _use_fake_registry(monkeypatch, _build_reg_tree(
        display_adapters={
            "0000": {"MatchingDeviceId": "PCI\\VEN_1002&DEV_0001"},
        },
        pci_devices={
            "VEN_10DE&DEV_0002": {
                "0000": {"ClassGUID": _DISPLAY_CLASS_GUID},
            },
        },
    ))
    calls = _fake_detection_subprocess(
        monkeypatch, cim_returncode=1,
        pnputil_returncode=0,
        pnputil_stdout="PCI\\VEN_1002&DEV_0001\n")
    assert prov.enumerate_gpu_vendor_ids() == [0x1002]
    assert fake.opened == []
    assert [args[0] for args, _ in calls].count("pnputil") == 1


def test_first_successful_path_settles_without_nvidia(monkeypatch):
    _use_windows_detection(monkeypatch)
    fake = _use_fake_registry(monkeypatch, _build_reg_tree(pci_devices={
        "VEN_10DE&DEV_0001": {
            "0000": {"ClassGUID": _DISPLAY_CLASS_GUID},
        },
    }))
    calls = _fake_detection_subprocess(
        monkeypatch,
        cim_returncode=0,
        cim_stdout="PCI\\VEN_1002&DEV_0001\n",
        nvidia_returncode=0,
        nvidia_stdout="GPU 0: NVIDIA GeForce RTX 4070\n",
        pnputil_returncode=0,
        pnputil_stdout="PCI\\VEN_10DE&DEV_0002\n",
    )
    assert prov.enumerate_gpu_vendor_ids() == [0x1002]
    assert fake.opened == []
    assert [args[0] for args, _ in calls] == ["powershell"]


def test_all_vendor_detection_paths_fail_returns_none_and_caches(monkeypatch):
    _use_windows_detection(monkeypatch)
    _use_fake_registry(monkeypatch, _build_reg_tree())
    calls = _fake_detection_subprocess(
        monkeypatch,
        cim_exception=OSError("powershell missing"),
        pnputil_exception=OSError("pnputil missing"),
    )
    assert prov.enumerate_gpu_vendor_ids() is None
    assert prov.enumerate_gpu_vendor_ids() is None
    assert [args[0] for args, _ in calls].count("powershell") == 1
    assert [args[0] for args, _ in calls].count("pnputil") == 1


def test_fallback_detection_result_is_cached(monkeypatch):
    _use_windows_detection(monkeypatch)
    fake = _use_fake_registry(monkeypatch, _build_reg_tree(display_adapters={
        "0000": {"MatchingDeviceId": "PCI\\VEN_1002&DEV_0001"},
    }))
    calls = _fake_detection_subprocess(monkeypatch, cim_returncode=1)
    assert prov.enumerate_gpu_vendor_ids() == [0x1002]
    opened_once = len(fake.opened)
    assert prov.enumerate_gpu_vendor_ids() == [0x1002]
    assert len(fake.opened) == opened_once
    assert [args[0] for args, _ in calls].count("powershell") == 1


def test_enumeration_is_cached_and_skipped_for_explicit(monkeypatch):
    calls = {"n": 0}

    class _Proc:
        returncode = 0
        stdout = "PCI\\VEN_1002&DEV_1234\n"

    def fake_run(*args, **kwargs):
        calls["n"] += 1
        assert kwargs.get("creationflags"), "CREATE_NO_WINDOW must be passed on Windows"
        return _Proc()

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(prov, "_VENDOR_IDS_CACHE", prov._UNSET)
    if sys.platform.startswith("win"):
        first = prov.enumerate_gpu_vendor_ids()
        second = prov.enumerate_gpu_vendor_ids()
        assert first == second == [0x1002]
        assert calls["n"] == 1
    # 明示指定では列挙自体を呼ばない。
    monkeypatch.setattr(prov, "enumerate_gpu_vendor_ids",
                        lambda: (_ for _ in ()).throw(AssertionError("must not enumerate")))
    assert prov.resolve_runtime_route("directml") == "directml"
    assert prov.resolve_runtime_route("cpu") == "cpu"


def test_explicit_directml_unavailable_logs_reason(monkeypatch):
    logs: list[str] = []
    monkeypatch.setattr(prov, "_log_fn", lambda msg, *a, **k: logs.append(str(msg)))
    ort = _FakeOrt(["CPUExecutionProvider"])
    assert prov.resolve_providers("directml", ort_module=ort) == ["CPUExecutionProvider"]
    assert any("directml requested but falling back" in line for line in logs)


def _write_manifest(base: Path, payload: dict) -> None:
    root = base / "gpu_runtime"
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")


def _kinds_only_manifest(root: Path, order, *, complete=True) -> None:
    files = ([{"name": "onnxruntime.dll", "location": "capi"},
              {"name": "onnxruntime_pybind11_state.pyd", "location": "capi"},
              {"name": "onnxruntime_providers_shared.dll", "location": "capi"},
              {"name": "DirectML.dll", "location": "gpu_runtime"}] if complete
             else [{"name": "onnxruntime.dll", "location": "capi"}])
    for name in ("onnxruntime.dll", "onnxruntime_pybind11_state.pyd",
                 "onnxruntime_providers_shared.dll", "DirectML.dll"):
        # コアだけは差し替え検出のため root 側を既知の内容にする。
        (root / name).write_bytes(b"dml-core" if name == "onnxruntime.dll" else b"x")
    payload = {"schema": 1, "kinds": {kind: {"ort_version": "1.23.0", "files": files}
                                      for kind in order}}
    (root / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")


def test_gpu_runtime_ready_ignores_unknown_kinds(tmp_path, monkeypatch):
    """未知の kind 名（typo・将来種別）を完成種別として数えない。"""
    monkeypatch.setattr(prov, "_installed_ort_version", lambda *a, **k: "1.23.0")
    root = tmp_path / "gpu_runtime"
    root.mkdir()
    _kinds_only_manifest(root, ["bogus"])
    assert prov.gpu_runtime_ready(tmp_path) is False
    # 未知 kind が完成していても、既知種別が揃えば ready（辞書順に依らない）。
    for index, order in enumerate((["bogus", "directml"], ["directml", "bogus"])):
        base = tmp_path / f"order{index}"
        base.mkdir()
        root = base / "gpu_runtime"
        root.mkdir()
        _kinds_only_manifest(root, order)
        assert prov.gpu_runtime_ready(base) is True, order
    # 既知種別が不完全なら、未知 kind が完成していても ready でない。
    base = tmp_path / "broken"
    base.mkdir()
    root = base / "gpu_runtime"
    root.mkdir()
    _kinds_only_manifest(root, ["bogus"], complete=True)
    payload = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    payload["kinds"]["directml"] = {"ort_version": "1.23.0",
                                    "files": [{"name": "onnxruntime.dll", "location": "capi"}]}
    (root / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    assert prov.gpu_runtime_ready(base) is False


def test_kinds_only_directml_manifest_routes_prepare_and_preload_to_directml(tmp_path, monkeypatch):
    """kinds-only の DirectML でも、種別判定が ready 判定と一致して DirectML 経路になる。"""
    monkeypatch.setattr(prov, "_installed_ort_version", lambda *a, **k: "1.23.0")
    root = tmp_path / "gpu_runtime"
    root.mkdir()
    _kinds_only_manifest(root, ["directml"])
    capi = _fake_capi_env(tmp_path, monkeypatch)
    assert prov._manifest_kind(tmp_path) == "directml"
    assert prov.gpu_runtime_ready(tmp_path) is True
    # prepare_runtime: 種別未指定でも DirectML のコア差し替え経路を通る。
    assert prov.prepare_runtime(tmp_path) is True
    assert (capi / "onnxruntime.dll").read_bytes() == b"dml-core"

    # preload_gpu_dlls（明示モジュール）: DirectML をミラー後に CUDA preload しない。
    calls: list[dict] = []

    class _FakeOrt:
        __version__ = "1.23.0"

        def preload_dlls(self, **kwargs):
            calls.append(dict(kwargs))
            if kwargs.get("cuda"):
                raise AssertionError("directml runtime must not preload cuda")

    other = tmp_path / "second"
    other.mkdir()
    (other / "gpu_runtime").mkdir()
    _kinds_only_manifest(other / "gpu_runtime", ["directml"])
    capi2 = _fake_capi_env(other, monkeypatch)
    assert prov.preload_gpu_dlls(other, ort_module=_FakeOrt()) is True
    assert calls == []  # DirectML 経路は CUDA preload を呼ばない
    assert (capi2 / "onnxruntime.dll").read_bytes() == b"dml-core"


def test_read_ready_kind_check_without_ort_version(tmp_path):
    _write_manifest(tmp_path, {"schema": 1, "kind": "directml",
                               "files": [{"name": "onnxruntime.dll", "location": "capi"}]})
    (tmp_path / "gpu_runtime" / "onnxruntime.dll").write_bytes(b"core")
    # 旧形式で版が欠落するmanifestは使わない（dev側の厳格化をマージで取り込んだ）。
    assert prov._read_ready_files(tmp_path, kind="cuda") is None
    assert prov._read_ready_files(tmp_path, kind="directml") is None
    # 版が揃えば kind 不一致だけが弾かれる（DirectML は必須ファイルも要る）。
    for name in ("onnxruntime_pybind11_state.pyd",
                 "onnxruntime_providers_shared.dll", "DirectML.dll"):
        (tmp_path / "gpu_runtime" / name).write_bytes(b"x")
    _write_manifest(tmp_path, {"schema": 1, "kind": "directml", "ort_version": "1.23.0",
                               "files": [{"name": "onnxruntime.dll", "location": "capi"},
                                         {"name": "onnxruntime_pybind11_state.pyd", "location": "capi"},
                                         {"name": "onnxruntime_providers_shared.dll", "location": "capi"},
                                         {"name": "DirectML.dll", "location": "gpu_runtime"}]})

    class _FakeOrt:
        __version__ = "1.23.0"

    assert prov._read_ready_files(tmp_path, kind="cuda", ort_module=_FakeOrt()) is None
    assert prov._read_ready_files(tmp_path, kind="directml", ort_module=_FakeOrt()) is not None


def _prepare_runtime_subprocess(tmp_path: Path, *, preload_ort_first: bool) -> subprocess.CompletedProcess:
    site = tmp_path / "site"
    capi = site / "onnxruntime" / "capi"
    capi.mkdir(parents=True)
    (site / "onnxruntime" / "__init__.py").write_text("", encoding="utf-8")
    (capi / "onnxruntime.dll").write_bytes(b"old-core")
    base = tmp_path / "base"
    runtime = base / "gpu_runtime"
    runtime.mkdir(parents=True)
    (runtime / "onnxruntime.dll").write_bytes(b"new-dml-core")
    (runtime / "onnxruntime_pybind11_state.pyd").write_bytes(b"new-dml-pyd")
    (runtime / "onnxruntime_providers_shared.dll").write_bytes(b"new-dml-shared")
    (runtime / "DirectML.dll").write_bytes(b"dml")
    (runtime / "manifest.json").write_text(json.dumps({
        "schema": 1, "kind": "directml", "ort_version": "1.23.0",
        "files": [{"name": "onnxruntime.dll", "location": "capi"},
                  {"name": "onnxruntime_pybind11_state.pyd", "location": "capi"},
                  {"name": "onnxruntime_providers_shared.dll", "location": "capi"},
                  {"name": "DirectML.dll", "location": "gpu_runtime"}],
    }), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(site) + os.pathsep + str(ROOT)
    first = "import onnxruntime\n" if preload_ort_first else ""
    code = (
        first
        + "from tagger_engine.providers import prepare_runtime\n"
        + f"print(prepare_runtime({str(base)!r}))\n"
    )
    return subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=env,
                          capture_output=True, text=True, timeout=120, check=False)


def test_prepare_runtime_swaps_core_before_ort_import(tmp_path):
    if not sys.platform.startswith("win"):
        pytest.skip("windows-only runtime swap")
    proc = _prepare_runtime_subprocess(tmp_path, preload_ort_first=False)
    assert proc.returncode == 0, proc.stderr
    assert "True" in proc.stdout
    capi_core = tmp_path / "site" / "onnxruntime" / "capi" / "onnxruntime.dll"
    assert capi_core.read_bytes() == b"new-dml-core"


def test_prepare_runtime_after_ort_import_fails(tmp_path):
    if not sys.platform.startswith("win"):
        pytest.skip("windows-only runtime swap")
    proc = _prepare_runtime_subprocess(tmp_path, preload_ort_first=True)
    assert proc.returncode == 0, proc.stderr
    assert "False" in proc.stdout
    # スタブ環境では実DLLがロードされていないためファイル置換自体は起きうるが、
    # ロード済みなら成功扱いにしない契約（戻り値False）だけをここで固定する。


# --- 回帰テスト（prepare の種別連動・版ロック・コア復元・保留） ------------

def _two_kind_manifest(base: Path) -> Path:
    root = base / "gpu_runtime"
    root.mkdir(parents=True, exist_ok=True)
    (root / "onnxruntime.dll").write_bytes(b"dml-core")
    (root / "onnxruntime_pybind11_state.pyd").write_bytes(b"dml-pyd")
    (root / "onnxruntime_providers_shared.dll").write_bytes(b"dml-shared")
    (root / "DirectML.dll").write_bytes(b"dml")
    (root / "onnxruntime_providers_cuda.dll").write_bytes(b"cuda-prov")
    payload = {
        "schema": 1, "kind": "cuda", "ort_version": "1.23.0",
        "files": [{"name": "onnxruntime_providers_cuda.dll", "location": "capi"}],
        "kinds": {
            "cuda": {"ort_version": "1.23.0",
                     "files": [{"name": "onnxruntime_providers_cuda.dll", "location": "capi"}]},
            "directml": {"ort_version": "1.23.0",
                         "files": [{"name": "onnxruntime.dll", "location": "capi"},
                                   {"name": "onnxruntime_pybind11_state.pyd", "location": "capi"},
                                   {"name": "onnxruntime_providers_shared.dll", "location": "capi"},
                                   {"name": "DirectML.dll", "location": "gpu_runtime"}]},
        },
    }
    (root / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    return root


def _fake_capi_env(tmp_path, monkeypatch):
    capi = tmp_path / "site" / "onnxruntime" / "capi"
    capi.mkdir(parents=True)
    (capi / "onnxruntime.dll").write_bytes(b"orig-core")
    (capi / "onnxruntime_pybind11_state.pyd").write_bytes(b"orig-pyd")
    (capi / "onnxruntime_providers_shared.dll").write_bytes(b"orig-shared")
    monkeypatch.setattr(prov, "capi_dir", lambda *a, **k: capi)
    monkeypatch.setattr(prov, "_ort_loaded", lambda: False)
    monkeypatch.setattr(prov, "_installed_ort_version", lambda *a, **k: "1.23.0")
    monkeypatch.setattr(prov, "_directml_core_prepared", False)
    monkeypatch.setattr(prov, "_prepared_device", None)
    monkeypatch.setattr(prov, "_prepared_kind", None)
    monkeypatch.setattr(prov, "_prepared_ok", False)
    monkeypatch.setattr(prov, "_prepared_safe", False)
    return capi


def test_prepare_switches_target_kind_and_restores_core(tmp_path, monkeypatch):
    """両種別保持時も、設定値で差し替え対象とコア復元が切り替わる（#2）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)

    assert prov.prepare_runtime(tmp_path, device="directml") is True
    assert (capi / "onnxruntime.dll").read_bytes() == b"dml-core"
    bak = capi / "onnxruntime.dll.bak"
    assert bak.read_bytes() == b"orig-core"
    assert (capi / "onnxruntime.dll.bak.version").read_text(encoding="utf-8") == "1.23.0"

    # cuda へ切り替えると DirectML コアは原本へ戻り、CUDA provider がミラーされる。
    assert prov.prepare_runtime(tmp_path, device="cuda") is True
    assert (capi / "onnxruntime.dll").read_bytes() == b"orig-core"
    assert not bak.exists()
    assert (capi / "onnxruntime_pybind11_state.pyd").read_bytes() == b"orig-pyd"
    assert (capi / "onnxruntime_providers_shared.dll").read_bytes() == b"orig-shared"
    assert (capi / "onnxruntime_providers_cuda.dll").read_bytes() == b"cuda-prov"
    assert prov.prepare_failure_reason() is None


def test_prepare_cuda_success_sets_prepared_ok(tmp_path, monkeypatch):
    _two_kind_manifest(tmp_path)
    _fake_capi_env(tmp_path, monkeypatch)
    assert prov._prepared_ok_state() is False
    assert prov.prepare_runtime(tmp_path, device="cuda") is True
    assert prov._prepared_ok_state() is True
    assert prov._prepared_safe_state() is True


def test_prepare_directml_success_sets_prepared_ok(tmp_path, monkeypatch):
    _two_kind_manifest(tmp_path)
    _fake_capi_env(tmp_path, monkeypatch)
    assert prov._prepared_ok_state() is False
    assert prov.prepare_runtime(tmp_path, device="directml") is True
    assert prov._prepared_ok_state() is True
    assert prov._prepared_safe_state() is True


def test_prepare_gpu_unavailable_silent_sets_safe_and_clears_cache(tmp_path, monkeypatch):
    _fake_capi_env(tmp_path, monkeypatch)
    monkeypatch.setattr(prov, "_ort_cache", None)
    monkeypatch.setattr(prov, "_ort_load_attempted", True)
    assert prov.prepare_runtime(tmp_path, device="cuda") is False
    assert prov._prepared_safe_state() is True
    assert prov._prepared_ok_state() is False
    assert prov._prepared_kind_state() == "cuda"
    assert prov._prepared_device_state() == "cuda"
    assert prov.prepare_failure_reason() is None
    assert prov._ort_load_attempted is False


def test_prepare_directml_not_ready_partial_sets_safe_and_clears_cache(tmp_path, monkeypatch):
    root = _two_kind_manifest(tmp_path)
    (root / "DirectML.dll").unlink()
    _fake_capi_env(tmp_path, monkeypatch)
    monkeypatch.setattr(prov, "_ort_cache", None)
    monkeypatch.setattr(prov, "_ort_load_attempted", True)
    assert prov.prepare_runtime(tmp_path, device="directml") is False
    assert prov._prepared_safe_state() is True
    assert prov._prepared_ok_state() is False
    assert prov._prepared_kind_state() == "directml"
    assert prov._prepared_device_state() == "directml"
    reason = prov.prepare_failure_reason()
    assert reason and "directml GPU components are not ready" in reason
    assert prov._ort_load_attempted is False


def test_prepare_version_lock_blocks_old_core_before_import(tmp_path, monkeypatch):
    """manifest の版がインストール版と食い違う旧コアは、import 前でも差し替えない（#4）。"""
    root = _two_kind_manifest(tmp_path)
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    data["kinds"]["directml"]["ort_version"] = "0.0.1"
    data["ort_version"] = "1.23.0"
    (root / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    capi = _fake_capi_env(tmp_path, monkeypatch)

    assert prov.prepare_runtime(tmp_path, device="directml") is False
    assert (capi / "onnxruntime.dll").read_bytes() == b"orig-core"
    reason = prov.prepare_failure_reason()
    assert reason and "different onnxruntime version" in reason


def test_gpu_runtime_partial_is_per_kind(tmp_path, monkeypatch):
    """他種別が正常でも対象種別が未導入なら partial でない（#9）。"""
    monkeypatch.setattr(prov, "_installed_ort_version", lambda *a, **k: "1.23.0")
    root = _two_kind_manifest(tmp_path)
    assert prov.gpu_runtime_ready(tmp_path, provider_name="CUDAExecutionProvider") is True
    assert prov.gpu_runtime_partial(tmp_path, kind="cuda") is False
    assert prov.gpu_runtime_partial(tmp_path, kind="directml") is False

    # cuda側を壊すと cuda だけ partial になり、directml は巻き込まれない。
    (root / "onnxruntime_providers_cuda.dll").unlink()
    assert prov.gpu_runtime_partial(tmp_path, kind="cuda") is True
    assert prov.gpu_runtime_partial(tmp_path, kind="directml") is False


def test_preload_default_directml_prepares_without_importing_ort(tmp_path, monkeypatch):
    """公開API（モジュール指定なし）でも、ORTをロードせずにDirectML化できる（#3）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    loaded_before = "onnxruntime" in sys.modules

    assert prov.preload_gpu_dlls(tmp_path, device="directml") is True
    assert (capi / "onnxruntime.dll").read_bytes() == b"dml-core"
    assert ("onnxruntime" in sys.modules) == loaded_before or loaded_before


def test_fallback_reason_is_cleared_for_cpu_and_no_candidate(monkeypatch):
    """理由スロットは入口で消える（cpu・候補なしの早期 CPU でも残らない）。"""
    class _Ort:
        __version__ = "1.23.0"

        def get_available_providers(self):
            return ["CPUExecutionProvider"]

    prov._set_fallback_reason("stale")
    assert prov.resolve_providers("cpu", ort_module=_Ort()) == prov.CPU_ONLY
    assert prov.last_runtime_fallback_reason() is None

    prov._set_fallback_reason("stale")
    assert prov.resolve_providers("auto", ort_module=_Ort()) == prov.CPU_ONLY
    assert prov.last_runtime_fallback_reason() is None

    # onnxruntime 不在: auto は理由を残さず、明示指定だけ理由を記録する。
    prov._set_fallback_reason("stale")
    assert prov.resolve_providers("auto", ort_module=None) == prov.CPU_ONLY
    assert prov.last_runtime_fallback_reason() is None
    assert prov.resolve_providers("directml", ort_module=None) == prov.CPU_ONLY
    assert "onnxruntime is unavailable" in (prov.last_runtime_fallback_reason() or "")


def test_directml_manifest_requires_core_binding_and_shared_dll(tmp_path, monkeypatch):
    """DirectML はコア・バインディング・共有DLL・DirectML.dll が揃って初めて ready。

    各ケースで manifest を元に戻し、必須4件それぞれの欠落を個別に固定する。
    """
    monkeypatch.setattr(prov, "_installed_ort_version", lambda *a, **k: "1.23.0")
    root = _two_kind_manifest(tmp_path)
    original = (root / "manifest.json").read_text(encoding="utf-8")
    assert prov._read_ready_files(tmp_path, kind="directml") is not None
    for missing in ("onnxruntime.dll", "onnxruntime_pybind11_state.pyd",
                    "onnxruntime_providers_shared.dll", "DirectML.dll"):
        data = json.loads(original)
        data["kinds"]["directml"]["files"] = [
            entry for entry in data["kinds"]["directml"]["files"]
            if entry["name"] != missing]
        (root / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
        assert prov._read_ready_files(tmp_path, kind="directml") is None, missing
        (root / "manifest.json").write_text(original, encoding="utf-8")

    # location が capi でないと、名前が揃っていてもミラーされず差し替えが壊れる。
    for name in ("onnxruntime.dll", "onnxruntime_pybind11_state.pyd",
                 "onnxruntime_providers_shared.dll"):
        data = json.loads(original)
        for entry in data["kinds"]["directml"]["files"]:
            if entry["name"] == name:
                entry["location"] = "gpu_runtime"
        (root / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
        assert prov._read_ready_files(tmp_path, kind="directml") is None, name
        (root / "manifest.json").write_text(original, encoding="utf-8")


def test_directml_manifest_gate_uses_the_manifest_kind_when_caller_omits_it(tmp_path, monkeypatch):
    """呼び出し側 kind 未指定でも、manifest 自身の種別で必須ファイルを検査する。"""
    monkeypatch.setattr(prov, "_installed_ort_version", lambda *a, **k: "1.23.0")
    root = tmp_path / "gpu_runtime"
    root.mkdir(parents=True)
    for name in ("onnxruntime.dll", "onnxruntime_pybind11_state.pyd",
                 "onnxruntime_providers_shared.dll", "DirectML.dll"):
        (root / name).write_bytes(b"x")
    flat = {"schema": 1, "kind": "directml", "ort_version": "1.23.0", "files": [
        {"name": "onnxruntime.dll", "location": "capi"},
        {"name": "DirectML.dll", "location": "gpu_runtime"}]}
    (root / "manifest.json").write_text(json.dumps(flat), encoding="utf-8")
    # kind 未指定（公開の gpu_runtime_ready 経路）でも不完全な DirectML は ready でない。
    assert prov._read_ready_files(tmp_path) is None
    assert prov.gpu_runtime_ready(tmp_path) is False

    flat["files"] += [
        {"name": "onnxruntime_pybind11_state.pyd", "location": "capi"},
        {"name": "onnxruntime_providers_shared.dll", "location": "capi"}]
    (root / "manifest.json").write_text(json.dumps(flat), encoding="utf-8")
    assert prov.gpu_runtime_ready(tmp_path) is True

    # 旧形式 required（すべて gpu_runtime 直下）では capi 差し替えができない。
    (root / "manifest.json").write_text(json.dumps(
        {"required": ["onnxruntime.dll", "onnxruntime_pybind11_state.pyd",
                      "onnxruntime_providers_shared.dll", "DirectML.dll"],
         "kind": "directml", "ort_version": "1.23.0"}), encoding="utf-8")
    assert prov._read_ready_files(tmp_path) is None
    assert prov._read_ready_files(tmp_path, kind="directml") is None


def test_prepare_cuda_twice_tolerates_added_provider_without_backup(tmp_path, monkeypatch):
    """CUDA provider は .bak 無しで追加されるだけ。2回目の prepare を失敗させない。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    assert prov.prepare_runtime(tmp_path, device="cuda") is True
    assert (capi / "onnxruntime_providers_cuda.dll").is_file()
    assert not (capi / "onnxruntime_providers_cuda.dll.bak").exists()
    assert prov.prepare_runtime(tmp_path, device="cuda") is True
    assert prov.prepare_failure_reason() is None


def test_pending_finish_keeps_binding_without_backup(tmp_path, monkeypatch):
    """保留後始末でも、.bak の無いバインディングは消さず degraded 理由を残す。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime_pybind11_state.pyd").write_bytes(b"dml-pyd")
    root = tmp_path / "gpu_runtime"
    (root / "uninstall_pending.json").write_text(json.dumps(
        {"kinds": ["directml"], "files": ["onnxruntime_pybind11_state.pyd"],
         "capi": ["onnxruntime_pybind11_state.pyd"]}), encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    assert (capi / "onnxruntime_pybind11_state.pyd").read_bytes() == b"dml-pyd"
    assert not (root / "uninstall_pending.json").exists()
    assert "left in place" in (prov.prepare_failure_reason() or "")


def test_installed_ort_version_parses_init_without_import(tmp_path, monkeypatch):
    """版ロック用の版取得は import せず __init__.py から読める（#4）。"""
    pkg = tmp_path / "site" / "onnxruntime"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('__version__ = "9.8.7"\n', encoding="utf-8")
    monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    import importlib

    importlib.invalidate_caches()
    assert prov._installed_ort_version() == "9.8.7"


def test_prepare_not_ready_still_restores_original_core(tmp_path, monkeypatch):
    """対象種別が ready でなくても、残った差し替えコアは原本へ戻す（#1）。"""
    root = _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (root / "DirectML.dll").unlink()  # directml は不完全になる
    (capi / "onnxruntime.dll").write_bytes(b"dml-core")
    (capi / "onnxruntime.dll.bak").write_bytes(b"orig-core")
    (capi / "onnxruntime.dll.bak.version").write_text("1.23.0", encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="directml") is False
    assert (capi / "onnxruntime.dll").read_bytes() == b"orig-core"
    assert not (capi / "onnxruntime.dll.bak").exists()
    # 公開経路: 未整備の理由が prepare_failure_reason に出る。
    assert prov.prepare_failure_reason()


def test_mirror_rebacks_up_current_file_when_bak_is_stale(tmp_path, monkeypatch):
    """古い .bak があるままミラーしても、現在の原本を退避し直す（#4）。"""
    root = _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime_providers_cuda.dll").write_bytes(b"shipped-prov")
    (capi / "onnxruntime_providers_cuda.dll.bak").write_bytes(b"ancient-prov")
    (capi / "onnxruntime_providers_cuda.dll.bak.version").write_text(
        "0.0.1", encoding="utf-8")
    files = prov._read_ready_files(tmp_path, kind="cuda")
    assert files is not None

    prov._mirror_capi_files(files, root, prov._ORT_DEFAULT)
    assert (capi / "onnxruntime_providers_cuda.dll").read_bytes() == b"cuda-prov"
    assert (capi / "onnxruntime_providers_cuda.dll.bak").read_bytes() == b"shipped-prov"
    assert (capi / "onnxruntime_providers_cuda.dll.bak.version").read_text(
        encoding="utf-8") == "1.23.0"


def test_read_ready_required_form_checks_kind_and_version(tmp_path, monkeypatch):
    """旧形式 required manifest も種別・版を照合する（#9）。"""
    monkeypatch.setattr(prov, "_installed_ort_version", lambda *a, **k: "1.23.0")
    root = tmp_path / "gpu_runtime"
    root.mkdir(parents=True)
    (root / "a.dll").write_bytes(b"a")
    (root / "manifest.json").write_text(json.dumps(
        {"required": ["a.dll"], "kind": "cuda", "ort_version": "0.0.1"}), encoding="utf-8")
    assert prov._read_ready_files(tmp_path, kind="cuda") is None  # 版不一致

    (root / "manifest.json").write_text(json.dumps(
        {"required": ["a.dll"], "kind": "cuda", "ort_version": "1.23.0"}), encoding="utf-8")
    assert prov._read_ready_files(tmp_path, kind="directml") is None  # 種別不一致
    assert prov._read_ready_files(tmp_path, kind="cuda") is not None


def test_core_sha256_mismatch_is_not_ready(tmp_path, monkeypatch):
    """コアDLLのsha256が食い違えば ready でない（#11）。"""
    import hashlib as _hl

    monkeypatch.setattr(prov, "_installed_ort_version", lambda *a, **k: "1.23.0")
    root = _two_kind_manifest(tmp_path)
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    entry = data["kinds"]["directml"]["files"][0]
    assert entry["name"] == "onnxruntime.dll"
    entry["sha256"] = _hl.sha256(b"somebody-else").hexdigest()
    (root / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    assert prov._read_ready_files(tmp_path, kind="directml") is None

    entry["sha256"] = _hl.sha256(b"dml-core").hexdigest()
    (root / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    assert prov._read_ready_files(tmp_path, kind="directml") is not None


def test_make_cpu_session_options_zero_never_loads_ort(monkeypatch):
    """threads=0 では ORT をロードしない（#5）。"""
    from tagger_engine import core as _core

    def _boom():
        raise AssertionError("must not load onnxruntime")

    monkeypatch.setattr(_core, "_load_ort", _boom)
    assert _core.make_cpu_session_options(0) is None


def test_ort_version_public_api_reads_without_import(monkeypatch):
    """ort_version() は import せず版を返す（#5）。"""
    import tagger_engine

    stub = type(sys)("onnxruntime")
    stub.__version__ = "7.7.7"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", stub)
    assert tagger_engine.ort_version() == "7.7.7"


# --- 追加回帰テスト --------------------------------------------------------

def test_restore_core_when_dst_missing_and_bak_usable(tmp_path, monkeypatch):
    """dst欠落＋使える.bak では復元する（#1）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").unlink()
    (capi / "onnxruntime.dll.bak").write_bytes(b"orig-core")
    (capi / "onnxruntime.dll.bak.version").write_text("1.23.0", encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is True
    assert (capi / "onnxruntime.dll").read_bytes() == b"orig-core"
    # 公開経路: 復元成功なら理由を出さず、消費済み .bak を残さない。
    assert prov.prepare_failure_reason() is None
    assert not (capi / "onnxruntime.dll.bak").exists()
    assert not (capi / "onnxruntime.dll.bak.version").exists()


def test_restore_core_swapped_without_backup_records_reason(tmp_path, monkeypatch):
    """差し替え済みコア＋.bak無しは無言で成功にしない（#1）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").write_bytes(b"dml-core")  # rootコピーと一致＝差し替え済み

    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    assert "no backup" in (prov.prepare_failure_reason() or "")
    # 差し替えコピーはそのまま残し、勝手に .bak を作らない。
    assert (capi / "onnxruntime.dll").read_bytes() == b"dml-core"
    assert not (capi / "onnxruntime.dll.bak").exists()


def test_restore_core_old_swapped_copy_via_manifest_sha(tmp_path, monkeypatch):
    """rootコピーが更新済みでも、manifest sha一致の旧コピーは復元対象（#1）。"""
    import hashlib as _hl

    root = _two_kind_manifest(tmp_path)
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    data["kinds"]["directml"]["files"][0]["sha256"] = _hl.sha256(b"dml-core").hexdigest()
    (root / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    (root / "onnxruntime.dll").write_bytes(b"newer-dml-core")  # 再DLで置き換わった新コピー
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").write_bytes(b"dml-core")  # capiには旧差し替えコア
    (capi / "onnxruntime.dll.bak").write_bytes(b"orig-core")
    (capi / "onnxruntime.dll.bak.version").write_text("1.23.0", encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is True
    assert (capi / "onnxruntime.dll").read_bytes() == b"orig-core"


def test_mirror_does_not_rebackup_known_swapped_copy(tmp_path, monkeypatch):
    """dstが既知の差し替えコピーなら再退避で原本を上書きしない（#2）。"""
    import hashlib as _hl

    root = _two_kind_manifest(tmp_path)
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    data["kinds"]["directml"]["files"][0]["sha256"] = _hl.sha256(b"old-swapped").hexdigest()
    (root / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    (root / "onnxruntime.dll").write_bytes(b"new-core")
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").write_bytes(b"old-swapped")
    (capi / "onnxruntime.dll.bak").write_bytes(b"ancient-core")
    (capi / "onnxruntime.dll.bak.version").write_text("0.0.1", encoding="utf-8")

    files = [{"name": "onnxruntime.dll", "location": "capi"}]
    assert prov._mirror_capi_files(files, root, prov._ORT_DEFAULT) is True
    assert (capi / "onnxruntime.dll").read_bytes() == b"new-core"
    # .bak は差し替えコピーで上書きされず、スタンプも旧まま（公開順序の安全側）。
    assert (capi / "onnxruntime.dll.bak").read_bytes() == b"ancient-core"
    assert (capi / "onnxruntime.dll.bak.version").read_text(encoding="utf-8") == "0.0.1"


def test_mirror_same_size_different_content_is_not_skipped(tmp_path, monkeypatch):
    """サイズ一致だけではスキップせず内容を直す／失敗を伝播する（#6）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime_providers_cuda.dll").write_bytes(b"XXXX-XXXX")  # 同サイズ・別内容
    files = prov._read_ready_files(tmp_path, kind="cuda")
    assert files is not None
    assert prov._mirror_capi_files(files, tmp_path / "gpu_runtime", prov._ORT_DEFAULT) is True
    assert (capi / "onnxruntime_providers_cuda.dll").read_bytes() == b"cuda-prov"

    # ソース欠落は失敗として伝播する。
    assert prov._mirror_capi_files(
        [{"name": "nope.dll", "location": "capi"}], tmp_path / "gpu_runtime",
        prov._ORT_DEFAULT) is False


def test_prepare_cuda_propagates_mirror_failure(tmp_path, monkeypatch):
    """CUDA側prepareはミラー失敗を成功扱いにしない（#6）。"""
    _two_kind_manifest(tmp_path)
    _fake_capi_env(tmp_path, monkeypatch)
    monkeypatch.setattr(prov, "_mirror_capi_files", lambda *a, **k: False)

    assert prov.prepare_runtime(tmp_path, device="cuda") is False
    assert "could not be mirrored" in (prov.prepare_failure_reason() or "")


def test_corrupt_pending_marker_recovers_next_launch(tmp_path, monkeypatch):
    """破損markerは除去され、次回起動が詰まらない（#3）。"""
    _two_kind_manifest(tmp_path)
    _fake_capi_env(tmp_path, monkeypatch)
    (tmp_path / "gpu_runtime" / "uninstall_pending.json").write_text(
        "not json", encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    assert not (tmp_path / "gpu_runtime" / "uninstall_pending.json").exists()
    assert prov.prepare_runtime(tmp_path, device="cpu") is True


def test_session_active_provider_mismatch_is_recorded():
    """要求EPと実効EPの食い違いを理由として残す（#7）。"""

    class _FakeOrtMismatch:
        __version__ = "1.23.0"

        def get_available_providers(self):
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

        class _Sess:
            def get_providers(self):
                return ["CPUExecutionProvider"]

        def InferenceSession(self, *a, **k):
            return self._Sess()

    prov.make_session(Path("x.onnx"), prefer="directml", ort_module=_FakeOrtMismatch())
    reason = prov.last_runtime_fallback_reason()
    assert reason and "active provider" in reason


def test_prepare_silent_when_kind_cleanly_absent(tmp_path, monkeypatch):
    """未導入 (auto含む) は失敗として記録・表示しない（#5）。"""
    monkeypatch.setattr(prov, "_ort_loaded", lambda: False)
    assert prov.prepare_runtime(tmp_path, device="cuda") is False
    assert prov.prepare_failure_reason() is None


def test_pending_finish_keeps_shared_dll_without_backup(tmp_path, monkeypatch):
    """共有 DLL も .bak 無しで消さない（core / pyd と同じ残置＋degraded）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime_providers_shared.dll").write_bytes(b"dml-shared")
    root = tmp_path / "gpu_runtime"
    (root / "uninstall_pending.json").write_text(json.dumps(
        {"kinds": ["directml"], "files": ["onnxruntime_providers_shared.dll"],
         "capi": ["onnxruntime_providers_shared.dll"]}), encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    assert (capi / "onnxruntime_providers_shared.dll").read_bytes() == b"dml-shared"
    assert (capi / "onnxruntime_providers_shared.dll.leftover.json").is_file()
    assert not (root / "uninstall_pending.json").exists()
    assert "left in place" in (prov.prepare_failure_reason() or "")


def test_pending_finish_does_not_overwrite_someone_elses_file(tmp_path, monkeypatch):
    """保留後始末は、dst が我々のコピーでなければ .bak で上書きしない。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").write_bytes(b"reinstalled-original")  # 他者（原本）
    (capi / "onnxruntime.dll.bak").write_bytes(b"orig-core")
    (capi / "onnxruntime.dll.bak.version").write_text("1.23.0", encoding="utf-8")
    root = tmp_path / "gpu_runtime"
    (root / "uninstall_pending.json").write_text(json.dumps(
        {"kinds": ["directml"], "files": [], "capi": ["onnxruntime.dll"]}),
        encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is True
    assert (capi / "onnxruntime.dll").read_bytes() == b"reinstalled-original"
    assert not (capi / "onnxruntime.dll.bak").exists()


def test_restore_ignores_files_that_were_never_copied_into_capi(tmp_path, monkeypatch):
    """capi/ へ複製しないファイル（DirectML.dll）を「.bak 無し」と誤判定しない。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "DirectML.dll").write_bytes(b"dml")  # root と同内容・複製対象ではない

    assert prov.prepare_runtime(tmp_path, device="cpu") is True
    assert prov.prepare_failure_reason() is None
    assert (capi / "DirectML.dll").read_bytes() == b"dml"


def test_restore_validates_every_target_before_replacing_any(tmp_path, monkeypatch):
    """1件でも問題があれば何も置換しない（一部だけ戻った混成セットを作らない）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").write_bytes(b"dml-core")
    (capi / "onnxruntime.dll.bak").write_bytes(b"orig-core")
    (capi / "onnxruntime.dll.bak.version").write_text("0.0.1", encoding="utf-8")
    (capi / "onnxruntime_pybind11_state.pyd").write_bytes(b"dml-pyd")
    (capi / "onnxruntime_pybind11_state.pyd.bak").write_bytes(b"orig-pyd")
    (capi / "onnxruntime_pybind11_state.pyd.bak.version").write_text(
        "1.23.0", encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    assert "stale" in (prov.prepare_failure_reason() or "")
    # 検証で止まるため、使える pyd の .bak も消費されず置換もされない。
    assert (capi / "onnxruntime_pybind11_state.pyd").read_bytes() == b"dml-pyd"
    assert (capi / "onnxruntime_pybind11_state.pyd.bak").read_bytes() == b"orig-pyd"
    assert (capi / "onnxruntime.dll").read_bytes() == b"dml-core"


def test_replace_failure_reaches_the_public_prepare_reason(tmp_path, monkeypatch):
    """置換途中の失敗が prepare_runtime → prepare_failure_reason の条件文に載る。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    # root コピーと一致させて「我々の差し替え」と証明できる状態にする。
    (capi / "onnxruntime.dll").write_bytes(b"dml-core")
    (capi / "onnxruntime_pybind11_state.pyd").write_bytes(b"dml-pyd")
    for name in ("onnxruntime.dll", "onnxruntime_pybind11_state.pyd"):
        (capi / f"{name}.bak").write_bytes(b"orig")
        (capi / f"{name}.bak.version").write_text("1.23.0", encoding="utf-8")
    original_replace = prov.os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated replace failure")
        return original_replace(src, dst)

    monkeypatch.setattr(prov.os, "replace", flaky_replace)
    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    reason = prov.prepare_failure_reason() or ""
    assert "restore path" in reason and "persistent I/O failure" in reason
    # 1 件目は戻り、失敗した分は .bak ごと残る（次回の復元経路で再試行できる）。
    assert (capi / "onnxruntime.dll").read_bytes() == b"orig"
    assert (capi / "onnxruntime_pybind11_state.pyd.bak").read_bytes() == b"orig"


def test_restore_sees_leftover_records_outside_the_required_set(tmp_path, monkeypatch):
    """manifest も root コピーも消えた後でも、積み残し記録は復元対象として見える。

    必須集合に無い名前（旧版の記録を想定）でも、記録が残っていれば「.bak 無しの
    差し替えファイル」として理由が出る（黙って成功しない）。
    """
    root = _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "cudnn64_9.dll").write_bytes(b"our-copy")
    prov._record_leftover_core(capi / "cudnn64_9.dll")
    (root / "manifest.json").unlink()
    for name in ("onnxruntime.dll", "onnxruntime_pybind11_state.pyd",
                 "onnxruntime_providers_shared.dll", "DirectML.dll",
                 "onnxruntime_providers_cuda.dll"):
        (root / name).unlink()

    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    assert "cudnn64_9.dll" in (prov.prepare_failure_reason() or "")
    assert "no backup" in (prov.prepare_failure_reason() or "")


def _two_complete_kinds(base: Path, top: str, order: list[str]) -> Path:
    """両種別が完成した kinds manifest（top-level kind と kinds 順を別々に指定）。"""
    root = base / "gpu_runtime"
    root.mkdir(parents=True, exist_ok=True)
    for name in ("onnxruntime.dll", "onnxruntime_pybind11_state.pyd",
                 "onnxruntime_providers_shared.dll", "DirectML.dll",
                 "onnxruntime_providers_cuda.dll"):
        (root / name).write_bytes(b"dml-core" if name == "onnxruntime.dll" else b"x")
    dml_files = [{"name": "onnxruntime.dll", "location": "capi"},
                 {"name": "onnxruntime_pybind11_state.pyd", "location": "capi"},
                 {"name": "onnxruntime_providers_shared.dll", "location": "capi"},
                 {"name": "DirectML.dll", "location": "gpu_runtime"}]
    cuda_files = [{"name": "onnxruntime_providers_cuda.dll", "location": "capi"}]
    entries = {"directml": {"ort_version": "1.23.0", "files": dml_files},
               "cuda": {"ort_version": "1.23.0", "files": cuda_files}}
    payload = {"schema": 1, "kind": top,
               "kinds": {name: entries[name] for name in order}}
    (root / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    return root


def test_ready_and_manifest_kind_agree_when_kinds_order_disagrees_with_top(tmp_path, monkeypatch):
    """両種別完成＋top-level kind と kinds 順が不一致でも、採用種別が食い違わない。"""
    monkeypatch.setattr(prov, "_installed_ort_version", lambda *a, **k: "1.23.0")
    for top, order in (("cuda", ["directml", "cuda"]), ("directml", ["cuda", "directml"])):
        base = tmp_path / f"{top}-{order[0]}"
        base.mkdir()
        _two_complete_kinds(base, top, order)
        ready = prov._read_ready_files(base)
        assert ready is not None
        assert prov._manifest_kind(base) == top
        chosen = {entry["name"] for entry in ready}
        if top == "directml":
            assert "DirectML.dll" in chosen  # DirectML 経路のファイル群
        else:
            assert "DirectML.dll" not in chosen  # CUDA 経路のファイル群


def test_preload_uses_the_same_kind_as_the_ready_decision(tmp_path, monkeypatch):
    """top=cuda・kinds 先頭 directml でも、preload は CUDA（ミラー後に CUDA preload）。"""
    monkeypatch.setattr(prov, "_installed_ort_version", lambda *a, **k: "1.23.0")
    base = tmp_path / "case"
    base.mkdir()
    _two_complete_kinds(base, "cuda", ["directml", "cuda"])
    capi = _fake_capi_env(base, monkeypatch)
    calls: list[dict] = []

    class _FakeOrt:
        __version__ = "1.23.0"

        def preload_dlls(self, **kwargs):
            calls.append(dict(kwargs))

    assert prov.preload_gpu_dlls(base, ort_module=_FakeOrt()) is True
    assert calls and calls[0].get("cuda") is True
    # DirectML のコアには差し替わっていない（CUDA 経路を選んだ）。
    assert (capi / "onnxruntime.dll").read_bytes() == b"orig-core"


def test_residue_with_a_missing_target_does_not_block_verified_restores(tmp_path, monkeypatch):
    """基準集合外の .bak は dst 欠落・無スタンプでも復元を止めない（痕跡だけ残す）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").write_bytes(b"dml-core")
    (capi / "onnxruntime.dll.bak").write_bytes(b"orig-core")
    (capi / "onnxruntime.dll.bak.version").write_text("1.23.0", encoding="utf-8")
    # 無関係ファイルの .bak だけが残っている（dst 無し・スタンプ無し）。
    (capi / "foo.dll.bak").write_bytes(b"unknown")

    assert prov.prepare_runtime(tmp_path, device="cpu") is True
    assert prov.prepare_failure_reason() is None
    assert (capi / "onnxruntime.dll").read_bytes() == b"orig-core"  # 検証済み復元は実行
    assert (capi / "foo.dll.bak").is_file()  # 残骸は消さない
    notes = prov.runtime_residue_notes()
    assert any("foo.dll" in note for note in notes)


def test_residue_notes_are_refreshed_per_prepare_call(tmp_path, monkeypatch):
    """復元を通らない起動（DirectML ready）では古い痕跡を残さない。"""
    monkeypatch.setattr(prov, "_installed_ort_version", lambda *a, **k: "1.23.0")
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "foo.dll.bak").write_bytes(b"unknown")
    prov.prepare_runtime(tmp_path, device="cpu")
    assert prov.runtime_residue_notes()  # 1 回目は痕跡がある

    base = tmp_path / "second"
    base.mkdir()
    _two_complete_kinds(base, "directml", ["directml"])
    _fake_capi_env(base, monkeypatch)
    assert prov.prepare_runtime(base, device="directml") is True
    assert prov.runtime_residue_notes() == []  # 今回の prepare では痕跡なし


def test_restore_reports_residue_backups_without_blocking_verified_restores(tmp_path, monkeypatch):
    """基準集合外の .bak は痕跡として報告し、検証済みの復元を止めない。"""
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "cudnn64_9.dll").write_bytes(b"our-copy")
    (capi / "cudnn64_9.dll.bak").write_bytes(b"orig-cudnn")
    (capi / "cudnn64_9.dll.bak.version").write_text("1.23.0", encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is True
    assert prov.prepare_failure_reason() is None
    notes = prov.runtime_residue_notes()
    assert any("cudnn64_9.dll" in note for note in notes)
    # 痕跡のファイルは消さない（唯一のコピーかもしれない）。
    assert (capi / "cudnn64_9.dll.bak").is_file()
    assert (capi / "cudnn64_9.dll").read_bytes() == b"our-copy"


def test_restore_still_ignores_copiess_never_copied_into_capi(tmp_path, monkeypatch):
    """capi へ複製しないファイル（.bak も無い）は従来どおり問題化しない。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "DirectML.dll").write_bytes(b"dml")

    assert prov.prepare_runtime(tmp_path, device="cpu") is True
    assert prov.prepare_failure_reason() is None


def test_pending_finish_keeps_an_unusable_backup_and_reports_on_the_next_launch(
        tmp_path, monkeypatch):
    """dst 欠落＋復元不能な .bak は消さず、2 回目の起動でも沈黙成功にしない。"""
    root = _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").unlink()
    (capi / "onnxruntime.dll.bak").write_bytes(b"orig-core")  # 版スタンプ無し
    (root / "uninstall_pending.json").write_text(json.dumps(
        {"kinds": ["directml"], "files": [], "capi": ["onnxruntime.dll"]}),
        encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    reason = prov.prepare_failure_reason() or ""
    assert "onnxruntime.dll" in reason and "missing" in reason
    # 唯一のコピーかもしれない .bak は消さない。
    assert (capi / "onnxruntime.dll.bak").is_file()
    assert not (root / "uninstall_pending.json").exists()

    # marker が消えた後の起動でも、.bak を根拠に理由が出る（黙って成功しない）。
    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    second = prov.prepare_failure_reason() or ""
    assert "onnxruntime.dll" in second


def test_restore_reports_and_retries_after_a_replace_failure(tmp_path, monkeypatch):
    """置換途中の OSError は残りを次回へ回し、その旨を理由に残す。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").write_bytes(b"dml-core")
    (capi / "onnxruntime.dll.bak").write_bytes(b"orig-core")
    (capi / "onnxruntime.dll.bak.version").write_text("1.23.0", encoding="utf-8")
    (capi / "onnxruntime_pybind11_state.pyd").write_bytes(b"dml-pyd")
    (capi / "onnxruntime_pybind11_state.pyd.bak").write_bytes(b"orig-pyd")
    (capi / "onnxruntime_pybind11_state.pyd.bak.version").write_text(
        "1.23.0", encoding="utf-8")

    original_replace = prov.os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated replace failure")
        return original_replace(src, dst)

    monkeypatch.setattr(prov.os, "replace", flaky_replace)
    reason = prov._restore_original_core(tmp_path)
    monkeypatch.setattr(prov.os, "replace", original_replace)
    assert reason is not None
    assert "retried on a later launch that reaches the restore path" in reason

    # 1件目は戻り、失敗した分は .bak ごと残っている（次回で完了できる）。
    assert (capi / "onnxruntime.dll").read_bytes() == b"orig-core"
    assert (capi / "onnxruntime_pybind11_state.pyd").read_bytes() == b"dml-pyd"
    assert (capi / "onnxruntime_pybind11_state.pyd.bak").read_bytes() == b"orig-pyd"
    assert prov._restore_original_core(tmp_path) is None
    assert (capi / "onnxruntime_pybind11_state.pyd").read_bytes() == b"orig-pyd"


def test_gpu_runtime_ready_accepts_a_complete_kinds_only_manifest(tmp_path, monkeypatch):
    """kinds 形式のみ（top-level files 無し）でも、完成していれば kind 未指定で ready。"""
    monkeypatch.setattr(prov, "_installed_ort_version", lambda *a, **k: "1.23.0")
    root = tmp_path / "gpu_runtime"
    root.mkdir(parents=True)
    for name in ("onnxruntime.dll", "onnxruntime_pybind11_state.pyd",
                 "onnxruntime_providers_shared.dll", "DirectML.dll"):
        (root / name).write_bytes(b"x")
    manifest = {"schema": 1, "kinds": {"directml": {"ort_version": "1.23.0", "files": [
        {"name": "onnxruntime.dll", "location": "capi"},
        {"name": "onnxruntime_pybind11_state.pyd", "location": "capi"},
        {"name": "onnxruntime_providers_shared.dll", "location": "capi"},
        {"name": "DirectML.dll", "location": "gpu_runtime"}]}}}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert prov.gpu_runtime_ready(tmp_path) is True
    assert prov.gpu_runtime_ready(tmp_path, provider_name="DmlExecutionProvider") is True

    # 不完全ならどの種別も ready でない。
    manifest["kinds"]["directml"]["files"] = [
        entry for entry in manifest["kinds"]["directml"]["files"]
        if entry["name"] != "onnxruntime_pybind11_state.pyd"]
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert prov.gpu_runtime_ready(tmp_path) is False


def test_pending_finish_aggregates_degraded_reasons(tmp_path, monkeypatch):
    """複数の残置があっても、最後の 1 件で理由を上書きしない。"""
    root = _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").unlink()
    (capi / "onnxruntime_pybind11_state.pyd").unlink()
    for name in ("onnxruntime.dll", "onnxruntime_pybind11_state.pyd"):
        (capi / f"{name}.bak").write_bytes(b"orig")  # 版スタンプ無し＝復元不能
    (root / "uninstall_pending.json").write_text(json.dumps(
        {"kinds": ["directml"], "files": [],
         "capi": ["onnxruntime.dll", "onnxruntime_pybind11_state.pyd"]}),
        encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    reason = prov.prepare_failure_reason() or ""
    assert "onnxruntime.dll" in reason
    assert "onnxruntime_pybind11_state.pyd" in reason
    # どちらの .bak も残す（唯一のコピーかもしれない）。
    assert (capi / "onnxruntime.dll.bak").is_file()
    assert (capi / "onnxruntime_pybind11_state.pyd.bak").is_file()


def test_pending_finish_does_not_degrade_for_added_components(tmp_path, monkeypatch):
    """追加されただけの provider DLL の欠落は degraded にしない（原本が無い）。"""
    root = _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime_providers_cuda.dll").unlink(missing_ok=True)  # dst 欠落
    (capi / "onnxruntime_providers_cuda.dll.bak").write_bytes(b"stale")  # 復元不能な .bak
    (root / "uninstall_pending.json").write_text(json.dumps(
        {"kinds": ["cuda"], "files": [], "capi": ["onnxruntime_providers_cuda.dll"]}),
        encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is True
    assert prov.prepare_failure_reason() is None
    assert not (capi / "onnxruntime_providers_cuda.dll.bak").exists()


def test_pending_finish_core_without_backup_keeps_core_and_recovers(tmp_path, monkeypatch):
    """保留後始末でも .bak 無しの差し替え済みコアを消さない（#1）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").write_bytes(b"dml-core")
    root = tmp_path / "gpu_runtime"
    (root / "uninstall_pending.json").write_text(json.dumps(
        {"kinds": ["directml"], "files": ["onnxruntime.dll", "DirectML.dll"],
         "capi": ["onnxruntime.dll"]}), encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is False  # degraded（1回だけ）
    assert (capi / "onnxruntime.dll").read_bytes() == b"dml-core"  # コアは残置
    assert not (root / "uninstall_pending.json").exists()
    # 素性記録があるため次回以降も理由は残る（marker自体で詰まることはない）。
    assert prov.prepare_runtime(tmp_path, device="cpu") is False
    assert "no backup" in (prov.prepare_failure_reason() or "")


def test_leftover_core_provenance_prevents_rebackup_as_original(tmp_path, monkeypatch):
    """残置コアの素性を記録し、再導入時に原本として再退避しない（#1）。"""
    _two_kind_manifest(tmp_path)
    capi = _fake_capi_env(tmp_path, monkeypatch)
    (capi / "onnxruntime.dll").write_bytes(b"dml-core")  # rootコピー一致＝差し替え済み
    root = tmp_path / "gpu_runtime"
    (root / "uninstall_pending.json").write_text(json.dumps(
        {"kinds": ["directml"], "files": ["onnxruntime.dll", "DirectML.dll"],
         "capi": ["onnxruntime.dll"]}), encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="cpu") is False  # degraded（1回だけ）
    record = capi / "onnxruntime.dll.leftover.json"
    assert record.is_file(), "残置コアの素性が記録される"

    # 版更新後の再導入を模す: 新しいコアとDirectML一式を置き直す。
    (root / "onnxruntime.dll").write_bytes(b"new-core")
    (root / "DirectML.dll").write_bytes(b"dml")
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    data["kinds"]["directml"] = {"ort_version": "1.23.0", "files": [
        {"name": "onnxruntime.dll", "location": "capi"},
        {"name": "onnxruntime_pybind11_state.pyd", "location": "capi"},
        {"name": "onnxruntime_providers_shared.dll", "location": "capi"},
        {"name": "DirectML.dll", "location": "gpu_runtime"}]}
    data["kind"] = "directml"
    data["files"] = data["kinds"]["directml"]["files"]
    (root / "manifest.json").write_text(json.dumps(data), encoding="utf-8")

    assert prov.prepare_runtime(tmp_path, device="directml") is True
    assert (capi / "onnxruntime.dll").read_bytes() == b"new-core"
    # 旧コアは現行版スタンプ付き .bak（原本）として退避されていない。
    assert not (capi / "onnxruntime.dll.bak").exists()
    assert not record.exists()


