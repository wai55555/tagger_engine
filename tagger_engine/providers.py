"""ONNX Runtime Execution Provider の解決とフォールバック（GPU 対応の中核）。

設計の背景は docs/260910_gpu_acceleration_options.md、実装計画は
docs/260910_gpu_acceleration_impl_plan.md を参照。

要点:
- 既定は CPU。GPU（CUDA EP）は「GPU コンポーネントが gpu_runtime/ に揃い、
  かつ ONNX Runtime が CUDAExecutionProvider を報告し、かつセッション生成に
  成功した」ときだけ有効化する。
- 上記のどれか一つでも欠ければ CPUExecutionProvider へ静かに落ちる（起動は止めない）。
- onnx_device="cpu"（既定の実効値）のときのセッション生成は、この機能が入る前の
  ``providers=["CPUExecutionProvider"]`` とバイト等価。
- gpu_runtime/ が唯一の持ち出し可能な source of truth。provider DLL は ONNX
  Runtime の制約で onnxruntime の capi/ にも要るが、それは `preload_gpu_dlls()` が
  毎起動 gpu_runtime/ から自動で複製する（`_mirror_capi_files`）ので、gpu_runtime/
  フォルダをコピーするだけで別ビルド/別マシンでも動く（バージョン不一致は
  `_read_ready_files` が検出して「未整備」扱いにする）。

このモジュールはプラットフォーム非依存のロジックのみ（実際のダウンロードは
gpu_runtime.GpuRuntimeInstaller、起動時の preload 呼び出しは image_tagger_gui.main）。
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

# アプリ側のデバッグログは注入式にする（未注入時は無言）。
_log_fn = None


def set_log_fn(fn) -> None:
    global _log_fn
    _log_fn = fn


def log_dbg(message, *args, **kwargs) -> None:
    if _log_fn is not None:
        _log_fn(message, *args, **kwargs)

# onnxruntime はモジュール読込時には import しない。
# DirectML のコアDLL差し替えは import 前でないと効かないため、
# 初めて必要になったときに遅延ロードする。失敗後も外部修復に備えて
# 再試行できるよう、試行済みフラグで恒久的に塞がない。
_ort_cache = None
_ort_load_attempted = False
# 欠けると onnxruntime を import できなくなる capi ファイル。使える .bak が
# 無いまま消してはいけない（後始末の保留を含む）。
# manifest の ``kinds`` で受け付ける種別（未知の名前を完成扱いにしない）。
_KNOWN_KINDS = ("cuda", "directml")
# 復元対象の候補列挙で見つけた「我々の差し替えとは証明できない痕跡」の記録。
_runtime_residue: list[str] = []

_REQUIRED_CAPI_FILES = frozenset({
    "onnxruntime.dll",
    "onnxruntime_pybind11_state.pyd",
    "onnxruntime_providers_shared.dll",
})


_ORT_REQUIRED_ATTRS = ("InferenceSession", "SessionOptions", "get_available_providers")


def _ort_module_complete(module: Any) -> bool:
    """必須属性が callable な完成オブジェクトかを返す（属性取得の例外で落ちない）。

    ``sys.modules`` 由来の値は壊れた属性アクセスや非モジュール値であり得るため、
    完成判定は例外を外へ漏らさず False に倒す。必須属性が揃ったダックタイピング
    オブジェクトは従来どおり完成として扱う。
    """
    if module is None:
        return False
    for name in _ORT_REQUIRED_ATTRS:
        attr: Any = None
        with contextlib.suppress(Exception):
            attr = getattr(module, name, None)
        if not callable(attr):
            return False
    return True


def _load_ort():
    global _ort_cache, _ort_load_attempted
    if _ort_cache is not None:
        return _ort_cache
    module = sys.modules.get("onnxruntime")
    if _ort_module_complete(module):
        _ort_cache = module
        return _ort_cache
    # 部分初期化モジュールは採用せず通常 import へ倒す（他スレッドの import
    # 完了を待ち、完了した完成モジュールだけを採用する）。
    _ort_load_attempted = True
    try:
        import onnxruntime as _ort_module
    except Exception:  # noqa: BLE001 - DLL 不足等で任意の例外を投げ得る
        return None
    if not _ort_module_complete(_ort_module):
        return None
    _ort_cache = _ort_module
    return _ort_cache


def _clear_ort_load_failure_cache() -> None:
    """準備でコアが安全な状態に戻ったら、import 失敗の再試行禁止を解除する。"""
    global _ort_load_attempted
    if _ort_cache is None:
        _ort_load_attempted = False


def _ort_loaded() -> bool:
    return _ort_cache is not None or "onnxruntime" in sys.modules


# gpu_runtime/ は exe 隣（frozen）/ リポジトリルート（source）に置く。model.onnx と同じ層。
GPU_RUNTIME_DIRNAME = "gpu_runtime"
_MANIFEST_NAME = "manifest.json"
_PENDING_UNINSTALL_NAME = "uninstall_pending.json"
# 保留後始末で残置した差し替えファイルの素性記録の接尾辞（capi/<name> + これ）。
_LEFTOVER_SUFFIX = ".leftover.json"

CPU_ONLY: list[str] = ["CPUExecutionProvider"]

# 自動値（バッチ・ワーカー数）の分類で GPU 系に数える provider。
# DirectML 等の将来の provider 追加時にも自動値が CPU 扱いへ落ちないよう、
# 分類だけを先に持つ（provider 自体の追加は本仕様の対象外）。
GPU_PROVIDER_NAMES = frozenset({
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "TensorRTExecutionProvider",
    "TensorrtExecutionProvider",
})


def classify_provider(provider_name: str) -> str:
    """実効 provider 名を自動値用の分類（"gpu" / "cpu"）へ寄せる。"""
    return "gpu" if provider_name in GPU_PROVIDER_NAMES else "cpu"
CUDA_THEN_CPU: list[str] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
# 旧・DirectML 経路の名前だけの並び。現在の DirectML 経路はアダプタ候補を含む
# 列（``_directml_provider_chain()``）を返すためエンジン内部では使わない。
# 既存の利用側が import している可能性があるため互換目的で残している。
DML_THEN_CPU: list[str] = ["DmlExecutionProvider", "CPUExecutionProvider"]

# DirectML はアダプタを provider option でしか選べず、指定が無いと OS 既定の
# アダプタが使われる。高性能アダプタ優先 → device_id 0 → CPU の順に作り直す
# ための候補列。option が不正でも ORT は例外にせず黙って CPU へ落ちるため、
# 生成後は必ず実効 provider を確認する（``_make_directml_session``）。
DML_ADAPTER_CANDIDATES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("DmlExecutionProvider", {"performance_preference": "high_performance"}),
    ("DmlExecutionProvider", {"device_id": 0}),
)

# ``resolve_providers`` の戻り要素: provider 名、または名前＋provider option。
ProviderSpec = str | tuple[str, dict[str, Any]]


def _directml_provider_chain() -> list[ProviderSpec]:
    """DirectML 経路の候補列（高性能アダプタ → 既定アダプタ → CPU）。"""
    return [*((name, dict(options)) for name, options in DML_ADAPTER_CANDIDATES), *CPU_ONLY]

_VALID_DEVICES = ("auto", "cpu", "cuda", "directml")

# --- ランタイム振り分け（純粋関数＋ベンダー列挙） --------------------------
NVIDIA_VENDOR_ID = 0x10DE
_DISPLAY_CLASS_GUID = "{4d36e968-e325-11ce-bfc1-08002be10318}"
_DISPLAY_ADAPTER_CLASS_KEY = (
    "SYSTEM\\CurrentControlSet\\Control\\Class\\" + _DISPLAY_CLASS_GUID
)
_PCI_ENUM_KEY = r"SYSTEM\CurrentControlSet\Enum\PCI"
_DISPLAY_ADAPTER_VENDOR_VALUES = (
    "MatchingDeviceId", "HardwareID", "CompatibleIDs", "DeviceID",
)
_VENDOR_ID_RE = re.compile(r"VEN_([0-9A-Fa-f]{4})")


def route_from_vendor_ids(vendor_ids) -> str:
    """列挙したGPUベンダーIDから実行系を決める（純粋関数）。

    NVIDIA（0x10DE）があれば CUDA、それ以外（列挙失敗・空を含む）は DirectML。
    """
    try:
        ids = [int(v) for v in (vendor_ids or [])]
    except (TypeError, ValueError):
        return "directml"
    return "cuda" if NVIDIA_VENDOR_ID in ids else "directml"


def resolve_runtime_route(preference, vendor_ids=None) -> str:
    """設定値（auto/cuda/directml/cpu）と列挙結果から実行系を一択する。

    明示指定（cuda/directml/cpu）は列挙によらずその値を採る。auto は
    ``prompt_kind_for_device`` と同一の判定を使う（NVIDIA 実機確認を優先し、
    NVIDIA が確認できた場合はベンダー列挙を実行しない）ため、提案側と
    セッション側で判定がずれることはない。列挙不能・空でも既定は DirectML で、
    Windows 向けの起動プロンプト側も同じく DirectML を提案する。
    """
    device = _normalize_device(preference)
    if device in ("cuda", "directml", "cpu"):
        return device
    has_nvidia = has_nvidia_gpu()
    if vendor_ids is not None:
        ids = vendor_ids
    elif has_nvidia:
        ids = None
    else:
        ids = enumerate_gpu_vendor_ids()
    kind = prompt_kind_for_device("auto", ids, has_nvidia=has_nvidia)
    return kind or "directml"


def prompt_kind_for_device(device, vendor_ids, *, has_nvidia: bool) -> str | None:
    """起動時プロンプトで提案すべきコンポーネント種別（無ければ None）。

    明示指定（cuda/directml）は列挙結果に依らずその種別を提案する。
    auto は NVIDIA 実機確認を優先し、それ以外は列挙できたアダプタから
    振り分ける。列挙不能・空の場合も DirectML を提案し、
    ``resolve_runtime_route`` の既定と一致させる。これは Windows 向けの
    起動プロンプト契約であり、DirectML は Windows 専用である。非 Windows の
    呼び出し側は DirectML の導入を提案しないこと。
    """
    pref = _normalize_device(device)
    if pref == "cpu":
        return None
    if pref in ("cuda", "directml"):
        return pref
    if has_nvidia:
        return "cuda"
    if not vendor_ids:
        return "directml"
    return route_from_vendor_ids(vendor_ids)


_UNSET: Any = object()
_VENDOR_IDS_CACHE: Any = _UNSET
_NVIDIA_GPU_CACHE: Any = _UNSET

try:
    import winreg as _winreg
except ImportError:  # pragma: no cover - non-Windows
    _winreg = None
_ORIGINAL_WINREG = _winreg

# テストや非Windows環境からの差し替え用。通常は sys.modules の実体を使う。
winreg: Any = None


def _get_winreg() -> Any:
    override = globals().get("winreg")
    if override is not None:
        return override
    if _winreg is not _ORIGINAL_WINREG and _winreg is not None:
        return _winreg
    module = sys.modules.get("winreg")
    if module is not None:
        return module
    if _winreg is not None:
        return _winreg
    try:
        import winreg as module
        return module
    except ImportError:
        return None


def _call_or_none(target: Any, name: str, *args: Any) -> Any:
    result = None
    with contextlib.suppress(Exception):
        result = getattr(target, name)(*args)
    return result


def _close_registry_key(winreg_module: Any, key: Any) -> None:
    close = getattr(winreg_module, "CloseKey", None)
    if callable(close):
        with contextlib.suppress(Exception):
            close(key)


def _add_vendor_ids_from_value(value: Any, found: list[int]) -> None:
    if isinstance(value, str):
        for match in _VENDOR_ID_RE.findall(value):
            vendor_id = int(match, 16)
            if vendor_id not in found:
                found.append(vendor_id)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _add_vendor_ids_from_value(item, found)
    elif isinstance(value, bytes):
        _add_vendor_ids_from_value(value.decode("utf-8", "ignore"), found)


def _query_registry_value(winreg_module: Any, key: Any, name: str) -> Any:
    result = _call_or_none(winreg_module, "QueryValueEx", key, name)
    if not isinstance(result, tuple) or not result:
        return None
    return result[0]


def _run_probe_command(args: list[str], *, timeout: int) -> Any:
    result = None
    with contextlib.suppress(Exception):
        import subprocess

        kwargs: dict[str, Any] = {
            "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
        }
        result = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout,
            check=False, **kwargs)
    return result


def _try_detector(detector: Any) -> list[int] | None:
    result = None
    with contextlib.suppress(Exception):
        result = detector()
    return result if isinstance(result, list) else None


def _vendor_ids_from_cim() -> list[int] | None:
    """現行主経路: PowerShell CIM の Win32_VideoController。"""
    proc = _run_probe_command(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_VideoController).PNPDeviceID"],
        timeout=10)
    if proc is None:
        return None
    if getattr(proc, "returncode", 1) != 0 or not getattr(proc, "stdout", None):
        return None
    found: list[int] = []
    _add_vendor_ids_from_value(proc.stdout, found)
    return found or None


def _vendor_ids_from_display_registry() -> list[int] | None:
    """代替経路: ディスプレイアダプタクラスのサブキーから VEN_xxxx を読む。"""
    winreg_module = _get_winreg()
    if winreg_module is None:
        return None
    class_key = _call_or_none(
        winreg_module, "OpenKey",
        winreg_module.HKEY_LOCAL_MACHINE, _DISPLAY_ADAPTER_CLASS_KEY)
    if class_key is None:
        return None
    found: list[int] = []
    try:
        index = 0
        while True:
            subkey_name = _call_or_none(
                winreg_module, "EnumKey", class_key, index)
            if not isinstance(subkey_name, str):
                break
            index += 1
            subkey = _call_or_none(
                winreg_module, "OpenKey", class_key, subkey_name)
            if subkey is None:
                continue
            try:
                for value_name in _DISPLAY_ADAPTER_VENDOR_VALUES:
                    value = _query_registry_value(
                        winreg_module, subkey, value_name)
                    _add_vendor_ids_from_value(value, found)
            finally:
                _close_registry_key(winreg_module, subkey)
    finally:
        _close_registry_key(winreg_module, class_key)
    return found or None


def _is_display_class_guid(value: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return any(_is_display_class_guid(item) for item in value)
    return (
        isinstance(value, str)
        and value.strip().lower() == _DISPLAY_CLASS_GUID.lower()
    )


def _registry_key_is_display(winreg_module: Any, key: Any) -> bool:
    value = _query_registry_value(winreg_module, key, "ClassGUID")
    return _is_display_class_guid(value)


def _pci_device_key_is_display(winreg_module: Any, device_key: Any) -> bool:
    if _registry_key_is_display(winreg_module, device_key):
        return True
    index = 0
    while True:
        child_name = _call_or_none(
            winreg_module, "EnumKey", device_key, index)
        if not isinstance(child_name, str):
            break
        index += 1
        child_key = _call_or_none(
            winreg_module, "OpenKey", device_key, child_name)
        if child_key is None:
            continue
        try:
            if _registry_key_is_display(winreg_module, child_key):
                return True
        finally:
            _close_registry_key(winreg_module, child_key)
    return False


def _vendor_ids_from_pci_registry() -> list[int] | None:
    """代替経路: Enum\\PCI でディスプレイクラスの ClassGUID を持つ VEN_xxxx。"""
    winreg_module = _get_winreg()
    if winreg_module is None:
        return None
    pci_key = _call_or_none(
        winreg_module, "OpenKey",
        winreg_module.HKEY_LOCAL_MACHINE, _PCI_ENUM_KEY)
    if pci_key is None:
        return None
    found: list[int] = []
    try:
        index = 0
        while True:
            device_name = _call_or_none(
                winreg_module, "EnumKey", pci_key, index)
            if not isinstance(device_name, str):
                break
            index += 1
            device_ids: list[int] = []
            _add_vendor_ids_from_value(device_name, device_ids)
            if not device_ids:
                continue
            device_key = _call_or_none(
                winreg_module, "OpenKey", pci_key, device_name)
            if device_key is None:
                continue
            try:
                if _pci_device_key_is_display(winreg_module, device_key):
                    for vendor_id in device_ids:
                        if vendor_id not in found:
                            found.append(vendor_id)
            finally:
                _close_registry_key(winreg_module, device_key)
    finally:
        _close_registry_key(winreg_module, pci_key)
    return found or None


def _vendor_ids_from_nvidia_smi() -> list[int] | None:
    """検出経路: nvidia-smi（現行 has_nvidia_gpu。NVIDIA の有無のみ）。"""
    return [NVIDIA_VENDOR_ID] if has_nvidia_gpu() else None


def _vendor_ids_from_pnputil() -> list[int] | None:
    """代替経路: pnputil /enum-devices /connected /class Display の出力から VEN_xxxx。"""
    proc = _run_probe_command(
        ["pnputil", "/enum-devices", "/connected", "/class", "Display"],
        timeout=10)
    if proc is None:
        return None
    if getattr(proc, "returncode", 1) != 0 or not getattr(proc, "stdout", None):
        return None
    found: list[int] = []
    _add_vendor_ids_from_value(proc.stdout, found)
    return found or None


def enumerate_gpu_vendor_ids() -> list[int] | None:
    """Windows のGPUアダプタ列挙でベンダーIDを得る（全経路失敗時は None）。

    非Windows・全経路失敗はすべて None（呼び出し側は DirectML へ倒す）。
    ctypes によるDXGI直接呼び出しはプロセスを不安定にしうるため使わない。
    現存デバイスを確認できる経路をレジストリ経路より先に試す:
    PowerShell CIM（Win32_VideoController.PNPDeviceID）、nvidia-smi
    （NVIDIA の有無のみ）、pnputil /enum-devices /connected /class Display、
    ディスプレイアダプタクラスレジストリ（MatchingDeviceId 等）、
    PCI 列挙レジストリ（ClassGUID がディスプレイクラスのもの）。
    1経路でもベンダーIDが得られたらそこで確定して残りは実行しない
    （NVIDIA を含まない部分的なID一覧でも、その経路の取得結果を正として
    確定する）。各経路の失敗は例外を外へ出さず次の経路へ進む。結果
    （None を含む）は現行どおりキャッシュする。
    """
    if not sys.platform.startswith("win"):
        return None
    global _VENDOR_IDS_CACHE
    if _VENDOR_IDS_CACHE is not _UNSET:
        return list(_VENDOR_IDS_CACHE) if _VENDOR_IDS_CACHE is not None else None
    vendor_ids: list[int] | None = None
    for detector in (
        _vendor_ids_from_cim,
        _vendor_ids_from_nvidia_smi,
        _vendor_ids_from_pnputil,
        _vendor_ids_from_display_registry,
        _vendor_ids_from_pci_registry,
    ):
        vendor_ids = _try_detector(detector)
        if vendor_ids:
            break
    if not vendor_ids:
        vendor_ids = None
    _VENDOR_IDS_CACHE = vendor_ids
    return list(vendor_ids) if vendor_ids is not None else None


# ``ort_module`` 引数の「未指定」を表すセンチネル。None は「onnxruntime が無い」を
# 意味する正当な値なので区別する必要がある。
_ORT_DEFAULT = object()


def _resolve_ort(ort_module: Any):
    return _load_ort() if ort_module is _ORT_DEFAULT else ort_module


def capi_dir(ort_module: Any = _ORT_DEFAULT) -> Path | None:
    """onnxruntime パッケージの capi/ ディレクトリ（provider DLL の設置先）。

    frozen ビルドでも `onnxruntime/__file__` は `_internal/onnxruntime/__init__.py` を
    指すので、その隣の capi/ が得られる。onnxruntime が無い / 場所を特定できない
    ときは None。
    """
    if ort_module is _ORT_DEFAULT:
        # import 前でも場所が分かるよう、実行せずに spec から辿る。
        try:
            spec = importlib.util.find_spec("onnxruntime")
        except (ImportError, OSError, ValueError):
            return None
        locations = list(getattr(spec, "submodule_search_locations", None) or []) if spec else []
        if locations:
            return Path(locations[0]) / "capi"
        origin = getattr(spec, "origin", None) if spec else None
        if not origin:
            return None
        return Path(origin).resolve().parent / "capi"
    mod = _resolve_ort(ort_module)
    path = getattr(mod, "__file__", None)
    if not path:
        return None
    try:
        return Path(path).resolve().parent / "capi"
    except (OSError, ValueError):  # pragma: no cover - defensive
        return None


def _installed_ort_version(ort_module: Any = _ORT_DEFAULT) -> str | None:
    """インストール済み onnxruntime の版を、import せずに得る。

    差し替え前の版ロック（旧コアを被せて ORT 自体を壊さない）には、
    「ロード済みかどうか」に依らず版を知る必要がある。ロード済みなら
    ``__version__`` を、未ロードなら配布メタデータ／``__init__.py`` の
    ``__version__`` 定義から読む（実行しない）。どれも得られなければ None
    （＝照合不能として従来どおり通す。スタブや壊れたインストールで
    準備自体を止めないため）。
    """
    if ort_module is not _ORT_DEFAULT:
        version = getattr(ort_module, "__version__", None) if ort_module is not None else None
        return str(version) if version else None
    loaded = sys.modules.get("onnxruntime")
    if loaded is not None:
        version = getattr(loaded, "__version__", None)
        if version:
            return str(version)
    try:
        spec = importlib.util.find_spec("onnxruntime")
    except (ImportError, OSError, ValueError):
        spec = None
    origin = getattr(spec, "origin", None) if spec else None
    if origin:
        # 実際に解決されるパッケージが正本。ここに版が書かれていなければ
        # 照合不能として None を返し（別インストールのメタデータで誤判定しない）、
        # メタデータへは進まない。本物の onnxruntime は必ず __version__ を持つ。
        try:
            text = Path(origin).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        match = re.search(r"^__version__\s*=\s*['\"]([^'\"]+)['\"]", text, re.MULTILINE)
        return match.group(1) if match else None
    for dist in ("onnxruntime-gpu", "onnxruntime-directml", "onnxruntime"):
        try:
            version = importlib.metadata.version(dist)
        except (ImportError, ValueError, TypeError):
            version = None  # 未インストールの配布名は通常経路
        if version:
            return str(version)
    return None


def _manifest_version_matches(manifest_version: Any, ort_module: Any = _ORT_DEFAULT) -> bool:
    """manifest の ``ort_version`` がインストール済み版と一致するか。

    版が書かれていない／インストール側の版が特定できない場合は True
    （従来どおり照合をスキップ）。特定できて食い違うときだけ False。
    import 前でも効くよう ``_installed_ort_version`` で引く。
    """
    if not isinstance(manifest_version, str) or not manifest_version:
        return True
    installed = _installed_ort_version(ort_module)
    return installed is None or installed == manifest_version


# --- 差し替え（コアDLLミラー）の .bak スタンプ -------------------------------
# capi/ のファイルを差し替える前に原本を `<name>.bak` へ退避するが、.bak は
# いつの版の原本か分からないと、復元した瞬間に別版コアで ORT が壊れる
# （アプリ更新で capi が再生成されなかった旧環境／pip 更新で残った .bak）。
# 退避時に版スタンプ `<name>.bak.version` を併記し、復元はスタンプと
# 現在のインストール版が一致するときだけ行う。スタンプが無い旧 .bak は
# 版を保証できないため復元しない。

def _backup_stamp_path(backup: Path) -> Path:
    return backup.with_name(backup.name + ".version")


def _read_backup_version(backup: Path) -> str | None:
    try:
        text = _backup_stamp_path(backup).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text or None


def _backup_usable(backup: Path, ort_module: Any = _ORT_DEFAULT) -> bool:
    """``backup`` が現在のインストール版の原本だと保証できるか。"""
    if not backup.is_file():
        return False
    stamped = _read_backup_version(backup)
    if not stamped:
        return False
    installed = _installed_ort_version(ort_module)
    return installed is not None and installed == stamped


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.is_file() and b.is_file() and _file_sha256(a) == _file_sha256(b)
    except OSError:
        return False


def _drop_backup(backup: Path) -> None:
    for target in (backup, _backup_stamp_path(backup)):
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass


# 既定の基底パスはアプリ側から注入する（「基準ディレクトリを返す引数なし
# callable」を渡す）。未注入時は _base_dir() がパッケージ親ディレクトリを返し、
# カレントディレクトリは使わない。
_default_base_dir_fn = None


def set_default_base_dir(fn) -> None:
    global _default_base_dir_fn
    _default_base_dir_fn = fn


def _base_dir(base_dir: Path | None) -> Path:
    if base_dir is not None:
        return Path(base_dir)
    if _default_base_dir_fn is not None:
        return Path(_default_base_dir_fn())
    # Never fall back to cwd: a source launch from an unrelated directory could
    # otherwise load DLLs from that directory's gpu_runtime/.
    return Path(__file__).resolve().parent.parent

def gpu_runtime_dir(base_dir: Path | None = None) -> Path:
    """GPU コンポーネントの設置ディレクトリ（存在は保証しない）。"""
    return _base_dir(base_dir) / GPU_RUNTIME_DIRNAME


def _is_safe_filename(name: Any) -> bool:
    """A single path component, no separators, no `.`/`..`/empty/drive-qualified.

    Duplicated from `gpu_runtime._is_safe_filename` rather than imported: this
    module is the lower-level one (`gpu_runtime.py` imports `capi_dir`/
    `gpu_runtime_dir` from here), so importing back would be circular.

    Applied to every manifest-sourced filename here before it's joined onto
    `gpu_runtime_dir()` (`_read_ready_files`) or `capi_dir()` (`_mirror_capi_files`)
    (cubic review, PR #22, confidence 8): a tampered/corrupted `manifest.json` with
    a `"../../..."` or `"C:evil.dll"` name could otherwise make `_mirror_capi_files`
    read from and write to arbitrary paths outside `gpu_runtime/`/`capi/` - the same
    class of bug `gpu_runtime.uninstall()` was already hardened against.
    """
    return (isinstance(name, str) and name not in ("", ".", "..")
            and "/" not in name and "\\" not in name and ":" not in name)


def _declared_kinds(data: dict) -> list[str]:
    """manifest が宣言している既知の種別（top-level kind を先頭に）。

    ``kinds`` 形式のみの manifest（top-level ``files`` の鏡写しが無い形）でも
    種別を失わないようにする。未知の名前は無視する。
    """
    declared: list[str] = []
    top = data.get("kind")
    if isinstance(top, str) and top in _KNOWN_KINDS:
        declared.append(top)
    kinds_data = data.get("kinds")
    kinds: dict = kinds_data if isinstance(kinds_data, dict) else {}
    for name in kinds:
        if name in _KNOWN_KINDS and name not in declared:
            declared.append(name)
    return declared


def _manifest_kind(base_dir: Path | None = None) -> str:
    """gpu_runtime/manifest.json の種別（無ければ旧形式として cuda）。

    ``kinds`` 形式のみの manifest でも宣言種別を返し、ready 判定と同じ種別を
    prepare / preload に伝える。複数種別があるときは「完成している種別」を
    優先し、どれも完成していなければ宣言順の先頭を返す（呼び出し側が未整備と
    判定できるようにする）。
    """
    try:
        data = json.loads((gpu_runtime_dir(base_dir) / _MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "cuda"
    if not isinstance(data, dict):
        return "cuda"
    declared = _declared_kinds(data)
    if not declared:
        return "cuda"
    root = gpu_runtime_dir(base_dir)
    kinds = data.get("kinds") if isinstance(data.get("kinds"), dict) else {}
    for name in declared:
        entry = kinds.get(name) if isinstance(kinds, dict) else None
        if _ready_files_for_kind(root, data, entry, name, _ORT_DEFAULT) is not None:
            return name
    return declared[0]


def _kind_for_provider(provider_name: str | None) -> str | None:
    if provider_name == "DmlExecutionProvider":
        return "directml"
    if provider_name in ("CUDAExecutionProvider", "TensorRTExecutionProvider", "TensorrtExecutionProvider"):
        return "cuda"
    return None


# --- prepare_runtime の結果記録 ---------------------------------------------
# 起動の入口では GUI ログへまだ出せない（ログ注入前）ため、失敗理由をここに
# 残し、GUI が起動後に拾って表示する。成功時は理由を消す。
_prepare_failure_reason: str | None = None
_last_fallback_reason: str | None = None
_prepared_device: str | None = None
_prepared_kind: str | None = None
_prepared_ok: bool = False
_prepared_safe: bool = False


def prepare_failure_reason() -> str | None:
    """直近の ``prepare_runtime`` 失敗理由（無ければ None）。GUI 表示用。"""
    return _prepare_failure_reason


def _prepared_kind_state() -> str | None:
    """直近の prepare が対象とした種別（cuda/directml。cpu時・未実行は None）。"""
    return _prepared_kind


def _prepared_device_state() -> str | None:
    """直近の prepare に渡された device（未実行は None）。"""
    return _prepared_device


def _prepared_ok_state() -> bool:
    """直近の prepare_runtime が成功したか（未実行・失敗は False）。"""
    return _prepared_ok


def _prepared_safe_state() -> bool:
    """直近の prepare_runtime がコア安全な状態で終わったか（成功または GPU 未整備）。"""
    return _prepared_safe


def _capture_prepare_identity() -> tuple[str | None, str | None, str | None]:
    """利用側の prepare 選択（device/kind）と失敗理由を退避する。"""
    return _prepared_device, _prepared_kind, _prepare_failure_reason


def _restore_prepare_identity(
    device: str | None, kind: str | None, failure_reason: str | None,
) -> None:
    """退避した prepare 選択と失敗理由を復元する（成功状態フラグは変えない）。"""
    global _prepared_device, _prepared_kind, _prepare_failure_reason
    _prepared_device = device
    _prepared_kind = kind
    _prepare_failure_reason = failure_reason


def last_runtime_fallback_reason() -> str | None:
    """直近に GPU 要求が CPU へ落ちた理由（無ければ None）。GUI 表示用。"""
    return _last_fallback_reason


def record_prepare_failure(reason: str) -> None:
    """入口側で prepare に失敗した理由を記録する（GUI が拾って表示する）。"""
    global _prepare_failure_reason
    _prepare_failure_reason = str(reason) if reason else _prepare_failure_reason


def _set_prepare_failure(reason: str | None) -> None:
    global _prepare_failure_reason
    _prepare_failure_reason = reason
    if reason:
        log_dbg(f"prepare_runtime: {reason}")


def _core_entry_ok(root: Path, entry: dict) -> bool:
    """コアDLL（onnxruntime.dll）の sha256 が manifest 記載と一致するか。

    存在確認だけでは、置き換え途中で壊れた／別版のコアを見逃して import で
    死ぬ。ハッシュ照合はコアに限定し（毎起動かかるのはこの1ファイルだけ）、
    sha256 が書かれていない旧manifestでは従来どおり存在確認のみとする。
    """
    if entry.get("name") != "onnxruntime.dll":
        return True
    expected = entry.get("sha256")
    if not isinstance(expected, str) or not expected:
        return True
    try:
        return _file_sha256(root / "onnxruntime.dll").lower() == expected.lower()
    except OSError:
        return False


def _has_required_kind_files(files: list[dict], kind: str | None) -> bool:
    """kind の必須ファイルが manifest に揃っているか。

    DirectML はコア差し替えで onnxruntime.dll / バインディング / 共有 DLL を
    capi/ へ複製するため、この 3 件は ``location == "capi"`` であることまで
    要求する（``location`` が違うとミラーされず、コアだけが差し替わって
    import 不能になり得る）。``DirectML.dll`` は gpu_runtime/ から読むだけなので
    どちらの location でもよい。
    """
    if kind != "directml":
        return True
    by_name = {entry.get("name"): entry for entry in files}
    if "DirectML.dll" not in by_name:
        return False
    for name in _REQUIRED_CAPI_FILES:
        entry = by_name.get(name)
        if entry is None or entry.get("location") != "capi":
            return False
    return True


def _ready_files_for_kind(root: Path, data: dict, kind_entry: Any, kind: str,
                          ort_module: Any) -> list[dict] | None:
    """kinds 形式の 1 種別を検証し、揃っていれば正規化したファイル列を返す。"""
    if not isinstance(kind_entry, dict):
        return None
    files = kind_entry.get("files")
    if not isinstance(files, list) or not files:
        return None
    manifest_version = kind_entry.get("ort_version") or data.get("ort_version")
    # 版照合は import 前でも効かせる（ロード済みでなくてもインストール版を引く）。
    if not _manifest_version_matches(manifest_version, ort_module):
        return None
    normalized: list[dict] = []
    for entry in files:
        if not isinstance(entry, dict):
            return None
        name = entry.get("name")
        if not isinstance(name, str) or not _is_safe_filename(name):
            return None
        try:
            if not (root / name).is_file():
                return None
        except OSError:
            return None
        if not _core_entry_ok(root, entry):
            return None
        _norm = {"name": name, "location": entry.get("location", "gpu_runtime")}
        _sha = entry.get("sha256")
        if isinstance(_sha, str) and _sha:
            _norm["sha256"] = _sha
        normalized.append(_norm)
    return normalized if _has_required_kind_files(normalized, kind) else None


def _read_ready_files(base_dir: Path | None = None, *, ort_module: Any = _ORT_DEFAULT,
                      kind: str | None = None) -> list[dict] | None:
    """gpu_runtime/ が「使える状態」か検証し、揃っているなら files のリストを返す。

    gpu_runtime/manifest.json を読み、記載された各ファイルが **gpu_runtime/ 直下に**
    実在すれば OK（実在チェック自体は gpu_runtime/ 単体で完結する — model.onnx の
    DL 判定と同じ「ファイルがあるか」チェック。Phase 4 で判明した「capi/ にしか
    無いファイルの存在まで要求すると、gpu_runtime/ を丸ごとコピーしただけでは
    『未整備』判定になる」問題への対応。capi/ への複製は preload_gpu_dlls() が
    毎起動時に自動でやる）。ただし `location` は複製対象の判定に使う: DirectML の
    必須 capi ファイルは `location == "capi"` でなければ ``_has_required_kind_files``
    が未整備と判定する（複製されずコアだけ差し替わる事故を防ぐ）。
    JSON パース失敗・キー欠け・型違い・ファイル欠けはすべて None
    （CLAUDE.md #2: is_file() だけで判断しない）。

    対応する形式:
      - {"files": [{"name": ..., "location": "gpu_runtime"|"capi"}, ...], "ort_version": ...}
        gpu_runtime.GpuRuntimeInstaller が書き出す正式形式。`ort_version` が実行中の
        onnxruntime と食い違う場合は None（provider DLL はビルド単位でバージョンロック
        されており、別バージョン向けの gpu_runtime/ を別マシン/別ビルドへコピーした
        ケースを安全に「未整備」扱いにする）。
      - {"required": ["a.dll", "b.dll", ...]}（旧形式・すべて gpu_runtime/ 直下、バージョン情報なし）
    起動ごとに走るので SHA-256 は取り直さない（存在確認のみ。ハッシュは
    インストール時に検証済み）。
    """
    root = gpu_runtime_dir(base_dir)
    manifest = root / _MANIFEST_NAME
    try:
        if not manifest.is_file():
            return None
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None

    kinds_data = data.get("kinds") if isinstance(data.get("kinds"), dict) else None
    if kinds_data:
        # kind 未指定（公開の ready 判定など）は、完成している**既知の**種別が
        # あれば ready。未知の名前（typo・将来種別）を完成種別として数えない。
        # 未指定は「manifest の宣言順」で見る（top-level kind を先頭に、次に kinds の
        # 挿入順）。種別判定 ``_manifest_kind`` と同じ順序にして、ready が選んだ
        # 種別と prepare/preload が使う種別を食い違わせない。
        candidates = [kind] if kind is not None else _declared_kinds(data)
        for cand in candidates:
            ready = _ready_files_for_kind(root, data, kinds_data.get(cand), cand, ort_module)
            if ready is not None:
                return ready
        if kind is not None or not isinstance(data.get("files"), list):
            return None
    files = data.get("files")
    if isinstance(files, list) and files:
        manifest_kind = data.get("kind") or "cuda"
        if kind is not None and manifest_kind != kind:
            return None  # 別の種別のコンポーネントは使わない
        # 版照合は import 前でも効かせる（ロード済みでなくてもインストール版を引く）。
        # 旧形式で版が欠落するmanifestは照合不能として使わない（dev側の厳格化を取り込む）。
        if not isinstance(data.get("ort_version"), str) or not data.get("ort_version").strip():
            return None
        if not _manifest_version_matches(data.get("ort_version"), ort_module):
            return None  # built for a different onnxruntime-gpu version
        normalized: list[dict] = []
        for entry in files:
            if not isinstance(entry, dict):
                return None
            name = entry.get("name")
            if not isinstance(name, str) or not _is_safe_filename(name):
                return None
            try:
                if not (root / name).is_file():
                    return None
            except OSError:
                return None
            if not _core_entry_ok(root, entry):
                return None
            _norm = {"name": name, "location": entry.get("location", "gpu_runtime")}
            _sha = entry.get("sha256")
            if isinstance(_sha, str) and _sha:
                _norm["sha256"] = _sha
            normalized.append(_norm)
        effective_kind = kind if kind is not None else manifest_kind
        return normalized if _has_required_kind_files(normalized, effective_kind) else None

    if kind is not None and kind != "cuda":
        return None
    required = data.get("required")
    if not isinstance(required, list) or not required:
        return None
    # 旧形式でも種別と版は照合する（種別不問で ready 扱いにしない）。
    manifest_kind = data.get("kind") or "cuda"
    if kind is not None and manifest_kind != kind:
        return None
    if not _manifest_version_matches(data.get("ort_version"), ort_module):
        return None
    for rel in required:
        if not _is_safe_filename(rel):
            return None
        try:
            if not (root / rel).is_file():
                return None
        except OSError:
            return None
    entries = [{"name": rel, "location": "gpu_runtime"} for rel in required]
    effective_kind = kind if kind is not None else manifest_kind
    return entries if _has_required_kind_files(entries, effective_kind) else None


def gpu_runtime_ready(base_dir: Path | None = None, *, ort_module: Any = _ORT_DEFAULT,
                      provider_name: str | None = None) -> bool:
    """gpu_runtime/ が「使える状態」か（`_read_ready_files` の真偽版）。

    provider_name を渡すと、そのprovider向けの種別（cuda/directml）の
    コンポーネントであることを要求する。
    """
    return _read_ready_files(base_dir, ort_module=ort_module,
                             kind=_kind_for_provider(provider_name)) is not None


def gpu_runtime_partial(base_dir: Path | None = None, *, kind: str | None = None) -> bool:
    """その種別のコンポーネントが「置かれたが壊れている」状態か。

    種別ごとに判定する: 他種別が正常に揃っていても、対象種別のエントリが
    manifest に無ければ「未導入」であって「壊れている」ではない（＝ partial
    扱いにして修復プロンプトを毎回出したり、正常な他種別を巻き込んで
    消したりしない）。manifest が読めないのにファイルが残っている場合は
    種別を特定できないため、従来どおり partial とみなす。
    """
    root = gpu_runtime_dir(base_dir)
    try:
        if not root.is_dir():
            return False
    except OSError:
        return False
    if _read_ready_files(base_dir, kind=kind) is not None:
        return False
    manifest = root / _MANIFEST_NAME
    try:
        data = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else None
    except (OSError, ValueError):
        data = None
    if not isinstance(data, dict):
        # manifest 不在/破損: staging 以外の実ファイルが残っていれば壊れた導入とみなす。
        try:
            return any(p.is_file() for p in root.iterdir() if p.name != ".staging")
        except OSError:
            return False
    if kind is None:
        return True  # 存在して読めるが ready でない = 壊れている
    _kinds = data.get("kinds")
    kinds_data = _kinds if isinstance(_kinds, dict) else {}
    if isinstance(kinds_data.get(kind), dict):
        return True  # その種別のエントリはあるが ready でない
    # 旧形式でその種別が宣言されているが ready でない場合だけ True。
    # それ以外は「単に未導入」で、他種別の状態に引きずられない。
    return bool((data.get("kind") or "cuda") == kind and data.get("files"))


def _normalize_device(prefer: Any) -> str:
    value = str(prefer).strip().lower() if prefer is not None else ""
    return value if value in _VALID_DEVICES else "auto"


def _record_fallback(reason: str) -> None:
    global _last_fallback_reason
    _last_fallback_reason = reason
    log_dbg(f"resolve_providers: {reason}")


def _clear_fallback_reason() -> None:
    _set_fallback_reason(None)


def _set_fallback_reason(reason: str | None) -> None:
    """理由をログなしで置き換える（経路レベルの理由を戻すときに使う）。"""
    global _last_fallback_reason
    _last_fallback_reason = reason


def _provider_name(spec: ProviderSpec) -> str:
    """候補要素（名前、または名前＋option）から provider 名を取り出す。"""
    return spec[0] if isinstance(spec, tuple) else spec


def _is_directml_chain(providers: list[ProviderSpec]) -> bool:
    """DirectML 経路の候補列か（先頭候補が DmlExecutionProvider か）。"""
    return bool(providers) and _provider_name(providers[0]) == "DmlExecutionProvider"


def _active_providers(session: Any) -> list[str]:
    """生成済みセッションの実効 provider 名（取れなければ空）。"""
    try:
        return list(session.get_providers())
    except Exception:  # pragma: no cover - defensive
        return []


_OPTION_UNSET = object()


def _new_session_options(ort_mod: Any) -> Any:
    """DirectML 候補専用の SessionOptions を作る（作れない偽モジュールでは None）。"""
    factory = getattr(ort_mod, "SessionOptions", None)
    if factory is None:  # pragma: no cover - 実ORTは必ず持つ
        return None
    return factory()


def _option_original(options: Any, name: str) -> Any:
    """補正前の値を取る（インスタンス辞書があれば「元からあったか」まで区別）。

    インスタンス辞書を持つオブジェクトでは、クラス属性だけ／未定義の項目に
    ``_OPTION_UNSET`` を返す（復元時に「追加したインスタンス属性を消す」印）。
    """
    namespace = getattr(options, "__dict__", None)
    if namespace is None:  # pragma: no cover - 実 ORT の SessionOptions
        return getattr(options, name, _OPTION_UNSET)
    descriptor = getattr(type(options), name, None)
    if descriptor is not None and hasattr(descriptor, "__set__"):
        # property 等の記述子は値を外に保持する。インスタンス辞書を見ると
        # 「元から無い」と誤判定して戻せなくなるため、getattr の値で戻す。
        return getattr(options, name, _OPTION_UNSET)
    return namespace.get(name, _OPTION_UNSET)


def _apply_directml_option_overrides(ort_mod: Any, options: Any) -> list[tuple[str, Any]]:
    """``enable_mem_pattern`` と ``execution_mode`` を補正し、復元用の元値を返す。

    DirectML は mem pattern と並列実行を併用できないため、この2項目だけを試行中
    だけ上書きする（``intra_op_num_threads`` 等の他項目は保持）。

    途中で代入が失敗しても（setter が例外を投げる等）呼び出し側のオブジェクトを
    半端な状態で残さない: 適用済みの項目を戻してから例外を送出する。
    """
    saved: list[tuple[str, Any]] = []
    try:
        saved.append(("enable_mem_pattern", _option_original(options, "enable_mem_pattern")))
        options.enable_mem_pattern = False
        sequential = getattr(getattr(ort_mod, "ExecutionMode", None), "ORT_SEQUENTIAL", None)
        if sequential is not None:
            saved.append(("execution_mode", _option_original(options, "execution_mode")))
            options.execution_mode = sequential
    except BaseException:
        _restore_option_overrides(options, saved)
        raise
    return saved


def _restore_option_overrides(options: Any, saved: list[tuple[str, Any]]) -> None:
    """補正した項目を元へ戻す。

    ``_OPTION_UNSET`` は「元から無かった（またはクラス属性だけだった）」印なので、
    こちらで追加したインスタンス属性を削除して元の見え方へ戻す。実 ORT の
    ``SessionOptions`` はインスタンス辞書を持たず、この 2 項目を必ず持つため
    すべて ``getattr`` 値の書き戻しになる（挙動不変）。
    """
    for name, value in saved:
        if value is _OPTION_UNSET:
            try:
                delattr(options, name)
            except AttributeError:  # pragma: no cover - 競合時のみ
                pass
            continue
        setattr(options, name, value)


def _try_create_session(
    ort_mod: Any, model_str: str, sess_options: Any, providers: list[ProviderSpec],
) -> tuple[Any, BaseException | None]:
    """InferenceSession を作り、失敗したらその例外を返す（送出しない）。"""
    try:
        return ort_mod.InferenceSession(
            model_str, sess_options=sess_options, providers=providers), None
    except Exception as exc:  # noqa: BLE001 - 失敗は呼び出し側が理由として扱う
        return None, exc


def _try_directml_candidates(
    ort_mod: Any,
    model_str: str,
    providers: list[ProviderSpec],
    sess_options: Any,
    label: str,
) -> Any:
    """DirectML 候補を順に試し、実効 provider を確認できたセッションを返す。

    例外だけでなく「生成はできたが実効 provider が CPU」も失敗として扱う
    （provider option が不正でも ORT は例外にしない）。全候補が駄目なら None。
    SessionOptions の補正は試行中だけ有効で、戻る前に元の値へ復元する
    （呼び出し側のオブジェクトを書き換えない）。
    """
    created = sess_options is None
    options_obj = _new_session_options(ort_mod) if created else sess_options
    saved: list[tuple[str, Any]] = []
    if options_obj is not None:
        saved = _apply_directml_option_overrides(ort_mod, options_obj)
    try:
        for candidate in providers:
            if _provider_name(candidate) != "DmlExecutionProvider":
                continue
            options = dict(candidate[1]) if isinstance(candidate, tuple) else {}
            session, exc = _try_create_session(
                ort_mod, model_str, options_obj, [candidate])
            if session is None:
                _record_fallback(
                    f"{label}: DirectML adapter {options} failed ({exc!r}); "
                    "retrying with the next candidate")
                continue
            active = _active_providers(session)
            if active and active[0] == "DmlExecutionProvider":
                log_dbg(f"{label}: active execution provider = {active[0]} (adapter {options})")
                return session
            _record_fallback(
                f"{label}: DirectML adapter {options} requested but the active provider is "
                f"{active[0] if active else 'unknown'}; retrying with the next candidate")
        return None
    finally:
        if options_obj is not None and not created:
            _restore_option_overrides(options_obj, saved)


def _make_directml_session(
    ort_mod: Any,
    model_str: str,
    providers: list[ProviderSpec],
    sess_options: Any,
    label: str,
    route_reason: str | None = None,
):
    """DirectML 候補を順に試し、駄目なら CPU セッションで作り直して返す。

    経路レベルの理由（``resolve_providers`` が付けた cuda→directml 等）は
    候補の成功で消さず、そのまま残す。最終 CPU の生成失敗は例外を伝播させる。
    """
    session = _try_directml_candidates(ort_mod, model_str, providers, sess_options, label)
    if session is not None:
        # 候補失敗の理由だけを捨て、経路レベルの理由は残す。
        _set_fallback_reason(route_reason)
        return session

    # 最終候補: 呼び出し側が渡した元の SessionOptions で CPU セッションを作る。
    session = ort_mod.InferenceSession(model_str, sess_options=sess_options, providers=list(CPU_ONLY))
    active = _active_providers(session)
    log_dbg(f"{label}: active execution provider = {active[0] if active else 'unknown'}")
    last_failure = _last_fallback_reason
    detail = f"; last failure: {last_failure}" if last_failure else ""
    _record_fallback(
        f"{label}: no DirectML adapter is in effect (active provider is "
        f"{active[0] if active else 'unknown'}); using CPU{detail}")
    return session


def resolve_providers(
    prefer: str,
    *,
    ort_module: Any = _ORT_DEFAULT,
    base_dir: Path | None = None,
) -> list[ProviderSpec]:
    """config.ini [Behavior] onnx_device の値から InferenceSession の providers を決める。

    prefer: "auto" | "cpu" | "cuda" | "directml"（空文字・不正値・None は "auto" 扱い）。
      - "cpu": 常に CPU。
      - "auto": EPがありコンポーネントも揃った候補だけを対象に、判定
                （nvidia-smi優先→列挙）で主候補を決め、駄目ならもう一方の
                GPU系を試す。候補が無ければ列挙自体を行わず CPU。
      - "cuda" / "directml": 明示指定。EPがあれば素直に試す（readyゲート無し）。
                使えなければ CPU に落ち、理由を記録する。

    戻り値: provider 名の列、または名前＋provider option のタプルの列
    （``list[str | tuple[str, dict]]``）。DirectML 経路だけは候補列
    （高性能アダプタ → device_id 0 → CPU）を返し、``make_session`` が順に試す。
    CUDA / CPU 経路は provider 名の列のまま。
    """
    # 直前の呼び出しの理由を持ち越さない（cpu・候補なしの早期 CPU でも残らない）。
    _clear_fallback_reason()
    device = _normalize_device(prefer)
    if device == "cpu":
        return list(CPU_ONLY)

    # 公開API: 既定モジュールで未ロードなら、ロードより前に差し替えを済ませる。
    if ort_module is _ORT_DEFAULT and not _ort_loaded():
        prepare_runtime(base_dir, device=prefer)
    ort_mod = _resolve_ort(ort_module)
    if ort_mod is None:
        if device in ("cuda", "directml"):
            _record_fallback(
                f"onnx_device={device} requested but onnxruntime is unavailable; using CPU")
        return list(CPU_ONLY)

    try:
        available = set(ort_mod.get_available_providers())
    except Exception:  # pragma: no cover - defensive
        available = set()

    def _ep(cand: str) -> str:
        return "DmlExecutionProvider" if cand == "directml" else "CUDAExecutionProvider"

    def _ready(cand: str) -> bool:
        return gpu_runtime_ready(base_dir, ort_module=ort_mod, provider_name=_ep(cand))

    if device != "auto":
        if _ep(device) in available:
            _clear_fallback_reason()
            log_dbg(f"resolve_providers: onnx_device={device!r} -> route={device}")
            return _directml_provider_chain() if device == "directml" else list(CUDA_THEN_CPU)
        _record_fallback(
            f"onnx_device={device} requested but falling back to CPU "
            f"({_ep(device)} not offered by this onnxruntime build)")
        return list(CPU_ONLY)

    # auto: 候補が無ければ列挙の遅延自体を避ける（dev側の契約を維持）。
    eligible = [c for c in ("cuda", "directml") if _ep(c) in available and _ready(c)]
    if not eligible:
        return list(CPU_ONLY)
    has_nvidia = has_nvidia_gpu()
    vendor_ids = None if has_nvidia else enumerate_gpu_vendor_ids()
    route = prompt_kind_for_device("auto", vendor_ids, has_nvidia=has_nvidia) or "directml"
    log_dbg(f"resolve_providers: onnx_device='auto' -> route={route} (vendors={vendor_ids})")
    for cand in [route] + (["cuda"] if route == "directml" else ["directml"]):
        if cand in eligible:
            if cand != route:
                _record_fallback(f"auto fell back from {route} to {cand}")
            else:
                _clear_fallback_reason()
            return _directml_provider_chain() if cand == "directml" else list(CUDA_THEN_CPU)
    return list(CPU_ONLY)


def make_session(
    model_path: Path | str,
    *,
    sess_options: Any = None,
    prefer: str = "auto",
    ort_module: Any = _ORT_DEFAULT,
    base_dir: Path | None = None,
    label: str = "session",
):
    """InferenceSession を生成する。GPU を要求して失敗したら CPU で作り直す。

    ``prefer`` が CPU 専用に解決された場合の呼び出しは、この機能が入る前の
    ``ort.InferenceSession(str(model_path), sess_options=sess_options,
    providers=["CPUExecutionProvider"])`` とバイト等価。
    """
    # 公開APIから直接呼ばれた場合も、ORT をロードする前に差し替えを済ませる
    # （明示モジュール指定時とロード済み時は触らない）。
    if ort_module is _ORT_DEFAULT and not _ort_loaded():
        prepare_runtime(base_dir, device=prefer)
    ort_mod = _resolve_ort(ort_module)
    if ort_mod is None:
        raise ImportError("onnxruntime is not available")

    providers = resolve_providers(prefer, ort_module=ort_mod, base_dir=base_dir)
    model_str = str(model_path)
    route_reason = _last_fallback_reason
    if _is_directml_chain(providers):
        # DirectML はアダプタ指定が静かに CPU へ落ちるため、候補ごとに実効
        # provider を確認しながら作り直す（_make_directml_session）。
        return _make_directml_session(
            ort_mod, model_str, providers, sess_options, label, route_reason)
    if providers == list(CPU_ONLY):
        # CPU 専用の要求は従来どおり素の生成（失敗はそのまま伝播する）。
        session = ort_mod.InferenceSession(model_str, sess_options=sess_options, providers=providers)
    else:
        session, exc = _try_create_session(ort_mod, model_str, sess_options, providers)
        if session is None:
            _record_fallback(
                f"{label}: session creation with {providers} failed ({exc!r}); retrying on CPU")
            session = ort_mod.InferenceSession(
                model_str, sess_options=sess_options, providers=list(CPU_ONLY))

    active = _active_providers(session)
    if active:
        log_dbg(f"{label}: active execution provider = {active[0]}")
        # 要求EPと実際に効いたEPが食い違う「静かなCPU落ち」も理由を残す（GUI表示用）。
        if providers != list(CPU_ONLY) and active[0] != providers[0]:
            _record_fallback(
                f"{label}: requested {providers} but the active provider is "
                f"{active[0]}; GPU inference is not in effect")
    return session


_directml_core_prepared = False


def _desired_prepare_kind(device: str | None, base_dir: Path | None = None) -> str | None:
    """設定値・振り分け結果から、この起動で差し替えるべき種別を決める。

    明示指定はそのまま、auto は ``resolve_runtime_route`` の判定に従うため、
    設定を切り替えた起動ではその種別に合わせて差し替え／復元する。
    設定が無指定で ``_prepared_device`` も無い素の呼び出し（エンジン単体で
    manifest だけ置いたケース）では manifest の種別へフォールバックする。
    cpu は種別なし（＝コアは原本へ戻す）。「最後にDLした種別」への追随は
    このフォールバックのみに限る。
    """
    if device is None:
        return _manifest_kind(base_dir)
    pref = _normalize_device(device)
    if pref == "cpu":
        return None
    route = resolve_runtime_route(pref)
    return route if route in ("cuda", "directml") else None


def _drop_manifest_kind(base_dir: Path | None, kind) -> None:
    """保留中アンインストールの後始末として manifest から種別を落とす。

    ``kind`` は単一種別・種別リスト・全体（None）を取る。
    """
    manifest = gpu_runtime_dir(base_dir) / _MANIFEST_NAME
    if kind is None:
        try:
            manifest.unlink(missing_ok=True)
        except OSError:
            pass
        return
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    if not isinstance(data, dict):
        try:
            manifest.unlink(missing_ok=True)
        except OSError:
            pass
        return
    drop = {kind} if isinstance(kind, str) else set(kind or ())
    _kinds = data.get("kinds")
    kinds_data = _kinds if isinstance(_kinds, dict) else {}
    remaining = {k: v for k, v in kinds_data.items() if k not in drop and isinstance(v, dict)}
    if not remaining and (data.get("kind") or "cuda") not in drop:
        return  # 対象種別は最初からmanifestに無い（旧形式の他種別だけ）
    if not remaining:
        try:
            manifest.unlink(missing_ok=True)
        except OSError:
            pass
        return
    first_kind = next(iter(remaining))
    first_entry = remaining[first_kind]
    payload = {
        "schema": data.get("schema", 1),
        "kind": first_kind,
        "ort_version": first_entry.get("ort_version", data.get("ort_version", "")),
        "files": first_entry.get("files", []),
        "kinds": remaining,
    }
    try:
        tmp = manifest.with_name(manifest.name + ".part")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, manifest)
    except OSError:
        pass


def _finish_pending_uninstall(base_dir: Path | None) -> bool:
    """稼働中アンインストールで残った保留（``uninstall_pending.json``）を片付ける。

    ロード済みコアは unlink できないためアンインストール時に marker を残し、
    次回起動（まだ何もロードしていない時点）で原本復元＋後始末を行う。

    回復路: 破損markerは理由を記録して除去し（1回だけ失敗を返し、次回起動は進む）、
    staleな .bak は「現在のdstが我々の差し替えコピーか」で扱いを変える。
    我々のものであれば .bak を捨てて後始末を完了させ（コア自体は残すため
    理由を記録し、この起動だけ失敗を返す）、他者のものであれば .bak は
    単に古い残骸なので捨てて通常どおり完了させる。いずれも marker が
    永久に残って install を拒み続けることはない。
    """
    root = gpu_runtime_dir(base_dir)
    marker = root / _PENDING_UNINSTALL_NAME
    try:
        if not marker.is_file():
            return True
    except OSError:
        return True
    if _ort_loaded():
        _set_prepare_failure(
            "pending uninstall cleanup deferred: onnxruntime already loaded; "
            "core restore will retry on next launch")
        return False
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    if not isinstance(data, dict):
        _set_prepare_failure(
            "pending uninstall marker was unreadable and has been removed; "
            "gpu_runtime/ contents were left as-is")
        try:
            marker.unlink(missing_ok=True)
        except OSError:
            pass
        return False
    _marker_kinds = data.get("kinds")
    if isinstance(_marker_kinds, list) and _marker_kinds:
        kind = [k for k in _marker_kinds if isinstance(k, str)]
    elif isinstance(data.get("kind"), str):
        kind = data.get("kind")
    else:
        kind = None
    names = [n for n in (data.get("files") or []) if _is_safe_filename(n)]
    capi_names = [n for n in (data.get("capi") or []) if _is_safe_filename(n)]
    ok = True
    degraded_reasons: list[str] = []
    capi = capi_dir(_ORT_DEFAULT)
    for name in capi_names:
        if capi is None:
            ok = False
            break
        dst = capi / name
        backup = dst.with_name(dst.name + ".bak")
        try:
            ours = _same_file(dst, root / name) or _is_known_component_copy(root, dst, name) \
                or _is_leftover_core_copy(dst)
            # 復元は「dst が無い」か「dst が我々の差し替えコピー」のときだけ。
            # 他者のファイル（再インストール済みの原本など）は上書きしない。
            if backup.is_file() and _backup_usable(backup) and (not dst.is_file() or ours):
                os.replace(backup, dst)
                _drop_backup(backup)  # stampだけ残るので消す（backup本体は移動済み）
                continue
            if not dst.is_file() and backup.is_file():
                # 復元できない .bak しか残っていない。追加されただけの provider DLL は
                # 原本を持たないので掃除だけ行い、必須ファイルの .bak は**唯一の
                # コピーかもしれない**ため消さずに残して問題として記録する
                # （次回起動でも `_restore_original_core` が .bak を根拠に報告する）。
                if _is_added_capi_component(name):
                    _drop_backup(backup)
                    continue
                reason = (
                    f"pending uninstall finished but {name} is missing and its backup "
                    "cannot be restored (stale or unstamped); the backup is kept and "
                    "onnxruntime must be reinstalled to repair")
                degraded_reasons.append(reason)
                log_dbg(f"prepare_runtime: {reason}")
                continue
            if name in _REQUIRED_CAPI_FILES and (backup.is_file() or ours):
                # コアDLL・Pythonバインディング・共有DLL: 使える .bak が無い状態で
                # 消すと復元先が無く import 不能になる。我々の差し替えファイルなら
                # 残置して後始末だけ完了させ（degraded）、他者のファイルなら古い
                # .bak 残骸だけ捨てる。
                _drop_backup(backup)
                if ours:
                    _record_leftover_core(dst)
                    reason = (
                        f"pending uninstall finished but the swapped {name} was left in "
                        "place because no usable backup exists; reinstall "
                        "onnxruntime to repair")
                    degraded_reasons.append(reason)
                    log_dbg(f"prepare_runtime: {reason}")
                else:
                    log_dbg(f"prepare_runtime: pending uninstall: discarding stale "
                            f"backup for {name} (current file is not our copy)")
            else:
                # provider DLL等: 古い .bak は捨て、我々のファイルなら消す。
                if backup.is_file():
                    _drop_backup(backup)
                if dst.is_file() and ours:
                    dst.unlink()
        except OSError as exc:
            log_dbg(f"prepare_runtime: pending uninstall restore of {name} failed ({exc!r})")
            ok = False
    if ok:
        for name in names:
            try:
                (root / name).unlink(missing_ok=True)
            except OSError:
                ok = False
    if ok:
        _drop_manifest_kind(base_dir, kind)
        try:
            marker.unlink(missing_ok=True)
        except OSError:
            ok = False
    if not ok:
        _set_prepare_failure("pending uninstall cleanup failed; will retry on next launch")
        return False
    if degraded_reasons:
        # 複数件あっても最後の 1 件で上書きしない（全部を 1 つの理由に残す）。
        _set_prepare_failure("; ".join(degraded_reasons))
        return False
    return True


def _is_added_capi_component(name: str) -> bool:
    """capi/ へ追加されただけのファイル（戻す原本が無い）か。

    provider DLL は gpu_runtime/ から capi/ へ複製される追加物で、インストール
    済み onnxruntime のファイルを置き換えたものではない。コア／共有 DLL／
    バインディングだけが「戻すべき原本」を持つ。
    """
    lower = name.lower()
    return (lower.startswith("onnxruntime_providers_")
            and lower != "onnxruntime_providers_shared.dll")


def _manifest_capi_names(root: Path) -> set[str]:
    """manifest が capi/ への複製を宣言しているファイル名（版・種別は問わない）。

    復元対象を「差し替えで作られたファイル」に限るために使う。manifest が
    無い／壊れている場合は空（必須集合と積み残し記録で補う）。
    """
    try:
        data = json.loads((root / _MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    if not isinstance(data, dict):
        return set()
    entries: list = []
    kinds_data = data.get("kinds")
    if isinstance(kinds_data, dict):
        for kind_entry in kinds_data.values():
            if isinstance(kind_entry, dict) and isinstance(kind_entry.get("files"), list):
                entries.extend(kind_entry["files"])
    if isinstance(data.get("files"), list):
        entries.extend(data["files"])
    names: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if isinstance(name, str) and _is_safe_filename(name) and entry.get("location") == "capi":
            names.add(name)
    return names


def _restore_target_names(base_dir: Path | None, capi: Path) -> tuple[set[str], set[str]]:
    """復元対象の候補名と、そのうち「基準集合」に入る名前。

    基準集合 = 必須の capi ファイル ∪ manifest が ``location == "capi"`` と
    宣言している名前 ∪ capi/ に残る積み残し記録（``<name>.leftover.json``）の
    名前。これに加えて capi/ に残る ``<name>.bak`` の語幹も対象にする
    （manifest ごと消えても、差し替えの痕跡である .bak を無視しない）。
    gpu_runtime/ 直下の全 dll/pyd は対象外（``DirectML.dll`` のよう capi/ へ
    複製しないファイルを、差し替えていないのに問題化しないため）。
    """
    root = gpu_runtime_dir(base_dir)
    base = set(_REQUIRED_CAPI_FILES)
    base |= _manifest_capi_names(root)
    try:
        for record in capi.glob("*" + _LEFTOVER_SUFFIX):
            base.add(record.name[: -len(_LEFTOVER_SUFFIX)])
    except OSError:
        pass
    names = set(base)
    try:
        for backup in capi.glob("*.bak"):
            names.add(backup.name[: -len(".bak")])
    except OSError:
        pass
    return names, base


def _restore_original_core(base_dir: Path | None) -> str | None:
    """差し替えた capi ファイルを、版スタンプ付き .bak から戻す。

    対象は :func:`_restore_target_names` の名前だけ。まず全対象を検証し、
    **阻害する問題**（差し替え済みなのに .bak が無い、.bak が古い等）が 1 件でも
    あれば何も置換しない（core の .bak だけ古いまま一部だけ戻る「混成セット」を
    避ける）。問題が無ければまとめて置換する。

    「基準集合外の .bak が残っている」は**阻害しない痕跡**として扱う: 検証済みの
    復元は実行し、痕跡は :func:`runtime_residue_notes` に残す（残骸 1 件で復元
    全体を恒常的に止めない）。

    黙って見送る条件（= 我々の差し替えだと証明できない）: capi 側にファイルが
    あり、gpu_runtime/ の同一コピー・manifest 登録 sha・積み残し記録のいずれとも
    一致しない場合。manifest ごと消えている場合は名前の手掛かりが必須集合と
    積み残し記録だけになるため、その他のファイルは対象外になる。
    """
    global _runtime_residue
    capi = capi_dir(_ORT_DEFAULT)
    if capi is None:
        return "cannot locate onnxruntime capi/ to restore the original core"
    root = gpu_runtime_dir(base_dir)
    problems: list[str] = []
    residue: list[str] = []
    plans: list[tuple[Path, Path]] = []
    names, base_names = _restore_target_names(base_dir, capi)
    for name in sorted(names):
        dst = capi / name
        backup = dst.with_name(dst.name + ".bak")
        try:
            dst_exists = dst.is_file()
            backup_exists = backup.is_file()
        except OSError as exc:
            problems.append(f"cannot inspect {name} ({exc!r})")
            continue
        if not dst_exists and not backup_exists:
            continue
        if name not in base_names:
            # 基準集合外（manifest に capi 宣言が無く、積み残し記録も無い名前）。
            # 追加されただけの provider DLL は import を壊さないので問題化しない。
            if _is_added_capi_component(name):
                continue
            # それ以外は「差し替えの痕跡かもしれない残骸」として記録だけ残し、
            # dst の有無・スタンプの有無に依らず復元も阻害もしない。
            detail = "backup present" if backup_exists else "no backup"
            residue.append(
                f"{name} is outside the restore set ({detail}); left in place")
            continue
        ours = bool(dst_exists and (_same_file(dst, root / name)
                                    or _is_known_component_copy(root, dst, name)
                                    or _is_leftover_core_copy(dst)))
        if not backup_exists:
            if ours and not _is_added_capi_component(name):
                problems.append(
                    f"a swapped onnxruntime file {name} is in place but no backup "
                    "exists to restore the original from; reinstall onnxruntime to repair")
            continue
        if dst_exists and not ours:
            # 他者のファイル（再インストール済みの原本など）。触らない。
            # なお、無スタンプの .bak が横にあってもこの経路は無言（他人の原本を
            # 旧 .bak で置き換えないことを優先する）。
            continue
        if _ort_loaded():
            problems.append("directml core restore deferred: onnxruntime already loaded")
            break
        if not _backup_usable(backup):
            problems.append(
                f"backup for {name} is stale or unstamped; leaving it in place "
                "(reinstall onnxruntime to repair)")
            continue
        plans.append((dst, backup))
    if problems:
        # 検証で止まった: 復元 plan は実行しない（混成セットを作らない）。
        _runtime_residue = list(residue)
        for note in residue:
            log_dbg(f"prepare_runtime: {note}")
        return "; ".join(problems)
    for dst, backup in plans:
        try:
            os.replace(backup, dst)
            _drop_backup(backup)
            _drop_leftover_record(dst)
        except OSError as exc:
            # 置換途中の失敗。復元が走るのは cpu / cuda / 未整備の経路で、DirectML が
            # ready の起動や ORT ロード済みでは再試行されない。恒常的な I/O 失敗も
            # 完了しないため、条件を明記する。
            _runtime_residue = list(residue)
            return (f"could not restore {dst.name} ({exc!r}); the remaining swapped "
                    "files are left in place and retried on a later launch that "
                    "reaches the restore path (device=cpu, cuda, or an unready kind) "
                    "with onnxruntime not yet loaded; a DirectML-ready launch does "
                    "not run it, and a persistent I/O failure is reported again")
    _runtime_residue = list(residue)
    for note in residue:
        log_dbg(f"prepare_runtime: {note}")
    if plans:
        log_dbg("prepare_runtime: restored the original onnxruntime files from backup")
    return None


def runtime_residue_notes() -> list[str]:
    """直近の復元で見つかった「我々の差し替えと証明できない .bak の痕跡」。

    復元そのものは検証済みの対象だけで行うため、この痕跡は失敗扱いにしない
    （残骸 1 件で復元全体を恒常的に止めない）。表示・診断用。
    """
    return list(_runtime_residue)


def prepare_runtime(base_dir: Path | None = None, *, device: str | None = None) -> bool:
    """onnxruntime を import する前に呼ぶブートストラップ。

    差し替え対象の種別は「最後にDLした種別」ではなく、設定値 ``device``
    （未指定なら ``_prepared_device``、それも無ければ auto の振り分け結果）で
    決める。両種別が揃っていても設定を切り替えた起動ではその種別に合わせて
    差し替え／コア復元を行う。DirectML のコア差し替えは import 前でないと
    効かないため、既に onnxruntime がロード済みの場合は失敗として False を
    返し、理由を ``prepare_failure_reason()`` に残す（成功扱いにしない）。
    版ロックは import 前でも ``_read_ready_files`` がインストール版と照合する。
    """
    global _directml_core_prepared, _prepared_device, _prepared_kind, _prepared_ok
    global _prepared_safe, _runtime_residue
    # 痕跡の記録は 1 回の prepare の結果なので、復元を通らない経路でも古い記録を
    # 残さないよう、呼び出しごとに作り直す。
    _runtime_residue = []
    _prepared_ok = False
    _prepared_safe = False
    if device is not None:
        _prepared_device = _normalize_device(device)
    effective_device = device if device is not None else _prepared_device
    if not _finish_pending_uninstall(base_dir):
        return False
    kind = _desired_prepare_kind(effective_device, base_dir)
    _prepared_kind = kind
    root = gpu_runtime_dir(base_dir)
    if kind is None:  # cpu: コアがDirectML版のままなら原本へ戻す
        reason = _restore_original_core(base_dir)
        if reason:
            _set_prepare_failure(reason)
            return False
        _set_prepare_failure(None)
        _prepared_ok = True
        _prepared_safe = True
        _clear_ort_load_failure_cache()
        return True
    if kind == "directml" and _ort_loaded() and not _directml_core_prepared:
        _set_prepare_failure(
            "onnxruntime already loaded; directml core swap cannot take effect in this process")
        return False
    files = _read_ready_files(base_dir, kind=kind)
    if files is None:
        # ready でなくても、差し替え済みコアが残っていれば原本復元を試みる
        # （旧版コアが残ったまま import されて CPU ごと壊れるのを防ぐ）。
        restore_reason = _restore_original_core(base_dir)
        if restore_reason:
            _set_prepare_failure(
                f"{kind} GPU components are not ready; core restore also failed: "
                f"{restore_reason}")
            return False
        if not gpu_runtime_partial(base_dir, kind=kind):
            # 未導入（または他種別のみ）は壊れていない正常状態として扱い、
            # 毎起動の警告にしない。Neverで掃除した後も同様に静かにする。
            _set_prepare_failure(None)
            log_dbg(f"prepare_runtime: {kind} components not installed; staying silent")
            _prepared_safe = True
            _clear_ort_load_failure_cache()
            return False
        _set_prepare_failure(
            f"{kind} GPU components are not ready (missing, incomplete, or built for a "
            "different onnxruntime version); GPU unavailable")
        _prepared_safe = True
        _clear_ort_load_failure_cache()
        return False
    if kind == "cuda":
        # 前回DirectMLで差し替えたコアが残っていれば原本へ戻してからCUDA側をミラーする。
        reason = _restore_original_core(base_dir)
        if reason:
            _set_prepare_failure(reason)
            return False
    if not _mirror_capi_files(files, root, _ORT_DEFAULT):
        _set_prepare_failure(
            f"{kind} GPU components could not be mirrored into onnxruntime capi/; "
            "GPU unavailable")
        return False
    _prepend_dll_search([str(root)])
    if kind != "directml":
        _set_prepare_failure(None)
        _prepared_ok = True
        _prepared_safe = True
        _clear_ort_load_failure_cache()
        return True
    capi = capi_dir(_ORT_DEFAULT)
    src_core = root / "onnxruntime.dll"
    if capi is None:
        _set_prepare_failure("cannot locate onnxruntime capi/ for the directml core swap")
        return False
    if not _same_file(capi / "onnxruntime.dll", src_core):
        _set_prepare_failure(
            "directml core did not land in capi/ (mirror failed); GPU unavailable")
        return False
    _directml_core_prepared = True
    log_dbg(f"prepare_runtime: directml core mirrored into {capi}")
    _set_prepare_failure(None)
    _prepared_ok = True
    _prepared_safe = True
    _clear_ort_load_failure_cache()
    return True


def preload_gpu_dlls(base_dir: Path | None = None, ort_module: Any = _ORT_DEFAULT,
                     *, device: str | None = None) -> bool:
    """GPU ランタイム DLL を最初の InferenceSession より前に準備する。

    公開契約の範囲で DirectML 化できるよう、既定モジュール時（``ort_module``
    未指定）は冒頭で ORT をロードしない。まず ``prepare_runtime`` で
    import 前の差し替えを済ませ（DirectML はコアまで）、そのうえで必要なら
    ORT をロードして CUDA/cuDNN を ``preload_dlls`` する。明示モジュールを
    渡す従来の呼び出し（テスト含む）は従来どおり。

    例外はすべて握って返り値で表現（起動は止めない）。
    """
    if ort_module is _ORT_DEFAULT:
        effective_device = device if device is not None else _prepared_device
        kind = _desired_prepare_kind(effective_device, base_dir)
        if not _ort_loaded():
            if kind == "directml":
                return prepare_runtime(base_dir, device=device)
            prepared = prepare_runtime(base_dir, device=device)
            if prepared and kind == "cuda":
                ort_mod = _resolve_ort(_ORT_DEFAULT)
                preload = getattr(ort_mod, "preload_dlls", None) if ort_mod is not None else None
                if not callable(preload):
                    return False
                directory = str(gpu_runtime_dir(base_dir))
                try:
                    preload(cuda=True, cudnn=True, directory=directory)
                    log_dbg(f"preload_gpu_dlls: loaded GPU runtime DLLs from {directory}")
                    return True
                except Exception as exc:  # noqa: BLE001 - ORT raises assorted types here
                    log_dbg(f"preload_gpu_dlls: ort.preload_dlls(directory=...) failed ({exc!r})")
                    return False
            # cpu / 未整備: pip の nvidia-* 探索へ進む（従来どおり）。
        else:
            if kind == "directml":
                if _directml_core_prepared:
                    return True
                _set_prepare_failure(
                    "onnxruntime already loaded; directml core swap cannot take effect "
                    "in this process")
                return False
            if kind == "cuda":
                files = _read_ready_files(base_dir, kind="cuda")
                if files is not None:
                    directory_path = gpu_runtime_dir(base_dir)
                    _mirror_capi_files(files, directory_path, _ORT_DEFAULT)
                    _prepend_dll_search([str(directory_path)])
                    ort_mod = _resolve_ort(_ORT_DEFAULT)
                    preload = getattr(ort_mod, "preload_dlls", None) if ort_mod is not None else None
                    if not callable(preload):
                        return False
                    try:
                        preload(cuda=True, cudnn=True, directory=str(directory_path))
                        return True
                    except Exception as exc:  # noqa: BLE001
                        log_dbg(f"preload_gpu_dlls: ort.preload_dlls(directory=...) failed ({exc!r})")
                        return False
        ort_mod = _resolve_ort(_ORT_DEFAULT)
        preload = getattr(ort_mod, "preload_dlls", None) if ort_mod is not None else None
        if not callable(preload):
            return False
    else:
        ort_mod = _resolve_ort(ort_module)
        preload = getattr(ort_mod, "preload_dlls", None) if ort_mod is not None else None
        if not callable(preload):
            return False
        files = _read_ready_files(base_dir, ort_module=ort_mod)
        if files is not None:
            directory_path = gpu_runtime_dir(base_dir)
            directory = str(directory_path)
            mirrored = _mirror_capi_files(files, directory_path, ort_mod)
            _prepend_dll_search([directory])
            if not mirrored:
                log_dbg("preload_gpu_dlls: capi mirroring incomplete for GPU runtime")
                return False
            if _manifest_kind(base_dir) == "directml":
                if _ort_loaded() and not _directml_core_prepared:
                    # import後に来た場合は差し替え済みだけを成功とみなす。
                    capi = capi_dir(ort_module)
                    swapped = bool(capi and _same_file(capi / "onnxruntime.dll",
                                                       directory_path / "onnxruntime.dll"))
                    if not swapped:
                        log_dbg("preload_gpu_dlls: onnxruntime already loaded and directml core "
                                "not swapped; directml unavailable, falling back to CPU")
                    return swapped
                return prepare_runtime(base_dir, device="directml")
            try:
                preload(cuda=True, cudnn=True, directory=directory)
                log_dbg(f"preload_gpu_dlls: loaded GPU runtime DLLs from {directory}")
                return True
            except Exception as exc:  # noqa: BLE001 - ORT raises assorted types here
                log_dbg(f"preload_gpu_dlls: ort.preload_dlls(directory=...) failed ({exc!r})")
                return False

    # Only fall through to the default search when the pip nvidia-* wheels are
    # actually present (they create the `nvidia` namespace package). Otherwise
    # ort.preload_dlls() prints a wall of "Failed to load cudnn64_9.dll ... Please
    # follow ... install CUDA" to stderr on every launch of a plain
    # `pip install onnxruntime-gpu` env, which is just CPU-mode noise.
    nvidia_bin_dirs = _pip_nvidia_bin_dirs()
    if not nvidia_bin_dirs:
        return False
    _prepend_dll_search(nvidia_bin_dirs)
    try:
        preload(cuda=True, cudnn=True)
        log_dbg("preload_gpu_dlls: preloaded CUDA/cuDNN from the pip nvidia-* wheels")
        return True
    except Exception as exc:  # noqa: BLE001
        log_dbg(f"preload_gpu_dlls: default ort.preload_dlls() failed ({exc!r})")
        return False


def _prepend_dll_search(dirs: list[str]) -> None:
    """Make `dirs` searchable for DLL loads, including cuDNN 9's own runtime
    LoadLibrary of engine sublibraries (cudnn_engines_tensor_ir64_9.dll,
    cudnn_ext64_9.dll - added in 9.13+, not in ort.preload_dlls()'s fixed list).

    `os.add_dll_directory` alone is not enough on Windows: cuDNN loads those with
    the legacy search order, which only consults PATH / the app dir / system32.
    So prepend to `PATH` as well.
    """
    if not dirs:
        return
    add_dll_directory = getattr(os, "add_dll_directory", None)
    if callable(add_dll_directory):
        for d in dirs:
            try:
                add_dll_directory(d)
            except OSError:
                pass
    if sys.platform.startswith("win"):
        current = os.environ.get("PATH", "")
        have = current.split(os.pathsep)
        new = [d for d in dirs if d not in have]
        if new:
            os.environ["PATH"] = os.pathsep.join(new + ([current] if current else []))


def _manifest_component_shas(root: Path, name: str) -> set[str]:
    """gpu_runtime/manifest の全種別エントリから、name の既知sha256を集める。"""
    shas: set[str] = set()
    try:
        data = json.loads((root / _MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return shas
    if not isinstance(data, dict):
        return shas
    pools: list = []
    if isinstance(data.get("files"), list):
        pools.append(data["files"])
    kinds_data = data.get("kinds")
    if isinstance(kinds_data, dict):
        for entry in kinds_data.values():
            if isinstance(entry, dict) and isinstance(entry.get("files"), list):
                pools.append(entry["files"])
    for pool in pools:
        for item in pool:
            if isinstance(item, dict) and item.get("name") == name:
                sha = item.get("sha256")
                if isinstance(sha, str) and sha:
                    shas.add(sha.lower())
    return shas


def _is_known_component_copy(root: Path, path: Path, name: str) -> bool:
    """path が manifest に登録されたコンポーネントコピー（差し替え済み）か。"""
    if not path.is_file():
        return False
    shas = _manifest_component_shas(root, name)
    if not shas:
        return False
    try:
        return _file_sha256(path).lower() in shas
    except OSError:
        return False


def _leftover_record_path(dst: Path) -> Path:
    return dst.with_name(dst.name + _LEFTOVER_SUFFIX)


def _record_leftover_core(dst: Path) -> None:
    """後始末で残置した差し替えコアの素性（sha）を記録する。

    rootコピーとmanifest種別を消した後では、残置コアが「我々の差し替えコア」か
    「原本」かを後から判定できなくなる。記録が無いと、版更新後の再導入時に
    旧コアを現行版スタンプ付きの .bak（原本）として退避してしまうため、
    shaで素性を残し、再退避と復元判定の両方で参照する。
    """
    try:
        payload = {"sha256": _file_sha256(dst), "file": dst.name}
        record = _leftover_record_path(dst)
        tmp = record.with_name(record.name + ".part")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, record)
    except OSError:
        pass


def _is_leftover_core_copy(dst: Path) -> bool:
    """dst が保留後始末で残置された差し替えコアの記録と一致するか。"""
    try:
        data = json.loads(_leftover_record_path(dst).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict) or not dst.is_file():
        return False
    sha = data.get("sha256")
    if not isinstance(sha, str) or not sha:
        return False
    try:
        return _file_sha256(dst).lower() == sha.lower()
    except OSError:
        return False


def _drop_leftover_record(dst: Path) -> None:
    try:
        _leftover_record_path(dst).unlink(missing_ok=True)
    except OSError:
        pass

def _mirror_capi_files(files: list[dict], root: Path, ort_module: Any) -> bool:
    """gpu_runtime/ 内の location="capi" ファイルを onnxruntime の capi/ に複製する。

    ONNX Runtime は provider DLL を自分と同じディレクトリからしか探さないため、
    gpu_runtime/ に置くだけでは足りない。毎起動呼ぶことで再インストールや
    フォルダコピーでも復元される。

    スキップは内容一致（manifestのsha256、無ければ実ファイル同士の照合）で判定し、
    サイズ一致だけではスキップしない。戻り値は「全capiファイルが内容一致で
    配置済みか」。配置に失敗したファイルがあれば False を返し、呼び出し側が
    成功扱いにせず理由を記録できるようにする。
    """
    capi = capi_dir(ort_module)
    capi_entries = [e for e in files if e.get("location") == "capi"]
    if capi is None:
        return not capi_entries
    ok = True
    for entry in capi_entries:
        name = entry.get("name")
        if not isinstance(name, str) or not _is_safe_filename(name):
            # Defense in depth: `_read_ready_files` already rejects unsafe names,
            # but this function takes a bare `files` list and shouldn't trust it
            # (cubic review, PR #22) - `capi / name` below is a write.
            log_dbg(f"preload_gpu_dlls: skipping unsafe capi entry {name!r}")
            ok = False
            continue
        src = root / name
        dst = capi / name
        try:
            if not src.is_file():
                log_dbg(f"preload_gpu_dlls: mirror source missing: {src}")
                ok = False
                continue
            expected_sha = entry.get("sha256")
            if dst.is_file():
                # 内容一致でのみスキップする（サイズ一致だけでは不十分）。
                if isinstance(expected_sha, str) and expected_sha:
                    try:
                        same = _file_sha256(dst).lower() == expected_sha.lower()
                    except OSError:
                        same = False
                else:
                    same = _same_file(dst, src)
                if same:
                    continue
            capi.mkdir(parents=True, exist_ok=True)
            # REQ-9.5 / U-10: 上書き前に既存ファイルを `.bak` へ退避する。
            # 退避するのは「現在のdstが我々の差し替えコピーでない」場合だけ。
            # 差し替え済みコアを現行版スタンプで退避してしまうと、復元時に
            # それが原本として復活してしまうため、manifest登録shaに一致する
            # dst は退避しない（古い .bak も上書きしない）。
            backup = dst.with_name(dst.name + ".bak")
            need_backup = (dst.is_file() and not _is_known_component_copy(root, dst, name)
                           and not _is_leftover_core_copy(dst))
            if need_backup and (not backup.exists()
                                or not _backup_usable(backup, ort_module)):
                # 途中で失敗した .bak を次回「退避済み」と誤認しないよう完コピーから
                # 公開する。退避できないなら上書きしない（原本を守る）。
                # 公開順序は .bak 本体 → スタンプ。中断しても「新しいスタンプ＋
                # 古い中身」の組み合わせは生まれない（スタンプなし/旧スタンプ側に倒れる）。
                tmp_backup = backup.with_name(backup.name + ".part")
                stamp = _backup_stamp_path(backup)
                tmp_stamp = stamp.with_name(stamp.name + ".part")
                try:
                    shutil.copy2(dst, tmp_backup)
                    tmp_stamp.write_text(_installed_ort_version(ort_module) or "",
                                         encoding="utf-8")
                    os.replace(tmp_backup, backup)
                    os.replace(tmp_stamp, stamp)
                except OSError as exc:
                    log_dbg(f"preload_gpu_dlls: could not back up {name} before replacing it ({exc!r}); skipping")
                    for tmp_file in (tmp_backup, tmp_stamp):
                        try:
                            tmp_file.unlink()
                        except OSError:
                            pass
                    ok = False
                    continue
            tmp = dst.with_name(dst.name + ".part")
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            if not _same_file(dst, src):
                log_dbg(f"preload_gpu_dlls: mirrored {name} does not match its source")
                ok = False
            else:
                _drop_leftover_record(dst)
        except OSError as exc:
            ok = False
            log_dbg(f"preload_gpu_dlls: could not mirror {name} into capi/ ({exc!r})")
    return ok


def _pip_nvidia_bin_dirs() -> list[str]:
    """Directories of the shared libs shipped by the pip `nvidia-*-cu12` wheels, if
    installed: `nvidia/<lib>/bin` on Windows, `nvidia/<lib>/lib` on Linux.

    Empty list when no such wheel is present (plain `pip install onnxruntime-gpu`).
    """
    try:
        spec = importlib.util.find_spec("nvidia")
    except (ImportError, ValueError):
        return []
    roots = list(getattr(spec, "submodule_search_locations", None) or []) if spec else []
    out: list[str] = []
    for root in roots:
        for pat in ("*/bin", "*/lib"):
            try:
                out.extend(str(sub) for sub in Path(root).glob(pat) if sub.is_dir())
            except OSError:
                continue
    return out


def has_nvidia_gpu(*, run: Any = None) -> bool:
    """Best-effort check for an NVIDIA GPU via `nvidia-smi -L`.

    `nvidia-smi` ships with the NVIDIA driver on both Windows and Linux/WSL (not
    Windows-only). An `onnxruntime-gpu` build always reports
    `CUDAExecutionProvider` as *compiled in*, regardless of whether this machine
    actually has NVIDIA hardware - without this check, AMD/Intel/no-dGPU users
    would be offered a useless ~1.8GB download (cubic review, PR #21).

    Any failure - not installed, no driver, PATH doesn't have it, spawn error,
    times out - means this probe found no NVIDIA GPU; other vendor detection
    paths decide the prompt kind (and if every path fails, the prompt falls back
    to DirectML). The app keeps working on CPU either way.
    macOS has no NVIDIA GPU support to check for (and onnxruntime-gpu doesn't
    ship there either), so this is only ever meaningfully exercised on Windows/Linux.

    When ``run`` is not supplied, the result is cached process-wide so startup
    routing and vendor enumeration do not spawn ``nvidia-smi`` repeatedly.
    """
    global _NVIDIA_GPU_CACHE
    if run is None and _NVIDIA_GPU_CACHE is not _UNSET:
        return bool(_NVIDIA_GPU_CACHE)
    import subprocess

    runner = run or subprocess.run
    try:
        kwargs: dict[str, Any] = {}
        if sys.platform.startswith("win"):
            # avoid a console window flashing in front of this windowed app
            # getattr, not a bare attribute access: the constant only exists on
            # the Windows build of the subprocess module, so even a test that
            # monkeypatches sys.platform to simulate Windows must not crash here
            # when actually running on a non-Windows interpreter.
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        result = runner(["nvidia-smi", "-L"], capture_output=True, text=True,
                        timeout=3, **kwargs)
        found = result.returncode == 0 and "GPU" in (result.stdout or "")
    except Exception:
        found = False
    if run is None:
        _NVIDIA_GPU_CACHE = found
    return found
