"""tagger-engine: ONNX tagger engine extracted as an independent package.

Qt 非依存。公開面は README の「Public API contract」節で宣言しており、
保証範囲は次の 3 層に分かれる（README が正、ここはその要約）。

層A（公開API契約として保証。削除・改名・引数の意味変更・戻り値や語彙の変更は
破壊的変更）:
- 構築: ``build_tagger`` / ``BuildResult``（``kind`` は ok / missing /
  unknown_model / unsupported / error。失敗は例外ではなく kind / reason で返す）。
  ``tagger`` を使えるのは kind が ok のときだけ。unsupported は「非 tagger 型で
  tagger=None」「構築済みだが推論不可で tagger 非None」の 2 形態、missing は
  モデルファイル欠落のほか構築時の FileNotFoundError（タグCSV欠落等。entry と
  model_path は None）も含む
- captioner: ``build_captioner`` / ``CaptionerBuildResult`` /
  ``CaptionerConfig`` / ``build_captioner_config`` / ``Florence2Captioner``。
  ``build_captioner`` は CPU 専用（``CPUExecutionProvider`` 固定）で、manifest の
  ``network.files`` から 4 ONNX と tokenizer を解決する。``kind`` は tagger と
  同じ 5 語彙。``tokenizers`` は optional extra ``tagger_engine[captioner]``。
  1 枚単位の入口は ``Florence2Captioner.generate``（戻り値 ``(text, cancelled)``）
  で、画像列の反復・出力ファイル操作は利用側の責務
- 一括: ``collect_tag_results`` / ``TaggingResults`` / ``run_tagging`` /
  ``PipelineHooks`` / ``PipelineResult`` / ``EngineItemContext`` / ``ItemStatus``
- ストリーミング: ``iter_tag_results`` / ``StreamItem``（完了順・入力順は
  保証しない）と、書込フックから切り離した ``duplicate_output_indices``
- 単一・生スコア: ``OnnxTagger.prepare_one`` / ``infer_prepared`` /
  ``infer_prepared_scores`` / ``infer_prepared_with_scores`` /
  ``tag_image_file``。公開属性は
  ``effective_provider`` / ``session_providers`` / ``input_batch_dim`` /
  ``unsupported_reason`` / ``model_id`` / ``tags`` / ``inference_config``
- 型: ``TagResult`` / ``TagPrediction`` / ``TagMeta`` / ``TagCategory`` /
  ``PreparedItem`` / ``InferenceConfig`` / ``ModelEntry`` / ``OnnxTagger``
- レジストリ・設定: ``discover_models`` / ``get_model_entry`` /
  ``primary_onnx_file_name`` / ``build_inference_config`` /
  ``load_selected_tags`` / ``discover_labels_csv`` / ``filter_tags_by_solo_rule``
- 閾値・自動値: ``seed_thresholds_limits`` / ``thresholds_limits_for_tagger`` /
  ``model_default_threshold`` / ``model_default_limit`` /
  ``resolve_batch_workers`` / ``auto_batch_value`` / ``auto_workers_value``
- 版・実効値: ``__version__`` / ``engine_version()`` / ``ort_version()`` /
  ``preprocess_version()`` / ``PREPROCESS_VERSION`` / ``tagger_identity()``
- ログ注入: ``set_log_fn``

層B（配布統合API。保証するが、変更はマイナー版で可・CHANGELOG 必須）:
- ``prepare_runtime`` / ``prepare_failure_reason``: ORT を import する前に呼ぶ
  差し替えブートストラップ（DirectML コア含む）。``make_session`` /
  ``build_tagger`` / ``build_captioner`` は未ロード時に内部でこれを呼ぶため
  通常は意識しなくてよい（captioner は成功済み準備と GPU 未整備でコア復元済みの
  準備を再利用し、コア状態不明の失敗のみ再試行する。captioner とタガーを同一
  プロセスで使う場合の DirectML の順序条件は README 参照）
- ``preload_gpu_dlls`` / ``set_default_base_dir``（基準ディレクトリはパス注入。
  ``set_default_base_dir`` が取るのはパスではなく「基準ディレクトリを返す
  引数なし callable」。未注入時の既定はパッケージ親ディレクトリで、
  カレントディレクトリは使わない）
- ``make_session`` / ``resolve_providers``（戻り型は
  ``list[str | tuple[str, dict]]``。注釈にはこの形か、要素型の別名
  ``tagger_engine.providers.ProviderSpec``（別名自体は保証外）を使う） /
  ``classify_provider`` / ``GPU_PROVIDER_NAMES`` /
  ``last_runtime_fallback_reason``（単一スロット。候補失敗は上書きされ、
  DirectML 成功時は候補分だけ消え、auto の経路レベル理由は残る）
- ``tagger_engine.providers``: ``gpu_runtime_dir`` / ``gpu_runtime_ready`` /
  ``gpu_runtime_partial`` / ``route_from_vendor_ids`` /
  ``resolve_runtime_route`` / ``prompt_kind_for_device`` /
  ``enumerate_gpu_vendor_ids`` / ``has_nvidia_gpu``
- 較正コア（``tagger_engine.calibration`` から再輸出）: ``CALIBRATION_SCHEMA_VERSION`` /
  ``CALIBRATION_MATERIAL_SOURCES`` / ``CALIBRATION_COMPOSITIONS`` /
  ``CalibrationValues`` / ``CalibrationSample`` / ``CalibrationSelection`` /
  ``CalibrationAutoResolution`` / ``CalibrationContext`` / ``CalibrationApplication`` /
  ``CalibrationTransition`` / ``select_calibration`` / ``resolve_auto_calibration`` /
  ``resolve_batch_workers_with_calibration`` / ``calibration_payload_problems`` /
  ``calibration_save_problems`` / ``make_calibration_payload`` /
  ``serialize_calibration`` / ``deserialize_calibration`` / ``apply_calibration`` /
  ``calibration_proposal_suppressed`` / ``transition_calibration_storage``
- 較正の子プロセス監督と掃引（``tagger_engine.calibration_sweep`` から再輸出）:
  ``SUPERVISION_SCHEMA_VERSION`` / ``SweepCondition`` / ``SweepResult`` /
  ``SupervisionResult`` / ``supervision_payload_problems`` /
  ``write_supervision_result`` / ``run_supervised_condition`` /
  ``run_calibration_sweep``
- 較正材料テストチャート（``tagger_engine.calibration_material`` から再輸出）:
  ``MATERIAL_MANIFEST_SCHEMA_VERSION`` / ``CHART_ALGORITHM_VERSION`` /
  ``CALIBRATION_MATERIAL_PROVENANCES`` / ``CalibrationChartSpec`` /
  ``CalibrationMaterial`` / ``CalibrationMaterialFetch`` /
  ``material_source_for_provenance`` / ``default_chart_specs`` /
  ``render_calibration_chart`` / ``material_manifest_problems`` /
  ``verify_material_files`` / ``generate_calibration_charts`` /
  ``load_calibration_material`` / ``fetch_calibration_material``

保証外:
- 上記以外の名前、``tagger_engine.text_io`` 全体、層B に挙げた
  ``tagger_engine.providers``・``tagger_engine.calibration``・
  ``tagger_engine.calibration_sweep``・``tagger_engine.calibration_material``
  以外のサブモジュール直接参照、アンダースコア名。
- 0.2.0 で次の名前を ``__all__`` から外し、パッケージ直下への再輸出も
  やめた（定義元のサブモジュールからは直接 import できるが保証外）:
  ``DEFAULT_CHARACTER_THRESHOLD`` / ``DEFAULT_TAG_OUTPUT_CAP`` /
  ``flatten_alpha_to_rgb`` / ``make_cpu_session_options`` /
  ``normalize_hidden_onnx_value`` / ``pixai_fallback_entry`` /
  ``resampling_filter``。``__all__`` は層A・層Bの 2 層のみ。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import core as _core
from .calibration import (
    CALIBRATION_COMPOSITIONS,
    CALIBRATION_MATERIAL_SOURCES,
    CALIBRATION_SCHEMA_VERSION,
    CalibrationApplication,
    CalibrationAutoResolution,
    CalibrationContext,
    CalibrationSample,
    CalibrationSelection,
    CalibrationTransition,
    CalibrationValues,
    apply_calibration,
    calibration_payload_problems,
    calibration_proposal_suppressed,
    calibration_save_problems,
    deserialize_calibration,
    make_calibration_payload,
    resolve_auto_calibration,
    resolve_batch_workers_with_calibration,
    select_calibration,
    serialize_calibration,
    transition_calibration_storage,
)
from .calibration_material import (
    CALIBRATION_MATERIAL_PROVENANCES,
    CHART_ALGORITHM_VERSION,
    MATERIAL_MANIFEST_SCHEMA_VERSION,
    CalibrationChartSpec,
    CalibrationMaterial,
    CalibrationMaterialFetch,
    default_chart_specs,
    fetch_calibration_material,
    generate_calibration_charts,
    load_calibration_material,
    material_manifest_problems,
    material_source_for_provenance,
    render_calibration_chart,
    verify_material_files,
)
from .calibration_sweep import (
    SUPERVISION_SCHEMA_VERSION,
    SupervisionResult,
    SweepCondition,
    SweepResult,
    run_calibration_sweep,
    run_supervised_condition,
    supervision_payload_problems,
    write_supervision_result,
)
from .captioner import (
    CaptionerBuildResult,
    CaptionerConfig,
    Florence2Captioner,
    build_captioner,
    build_captioner_config,
)
from .core import (
    InferenceConfig,
    OnnxTagger,
    PreparedItem,
    TagCategory,
    TagMeta,
    TagPrediction,
    TagResult,
    _normalize_onnx_threads,
    auto_batch_value,
    auto_workers_value,
    build_inference_config,
    discover_labels_csv,
    filter_tags_by_solo_rule,
    load_selected_tags,
    model_default_limit,
    model_default_threshold,
    resolve_batch_workers,
    seed_thresholds_limits,
    thresholds_limits_for_tagger,
)
from .pipeline import (
    EngineItemContext,
    ItemStatus,
    PipelineHooks,
    PipelineResult,
    StreamItem,
    TaggingResults,
    collect_tag_results,
    duplicate_output_indices,
    iter_tag_results,
    run_tagging,
)
from .providers import (
    GPU_PROVIDER_NAMES,
    classify_provider,
    last_runtime_fallback_reason,
    make_session,
    preload_gpu_dlls,
    prepare_failure_reason,
    prepare_runtime,
    resolve_providers,
    set_default_base_dir,
)
from .providers import (
    set_log_fn as providers_set_log_fn,
)
from .registry import (
    ModelEntry,
    discover_models,
    get_model_entry,
    primary_onnx_file_name,
)

__version__ = "0.4.2"

# 前処理（読込・EXIF・合成・resize・正規化）の意味論の版。テンソルの
# 並びや補間・背景色の扱いを変えたら上げる（分離キーの材料として公開する）。
PREPROCESS_VERSION = "1"


def engine_version() -> str:
    return __version__


def preprocess_version() -> str:
    return PREPROCESS_VERSION


def ort_version() -> str:
    """インストール済み onnxruntime の版。import せずに引く（差し替え前の公開APIでも安全）。"""
    from .providers import _installed_ort_version

    return _installed_ort_version() or "unknown"


__all__ = [
    "CALIBRATION_COMPOSITIONS",
    "CALIBRATION_MATERIAL_PROVENANCES",
    "CALIBRATION_MATERIAL_SOURCES",
    "CALIBRATION_SCHEMA_VERSION",
    "CHART_ALGORITHM_VERSION",
    "GPU_PROVIDER_NAMES",
    "MATERIAL_MANIFEST_SCHEMA_VERSION",
    "PREPROCESS_VERSION",
    "SUPERVISION_SCHEMA_VERSION",
    "BuildResult",
    "CalibrationApplication",
    "CalibrationAutoResolution",
    "CalibrationChartSpec",
    "CalibrationContext",
    "CalibrationMaterial",
    "CalibrationMaterialFetch",
    "CalibrationSample",
    "CalibrationSelection",
    "CalibrationTransition",
    "CalibrationValues",
    "CaptionerBuildResult",
    "CaptionerConfig",
    "EngineItemContext",
    "Florence2Captioner",
    "InferenceConfig",
    "ItemStatus",
    "ModelEntry",
    "OnnxTagger",
    "PipelineHooks",
    "PipelineResult",
    "PreparedItem",
    "StreamItem",
    "SupervisionResult",
    "SweepCondition",
    "SweepResult",
    "TagCategory",
    "TagMeta",
    "TagPrediction",
    "TagResult",
    "TaggingResults",
    "__version__",
    "apply_calibration",
    "auto_batch_value",
    "auto_workers_value",
    "build_captioner",
    "build_captioner_config",
    "build_inference_config",
    "build_tagger",
    "calibration_payload_problems",
    "calibration_proposal_suppressed",
    "calibration_save_problems",
    "classify_provider",
    "collect_tag_results",
    "default_chart_specs",
    "deserialize_calibration",
    "discover_labels_csv",
    "discover_models",
    "duplicate_output_indices",
    "engine_version",
    "fetch_calibration_material",
    "filter_tags_by_solo_rule",
    "generate_calibration_charts",
    "get_model_entry",
    "iter_tag_results",
    "last_runtime_fallback_reason",
    "load_calibration_material",
    "load_selected_tags",
    "make_calibration_payload",
    "make_session",
    "material_manifest_problems",
    "material_source_for_provenance",
    "model_default_limit",
    "model_default_threshold",
    "ort_version",
    "preload_gpu_dlls",
    "prepare_failure_reason",
    "prepare_runtime",
    "preprocess_version",
    "primary_onnx_file_name",
    "render_calibration_chart",
    "resolve_auto_calibration",
    "resolve_batch_workers",
    "resolve_batch_workers_with_calibration",
    "resolve_providers",
    "run_calibration_sweep",
    "run_supervised_condition",
    "run_tagging",
    "seed_thresholds_limits",
    "select_calibration",
    "serialize_calibration",
    "set_default_base_dir",
    "set_log_fn",
    "supervision_payload_problems",
    "tagger_identity",
    "thresholds_limits_for_tagger",
    "transition_calibration_storage",
    "verify_material_files",
    "write_supervision_result",
]


@dataclass
class BuildResult:
    """ビルダーの戻り値。構築失敗は例外ではなく理由として返す。

    kind は機械可読な種別（使えるのは "ok" のときだけ）:
      "ok"（構築成功・対応）/
      "missing"（モデルファイル欠落。加えて構築中の FileNotFoundError も
        ここに来る＝タグCSV欠落などで、その場合は entry と model_path が None）/
      "unknown_model"（未知IDで後退先なし、tagger と entry は None）/
      "unsupported"（非対応。2形態あり、entry.model_type が tagger 以外なら
        tagger は None、構築できたが推論できない場合は tagger は非None）/
      "error"（その他。安全でないファイル名を含む）。
    reason は表示用の詳細文字列。
    """
    tagger: OnnxTagger | None
    entry: ModelEntry | None
    reason: str | None = None
    model_path: Path | None = None
    kind: str = "error"


def tagger_identity(tagger) -> dict[str, Any]:
    """分離キーとして使える材料を返す（等価類の定義は利用側の責務）。

    ``weights_partial_fingerprint`` is a partial fingerprint over the file size
    and the first/last 1 MiB, not a full-file hash. When it cannot be read it is
    ``"unavailable"`` rather than an empty string.
    """
    import hashlib as _hashlib
    tags = list(getattr(tagger, "tags", []) or [])
    tags_fingerprint = _hashlib.sha256(
        "\n".join(f"{getattr(t, 'name', '')}\t{int(getattr(t, 'category', 0) or 0)}" for t in tags)
        .encode("utf-8")).hexdigest()[:16] if tags else ""
    weights_partial_fingerprint = "unavailable"
    _mp = getattr(tagger, "model_path", None)
    if _mp is not None:
        try:
            _p = Path(_mp)
            if _p.is_file():
                _h = _hashlib.sha256()
                _size = _p.stat().st_size
                _h.update(str(_size).encode())
                with _p.open("rb") as _f:
                    _h.update(_f.read(1024 * 1024))
                    if _size > 1024 * 1024:
                        _f.seek(max(0, _size - 1024 * 1024))
                        _h.update(_f.read(1024 * 1024))
                weights_partial_fingerprint = _h.hexdigest()[:16]
        except OSError:
            weights_partial_fingerprint = "unavailable"
    _cfg = getattr(tagger, "inference_config", None)
    preprocess = {
        "input_size": int(getattr(_cfg, "input_size", 0) or 0),
        "layout": str(getattr(_cfg, "layout", "") or ""),
        "channel_order": str(getattr(_cfg, "channel_order", "") or ""),
        "rescale_to_unit": bool(getattr(_cfg, "rescale_to_unit", True)),
        "pad_color_rgb": list(getattr(_cfg, "pad_color_rgb", ()) or ()),
        "alpha_background_rgb": (list(_cfg.alpha_background_rgb)
                                  if getattr(_cfg, "alpha_background_rgb", None) is not None else None),
        "normalize_mean": (list(_cfg.normalize_mean)
                            if getattr(_cfg, "normalize_mean", None) is not None else None),
        "normalize_std": (list(_cfg.normalize_std)
                           if getattr(_cfg, "normalize_std", None) is not None else None),
        "extra_inputs": list(getattr(_cfg, "extra_inputs", ()) or ()),
        "output_name_hint": str(getattr(_cfg, "output_name_hint", "") or ""),
        "output_activation": str(getattr(_cfg, "output_activation", "") or ""),
        "resampling": str(getattr(_cfg, "resampling", "") or ""),
    } if _cfg is not None else {}
    return {
        "model_id": str(getattr(tagger, "model_id", "") or ""),
        "weights_partial_fingerprint": weights_partial_fingerprint,
        "weights_fingerprint": weights_partial_fingerprint,
        "preprocess": preprocess,
        "engine_version": engine_version(),
        "ort_version": ort_version(),
        "preprocess_version": preprocess_version(),
        "effective_provider": str(getattr(tagger, "effective_provider", "") or ""),
        "providers": list(getattr(tagger, "session_providers", []) or []),
        "input_batch_dim": getattr(tagger, "input_batch_dim", None),
        "unsupported_reason": getattr(tagger, "unsupported_reason", None),
        "tag_count": len(tags),
        "tags_fingerprint": tags_fingerprint,
        "input_size": int(getattr(getattr(tagger, "inference_config", None), "input_size", 0) or 0),
    }


def set_log_fn(fn) -> None:
    """エンジン全体のデバッグログ先を注入する（アプリ側の初期化で呼ぶ）。"""
    _core.set_log_fn(fn)
    providers_set_log_fn(fn)
    from . import registry as _registry
    _registry.set_log_fn(fn)


def build_tagger(
    model_id: str,
    models_root,
    *,
    device: str = "cpu",
    onnx_threads: int = 0,
    resource_root=None,
    fallback_model_path=None,
    get_string=None,
    base_dir=None,
) -> BuildResult:
    """モデルIDと置き場からタガーを構築する。

    解決規則はアプリ本体の従来どおり: PixAI v0.9 疑似エントリ、
    未知IDは fallback_model_path（あれば）への後退、それ以外は
    レジストリのマニフェストに従う。entry の model_dir を正とし、
    タグCSV探索も同じ基準（モデルファイルの親）で行う。旧配置の
    PixAI（models_root 配下に無い）は fallback_model_path があればそちらを使う。
    構築失敗は例外にせず kind/reason で返す（呼び出し側を止めない）。
    """
    models_root = Path(models_root)
    roots = [models_root]
    if resource_root is not None:
        roots.append(Path(resource_root))
    pixai_model_dir = models_root / "pixai-tagger-v0.9"
    try:
        entry = get_model_entry(model_id, roots, pixai_model_dir, include_missing_pixai=True)
        tags_csv_path = None
        if entry is not None and entry.model_type != "tagger":
            return BuildResult(tagger=None, entry=entry,
                               reason=f"model_type={entry.model_type} is not a tagger",
                               kind="unsupported")
        if entry is not None and entry.model_id == "pixai-tagger-v0.9":
            model_path = pixai_model_dir / "model.onnx"
            if not model_path.is_file() and fallback_model_path is not None \
                    and Path(fallback_model_path).is_file():
                model_path = Path(fallback_model_path)
            inference_config = InferenceConfig()
        elif entry is None:
            if fallback_model_path is None:
                return BuildResult(tagger=None, entry=None,
                                   reason=f"unknown model_id: {model_id}",
                                   kind="unknown_model")
            model_path = Path(fallback_model_path)
            inference_config = InferenceConfig()
        else:
            onnx_name = primary_onnx_file_name(entry)
            from .providers import _is_safe_filename
            if not _is_safe_filename(onnx_name):
                return BuildResult(tagger=None, entry=entry,
                                   reason=f"unsafe model file name: {onnx_name!r}",
                                   kind="error")
            model_path = entry.model_dir / onnx_name
            inference_config = build_inference_config(entry.config)
            from .registry import config_mapping as _cm
            tags_file_name = _cm(entry.config, "tags_csv").get("file_name")
            if tags_file_name:
                if not _is_safe_filename(tags_file_name):
                    return BuildResult(tagger=None, entry=entry,
                                       reason=f"unsafe tags file name: {tags_file_name!r}",
                                       kind="error")
                tags_csv_path = entry.model_dir / tags_file_name
        if not model_path.is_file():
            return BuildResult(tagger=None, entry=entry,
                               reason=f"model file not found: {model_path}",
                               model_path=model_path, kind="missing")
        tagger = OnnxTagger(
            model_path=model_path,
            tags_csv=tags_csv_path,
            get_string=get_string,
            inference_config=inference_config,
            intra_op_num_threads=_normalize_onnx_threads(onnx_threads),
            onnx_device=device,
            base_dir=Path(base_dir) if base_dir is not None else None,
        )
        try:
            tagger.model_id = model_id
        except Exception:
            pass
        reason = getattr(tagger, "unsupported_reason", None)
        return BuildResult(tagger=tagger, entry=entry, reason=reason,
                           model_path=model_path,
                           kind="unsupported" if reason else "ok")
    except FileNotFoundError as e:
        return BuildResult(tagger=None, entry=None, reason=f"{type(e).__name__}: {e}", kind="missing")
    except Exception as e:
        return BuildResult(tagger=None, entry=None, reason=f"{type(e).__name__}: {e}", kind="error")
