"""公開API契約のスナップショットテスト。

README の「Public API contract」節（層A / 層B / 保証外）と実コードの公開面が
ずれていないことを固定する。名前を増やすときは README・``__all__``・本テストを
同時に更新する（本テストはその一致だけを見る。振る舞いは既存テストが見る）。
"""
import dataclasses
import re
from pathlib import Path

import tagger_engine
from tagger_engine import providers as provider_module

ROOT = Path(__file__).resolve().parent.parent

# 層A: 公開API契約として保証する名前（モジュール直下）。
LAYER_A = frozenset({
    "BuildResult",
    "InferenceConfig",
    "ItemStatus",
    "ModelEntry",
    "OnnxTagger",
    "PipelineHooks",
    "PipelineResult",
    "EngineItemContext",
    "PREPROCESS_VERSION",
    "PreparedItem",
    "TagCategory",
    "TagMeta",
    "TagPrediction",
    "TagResult",
    "TaggingResults",
    "__version__",
    "auto_batch_value",
    "auto_workers_value",
    "build_inference_config",
    "build_tagger",
    "collect_tag_results",
    "discover_labels_csv",
    "discover_models",
    "engine_version",
    "filter_tags_by_solo_rule",
    "get_model_entry",
    "load_selected_tags",
    "model_default_limit",
    "model_default_threshold",
    "ort_version",
    "preprocess_version",
    "primary_onnx_file_name",
    "resolve_batch_workers",
    "run_tagging",
    "seed_thresholds_limits",
    "set_log_fn",
    "tagger_identity",
    "thresholds_limits_for_tagger",
})

# 層A のうち OnnxTagger のメソッド／属性として保証する名前。
LAYER_A_TAGGER_MEMBERS = frozenset({
    "prepare_one",
    "infer_prepared",
    "infer_prepared_scores",
    "tag_image_file",
    "effective_provider",
    "session_providers",
    "input_batch_dim",
    "unsupported_reason",
    "model_id",
    "tags",
    "inference_config",
})

# 層B: 配布統合API（モジュール直下）。
LAYER_B = frozenset({
    "GPU_PROVIDER_NAMES",
    "classify_provider",
    "last_runtime_fallback_reason",
    "make_session",
    "preload_gpu_dlls",
    "prepare_failure_reason",
    "prepare_runtime",
    "resolve_providers",
    "set_default_base_dir",
})

# 層B のうち tagger_engine.providers 側で保証する名前。
LAYER_B_PROVIDERS = frozenset({
    "enumerate_gpu_vendor_ids",
    "gpu_runtime_dir",
    "gpu_runtime_partial",
    "gpu_runtime_ready",
    "has_nvidia_gpu",
    "prompt_kind_for_device",
    "resolve_runtime_route",
    "route_from_vendor_ids",
})

# 保証外だが import 可（__all__ に残している名前）。
UNGUARANTEED_BUT_IMPORTABLE = frozenset({
    "DEFAULT_CHARACTER_THRESHOLD",
    "DEFAULT_TAG_OUTPUT_CAP",
    "flatten_alpha_to_rgb",
    "make_cpu_session_options",
    "normalize_hidden_onnx_value",
    "pixai_fallback_entry",
    "resampling_filter",
})

EXPECTED_ALL = LAYER_A | LAYER_B | UNGUARANTEED_BUT_IMPORTABLE


def _backticked(readme: str, name: str) -> bool:
    """README がその名前を ``コード`` として列挙しているか（``name()`` 形も可）。"""
    return f"`{name}`" in readme or f"`{name}()`" in readme


def _documented_names() -> frozenset[str]:
    return LAYER_A | LAYER_A_TAGGER_MEMBERS | LAYER_B | LAYER_B_PROVIDERS


def test_all_matches_the_declared_name_set():
    assert set(tagger_engine.__all__) == EXPECTED_ALL
    # 重複が混じると集合比較が通ってしまうため、並びの長さでも固定する。
    assert len(tagger_engine.__all__) == len(EXPECTED_ALL) == 54


def test_guaranteed_module_names_are_importable():
    missing = sorted(n for n in LAYER_A | LAYER_B if not hasattr(tagger_engine, n))
    assert missing == [], f"layer A/B names missing from tagger_engine: {missing}"


def test_guaranteed_provider_names_are_importable():
    missing = sorted(n for n in LAYER_B_PROVIDERS if not hasattr(provider_module, n))
    assert missing == [], f"layer B names missing from tagger_engine.providers: {missing}"


def _tagger_member_exists(name: str) -> bool:
    """メソッドは実体、公開属性はクラス注釈（__init__ で代入）として存在する。"""
    if hasattr(tagger_engine.OnnxTagger, name):
        return True
    return name in getattr(tagger_engine.OnnxTagger, "__annotations__", {})


def test_guaranteed_tagger_members_exist():
    missing = sorted(n for n in LAYER_A_TAGGER_MEMBERS if not _tagger_member_exists(n))
    assert missing == [], f"guaranteed OnnxTagger members missing: {missing}"


def test_unguaranteed_names_stay_importable():
    """0.2.0 まで __all__ に残す約束（黙って消えないこと）。"""
    missing = sorted(n for n in UNGUARANTEED_BUT_IMPORTABLE if not hasattr(tagger_engine, n))
    assert missing == [], f"unguaranteed but importable names missing: {missing}"


def test_version_matches_pyproject():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'(?m)^version = "([^"]+)"', text)
    assert match is not None, "version is missing from pyproject.toml"
    assert match.group(1) == tagger_engine.__version__
    assert tagger_engine.engine_version() == tagger_engine.__version__


def test_readme_documents_every_guaranteed_name():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    missing = sorted(n for n in _documented_names() if not _backticked(readme, n))
    assert missing == [], f"names missing from README's Public API contract: {missing}"


def test_readme_declares_layers_and_policy():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for heading in (
        "## Public API contract",
        "### Layer A",
        "### Layer B",
        "### Not guaranteed",
        "### Behaviour contract",
        "### Providers",
        "### Versioning and compatibility policy",
    ):
        assert heading in readme, heading


def test_build_result_kind_vocabulary_is_documented():
    """kind の語彙が README・docstring・実コードで一致していること。"""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    docstring = tagger_engine.BuildResult.__doc__ or ""
    for kind in ("ok", "missing", "unknown_model", "unsupported", "error"):
        assert kind in readme, kind
        assert kind in docstring, kind
    fields = {field.name: field for field in dataclasses.fields(tagger_engine.BuildResult)}
    assert set(fields) == {"tagger", "entry", "reason", "model_path", "kind"}
    assert fields["kind"].default == "error"
