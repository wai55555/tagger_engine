"""公開API契約のスナップショットテスト。

README の「Public API contract」節（層A / 層B / 保証外）と実コードの公開面が
ずれていないことを固定する。名前を増やすときは README・``__all__``・本テストを
同時に更新する（本テストはその一致だけを見る。振る舞いは既存テストが見る）。
"""
import dataclasses
import inspect
import re
import types
import typing
from pathlib import Path

import tagger_engine
from tagger_engine import providers as provider_module

ROOT = Path(__file__).resolve().parent.parent

# 層A: 公開API契約として保証する名前（モジュール直下）。
LAYER_A = frozenset({
    "BuildResult",
    "EngineItemContext",
    "InferenceConfig",
    "ItemStatus",
    "ModelEntry",
    "OnnxTagger",
    "PREPROCESS_VERSION",
    "PipelineHooks",
    "PipelineResult",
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

# 層A のうち OnnxTagger のメソッドとして保証する名前。
LAYER_A_TAGGER_METHODS = frozenset({
    "infer_prepared",
    "infer_prepared_scores",
    "prepare_one",
    "tag_image_file",
})

# 層A のうち OnnxTagger の公開属性として保証する名前。
LAYER_A_TAGGER_ATTRIBUTES = frozenset({
    "effective_provider",
    "inference_config",
    "input_batch_dim",
    "model_id",
    "session_providers",
    "tags",
    "unsupported_reason",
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

EXPECTED_ALL = LAYER_A | LAYER_B

# tagger_identity() が返す dict のキー集合（README の層A で宣言）。
IDENTITY_KEYS = frozenset({
    "effective_provider",
    "engine_version",
    "input_batch_dim",
    "input_size",
    "model_id",
    "ort_version",
    "preprocess",
    "preprocess_version",
    "providers",
    "tag_count",
    "tags_fingerprint",
    "unsupported_reason",
    "weights_fingerprint",
    "weights_partial_fingerprint",
})

# 各節に現れてよい「API 名でない語」（型・語彙・フィールド名など）。
# ここに無い語が節に増えたら、それは宣言の追加か誤記なのでテストを落とす。
NON_API_TOKENS = {
    "layer_a": frozenset({
        "FileNotFoundError", "None", "entry", "error", "kind", "missing",
        "model_path", "ok", "reason", "session", "tagger", "unknown_model",
        "unsupported",
    }),
    "layer_b": frozenset({"base_dir", "models_root"}),
    "not_guaranteed": frozenset({"__all__"}),
}

LAYER_A_SECTION_NAMES = LAYER_A | LAYER_A_TAGGER_METHODS | LAYER_A_TAGGER_ATTRIBUTES | IDENTITY_KEYS
LAYER_B_SECTION_NAMES = LAYER_B | LAYER_B_PROVIDERS

_CONTRACT_HEADING = "## Public API contract"
_LAYER_A_PREFIX = "Layer A"
_LAYER_B_PREFIX = "Layer B"
_NOT_GUARANTEED_PREFIX = "Not guaranteed"

_CODE_SPAN = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)(?:\(\))?`")


def _contract_sections() -> dict[str, str]:
    """README の契約節を "### " 見出しごとに切り出す（次の "## " で打ち切る）。"""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    start = text.index(_CONTRACT_HEADING)
    sections: dict[str, str] = {}
    current = ""
    for line in text[start:].splitlines()[1:]:
        if line.startswith("## "):
            break
        if line.startswith("### "):
            current = line[4:].strip()
            sections[current] = ""
            continue
        if current:
            sections[current] += line + "\n"
    return sections


def _section(sections: dict[str, str], prefix: str) -> str:
    for name, body in sections.items():
        if name.startswith(prefix):
            return body
    raise AssertionError(f"README contract section starting with {prefix!r} is missing")


def _code_spans(body: str) -> frozenset[str]:
    return frozenset(_CODE_SPAN.findall(body))


def _module_value_exists(name: str) -> bool:
    """モジュール直下の値（サブモジュール参照は除く）。"""
    value = getattr(tagger_engine, name, None)
    return value is not None and not isinstance(value, types.ModuleType)


def _tagger_member_exists(name: str) -> bool:
    """OnnxTagger のメソッド実体、または公開属性の注釈があること。"""
    if callable(getattr(tagger_engine.OnnxTagger, name, None)):
        return True
    return name in getattr(tagger_engine.OnnxTagger, "__annotations__", {})


def test_all_matches_the_declared_name_set():
    assert set(tagger_engine.__all__) == EXPECTED_ALL
    # 重複が混じると集合比較が通ってしまうため、並びの長さでも固定する。
    assert len(tagger_engine.__all__) == len(EXPECTED_ALL) == 47
    # 保証外名は __all__ に入らない（0.2.0 の整理）。
    assert sorted(UNGUARANTEED_BUT_IMPORTABLE & set(tagger_engine.__all__)) == []


def test_readme_dotted_references_resolve():
    """README の `tagger_engine.<name>` 形式の参照が実在する（照合の射程外を作らない）。"""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    dotted = set(re.findall(r"`tagger_engine\.([A-Za-z_][A-Za-z0-9_]*)", readme))
    assert dotted, "no dotted references found"
    missing = sorted(name for name in dotted if not hasattr(tagger_engine, name))
    assert missing == [], f"README references missing attributes: {missing}"


def test_layer_a_names_are_declared_and_importable():
    section = _section(_contract_sections(), _LAYER_A_PREFIX)
    tokens = _code_spans(section)
    # 逆向きも含めた完全一致: 節の語（API 名でない語を除く）は期待集合と同一。
    assert sorted(tokens - NON_API_TOKENS["layer_a"]) == sorted(LAYER_A_SECTION_NAMES), (
        "the layer A section and the declared layer A surface disagree"
    )
    missing_in_code = sorted(
        n for n in LAYER_A | LAYER_A_TAGGER_METHODS | LAYER_A_TAGGER_ATTRIBUTES
        if not _module_value_exists(n) and not _tagger_member_exists(n)
    )
    assert missing_in_code == [], f"layer A names not reachable in code: {missing_in_code}"
    # tagger_identity() のキーは層A節に列挙されていること。
    assert sorted(IDENTITY_KEYS - tokens) == [], "identity keys are not listed in the layer A section"


def test_layer_b_names_are_declared_and_importable():
    tokens = _code_spans(_section(_contract_sections(), _LAYER_B_PREFIX))
    assert sorted(tokens - NON_API_TOKENS["layer_b"]) == sorted(LAYER_B_SECTION_NAMES), (
        "the layer B section and the declared layer B surface disagree"
    )
    missing_in_code = sorted(n for n in LAYER_B if not hasattr(tagger_engine, n))
    assert missing_in_code == [], f"layer B names missing from tagger_engine: {missing_in_code}"
    missing_provider = sorted(n for n in LAYER_B_PROVIDERS if not hasattr(provider_module, n))
    assert missing_provider == [], f"layer B names missing from tagger_engine.providers: {missing_provider}"


def test_unguaranteed_names_are_declared_and_not_exported():
    body = _section(_contract_sections(), _NOT_GUARANTEED_PREFIX)
    tokens = _code_spans(body)
    assert sorted(tokens - NON_API_TOKENS["not_guaranteed"]) == sorted(
        UNGUARANTEED_BUT_IMPORTABLE), "the not-guaranteed section and the declared set disagree"
    # 0.2.0: __all__ から外し、パッケージ直下への再輸出もしない。
    in_all = sorted(n for n in UNGUARANTEED_BUT_IMPORTABLE if n in tagger_engine.__all__)
    assert in_all == [], f"unguaranteed names are still in __all__: {in_all}"
    still_exported = sorted(n for n in UNGUARANTEED_BUT_IMPORTABLE if hasattr(tagger_engine, n))
    assert still_exported == [], f"unguaranteed names are still re-exported: {still_exported}"
    # 定義元のサブモジュールからは取得できる（保証外のまま）。
    assert hasattr(provider_module, "classify_provider")
    from tagger_engine import core as core_module
    from tagger_engine import registry as registry_module
    for module, name in (
        (core_module, "DEFAULT_TAG_OUTPUT_CAP"),
        (core_module, "flatten_alpha_to_rgb"),
        (core_module, "make_cpu_session_options"),
        (core_module, "normalize_hidden_onnx_value"),
        (core_module, "resampling_filter"),
        (registry_module, "DEFAULT_CHARACTER_THRESHOLD"),
        (registry_module, "pixai_fallback_entry"),
    ):
        assert hasattr(module, name), f"{module.__name__}.{name} disappeared"
    # 名簿に書いた all の件数は数字ごと固定する（"147 names" などは一致しない）。
    found = re.findall(r"\b(\d+) names\b", body)
    assert found == ["47"], f"the __all__ size statement is missing or wrong: {found}"


def test_layer_sections_are_disjoint():
    sections = _contract_sections()
    layer_a = _code_spans(_section(sections, _LAYER_A_PREFIX))
    layer_b = _code_spans(_section(sections, _LAYER_B_PREFIX))
    assert sorted(LAYER_A & layer_b) == [], "layer A names leaked into the layer B list"
    assert sorted(LAYER_B & layer_a) == [], "layer B names leaked into the layer A list"


def test_guaranteed_tagger_members_exist():
    problems = []
    for name in sorted(LAYER_A_TAGGER_METHODS):
        if not callable(getattr(tagger_engine.OnnxTagger, name, None)):
            problems.append(f"{name} is not a callable method")
    annotations = getattr(tagger_engine.OnnxTagger, "__annotations__", {})
    init_source = inspect.getsource(tagger_engine.OnnxTagger.__init__)
    # build_tagger が後から設定する class 属性だけは代入を要求しない。
    class_attribute_only = {"model_id"}
    for name in sorted(LAYER_A_TAGGER_ATTRIBUTES):
        if name not in annotations:
            problems.append(f"{name} is not annotated on OnnxTagger")
        # 名前の境界まで見る（self.tags は self.tags_cache に一致させない）。
        assigned = re.search(rf"self\.{re.escape(name)}\b", init_source) is not None
        if not assigned and name not in class_attribute_only:
            problems.append(f"{name} is not assigned in OnnxTagger.__init__")
        if name in class_attribute_only and not hasattr(tagger_engine.OnnxTagger, name):
            problems.append(f"{name} is neither assigned nor a class attribute")
    assert problems == [], problems


def test_build_result_kind_vocabulary_matches_code():
    """kind の語彙が README・docstring・生成箇所で一致していること。"""
    kinds = ("ok", "missing", "unknown_model", "unsupported", "error")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    docstring = tagger_engine.BuildResult.__doc__ or ""
    source = inspect.getsource(tagger_engine.build_tagger)
    for kind in kinds:
        assert kind in readme, kind
        assert kind in docstring, kind
    # 生成される kind は閉じていること（新しい語彙が増えたら宣言も更新する）。
    produced = set(re.findall(r'kind="([a-z_]+)"', source))
    assert '"ok"' in source, "build_tagger never produces kind=ok"
    produced.add("ok")
    assert produced == set(kinds), f"build_tagger produces unexpected kinds: {sorted(produced)}"
    fields = {field.name: field for field in dataclasses.fields(tagger_engine.BuildResult)}
    assert set(fields) == {"tagger", "entry", "reason", "model_path", "kind"}
    assert fields["kind"].default == "error"


def test_metadata_matches_pyproject():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    project = text.split("[project]", 1)[1].split("\n[", 1)[0]
    version = re.search(r'(?m)^version = "([^"]+)"', project)
    assert version is not None, "version is missing from [project]"
    assert version.group(1) == tagger_engine.__version__
    assert tagger_engine.engine_version() == tagger_engine.__version__
    assert 'requires-python = ">=3.10"' in project
    assert text.count('"numpy>=1.26,<3"') == 1
    assert text.count('"Pillow>=10,<14"') == 1
    expected_pins = {
        'cpu = ["onnxruntime==1.23.0"]',
        'gpu = ["onnxruntime-gpu==1.23.0"]',
        'directml = ["onnxruntime-directml==1.23.0"]',
    }
    ort_lines = [line.strip() for line in text.splitlines() if "onnxruntime" in line]
    assert {line for line in ort_lines if line in expected_pins} == expected_pins
    for line in ort_lines:
        assert line in expected_pins or line.startswith("#"), f"unexpected onnxruntime line: {line}"


def test_declared_constants_keep_their_values():
    """定数は名前だけでなく値も固定する（差し替え・改変を検出する）。"""
    assert tagger_engine.PREPROCESS_VERSION == "1"
    assert tagger_engine.preprocess_version() == tagger_engine.PREPROCESS_VERSION
    assert tagger_engine.GPU_PROVIDER_NAMES == frozenset({
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "TensorRTExecutionProvider",
        "TensorrtExecutionProvider",
    })
    from tagger_engine.core import DEFAULT_TAG_OUTPUT_CAP as _cap
    assert _cap == 100
    assert tagger_engine.classify_provider("DmlExecutionProvider") == "gpu"
    assert tagger_engine.classify_provider("CPUExecutionProvider") == "cpu"


def test_identity_keys_are_declared():
    assert set(tagger_engine.tagger_identity(object())) == IDENTITY_KEYS


def test_identity_values_match_the_same_named_public_values():
    """キー名が同じ公開値（版・実効値）と一致する（別名キーの取り違えを防ぐ）。"""
    class _IdentityTagger:
        def __init__(self):
            self.model_id = "m1"
            self.effective_provider = "CPUExecutionProvider"
            self.session_providers = ["CPUExecutionProvider"]
            self.input_batch_dim = 4
            self.unsupported_reason = None
            self.tags: list = []
            self.inference_config = None
            self.model_path = None

    tagger = _IdentityTagger()
    identity = tagger_engine.tagger_identity(tagger)
    assert identity["engine_version"] == tagger_engine.engine_version()
    assert identity["ort_version"] == tagger_engine.ort_version()
    assert identity["preprocess_version"] == tagger_engine.preprocess_version()
    assert identity["model_id"] == tagger.model_id
    assert identity["effective_provider"] == tagger.effective_provider
    assert identity["providers"] == tagger.session_providers
    assert identity["input_batch_dim"] == tagger.input_batch_dim
    assert identity["weights_fingerprint"] == identity["weights_partial_fingerprint"]


def test_entry_point_signatures_are_frozen():
    required = inspect.Parameter.empty
    build = inspect.signature(tagger_engine.build_tagger)
    assert [(n, p.default) for n, p in build.parameters.items()] == [
        ("model_id", required),
        ("models_root", required),
        ("device", "cpu"),
        ("onnx_threads", 0),
        ("resource_root", None),
        ("fallback_model_path", None),
        ("get_string", None),
        ("base_dir", None),
    ]

    run = inspect.signature(tagger_engine.run_tagging)
    assert [(n, p.default) for n, p in run.parameters.items()] == [
        ("tagger", required),
        ("image_paths", required),
        ("thresholds", None),
        ("max_tags", None),
        ("batch_setting", 0),
        ("workers_setting", 0),
        ("onnx_threads_setting", 0),
        ("hooks", required),
        ("progress_cb", None),
        ("stop_checker", None),
        ("failed_paths", None),
        ("stats", None),
        ("unsupported_reason", None),
    ]
    kinds = {name: param.kind for name, param in run.parameters.items()}
    assert all(
        kind is inspect.Parameter.KEYWORD_ONLY
        for name, kind in kinds.items() if name not in ("tagger", "image_paths")
    )

    missing = dataclasses.MISSING
    assert [(f.name, f.default) for f in dataclasses.fields(tagger_engine.PipelineHooks)] == [
        ("output_path_for", missing),
        ("relative_path_for", missing),
        ("exists_fn", missing),
        ("write_fn", missing),
        ("mode", "overwrite"),
        ("ask_target_fn", None),
        ("resolve_ask_fn", None),
        ("log_fn", None),
        ("localize", None),
        ("on_accounted", None),
        ("duplicate_casefold", True),
    ]

    hints = typing.get_type_hints(provider_module.resolve_providers)
    assert "tuple[str, dict" in str(hints["return"])
