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
    "CaptionerBuildResult",
    "CaptionerConfig",
    "EngineItemContext",
    "Florence2Captioner",
    "InferenceConfig",
    "ItemStatus",
    "ModelEntry",
    "OnnxTagger",
    "PREPROCESS_VERSION",
    "PipelineHooks",
    "PipelineResult",
    "PreparedItem",
    "StreamItem",
    "TagCategory",
    "TagMeta",
    "TagPrediction",
    "TagResult",
    "TaggingResults",
    "__version__",
    "auto_batch_value",
    "auto_workers_value",
    "build_captioner",
    "build_captioner_config",
    "build_inference_config",
    "build_tagger",
    "collect_tag_results",
    "discover_labels_csv",
    "discover_models",
    "duplicate_output_indices",
    "engine_version",
    "filter_tags_by_solo_rule",
    "get_model_entry",
    "iter_tag_results",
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
    "infer_prepared_with_scores",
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

# 層A のうち Florence2Captioner のメソッド／公開属性として保証する名前。
LAYER_A_CAPTIONER_METHODS = frozenset({
    "generate",
})

LAYER_A_CAPTIONER_ATTRIBUTES = frozenset({
    "config",
})

# 層B: 配布統合API（モジュール直下）。
LAYER_B = frozenset({
    "CALIBRATION_COMPOSITIONS",
    "CALIBRATION_MATERIAL_PROVENANCES",
    "CALIBRATION_MATERIAL_SOURCES",
    "CALIBRATION_SCHEMA_VERSION",
    "CHART_ALGORITHM_VERSION",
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
    "GPU_PROVIDER_NAMES",
    "MATERIAL_MANIFEST_SCHEMA_VERSION",
    "SUPERVISION_SCHEMA_VERSION",
    "SweepCondition",
    "SweepResult",
    "SupervisionResult",
    "apply_calibration",
    "calibration_payload_problems",
    "calibration_proposal_suppressed",
    "calibration_save_problems",
    "classify_provider",
    "default_chart_specs",
    "deserialize_calibration",
    "fetch_calibration_material",
    "generate_calibration_charts",
    "last_runtime_fallback_reason",
    "load_calibration_material",
    "material_manifest_problems",
    "material_source_for_provenance",
    "make_calibration_payload",
    "make_session",
    "preload_gpu_dlls",
    "prepare_failure_reason",
    "prepare_runtime",
    "resolve_auto_calibration",
    "resolve_batch_workers_with_calibration",
    "render_calibration_chart",
    "resolve_providers",
    "run_calibration_sweep",
    "run_supervised_condition",
    "select_calibration",
    "serialize_calibration",
    "set_default_base_dir",
    "supervision_payload_problems",
    "transition_calibration_storage",
    "verify_material_files",
    "write_supervision_result",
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
        # iter_tag_results の語彙・フィールド名・stats キー（API 名ではない）。
        "TypeError", "break", "cancelled", "close", "corrupt", "index", "next",
        "onnx_threads_session", "onnx_threads_setting", "path", "result",
        "scores", "stats", "status", "stop_checker", "stream",
        "stream_cancelled", "stream_dropped", "stream_errors",
        "stream_onnx_threads_mismatch", "stream_raw_scores", "stream_yielded",
        "success",
        # 能力判定のフォールバック名と、構築時スレッド数の属性（いずれも保証外）。
        "_postprocess_scores", "onnx_threads",
        # error 文字列の理由（cancelled）と、README の説明で使う型名。
        "stopped", "bytes", "str", "stopped_at",
        # resolve_batch_workers の任意引数と batch_setting の語（引数名）。
        "max_batch", "batch_setting",
        # captioner の語彙・引数名・フィールド名（API 名ではない）。
        "ValueError", "CPUExecutionProvider", "bilinear", "captioner",
        "device", "model_dir", "text", "tokenizers",
        "base_dir", "get_string", "intra_op_num_threads", "model_files",
        "models_root", "resource_root", "tasks", "tokenizer_path",
        "ImportError", "d_model", "decoder_head_dim", "decoder_layers",
        "onnxruntime", "attention_mask", "input_ids", "inputs_embeds",
        "pixel_values", "cpu", "fstat",
    }),
    "layer_b": frozenset({
        "base_dir", "models_root", "onnxruntime",
        # 較正の語彙・フィールド名・引数名（API 名ではない）。
        "None", "True", "augmented", "batch_source", "calibration", "explicit",
        "fixed", "measured", "mixed", "ok", "original", "reason",
        "safe_fallback", "synthetic", "table", "table_failed_safe", "unknown",
        "workers_source",
        "batch", "cancelled", "error", "failed", "max_batch",
        "provider_class", "throughput", "workers",
        "env", "problems", "recovered", "rejected", "result_path", "run_id", "spawn",
    }),
    "not_guaranteed": frozenset({"__all__"}),
}

LAYER_A_SECTION_NAMES = (LAYER_A | LAYER_A_TAGGER_METHODS | LAYER_A_TAGGER_ATTRIBUTES
                         | LAYER_A_CAPTIONER_METHODS | LAYER_A_CAPTIONER_ATTRIBUTES
                         | IDENTITY_KEYS)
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


def _captioner_member_exists(name: str) -> bool:
    """Florence2Captioner のメソッド実体、または __init__ で設定する公開属性。"""
    if callable(getattr(tagger_engine.Florence2Captioner, name, None)):
        return True
    init_source = inspect.getsource(tagger_engine.Florence2Captioner.__init__)
    return re.search(rf"self\.{re.escape(name)}\b", init_source) is not None


def test_all_matches_the_declared_name_set():
    assert set(tagger_engine.__all__) == EXPECTED_ALL
    # 重複が混じると集合比較が通ってしまうため、並びの長さでも固定する。
    assert len(tagger_engine.__all__) == len(EXPECTED_ALL) == 98
    # 保証外名は __all__ に入らない（0.2.0 の整理）。
    assert sorted(UNGUARANTEED_BUT_IMPORTABLE & set(tagger_engine.__all__)) == []


def _resolve_dotted(chain: str) -> bool:
    """``tagger_engine.a.b`` を先頭から順に解決する（属性 or サブモジュール）。"""
    import importlib

    parts = chain.split(".")
    if parts[0] != "tagger_engine":
        return False
    current: typing.Any = tagger_engine
    for part in parts[1:]:
        if hasattr(current, part):
            current = getattr(current, part)
            continue
        module_name = f"{getattr(current, '__name__', 'tagger_engine')}.{part}"
        try:
            current = importlib.import_module(module_name)
        except ImportError:
            return False
    return True


def test_readme_dotted_references_resolve():
    """README の `tagger_engine.a.b`（散文・コードブロック内とも）が解決できる。"""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    chains = set()
    for line in readme.splitlines():
        if "://" in line or "git+" in line:
            continue  # URL 中の ``tagger_engine.git`` は参照ではない
        for match in re.finditer(r"tagger_engine(?:\.[A-Za-z_][A-Za-z0-9_]*)+", line):
            chains.add(match.group(0))
    assert chains, "no dotted references found"
    unresolved = sorted(chain for chain in chains if not _resolve_dotted(chain))
    assert unresolved == [], f"README references unresolvable chains: {unresolved}"


def test_layer_a_names_are_declared_and_importable():
    section = _section(_contract_sections(), _LAYER_A_PREFIX)
    tokens = _code_spans(section)
    # 逆向きも含めた完全一致: 節の語（API 名でない語を除く）は期待集合と同一。
    assert sorted(tokens - NON_API_TOKENS["layer_a"]) == sorted(LAYER_A_SECTION_NAMES), (
        "the layer A section and the declared layer A surface disagree"
    )
    missing_in_code = sorted(
        n for n in (LAYER_A | LAYER_A_TAGGER_METHODS | LAYER_A_TAGGER_ATTRIBUTES
                    | LAYER_A_CAPTIONER_METHODS | LAYER_A_CAPTIONER_ATTRIBUTES)
        if not _module_value_exists(n) and not _tagger_member_exists(n)
        and not _captioner_member_exists(n)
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
    # 件数は __all__ の実体から導く（古い数値を fixed で残さない）。
    assert found == [str(len(EXPECTED_ALL))], (
        f"the __all__ size statement is missing or wrong: {found}")


# 層A 節に必ず現れるべき語彙（StreamItem.status の値・ストリーミングの stats キー）。
# NON_API_TOKENS は「現れてよい語」なので、宣言が消えても素通りする。消失は別に検出する。
REQUIRED_LAYER_A_TOKENS = frozenset({
    "success", "corrupt", "error", "cancelled", "stopped",
    "stream", "stream_raw_scores", "stream_yielded", "stream_errors",
    "stream_cancelled", "stream_dropped", "stream_onnx_threads_mismatch",
    "onnx_threads_setting", "onnx_threads_session",
    "infer_prepared_with_scores",
    "build_captioner", "CaptionerBuildResult", "CaptionerConfig",
    "build_captioner_config", "Florence2Captioner", "generate", "config",
    "base_dir", "get_string", "intra_op_num_threads", "model_files",
    "models_root", "resource_root", "tasks", "tokenizer_path",
})


def test_layer_a_section_keeps_the_streaming_vocabulary():
    tokens = _code_spans(_section(_contract_sections(), _LAYER_A_PREFIX))
    missing = sorted(REQUIRED_LAYER_A_TOKENS - tokens)
    assert missing == [], f"the layer a section lost declared vocabulary: {missing}"


def test_layer_sections_are_disjoint():
    sections = _contract_sections()
    layer_a = _code_spans(_section(sections, _LAYER_A_PREFIX))
    layer_b = _code_spans(_section(sections, _LAYER_B_PREFIX))
    assert sorted(LAYER_A & layer_b) == [], "layer A names leaked into the layer B list"
    assert sorted(LAYER_B & layer_a) == [], "layer B names leaked into the layer A list"


def test_guaranteed_captioner_members_exist():
    problems = []
    for name in sorted(LAYER_A_CAPTIONER_METHODS):
        if not callable(getattr(tagger_engine.Florence2Captioner, name, None)):
            problems.append(f"{name} is not a callable method")
    init_source = inspect.getsource(tagger_engine.Florence2Captioner.__init__)
    for name in sorted(LAYER_A_CAPTIONER_ATTRIBUTES):
        if re.search(rf"self\.{re.escape(name)}\b", init_source) is None:
            problems.append(f"{name} is not assigned in Florence2Captioner.__init__")
    assert problems == [], problems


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
    # "ok" は reason 無しの分岐で生成される（部分文字列一致では通さない）。
    assert re.search(
        r"""kind\s*=\s*['"]unsupported['"]\s+if\s+reason\s+else\s+['"]ok['"]""", source), (
        "build_tagger no longer produces kind='ok' for a supported model"
    )
    produced.add("ok")
    assert produced == set(kinds), f"build_tagger produces unexpected kinds: {sorted(produced)}"
    fields = {field.name: field for field in dataclasses.fields(tagger_engine.BuildResult)}
    assert set(fields) == {"tagger", "entry", "reason", "model_path", "kind"}
    assert fields["kind"].default == "error"


def test_captioner_build_result_kind_vocabulary_matches_code():
    """CaptionerBuildResult の kind 語彙が README・docstring・生成箇所で一致すること。"""
    kinds = ("ok", "missing", "unknown_model", "unsupported", "error")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    docstring = tagger_engine.CaptionerBuildResult.__doc__ or ""
    source = inspect.getsource(tagger_engine.build_captioner)
    for kind in kinds:
        assert kind in readme, kind
        assert kind in docstring, kind
    produced = set(re.findall(r'kind="([a-z_]+)"', source))
    assert produced == set(kinds), f"build_captioner produces unexpected kinds: {sorted(produced)}"
    fields = {field.name: field for field in dataclasses.fields(tagger_engine.CaptionerBuildResult)}
    assert set(fields) == {"captioner", "entry", "reason", "model_dir", "kind"}
    assert fields["kind"].default == "error"


def test_runtime_preparation_state_helpers_are_private():
    for name in ("prepared_kind", "prepared_device", "prepared_ok", "prepared_safe"):
        assert not hasattr(provider_module, name), name
    for name in (
        "prepared_kind", "prepared_device", "prepared_ok", "prepared_safe",
        "_prepared_kind_state", "_prepared_device_state",
        "_prepared_ok_state", "_prepared_safe_state",
        "_capture_prepare_identity", "_restore_prepare_identity",
    ):
        assert name not in tagger_engine.__all__, name
        assert not hasattr(tagger_engine, name), name


def _japanese_contract_sections() -> tuple[str, dict[str, str]]:
    text = (ROOT / "README_ja.md").read_text(encoding="utf-8")
    start = text.index("## 公開API契約")
    end = text.find("\n## ", start + 1)
    contract = text[start:end if end != -1 else None]
    sections: dict[str, str] = {}
    current = ""
    for line in contract.splitlines()[1:]:
        if line.startswith("### "):
            current = line[4:].strip()
            sections[current] = ""
        elif current:
            sections[current] += line + "\n"
    return contract, sections


def _japanese_section(sections: dict[str, str], prefix: str) -> str:
    for name, body in sections.items():
        if name.startswith(prefix):
            return body
    raise AssertionError(f"Japanese README contract section {prefix!r} is missing")


def test_japanese_readme_contract_section_matches_english_surface():
    """JA 契約節が層ごとに英語版と同じ保証名・正本宣言を持つこと。"""
    english = (ROOT / "README.md").read_text(encoding="utf-8")
    japanese = (ROOT / "README_ja.md").read_text(encoding="utf-8")
    assert "[日本語](README_ja.md)" in english
    assert "[English](README.md)" in japanese
    english_start = english.index(_CONTRACT_HEADING)
    english_end = english.find("\n## ", english_start + 1)
    english_contract = english[english_start:english_end if english_end != -1 else None]
    assert "authoritative" in english_contract
    japanese_contract, sections = _japanese_contract_sections()
    assert "英語版 `README.md` を正本" in japanese_contract
    layer_a = _code_spans(_japanese_section(sections, "Layer A"))
    layer_b = _code_spans(_japanese_section(sections, "Layer B"))
    not_guaranteed = _code_spans(_japanese_section(sections, "保証外"))
    assert sorted(LAYER_A_SECTION_NAMES - layer_a) == []
    assert sorted(LAYER_B_SECTION_NAMES - layer_b) == []
    assert sorted(UNGUARANTEED_BUT_IMPORTABLE - not_guaranteed) == []


def test_bundled_readme_documents_lazy_onnxruntime_import():
    text = (ROOT / "tagger_engine" / "README.md").read_text(encoding="utf-8")
    assert "imports onnxruntime at import time" not in text
    assert "imports onnxruntime lazily" in text
    assert "preload_gpu_dlls" in text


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
    # tokenizers は captioner 用の optional extra のみ（本体依存に増やさない）。
    assert "tokenizers" not in project
    expected_pins = {
        'cpu = ["onnxruntime==1.23.0"]',
        'gpu = ["onnxruntime-gpu==1.23.0"]',
        'directml = ["onnxruntime-directml==1.23.0"]',
    }
    ort_lines = [line.strip() for line in text.splitlines()
                 if "onnxruntime" in line.lower() and not line.strip().startswith("#")]
    # 重複を許さない（同じピンが 2 行あっても集合比較は通るため件数で固定する）。
    assert len(ort_lines) == len(expected_pins), f"unexpected/duplicate onnxruntime lines: {ort_lines}"
    assert {line for line in ort_lines if line in expected_pins} == expected_pins
    for line in ort_lines:
        assert line in expected_pins, f"unexpected onnxruntime line: {line}"
    # ピンは [project.optional-dependencies] 節にあること（大文字・別節を弾く）。
    extras_section = text.split("[project.optional-dependencies]", 1)[1].split("\n[", 1)[0]
    for pin in expected_pins:
        assert pin in extras_section, f"{pin!r} is not in [project.optional-dependencies]"
    assert text.count('captioner = ["tokenizers==0.23.1"]') == 1
    assert text.count("tokenizers==0.23.1") == 1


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


PREPROCESS_KEYS = frozenset({
    "input_size", "layout", "channel_order", "rescale_to_unit", "pad_color_rgb",
    "alpha_background_rgb", "normalize_mean", "normalize_std", "extra_inputs",
    "output_name_hint", "output_activation", "resampling",
})


def test_identity_values_match_the_same_named_public_values(tmp_path):
    """14 キーすべての値が、同名の公開値・入力から決まる（別名キーの取り違えを防ぐ）。"""
    import hashlib

    model_path = tmp_path / "identity_model.bin"
    payload = b"identity-payload" * 7
    model_path.write_bytes(payload)
    class _IdentityTagger:
        def __init__(self):
            self.model_id = "m1"
            self.effective_provider = "CPUExecutionProvider"
            self.session_providers = ["CPUExecutionProvider"]
            self.input_batch_dim = 4
            self.unsupported_reason = "unsupported shape"
            self.tags = [tagger_engine.TagMeta(name="t0", category=0),
                         tagger_engine.TagMeta(name="t1", category=1)]
            self.inference_config = tagger_engine.InferenceConfig(input_size=8)
            self.model_path = model_path

    tagger = _IdentityTagger()
    identity = tagger_engine.tagger_identity(tagger)
    assert identity["engine_version"] == tagger_engine.engine_version()
    assert identity["ort_version"] == tagger_engine.ort_version()
    assert identity["preprocess_version"] == tagger_engine.preprocess_version()
    assert identity["model_id"] == tagger.model_id
    assert identity["effective_provider"] == tagger.effective_provider
    assert identity["providers"] == tagger.session_providers
    assert identity["input_batch_dim"] == tagger.input_batch_dim
    assert identity["unsupported_reason"] == tagger.unsupported_reason
    assert identity["tag_count"] == 2
    assert identity["input_size"] == 8
    assert set(identity["preprocess"]) == PREPROCESS_KEYS
    assert identity["preprocess"]["input_size"] == 8
    assert identity["preprocess"]["layout"] == tagger.inference_config.layout
    # providers はコピー（返り値を書き換えても tagger 側は変わらない）。
    identity["providers"].append("X")
    assert tagger.session_providers == ["CPUExecutionProvider"]
    # 指紋は同じ入力で安定し、別入力で変わる。
    again = tagger_engine.tagger_identity(_IdentityTagger())
    assert again["tags_fingerprint"] == identity["tags_fingerprint"] != ""
    assert identity["weights_fingerprint"] == identity["weights_partial_fingerprint"]
    expected = hashlib.sha256(str(len(payload)).encode() + payload).hexdigest()[:16]
    assert identity["weights_partial_fingerprint"] == expected
    tagger.tags = [tagger_engine.TagMeta(name="t0", category=0)]
    assert tagger_engine.tagger_identity(tagger)["tags_fingerprint"] != identity["tags_fingerprint"]


def test_entry_point_signatures_are_frozen():
    required = inspect.Parameter.empty
    pos_or_kw = inspect.Parameter.POSITIONAL_OR_KEYWORD
    keyword_only = inspect.Parameter.KEYWORD_ONLY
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
    # 先頭 2 引数は位置でも渡せる（位置専用化・keyword-only 化を検出する）。
    assert [(n, p.kind) for n, p in build.parameters.items()] == [
        ("model_id", pos_or_kw),
        ("models_root", pos_or_kw),
        ("device", keyword_only),
        ("onnx_threads", keyword_only),
        ("resource_root", keyword_only),
        ("fallback_model_path", keyword_only),
        ("get_string", keyword_only),
        ("base_dir", keyword_only),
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
    assert [(name, kinds[name]) for name in ("tagger", "image_paths")] == [
        ("tagger", pos_or_kw), ("image_paths", pos_or_kw)]
    assert all(kind is keyword_only
               for name, kind in kinds.items() if name not in ("tagger", "image_paths"))

    stream = inspect.signature(tagger_engine.iter_tag_results)
    assert [(n, p.default) for n, p in stream.parameters.items()] == [
        ("tagger", required),
        ("image_paths", required),
        ("thresholds", None),
        ("max_tags", None),
        ("batch_setting", 0),
        ("workers_setting", 0),
        ("onnx_threads_setting", 0),
        ("stop_checker", None),
        ("raw_scores", False),
        ("stats", None),
    ]
    stream_kinds = {name: param.kind for name, param in stream.parameters.items()}
    assert [(name, stream_kinds[name]) for name in ("tagger", "image_paths")] == [
        ("tagger", pos_or_kw), ("image_paths", pos_or_kw)]
    assert all(kind is keyword_only
               for name, kind in stream_kinds.items()
               if name not in ("tagger", "image_paths"))

    # 層A の 1 推論スコア入口のシグネチャも固定する（引数の種類も含める）。
    with_scores = inspect.signature(tagger_engine.OnnxTagger.infer_prepared_with_scores)
    assert [(n, p.kind, p.default) for n, p in with_scores.parameters.items()] == [
        ("self", pos_or_kw, required),
        ("prepared_list", pos_or_kw, required),
        ("thresholds", pos_or_kw, None),
        ("max_tags", pos_or_kw, None),
        ("stats", pos_or_kw, None),
    ]

    duplicates = inspect.signature(tagger_engine.duplicate_output_indices)
    assert [(n, p.kind, p.default) for n, p in duplicates.parameters.items()] == [
        ("image_paths", pos_or_kw, required),
        ("output_path_for", pos_or_kw, required),
        ("casefold", keyword_only, True),
    ]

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

    caption_build = inspect.signature(tagger_engine.build_captioner)
    assert [(n, p.default) for n, p in caption_build.parameters.items()] == [
        ("model_id", required),
        ("models_root", required),
        ("onnx_threads", 0),
        ("resource_root", None),
        ("get_string", None),
        ("base_dir", None),
    ]
    assert [(n, p.kind) for n, p in caption_build.parameters.items()] == [
        ("model_id", pos_or_kw),
        ("models_root", pos_or_kw),
        ("onnx_threads", keyword_only),
        ("resource_root", keyword_only),
        ("get_string", keyword_only),
        ("base_dir", keyword_only),
    ]
    cap_config = inspect.signature(tagger_engine.build_captioner_config)
    assert [(n, p.kind, p.default) for n, p in cap_config.parameters.items()] == [
        ("model_dir", pos_or_kw, required),
        ("model_config", pos_or_kw, required),
    ]
    cap_generate = inspect.signature(tagger_engine.Florence2Captioner.generate)
    assert [(n, p.kind, p.default) for n, p in cap_generate.parameters.items()] == [
        ("self", pos_or_kw, required),
        ("image", pos_or_kw, required),
        ("task_prompt", pos_or_kw, required),
        ("stop_checker", pos_or_kw, None),
    ]

    hints = typing.get_type_hints(provider_module.resolve_providers)
    assert "tuple[str, dict" in str(hints["return"])


def test_captioner_constructor_and_config_fields_are_frozen():
    """層A で宣言した Florence2Captioner コンストラクタと CaptionerConfig のフィールドを固定する。"""
    required = inspect.Parameter.empty
    pos_or_kw = inspect.Parameter.POSITIONAL_OR_KEYWORD
    keyword_only = inspect.Parameter.KEYWORD_ONLY
    init = inspect.signature(tagger_engine.Florence2Captioner.__init__)
    assert [(n, p.kind, p.default) for n, p in init.parameters.items()] == [
        ("self", pos_or_kw, required),
        ("config", pos_or_kw, required),
        ("get_string", pos_or_kw, None),
        ("intra_op_num_threads", pos_or_kw, 0),
        ("model_files", keyword_only, None),
        ("tokenizer_path", keyword_only, None),
        ("base_dir", keyword_only, None),
    ]
    fields = dataclasses.fields(tagger_engine.CaptionerConfig)
    missing = dataclasses.MISSING
    assert [(f.name, f.default) for f in fields] == [
        ("model_dir", missing),
        ("image_size", 768),
        ("normalize_mean", (0.485, 0.456, 0.406)),
        ("normalize_std", (0.229, 0.224, 0.225)),
        ("image_seq_length", 577),
        ("bos_token_id", 0),
        ("eos_token_id", 2),
        ("pad_token_id", 1),
        ("decoder_start_token_id", 2),
        ("max_new_tokens", 200),
        ("decoder_layers", 6),
        ("decoder_attention_heads", 12),
        ("decoder_head_dim", 64),
        ("tasks", missing),
        ("default_task", "MORE_DETAILED_CAPTION"),
        ("resampling", "bilinear"),
    ]
    assert fields[13].default_factory is dict
