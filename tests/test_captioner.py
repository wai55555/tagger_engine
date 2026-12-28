"""Florence-2 captioner: config validation, manifest resolution, synthetic fixture gate.

実モデルの重みはリポジトリに無く CI でも回せないため、実モデル golden のゲートは
存在しない（README の Development に明記）。ここでは極小の合成 ONNX 4 セッション
（vision_encoder / embed_tokens / encoder_model / decoder_model_merged）と極小の
WordLevel tokenizer.json を使い、build_captioner の構築・CPU セッション・
KV-cache 契約・greedy デコード・停止処理・manifest 解決を固定する。
アプリ側 caption テストのうちライブラリ責務分（設定検証・前処理の alpha/EXIF/
resampling・broken UTF-8 フォールバック）もここへ移した。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from tagger_engine import (
    CaptionerConfig,
    Florence2Captioner,
    build_captioner,
    build_captioner_config,
    build_tagger,
    discover_models,
)
from tagger_engine import core as _core

Image: Any = _core.Image
ImageOps: Any = _core.ImageOps
np: Any = _core.np

ROOT = Path(__file__).resolve().parent.parent

# 極小 tokenizer.json（WordLevel: <s>=0, <pad>=1, </s>=2, cap=3, describe=4, <unk>=5）。
# "describe" は 1 トークン（id 4）、生成 token id 3 は decode で "cap" になる。
_TOKENIZER_JSON = (
    '{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],'
    '"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,'
    '"decoder":null,"model":{"type":"WordLevel",'
    '"vocab":{"<s>":0,"<pad>":1,"</s>":2,"cap":3,"describe":4,"<unk>":5},'
    '"unk_token":"<unk>"}}'
)

# embed_tokens / encoder / vision の出力形状に合わせる極小次元。
_IMAGE_SIZE = 3
_HIDDEN = 2
_LAYERS_ROLES = ("vision_encoder", "embed_tokens", "encoder_model", "decoder_model_merged")


# --- 合成 ONNX fixture（protobuf の wire format を最小限だけ書く） -----------------


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | 0x80 if n else b)
        if not n:
            return bytes(out)


def _f_varint(field: int, n: int) -> bytes:
    return _varint((field << 3) | 0) + _varint(n)


def _f_bytes(field: int, data) -> bytes:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return _varint((field << 3) | 2) + _varint(len(data)) + data


def _tensor_proto(name: str, dims: list[int], dtype: int, raw: bytes) -> bytes:
    return (b"".join(_f_varint(1, d) for d in dims) + _f_varint(2, dtype)
            + _f_bytes(8, name) + _f_bytes(9, raw))


def _dim(n: int) -> bytes:
    return _f_varint(1, n)


def _sym(s: str) -> bytes:
    return _f_bytes(2, s)


def _tensor_type(elem: int, dims: list[bytes]) -> bytes:
    shape = b"".join(_f_bytes(1, d) for d in dims)
    return _f_bytes(1, _f_varint(1, elem) + _f_bytes(2, shape))


def _value_info(name: str, elem: int, dims: list[bytes]) -> bytes:
    return _f_bytes(1, name) + _f_bytes(2, _tensor_type(elem, dims))


def _attr_int(name: str, value: int) -> bytes:
    return _f_bytes(1, name) + _f_varint(3, value) + _f_varint(20, 2)


def _node(op: str, inputs: list[str], outputs: list[str], name: str,
          attrs: bytes = b"") -> bytes:
    b = b""
    for i in inputs:
        b += _f_bytes(1, i)
    for o in outputs:
        b += _f_bytes(2, o)
    b += _f_bytes(3, name) + _f_bytes(4, op)
    if attrs:
        b += _f_bytes(5, attrs)
    return b


def _onnx_model(nodes: list[bytes], inits: list[bytes],
                inputs: list[bytes], outputs: list[bytes]) -> bytes:
    g = (b"".join(_f_bytes(1, n) for n in nodes) + _f_bytes(2, "synthetic-captioner")
         + b"".join(_f_bytes(5, t) for t in inits)
         + b"".join(_f_bytes(11, v) for v in inputs)
         + b"".join(_f_bytes(12, v) for v in outputs))
    return (_f_varint(1, 8) + _f_bytes(2, "pytest-synthetic") + _f_bytes(7, g)
            + _f_bytes(8, _f_varint(2, 13)))


def _captioner_onnx_graphs(layers: int, never_eos: bool,
                           immediate_eos: bool = False,
                           kv_index_formatter=None,
                           kv_output_formatter=None) -> dict[str, bytes]:
    """4 セッション分の極小 ONNX を返す。

    vision_encoder / embed_tokens / encoder_model は固定の微小テンソルを返し、
    decoder_model_merged は ``use_cache_branch``（step 0 は False、以後 True）で
    logits を切り替える: step 0 は token 3（"cap"）、step 1 以降は token 2（EOS）。
    ``never_eos=True`` では常に token 3 を返し、max_new_tokens の上限で止まることを
    確かめられる。``immediate_eos=True`` では step 0 から EOS を返す。
    KV-cache は ``past_key_values.{i}.*`` を入力に取り、
    ``present.{i}.*`` を Identity で返す（decoder_layers 層分を要求）。
    """
    feat = np.array([[[0.25, -0.5]]], dtype=np.float32)
    emb = np.array([[[0.1, 0.2]]], dtype=np.float32)
    enc = np.zeros((1, 2, _HIDDEN), dtype=np.float32)
    shape = np.array([1, 1, 1], dtype=np.int64)
    base = np.zeros((1, 1, 6), dtype=np.float32)
    diff = np.zeros((1, 1, 6), dtype=np.float32)
    if immediate_eos:
        base[0, 0, 2] = 10.0
    else:
        base[0, 0, 3] = 10.0
        if not never_eos:
            diff[0, 0, 2] = 20.0
            diff[0, 0, 3] = -20.0

    vision = _onnx_model(
        [_node("Identity", ["feat_const"], ["image_features"], "id_feat")],
        [_tensor_proto("feat_const", [1, 1, _HIDDEN], 1, feat.tobytes())],
        [_value_info("pixel_values", 1,
                     [_dim(1), _dim(3), _dim(_IMAGE_SIZE), _dim(_IMAGE_SIZE)])],
        [_value_info("image_features", 1,
                     [_dim(1), _sym("image_seq"), _dim(_HIDDEN)])],
    )
    embed = _onnx_model(
        [_node("Identity", ["emb_const"], ["inputs_embeds"], "id_emb")],
        [_tensor_proto("emb_const", [1, 1, _HIDDEN], 1, emb.tobytes())],
        [_value_info("input_ids", 7, [_dim(1), _sym("prompt_seq")])],
        [_value_info("inputs_embeds", 1,
                     [_dim(1), _sym("prompt_seq"), _dim(_HIDDEN)])],
    )
    encoder = _onnx_model(
        [_node("Identity", ["enc_const"], ["last_hidden_state"], "id_enc")],
        [_tensor_proto("enc_const", [1, 2, _HIDDEN], 1, enc.tobytes())],
        [
            _value_info("inputs_embeds", 1,
                        [_dim(1), _sym("encoder_seq"), _dim(_HIDDEN)]),
            _value_info("attention_mask", 7,
                        [_dim(1), _sym("encoder_seq")]),
        ],
        [_value_info("last_hidden_state", 1,
                     [_dim(1), _sym("encoder_seq"), _dim(_HIDDEN)])],
    )

    past_dims = [_dim(1), _sym("heads"), _sym("seq"), _sym("head_dim")]
    dec_nodes = [
        _node("Cast", ["use_cache_branch"], ["branch_f"], "cast_branch",
              _attr_int("to", 1)),
        _node("Reshape", ["branch_f", "shape_const"], ["branch_r"], "reshape_branch"),
        _node("Mul", ["branch_r", "diff_const"], ["contrib"], "mul_branch"),
        _node("Add", ["contrib", "base_const"], ["logits"], "add_logits"),
    ]
    dec_inputs = [
        _value_info("encoder_attention_mask", 7,
                    [_dim(1), _sym("encoder_seq")]),
        _value_info("encoder_hidden_states", 1,
                    [_dim(1), _sym("encoder_seq"), _dim(_HIDDEN)]),
        _value_info("inputs_embeds", 1, [_dim(1), _dim(1), _dim(_HIDDEN)]),
        _value_info("use_cache_branch", 9, [_dim(1)]),
    ]
    dec_outputs = [_value_info("logits", 1, [_dim(1), _dim(1), _dim(6)])]
    for i in range(layers):
        input_label = str(i) if kv_index_formatter is None else kv_index_formatter(i)
        output_label = (
            input_label if kv_output_formatter is None else kv_output_formatter(i))
        for suffix in ("decoder.key", "decoder.value", "encoder.key", "encoder.value"):
            past_name = f"past_key_values.{input_label}.{suffix}"
            present_name = f"present.{output_label}.{suffix}"
            dec_inputs.append(_value_info(past_name, 1, past_dims))
            dec_nodes.append(_node("Identity", [past_name], [present_name],
                                   f"id_{i}_{suffix.replace('.', '_')}"))
            dec_outputs.append(_value_info(present_name, 1, past_dims))
    decoder = _onnx_model(
        dec_nodes,
        [
            _tensor_proto("shape_const", [3], 7, shape.tobytes()),
            _tensor_proto("base_const", [1, 1, 6], 1, base.tobytes()),
            _tensor_proto("diff_const", [1, 1, 6], 1, diff.tobytes()),
        ],
        dec_inputs,
        dec_outputs,
    )
    return dict(zip(_LAYERS_ROLES, (vision, embed, encoder, decoder)))


def _write_captioner_fixture(
    root: Path,
    model_id: str,
    *,
    layers: int = 1,
    never_eos: bool = False,
    immediate_eos: bool = False,
    custom_files: bool = False,
    omit: str | None = None,
    unsafe_role_name: str | None = None,
    config_extra: dict | None = None,
    preprocessor_resampling=None,
    kv_index_formatter=None,
    kv_output_formatter=None,
) -> Path:
    d = root / model_id
    d.mkdir(parents=True, exist_ok=True)
    graphs = _captioner_onnx_graphs(
        layers, never_eos, immediate_eos,
        kv_index_formatter=kv_index_formatter,
        kv_output_formatter=kv_output_formatter)
    files: dict[str, str] = {}
    if unsafe_role_name is not None:
        files[unsafe_role_name] = "https://example.invalid/unsafe.onnx"
    for role in _LAYERS_ROLES:
        name = (f"onnx/{role}_variant.onnx" if custom_files
                else f"onnx/{role}_quantized.onnx")
        files[name] = f"https://example.invalid/{Path(name).name}"
        if omit != role:
            target = d / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(graphs[role])
    tokenizer_rel = "tok/tokenizer.json" if custom_files else "tokenizer.json"
    files[tokenizer_rel] = "https://example.invalid/tokenizer.json"
    if omit != "tokenizer":
        target = d / tokenizer_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_TOKENIZER_JSON, encoding="utf-8")
    if preprocessor_resampling is not None:
        (d / "preprocessor_config.json").write_text(
            json.dumps({"resample": preprocessor_resampling}), encoding="utf-8")
    captioner_cfg: dict = {
        "image_size": _IMAGE_SIZE,
        "decoder_layers": layers,
        "decoder_attention_heads": 1,
        "decoder_head_dim": _HIDDEN,
        "max_new_tokens": 4,
        "eos_token_id": 2,
        "decoder_start_token_id": 2,
        "tasks": {"CAPTION": "describe", "OTHER": "describe"},
        "default_task": "CAPTION",
    }
    if config_extra:
        captioner_cfg.update(config_extra)
    cfg = {
        "model_id": model_id,
        "model_name": f"fixture {model_id}",
        "model_type": "captioner",
        "network": {"files": files},
        "captioner": captioner_cfg,
    }
    (d / "model_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return d


def _rewrite_manifest_files(fixture_dir: Path, files: dict[str, str]) -> None:
    cfg = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg["network"]["files"] = files
    (fixture_dir / "model_config.json").write_text(json.dumps(cfg), encoding="utf-8")


def _manifest_files(fixture_dir: Path) -> dict[str, str]:
    cfg = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    return dict(cfg["network"]["files"])


def _fake_runtime_env(tmp_path: Path, monkeypatch) -> Path:
    from tagger_engine import providers as prov

    capi = tmp_path / "site" / "onnxruntime" / "capi"
    capi.mkdir(parents=True)
    (capi / "onnxruntime.dll").write_bytes(b"orig-core")
    (capi / "onnxruntime_pybind11_state.pyd").write_bytes(b"orig-pyd")
    (capi / "onnxruntime_providers_shared.dll").write_bytes(b"orig-shared")
    monkeypatch.setattr(prov, "capi_dir", lambda *args, **kwargs: capi)
    monkeypatch.setattr(prov, "_ort_loaded", lambda: False)
    monkeypatch.setattr(prov, "_installed_ort_version", lambda *args, **kwargs: "1.23.0")
    monkeypatch.setattr(prov, "_directml_core_prepared", False)
    monkeypatch.setattr(prov, "_prepared_device", None)
    monkeypatch.setattr(prov, "_prepared_kind", None)
    monkeypatch.setattr(prov, "_prepared_ok", False)
    monkeypatch.setattr(prov, "_prepared_safe", False)
    monkeypatch.setattr(prov, "_prepare_failure_reason", None)
    return capi


def _write_tagger_fixture(root: Path, model_id: str) -> Path:
    d = root / model_id
    d.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_id": model_id,
        "model_name": f"fixture {model_id}",
        "model_type": "tagger",
        "network": {"files": {}},
    }
    (d / "model_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return d


# --- 設定検証（アプリ側 caption tests から移行） ------------------------------------


def test_captioner_config_defaults_and_overrides(tmp_path):
    model_dir = tmp_path / "captioner"
    model_dir.mkdir()
    cfg = build_captioner_config(model_dir, {})
    assert cfg.model_dir == model_dir
    assert cfg.image_size == 768
    assert cfg.normalize_mean == (0.485, 0.456, 0.406)
    assert cfg.normalize_std == (0.229, 0.224, 0.225)
    assert cfg.image_seq_length == 577
    assert cfg.bos_token_id == 0
    assert cfg.eos_token_id == 2
    assert cfg.pad_token_id == 1
    assert cfg.decoder_start_token_id == 2
    assert cfg.max_new_tokens == 200
    assert cfg.decoder_layers == 6
    assert cfg.decoder_attention_heads == 12
    assert cfg.decoder_head_dim == 64
    assert cfg.tasks == {}
    assert cfg.default_task == "MORE_DETAILED_CAPTION"
    assert cfg.resampling == "bilinear"

    (model_dir / "preprocessor_config.json").write_text(
        json.dumps({"resample": 3}), encoding="utf-8")
    built = build_captioner_config(model_dir, {
        "captioner": {
            "image_size": 512,
            "normalize_mean": [0.5, 0.25, 0.125],
            "normalize_std": [0.5, 0.5, 0.5],
            "image_seq_length": 100,
            "bos_token_id": 7,
            "eos_token_id": 8,
            "pad_token_id": 9,
            "decoder_start_token_id": 10,
            "max_new_tokens": 321,
            "decoder_layers": 8,
            "decoder_attention_heads": 16,
            "d_model": 1024,
            "tasks": {"CAPTION": "ask"},
            "default_task": "CAPTION",
        },
    })
    assert built.image_size == 512
    assert built.normalize_mean == (0.5, 0.25, 0.125)
    assert built.normalize_std == (0.5, 0.5, 0.5)
    assert built.image_seq_length == 100
    assert built.bos_token_id == 7
    assert built.eos_token_id == 8
    assert built.pad_token_id == 9
    assert built.decoder_start_token_id == 10
    assert built.max_new_tokens == 321
    assert built.decoder_layers == 8
    assert built.decoder_attention_heads == 16
    assert built.decoder_head_dim == 64  # d_model / heads
    assert built.tasks == {"CAPTION": "ask"}
    assert built.default_task == "CAPTION"
    assert built.resampling == "bicubic"

    explicit_head = build_captioner_config(model_dir, {
        "captioner": {
            "decoder_layers": 8,
            "decoder_attention_heads": 4,
            "d_model": 128,
            "decoder_head_dim": 32,
        },
    })
    assert explicit_head.decoder_head_dim == 32
    explicit_only = build_captioner_config(model_dir, {
        "captioner": {"decoder_head_dim": 32},
    })
    assert explicit_only.decoder_head_dim == 32


def test_captioner_config_validation_errors(tmp_path):
    cases = [
        ({"decoder_layers": 0}, "decoder_layers and decoder_attention_heads must be positive"),
        ({"decoder_attention_heads": 0}, "must be positive"),
        ({"decoder_attention_heads": 2, "d_model": 0}, "d_model must be positive"),
        ({"decoder_attention_heads": 2, "d_model": 3}, "divisible by decoder_attention_heads"),
        ({"decoder_attention_heads": 2, "d_model": 0, "decoder_head_dim": 8},
         "d_model must be positive"),
        ({"decoder_attention_heads": 2, "d_model": 3, "decoder_head_dim": 8},
         "divisible by decoder_attention_heads"),
        ({"decoder_attention_heads": 2, "d_model": 6.5, "decoder_head_dim": 8},
         "d_model must be an integer"),
        ({"decoder_attention_heads": 12, "d_model": 768, "decoder_head_dim": 8},
         "decoder_head_dim must equal d_model // decoder_attention_heads"),
        ({"d_model": None}, "d_model must be an integer"),
        ({"decoder_head_dim": None}, "decoder_head_dim must be an integer"),
        ({"decoder_head_dim": 0}, "decoder_head_dim must be positive"),
        ({"decoder_head_dim": -4}, "decoder_head_dim must be positive"),
        # bool・float の無言切り捨てを拒否する。
        ({"decoder_layers": True}, "decoder_layers must be an integer"),
        ({"decoder_layers": 6.9}, "decoder_layers must be an integer"),
        ({"decoder_attention_heads": True}, "decoder_attention_heads must be an integer"),
        ({"decoder_attention_heads": 2.5}, "decoder_attention_heads must be an integer"),
        ({"decoder_attention_heads": 2, "d_model": True}, "d_model must be an integer"),
        ({"decoder_attention_heads": 2, "d_model": 6.5}, "d_model must be an integer"),
        ({"decoder_head_dim": True}, "decoder_head_dim must be an integer"),
        ({"decoder_head_dim": 6.9}, "decoder_head_dim must be an integer"),
        # 実際に推論で消費されるフィールドの検証。
        ({"image_size": 0}, "image_size must be positive"),
        ({"image_size": -1}, "image_size must be positive"),
        ({"image_size": 10**9}, "image_size must be at most 2048"),
        ({"max_new_tokens": 10**18}, "max_new_tokens must be at most 4096"),
        ({"decoder_layers": 10**12}, "decoder_layers must be at most 1000000"),
        ({"decoder_attention_heads": 10**12},
         "decoder_attention_heads must be at most 4096"),
        ({"decoder_head_dim": 10**12}, "decoder_head_dim must be at most 4096"),
        ({"decoder_layer": 6}, "unknown captioner config keys: decoder_layer"),
        ({"image_szie": 512}, "unknown captioner config keys: image_szie"),
        ({"image_size": True}, "image_size must be an integer"),
        ({"image_size": 4.0}, "image_size must be an integer"),
        ({"max_new_tokens": 0}, "max_new_tokens must be positive"),
        ({"max_new_tokens": -2}, "max_new_tokens must be positive"),
        ({"max_new_tokens": True}, "max_new_tokens must be an integer"),
        ({"max_new_tokens": 2.5}, "max_new_tokens must be an integer"),
        ({"normalize_mean": [0.5, 0.5]}, "normalize_mean must be a list of three finite numbers"),
        ({"normalize_mean": [0.5, 0.5, 0.5, 0.5]}, "normalize_mean"),
        ({"normalize_mean": [0.5, float("nan"), 0.5]}, "normalize_mean"),
        ({"normalize_mean": [0.5, True, 0.5]}, "normalize_mean"),
        ({"normalize_mean": "abc"}, "normalize_mean"),
        ({"normalize_std": [0.5, 0.0, 0.5]}, "normalize_std values must be non-zero"),
        ({"normalize_std": [0.5, float("inf"), 0.5]}, "normalize_std"),
        ({"normalize_std": [0.5, False, 0.5]}, "normalize_std"),
        ({"normalize_mean": [0.5, 1e39, 0.5]}, "normalize_mean must remain finite in float32"),
        ({"normalize_std": [0.5, 1e-50, 0.5]}, "normalize_std values must be non-zero"),
        ({"normalize_std": [0.5, 1e39, 0.5]}, "normalize_std must remain finite in float32"),
        ({"normalize_std": [1e-45, 1.0, 1.0]},
         "normalize_mean/normalize_std would produce non-finite float32 output"),
        ({"normalize_mean": [3e38, 0.0, 0.0], "normalize_std": [1e-30, 1.0, 1.0]},
         "normalize_mean/normalize_std would produce non-finite float32 output"),
        ({"decoder_attention_heads": 4096, "decoder_head_dim": 4096},
         "decoder_attention_heads * decoder_head_dim must be at most 16384"),
        ({"decoder_layers": 100000, "decoder_attention_heads": 12, "decoder_head_dim": 64},
         "decoder_layers * decoder_attention_heads * decoder_head_dim must be at most 4194304"),
        ({"tasks": ["CAPTION"]}, "tasks must be an object mapping task names to prompt strings"),
        ({"tasks": {"CAPTION": 1}}, "tasks must be an object"),
        ({"tasks": "CAPTION"}, "tasks must be an object"),
        ({"tasks": None}, "tasks must be an object"),
        ({"tasks": {"CAPTION": ""}}, "tasks prompts must be non-empty strings"),
        ({"tasks": {"CAPTION": "   "}}, "tasks prompts must be non-empty strings"),
        ({"eos_token_id": -1}, "eos_token_id must be non-negative"),
        ({"eos_token_id": True}, "eos_token_id must be an integer"),
        ({"eos_token_id": 2.0}, "eos_token_id must be an integer"),
        ({"eos_token_id": 1 << 63}, "eos_token_id must fit in a signed 64-bit integer"),
        ({"decoder_start_token_id": -1}, "decoder_start_token_id must be non-negative"),
        ({"decoder_start_token_id": 1.5}, "decoder_start_token_id must be an integer"),
        ({"decoder_start_token_id": 1 << 63},
         "decoder_start_token_id must fit in a signed 64-bit integer"),
        ({"default_task": 1}, "default_task must be a string"),
    ]
    for cap, snippet in cases:
        try:
            build_captioner_config(tmp_path, {"captioner": cap})
        except ValueError as e:
            assert snippet in str(e), (cap, str(e))
        else:
            raise AssertionError(f"expected ValueError for {cap}")

    for bad_section in ([], "captioner", None, 1):
        try:
            build_captioner_config(tmp_path, {"captioner": bad_section})
        except ValueError as e:
            assert "captioner section must be an object" in str(e), (bad_section, str(e))
        else:
            raise AssertionError(f"expected ValueError for captioner section {bad_section!r}")


def test_captioner_preprocessor_resampling_cases(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    assert build_captioner_config(model_dir, {}).resampling == "bilinear"

    (model_dir / "preprocessor_config.json").write_bytes(b'{"resample": "\xff\xfe"}')
    assert build_captioner_config(model_dir, {}).resampling == "bilinear"

    (model_dir / "preprocessor_config.json").write_text("{not json", encoding="utf-8")
    assert build_captioner_config(model_dir, {}).resampling == "bilinear"

    cases = [
        (2, "bilinear"),
        (3, "bicubic"),
        (0, "nearest"),
        (1, "lanczos"),
        (4, "box"),
        (5, "hamming"),
        ("BICUBIC", "bicubic"),
        ("PILImageResampling.LANCZOS", "lanczos"),
        (" Box ", "box"),
        (99, "bilinear"),
        ("nearest-neighbour", "bilinear"),
        (True, "bilinear"),
        (None, "bilinear"),
        ({"resample": 3}, "bilinear"),
    ]
    for value, expected in cases:
        (model_dir / "preprocessor_config.json").write_text(
            json.dumps({"resample": value}), encoding="utf-8")
        got = build_captioner_config(model_dir, {}).resampling
        assert got == expected, (value, got, expected)


def test_captioner_max_new_tokens_comes_from_manifest_not_generation_config(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "generation_config.json").write_text(
        json.dumps({"max_new_tokens": 999}), encoding="utf-8")
    assert build_captioner_config(model_dir, {}).max_new_tokens == 200
    assert build_captioner_config(
        model_dir, {"captioner": {"max_new_tokens": 321}}).max_new_tokens == 321


# --- 前処理（アプリ側 caption tests から移行） --------------------------------------


def test_captioner_preprocess_flattens_alpha_and_applies_exif(tmp_path):
    captioner = object.__new__(Florence2Captioner)
    captioner.config = CaptionerConfig(model_dir=tmp_path, image_size=8)

    transparent = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    arr = captioner._preprocess_image(transparent)
    # 白へ平坦化 → normalize_mean/std で (1 - 0.485) / 0.229。
    expected = (255 / 255 - 0.485) / 0.229
    assert arr.shape == (1, 3, 8, 8)
    assert abs(float(arr[0, 0, 0, 0]) - expected) < 1e-5

    oriented_path = tmp_path / "oriented.png"
    oriented = Image.new("RGB", (4, 2), (255, 0, 0))
    for x in range(2, 4):
        for y in range(2):
            oriented.putpixel((x, y), (0, 0, 255))
    exif = Image.Exif()
    exif[0x0112] = 6
    oriented.save(oriented_path, exif=exif)
    with Image.open(oriented_path) as opened:
        loaded = opened.copy()
    got = captioner._preprocess_image(loaded)
    expected_arr = captioner._preprocess_image(ImageOps.exif_transpose(loaded))
    assert np.allclose(got, expected_arr)
    no_exif = loaded.copy()
    no_exif.info.pop("exif", None)
    assert not np.allclose(got, captioner._preprocess_image(no_exif))


def test_captioner_preprocess_uses_configured_resampling(tmp_path):
    image = Image.new("RGB", (5, 3))
    for x in range(5):
        for y in range(3):
            image.putpixel((x, y), (x * 50, y * 80, x + y))
    nearest = object.__new__(Florence2Captioner)
    nearest.config = CaptionerConfig(
        model_dir=tmp_path, image_size=8, resampling="nearest")
    bicubic = object.__new__(Florence2Captioner)
    bicubic.config = CaptionerConfig(
        model_dir=tmp_path, image_size=8, resampling="bicubic")
    nearest_arr = nearest._preprocess_image(image)
    bicubic_arr = bicubic._preprocess_image(image)
    assert nearest_arr.shape == (1, 3, 8, 8)
    assert not np.allclose(nearest_arr, bicubic_arr)


# --- 合成 fixture ゲート（構築・実行経路） ------------------------------------------


def test_build_captioner_synthetic_fixture_gate(tmp_path):
    fixture_dir = _write_captioner_fixture(tmp_path / "models", "fixture-captioner", layers=2)
    root = tmp_path / "models"
    entries = [e for e in discover_models([root], root / "pixai-tagger-v0.9")]
    assert [e.model_id for e in entries if e.model_id == "fixture-captioner"] == [
        "fixture-captioner"]
    assert [e.model_type for e in entries if e.model_id == "fixture-captioner"] == [
        "captioner"]

    res = build_captioner("fixture-captioner", root)
    assert res.kind == "ok", res.reason
    assert res.reason is None
    assert res.entry is not None and res.entry.model_id == "fixture-captioner"
    assert res.model_dir == fixture_dir
    captioner = res.captioner
    assert captioner is not None
    assert isinstance(captioner, Florence2Captioner)
    assert captioner.config.decoder_layers == 2
    assert captioner.config.tasks["CAPTION"] == "describe"
    # provider は CPU 固定（4 セッションすべて CPUExecutionProvider）。
    for session in (captioner.vision_encoder, captioner.embed_tokens,
                    captioner.encoder_model, captioner.decoder_model_merged):
        assert session.get_providers() == ["CPUExecutionProvider"]

    image = Image.new("RGB", (8, 8), (10, 20, 30))
    assert captioner.generate(image, "describe") == ("cap", False)

    # stop_checker は 1 トークンごとに poll される。即時停止は ("", True)。
    assert captioner.generate(image, "describe", lambda: True) == ("", True)
    # 1 トークン生成後の停止は断片 ("cap", True) を返す。
    flags = iter([False, True])
    assert captioner.generate(image, "describe", lambda: flags.__next__()) == ("cap", True)

    # 直接構築（manifest 解決を介さない既定レイアウト）も同じく動く。
    manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    direct = Florence2Captioner(build_captioner_config(fixture_dir, manifest))
    assert direct.generate(image, "describe") == ("cap", False)


def test_captioner_greedy_decode_respects_max_new_tokens(tmp_path):
    root = tmp_path / "models"
    _write_captioner_fixture(
        root, "fixture-loop", never_eos=True, config_extra={"max_new_tokens": 2})
    res = build_captioner("fixture-loop", root)
    assert res.kind == "ok", res.reason
    captioner = res.captioner
    assert captioner is not None
    image = Image.new("RGB", (8, 8))
    assert captioner.generate(image, "describe") == ("cap cap", False)


def test_build_captioner_resolves_manifest_file_names(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(
        root, "fixture-custom", custom_files=True, layers=1,
        preprocessor_resampling=3)
    assert (fixture_dir / "onnx" / "vision_encoder_variant.onnx").is_file()
    assert (fixture_dir / "tok" / "tokenizer.json").is_file()
    res = build_captioner("fixture-custom", root)
    assert res.kind == "ok", res.reason
    captioner = res.captioner
    assert captioner is not None
    assert captioner.config.resampling == "bicubic"
    image = Image.new("RGB", (8, 8))
    assert captioner.generate(image, "describe") == ("cap", False)


# --- build_captioner の kind 分岐と既存 tagger 経路の不変確認 -----------------------


def test_build_captioner_unknown_non_captioner_and_invalid_config(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    unknown = build_captioner("missing-id", root)
    assert unknown.kind == "unknown_model"
    assert unknown.captioner is None and unknown.entry is None
    assert unknown.model_dir is None
    assert "unknown model_id: missing-id" in (unknown.reason or "")

    _write_tagger_fixture(root, "fixture-tagger")
    tagger_as_captioner = build_captioner("fixture-tagger", root)
    assert tagger_as_captioner.kind == "unsupported"
    assert tagger_as_captioner.captioner is None
    assert tagger_as_captioner.entry is not None
    assert tagger_as_captioner.entry.model_id == "fixture-tagger"
    assert tagger_as_captioner.model_dir is None
    assert "model_type=tagger is not a captioner" in (tagger_as_captioner.reason or "")

    fixture_dir = _write_captioner_fixture(root, "fixture-bad-cfg")
    (fixture_dir / "model_config.json").write_text(json.dumps({
        "model_id": "fixture-bad-cfg",
        "model_name": "bad config",
        "model_type": "captioner",
        "network": {"files": {}},
        "captioner": {"decoder_layers": 0},
    }), encoding="utf-8")
    invalid = build_captioner("fixture-bad-cfg", root)
    assert invalid.kind == "unsupported"
    assert invalid.captioner is None
    assert invalid.entry is not None and invalid.model_dir == fixture_dir
    assert "must be positive" in (invalid.reason or "")

    # 既存 tagger 経路の不変: build_tagger は captioner を従来どおり非 tagger として拒否。
    captioner_as_tagger = build_tagger("fixture-bad-cfg", root)
    assert captioner_as_tagger.kind == "unsupported"
    assert captioner_as_tagger.tagger is None
    assert captioner_as_tagger.entry is not None
    assert captioner_as_tagger.entry.model_id == "fixture-bad-cfg"
    assert captioner_as_tagger.model_path is None
    assert "model_type=captioner is not a tagger" in (captioner_as_tagger.reason or "")


def test_build_captioner_missing_files_and_unsafe_manifest_name(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-missing-onnx", omit="decoder_model_merged")
    missing = build_captioner("fixture-missing-onnx", root)
    assert missing.kind == "missing"
    assert missing.captioner is None
    assert missing.entry is not None and missing.model_dir == fixture_dir
    assert "decoder_model_merged" in (missing.reason or "")
    assert "not found" in (missing.reason or "")

    fixture_dir = _write_captioner_fixture(root, "fixture-missing-tok", omit="tokenizer")
    missing_tok = build_captioner("fixture-missing-tok", root)
    assert missing_tok.kind == "missing"
    assert missing_tok.captioner is None
    assert missing_tok.entry is not None and missing_tok.model_dir == fixture_dir
    assert "tokenizer.json" in (missing_tok.reason or "")

    _write_captioner_fixture(
        root, "fixture-unsafe", unsafe_role_name="../vision_encoder_escape.onnx")
    unsafe = build_captioner("fixture-unsafe", root)
    assert unsafe.kind == "error"
    assert unsafe.captioner is None
    assert unsafe.entry is not None and unsafe.model_dir == root / "fixture-unsafe"
    assert "unsafe captioner file name" in (unsafe.reason or "")

    fixture_dir = _write_captioner_fixture(root, "fixture-unsafe-tok")
    files = {"../tokenizer.json": "https://example.invalid/tokenizer.json"}
    files.update(_manifest_files(fixture_dir))
    _rewrite_manifest_files(fixture_dir, files)
    unsafe_tok = build_captioner("fixture-unsafe-tok", root)
    assert unsafe_tok.kind == "error"
    assert unsafe_tok.captioner is None
    assert unsafe_tok.entry is not None and unsafe_tok.model_dir == fixture_dir
    assert "unsafe captioner file name" in (unsafe_tok.reason or "")


def test_build_captioner_missing_tokenizers_dependency_is_reported(tmp_path):
    from tagger_engine import captioner as captioner_module

    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-no-tok-lib")
    original = captioner_module._load_tokenizer_class
    captioner_module._load_tokenizer_class = lambda: None
    try:
        res = build_captioner("fixture-no-tok-lib", root)
        localized = build_captioner(
            "fixture-no-tok-lib", root,
            get_string=lambda section, key, **kwargs: f"LOCALIZED:{section}:{key}",
        )
    finally:
        captioner_module._load_tokenizer_class = original
    assert res.kind == "error"
    assert res.captioner is None and res.entry is not None
    assert res.model_dir == fixture_dir
    reason = res.reason or ""
    assert "ImportError" in reason
    assert "Required_Libraries_NotFound" in reason
    assert "tokenizers" in reason
    assert "tagger_engine[captioner]" in reason
    assert localized.kind == "error"
    assert localized.model_dir == fixture_dir
    assert "LOCALIZED:CaptionCore:Required_Libraries_NotFound" in (localized.reason or "")
    assert "tokenizers" in (localized.reason or "")


def test_captioner_missing_tokenizers_does_not_load_ort_or_prepare(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module

    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-no-ort-load")
    monkeypatch.setattr(captioner_module, "_load_tokenizer_class", lambda: None)
    monkeypatch.setattr(captioner_module, "_ort_loaded", lambda: False)
    calls: list[tuple] = []

    def _explode():
        raise AssertionError("onnxruntime must not be loaded when tokenizers is missing")

    monkeypatch.setattr(captioner_module, "_load_ort", _explode)
    monkeypatch.setattr(
        captioner_module, "prepare_runtime",
        lambda *args, **kwargs: calls.append((args, kwargs)) or True,
    )
    res = build_captioner("fixture-no-ort-load", root)
    assert res.kind == "error"
    assert res.entry is not None and res.model_dir == root / "fixture-no-ort-load"
    assert "tokenizers" in (res.reason or "")
    assert calls == []


def test_build_captioner_rejects_invalid_captioner_settings(tmp_path):
    root = tmp_path / "models"
    invalid_cases = [
        ({"max_new_tokens": 0}, "max_new_tokens must be positive"),
        ({"image_size": 0}, "image_size must be positive"),
        ({"normalize_std": [0.5, 0.0, 0.5]}, "normalize_std"),
        ({"normalize_mean": [0.5, 1e39, 0.5]}, "float32"),
        ({"normalize_std": [0.5, 1e-50, 0.5]}, "normalize_std"),
        ({"tasks": ["CAPTION"]}, "tasks must be an object"),
        ({"tasks": None}, "tasks must be an object"),
        ({"tasks": {"CAPTION": ""}}, "non-empty"),
        ({"decoder_layers": True}, "decoder_layers must be an integer"),
        ({"d_model": None}, "d_model must be an integer"),
        ({"decoder_head_dim": None}, "decoder_head_dim must be an integer"),
        ({"decoder_attention_heads": 12, "d_model": 768, "decoder_head_dim": 8},
         "decoder_head_dim must equal"),
        ({"eos_token_id": 1 << 63}, "64-bit"),
        ({"image_size": 10**9}, "at most 2048"),
        ({"max_new_tokens": 10**18}, "at most 4096"),
        ({"decoder_attention_heads": 10**12}, "at most 4096"),
        ({"decoder_head_dim": 10**12}, "at most 4096"),
        ({"decoder_layer": 6}, "unknown captioner config keys: decoder_layer"),
        ({"normalize_std": [1e-45, 1.0, 1.0]}, "non-finite float32 output"),
        ({"decoder_attention_heads": 4096, "decoder_head_dim": 4096},
         "decoder_attention_heads * decoder_head_dim must be at most 16384"),
    ]
    for index, (config_extra, snippet) in enumerate(invalid_cases):
        model_id = f"fixture-bad-setting-{index}"
        fixture_dir = _write_captioner_fixture(root, model_id, config_extra=config_extra)
        res = build_captioner(model_id, root)
        assert res.kind == "unsupported", (model_id, res.kind, res.reason)
        assert res.captioner is None
        assert res.entry is not None and res.model_dir == fixture_dir
        assert snippet in (res.reason or ""), (model_id, res.reason)


def test_build_captioner_rejects_non_object_captioner_section(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-bad-section", layers=1)
    cfg = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg["captioner"] = []
    (fixture_dir / "model_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    res = build_captioner("fixture-bad-section", root)
    assert res.kind == "unsupported"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    assert "captioner section must be an object" in (res.reason or "")


def test_build_captioner_ignores_non_onnx_auxiliary_manifest_entries(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-aux", layers=1)
    files = _manifest_files(fixture_dir)
    decoys = {
        "onnx/vision_encoder_quantized.onnx.data": "https://example.invalid/vision.data",
        "onnx/vision_encoder_config.json": "https://example.invalid/vision.json",
        "onnx/embed_tokens_config.json": "https://example.invalid/embed.json",
        "onnx/encoder_model_quantized.onnx.data": "https://example.invalid/enc.data",
        "onnx/decoder_model_merged_config.json": "https://example.invalid/dec.json",
    }
    decoys.update(files)
    _rewrite_manifest_files(fixture_dir, decoys)
    res = build_captioner("fixture-aux", root)
    assert res.kind == "ok", res.reason
    captioner = res.captioner
    assert captioner is not None
    image = Image.new("RGB", (8, 8))
    assert captioner.generate(image, "describe") == ("cap", False)


def test_build_captioner_prefers_default_name_among_duplicate_role_candidates(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-duplicate", layers=1)
    default_file = fixture_dir / "onnx" / "vision_encoder_quantized.onnx"
    variant = fixture_dir / "onnx" / "vision_encoder.onnx"
    variant.write_bytes(default_file.read_bytes())
    files = {"onnx/vision_encoder.onnx": "https://example.invalid/vision.onnx"}
    files.update(_manifest_files(fixture_dir))
    _rewrite_manifest_files(fixture_dir, files)
    res = build_captioner("fixture-duplicate", root)
    assert res.kind == "ok", res.reason
    captioner = res.captioner
    assert captioner is not None
    image = Image.new("RGB", (8, 8))
    assert captioner.generate(image, "describe") == ("cap", False)
    from tagger_engine.captioner import _resolve_captioner_files
    from tagger_engine.registry import get_model_entry

    entry = get_model_entry("fixture-duplicate", [root], root / "pixai-tagger-v0.9")
    assert entry is not None
    paths, tokenizer_path = _resolve_captioner_files(entry)
    assert paths["vision_encoder"] == default_file
    assert tokenizer_path == fixture_dir / "tokenizer.json"


def test_build_captioner_ambiguous_role_candidates_are_an_error(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-ambiguous", layers=1)
    default_file = fixture_dir / "onnx" / "vision_encoder_quantized.onnx"
    first = fixture_dir / "onnx" / "vision_encoder_fp32.onnx"
    second = fixture_dir / "onnx" / "vision_encoder_fp16.onnx"
    first.write_bytes(default_file.read_bytes())
    second.write_bytes(default_file.read_bytes())
    files = _manifest_files(fixture_dir)
    files.pop("onnx/vision_encoder_quantized.onnx")
    files = {
        "onnx/vision_encoder_fp32.onnx": "https://example.invalid/fp32.onnx",
        "onnx/vision_encoder_fp16.onnx": "https://example.invalid/fp16.onnx",
        **files,
    }
    _rewrite_manifest_files(fixture_dir, files)
    res = build_captioner("fixture-ambiguous", root)
    assert res.kind == "error"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    assert "ambiguous captioner file name for vision_encoder" in (res.reason or "")


def test_build_captioner_excludes_multi_role_basenames(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-multi-role", layers=1)
    onnx_dir = fixture_dir / "onnx"
    encoder_src = onnx_dir / "encoder_model_quantized.onnx"
    decoder_src = onnx_dir / "decoder_model_merged_quantized.onnx"
    encoder_custom = onnx_dir / "encoder_model_custom.onnx"
    decoder_custom = onnx_dir / "decoder_model_merged_custom.onnx"
    integrated = onnx_dir / "encoder_model_decoder_model_merged.onnx"
    encoder_custom.write_bytes(encoder_src.read_bytes())
    decoder_custom.write_bytes(decoder_src.read_bytes())
    integrated.write_bytes(decoder_src.read_bytes())
    files = _manifest_files(fixture_dir)
    files.pop("onnx/encoder_model_quantized.onnx")
    files.pop("onnx/decoder_model_merged_quantized.onnx")
    files = {
        "onnx/encoder_model_decoder_model_merged.onnx": "https://example.invalid/integrated.onnx",
        "onnx/encoder_model_custom.onnx": "https://example.invalid/encoder.onnx",
        "onnx/decoder_model_merged_custom.onnx": "https://example.invalid/decoder.onnx",
        **files,
    }
    _rewrite_manifest_files(fixture_dir, files)
    res = build_captioner("fixture-multi-role", root)
    assert res.kind == "ok", res.reason
    captioner = res.captioner
    assert captioner is not None
    image = Image.new("RGB", (8, 8))
    assert captioner.generate(image, "describe") == ("cap", False)
    from tagger_engine.captioner import _resolve_captioner_files
    from tagger_engine.registry import get_model_entry

    entry = get_model_entry("fixture-multi-role", [root], root / "pixai-tagger-v0.9")
    assert entry is not None
    paths, _ = _resolve_captioner_files(entry)
    assert paths["encoder_model"] == encoder_custom
    assert paths["decoder_model_merged"] == decoder_custom
    assert len(set(paths.values())) == 4
    assert integrated not in paths.values()


def test_build_captioner_multi_role_only_file_never_fills_two_roles(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-integrated-only", layers=1)
    onnx_dir = fixture_dir / "onnx"
    integrated = onnx_dir / "encoder_model_decoder_model_merged.onnx"
    integrated.write_bytes((onnx_dir / "decoder_model_merged_quantized.onnx").read_bytes())
    files = {"onnx/encoder_model_decoder_model_merged.onnx": "https://example.invalid/integrated.onnx"}
    files.update(_manifest_files(fixture_dir))
    _rewrite_manifest_files(fixture_dir, files)
    from tagger_engine.captioner import _resolve_captioner_files
    from tagger_engine.registry import get_model_entry

    entry = get_model_entry("fixture-integrated-only", [root], root / "pixai-tagger-v0.9")
    assert entry is not None
    paths, _ = _resolve_captioner_files(entry)
    assert paths["encoder_model"] == onnx_dir / "encoder_model_quantized.onnx"
    assert paths["decoder_model_merged"] == onnx_dir / "decoder_model_merged_quantized.onnx"
    assert integrated not in paths.values()
    assert len(set(paths.values())) == 4
    (onnx_dir / "encoder_model_quantized.onnx").unlink()
    (onnx_dir / "decoder_model_merged_quantized.onnx").unlink()
    res = build_captioner("fixture-integrated-only", root)
    assert res.kind == "missing"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir


def test_build_captioner_tokenizer_resolution_prefers_root_and_rejects_ambiguity(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-tokenizer", layers=1)
    nested = fixture_dir / "tok" / "tokenizer.json"
    nested.parent.mkdir(parents=True)
    nested.write_text(_TOKENIZER_JSON, encoding="utf-8")
    files = {"tok/tokenizer.json": "https://example.invalid/tok.json"}
    files.update(_manifest_files(fixture_dir))
    _rewrite_manifest_files(fixture_dir, files)
    from tagger_engine.captioner import _resolve_captioner_files
    from tagger_engine.registry import get_model_entry

    entry = get_model_entry("fixture-tokenizer", [root], root / "pixai-tagger-v0.9")
    assert entry is not None
    _, tokenizer_path = _resolve_captioner_files(entry)
    assert tokenizer_path == fixture_dir / "tokenizer.json"

    fixture_bad_dir = _write_captioner_fixture(root, "fixture-tokenizer-bad", layers=1)
    for rel in ("tok_a/tokenizer.json", "tok_b/tokenizer.json"):
        target = fixture_bad_dir / rel
        target.parent.mkdir(parents=True)
        target.write_text(_TOKENIZER_JSON, encoding="utf-8")
    files = _manifest_files(fixture_bad_dir)
    files.pop("tokenizer.json")
    files = {
        "tok_a/tokenizer.json": "https://example.invalid/tok_a.json",
        "tok_b/tokenizer.json": "https://example.invalid/tok_b.json",
        **files,
    }
    _rewrite_manifest_files(fixture_bad_dir, files)
    res = build_captioner("fixture-tokenizer-bad", root)
    assert res.kind == "error"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_bad_dir
    assert "ambiguous captioner tokenizer file name" in (res.reason or "")


def test_build_captioner_partial_manifest_falls_back_to_fixed_layout(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-partial", layers=1)
    default_vision = fixture_dir / "onnx" / "vision_encoder_quantized.onnx"
    custom_vision = fixture_dir / "onnx" / "vision_encoder_custom.onnx"
    custom_vision.write_bytes(default_vision.read_bytes())
    _rewrite_manifest_files(fixture_dir, {
        "onnx/vision_encoder_custom.onnx": "https://example.invalid/custom.onnx",
    })
    res = build_captioner("fixture-partial", root)
    assert res.kind == "ok", res.reason
    captioner = res.captioner
    assert captioner is not None
    image = Image.new("RGB", (8, 8))
    assert captioner.generate(image, "describe") == ("cap", False)


def test_build_captioner_resource_root_and_onnx_threads(tmp_path):
    models_root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(models_root, "fixture-bundled", layers=1)
    resource_root = tmp_path / "bundled"
    resource_model_dir = resource_root / "fixture-bundled"
    resource_model_dir.mkdir(parents=True)
    (fixture_dir / "model_config.json").rename(resource_model_dir / "model_config.json")
    res = build_captioner(
        "fixture-bundled", models_root, resource_root=resource_root, onnx_threads=2)
    assert res.kind == "ok", res.reason
    assert res.entry is not None and res.entry.model_dir == fixture_dir
    assert res.model_dir == fixture_dir
    captioner = res.captioner
    assert captioner is not None
    for session in (captioner.vision_encoder, captioner.embed_tokens,
                    captioner.encoder_model, captioner.decoder_model_merged):
        assert session.get_session_options().intra_op_num_threads == 2
    image = Image.new("RGB", (8, 8))
    assert captioner.generate(image, "describe") == ("cap", False)


def test_captioner_corrupt_files_and_tokenizer_fail_fast(tmp_path, monkeypatch):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-corrupt-onnx", layers=1)
    (fixture_dir / "onnx" / "decoder_model_merged_quantized.onnx").write_bytes(b"not onnx")
    res = build_captioner("fixture-corrupt-onnx", root)
    assert res.kind == "error"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    assert res.reason

    fixture_dir = _write_captioner_fixture(root, "fixture-corrupt-tok", layers=1)
    (fixture_dir / "tokenizer.json").write_text("{not json", encoding="utf-8")
    res = build_captioner("fixture-corrupt-tok", root)
    assert res.kind == "error"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    assert res.reason

    calls: list[int] = []

    def _forbidden_sessions(self, paths, sess_options, ort_mod):
        calls.append(1)
        raise AssertionError("sessions must not be loaded before the tokenizer is parsed")

    monkeypatch.setattr(Florence2Captioner, "_load_sessions", _forbidden_sessions)
    manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    with pytest.raises(Exception) as excinfo:
        Florence2Captioner(build_captioner_config(fixture_dir, manifest))
    assert not isinstance(excinfo.value, AssertionError)
    assert calls == []


def test_captioner_immediate_eos_returns_empty_caption(tmp_path):
    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-immediate-eos", immediate_eos=True)
    res = build_captioner("fixture-immediate-eos", root)
    assert res.kind == "ok", res.reason
    captioner = res.captioner
    assert captioner is not None
    polls: list[int] = []
    image = Image.new("RGB", (8, 8))
    assert captioner.generate(image, "describe", lambda: polls.append(1) or False) == ("", False)
    assert len(polls) == 1


def test_captioner_prepares_runtime_before_loading_ort(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module

    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-prepare", layers=1)
    base_dir = tmp_path / "base"
    calls: list[tuple[Any, Any]] = []
    events: list[str] = []
    original_load_ort = captioner_module._load_ort

    def _fake_prepare(base_dir=None, *, device=None):
        events.append("prepare")
        calls.append((base_dir, device))
        return True

    def _spy_load_ort():
        events.append("load_ort")
        return original_load_ort()

    monkeypatch.setattr(captioner_module, "_ort_loaded", lambda: False)
    monkeypatch.setattr(captioner_module, "_prepared_ok_state", lambda: False)
    monkeypatch.setattr(captioner_module, "_prepared_safe_state", lambda: False)
    monkeypatch.setattr(captioner_module, "prepare_runtime", _fake_prepare)
    monkeypatch.setattr(captioner_module, "_load_ort", _spy_load_ort)
    res = build_captioner("fixture-prepare", root, base_dir=base_dir)
    assert res.kind == "ok", res.reason
    assert calls == [(base_dir, "cpu")]
    assert events == ["prepare", "load_ort"]


def test_captioner_reuses_existing_preparation_without_reprepare(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module

    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-prior-prepare", layers=1)
    base_dir = tmp_path / "captioner-base"
    calls: list[tuple[Any, Any]] = []
    events: list[str] = []
    original_load_ort = captioner_module._load_ort

    def _fake_prepare(base_dir=None, *, device=None):
        events.append("prepare")
        calls.append((base_dir, device))
        return True

    def _spy_load_ort():
        events.append("load_ort")
        return original_load_ort()

    monkeypatch.setattr(captioner_module, "_ort_loaded", lambda: False)
    monkeypatch.setattr(captioner_module, "_prepared_ok_state", lambda: True)
    monkeypatch.setattr(captioner_module, "prepare_runtime", _fake_prepare)
    monkeypatch.setattr(captioner_module, "_load_ort", _spy_load_ort)
    res = build_captioner("fixture-prior-prepare", root, base_dir=base_dir)
    assert res.kind == "ok", res.reason
    assert calls == []
    assert events == ["load_ort"]


def test_captioner_failed_preparation_aborts_construction(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module

    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-failed-prepare", layers=1)
    monkeypatch.setattr(captioner_module, "_ort_loaded", lambda: False)
    monkeypatch.setattr(captioner_module, "_prepared_ok_state", lambda: False)
    monkeypatch.setattr(captioner_module, "_prepared_safe_state", lambda: False)
    monkeypatch.setattr(captioner_module, "prepare_runtime", lambda *a, **k: False)
    monkeypatch.setattr(
        captioner_module, "prepare_failure_reason", lambda: "core restore failed")
    res = build_captioner("fixture-failed-prepare", root)
    assert res.kind == "error"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    assert "runtime preparation failed: core restore failed" in (res.reason or "")


def test_captioner_installed_ort_import_failure_preserves_original_error(tmp_path, monkeypatch):
    import importlib as importlib_module

    from tagger_engine import captioner as captioner_module

    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-broken-ort", layers=1)
    original_import = importlib_module.import_module
    original_installed = captioner_module._module_installed

    def _fake_import(name, *args, **kwargs):
        if name == "onnxruntime":
            raise OSError("DLL load failed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(captioner_module.importlib, "import_module", _fake_import)
    monkeypatch.setattr(
        captioner_module, "_module_installed",
        lambda name: True if name == "onnxruntime" else original_installed(name))
    monkeypatch.setattr(captioner_module, "_ort_loaded", lambda: False)
    monkeypatch.setattr(captioner_module, "_prepared_ok_state", lambda: False)
    monkeypatch.setattr(captioner_module, "_prepared_safe_state", lambda: False)
    monkeypatch.setattr(captioner_module, "prepare_runtime", lambda *a, **k: True)
    monkeypatch.setattr(captioner_module, "_load_ort", lambda: None)
    res = build_captioner("fixture-broken-ort", root)
    assert res.kind == "error"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    reason = res.reason or ""
    assert "failed to import: OSError: DLL load failed" in reason
    assert "provider extras" not in reason


def test_captioner_installed_tokenizers_import_failure_preserves_error(tmp_path, monkeypatch):
    import importlib as importlib_module

    from tagger_engine import captioner as captioner_module

    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-broken-tokenizers", layers=1)
    original_import = importlib_module.import_module
    original_installed = captioner_module._module_installed

    def _fake_import(name, *args, **kwargs):
        if name == "tokenizers":
            raise OSError("tokenizers DLL load failed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(captioner_module.importlib, "import_module", _fake_import)
    monkeypatch.setattr(
        captioner_module, "_module_installed",
        lambda name: True if name == "tokenizers" else original_installed(name))
    res = build_captioner("fixture-broken-tokenizers", root)
    assert res.kind == "error"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    reason = res.reason or ""
    assert "tokenizers is installed but failed to import: OSError: tokenizers DLL load failed" in reason
    assert "tagger_engine[captioner]" not in reason


def test_captioner_tokenizers_missing_tokenizer_attribute_preserves_error(tmp_path, monkeypatch):
    import importlib as importlib_module

    from tagger_engine import captioner as captioner_module

    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-no-tokenizer-attr", layers=1)
    original_import = importlib_module.import_module
    original_installed = captioner_module._module_installed

    class _BrokenTokenizers:
        pass

    def _fake_import(name, *args, **kwargs):
        if name == "tokenizers":
            return _BrokenTokenizers
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(captioner_module.importlib, "import_module", _fake_import)
    monkeypatch.setattr(
        captioner_module, "_module_installed",
        lambda name: True if name == "tokenizers" else original_installed(name))
    res = build_captioner("fixture-no-tokenizer-attr", root)
    assert res.kind == "error"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    reason = res.reason or ""
    assert "has no attribute 'Tokenizer'" in reason
    assert "tagger_engine[captioner]" not in reason


def test_captioner_missing_onnxruntime_mentions_provider_extras(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module

    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-no-ort", layers=1)
    monkeypatch.setattr(captioner_module, "_ort_loaded", lambda: False)
    monkeypatch.setattr(captioner_module, "_module_installed", lambda name: False)
    monkeypatch.setattr(
        captioner_module, "_load_ort",
        lambda: (_ for _ in ()).throw(AssertionError("onnxruntime must not be imported")))
    res = build_captioner("fixture-no-ort", root)
    assert res.kind == "error"
    assert res.entry is not None and res.model_dir == fixture_dir
    reason = res.reason or ""
    assert "onnxruntime" in reason
    assert "provider extras" in reason
    assert "tagger_engine[cpu]" in reason
    assert "tagger_engine[cpu,captioner]" in reason


def test_captioner_config_direct_construction_validates_values(tmp_path):
    invalid_kwargs = [
        {"max_new_tokens": 0},
        {"image_size": 0},
        {"tasks": ["CAPTION"]},
        {"tasks": None},
        {"tasks": {"CAPTION": ""}},
        {"normalize_std": [0.5, 0.0, 0.5]},
        {"normalize_mean": [0.5, 1e39, 0.5]},
        {"eos_token_id": 1 << 63},
        {"decoder_layers": True},
        {"resampling": "cubci"},
        {"image_size": 10**9},
        {"max_new_tokens": 10**18},
        {"decoder_layers": 10**12},
        {"decoder_attention_heads": 10**12},
        {"decoder_head_dim": 10**12},
        {"normalize_std": [1e-45, 1.0, 1.0]},
        {"decoder_attention_heads": 4096, "decoder_head_dim": 4096},
    ]
    for kwargs in invalid_kwargs:
        with pytest.raises(ValueError):
            CaptionerConfig(model_dir=tmp_path, **kwargs)


def test_captioner_rejects_unknown_model_files_keys(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-unknown-key", layers=1)
    manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg = build_captioner_config(fixture_dir, manifest)
    with pytest.raises(ValueError, match="unknown captioner model_files keys: vision_encode"):
        Florence2Captioner(
            cfg,
            model_files={
                "vision_encode": fixture_dir / "onnx" / "vision_encoder_quantized.onnx",
            },
        )


def test_build_captioner_rejects_decoder_layers_mismatch_at_construction(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(
        root, "fixture-decoder-mismatch", layers=2,
        config_extra={"decoder_layers": 3})
    res = build_captioner("fixture-decoder-mismatch", root)
    assert res.kind == "error"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    reason = res.reason or ""
    assert "decoder_model_merged" in reason
    assert "decoder_layers=3" in reason
    manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg = build_captioner_config(fixture_dir, manifest)
    with pytest.raises(ValueError, match="decoder_layers=3"):
        Florence2Captioner(cfg)


def test_build_captioner_rejects_decoder_layers_smaller_than_graph(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(
        root, "fixture-decoder-fewer-layers", layers=2,
        config_extra={"decoder_layers": 1})
    res = build_captioner("fixture-decoder-fewer-layers", root)
    assert res.kind == "error"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    reason = res.reason or ""
    assert "decoder_model_merged" in reason
    assert "decoder_layers=1" in reason
    assert "unexpected layer(s): 1" in reason
    manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg = build_captioner_config(fixture_dir, manifest)
    with pytest.raises(ValueError, match="decoder_layers=1"):
        Florence2Captioner(cfg)


def test_captioner_decoder_layers_mismatch_reason_is_bounded(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(
        root, "fixture-decoder-huge", layers=1,
        config_extra={"decoder_layers": 200000})
    res = build_captioner("fixture-decoder-huge", root)
    assert res.kind == "error"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    reason = res.reason or ""
    assert "decoder_layers=200000" in reason
    assert "missing 199999 layer(s)" in reason
    assert len(reason) < 1000
    manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg = build_captioner_config(fixture_dir, manifest)
    with pytest.raises(ValueError) as excinfo:
        Florence2Captioner(cfg)
    assert len(str(excinfo.value)) < 1000


def test_build_captioner_rejects_out_of_vocabulary_token_ids(tmp_path):
    root = tmp_path / "models"
    for index, field in enumerate(("eos_token_id", "decoder_start_token_id")):
        model_id = f"fixture-vocab-range-{index}"
        fixture_dir = _write_captioner_fixture(
            root, model_id, layers=1, config_extra={field: 99})
        res = build_captioner(model_id, root)
        assert res.kind == "error", (model_id, res.kind, res.reason)
        assert res.captioner is None
        assert res.entry is not None and res.model_dir == fixture_dir
        reason = res.reason or ""
        assert field in reason
        assert "outside the tokenizer vocabulary" in reason
        manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
        cfg = build_captioner_config(fixture_dir, manifest)
        with pytest.raises(ValueError, match="outside the tokenizer vocabulary"):
            Florence2Captioner(cfg)


def test_captioner_generate_rejects_empty_tokenized_prompt(tmp_path):
    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-empty-prompt", layers=1)
    res = build_captioner("fixture-empty-prompt", root)
    assert res.kind == "ok", res.reason
    captioner = res.captioner
    assert captioner is not None
    image = Image.new("RGB", (8, 8))

    class _ForbiddenVision:
        def run(self, *args, **kwargs):
            raise AssertionError("vision_encoder must not run for an empty prompt")

    def _forbidden_preprocess(_image):
        raise AssertionError("preprocessing must not run for an invalid prompt")

    captioner.vision_encoder = _ForbiddenVision()
    captioner._preprocess_image = _forbidden_preprocess
    with pytest.raises(ValueError, match="at least one token"):
        captioner.generate(image, "")
    with pytest.raises(ValueError, match="at least one token"):
        captioner.generate(image, None)
    with pytest.raises(ValueError, match="at least one token"):
        captioner.generate(image, 123)


def test_captioner_direct_model_files_reject_duplicate_paths(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-dup-model-files", layers=1)
    manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg = build_captioner_config(fixture_dir, manifest)
    decoder_path = fixture_dir / "onnx" / "decoder_model_merged_quantized.onnx"
    duplicate_files = {
        role: decoder_path
        for role in ("vision_encoder", "embed_tokens", "encoder_model", "decoder_model_merged")
    }
    with pytest.raises(ValueError, match="assigns the same file"):
        Florence2Captioner(cfg, model_files=duplicate_files)


def test_build_captioner_rejects_swapped_session_contents(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-swapped-sessions", layers=1)
    onnx_dir = fixture_dir / "onnx"
    vision_file = onnx_dir / "vision_encoder_quantized.onnx"
    embed_file = onnx_dir / "embed_tokens_quantized.onnx"
    vision_bytes = vision_file.read_bytes()
    embed_bytes = embed_file.read_bytes()
    vision_file.write_bytes(embed_bytes)
    embed_file.write_bytes(vision_bytes)
    res = build_captioner("fixture-swapped-sessions", root)
    assert res.kind == "error"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    reason = res.reason or ""
    assert "session is missing required inputs" in reason
    assert "pixel_values" in reason or "input_ids" in reason
    manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg = build_captioner_config(fixture_dir, manifest)
    with pytest.raises(ValueError, match="session is missing required inputs"):
        Florence2Captioner(cfg)


def test_prepare_runtime_tracks_success_for_device_omitted_cpu(tmp_path, monkeypatch):
    from tagger_engine import providers as prov

    _fake_runtime_env(tmp_path, monkeypatch)
    base = tmp_path / "app"
    base.mkdir()
    assert prov.prepare_runtime(base, device="cpu") is True
    assert prov._prepared_ok_state() is True
    assert prov._prepared_kind_state() is None
    assert prov._prepared_device_state() == "cpu"
    assert prov.prepare_runtime(base) is True
    assert prov._prepared_ok_state() is True


def test_captioner_reuses_real_preparation_across_base_dir(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module
    from tagger_engine import providers as prov

    _fake_runtime_env(tmp_path, monkeypatch)
    app_base = tmp_path / "app"
    app_base.mkdir()
    assert prov.prepare_runtime(app_base, device="cpu") is True
    assert prov._prepared_ok_state() is True
    captioner_base = tmp_path / "captioner-base"
    runtime_dir = captioner_base / "gpu_runtime"
    runtime_dir.mkdir(parents=True)
    marker = runtime_dir / "uninstall_pending.json"
    marker.write_text("{bad json", encoding="utf-8")
    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-real-reuse", layers=1)
    monkeypatch.setattr(captioner_module, "_ort_loaded", lambda: False)
    monkeypatch.setattr(captioner_module, "_load_ort", lambda: prov._load_ort())
    res = build_captioner("fixture-real-reuse", root, base_dir=captioner_base)
    assert res.kind == "ok", res.reason
    assert marker.is_file()
    assert prov.prepare_failure_reason() is None


def test_captioner_retries_failed_real_prepare_runtime(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module
    from tagger_engine import providers as prov

    _fake_runtime_env(tmp_path, monkeypatch)
    base = tmp_path / "retry-base"
    runtime_dir = base / "gpu_runtime"
    runtime_dir.mkdir(parents=True)
    marker = runtime_dir / "uninstall_pending.json"
    marker.write_text("{bad json", encoding="utf-8")
    assert prov.prepare_runtime(base, device="cpu") is False
    assert prov._prepared_ok_state() is False
    assert prov.prepare_failure_reason() is not None
    assert not marker.exists()
    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-real-retry", layers=1)
    monkeypatch.setattr(captioner_module, "_ort_loaded", lambda: False)
    monkeypatch.setattr(captioner_module, "_load_ort", lambda: prov._load_ort())
    res = build_captioner("fixture-real-retry", root, base_dir=base)
    assert res.kind == "ok", res.reason
    assert prov._prepared_ok_state() is True
    assert prov.prepare_failure_reason() is None


def test_captioner_preprocessor_corrupt_and_oversized_fall_back_to_bilinear(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    preprocessor = model_dir / "preprocessor_config.json"
    bad_contents = [
        "[" * 10000 + "]" * 10000,
        '{"resample": ' + "9" * 5000 + "}",
        '{"resample": 3, "pad": "' + "x" * (70 * 1024) + '"}',
    ]
    for content in bad_contents:
        preprocessor.write_text(content, encoding="utf-8")
        assert build_captioner_config(model_dir, {}).resampling == "bilinear"

    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-bad-preprocessor", layers=1)
    (fixture_dir / "preprocessor_config.json").write_text(
        "[" * 10000 + "]" * 10000, encoding="utf-8")
    res = build_captioner("fixture-bad-preprocessor", root)
    assert res.kind == "ok", res.reason
    assert res.captioner is not None
    assert res.captioner.config.resampling == "bilinear"


@pytest.mark.parametrize(
    "kv_index_formatter, expected_snippet",
    [
        (lambda i: f"{i:02d}", "past_key_values.00.decoder.key"),
        (lambda i: "²", "past_key_values.².decoder.key"),
        (lambda i: "1234567", "past_key_values.1234567.decoder.key"),
    ],
)
def test_build_captioner_rejects_noncanonical_kv_layer_names(
    tmp_path, kv_index_formatter, expected_snippet,
):
    root = tmp_path / "models"
    model_id = f"fixture-kv-name-{abs(hash(expected_snippet))}"
    fixture_dir = _write_captioner_fixture(
        root, model_id, layers=1, kv_index_formatter=kv_index_formatter)
    res = build_captioner(model_id, root)
    assert res.kind == "error", res.reason
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    reason = res.reason or ""
    assert "invalid inputs" in reason
    assert expected_snippet in reason
    assert len(reason) < 1000


def test_build_captioner_preserves_safe_gpu_unavailable_preparation(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module
    from tagger_engine import providers as prov

    _fake_runtime_env(tmp_path, monkeypatch)
    base = tmp_path / "gpu-base"
    runtime_dir = base / "gpu_runtime"
    runtime_dir.mkdir(parents=True)
    manifest = {
        "schema": 1,
        "kind": "cuda",
        "ort_version": "1.23.0",
        "files": [{"name": "onnxruntime_providers_cuda.dll", "location": "capi"}],
        "kinds": {
            "cuda": {
                "ort_version": "1.23.0",
                "files": [{"name": "onnxruntime_providers_cuda.dll", "location": "capi"}],
            },
        },
    }
    (runtime_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert prov.prepare_runtime(base, device="cuda") is False
    assert prov._prepared_safe_state() is True
    assert prov._prepared_ok_state() is False
    failure_reason = prov.prepare_failure_reason()
    assert failure_reason and "cuda GPU components are not ready" in failure_reason
    assert prov._prepared_device_state() == "cuda"
    assert prov._prepared_kind_state() == "cuda"

    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-gpu-unavailable", layers=1)
    monkeypatch.setattr(captioner_module, "_ort_loaded", lambda: False)
    monkeypatch.setattr(captioner_module, "_load_ort", lambda: prov._load_ort())
    res = build_captioner("fixture-gpu-unavailable", root, base_dir=base)
    assert res.kind == "ok", res.reason
    assert prov._prepared_device_state() == "cuda"
    assert prov._prepared_kind_state() == "cuda"
    assert prov.prepare_failure_reason() == failure_reason
    assert prov._prepared_safe_state() is True
    assert prov._prepared_ok_state() is False


def test_captioner_retries_ort_import_after_prepare_restores_core(tmp_path, monkeypatch):
    import builtins

    from tagger_engine import captioner as captioner_module
    from tagger_engine import providers as prov

    _fake_runtime_env(tmp_path, monkeypatch)
    base = tmp_path / "base"
    base.mkdir()
    original_import = builtins.__import__
    state = {"failed_once": False}

    def _fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "onnxruntime" and not state["failed_once"]:
            state["failed_once"] = True
            raise RuntimeError("broken swapped core")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
    monkeypatch.setattr(prov, "_ort_cache", None)
    monkeypatch.setattr(prov, "_ort_load_attempted", False)
    monkeypatch.setattr(prov, "_ort_loaded", lambda: False)
    monkeypatch.setattr(captioner_module, "_ort_loaded", lambda: False)
    assert prov._load_ort() is None
    assert prov._ort_load_attempted is True

    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-ort-retry", layers=1)
    res = build_captioner("fixture-ort-retry", root, base_dir=base)
    assert res.kind == "ok", res.reason
    assert prov._load_ort() is not None
    assert prov._ort_cache is not None
    assert prov._prepared_ok_state() is True


def test_captioner_kv_layers_rejects_noncanonical_indices():
    layers, invalid = Florence2Captioner._kv_layers(
        {
            "past_key_values.00.decoder.key",
            "past_key_values.².decoder.key",
            "past_key_values.1234567.decoder.key",
            "past_key_values.0.decoder.key",
            "other",
        },
        "past_key_values.",
    )
    assert set(layers) == {0}
    assert sorted(invalid) == sorted([
        "past_key_values.00.decoder.key",
        "past_key_values.².decoder.key",
        "past_key_values.1234567.decoder.key",
    ])


def test_captioner_session_input_validation_checks_required_names_only(tmp_path):
    class _Input:
        def __init__(self, name):
            self.name = name

    class _Session:
        def __init__(self, names, outputs):
            self._names = list(names)
            self._outputs = list(outputs)

        def get_inputs(self):
            return [_Input(name) for name in self._names]

        def get_outputs(self):
            return [_Input(name) for name in self._outputs]

    captioner = object.__new__(Florence2Captioner)
    captioner.config = CaptionerConfig(model_dir=tmp_path)
    captioner.vision_encoder = _Session(
        ["pixel_values", "extra_optional"], ["image_features"])
    captioner.embed_tokens = _Session(
        ["input_ids", "extra_optional"], ["inputs_embeds"])
    captioner.encoder_model = _Session(
        ["inputs_embeds", "attention_mask", "extra_optional"], ["last_hidden_state"])
    captioner._validate_session_inputs()


def test_captioner_resampling_names_match_core_table(tmp_path):
    from tagger_engine import captioner as captioner_module
    from tagger_engine import core as core_module

    assert captioner_module._ALLOWED_RESAMPLING == frozenset(core_module._RESAMPLING_NAMES)
    for name in core_module._RESAMPLING_NAMES:
        config = CaptionerConfig(model_dir=tmp_path, resampling=name)
        assert config.resampling == name
    with pytest.raises(ValueError, match="resampling"):
        CaptionerConfig(model_dir=tmp_path, resampling="cubci")


def test_captioner_tokenizers_missing_from_file_preserves_error(tmp_path, monkeypatch):
    import importlib as importlib_module

    from tagger_engine import captioner as captioner_module

    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-no-from-file", layers=1)
    original_import = importlib_module.import_module
    original_installed = captioner_module._module_installed

    class _TokenizerWithoutFromFile:
        pass

    class _BrokenTokenizers:
        Tokenizer = _TokenizerWithoutFromFile

    def _fake_import(name, *args, **kwargs):
        if name == "tokenizers":
            return _BrokenTokenizers
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(captioner_module.importlib, "import_module", _fake_import)
    monkeypatch.setattr(
        captioner_module, "_module_installed",
        lambda name: True if name == "tokenizers" else original_installed(name))
    res = build_captioner("fixture-no-from-file", root)
    assert res.kind == "error"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    reason = res.reason or ""
    assert "has no callable from_file" in reason
    assert "tagger_engine[captioner]" not in reason


def test_captioner_tokenizers_getattr_runtime_error_preserves_error(tmp_path, monkeypatch):
    import importlib as importlib_module

    from tagger_engine import captioner as captioner_module

    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-tokenizer-getattr", layers=1)
    original_import = importlib_module.import_module
    original_installed = captioner_module._module_installed

    class _BrokenTokenizers:
        def __getattr__(self, name):
            raise RuntimeError(f"broken attribute access: {name}")

    def _fake_import(name, *args, **kwargs):
        if name == "tokenizers":
            return _BrokenTokenizers()
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(captioner_module.importlib, "import_module", _fake_import)
    monkeypatch.setattr(
        captioner_module, "_module_installed",
        lambda name: True if name == "tokenizers" else original_installed(name))
    res = build_captioner("fixture-tokenizer-getattr", root)
    assert res.kind == "error"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    reason = res.reason or ""
    assert "RuntimeError: broken attribute access" in reason
    assert "tagger_engine[captioner]" not in reason


def test_build_captioner_ambiguous_role_error_message_is_bounded(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-many-candidates", layers=1)
    base_files = _manifest_files(fixture_dir)
    base_files.pop("onnx/vision_encoder_quantized.onnx")
    files = {
        f"onnx/vision_encoder_v{i}.onnx": f"https://example.invalid/v{i}.onnx"
        for i in range(2000)
    }
    files.update(base_files)
    _rewrite_manifest_files(fixture_dir, files)
    res = build_captioner("fixture-many-candidates", root)
    assert res.kind == "error"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    reason = res.reason or ""
    assert "ambiguous captioner file name for vision_encoder" in reason
    assert "(+1995 more)" in reason
    assert len(reason) < 1000


def test_captioner_preprocessor_capped_read_and_non_regular_files(tmp_path, monkeypatch):
    import stat as stat_module

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    preprocessor = model_dir / "preprocessor_config.json"

    # stat は小さいと言うが実ファイルは 64 KiB 超の有効 JSON（read cap+1 で拒否）。
    preprocessor.write_text(
        '{"resample": 3, "pad": "' + "x" * (70 * 1024) + '"}', encoding="utf-8")

    class _SmallStat:
        st_mode = stat_module.S_IFREG | 0o644
        st_size = 0

    real_stat = Path.stat

    def _fake_stat(self, *args, **kwargs):
        if self == preprocessor:
            return _SmallStat()
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", _fake_stat)
    assert build_captioner_config(model_dir, {}).resampling == "bilinear"
    monkeypatch.setattr(Path, "stat", real_stat)
    # 上限内の有効 JSON は通常どおり読める。
    preprocessor.write_text('{"resample": 3}', encoding="utf-8")
    assert build_captioner_config(model_dir, {}).resampling == "bicubic"

    mkfifo = getattr(os, "mkfifo", None)
    if callable(mkfifo):
        preprocessor.unlink()
        mkfifo(preprocessor)
        try:
            assert build_captioner_config(model_dir, {}).resampling == "bilinear"
        finally:
            preprocessor.unlink()
    zero = Path("/dev/zero")
    if zero.exists():
        try:
            preprocessor.symlink_to(zero)
        except OSError:
            pass
        else:
            try:
                assert build_captioner_config(model_dir, {}).resampling == "bilinear"
            finally:
                preprocessor.unlink()


def test_build_captioner_rejects_output_only_noncanonical_kv_name(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(
        root, "fixture-kv-output-bad", layers=1,
        kv_output_formatter=lambda i: f"{i:02d}")
    res = build_captioner("fixture-kv-output-bad", root)
    assert res.kind == "error", res.reason
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    reason = res.reason or ""
    assert "invalid outputs" in reason
    assert "present.00" in reason
    assert "invalid inputs" not in reason


def test_build_captioner_rejects_static_vision_shape_mismatch(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(
        root, "fixture-image-size-mismatch", layers=1,
        config_extra={"image_size": 8})
    res = build_captioner("fixture-image-size-mismatch", root)
    assert res.kind == "error", res.reason
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    reason = res.reason or ""
    assert "session contract mismatch" in reason
    assert "pixel_values" in reason
    manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg = build_captioner_config(fixture_dir, manifest)
    with pytest.raises(ValueError, match="pixel_values"):
        Florence2Captioner(cfg)


def test_captioner_decoder_static_shape_type_and_extra_input(tmp_path):
    class _Arg:
        def __init__(self, name, shape, arg_type):
            self.name = name
            self.shape = shape
            self.type = arg_type

    class _Session:
        def __init__(self, inputs, outputs):
            self._inputs = inputs
            self._outputs = outputs

        def get_inputs(self):
            return self._inputs

        def get_outputs(self):
            return self._outputs

    def _valid_inputs():
        args = [
            _Arg("encoder_attention_mask", [1, "seq"], "tensor(int64)"),
            _Arg("encoder_hidden_states", [1, "seq", "h"], "tensor(float)"),
            _Arg("inputs_embeds", [1, 1, "h"], "tensor(float)"),
            _Arg("use_cache_branch", [1], "tensor(bool)"),
        ]
        for suffix in ("decoder.key", "decoder.value", "encoder.key", "encoder.value"):
            args.append(_Arg(
                f"past_key_values.0.{suffix}", [1, 12, 0, 64], "tensor(float)"))
        return args

    def _valid_outputs():
        outputs = [_Arg("logits", [1, "seq", "vocab"], "tensor(float)")]
        for suffix in ("decoder.key", "decoder.value", "encoder.key", "encoder.value"):
            outputs.append(_Arg(f"present.0.{suffix}", [1, 12, "seq", 64], "tensor(float)"))
        return outputs

    captioner = object.__new__(Florence2Captioner)
    captioner.config = CaptionerConfig(
        model_dir=tmp_path, decoder_layers=1,
        decoder_attention_heads=12, decoder_head_dim=64)
    captioner._decoder_output_names = [o.name for o in _valid_outputs()]
    captioner.decoder_model_merged = _Session(
        _valid_inputs() + [_Arg("extra_decoder_input", [1], "tensor(float)")],
        _valid_outputs())
    captioner._validate_decoder_contract()

    bad_inputs = _valid_inputs()
    for arg in bad_inputs:
        if arg.name == "use_cache_branch":
            arg.type = "tensor(int64)"
    for arg in bad_inputs:
        if arg.name == "past_key_values.0.decoder.key":
            arg.shape = [1, 16, 0, 32]
    captioner.decoder_model_merged = _Session(bad_inputs, _valid_outputs())
    with pytest.raises(ValueError) as excinfo:
        captioner._validate_decoder_contract()
    message = str(excinfo.value)
    assert "static shape/type mismatch" in message
    assert "use_cache_branch has type tensor(int64)" in message
    assert len(message) < 1000


def test_captioner_gpu_mirror_failure_preserves_identity_across_cpu_retry(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module
    from tagger_engine import providers as prov

    _fake_runtime_env(tmp_path, monkeypatch)
    runtime_dir = tmp_path / "gpu_runtime"
    runtime_dir.mkdir(parents=True)
    cuda_entry = {"name": "onnxruntime_providers_cuda.dll", "location": "capi"}
    manifest = {
        "schema": 1, "kind": "cuda", "ort_version": "1.23.0",
        "files": [cuda_entry],
        "kinds": {"cuda": {"ort_version": "1.23.0", "files": [cuda_entry]}},
    }
    (runtime_dir / "onnxruntime_providers_cuda.dll").write_bytes(b"cuda-prov")
    (runtime_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    blocked_parent = tmp_path / "blocked"
    blocked_parent.write_text("not a directory", encoding="utf-8")
    blocked_capi = blocked_parent / "onnxruntime" / "capi"
    monkeypatch.setattr(prov, "capi_dir", lambda *args, **kwargs: blocked_capi)
    assert prov.prepare_runtime(tmp_path, device="cuda") is False
    assert prov._prepared_safe_state() is False
    assert prov._prepared_ok_state() is False
    failure = prov.prepare_failure_reason()
    assert failure and "could not be mirrored" in failure
    assert prov._prepared_device_state() == "cuda"
    assert prov._prepared_kind_state() == "cuda"

    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-mirror-failure", layers=1)
    monkeypatch.setattr(captioner_module, "_ort_loaded", lambda: False)
    monkeypatch.setattr(captioner_module, "_load_ort", lambda: prov._load_ort())
    res = build_captioner("fixture-mirror-failure", root, base_dir=tmp_path)
    assert res.kind == "ok", res.reason
    assert prov._prepared_device_state() == "cuda"
    assert prov._prepared_kind_state() == "cuda"
    assert prov.prepare_failure_reason() == failure
    assert prov._prepared_ok_state() is True
    assert prov._prepared_safe_state() is True


def test_load_ort_adopts_sys_modules_and_retries_after_repair(tmp_path, monkeypatch):
    import builtins

    from tagger_engine import providers as prov

    original_sys_module = sys.modules.pop("onnxruntime", None)
    try:
        monkeypatch.setattr(prov, "_ort_cache", None)
        monkeypatch.setattr(prov, "_ort_load_attempted", True)
        original_import = builtins.__import__

        def _always_fail(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "onnxruntime":
                raise OSError("broken core")
            return original_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", _always_fail)
        assert prov._load_ort() is None
        import types
        partial = types.ModuleType("onnxruntime")
        cast(Any, partial).InferenceSession = lambda *a, **k: None
        sys.modules["onnxruntime"] = partial
        assert prov._load_ort() is None
        complete = types.ModuleType("onnxruntime")
        cast(Any, complete).InferenceSession = lambda *a, **k: None
        cast(Any, complete).SessionOptions = lambda: None
        cast(Any, complete).get_available_providers = list
        sys.modules["onnxruntime"] = complete
        assert prov._load_ort() is complete

        # 外部修復後の再試行（sys.modules 無し・途中失敗キャッシュあり）。
        sys.modules.pop("onnxruntime", None)
        monkeypatch.setattr(prov, "_ort_cache", None)
        monkeypatch.setattr(prov, "_ort_load_attempted", False)
        state = {"failed_once": False}

        def _fail_once(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "onnxruntime" and not state["failed_once"]:
                state["failed_once"] = True
                raise OSError("broken core")
            return original_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", _fail_once)
        assert prov._load_ort() is None
        assert prov._ort_load_attempted is True
        assert prov._load_ort() is not None
    finally:
        sys.modules.pop("onnxruntime", None)
        if original_sys_module is not None:
            sys.modules["onnxruntime"] = original_sys_module


def test_captioner_recovers_when_ort_appears_in_sys_modules(tmp_path, monkeypatch):
    import importlib

    from tagger_engine import providers as prov

    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-sys-modules-ort", layers=1)
    actual = importlib.import_module("onnxruntime")
    monkeypatch.setitem(sys.modules, "onnxruntime", actual)
    monkeypatch.setattr(prov, "_ort_cache", None)
    monkeypatch.setattr(prov, "_ort_load_attempted", True)
    res = build_captioner("fixture-sys-modules-ort", root)
    assert res.kind == "ok", res.reason


def test_prepare_safe_flags_reset_on_unsafe_failure(tmp_path, monkeypatch):
    from tagger_engine import providers as prov

    _fake_runtime_env(tmp_path, monkeypatch)
    safe_base = tmp_path / "safe-base"
    safe_base.mkdir()
    assert prov.prepare_runtime(safe_base, device="cpu") is True
    assert prov._prepared_safe_state() is True
    assert prov._prepared_ok_state() is True
    unsafe_base = tmp_path / "unsafe-base"
    (unsafe_base / "gpu_runtime").mkdir(parents=True)
    (unsafe_base / "gpu_runtime" / "uninstall_pending.json").write_text(
        "{bad json", encoding="utf-8")
    assert prov.prepare_runtime(unsafe_base, device="cuda") is False
    assert prov._prepared_safe_state() is False
    assert prov._prepared_ok_state() is False
    assert prov.prepare_failure_reason() is not None


def test_captioner_error_messages_are_bounded_for_long_names(tmp_path):
    long_name = "x" * 100000
    with pytest.raises(ValueError) as excinfo:
        build_captioner_config(tmp_path, {"captioner": {long_name: 1}})
    message = str(excinfo.value)
    assert "unknown captioner config keys" in message
    assert len(message) < 500
    assert "..." in message

    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-long-manifest-names", layers=1)
    manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg = build_captioner_config(fixture_dir, manifest)
    long_path = fixture_dir / "onnx" / "vision_encoder_quantized.onnx"
    with pytest.raises(ValueError) as excinfo:
        Florence2Captioner(cfg, model_files={long_name: long_path})
    message = str(excinfo.value)
    assert "unknown captioner model_files keys" in message
    assert len(message) < 500
    assert "..." in message

    many_keys = {f"k{i}": long_path for i in range(2000)}
    with pytest.raises(ValueError) as excinfo:
        Florence2Captioner(cfg, model_files=many_keys)
    message = str(excinfo.value)
    assert "unknown captioner model_files keys" in message
    assert "(+1995 more)" in message
    assert len(message) < 500

    files = {
        f"onnx/vision_encoder_{'a' * 100000}_{i}.onnx": "https://example.invalid/v.onnx"
        for i in range(2)
    }
    files.update(_manifest_files(fixture_dir))
    files.pop("onnx/vision_encoder_quantized.onnx", None)
    _rewrite_manifest_files(fixture_dir, files)
    res = build_captioner("fixture-long-manifest-names", root)
    assert res.kind == "error"
    reason = res.reason or ""
    assert "ambiguous captioner file name" in reason
    assert len(reason) < 1000
    assert "..." in reason

    long_kv_root = tmp_path / "models-long-kv"
    model_id = "fixture-long-kv-name"
    _write_captioner_fixture(
        long_kv_root, model_id, layers=1,
        kv_index_formatter=lambda i: "q" * 100000)
    res = build_captioner(model_id, long_kv_root)
    assert res.kind == "error"
    reason = res.reason or ""
    assert "invalid inputs" in reason
    assert len(reason) < 1500


def test_captioner_invalid_tokenizer_from_file_results_raise_import_error(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module

    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-broken-tokenizer-return", layers=1)
    manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg = build_captioner_config(fixture_dir, manifest)

    class _NoVocab:
        def encode(self, text):
            return type("_E", (), {"ids": [1]})()

        def decode(self, ids, skip_special_tokens=True):
            return "cap"

    def _valid_tokenizer(vocab_size):
        class _Tok(_NoVocab):
            def get_vocab_size(self):
                return vocab_size
        return _Tok()

    cases = [
        ("none", lambda path: None),
        ("string", lambda path: "not a tokenizer"),
        ("float", lambda path: 1.5),
        ("no-get-vocab", lambda path: _NoVocab()),
        ("vocab-none", lambda path: _valid_tokenizer(None)),
        ("vocab-str", lambda path: _valid_tokenizer("6")),
        ("vocab-float", lambda path: _valid_tokenizer(6.0)),
        ("vocab-bool", lambda path: _valid_tokenizer(True)),
        ("vocab-zero", lambda path: _valid_tokenizer(0)),
        ("vocab-negative", lambda path: _valid_tokenizer(-1)),
        ("raises", lambda path: (_ for _ in ()).throw(RuntimeError("boom"))),
    ]
    for label, loader in cases:
        class _FakeTokenizerClass:
            from_file = staticmethod(loader)

        monkeypatch.setattr(
            captioner_module, "_load_tokenizer_class", lambda cls=_FakeTokenizerClass: cls)
        with pytest.raises(ImportError) as excinfo:
            Florence2Captioner(cfg)
        message = str(excinfo.value)
        if label == "raises":
            assert "RuntimeError: boom" in message

        res = build_captioner("fixture-broken-tokenizer-return", root)
        assert res.kind == "error", (label, res.kind, res.reason)
        assert res.captioner is None
        assert res.entry is not None and res.model_dir == fixture_dir
        assert "ImportError" in (res.reason or "")


def test_load_ort_rejects_partial_module_and_adopts_complete_module(monkeypatch):
    import types

    from tagger_engine import providers as prov

    original = sys.modules.pop("onnxruntime", None)
    try:
        monkeypatch.setattr(prov, "_ort_cache", None)
        partial = types.ModuleType("onnxruntime")
        cast(Any, partial).InferenceSession = lambda *args, **kwargs: None
        sys.modules["onnxruntime"] = partial
        assert prov._load_ort() is None
        assert prov._ort_cache is None

        complete = types.ModuleType("onnxruntime")
        cast(Any, complete).InferenceSession = lambda *args, **kwargs: None
        cast(Any, complete).SessionOptions = lambda: None
        cast(Any, complete).get_available_providers = list
        sys.modules["onnxruntime"] = complete
        assert prov._load_ort() is complete
        assert prov._ort_cache is complete
    finally:
        sys.modules.pop("onnxruntime", None)
        if original is not None:
            sys.modules["onnxruntime"] = original


def test_captioner_recovers_after_partial_ort_module_is_replaced(tmp_path, monkeypatch):
    import importlib
    import types

    from tagger_engine import providers as prov

    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-partial-ort", layers=1)
    actual = importlib.import_module("onnxruntime")
    original = sys.modules.get("onnxruntime")
    try:
        partial = types.ModuleType("onnxruntime")
        cast(Any, partial).InferenceSession = lambda *args, **kwargs: None
        sys.modules["onnxruntime"] = partial
        monkeypatch.setattr(prov, "_ort_cache", None)
        monkeypatch.setattr(prov, "_ort_load_attempted", False)
        first = build_captioner("fixture-partial-ort", root)
        assert first.kind == "error"
        assert "AttributeError" not in (first.reason or "")
        assert "ImportError" in (first.reason or "")
        assert prov._ort_cache is None

        # スレッド A の import が失敗して sys.modules から消え、外部修復後に
        # 完成モジュールが入った状態。
        sys.modules.pop("onnxruntime", None)
        sys.modules["onnxruntime"] = actual
        second = build_captioner("fixture-partial-ort", root)
        assert second.kind == "ok", second.reason
        assert prov._ort_cache is actual
    finally:
        sys.modules.pop("onnxruntime", None)
        if original is not None:
            sys.modules["onnxruntime"] = original


def test_captioner_preserves_omitted_auto_selection_after_cpu_retry(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module
    from tagger_engine import providers as prov

    _fake_runtime_env(tmp_path, monkeypatch)
    base = tmp_path / "base"
    runtime_dir = base / "gpu_runtime"
    runtime_dir.mkdir(parents=True)
    (runtime_dir / "uninstall_pending.json").write_text("{bad json", encoding="utf-8")
    assert prov.prepare_runtime(base) is False
    assert prov._prepared_device_state() is None
    assert prov._prepared_kind_state() is None

    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-implicit-auto", layers=1)
    monkeypatch.setattr(captioner_module, "_ort_loaded", lambda: False)
    monkeypatch.setattr(captioner_module, "_load_ort", lambda: prov._load_ort())
    res = build_captioner("fixture-implicit-auto", root, base_dir=base)
    assert res.kind == "ok", res.reason
    assert prov._prepared_device_state() is None
    assert prov._prepared_kind_state() is None
    assert prov._prepared_ok_state() is True
    assert prov.prepare_failure_reason() is None

    # 省略時は cpu 固定にならず、manifest 既定（cuda）の選択へ戻る。
    assert prov.prepare_runtime(base) is False
    assert prov._prepared_kind_state() == "cuda"


def test_captioner_first_build_keeps_implicit_auto_selection(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module
    from tagger_engine import providers as prov

    _fake_runtime_env(tmp_path, monkeypatch)
    base = tmp_path / "fresh-base"
    base.mkdir()
    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-fresh-implicit", layers=1)
    monkeypatch.setattr(captioner_module, "_ort_loaded", lambda: False)
    monkeypatch.setattr(captioner_module, "_load_ort", lambda: prov._load_ort())
    res = build_captioner("fixture-fresh-implicit", root, base_dir=base)
    assert res.kind == "ok", res.reason
    assert prov._prepared_device_state() is None
    assert prov._prepared_kind_state() is None
    assert prov._prepared_ok_state() is True
    assert prov._prepared_safe_state() is True


def test_build_captioner_rejects_static_logits_vocab_mismatch(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-logits-vocab", layers=1)
    tokenizer_path = fixture_dir / "tokenizer.json"
    tokenizer_path.write_text(
        tokenizer_path.read_text(encoding="utf-8").replace(
            '"<unk>":5}', '"<unk>":5,"extra":6}'),
        encoding="utf-8")
    res = build_captioner("fixture-logits-vocab", root)
    assert res.kind == "error", res.reason
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    reason = res.reason or ""
    assert "logits dim 2 is 6 (expected 7)" in reason


def test_captioner_diagnostics_bounded_and_single_line(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    long_id = "x" * 100000
    res = build_captioner(long_id, root)
    assert res.kind == "unknown_model"
    reason = res.reason or ""
    assert len(reason) < 300
    assert "\n" not in reason and "\r" not in reason

    with pytest.raises(ValueError) as excinfo:
        build_captioner_config(tmp_path, {"captioner": {"bad\nkey" + "x" * 100000: 1}})
    message = str(excinfo.value)
    assert "\n" not in message and "\r" not in message
    assert len(message) < 500

    fixture_dir = _write_captioner_fixture(root, "fixture-bounded-diagnostics", layers=1)
    unsafe_name = "../vision_encoder_" + "a" * 100000 + "\n.onnx"
    files = {unsafe_name: "https://example.invalid/unsafe.onnx"}
    files.update(_manifest_files(fixture_dir))
    _rewrite_manifest_files(fixture_dir, files)
    unsafe = build_captioner("fixture-bounded-diagnostics", root)
    assert unsafe.kind == "error"
    reason = unsafe.reason or ""
    assert "\n" not in reason and "\r" not in reason
    assert len(reason) < 500

    from tagger_engine import captioner as captioner_module

    class _ExplodingTokenizer:
        from_file = staticmethod(
            lambda path: (_ for _ in ()).throw(
                RuntimeError("line1\nline2 " + "y" * 100000)))

    _write_captioner_fixture(root, "fixture-bounded-exception", layers=1)
    original_loader = captioner_module._load_tokenizer_class
    captioner_module._load_tokenizer_class = lambda: _ExplodingTokenizer
    try:
        res = build_captioner("fixture-bounded-exception", root)
    finally:
        captioner_module._load_tokenizer_class = original_loader
    assert res.kind == "error"
    reason = res.reason or ""
    assert "RuntimeError: line1" in reason
    assert "\n" not in reason
    assert len(reason) < 800


def _static_arg(name, shape, arg_type="tensor(float)"):
    class _Arg:
        def __init__(self):
            self.name = name
            self.shape = shape
            self.type = arg_type
    return _Arg()


def _static_session(inputs, outputs=()):
    class _Session:
        def __init__(self):
            self._inputs = list(inputs)
            self._outputs = list(outputs)
        def get_inputs(self):
            return self._inputs
        def get_outputs(self):
            return self._outputs
    return _Session()


def _static_captioner(tmp_path):
    captioner = object.__new__(Florence2Captioner)
    captioner.config = CaptionerConfig(
        model_dir=tmp_path, image_size=3, decoder_layers=1,
        decoder_attention_heads=12, decoder_head_dim=64)
    captioner._tokenizer_vocab_size = 6
    captioner.vision_encoder = _static_session(
        [_static_arg("pixel_values", [1, 3, 3, 3])],
        [_static_arg("image_features", [1, "image_seq", 768])])
    captioner.embed_tokens = _static_session(
        [_static_arg("input_ids", [1, "prompt_seq"], "tensor(int64)")],
        [_static_arg("inputs_embeds", [1, "prompt_seq", 768])])
    captioner.encoder_model = _static_session(
        [
            _static_arg("inputs_embeds", [1, "encoder_seq", 768]),
            _static_arg("attention_mask", [1, "encoder_seq"], "tensor(int64)"),
        ],
        [_static_arg("last_hidden_state", [1, "encoder_seq", 768])])
    decoder_inputs = [
        _static_arg("encoder_attention_mask", [1, "encoder_seq"], "tensor(int64)"),
        _static_arg("encoder_hidden_states", [1, "encoder_seq", 768]),
        _static_arg("inputs_embeds", [1, 1, 768]),
        _static_arg("use_cache_branch", [1], "tensor(bool)"),
    ]
    decoder_outputs = [_static_arg("logits", [1, 1, 6])]
    for suffix in ("decoder.key", "decoder.value", "encoder.key", "encoder.value"):
        decoder_inputs.append(_static_arg(
            f"past_key_values.0.{suffix}", [1, 12, 0, 64]))
        decoder_outputs.append(_static_arg(
            f"present.0.{suffix}", [1, 12, "present_seq", 64]))
    captioner.decoder_model_merged = _static_session(decoder_inputs, decoder_outputs)
    captioner._decoder_output_names = [o.name for o in decoder_outputs]
    return captioner


def _mutate_static_arg(captioner, role, name, *, shape=None, arg_type=None):
    session = getattr(captioner, role)
    for arg in session.get_inputs() + session.get_outputs():
        if arg.name == name:
            if shape is not None:
                arg.shape = shape
            if arg_type is not None:
                arg.type = arg_type
            return
    raise AssertionError(f"arg not found: {role} {name}")


def test_captioner_static_session_contract_each_mismatch_independently(tmp_path):
    captioner = _static_captioner(tmp_path)
    captioner._validate_session_inputs()
    captioner._validate_decoder_contract()

    cases = [
        ("embed_tokens", "input_ids", "input_ids dim 0 is 2", {"shape": [2, 1]}),
        ("encoder_model", "inputs_embeds", "inputs_embeds dim 2 is 999",
         {"shape": [1, 2, 999]}),
        ("vision_encoder", "pixel_values", "pixel_values has rank 0",
         {"shape": []}),
        ("vision_encoder", "pixel_values", "pixel_values dim 0 is -1",
         {"shape": [-1, 3, 3, 3]}),
    ]
    for role, name, snippet, change in cases:
        captioner = _static_captioner(tmp_path)
        _mutate_static_arg(captioner, role, name, **change)
        with pytest.raises(ValueError) as excinfo:
            captioner._validate_session_inputs()
        assert snippet in str(excinfo.value), (role, name, str(excinfo.value))

    decoder_cases = [
        ("decoder_model_merged", "use_cache_branch",
         "use_cache_branch has type tensor(int64)", {"arg_type": "tensor(int64)"}),
        ("decoder_model_merged", "past_key_values.0.decoder.key",
         "past_key_values.0.decoder.key dim 1 is 16", {"shape": [1, 16, 0, 64]}),
        ("decoder_model_merged", "present.0.decoder.key",
         "present.0.decoder.key dim 1 is 16", {"shape": [1, 16, 2, 64]}),
        ("decoder_model_merged", "logits", "logits dim 2 is 7 (expected 6)",
         {"shape": [1, 1, 7]}),
        ("decoder_model_merged", "inputs_embeds",
         "inputs_embeds dim 2 is 999 (expected 768)", {"shape": [1, 1, 999]}),
    ]
    for role, name, snippet, change in decoder_cases:
        captioner = _static_captioner(tmp_path)
        _mutate_static_arg(captioner, role, name, **change)
        with pytest.raises(ValueError) as excinfo:
            captioner._validate_decoder_contract()
        assert snippet in str(excinfo.value), (role, name, str(excinfo.value))


def test_captioner_generate_validates_tokenizer_encode_and_decode_results(tmp_path):
    from types import SimpleNamespace

    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-tokenizer-contract", layers=1)
    res = build_captioner("fixture-tokenizer-contract", root)
    assert res.kind == "ok", res.reason
    captioner = res.captioner
    assert captioner is not None
    image = Image.new("RGB", (8, 8))

    class _BadTokenizer:
        def __init__(self, encoded: Any = None, decoded: Any = "cap",
                     encode_error: Any = None, decode_error: Any = None):
            self.encoded = encoded
            self.decoded = decoded
            self.encode_error = encode_error
            self.decode_error = decode_error
        def encode(self, text):
            if self.encode_error:
                raise self.encode_error
            return self.encoded
        def decode(self, ids, skip_special_tokens=True):
            if self.decode_error:
                raise self.decode_error
            return self.decoded

    encode_cases = [
        SimpleNamespace(),
        SimpleNamespace(ids="not-list"),
        SimpleNamespace(ids=[1, "2"]),
        SimpleNamespace(ids=[True]),
        SimpleNamespace(ids=[-1]),
        SimpleNamespace(ids=[6]),
        SimpleNamespace(ids=[1.0]),
        SimpleNamespace(ids=[10**100]),
        None,  # encode 自体が raise するケースは下で別テスト
    ]
    for encoded in encode_cases[:-1]:
        captioner.tokenizer = _BadTokenizer(encoded=encoded)
        with pytest.raises(ImportError):
            captioner.generate(image, "describe")

    captioner.tokenizer = _BadTokenizer(
        encode_error=RuntimeError("encode boom\n" + "z" * 1000))
    with pytest.raises(ImportError) as excinfo:
        captioner.generate(image, "describe")
    message = str(excinfo.value)
    assert "RuntimeError: encode boom" in message
    assert "\n" not in message
    assert len(message) < 700

    for decoded in (None, 123, ["cap"]):
        captioner.tokenizer = _BadTokenizer(
            encoded=SimpleNamespace(ids=[4]), decoded=decoded)
        with pytest.raises(ImportError):
            captioner.generate(image, "describe")

    captioner.tokenizer = _BadTokenizer(
        encoded=SimpleNamespace(ids=[4]),
        decode_error=RuntimeError("decode boom"))
    with pytest.raises(ImportError, match="decode failed"):
        captioner.generate(image, "describe")


def test_captioner_rejects_toctou_fifo_and_hardlinked_duplicate_files(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module

    mkfifo = getattr(os, "mkfifo", None)
    if callable(mkfifo):
        model_dir = tmp_path / "model-toctou"
        model_dir.mkdir()
        preprocessor = model_dir / "preprocessor_config.json"
        preprocessor.write_text('{"resample": 3}', encoding="utf-8")
        original_open = os.open

        def _replace_before_open(path, flags):
            if Path(path) == preprocessor:
                preprocessor.unlink()
                mkfifo(preprocessor)
            return original_open(path, flags)

        monkeypatch.setattr(captioner_module.os, "open", _replace_before_open)
        assert build_captioner_config(model_dir, {}).resampling == "bilinear"
        monkeypatch.setattr(captioner_module.os, "open", original_open)

    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-hardlink", layers=1)
    hardlink = fixture_dir / "onnx" / "vision_encoder_hardlink.onnx"
    os.link(fixture_dir / "onnx" / "decoder_model_merged_quantized.onnx", hardlink)
    files = _manifest_files(fixture_dir)
    files.pop("onnx/vision_encoder_quantized.onnx")
    files["onnx/vision_encoder_hardlink.onnx"] = "https://example.invalid/hardlink.onnx"
    _rewrite_manifest_files(fixture_dir, files)
    res = build_captioner("fixture-hardlink", root)
    assert res.kind == "error"
    assert res.captioner is None
    assert res.entry is not None and res.model_dir == fixture_dir
    assert "assigns the same file" in (res.reason or "")


def test_captioner_direct_construction_type_limits_and_regular_files(tmp_path):
    from tagger_engine import core as core_module

    with pytest.raises(ValueError, match="model_dir must be a pathlib.Path"):
        CaptionerConfig(model_dir="not-a-path")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="model_config must be an object"):
        build_captioner_config(tmp_path, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="model_dir must be a pathlib.Path"):
        build_captioner_config("not-a-path", {})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be a CaptionerConfig"):
        Florence2Captioner(object())  # type: ignore[arg-type]

    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-direct-contract", layers=1)
    manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg = build_captioner_config(fixture_dir, manifest)
    direct = Florence2Captioner(cfg, intra_op_num_threads=10**9)
    expected_threads = min(10**9, os.cpu_count() or 32)
    assert core_module._normalize_onnx_threads(10**9) == expected_threads
    for session in (direct.vision_encoder, direct.embed_tokens,
                    direct.encoder_model, direct.decoder_model_merged):
        assert session.get_session_options().intra_op_num_threads == expected_threads

    mkfifo = getattr(os, "mkfifo", None)
    if callable(mkfifo):
        fifo_model = fixture_dir / "onnx" / "vision_fifo.onnx"
        mkfifo(fifo_model)
        try:
            with pytest.raises(ValueError, match="model file must be a regular file"):
                Florence2Captioner(cfg, model_files={"vision_encoder": fifo_model})
        finally:
            fifo_model.unlink()
        fifo_tokenizer = fixture_dir / "fifo_tokenizer.json"
        mkfifo(fifo_tokenizer)
        try:
            with pytest.raises(ValueError, match="tokenizer path must be a regular file"):
                Florence2Captioner(cfg, tokenizer_path=fifo_tokenizer)
        finally:
            fifo_tokenizer.unlink()
    null_device = Path("/dev/null")
    if null_device.exists():
        dev_tokenizer = fixture_dir / "dev_tokenizer.json"
        dev_tokenizer.symlink_to(null_device)
        try:
            with pytest.raises(ValueError, match="tokenizer path must be a regular file"):
                Florence2Captioner(cfg, tokenizer_path=dev_tokenizer)
        finally:
            dev_tokenizer.unlink()


def test_package_import_does_not_load_captioner_dependencies(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys\nimport tagger_engine\nprint('tokenizers' in sys.modules, 'onnxruntime' in sys.modules)\n"],
        cwd=str(tmp_path), env=env, capture_output=True, text=True,
        encoding="utf-8", timeout=120, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("False False")


def test_captioner_config_tasks_are_frozen_and_hashable(tmp_path):
    import dataclasses

    cfg = CaptionerConfig(model_dir=tmp_path, tasks={"CAPTION": "describe"})
    assert isinstance(cfg.tasks, dict)
    assert cfg.tasks == {"CAPTION": "describe"}
    assert json.dumps(cfg.tasks) == '{"CAPTION": "describe"}'
    assert dataclasses.asdict(cfg)["tasks"] == {"CAPTION": "describe"}
    same = CaptionerConfig(model_dir=tmp_path, tasks={"CAPTION": "describe"})
    assert hash(cfg) == hash(same)
    mutations = (
        lambda: cfg.tasks.__setitem__("CAPTION", "other"),
        lambda: cfg.tasks.update({"A": "B"}),
        lambda: cfg.tasks.pop("CAPTION"),
        lambda: cfg.tasks.clear(),
    )
    for mutate in mutations:
        with pytest.raises(TypeError):
            mutate()
    assert cfg.tasks == {"CAPTION": "describe"}


def test_captioner_static_contract_rejects_negative_dims_at_unconstrained_positions(tmp_path):
    input_cases = [
        ("embed_tokens", "input_ids", [1, -1],
         "input_ids dim 1 is -1 (expected non-negative)"),
        ("encoder_model", "inputs_embeds", [1, -1, 768],
         "inputs_embeds dim 1 is -1 (expected non-negative)"),
        ("encoder_model", "attention_mask", [1, -1],
         "attention_mask dim 1 is -1 (expected non-negative)"),
    ]
    for role, name, shape, snippet in input_cases:
        captioner = _static_captioner(tmp_path)
        _mutate_static_arg(captioner, role, name, shape=shape)
        with pytest.raises(ValueError) as excinfo:
            captioner._validate_session_inputs()
        assert snippet in str(excinfo.value), (role, name, str(excinfo.value))
    decoder_cases = [
        ("decoder_model_merged", "inputs_embeds", [1, -1, 768],
         "inputs_embeds dim 1 is -1 (expected non-negative)"),
        ("decoder_model_merged", "present.0.decoder.key", [1, 12, -1, 64],
         "present.0.decoder.key dim 2 is -1 (expected non-negative)"),
    ]
    for role, name, shape, snippet in decoder_cases:
        captioner = _static_captioner(tmp_path)
        _mutate_static_arg(captioner, role, name, shape=shape)
        with pytest.raises(ValueError) as excinfo:
            captioner._validate_decoder_contract()
        assert snippet in str(excinfo.value), (role, name, str(excinfo.value))


def test_captioner_generate_rejects_decoder_logits_shape_mismatches(tmp_path):
    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-greedy-guard", layers=1)
    built = build_captioner("fixture-greedy-guard", root)
    assert built.kind == "ok", built.reason
    captioner = built.captioner
    assert captioner is not None

    class _FixedDecoder:
        def __init__(self, logits):
            self.logits = logits

        def run(self, names, feed):
            return [self.logits]

    image = Image.new("RGB", (8, 8))
    shapes = ((1, 1, 5), (1, 1, 10), (2, 1, 6), (1, 2, 6), (1, 0, 6))
    for shape in shapes:
        captioner.decoder_model_merged = _FixedDecoder(
            np.zeros(shape, dtype=np.float32))
        with pytest.raises(ImportError, match="invalid shape"):
            captioner.generate(image, "describe")


def test_captioner_diagnostics_bound_dynamic_exception_type_and_logs(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module

    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-dyn-exc", layers=1)
    long_error = type("E" * 5000, (RuntimeError,), {})

    class _LongNameTokenizer:
        from_file = staticmethod(
            lambda _path: (_ for _ in ()).throw(
                long_error("detail\n" + "z" * 5000)))

    monkeypatch.setattr(captioner_module, "_load_tokenizer_class", lambda: _LongNameTokenizer)
    res = build_captioner("fixture-dyn-exc", root)
    assert res.kind == "error"
    reason = res.reason or ""
    assert "\n" not in reason and "\r" not in reason
    assert len(reason) < 800
    assert "..." in reason

    class _BadStrError(RuntimeError):
        def __str__(self):
            raise RuntimeError("__str__ failed")

    class _BadStrTokenizer:
        from_file = staticmethod(
            lambda _path: (_ for _ in ()).throw(_BadStrError()))

    monkeypatch.setattr(captioner_module, "_load_tokenizer_class", lambda: _BadStrTokenizer)
    res = build_captioner("fixture-dyn-exc", root)
    assert res.kind == "error"
    assert "_BadStrError" in (res.reason or "")
    assert "<unprintable>" in (res.reason or "")

    messages: list[str] = []
    monkeypatch.setattr(
        captioner_module, "log_dbg",
        lambda message, *args, **kwargs: messages.append(str(message)))
    model_dir = tmp_path / "preproc"
    model_dir.mkdir()
    (model_dir / "preprocessor_config.json").write_text(
        json.dumps({"resample": "r" * 2000 + "\n" + "s" * 2000}), encoding="utf-8")
    assert captioner_module._read_preprocessor_resampling(model_dir) == "bilinear"
    assert messages
    assert all(len(message) < 400 for message in messages)
    assert all("\n" not in message and "\r" not in message for message in messages)


def test_build_captioner_rejects_invalid_roots_without_raising(tmp_path):
    res = build_captioner("anything", None)
    assert res.kind == "error"
    assert res.entry is None and res.model_dir is None
    assert len(res.reason or "") < 500
    res = build_captioner("anything", tmp_path, resource_root=object())
    assert res.kind == "error"
    assert res.entry is None and res.model_dir is None
    assert len(res.reason or "") < 500


def test_build_captioner_manifest_non_regular_file_is_error_not_missing(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-nonregular", layers=1)
    target = fixture_dir / "onnx" / "vision_encoder_quantized.onnx"
    target.unlink()
    target.mkdir()
    res = build_captioner("fixture-nonregular", root)
    assert res.kind == "error"
    assert res.entry is not None and res.model_dir == fixture_dir
    assert "must be a regular file" in (res.reason or "")
    target.rmdir()
    res = build_captioner("fixture-nonregular", root)
    assert res.kind == "missing"


def test_captioner_direct_argument_types_and_tokenizer_duplicate(tmp_path):
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-direct-args", layers=1)
    manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg = build_captioner_config(fixture_dir, manifest)
    decoder_path = fixture_dir / "onnx" / "decoder_model_merged_quantized.onnx"
    with pytest.raises(ValueError, match="same file"):
        Florence2Captioner(cfg, tokenizer_path=decoder_path)
    hardlink = fixture_dir / "tokenizer_hardlink.json"
    os.link(decoder_path, hardlink)
    try:
        with pytest.raises(ValueError, match="same file"):
            Florence2Captioner(cfg, tokenizer_path=hardlink)
    finally:
        hardlink.unlink()
    with pytest.raises(ValueError, match="get_string must be callable"):
        Florence2Captioner(cfg, get_string=cast(Any, "not-callable"))
    with pytest.raises(ValueError, match="base_dir must be a path"):
        Florence2Captioner(cfg, base_dir=cast(Any, object()))
    with pytest.raises(ValueError, match="must be a mapping"):
        Florence2Captioner(cfg, model_files=cast(Any, ["vision_encoder"]))
    with pytest.raises(ValueError, match=r"model_files\[vision_encoder\] must be a path"):
        Florence2Captioner(
            cfg, model_files=cast(Any, {"vision_encoder": 123}))
    with pytest.raises(ValueError, match="tokenizer_path must be a path"):
        Florence2Captioner(cfg, tokenizer_path=cast(Any, 123))


def test_ort_module_complete_handles_non_modules_raising_attrs_and_duck_typing(monkeypatch):
    import types

    from tagger_engine import providers as prov

    class _RaisingAttrs:
        def __getattr__(self, name):
            raise RuntimeError(f"attribute failure: {name}")

    class _DuckOrt:
        InferenceSession = staticmethod(lambda *args, **kwargs: None)
        SessionOptions = staticmethod(lambda: None)
        get_available_providers = staticmethod(list)

    assert prov._ort_module_complete(None) is False
    assert prov._ort_module_complete(object()) is False
    assert prov._ort_module_complete(_RaisingAttrs()) is False
    assert prov._ort_module_complete(_DuckOrt()) is True
    partial = types.ModuleType("onnxruntime")
    cast(Any, partial).InferenceSession = lambda *args, **kwargs: None
    assert prov._ort_module_complete(partial) is False

    original = sys.modules.pop("onnxruntime", None)
    try:
        monkeypatch.setattr(prov, "_ort_cache", None)
        sys.modules["onnxruntime"] = cast(Any, _RaisingAttrs())
        assert prov._load_ort() is None
        assert prov._ort_cache is None
        sys.modules["onnxruntime"] = cast(Any, _DuckOrt())
        assert prov._load_ort() is not None
        assert prov._ort_cache is not None
    finally:
        sys.modules.pop("onnxruntime", None)
        if original is not None:
            sys.modules["onnxruntime"] = original


def test_captioner_vocab_size_cap_and_large_int_diagnostics(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module

    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-huge-vocab", layers=1)
    manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg = build_captioner_config(fixture_dir, manifest)

    class _HugeTokenizer:
        def encode(self, text):
            return type("_E", (), {"ids": [1]})()

        def decode(self, ids, skip_special_tokens=True):
            return "cap"

        def get_vocab_size(self):
            return 10**5000

    class _HugeVocabClass:
        from_file = staticmethod(lambda path: _HugeTokenizer())

    monkeypatch.setattr(captioner_module, "_load_tokenizer_class", lambda: _HugeVocabClass)
    with pytest.raises(ImportError, match="too large"):
        Florence2Captioner(cfg)
    res = build_captioner("fixture-huge-vocab", root)
    assert res.kind == "error"
    reason = res.reason or ""
    assert "too large" in reason
    assert "Exceeds the limit" not in reason
    assert len(reason) < 800

    static = _static_captioner(tmp_path)
    static._tokenizer_vocab_size = 10**5000
    with pytest.raises(ValueError) as excinfo:
        static._validate_decoder_contract()
    message = str(excinfo.value)
    assert "expected <large>" in message
    assert "Exceeds the limit" not in message
    assert captioner_module._format_dim_value(10**5000) == "<large>"


def test_captioner_inode_zero_is_not_treated_as_duplicate(tmp_path, monkeypatch):
    import stat as stat_module
    from types import SimpleNamespace

    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-inode-zero", layers=1)
    fake_paths = {
        os.path.realpath(path)
        for path in [
            *(fixture_dir / "onnx" / name for name in (
                "vision_encoder_quantized.onnx",
                "embed_tokens_quantized.onnx",
                "encoder_model_quantized.onnx",
                "decoder_model_merged_quantized.onnx",
            )),
            fixture_dir / "tokenizer.json",
        ]
    }
    real_stat = Path.stat

    def _fake_stat(self, *args, **kwargs):
        resolved = os.path.realpath(str(self))
        if resolved in fake_paths:
            return SimpleNamespace(
                st_mode=stat_module.S_IFREG | 0o644,
                st_size=1,
                st_dev=123,
                st_ino=0,
            )
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", _fake_stat)
    res = build_captioner("fixture-inode-zero", root)
    assert res.kind == "ok", res.reason
    assert res.captioner is not None


def test_captioner_argument_validation_precedes_dependencies_and_pathlike(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module

    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-arg-order", layers=1)
    manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg = build_captioner_config(fixture_dir, manifest)

    class _BytesPath:
        def __fspath__(self):
            return b"not-a-str-path"

    class _FalseyGetter:
        def __bool__(self):
            return False

        def __call__(self, section, key, **kwargs):
            return f"USED:{section}:{key}"

    getter = _FalseyGetter()
    direct = Florence2Captioner(cfg, get_string=getter)
    assert direct.get_string is getter

    invalid_cases = [
        ({"model_files": cast(Any, {"vision_encoder": 123})}, "must be a path"),
        ({"model_files": cast(Any, {"vision_encoder": _BytesPath()})}, "must be a path"),
        ({"tokenizer_path": cast(Any, 123)}, "must be a path"),
        ({"tokenizer_path": cast(Any, _BytesPath())}, "must be a path"),
        ({"base_dir": cast(Any, 123)}, "must be a path"),
        ({"base_dir": cast(Any, _BytesPath())}, "must be a path"),
    ]
    for kwargs, message in invalid_cases:
        with pytest.raises(ValueError, match=message):
            Florence2Captioner(cfg, **kwargs)

    monkeypatch.setattr(captioner_module, "_load_tokenizer_class", lambda: None)
    monkeypatch.setattr(captioner_module, "_tokenizer_import_failure", lambda: None)
    monkeypatch.setattr(captioner_module, "_ort_loaded", lambda: False)
    with pytest.raises(ImportError, match="tokenizers"):
        Florence2Captioner(cfg)
    with pytest.raises(ValueError, match="must be a path"):
        Florence2Captioner(cfg, model_files=cast(Any, {"vision_encoder": 123}))
    with pytest.raises(ValueError, match="must be a path"):
        Florence2Captioner(cfg, tokenizer_path=cast(Any, 123))

    res = build_captioner("anything", "")
    assert res.kind == "error"
    assert res.entry is None and res.model_dir is None
    assert "ValueError" in (res.reason or "")
    res = build_captioner("anything", tmp_path, resource_root="")
    assert res.kind == "error"
    res = build_captioner("anything", cast(Any, _BytesPath()))
    assert res.kind == "error"


def test_captioner_static_output_contracts_and_dynamic_sequence_dims(tmp_path):
    input_cases = [
        ("embed_tokens", "input_ids", [1, 1],
         "input_ids dim 1 is 1 (expected dynamic)"),
        ("encoder_model", "inputs_embeds", [1, 2, 768],
         "inputs_embeds dim 1 is 2 (expected dynamic)"),
        ("encoder_model", "attention_mask", [1, 2],
         "attention_mask dim 1 is 2 (expected dynamic)"),
    ]
    for role, name, shape, snippet in input_cases:
        captioner = _static_captioner(tmp_path)
        _mutate_static_arg(captioner, role, name, shape=shape)
        with pytest.raises(ValueError) as excinfo:
            captioner._validate_session_inputs()
        assert snippet in str(excinfo.value), (role, name, str(excinfo.value))

    output_cases = [
        ("embed_tokens", "inputs_embeds", [1, 0, 768],
         "inputs_embeds dim 1 is 0 (expected positive)"),
        ("embed_tokens", "inputs_embeds", [2, "seq", 768],
         "inputs_embeds dim 0 is 2 (expected 1)"),
        ("vision_encoder", "image_features", [1, "seq", 999],
         "image_features dim 2 is 999 (expected 768)"),
        ("encoder_model", "last_hidden_state", [1, 0, 768],
         "last_hidden_state dim 1 is 0 (expected positive)", None),
        ("embed_tokens", "inputs_embeds", [1, "seq", 768],
         "inputs_embeds has type tensor(float16)", "tensor(float16)"),
    ]
    for case in output_cases:
        role, name, shape, snippet = case[:4]
        arg_type = case[4] if len(case) > 4 else None
        captioner = _static_captioner(tmp_path)
        _mutate_static_arg(captioner, role, name, shape=shape, arg_type=arg_type)
        with pytest.raises(ValueError) as excinfo:
            captioner._validate_session_inputs()
        assert snippet in str(excinfo.value), (role, name, str(excinfo.value))

    captioner = _static_captioner(tmp_path)
    captioner.vision_encoder._outputs[0].name = "wrong_output"
    with pytest.raises(ValueError, match="missing required outputs: image_features"):
        captioner._validate_session_inputs()

    decoder_cases = [
        ("decoder_model_merged", "encoder_attention_mask", [1, 2],
         "encoder_attention_mask dim 1 is 2 (expected dynamic)"),
        ("decoder_model_merged", "encoder_hidden_states", [1, 2, 768],
         "encoder_hidden_states dim 1 is 2 (expected dynamic)"),
        ("decoder_model_merged", "inputs_embeds", [1, 2, 768],
         "inputs_embeds dim 1 is 2 (expected 1)"),
        ("decoder_model_merged", "logits", [1, 2, 6],
         "logits dim 1 is 2 (expected 1)"),
        ("decoder_model_merged", "present.0.decoder.key", [1, 12, 2, 64],
         "present.0.decoder.key dim 2 is 2 (expected dynamic)"),
    ]
    for role, name, shape, snippet in decoder_cases:
        captioner = _static_captioner(tmp_path)
        _mutate_static_arg(captioner, role, name, shape=shape)
        with pytest.raises(ValueError) as excinfo:
            captioner._validate_decoder_contract()
        assert snippet in str(excinfo.value), (role, name, str(excinfo.value))

    spec_cases = [
        ("decoder_model_merged", "encoder_hidden_states", "tensor(float16)", None,
         "encoder_hidden_states has type tensor(float16)"),
        ("decoder_model_merged", "encoder_hidden_states", None, [1, "enc", 999],
         "encoder_hidden_states dim 2 is 999 (expected 768)"),
        ("decoder_model_merged", "encoder_attention_mask", "tensor(int32)", None,
         "encoder_attention_mask has type tensor(int32)"),
        ("decoder_model_merged", "logits", "tensor(float16)", None,
         "logits has type tensor(float16)"),
        ("decoder_model_merged", "past_key_values.0.decoder.key", "tensor(float16)",
         None, "past_key_values.0.decoder.key has type tensor(float16)"),
        ("encoder_model", "attention_mask", "tensor(int32)", None,
         "attention_mask has type tensor(int32)"),
    ]
    for role, name, arg_type, shape, snippet in spec_cases:
        captioner = _static_captioner(tmp_path)
        _mutate_static_arg(captioner, role, name, shape=shape, arg_type=arg_type)
        with pytest.raises(ValueError) as excinfo:
            if role == "encoder_model":
                captioner._validate_session_inputs()
            else:
                captioner._validate_decoder_contract()
        assert snippet in str(excinfo.value), (role, name, str(excinfo.value))


def test_captioner_config_hash_ignores_unvalidated_fields_and_supports_pickle(tmp_path):
    import copy
    import pickle

    cfg = CaptionerConfig(
        model_dir=tmp_path, tasks={"A": "a", "B": "b"},
        image_seq_length=cast(Any, ["unvalidated"]),
        bos_token_id=cast(Any, {"x": 1}),
        pad_token_id=cast(Any, [1, 2]))
    other = CaptionerConfig(
        model_dir=tmp_path, tasks={"B": "b", "A": "a"},
        image_seq_length=cast(Any, object()),
        bos_token_id=cast(Any, None), pad_token_id=cast(Any, None))
    assert hash(cfg) == hash(other)
    copied = copy.copy(cfg)
    deep = copy.deepcopy(cfg)
    restored = pickle.loads(pickle.dumps(cfg))
    assert copied == cfg and deep == cfg and restored == cfg
    assert hash(copied) == hash(deep) == hash(restored) == hash(cfg)

    tasks = cast(Any, cfg.tasks)

    def _setitem():
        tasks["C"] = "c"

    def _delitem():
        del tasks["A"]

    def _ior():
        tasks.__ior__({"C": "c"})

    mutations = (
        _setitem,
        _delitem,
        lambda: tasks.update({"C": "c"}),
        lambda: tasks.clear(),
        lambda: tasks.pop("A"),
        lambda: tasks.popitem(),
        lambda: tasks.setdefault("C", "c"),
        _ior,
    )
    for mutate in mutations:
        with pytest.raises(TypeError):
            mutate()
    assert cfg.tasks == {"A": "a", "B": "b"}


def test_captioner_diagnostics_metaclass_and_get_string_are_bounded(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module

    class _ExplodingMeta(type):
        def __getattribute__(cls, name):
            if name == "__name__":
                raise ZeroDivisionError("meta boom")
            return super().__getattribute__(name)

    class _ExplodingNameError(Exception, metaclass=_ExplodingMeta):
        pass

    formatted = captioner_module._format_exception(
        _ExplodingNameError("detail\n" + "x" * 10000))
    assert formatted.startswith("exception: detail")
    assert "\n" not in formatted and len(formatted) < 700
    assert captioner_module._truncate_name("a" * 100) == "a" * 100
    assert captioner_module._truncate_name("a" * 101) == "a" * 97 + "..."
    assert captioner_module._truncate_name("x" * 2_000_000) == "x" * 97 + "..."

    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-meta-exc", layers=1)

    class _MetaTokenizer:
        from_file = staticmethod(
            lambda path: (_ for _ in ()).throw(_ExplodingNameError("boom")))

    monkeypatch.setattr(captioner_module, "_load_tokenizer_class", lambda: _MetaTokenizer)
    res = build_captioner("fixture-meta-exc", root)
    assert res.kind == "error"
    reason = res.reason or ""
    assert "exception: boom" in reason
    assert "\n" not in reason and len(reason) < 800

    class _HugeGetter:
        def __call__(self, section, key, **kwargs):
            return "LOCALIZED\n" + "z" * 10000

    monkeypatch.setattr(captioner_module, "_load_tokenizer_class", lambda: None)
    monkeypatch.setattr(captioner_module, "_tokenizer_import_failure", lambda: None)
    monkeypatch.setattr(captioner_module, "_ort_loaded", lambda: False)
    res = build_captioner("fixture-meta-exc", root, get_string=_HugeGetter())
    assert res.kind == "error"
    reason = res.reason or ""
    assert "LOCALIZED" in reason
    assert "\n" not in reason
    assert len(reason) < 800

    messages: list[str] = []
    monkeypatch.setattr(
        captioner_module, "log_dbg",
        lambda message, *args, **kwargs: messages.append(str(message)))
    monkeypatch.setattr(captioner_module, "_load_tokenizer_class", lambda: _load_real_tok_class())
    res = build_captioner("fixture-meta-exc", root, get_string=_HugeGetter())
    assert res.kind == "ok", res.reason
    assert messages
    assert all("\n" not in message and "\r" not in message for message in messages)
    assert all(len(message) < 700 for message in messages)


def test_captioner_get_string_raising_or_non_string_is_bounded_everywhere(
        tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module

    class _BrokenStr:
        def __str__(self):
            raise RuntimeError("unprintable getter result")

    class _RaisingGetter:
        def __call__(self, section, key, **kwargs):
            raise RuntimeError("getter boom")

    class _BrokenGetter:
        def __call__(self, section, key, **kwargs):
            return _BrokenStr()

    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-getter-boom", layers=1)
    monkeypatch.setattr(captioner_module, "_load_tokenizer_class", lambda: None)
    monkeypatch.setattr(captioner_module, "_tokenizer_import_failure", lambda: None)
    monkeypatch.setattr(captioner_module, "_ort_loaded", lambda: False)

    for getter in (_RaisingGetter(), _BrokenGetter()):
        res = build_captioner("fixture-getter-boom", root, get_string=getter)
        assert res.kind == "error"
        reason = res.reason or ""
        assert "getter boom" not in reason and "RuntimeError" not in reason
        assert "\n" not in reason and "\r" not in reason
        assert len(reason) < 700

    # Direct helper property: any getter outcome stays bounded / single-line.
    getters: list[Any] = [
        _RaisingGetter(), _BrokenGetter(),
        lambda s, k, **kw: "x\ny" + "z" * 10_000,
        lambda s, k, **kw: 12345,
    ]
    for getter in getters:
        text = captioner_module._bounded_localized(
            getter, "CaptionCore", "Key", limit=100)
        assert "\n" not in text and "\r" not in text
        assert len(text) <= 100

    # log_dbg and _preprocess_image paths with a real tokenizer/session.
    messages: list[str] = []
    monkeypatch.setattr(
        captioner_module, "log_dbg",
        lambda message, *args, **kwargs: messages.append(str(message)))
    monkeypatch.setattr(
        captioner_module, "_load_tokenizer_class", lambda: _load_real_tok_class())
    res = build_captioner("fixture-getter-boom", root, get_string=_RaisingGetter())
    assert res.kind == "ok", res.reason
    assert messages
    assert all("\n" not in m and "\r" not in m and len(m) < 700
               for m in messages)
    cap = res.captioner
    assert cap is not None
    monkeypatch.setattr(captioner_module, "ImageOps", None)
    try:
        cap._preprocess_image(object())
    except ImportError as exc:
        assert "Required_Libraries_NotFound" in str(exc)
        assert "\n" not in str(exc) and len(str(exc)) < 700
    else:  # pragma: no cover - ImageOps=None must raise
        raise AssertionError("expected ImportError")


def _load_real_tok_class():
    import tokenizers

    return tokenizers.Tokenizer


def test_captioner_tokenizer_fifo_swap_is_rejected_without_blocking(tmp_path, monkeypatch):
    from tagger_engine import captioner as captioner_module

    mkfifo = getattr(os, "mkfifo", None)
    if not callable(mkfifo):
        return
    root = tmp_path / "models"
    fixture_dir = _write_captioner_fixture(root, "fixture-tok-fifo-race", layers=1)
    manifest = json.loads((fixture_dir / "model_config.json").read_text(encoding="utf-8"))
    cfg = build_captioner_config(fixture_dir, manifest)
    tokenizer_file = fixture_dir / "tokenizer.json"
    original_open = os.open
    swapped = {"done": False}

    def _swap_before_open(path, flags):
        if Path(path) == tokenizer_file and not swapped["done"]:
            swapped["done"] = True
            tokenizer_file.unlink()
            mkfifo(tokenizer_file)
        return original_open(path, flags)

    monkeypatch.setattr(captioner_module.os, "open", _swap_before_open)
    try:
        with pytest.raises(ValueError, match="tokenizer path must be a regular file"):
            Florence2Captioner(cfg)
    finally:
        monkeypatch.setattr(captioner_module.os, "open", original_open)
        if tokenizer_file.exists() or tokenizer_file.is_fifo():
            tokenizer_file.unlink(missing_ok=True)
