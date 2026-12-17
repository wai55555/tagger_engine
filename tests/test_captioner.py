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
from typing import Any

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


def _captioner_onnx_graphs(layers: int, never_eos: bool) -> dict[str, bytes]:
    """4 セッション分の極小 ONNX を返す。

    vision_encoder / embed_tokens / encoder_model は固定の微小テンソルを返し、
    decoder_model_merged は ``use_cache_branch``（step 0 は False、以後 True）で
    logits を切り替える: step 0 は token 3（"cap"）、step 1 以降は token 2（EOS）。
    ``never_eos=True`` では常に token 3 を返し、max_new_tokens の上限で止まることを
    確かめられる。KV-cache は ``past_key_values.{i}.*`` を入力に取り、
    ``present.{i}.*`` を Identity で返す（decoder_layers 層分を要求）。
    """
    feat = np.array([[[0.25, -0.5]]], dtype=np.float32)
    emb = np.array([[[0.1, 0.2]]], dtype=np.float32)
    enc = np.zeros((1, 2, _HIDDEN), dtype=np.float32)
    shape = np.array([1, 1, 1], dtype=np.int64)
    base = np.zeros((1, 1, 6), dtype=np.float32)
    base[0, 0, 3] = 10.0
    diff = np.zeros((1, 1, 6), dtype=np.float32)
    if not never_eos:
        diff[0, 0, 2] = 20.0
        diff[0, 0, 3] = -20.0

    vision = _onnx_model(
        [_node("Identity", ["feat_const"], ["image_features"], "id_feat")],
        [_tensor_proto("feat_const", [1, 1, _HIDDEN], 1, feat.tobytes())],
        [_value_info("pixel_values", 1,
                     [_dim(1), _dim(3), _dim(_IMAGE_SIZE), _dim(_IMAGE_SIZE)])],
        [_value_info("image_features", 1, [_dim(1), _dim(1), _dim(_HIDDEN)])],
    )
    embed = _onnx_model(
        [_node("Identity", ["emb_const"], ["text_embeds"], "id_emb")],
        [_tensor_proto("emb_const", [1, 1, _HIDDEN], 1, emb.tobytes())],
        [_value_info("input_ids", 7, [_dim(1), _dim(1)])],
        [_value_info("text_embeds", 1, [_dim(1), _dim(1), _dim(_HIDDEN)])],
    )
    encoder = _onnx_model(
        [_node("Identity", ["enc_const"], ["encoder_hidden_states"], "id_enc")],
        [_tensor_proto("enc_const", [1, 2, _HIDDEN], 1, enc.tobytes())],
        [
            _value_info("inputs_embeds", 1, [_dim(1), _dim(2), _dim(_HIDDEN)]),
            _value_info("attention_mask", 7, [_dim(1), _dim(2)]),
        ],
        [_value_info("encoder_hidden_states", 1,
                     [_dim(1), _dim(2), _dim(_HIDDEN)])],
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
        _value_info("encoder_attention_mask", 7, [_dim(1), _dim(2)]),
        _value_info("encoder_hidden_states", 1,
                    [_dim(1), _dim(2), _dim(_HIDDEN)]),
        _value_info("inputs_embeds", 1, [_dim(1), _dim(1), _dim(_HIDDEN)]),
        _value_info("use_cache_branch", 9, [_dim(1)]),
    ]
    dec_outputs = [_value_info("logits", 1, [_dim(1), _dim(1), _dim(6)])]
    for i in range(layers):
        for suffix in ("decoder.key", "decoder.value", "encoder.key", "encoder.value"):
            past_name = f"past_key_values.{i}.{suffix}"
            present_name = f"present.{i}.{suffix}"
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
    custom_files: bool = False,
    omit: str | None = None,
    unsafe_role_name: str | None = None,
    config_extra: dict | None = None,
    preprocessor_resampling=None,
) -> Path:
    d = root / model_id
    d.mkdir(parents=True, exist_ok=True)
    graphs = _captioner_onnx_graphs(layers, never_eos)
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
        "decoder_head_dim": 1,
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
            "d_model": 512,
            "decoder_head_dim": 32,
        },
    })
    assert explicit_head.decoder_head_dim == 32


def test_captioner_config_validation_errors(tmp_path):
    cases = [
        ({"decoder_layers": 0}, "decoder_layers and decoder_attention_heads must be positive"),
        ({"decoder_attention_heads": 0}, "must be positive"),
        ({"decoder_attention_heads": 2, "d_model": 0}, "d_model must be positive"),
        ({"decoder_attention_heads": 2, "d_model": 3}, "divisible by decoder_attention_heads"),
        ({"decoder_head_dim": 0}, "decoder_head_dim must be positive"),
        ({"decoder_head_dim": -4}, "decoder_head_dim must be positive"),
    ]
    for cap, snippet in cases:
        try:
            build_captioner_config(tmp_path, {"captioner": cap})
        except ValueError as e:
            assert snippet in str(e), (cap, str(e))
        else:
            raise AssertionError(f"expected ValueError for {cap}")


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
    assert unsafe.entry is not None
    assert "unsafe captioner file name" in (unsafe.reason or "")


def test_build_captioner_missing_tokenizers_dependency_is_reported(tmp_path):
    from tagger_engine import captioner as captioner_module

    root = tmp_path / "models"
    _write_captioner_fixture(root, "fixture-no-tok-lib")
    original = captioner_module._load_tokenizer_class
    captioner_module._load_tokenizer_class = lambda: None
    try:
        res = build_captioner("fixture-no-tok-lib", root)
    finally:
        captioner_module._load_tokenizer_class = original
    assert res.kind == "error"
    assert res.captioner is None and res.entry is None
    assert res.model_dir is None
    assert "ImportError" in (res.reason or "")
    assert "Required_Libraries_NotFound" in (res.reason or "")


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
