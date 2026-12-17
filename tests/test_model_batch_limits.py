"""Model-declared batch limits, resampling validation and the synthetic ONNX gate.

実モデルの重みはリポジトリに無く CI でも回せないため、実モデル golden のゲートは
存在しない（README の Development に明記）。ここでは合成 ONNX fixture（極小モデル）
で列挙・前処理・既定選択を固定し、既存 config の実効 batch が変わらないことを確かめる。
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import tagger_engine
from tagger_engine import (
    PreparedItem,
    TagResult,
    build_inference_config,
    build_tagger,
    collect_tag_results,
    discover_models,
    iter_tag_results,
    resolve_batch_workers,
)
from tagger_engine.core import Image as _PILImage
from tagger_engine.core import np, resampling_filter

# --- 合成 ONNX fixture の生成（protobuf の wire format を最小限だけ書く） -----------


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


def _node(op: str, inputs: list[str], outputs: list[str], name: str) -> bytes:
    b = b""
    for i in inputs:
        b += _f_bytes(1, i)
    for o in outputs:
        b += _f_bytes(2, o)
    return b + _f_bytes(3, name) + _f_bytes(4, op)


def _spatial_weights(n_tags: int, h: int, w: int, offset: int = 0):
    """空間配置・チャネル順に敏感な Conv 重み（[n_tags, 3, h, w] の決定的な式）。

    全画素に位置ごとに異なる重みを掛けるので、転置・反転・pad 配置・channel_order の
    退行でも出力が変わる（チャネル平均だけに依存する pooling では検出できない）。
    """
    arr = np.zeros((n_tags, 3, h, w), dtype=np.float32)
    for t in range(n_tags):
        for c in range(3):
            for y in range(h):
                for x in range(w):
                    sign = 1.0 if (x + y) % 2 == 0 else -1.0
                    value = (0.05 * ((t + 1 + offset) * (c + 2) + (y + 1) * (x + 2) * sign)
                             + 0.01 * (x - y) + 0.003 * ((y + 1) * (c + 1)))
                    arr[t, c, y, x] = round(value, 4)
    return arr


def _tiny_onnx_bytes(h: int, w: int, n_tags: int, weights) -> bytes:
    """input [batch,3,h,w] float -> Conv(kernel h x w, W) -> Flatten -> scores [batch,n_tags]."""
    w_arr = np.asarray(weights, dtype=np.float32)
    in_dims = [_sym("batch"), _dim(3), _dim(h), _dim(w)]
    out_dims = [_sym("batch"), _dim(n_tags)]
    g = _f_bytes(1, _node("Conv", ["input", "W"], ["conv"], "conv"))
    g += _f_bytes(1, _node("Flatten", ["conv"], ["scores"], "flat"))
    g += _f_bytes(2, "tiny")
    g += _f_bytes(5, _tensor_proto("W", list(w_arr.shape), 1, w_arr.tobytes()))
    g += _f_bytes(11, _value_info("input", 1, in_dims))
    g += _f_bytes(12, _value_info("scores", 1, out_dims))
    # ModelProto: ir_version=8, producer=pytest-synthetic, graph, opset 13
    return (_f_varint(1, 8) + _f_bytes(2, "pytest-synthetic") + _f_bytes(7, g)
            + _f_bytes(8, _f_varint(2, 13)))


def _write_fixture_model(root: Path, dirname: str, model_id: str, inference_cfg: dict,
                         h: int, w: int, weights) -> Path:
    d = root / dirname
    d.mkdir(parents=True, exist_ok=True)
    n_tags = int(weights.shape[0])
    (d / "model.onnx").write_bytes(_tiny_onnx_bytes(h, w, n_tags, weights))
    (d / "selected_tags.csv").write_text(
        "tag_id,name,category\n" + "".join(f"{i},tag{i},0\n" for i in range(n_tags)),
        encoding="utf-8")
    cfg = {
        "model_id": model_id,
        "model_name": f"fixture {model_id}",
        "model_type": "tagger",
        "network": {"files": {"model.onnx": "https://example.invalid/model.onnx"}},
        "inference": inference_cfg,
        "tags_csv": {"format": "simple3col", "file_name": "selected_tags.csv",
                     "default_category": "general"},
        "ui": {"categories": ["general"]},
    }
    (d / "model_config.json").write_text(
        _json_dumps(cfg), encoding="utf-8")
    return d


def _json_dumps(obj) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False)


def _new_image(size, mode="RGB"):
    assert _PILImage is not None
    return _PILImage.new(mode, size)


# 現行 manifest に寄せた構成: pixai v1.0 は bilinear 明示、wd 系は resampling キー省略
# （既定 lanczos）、camie 系は大文字・前後空白付きの有効値 " Box "。
_PIXAI_FIXTURE_INFERENCE = {
    "input_size": 4, "layout": "nchw", "channel_order": "rgb", "rescale_to_unit": True,
    "pad_color_rgb": [0, 0, 0], "resampling": "bilinear", "alpha_background_rgb": [255, 255, 255],
    "normalize_mean": [0.5, 0.5, 0.5], "normalize_std": [0.5, 0.5, 0.5],
    "extra_inputs": [], "output_name": "scores", "output_activation": "none",
}
_WD_FIXTURE_INFERENCE = {
    "input_size": 3, "layout": "nhwc", "channel_order": "bgr", "rescale_to_unit": True,
    "pad_color_rgb": [10, 20, 30], "alpha_background_rgb": None,
    "normalize_mean": [0.4, 0.5, 0.6], "normalize_std": [0.2, 0.25, 0.5],
    "extra_inputs": [], "output_name": "scores", "output_activation": "none",
}
_CAMIE_FIXTURE_INFERENCE = {
    "input_size": 3, "layout": "nchw", "channel_order": "rgb", "rescale_to_unit": True,
    "pad_color_rgb": [5, 10, 15], "resampling": " Box ", "alpha_background_rgb": None,
    "normalize_mean": [0.5, 0.5, 0.5], "normalize_std": [0.5, 0.5, 0.5],
    "extra_inputs": [], "output_name": "scores", "output_activation": "none",
}


def _fixture_weights(n_tags: int, size: int, offset: int = 0):
    return _spatial_weights(n_tags, size, size, offset=offset)


def _build_fixture_root(tmp_path: Path) -> Path:
    root = tmp_path / "models"
    _write_fixture_model(root, "pixai-tagger-v1.0", "pixai-tagger-v1.0",
                         _PIXAI_FIXTURE_INFERENCE, 4, 4, _fixture_weights(2, 4))
    _write_fixture_model(root, "wd14_convnextv2", "wd14_convnextv2",
                         _WD_FIXTURE_INFERENCE, 3, 3, _fixture_weights(2, 3, offset=3))
    _write_fixture_model(root, "camie_tagger_v2", "camie_tagger_v2",
                         _CAMIE_FIXTURE_INFERENCE, 3, 3, _fixture_weights(2, 3, offset=7))
    # manual_download で必須ファイル欠落 → 一覧に出ない（列挙の挙動固定）。
    hidden = root / "manual_hidden"
    hidden.mkdir()
    (hidden / "model_config.json").write_text(_json_dumps({
        "model_id": "manual_hidden", "model_type": "tagger", "manual_download": True,
        "network": {"files": {"model.onnx": "https://example.invalid/model.onnx"}},
    }), encoding="utf-8")
    return root


def _make_images(tmp_path: Path) -> tuple[Path, Path]:
    out = tmp_path / "imgs"
    out.mkdir()
    im1 = out / "rgb_tiny.png"
    img = _new_image((3, 2), "RGB")
    pixels = [[(10, 20, 30), (200, 100, 50), (0, 255, 128)],
              [(77, 0, 255), (123, 45, 67), (250, 240, 230)]]
    for y in range(2):
        for x in range(3):
            img.putpixel((x, y), pixels[y][x])
    img.save(im1)
    im2 = out / "rgba_tiny.png"
    img2 = _new_image((4, 3), "RGBA")
    for y in range(3):
        for x in range(4):
            img2.putpixel((x, y), ((x * 60) % 256, (y * 90) % 256,
                                   (x * 37 + y * 53) % 256,
                                   255 if (x + y) % 3 else 128))
    img2.save(im2)
    return im1, im2


# --- model_config の新キー: inference.max_batch ------------------------------------


def test_build_inference_config_parses_max_batch_and_keeps_missing_key_unchanged():
    # キー無し: 既存 config は上限なし（空タプル）・非対応理由なし。
    cfg = build_inference_config({"inference": {"input_size": 1008}})
    assert cfg.max_batch == ()
    assert cfg.unsupported_reason is None

    scalar = build_inference_config({"inference": {"max_batch": 3}})
    assert scalar.max_batch == (("cpu", 3), ("gpu", 3))
    assert scalar.unsupported_reason is None

    per_class = build_inference_config(
        {"inference": {"max_batch": {"gpu": 2, "cpu": 1}}})
    assert per_class.max_batch == (("cpu", 1), ("gpu", 2))
    assert per_class.unsupported_reason is None

    partial = build_inference_config({"inference": {"max_batch": {"gpu": 2}}})
    assert partial.max_batch == (("gpu", 2),)
    assert partial.unsupported_reason is None

    empty = build_inference_config({"inference": {"max_batch": {}}})
    assert empty.max_batch == ()
    assert empty.unsupported_reason is None

    # キー省略と明示的な null は区別する: 省略は上限なし、null は不正。
    absent = build_inference_config({"inference": {"input_size": 1008}})
    assert absent.max_batch == ()
    assert absent.unsupported_reason is None
    explicit_null = build_inference_config({"inference": {"max_batch": None}})
    assert explicit_null.max_batch == ()
    assert explicit_null.unsupported_reason == (
        'inference.max_batch が正の整数または {"gpu": n, "cpu": n} ではありません')


def test_build_inference_config_rejects_invalid_max_batch():
    expected_reason = 'inference.max_batch が正の整数または {"gpu": n, "cpu": n} ではありません'
    for bad in (None, True, False, 0, -1, 1.5, "2", {"tpu": 2}, {"gpu": True},
                {"gpu": None}, {"gpu": 0}, {"gpu": -2}, {"gpu": 1.5}, [2]):
        cfg = build_inference_config({"inference": {"max_batch": bad}})
        assert cfg.max_batch == (), bad
        assert cfg.unsupported_reason == expected_reason, bad


# --- resampling 列挙値の検証 -------------------------------------------------------


def test_resampling_values_validated_against_the_shared_enumeration():
    for name in ("nearest", "bilinear", "bicubic", "lanczos", "box", "hamming"):
        cfg = build_inference_config({"inference": {"resampling": name}})
        assert cfg.resampling == name
        assert cfg.unsupported_reason is None
    # 大文字・前後空白は正規化して検証するが、保持する値は従来どおり設定の生の
    # 文字列のまま（有効値の挙動を変えない）。実効フィルタは同じものになる。
    for raw, filter_name in ((" BiCuBiC ", "BICUBIC"), ("\tHAMMING\n", "HAMMING"),
                             (" Box ", "BOX")):
        cfg = build_inference_config({"inference": {"resampling": raw}})
        assert cfg.resampling == raw, raw
        assert cfg.unsupported_reason is None
        assert resampling_filter(cfg.resampling).name == filter_name
    # キー省略は従来どおり lanczos で非対応なし。
    cfg = build_inference_config({"inference": {}})
    assert cfg.resampling == "lanczos"
    assert cfg.unsupported_reason is None
    # 未知値・非文字列は黙って lanczos に倒さず理由を残す。
    for bad in ("bogus", "", "lanczos2", "nearest2", None, 5, ["bicubic"]):
        cfg = build_inference_config({"inference": {"resampling": bad}})
        assert cfg.resampling == "lanczos", bad
        assert cfg.unsupported_reason == "inference.resampling が未知の値です", bad
    # 公開の resampling_filter は従来どおり（未知は既定へ倒す）で、表は共有。
    assert resampling_filter(" BOX ").name == "BOX"
    assert resampling_filter("hamming").name == "HAMMING"
    assert resampling_filter("unknown-resampling-name").name == "LANCZOS"
    assert resampling_filter("unknown-resampling-name", default="bilinear").name == "BILINEAR"


# --- 自動値・明示設定の両方へ効く上限 --------------------------------------------


def test_resolve_batch_workers_applies_max_batch_to_auto_and_explicit_values():
    # 上限なしは従来どおり（既定選択のゲートも兼ねる）。
    assert resolve_batch_workers(provider_class="gpu", input_size=448, batch_setting=0,
                                 workers_setting=0, logical_cores=16) == (16, 4)
    assert resolve_batch_workers(provider_class="gpu", input_size=1008, batch_setting=0,
                                 workers_setting=0, logical_cores=16) == (4, 4)
    assert resolve_batch_workers(provider_class="cpu", input_size=448, batch_setting=0,
                                 workers_setting=0, logical_cores=16) == (4, 2)

    # 自動値が上限を超える場合は切り下げ、workers は変えない。
    assert resolve_batch_workers(provider_class="gpu", input_size=1008, batch_setting=0,
                                 workers_setting=0, logical_cores=16, max_batch=2) == (2, 4)
    assert resolve_batch_workers(provider_class="cpu", input_size=448, batch_setting=0,
                                 workers_setting=0, logical_cores=16, max_batch=1) == (1, 2)
    # 明示設定が上限を超えた場合も拒否せず上限へ切り下げる。
    assert resolve_batch_workers(provider_class="gpu", input_size=1008, batch_setting=8,
                                 workers_setting=0, logical_cores=16, max_batch=2) == (2, 4)
    assert resolve_batch_workers(provider_class="cpu", input_size=448, batch_setting=8,
                                 workers_setting=0, logical_cores=16, max_batch=1) == (1, 2)
    # 上限以下の明示設定はそのまま。
    assert resolve_batch_workers(provider_class="gpu", input_size=1008, batch_setting=1,
                                 workers_setting=0, logical_cores=16, max_batch=2) == (1, 4)
    # 不正な max_batch は無視（従来値）として扱う。
    bad_values: list = [0, -3, True, "2", None]
    for bad in bad_values:
        assert resolve_batch_workers(provider_class="cpu", input_size=448, batch_setting=0,
                                     workers_setting=0, logical_cores=16,
                                     max_batch=bad) == (4, 2)


class _FakePipelineTagger:
    """パイプライン経路のインターフェースだけを持つフェイク（推論は記録のみ）。"""

    def __init__(self, *, provider: str = "CPUExecutionProvider", input_size: int = 1008,
                 max_batch=(), input_batch_dim=None):
        self.session = object()
        self.inference_config = SimpleNamespace(
            input_size=input_size, extra_inputs=(), max_batch=max_batch)
        self.tags = [SimpleNamespace(name="tag0", category=0)]
        self.tag_meta_lookup = {}
        self.effective_provider = provider
        self.input_batch_dim = input_batch_dim
        self.unsupported_reason = None
        self.batch_sizes: list[int] = []

    def prepare_one(self, image_path):
        item = PreparedItem()
        item.tensor = np.zeros((3, 2, 2), dtype=np.float32)
        item.nbytes = int(item.tensor.nbytes)
        return item

    def infer_prepared(self, prepared_list, thresholds=None, max_tags=None, stats=None):
        self.batch_sizes.append(len(prepared_list))
        return [TagResult() for _ in prepared_list]

    def infer_prepared_scores(self, prepared_list):
        return np.zeros((len(prepared_list), 1), dtype=np.float64)


def test_pipeline_applies_declared_max_batch_to_auto_and_explicit_settings(tmp_path):
    images = [tmp_path / f"img{index}.webp" for index in range(4)]
    mexes_declaration = (("cpu", 1), ("gpu", 2))  # README の宣言例と同じ上限

    # CUDA (gpu class): auto は 4 ではなく 2、明示 4 も 2 へ切り下げ。
    auto = _FakePipelineTagger(provider="CUDAExecutionProvider",
                               max_batch=mexes_declaration)
    collected = collect_tag_results(auto, images, batch_setting=0, workers_setting=1)
    assert collected.effective_batch == 2
    assert auto.batch_sizes == [2, 2]

    explicit = _FakePipelineTagger(provider="CUDAExecutionProvider",
                                   max_batch=mexes_declaration)
    stats: dict = {}
    collected = collect_tag_results(explicit, images, batch_setting=4,
                                    workers_setting=1, stats=stats)
    assert collected.effective_batch == 2
    assert explicit.batch_sizes == [2, 2]
    assert stats["final_cap"] == 2

    # CPU (cpu class): auto は 4 ではなく 1、明示 8 も 1 へ切り下げ。
    cpu_auto = _FakePipelineTagger(provider="CPUExecutionProvider",
                                   max_batch=mexes_declaration)
    assert collect_tag_results(cpu_auto, images, batch_setting=0,
                               workers_setting=1).effective_batch == 1
    assert cpu_auto.batch_sizes == [1, 1, 1, 1]

    cpu_explicit = _FakePipelineTagger(provider="CPUExecutionProvider",
                                       max_batch=mexes_declaration)
    assert collect_tag_results(cpu_explicit, images, batch_setting=8,
                               workers_setting=1).effective_batch == 1

    # ストリーミング入口も同じ上限で動く（stats の final_cap で確認）。
    stream_stats: dict = {}
    streamed = _FakePipelineTagger(provider="CUDAExecutionProvider",
                                   max_batch=mexes_declaration)
    items = list(iter_tag_results(streamed, images, batch_setting=8,
                                  workers_setting=1, stats=stream_stats))
    assert len(items) == len(images)
    assert stream_stats["final_cap"] == 2
    assert all(size <= 2 for size in streamed.batch_sizes)


def test_existing_models_without_max_batch_keep_their_effective_batch(tmp_path):
    images = [tmp_path / f"img{index}.webp" for index in range(4)]
    # キーが無い既存 config（max_batch 空タプル）: CPU の自動値 4・明示 8 はそのまま。
    tagger = _FakePipelineTagger(provider="CPUExecutionProvider", input_size=448,
                                 max_batch=())
    assert collect_tag_results(tagger, images, batch_setting=0,
                               workers_setting=1).effective_batch == 4
    explicit = _FakePipelineTagger(provider="CPUExecutionProvider", input_size=448,
                                   max_batch=())
    assert collect_tag_results(explicit, images, batch_setting=8,
                               workers_setting=1).effective_batch == 8
    # GPU クラス・大きい入力の自動値 4 もそのまま。
    gpu = _FakePipelineTagger(provider="CUDAExecutionProvider", input_size=1008,
                              max_batch=())
    assert collect_tag_results(gpu, [], batch_setting=0,
                               workers_setting=1).effective_batch == 4
    # ONNX の固定バッチ次元があるモデルは、その次元が実効バッチ（従来どおり）。
    fixed = _FakePipelineTagger(provider="CUDAExecutionProvider", input_size=1008,
                                max_batch=(("gpu", 2),), input_batch_dim=4)
    assert collect_tag_results(fixed, [], batch_setting=0,
                               workers_setting=1).effective_batch == 4


# --- 合成 ONNX fixture のゲート（列挙・既定選択・前処理） -------------------------


def test_synthetic_onnx_fixture_enumeration_and_default_selection(tmp_path):
    root = _build_fixture_root(tmp_path)
    entries = discover_models([root], root / "pixai-tagger-v0.9",
                              include_missing_pixai=False)
    # 表示順は現行の既定順のまま（先頭 = pixai-tagger-v1.0）。manual_download は出ない。
    assert [entry.model_id for entry in entries] == [
        "pixai-tagger-v1.0", "camie_tagger_v2", "wd14_convnextv2"]
    assert entries[0].model_id == "pixai-tagger-v1.0"
    assert entries[0].model_dir.name == "pixai-tagger-v1.0"
    assert entries[0].config["inference"]["resampling"] == "bilinear"

    # 未知 ID は後退なしでは unknown_model（既定選択のフォールバック契約）。
    unknown = build_tagger("no-such-model", root, device="cpu")
    assert unknown.kind == "unknown_model"
    assert unknown.tagger is None and unknown.entry is None
    assert "unknown model_id: no-such-model" in (unknown.reason or "")

    # 既定の自動値（table/formula）も固定する。
    assert tagger_engine.auto_batch_value("gpu", 448) == 16
    assert tagger_engine.auto_batch_value("gpu", 1008) == 4
    assert tagger_engine.auto_batch_value("cpu", 448) == 4
    assert tagger_engine.auto_batch_value("cpu", 1008) == 4
    assert tagger_engine.auto_workers_value("gpu", logical_cores=16) == 4
    assert tagger_engine.auto_workers_value("cpu", logical_cores=16) == 2


def test_synthetic_onnx_fixture_preprocessing_golden(tmp_path):
    """空間配置に敏感な Conv fixture で前処理出力を固定する。

    現行 manifest に寄せた 3 構成: pixai v1.0 は bilinear 明示、wd 系は resampling
    キー省略（既定 lanczos）、camie 系は大文字・前後空白付きの有効値 " Box "。
    """
    root = _build_fixture_root(tmp_path)
    im_rgb, im_rgba = _make_images(tmp_path)

    # pixai-tagger-v1.0 相当の config（nchw/rgb/bilinear/rescale/normalize/alpha 合成）。
    built = build_tagger("pixai-tagger-v1.0", root, device="cpu")
    assert built.kind == "ok", built.reason
    assert built.tagger is not None
    tagger = built.tagger
    assert tagger.effective_provider == "CPUExecutionProvider"
    assert tagger.input_batch_dim is None
    assert tagger.unsupported_reason is None
    cfg = tagger.inference_config
    assert (cfg.input_size, cfg.layout, cfg.channel_order, cfg.resampling) == (
        4, "nchw", "rgb", "bilinear")
    assert cfg.max_batch == ()
    for path, expected in (
        (im_rgb, [-4.441905975341797, -6.622297286987305]),
        (im_rgba, [-5.184407711029053, -7.027937412261963]),
    ):
        prepared = tagger.prepare_one(path)
        assert prepared.error_kind is None
        row = np.asarray(tagger.infer_prepared_scores([prepared]), dtype=np.float64)[0]
        assert np.allclose(row, np.asarray(expected, dtype=np.float64),
                           atol=1e-5, rtol=0), (path.name, row)

    # wd 系相当の config（nhwc/bgr、resampling キー省略 → 既定 lanczos、別 mean・std）。
    built_wd = build_tagger("wd14_convnextv2", root, device="cpu")
    assert built_wd.kind == "ok", built_wd.reason
    assert built_wd.tagger is not None
    tagger_wd = built_wd.tagger
    cfg_wd = tagger_wd.inference_config
    assert (cfg_wd.input_size, cfg_wd.layout, cfg_wd.channel_order,
            cfg_wd.resampling) == (3, "nhwc", "bgr", "lanczos")
    prepared = tagger_wd.prepare_one(im_rgb)
    assert prepared.error_kind is None
    row = np.asarray(tagger_wd.infer_prepared_scores([prepared]), dtype=np.float64)[0]
    assert np.allclose(row, np.asarray([-11.239145278930664, -13.686596870422363],
                                       dtype=np.float64), atol=1e-5, rtol=0), row

    # camie 系相当の config（大文字・前後空白付き " Box " は生値のまま保持し box で前処理）。
    built_camie = build_tagger("camie_tagger_v2", root, device="cpu")
    assert built_camie.kind == "ok", built_camie.reason
    assert built_camie.tagger is not None
    tagger_camie = built_camie.tagger
    cfg_camie = tagger_camie.inference_config
    assert cfg_camie.resampling == " Box "
    assert resampling_filter(cfg_camie.resampling).name == "BOX"
    prepared = tagger_camie.prepare_one(im_rgb)
    assert prepared.error_kind is None
    row = np.asarray(tagger_camie.infer_prepared_scores([prepared]), dtype=np.float64)[0]
    assert np.allclose(row, np.asarray([-14.388408660888672, -15.834486961364746],
                                       dtype=np.float64), atol=1e-5, rtol=0), row


def test_unknown_resampling_reaches_build_tagger_as_unsupported(tmp_path):
    root = tmp_path / "models"
    bad_inference = dict(_PIXAI_FIXTURE_INFERENCE)
    bad_inference["resampling"] = "bogus-resampler"
    d = _write_fixture_model(root, "pixai-tagger-v1.0", "pixai-tagger-v1.0",
                             bad_inference, 4, 4, _fixture_weights(2, 4))
    # 合成 fixture のモデルファイルも置く（config 検証の先で非対応として返る）。
    built = build_tagger("pixai-tagger-v1.0", root, device="cpu")
    assert d.is_dir()
    assert built.kind == "unsupported"
    assert built.tagger is not None
    assert built.tagger.unsupported_reason == "inference.resampling が未知の値です"
    assert built.reason == "inference.resampling が未知の値です"
    assert built.tagger.inference_config.resampling == "lanczos"


# --- 現行 noaione 版 config の挙動不変（補足ゲート） -------------------------------


def test_existing_manifest_and_defaults_are_pinned_without_a_cap_key():
    """現行 v1.0 ONNX の manifest 相当・InferenceConfig 既定値が不変であることを固定する。"""
    from tagger_engine.core import InferenceConfig
    from tagger_engine.registry import _MODEL_DISPLAY_ORDER

    # 既定値（新フィールド max_batch だけが空タプルで追加）。
    default = InferenceConfig()
    assert (
        default.input_size, default.layout, default.channel_order,
        default.rescale_to_unit, default.pad_color_rgb,
        default.normalize_mean, default.normalize_std, default.extra_inputs,
        default.output_name_hint, default.output_activation,
        default.tags_csv_format, default.resampling,
        default.alpha_background_rgb, default.unsupported_reason,
        default.max_batch,
    ) == (
        448, "nchw", "rgb", True, (0, 0, 0),
        (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), (),
        None, "sigmoid", "pixai6col", "lanczos", (255, 255, 255), None, (),
    )

    # 現行の既定モデル PixAI Tagger v1.0 (ONNX) の manifest 相当（キー追加なし）。
    manifest = {
        "model_id": "pixai-tagger-v1.0", "model_type": "tagger",
        "inference": {
            "input_size": 1008, "layout": "nchw", "channel_order": "rgb",
            "rescale_to_unit": True, "pad_color_rgb": [0, 0, 0],
            "resampling": "bilinear", "alpha_background_rgb": [255, 255, 255],
            "normalize_mean": [0.5, 0.5, 0.5], "normalize_std": [0.5, 0.5, 0.5],
            "extra_inputs": [], "output_name": "probs", "output_activation": "none",
        },
        "tags_csv": {"format": "pixai_v1_config", "file_name": "config.json",
                     "default_category": "general"},
    }
    cfg = build_inference_config(manifest)
    assert cfg.unsupported_reason is None
    assert cfg.max_batch == ()
    assert (cfg.input_size, cfg.layout, cfg.channel_order, cfg.resampling,
            cfg.output_name_hint, cfg.output_activation, cfg.tags_csv_format) == (
        1008, "nchw", "rgb", "bilinear", "probs", "none", "pixai_v1_config")
    # resampling キーが無い既存 manifest は従来どおり lanczos で非対応なし。
    no_resampling = build_inference_config({"inference": {"input_size": 448}})
    assert no_resampling.resampling == "lanczos"
    assert no_resampling.unsupported_reason is None
    assert no_resampling.max_batch == ()

    # 列挙・既定選択の表示順（先頭 = pixai-tagger-v1.0）を固定する。
    assert _MODEL_DISPLAY_ORDER == (
        "pixai-tagger-v1.0", "pixai-tagger-v0.9", "wd_eva02_large_v3",
        "oppaioracle_v1_1", "camie_tagger_v2", "cl_tagger_1_02",
        "cl_tagger_v2_01a", "wd14_convnextv2", "wd_eva02_2026_canary",
        "florence2_base_ft",
    )


def test_explicit_batch_clamping_only_applies_to_models_with_a_cap():
    """上限キーが無い config では auto/明示とも従来どおり（64 切り下げも従来どおり）。"""
    # 上限なし: 明示 100 は従来の 64 上限だけが効く（新しい切り下げは起きない）。
    assert resolve_batch_workers(provider_class="gpu", input_size=1008, batch_setting=100,
                                 workers_setting=0, logical_cores=16,
                                 max_batch=None) == (64, 4)
    assert resolve_batch_workers(provider_class="gpu", input_size=1008, batch_setting=100,
                                 workers_setting=0, logical_cores=16,
                                 max_batch=2) == (2, 4)
    assert resolve_batch_workers(provider_class="cpu", input_size=448, batch_setting=100,
                                 workers_setting=0, logical_cores=16,
                                 max_batch=None) == (64, 2)

    # パイプライン: 上限キー無し（max_batch 空タプル）では明示 16/100 がそのまま。
    for requested, expected in ((16, 16), (100, 64)):
        tagger = _FakePipelineTagger(provider="CUDAExecutionProvider", input_size=1008,
                                     max_batch=())
        collected = collect_tag_results(tagger, [], batch_setting=requested,
                                        workers_setting=1)
        assert collected.effective_batch == expected
    # 上限キーあり（gpu=2）のときだけ明示 100 が 2 へ切り下げられる。
    capped = _FakePipelineTagger(provider="CUDAExecutionProvider", input_size=1008,
                                 max_batch=(("gpu", 2),))
    assert collect_tag_results(capped, [], batch_setting=100,
                               workers_setting=1).effective_batch == 2


# --- max_batch の実経路（config → build_tagger → pipeline） ------------------------


def test_declared_max_batch_flows_from_manifest_through_build_tagger_to_pipeline(tmp_path):
    """合成 ONNX fixture の manifest に書いた上限が build_tagger と pipeline まで届く。"""
    root = tmp_path / "models"
    inference = dict(_PIXAI_FIXTURE_INFERENCE)
    inference["max_batch"] = {"gpu": 2, "cpu": 2}
    _write_fixture_model(root, "capped_model", "capped_model", inference,
                         4, 4, _fixture_weights(2, 4))
    built = build_tagger("capped_model", root, device="cpu")
    assert built.kind == "ok", built.reason
    assert built.tagger is not None
    tagger = built.tagger
    assert tagger.effective_provider == "CPUExecutionProvider"
    assert tagger.unsupported_reason is None
    assert tagger.inference_config.max_batch == (("cpu", 2), ("gpu", 2))

    images = []
    for index in range(4):
        img = _new_image((3, 2), "RGB")
        img.putpixel((0, 0), (10 + index, 20 + index, 30 + index))
        path = tmp_path / f"cap_img{index}.png"
        img.save(path)
        images.append(path)

    stats: dict = {}
    collected = collect_tag_results(tagger, images, batch_setting=4,
                                    workers_setting=1, stats=stats)
    assert collected.effective_batch == 2
    assert collected.written == 4 and collected.errors == 0
    assert all(result is not None for result in collected.results)
    assert stats["batch_hist"]["ok"] == {"2": 2}
    assert stats["final_cap"] == 2

    auto_stats: dict = {}
    auto = collect_tag_results(tagger, images, batch_setting=0,
                               workers_setting=1, stats=auto_stats)
    assert auto.effective_batch == 2
    assert auto_stats["batch_hist"]["ok"] == {"2": 2}


def test_gpu_class_cap_applies_to_dml_and_tensorrt_providers(tmp_path):
    """provider 分類 gpu には CUDA だけでなく DirectML・TensorRT も入る。"""
    cfg = build_inference_config(
        {"inference": {"input_size": 1008, "max_batch": {"gpu": 2, "cpu": 1}}})
    assert cfg.max_batch == (("cpu", 1), ("gpu", 2))
    images = [tmp_path / f"gpu{index}.webp" for index in range(4)]
    for provider in ("DmlExecutionProvider", "TensorRTExecutionProvider",
                     "CUDAExecutionProvider"):
        tagger = _FakePipelineTagger(provider=provider, input_size=1008,
                                     max_batch=cfg.max_batch)
        collected = collect_tag_results(tagger, images, batch_setting=4,
                                        workers_setting=1)
        assert collected.effective_batch == 2, provider
        assert tagger.batch_sizes == [2, 2], provider
    # 部分指定（gpu のみ）は cpu 分類に上限を課さない（自動値 4 のまま）。
    gpu_only = build_inference_config({"inference": {"max_batch": {"gpu": 2}}}).max_batch
    assert gpu_only == (("gpu", 2),)
    cpu_uncapped = _FakePipelineTagger(provider="CPUExecutionProvider",
                                       input_size=1008, max_batch=gpu_only)
    assert collect_tag_results(cpu_uncapped, [], batch_setting=0,
                               workers_setting=1).effective_batch == 4


def test_invalid_max_batch_in_manifest_marks_model_unsupported(tmp_path):
    """manifest の不正な max_batch（明示 null を含む）は build_tagger で非対応になる。"""
    expected = 'inference.max_batch が正の整数または {"gpu": n, "cpu": n} ではありません'
    for index, bad in enumerate((None, 0, {"tpu": 2}, {"gpu": None}, {"cuda": 2})):
        root = tmp_path / f"models{index}"
        inference = dict(_PIXAI_FIXTURE_INFERENCE)
        inference["max_batch"] = bad
        _write_fixture_model(root, "bad_model", "bad_model", inference,
                             4, 4, _fixture_weights(2, 4))
        built = build_tagger("bad_model", root, device="cpu")
        assert built.kind == "unsupported", bad
        assert built.tagger is not None
        assert built.tagger.unsupported_reason == expected, bad
        assert built.tagger.inference_config.max_batch == (), bad
