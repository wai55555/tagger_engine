"""Florence-2 captioner: config validation, manifest file resolution and CPU inference.

ImageTaggerGUI の ``src/caption_core.py`` が持っていた captioner 実装
（``CaptionerConfig`` / ``build_captioner_config`` / ``Florence2Captioner``）を
ライブラリ側へ移したもの。画像列の反復・出力ファイル操作・進捗/停止 UI は
利用側の責務のままで、ここは 1 枚単位の入口（``generate``）だけを提供する。

provider は **CPU のみ**（``CPUExecutionProvider`` 固定）。量子化 Florence-2 は
CUDA でも動くが、実測では CPU より遅く VRAM も増え、caption 内容も CPU と
異なる（詳細は README の対応表を参照）。DirectML は未検証。

``tokenizers`` は optional extra（``tagger_engine[captioner]``）で、import 時には
読み込まない。モデル資産は同梱せず、利用側が配置したディレクトリを読む。
"""
from __future__ import annotations

import importlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from .core import (
    DEFAULT_ALPHA_BACKGROUND_RGB,
    Image,
    ImageOps,
    _normalize_np_chw,
    _normalize_onnx_threads,
    flatten_alpha_to_rgb,
    log_dbg,
    make_cpu_session_options,
    np,
    resampling_filter,
)
from .providers import _load_ort
from .registry import ModelEntry, config_mapping, get_model_entry

# captioner の 4 セッション（役割名）。既存アプリの固定配置と同じ順序・同じ既定名。
_CAPTIONER_ROLES: tuple[str, ...] = (
    "vision_encoder",
    "embed_tokens",
    "encoder_model",
    "decoder_model_merged",
)
_DEFAULT_ONNX_NAMES: dict[str, str] = {
    role: f"onnx/{role}_quantized.onnx" for role in _CAPTIONER_ROLES
}
_DEFAULT_TOKENIZER_NAME = "tokenizer.json"


def _default_get_string(section: str, key: str, **kwargs: Any) -> str:
    return str(key)


@dataclass(frozen=True)
class CaptionerConfig:
    model_dir: Path
    image_size: int = 768
    normalize_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    image_seq_length: int = 577
    bos_token_id: int = 0
    eos_token_id: int = 2
    pad_token_id: int = 1
    decoder_start_token_id: int = 2
    max_new_tokens: int = 200
    # Florence-2-base defaults. Custom captioner manifests can override these for
    # decoder graphs with a different KV-cache layout.
    decoder_layers: int = 6
    decoder_attention_heads: int = 12
    decoder_head_dim: int = 64
    tasks: dict[str, str] = field(default_factory=dict)
    default_task: str = "MORE_DETAILED_CAPTION"
    # 配置済み preprocessor_config.json の `resample` から決める補間方式。
    # ファイルが無い場合の既定は Florence2ImageProcessor と同じ BILINEAR。
    resampling: str = "bilinear"


# torchvision / transformers の PILImageResampling と同じ並び。preprocessor_config.json は
# この整数で `resample` を書く。
_PIL_RESAMPLE_NAMES = {
    0: "nearest",
    1: "lanczos",
    2: "bilinear",
    3: "bicubic",
    4: "box",
    5: "hamming",
}


def _read_preprocessor_resampling(model_dir: Path) -> str:
    """配置済み preprocessor_config.json の補間方式を返す。

    Florence-2 の参照実装（Florence2ImageProcessor）の既定は BILINEAR。ファイルが
    無い・読めない・値が想定外の場合はこの既定へ倒す。generation_config.json は
    読まない（max_new_tokens は model_config.json の captioner 節が正本）。
    """
    path = model_dir / "preprocessor_config.json"
    try:
        with path.open(encoding="utf-8") as fp:
            data: Any = json.load(fp)
    except FileNotFoundError:
        log_dbg(f"captioner: {path.name} not found; using BILINEAR resampling (Florence-2 default).")
        return "bilinear"
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as e:
        # UnicodeDecodeError は ValueError であって OSError ではない。json.load() は
        # 解析前にデコードするため、不正な UTF-8 の preprocessor_config.json も
        # ここで捕まえて初期化を落とさない。
        log_dbg(f"captioner: could not read {path.name} ({type(e).__name__}: {e}); using BILINEAR resampling.")
        return "bilinear"

    value = data.get("resample") if isinstance(data, dict) else None
    if isinstance(value, int) and not isinstance(value, bool):
        name = _PIL_RESAMPLE_NAMES.get(value)
        if name is not None:
            return name
    if isinstance(value, str):
        name = value.strip().lower()
        if name.startswith("pilimageresampling."):
            name = name.split(".", 1)[1]
        if name in _PIL_RESAMPLE_NAMES.values():
            return name
    log_dbg(f"captioner: unexpected resample {value!r} in {path.name}; using BILINEAR resampling.")
    return "bilinear"


def build_captioner_config(model_dir: Path, model_config: dict[str, Any]) -> CaptionerConfig:
    """manifest の ``captioner`` 節と preprocessor_config.json から設定を構築する。

    検証規則はアプリ側 caption_core の実装をそのまま移したもの:
    ``decoder_layers`` / ``decoder_attention_heads`` は正の整数、``d_model`` を
    指定する場合は正で ``decoder_attention_heads`` で割り切れること、
    ``decoder_head_dim`` は正の整数。違反は ValueError。
    """
    raw_cap = model_config.get("captioner")
    cap = raw_cap if isinstance(raw_cap, dict) else {}
    d = CaptionerConfig(model_dir=model_dir)
    decoder_layers = int(cap.get("decoder_layers", d.decoder_layers))
    attention_heads = int(cap.get("decoder_attention_heads", d.decoder_attention_heads))
    if decoder_layers <= 0 or attention_heads <= 0:
        raise ValueError("captioner decoder_layers and decoder_attention_heads must be positive")
    configured_head_dim = cap.get("decoder_head_dim")
    if configured_head_dim is None and cap.get("d_model") is not None:
        hidden_size = int(cap["d_model"])
        if hidden_size <= 0 or hidden_size % attention_heads:
            raise ValueError("captioner d_model must be positive and divisible by decoder_attention_heads")
        configured_head_dim = hidden_size // attention_heads
    head_dim = int(configured_head_dim if configured_head_dim is not None
                   else d.decoder_head_dim)
    if head_dim <= 0:
        raise ValueError("captioner decoder_head_dim must be positive")
    return CaptionerConfig(
        model_dir=model_dir,
        image_size=cap.get("image_size", d.image_size),
        normalize_mean=tuple(cap.get("normalize_mean", d.normalize_mean)),
        normalize_std=tuple(cap.get("normalize_std", d.normalize_std)),
        image_seq_length=cap.get("image_seq_length", d.image_seq_length),
        bos_token_id=cap.get("bos_token_id", d.bos_token_id),
        eos_token_id=cap.get("eos_token_id", d.eos_token_id),
        pad_token_id=cap.get("pad_token_id", d.pad_token_id),
        decoder_start_token_id=cap.get("decoder_start_token_id", d.decoder_start_token_id),
        max_new_tokens=cap.get("max_new_tokens", d.max_new_tokens),
        decoder_layers=decoder_layers,
        decoder_attention_heads=attention_heads,
        decoder_head_dim=head_dim,
        tasks=cap.get("tasks", {}) or d.tasks,
        default_task=cap.get("default_task", d.default_task),
        resampling=_read_preprocessor_resampling(model_dir),
    )


def _load_tokenizer_class():
    """tokenizers.Tokenizer を遅延取得する（optional extra。import 時には触らない）。"""
    try:
        module = importlib.import_module("tokenizers")
    except (ImportError, OSError):
        return None
    return getattr(module, "Tokenizer", None)


class Florence2Captioner:
    """Florence-2 (base-ft, int8/quantized) の CPU 専用 ONNX Runtime 推論。

    ``transformers`` / ``optimum`` の generate() を手書きの greedy デコードで
    置き換えたもの（beam search なし）。1 枚単位の入口は :meth:`generate` で、
    画像列の反復・停止 UI・ファイル書き込みは利用側が持つ。
    """

    def __init__(
        self,
        config: CaptionerConfig,
        get_string: Callable[..., str] | None = None,
        intra_op_num_threads: int = 0,
        *,
        model_files: Mapping[str, Path] | None = None,
        tokenizer_path: Path | None = None,
    ) -> None:
        self.get_string = get_string if get_string else _default_get_string
        self.config = config

        ort_mod = _load_ort()
        tokenizer_cls = _load_tokenizer_class()
        if ort_mod is None or tokenizer_cls is None or Image is None or ImageOps is None or np is None:
            raise ImportError(self.get_string("CaptionCore", "Required_Libraries_NotFound"))

        onnx_dir = config.model_dir / "onnx"
        # config.ini [Behavior] onnx_threads。0 なら None（ORT 既定 = 物理コア数）。
        so = make_cpu_session_options(intra_op_num_threads)
        if so is not None:
            log_dbg(f"Florence2Captioner: intra_op_num_threads capped at {so.intra_op_num_threads} ([Behavior] onnx_threads)")
        log_dbg(self.get_string("CaptionCore", "Info_Loading_Sessions", model_dir=str(config.model_dir)))

        paths: list[Path] = []
        for role in _CAPTIONER_ROLES:
            if model_files is not None and role in model_files:
                paths.append(Path(model_files[role]))
            else:
                paths.append(onnx_dir / f"{role}_quantized.onnx")
        (self.vision_encoder, self.embed_tokens,
         self.encoder_model, self.decoder_model_merged) = self._load_sessions(
            paths, so, ort_mod)
        self._decoder_output_names = [o.name for o in self.decoder_model_merged.get_outputs()]
        resolved_tokenizer = (Path(tokenizer_path) if tokenizer_path is not None
                              else config.model_dir / "tokenizer.json")
        self.tokenizer = tokenizer_cls.from_file(str(resolved_tokenizer))
        log_dbg(self.get_string("CaptionCore", "Info_Sessions_Loaded"))

    def _load_sessions(self, paths: list[Path], sess_options, ort_mod: Any) -> list:
        """Florence-2 の 4 セッションは CPU 固定（CPUExecutionProvider のみ）。

        量子化(int8) Florence-2 は CUDA EP でも動くが、実測では CPU より約 1.6 倍
        遅く（生成 2.4–2.6 秒 vs CPU 1.5–1.7 秒、1 枚）、VRAM が約 1.7 GB 増え、
        caption の文面も CPU と一致しない。ORT は 4 グラフへ多数の Memcpy ノード
        挿入警告（455/90/148/135 ノード）を出す。DirectML は未検証。
        """
        return [ort_mod.InferenceSession(str(p), sess_options=sess_options,
                                         providers=["CPUExecutionProvider"]) for p in paths]

    def _preprocess_image(self, image: Any) -> Any:
        size = self.config.image_size
        image_ops: Any = ImageOps
        numpy: Any = np
        if image_ops is None or numpy is None:
            raise ImportError(self.get_string("CaptionCore", "Required_Libraries_NotFound"))
        # VLM 経路と同じく EXIF Orientation を適用し、透過画像はタガーと同じ
        # 既定背景（白）で合成する。
        image = image_ops.exif_transpose(image)
        image = flatten_alpha_to_rgb(image, DEFAULT_ALPHA_BACKGROUND_RGB)
        resized = image.resize(
            (size, size), resampling_filter(self.config.resampling, default="bilinear")
        )
        arr = numpy.asarray(resized, dtype=np.float32) / 255.0
        chw = arr.transpose((2, 0, 1))
        mean = numpy.asarray(self.config.normalize_mean, dtype=np.float32)
        std = numpy.asarray(self.config.normalize_std, dtype=np.float32)
        normalized = _normalize_np_chw(chw, mean, std)
        return numpy.expand_dims(normalized, axis=0)

    def generate(
        self,
        image: Any,
        task_prompt: str,
        stop_checker: Callable[[], bool] | None = None,
    ) -> tuple[str, bool]:
        """画像 1 枚から caption を生成し ``(text, cancelled)`` を返す。

        1. vision_encoder(pixel_values) -> image_features
        2. embed_tokens(task_prompt tokens) -> text_embeds
        3. concat(image_features, text_embeds) -> encoder_model -> encoder_hidden_states
        4. greedy autoregressive decode with decoder_model_merged (KV cache)

        ``stop_checker`` を渡すと 1 トークン生成ごとに 1 回呼ばれる。True を返すと
        デコードを打ち切り ``cancelled=True`` を返す。そのときの ``text`` は途中までの
        断片なので、既存の caption ファイルへ書き込んではならない。
        """
        pixel_values = self._preprocess_image(image)
        image_features = self.vision_encoder.run(None, {"pixel_values": pixel_values})[0]

        prompt_ids = self.tokenizer.encode(task_prompt).ids
        input_ids = np.array([prompt_ids], dtype=np.int64)
        text_embeds = self.embed_tokens.run(None, {"input_ids": input_ids})[0]

        combined_embeds = np.concatenate([image_features, text_embeds], axis=1).astype(np.float32)
        combined_attention_mask = np.ones((1, combined_embeds.shape[1]), dtype=np.int64)

        encoder_hidden_states = self.encoder_model.run(None, {
            "inputs_embeds": combined_embeds,
            "attention_mask": combined_attention_mask,
        })[0]

        generated_ids, cancelled = self._greedy_decode(
            encoder_hidden_states, combined_attention_mask, stop_checker)
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return text.strip(), cancelled

    def _greedy_decode(
        self,
        encoder_hidden_states: Any,
        encoder_attention_mask: Any,
        stop_checker: Callable[[], bool] | None = None,
    ) -> tuple[list[int], bool]:
        batch_size = encoder_hidden_states.shape[0]
        current_token = self.config.decoder_start_token_id
        generated: list[int] = []

        # First pass: use_cache_branch=False, so the graph computes cross-attention KV
        # fresh from encoder_hidden_states. The past_key_values.* inputs are still
        # required by the graph even though unused on this branch, so feed zero-length
        # placeholders for all of them.
        past_kv: dict[str, Any] = {}
        empty = np.zeros((batch_size, self.config.decoder_attention_heads, 0,
                          self.config.decoder_head_dim), dtype=np.float32)
        for i in range(self.config.decoder_layers):
            past_kv[f"past_key_values.{i}.decoder.key"] = empty
            past_kv[f"past_key_values.{i}.decoder.value"] = empty
            past_kv[f"past_key_values.{i}.encoder.key"] = empty
            past_kv[f"past_key_values.{i}.encoder.value"] = empty

        use_cache_branch = np.array([False])

        for step in range(self.config.max_new_tokens):
            if stop_checker and stop_checker():
                return generated, True
            input_ids = np.array([[current_token]], dtype=np.int64)
            inputs_embeds = self.embed_tokens.run(None, {"input_ids": input_ids})[0]

            feed: dict[str, Any] = {
                "encoder_attention_mask": encoder_attention_mask,
                "encoder_hidden_states": encoder_hidden_states,
                "inputs_embeds": inputs_embeds,
                "use_cache_branch": use_cache_branch,
            }
            feed.update(past_kv)

            outputs = self.decoder_model_merged.run(self._decoder_output_names, feed)
            output_map = dict(zip(self._decoder_output_names, outputs))

            logits = output_map["logits"]
            next_token = int(np.argmax(logits[0, -1, :]))

            if next_token == self.config.eos_token_id:
                break
            generated.append(next_token)

            new_past_kv: dict[str, Any] = {}
            for i in range(self.config.decoder_layers):
                new_past_kv[f"past_key_values.{i}.decoder.key"] = output_map[f"present.{i}.decoder.key"]
                new_past_kv[f"past_key_values.{i}.decoder.value"] = output_map[f"present.{i}.decoder.value"]
                if step == 0:
                    # Cross-attention KV only needs to be computed once; reuse verbatim afterwards.
                    new_past_kv[f"past_key_values.{i}.encoder.key"] = output_map[f"present.{i}.encoder.key"]
                    new_past_kv[f"past_key_values.{i}.encoder.value"] = output_map[f"present.{i}.encoder.value"]
                else:
                    new_past_kv[f"past_key_values.{i}.encoder.key"] = past_kv[f"past_key_values.{i}.encoder.key"]
                    new_past_kv[f"past_key_values.{i}.encoder.value"] = past_kv[f"past_key_values.{i}.encoder.value"]
            past_kv = new_past_kv
            use_cache_branch = np.array([True])
            current_token = next_token

        return generated, False


class _UnsafeCaptionerFileName(ValueError):
    pass


def _safe_relative_path(name: Any) -> Path | None:
    """manifest の相対パスを安全に解決する（絶対パス・親参照・ドライブ指定を拒否）。"""
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        return None
    if any(part in ("", ".", "..") for part in name.split("/")):
        return None
    posix = PurePosixPath(name)
    if posix.is_absolute():
        return None
    return Path(*posix.parts)


def _resolve_captioner_files(entry: ModelEntry) -> tuple[dict[str, Path], Path]:
    """manifest の ``network.files`` から 4 つの ONNX と tokenizer を解決する。

    既存アプリは固定名（``onnx/<role>_quantized.onnx`` と ``tokenizer.json``）を
    直接使っていた。manifest に複数の .onnx が宣言されている場合は、ファイル名に
    役割名（vision_encoder / embed_tokens / encoder_model / decoder_model_merged）
    を含むエントリを採用し、見つからない役割だけ従来の固定名へフォールバックする。
    """
    files = config_mapping(entry.config, "network", "files")
    selected: dict[str, str] = {}
    tokenizer_name = _DEFAULT_TOKENIZER_NAME
    tokenizer_found = False
    for manifest_name in files:
        name = str(manifest_name)
        base = PurePosixPath(name).name.lower()
        for role in _CAPTIONER_ROLES:
            if role not in selected and role in base:
                selected[role] = name
                break
        if not tokenizer_found and base == _DEFAULT_TOKENIZER_NAME:
            tokenizer_name = name
            tokenizer_found = True

    paths: dict[str, Path] = {}
    for role in _CAPTIONER_ROLES:
        name = selected.get(role, _DEFAULT_ONNX_NAMES[role])
        rel = _safe_relative_path(name)
        if rel is None:
            raise _UnsafeCaptionerFileName(name)
        paths[role] = entry.model_dir / rel
    tokenizer_rel = _safe_relative_path(tokenizer_name)
    if tokenizer_rel is None:
        raise _UnsafeCaptionerFileName(tokenizer_name)
    return paths, entry.model_dir / tokenizer_rel


@dataclass
class CaptionerBuildResult:
    """``build_captioner`` の戻り値。構築失敗は例外ではなく理由として返す。

    kind は機械可読な種別（使えるのは "ok" のときだけ）:
      "ok"（構築成功）/
      "missing"（必要ファイル欠落。entry と model_dir は設定される）/
      "unknown_model"（未知ID。captioner と entry は None）/
      "unsupported"（非 captioner モデル、または captioner 設定が不正。
        非 captioner の場合 captioner は None で model_dir も None、
        設定不正の場合は captioner は None で entry / model_dir が設定される）/
      "error"（その他。安全でないファイル名、依存パッケージ不足、構築時例外）。
    reason は表示用の詳細文字列。
    """
    captioner: Florence2Captioner | None
    entry: ModelEntry | None
    reason: str | None = None
    model_dir: Path | None = None
    kind: str = "error"


def build_captioner(
    model_id: str,
    models_root,
    *,
    onnx_threads: int = 0,
    resource_root=None,
    get_string=None,
) -> CaptionerBuildResult:
    """モデルIDと置き場から captioner を構築する（CPU 専用）。

    レジストリ登録（``model_type="captioner"``）と manifest の ``network.files``
    から 4 つの ONNX と tokenizer を解決する。モデル資産は同梱しないため、
    利用側が配置したディレクトリを読む（ダウンロードは利用側の責務）。
    構築失敗は例外にせず kind / reason で返す。provider は CPU 固定で、
    デコードのループ所有・画像列の反復・ファイル書き込みは利用側に残る。
    """
    models_root = Path(models_root)
    roots = [models_root]
    if resource_root is not None:
        roots.append(Path(resource_root))
    pixai_model_dir = models_root / "pixai-tagger-v0.9"
    try:
        entry = get_model_entry(model_id, roots, pixai_model_dir, include_missing_pixai=True)
        if entry is None:
            return CaptionerBuildResult(
                captioner=None, entry=None,
                reason=f"unknown model_id: {model_id}", kind="unknown_model")
        if entry.model_type != "captioner":
            return CaptionerBuildResult(
                captioner=None, entry=entry,
                reason=f"model_type={entry.model_type} is not a captioner",
                kind="unsupported")
        try:
            onnx_paths, tokenizer_path = _resolve_captioner_files(entry)
        except _UnsafeCaptionerFileName as e:
            return CaptionerBuildResult(
                captioner=None, entry=entry,
                reason=f"unsafe captioner file name: {str(e)!r}",
                kind="error")
        try:
            captioner_config = build_captioner_config(entry.model_dir, entry.config)
        except (TypeError, ValueError) as e:
            return CaptionerBuildResult(
                captioner=None, entry=entry, reason=f"{type(e).__name__}: {e}",
                model_dir=entry.model_dir, kind="unsupported")
        for path in (*onnx_paths.values(), tokenizer_path):
            if not path.is_file():
                return CaptionerBuildResult(
                    captioner=None, entry=entry,
                    reason=f"captioner model file not found: {path}",
                    model_dir=entry.model_dir, kind="missing")
        captioner = Florence2Captioner(
            captioner_config,
            get_string=get_string,
            intra_op_num_threads=_normalize_onnx_threads(onnx_threads),
            model_files=onnx_paths,
            tokenizer_path=tokenizer_path,
        )
        return CaptionerBuildResult(
            captioner=captioner, entry=entry, reason=None,
            model_dir=entry.model_dir, kind="ok")
    except FileNotFoundError as e:
        return CaptionerBuildResult(
            captioner=None, entry=None, reason=f"{type(e).__name__}: {e}", kind="missing")
    except Exception as e:
        return CaptionerBuildResult(
            captioner=None, entry=None, reason=f"{type(e).__name__}: {e}", kind="error")
