# tagger_engine

ONNX tagger and Florence-2 captioner engine extracted from
[ImageTaggerGUI](https://github.com/wai55555/ImageTaggerGUI): model registry,
inference-config validation, preprocessing, batched inference pipeline, ONNX
Runtime provider resolution, tag postprocessing, and single-image caption
generation.

- Qt-free: importing the engine never imports PySide6.
- No import-time side effects: no file writes, no config reads, no probes.
- No model assets are shipped (weights, tag CSVs and translation data are
  supplied by the consumer).

## Install

```bash
pip install "tagger_engine[cpu]"       # onnxruntime
pip install "tagger_engine[gpu]"       # onnxruntime-gpu
pip install "tagger_engine[directml]"  # onnxruntime-directml (Windows only)
pip install "tagger_engine[cpu,captioner]"  # + tokenizers for the captioner
```

The `cpu` / `gpu` / `directml` extras pin ONNX Runtime to `1.23.0`; the
separate `captioner` extra adds `tokenizers==0.23.1` for `build_captioner` and
is not part of the base install. `requires-python = ">=3.10"`.

Consumers pin the release tag **and** the commit it points at (see
[Versioning and compatibility policy](#versioning-and-compatibility-policy)):

```bash
# tag pin
pip install "git+https://github.com/wai55555/tagger_engine.git@v0.2.1"
# commit pin (same release, immune to a moved tag)
pip install "git+https://github.com/wai55555/tagger_engine.git@a19556f7cb0a195e93b62749a37da46b273705b8"
```

## Usage

```python
from pathlib import Path

import tagger_engine

models = Path("models")
built = tagger_engine.build_tagger(
    "wd-eva02-large-tagger-v3", models, device="auto",
)
if built.kind != "ok":
    # kind is a machine-readable vocabulary, reason is human-readable.
    raise SystemExit(f"{built.kind}: {built.reason}")


def output_path_for(image_path: Path) -> Path:
    return image_path.with_suffix(".txt")


def write_tags(ctx, tag_result, account) -> tuple[str, object]:
    target = output_path_for(ctx.image_path)
    target.write_text(
        ", ".join(tag.name for tag in tag_result.tags), encoding="utf-8")
    change = {"path": target}
    account(change)  # exactly once per item, right after the write
    return "written", change


hooks = tagger_engine.PipelineHooks(
    output_path_for=output_path_for,
    relative_path_for=lambda image_path: image_path.name,
    # exists_fn receives the OUTPUT path, not the image path.
    exists_fn=lambda output_path: output_path.exists(),
    write_fn=write_tags,
)
result = tagger_engine.run_tagging(
    built.tagger,
    [Path("sample.png")],
    # Per-category values; a category with no entry uses the GENERAL entry.
    thresholds={"general": 0.35, "character": 0.45},
    # Per-category caps; their sum also caps the whole image (see the note below).
    max_tags={"general": 10, "character": 5},
    workers_setting=2,
    hooks=hooks,
    stop_checker=lambda: False,
    stats={},
)
print(result.written, result.total)
```

Passing `thresholds={}` / `max_tags={}` — or passing nothing at all, `None`,
which is treated the same — does **not** mean "the model defaults". It means
"no per-category value", and the code then uses:
- threshold `0.0` for every category, so every tag whose score is at or above
  the `1e-4` floor is kept (`1e-4` itself is kept; the floor only rejects
  lower scores). A `GENERAL` entry becomes the fallback for categories without
  their own entry, so a partial map that lists no `GENERAL` leaves those
  categories at `0.0`;
- no per-category limit, so the image-wide cap is `DEFAULT_TAG_OUTPUT_CAP`
  (100 tags). A non-empty `max_tags` also sets the totals: the image-wide cap
  becomes the **sum of the recognised per-category caps** (categories without
  a cap stay unlimited inside that total). A cap is recognised when its key
  resolves to a category slot — the exact lowercase category name (`"general"`,
  `"character"`, …), a `TagCategory` member, or an in-range integer slot.
  Unknown names, mixed case and out-of-range slots are ignored; if **no** key
  is recognised the image-wide cap stays `DEFAULT_TAG_OUTPUT_CAP` (it does not
  collapse to `0`).

`model_default_threshold()` / `model_default_limit()` are not consulted on this
path — they belong to the model-config helpers. To get the model's own values,
pass them explicitly, for example the seed produced by
`seed_thresholds_limits(ui_cfg, as_enum=True)` (per-category thresholds and
caps, including the `1.1` / `0` blocked defaults for unconfigured categories).

`build_tagger` returns a `BuildResult` (`tagger`, `entry`, `reason`,
`model_path`, `kind`) whose `kind` is `ok` / `missing` / `unknown_model` /
`unsupported` / `error`. It never raises for "the model is simply not
installed"; failures are reported through `kind` and `reason`.
`PipelineHooks` requires `output_path_for`, `relative_path_for`, `exists_fn`
and `write_fn`; the rest have defaults.

`tagger` is only usable when `kind == "ok"`. The other kinds differ in which
fields are set:

- `unsupported`, non-tagger model (`entry.model_type != "tagger"`): `tagger` is
  `None`, `entry` is set, `model_path` is `None`.
- `unsupported`, built but unusable model (e.g. an unsupported session shape):
  `tagger` is **not** `None` so the caller can
  read `tagger.effective_provider` / `tagger.unsupported_reason`, but it must
  not be used for inference.
- `missing`: the model file is absent (`entry`/`model_path` may be set), **or**
  construction raised `FileNotFoundError` for something else — for example a
  model directory without the tag CSV — in which case `entry` and `model_path`
  are `None` and the exception text is in `reason`.
- `unknown_model`: no registry entry and no fallback model path
  (`tagger`/`entry` are `None`).
- `error`: anything else, including unsafe file names (`tagger` is `None`;
  `entry`/`model_path` may be `None`).

Always branch on `kind` first and check `tagger is not None` before use.

The guaranteed surface, the compatibility policy and the behaviour contracts
are declared in [Public API contract](#public-api-contract). Anything not listed
there is internal and may change without notice.

## Captioner (Florence-2)

`tagger_engine` also accepts the captioner model type (`model_config.json`
`model_type: "captioner"`). The API is additive: `build_tagger` is unchanged
and still rejects a captioner entry as `unsupported`
(`model_type=captioner is not a tagger`).

Install the optional tokenizer dependency and pass the model directory arranged
by the consumer (model assets are **not** bundled and downloading them is the
consumer's responsibility):

```bash
pip install "tagger_engine[cpu,captioner]"
```

```python
from pathlib import Path

from PIL import Image

import tagger_engine

image_path = Path("image.png")
built = tagger_engine.build_captioner("florence2_base_ft", Path("models"))
if built.kind != "ok":
    raise SystemExit(f"{built.kind}: {built.reason}")

captioner = built.captioner
cfg = captioner.config
task_key = cfg.default_task
prompt = cfg.tasks.get(task_key, "Describe with a paragraph what is shown in the image.")
with Image.open(image_path) as opened:
    image = opened.copy()
text, cancelled = captioner.generate(image, prompt, stop_checker=lambda: False)
if not cancelled:
    ...  # the caller owns the image loop, writing and stop UI
```

- **Provider: CPU only.** `build_captioner` has no `device` argument and every
  session is created with `CPUExecutionProvider` only. The provider table below
  records the measured CUDA behaviour for reference (it runs, but is about 1.6×
  slower than CPU, uses about 1.7 GB more VRAM, produces a different caption
  text than CPU, and ONNX Runtime emits many `Memcpy` node warnings); DirectML
  is **not verified**. No fallback to another provider is attempted.
- **Runtime preparation and DirectML.** When ONNX Runtime is not loaded yet,
  the captioner prepares the runtime before importing it. If a preparation for
  CUDA or DirectML failed only because the GPU components are not ready (and
  the core was safely restored, or no core swap was in place), the captioner
  treats the state as safe to reuse: it does not call `prepare_runtime` again,
  so the caller's device selection and GPU-unavailable failure reason are
  preserved. If no preparation has happened yet in the process at all, or the
  previous preparation failed with an unknown/unsafe core state (for example a
  pending-uninstall or core-restore failure), it calls
  `prepare_runtime(base_dir, device="cpu")`, restoring the original CPU core if
  a previous launch left a swapped DirectML core in place (`base_dir` selects
  the `gpu_runtime/` root and follows the same default as the tagger). When the
  failed preparation had a GPU device/kind selection (for example a mirror or
  capi failure), the captioner saves and restores that device/kind selection
  and failure reason around the CPU retry, so core restoration does not erase
  the caller's device choice or GUI failure reason. Any preparation that
  leaves the core in a known-safe state (a success or a GPU-unavailable
  restore) also clears the in-process ONNX Runtime import-failure cache so a
  later import retry can succeed after the core is restored. The loader adopts
  an `onnxruntime` entry from `sys.modules` only when it is complete (all
  required attributes callable; a non-module duck-typed object with those
  callable attributes is also accepted) and attribute lookup never lets an
  exception escape from the completion check; a partially initialized module
  goes through the normal import (waiting for the import lock) and is never
  cached, and an import after external repair is retried instead of caching a
  failure permanently. When the caller's `device` was omitted (implicit `auto`), the
  captioner's CPU preparation does not record `cpu` as the device selection;
  the recorded device remains omitted so a later device-omitted
  `prepare_runtime`/`preload_gpu_dlls` still resolves by auto/manifest order
  rather than being pinned to CPU. If
  that CPU preparation returns false, construction fails with a `RuntimeError`
  carrying `prepare_failure_reason()` instead of importing ONNX Runtime with an
  unknown core state; a preparation that failed earlier for an unsafe state is
  retried, not reused. After any successful preparation (DirectML, CUDA, or CPU), the
  captioner reuses that state and does not call `prepare_runtime` again, so it
  does not re-evaluate another `base_dir` or overwrite the prepared state. If
  a tagger in the same process will use DirectML — `build_tagger(device="directml")`
  or `device="auto"` resolving to DirectML — call
  `prepare_runtime(base_dir, device=...)` **before** building the captioner
  with the device the tagger will use (`"auto"` or explicit `"directml"`):
  ONNX Runtime is imported during captioner construction and a core swap
  requested afterwards cannot take effect (the later `build_tagger` falls back
  to CPU).
- **Model files and manifest resolution.** `build_captioner` connects the
  registry's captioner entry to the manifest `network.files` entries. A role
  candidate must have a basename ending in `.onnx` and contain exactly one
  role name; auxiliary entries such as `.onnx.data` or `*_config.json` are
  ignored even when they contain a role name, and basenames containing two or
  more role names (for example an integrated
  `encoder_model_decoder_model_merged.onnx`) are not role candidates. The four
  required ONNX roles are `vision_encoder`, `embed_tokens`, `encoder_model` and
  `decoder_model_merged` (matched by the role name in the file basename). If a
  role has several candidates, the default basename `<role>_quantized.onnx` is
  chosen when exactly one candidate has it; otherwise the manifest is rejected
  as ambiguous (`kind="error"`). A role missing from the manifest falls back to
  the existing layout `onnx/<role>_quantized.onnx`. A file selected for two
  roles is also rejected as `error`. The tokenizer candidates are manifest
  entries whose basename is `tokenizer.json`; when several are declared, the
  root-level `tokenizer.json` (no path separator) wins if it is unique,
  otherwise the manifest is rejected as ambiguous; with no candidate the layout
  falls back to `tokenizer.json` at the model root. Unsafe role or tokenizer
  candidate paths (absolute, `..`, backslash, drive/colon) are rejected as
  `error`. Config validation reads the manifest `captioner` block (which must
  be an object when present) and `preprocessor_config.json`: `max_new_tokens`
  comes from the manifest, the resampling value falls back to `bilinear` when
  missing, unreadable or unknown, and consumed values are validated with
  `ValueError` (reported as `unsupported`): unknown keys in the `captioner`
  block are rejected (typos are not silently ignored); `decoder_layers`,
  `decoder_attention_heads`, `decoder_head_dim`, `image_size` and
  `max_new_tokens` must be positive integers (booleans and floats are rejected,
  not truncated) within the practical limits `decoder_layers <= 1000000`,
  `decoder_attention_heads <= 4096`, `decoder_head_dim <= 4096`,
  `image_size <= 2048` (about 48 MiB for a float32 CHW tensor) and
  `max_new_tokens <= 4096`, with combined limits
  `decoder_attention_heads * decoder_head_dim <= 16384` and
  `decoder_layers * decoder_attention_heads * decoder_head_dim <= 4194304`;
  `d_model`, when present, is always validated as a positive
  integer divisible by `decoder_attention_heads` even if `decoder_head_dim` is
  also set; when both are present `decoder_head_dim` must equal
  `d_model // decoder_attention_heads`, and an explicit `null` for `d_model` or
  `decoder_head_dim` is rejected; `normalize_mean` and `normalize_std` must be
  lists of three finite numbers that remain finite after float32 conversion
  (`normalize_std` must be non-zero in float32), and for x in [0, 1] the
  float32 result of `(x - mean) / std` must be finite (subnormal std or a
  mean/std pair whose quotient overflows is rejected); `eos_token_id` and
  `decoder_start_token_id` must be non-negative signed 64-bit integers (the
  parsed tokenizer's vocabulary range is checked at construction); `tasks`,
  when present, must be an object mapping task names to non-empty prompt
  strings (`null` is rejected; omit it or use `{}` for no tasks) and is exposed
  as a read-only mapping, with `CaptionerConfig` hashable (the hash covers only
  validated fields, so arbitrary values in the unused fields still hash);
  `default_task` must be a string. The unused fields
  `image_seq_length`, `bos_token_id` and `pad_token_id` are not validated. The
  `preprocessor_config.json` is opened with `O_NONBLOCK`, checked as a regular
  file with `fstat` on the opened descriptor (closing the stat-to-open race),
  and read with an actual cap of 64 KiB (at most 64 KiB + 1 bytes; FIFOs,
  device symlinks, replacement after stat and files that grow after stat fall
  back to `bilinear`); any read/parse failure — including deep nesting
  (`RecursionError`) and over-long integer literals (`ValueError`) — also falls
  back to `bilinear`. The resampling name table is imported from the engine
  core's single definition. Role file duplicates are detected both by resolved
  path and by `(st_dev, st_ino)` for existing regular files (hardlinks are
  rejected), except that inode identity is ignored when `st_ino` is 0; a
  tokenizer path that resolves to or shares an inode with a role file is
  rejected in the same way. All build/validation diagnostics are bounded and
  single-line: displayed names are truncated to 100 characters by scanning at
  most the bounded prefix (never escaping a whole input first), paths to 200,
  exception type names to 100 and exception details to 500, control characters
  are escaped, and list diagnostics show at most five items plus a count; this
  covers unknown `model_id`/model type, missing paths, unsafe/ambiguous names,
  invalid KV names, unknown manifest or `model_files` keys, tokenizer/ONNX
  Runtime exception text, and localized `get_string` text. Type-name and
  stringification failures in diagnostics fall back to bounded names instead
  of escaping. The parsed tokenizer vocabulary size is capped at 10,000,000
  (larger values report a bounded `ImportError`). The remaining
  tokenizer files (`vocab.json`, `merges.txt`, `tokenizer_config.json`, …) are
  not read by this engine.
- **Arguments and direct construction.** `build_captioner(model_id, models_root,
  *, onnx_threads=0, resource_root=None, get_string=None, base_dir=None)`:
  `onnx_threads` caps the four sessions' `intra_op_num_threads` (0 keeps the
  ONNX Runtime default), `resource_root` is searched after `models_root` for
  config-only bundled entries, `get_string` replaces localized messages, and
  `base_dir` is passed to runtime preparation.
  `Florence2Captioner(config, get_string=None, intra_op_num_threads=0, *,
  model_files=None, tokenizer_path=None, base_dir=None)` constructs directly
  from a `CaptionerConfig`; a duck-typed config object is rejected with
  `ValueError`, and `CaptionerConfig.model_dir` must be a `pathlib.Path`.
  `build_captioner_config(model_dir, model_config)` likewise requires a
  `pathlib.Path` and a dict manifest (`ValueError` otherwise).
  `model_files` overrides per-role ONNX paths, `tokenizer_path` the tokenizer
  path, and omitted values use the fixed layout under `config.model_dir`.
  Directly supplied model files and the tokenizer path must not be FIFOs or
  device files; existing non-regular files are rejected with `ValueError`.
  `model_files` must be a mapping whose keys are the four role names and whose
  values are paths, `tokenizer_path` and `base_dir` must be paths (a PathLike
  returning bytes is rejected), and `get_string` must be callable when provided
  (a falsey callable is kept, not replaced); all argument-type validation runs
  before dependency checks so these errors raise `ValueError` even when the
  extra is missing, while valid arguments with a missing dependency still
  raise `ImportError`. Empty root strings and invalid root types make
  `build_captioner` return a bounded `error` result instead of searching the
  current directory or raising.
  Direct `intra_op_num_threads` is normalized and clamped like
  `build_captioner`'s `onnx_threads` rather than passed raw to ONNX Runtime.
  `CaptionerConfig` validates the same consumed fields at construction
  (`ValueError` for example on `max_new_tokens <= 0`, `image_size <= 0`, a
  non-object `tasks`, an empty task prompt, an unknown `resampling` name, or
  out-of-range ids), so direct construction rejects values the manifest path
  rejects; a resampling name is one of the six names accepted by
  `resampling_filter` (a typo is rejected, while the manifest
  `preprocessor_config.json` read still falls back to `bilinear`).
  `model_files` accepts only the four role keys (an unknown key is a
  `ValueError`, not silently ignored) and rejects assigning the same resolved
  path or the same `(st_dev, st_ino)` inode to two roles. The four ONNX
  sessions are built after `tokenizer.json` is parsed, so a corrupt or missing
  tokenizer fails before session construction. The tokenizer file is opened
  non-blocking, checked with `fstat` on the opened descriptor and read to bytes,
  and the parsed bytes are supplied through `from_buffer` when available
  (`tokenizers` 0.23.1), closing the stat-to-open FIFO swap for the pinned
  tokenizer; `from_file` exceptions and invalid return values (missing callable
  `encode`/`decode`/`get_vocab_size`, or a vocabulary size that is not a
  positive integer within the cap) are normalized into `ImportError` with the
  original error preserved, as are lazy `Tokenizer`/`from_file` attribute
  failures; then `eos_token_id` and `decoder_start_token_id` are checked
  against the tokenizer vocabulary size.
  For the decoder, the required base input names and the `logits` output must be
  present, and the KV layer indices must be canonical decimal strings (ASCII
  digits, no leading zero except `0`, at most 6 digits) and match
  `decoder_layers` exactly in both directions (extra KV layers are rejected).
  For the other three sessions, the required input names are checked
  (`pixel_values` for the vision encoder, `input_ids` for the embedding
  session, and `inputs_embeds` plus `attention_mask` for the encoder) and the
  three session outputs are checked too (image features, token embeddings and
  encoder hidden state: float tensors with batch 1 and last dimension
  `decoder_attention_heads * decoder_head_dim`). Variable-length sequence
  dimensions (prompt, encoder/image sequence) must be symbolic/dynamic; a
  static fixed or zero sequence dimension is rejected for inputs, while output
  sequence dimensions must be symbolic or a positive static integer (zero is
  rejected). In addition, comparable static integer dimensions and declared
  tensor types are checked for the fixed contracts (`pixel_values` shape
  `[1, 3, image_size, image_size]` as float32, int64 token/attention ids,
  float embeddings with last dimension `decoder_attention_heads *
  decoder_head_dim` for encoder/decoder embeddings and encoder hidden states,
  bool `use_cache_branch`, KV batch/heads/head_dim and empty past length when
  static, static logits shape `(1, 1, vocab)` where the sequence length is
  fixed to 1, dynamic KV output sequence dimensions, and float
  `logits`/`present.*`); static negative dimensions (including at otherwise
  unconstrained positions) and empty shape lists (rank 0) mismatch the
  expected rank, while symbolic / `None` dimensions and unknown types are
  skipped. Because ONNX
  Runtime's Python API does not expose whether an extra graph input is optional,
  other extra input names (including non-KV decoder inputs) are not rejected.
  Any mismatch raises `ValueError` (which `build_captioner` reports as
  `kind="error"`, with diagnostics capped to a short list). `generate` rejects
  a non-string or blank task prompt before image preprocessing, rejects a
  prompt that encodes to zero tokens before running the vision encoder,
  validates the tokenizer's encode result (`.ids` must be a list/tuple of
  integer ids in `[0, vocab_size)`), validates generated ids before they are fed
  back into decoding and validates the decode result (must be `str`), and
  normalizes broken tokenizer encode/decode results, invalid logits shapes or
  exceptions into `ImportError`. Dynamic decoder logits must have the exact
  runtime shape `(1, 1, vocab_size)` including batch 1, sequence length 1 and
  the tokenizer vocabulary dimension (both smaller and larger vocabulary sizes
  are rejected rather than silently truncating). ONNX Runtime import errors of any exception
  type are normalized into the missing-dependency `ImportError`.
  `CaptionerConfig`'s field names and defaults are part of the guaranteed
  Layer A surface (listed under Public API contract).
- **One image at a time.** `Florence2Captioner.generate(image, task_prompt,
  stop_checker=None)` runs the four sessions with the KV-cache layout of
  `decoder_model_merged` and returns `(text, cancelled)`. `stop_checker` is
  polled once per decoded token; `cancelled=True` returns a truncated fragment
  that must not be written over an existing caption. Iterating an image list,
  existing-file decisions, writing/placement and progress/stop UI stay in the
  caller. Concurrent calls on the same captioner instance are not guaranteed;
  the caller serializes them, as with taggers.
- **Build result.** `build_captioner` returns `CaptionerBuildResult` with
  `captioner`, `entry`, `reason`, `model_dir` and `kind` (`ok` / `missing` /
  `unknown_model` / `unsupported` / `error`; same vocabulary as `BuildResult`).
  `captioner` is usable only when `kind == "ok"`. `unknown_model` has `entry`
  and `model_dir` `None`. `unsupported` covers a non-captioner model
  (`captioner`/`model_dir` are `None`, `entry` set) and an invalid captioner
  config (`entry`/`model_dir` set). Once a captioner entry is resolved,
  `missing` and `error` keep both `entry` and `model_dir` set (missing model
  files, unsafe or ambiguous manifest names, missing dependencies, and
  construction-time exceptions such as corrupt ONNX or tokenizer files).
  Failures are returned through `kind`/`reason`; a missing dependency is
  reported as `error` with `ImportError` in `reason` naming what is missing:
  `tokenizers` points to the `tagger_engine[captioner]` extra, and a missing
  `onnxruntime` points to the pinned provider extras (`tagger_engine[cpu]`,
  `tagger_engine[gpu]`, or `tagger_engine[directml]`, for example
  `tagger_engine[cpu,captioner]`). If `onnxruntime` or `tokenizers` is
  installed but fails to import (or `tokenizers` lacks its `Tokenizer`
  attribute), the original exception text is preserved instead of suggesting
  an extra reinstall.
- **Synthetic fixture gate.** Real-model golden outputs are not run in CI
  (assets are not bundled); the captioner construction and generation path is
  covered by a synthetic four-ONNX / minimal-tokenizer fixture
  (`tests/test_captioner.py`), and the library-responsibility captioner tests
  (config validation, preprocessor resampling fallback, alpha flattening, EXIF
  orientation, resampling selection) are included there. There is **no
  real-model golden gate** in CI.

### キャプショナー（Florence-2、日本語）

`tagger_engine` は captioner モデル種別（`model_config.json` の
`model_type: "captioner"`）も受け入れます。API は追加型で、`build_tagger` の
契約は変わりません（captioner エントリは従来どおり `unsupported`、
`model_type=captioner is not a tagger` を返します）。

`tokenizers` は optional extra です。モデル資産は同梱せず、利用側が配置した
モデルディレクトリを読みます（ダウンロードは利用側の責務）。

```bash
pip install "tagger_engine[cpu,captioner]"
```

```python
from pathlib import Path

from PIL import Image

import tagger_engine

models = Path("models")
image_path = Path("image.png")
built = tagger_engine.build_captioner("florence2_base_ft", models)
if built.kind != "ok":
    raise SystemExit(f"{built.kind}: {built.reason}")
captioner = built.captioner
cfg = captioner.config
task_key = cfg.default_task
prompt = cfg.tasks.get(task_key, "Describe with a paragraph what is shown in the image.")
with Image.open(image_path) as opened:
    image = opened.copy()
text, cancelled = captioner.generate(image, prompt, stop_checker=None)
if not cancelled:
    ...  # 画像列の反復・書き込み・停止 UI は利用側
```

- **provider は CPU のみ**: `build_captioner` に `device` 引数は無く、全セッションを
  `CPUExecutionProvider` だけで構築します。CUDA での実測は対応表のとおりです
  （動作はするが CPU より約 1.6 倍遅い、VRAM が約 1.7 GB 増える、caption の内容が
  CPU と異なる、Memcpy 警告が多数出る）。DirectML は**未検証**です。他の provider
  へのフォールバックは行いません。
- **ランタイム準備と DirectML**: ONNX Runtime が未ロードのとき、captioner は
  import の前にランタイムを準備します。CUDA/DirectML 向けの準備が GPU
  コンポーネント未整備のためだけに false（コア復元済み、または差し替えなし）と
  なった場合はコア安全な再利用可状態として扱い、captioner は `prepare_runtime` を
  再実行せず、利用側の device 選択（記録済みの device と種別）と GPU 未整備の
  失敗理由を保持します。プロセス内で準備が未実行か、保留アンインストールや
  コア復元失敗、mirror/capi 失敗などコア状態が不明な失敗があった場合のみ
  `prepare_runtime(base_dir, device="cpu")` を呼び、前回起動で差し替えた DirectML
  コアが残っていれば元の CPU コアへ復元します（`base_dir` は tagger と同じ既定に
  従う `gpu_runtime/` の基準ディレクトリ）。GPU 向けの device/種別選択があった
  失敗では、CPU 再準備の前後でその device/種別と失敗理由を退避・復元するため、
  コア復元で利用側の選択や GUI の失敗理由を消しません。`device` 省略（暗黙 auto）
  の場合は captioner の CPU 準備で `cpu` を利用側の device 選択として記録せず、
  省略のまま保持するため、後続の device 省略 `prepare_runtime`/`preload_gpu_dlls`
  も auto/manifest 順で解決します。コアが安全な状態に戻る準備（成功または GPU
  未整備の復元）では ORT の import 失敗キャッシュも解除し、コア復元後の再 import を
  可能にします。ONNX Runtime ローダーは必須属性が callable な完成モジュールだけを
  `sys.modules` から採用し、部分初期化モジュールは採用せず通常 import（import
  lock 待ち）に倒してキャッシュせず、外部修復後は import 失敗を恒久的にキャッシュ
  せず再試行します。完成判定は必須属性が callable な完成オブジェクト（必須属性を
  持つ非モジュールのダックタイピングも含む）だけを採用し、属性取得の例外は外へ
  漏らさず不完全扱いにします。CPU 準備が false を返した場合は不明なコア状態のまま ONNX
  Runtime を import せず、`prepare_failure_reason()` を含む `RuntimeError` で
  構築を失敗させます。コア状態不明の失敗は再利用せず再試行します。
  DirectML/CUDA/CPU のいずれかで準備が成功済みなら、その状態を再利用して
  `prepare_runtime` を再実行しません（別の `base_dir` で再判定せず、準備状態も
  上書きしません）。同じプロセスでタガーに DirectML を使う場合——
  `build_tagger(device="directml")` または `device="auto"` が DirectML に
  解決される場合——は、captioner を構築する**前に**タガーと同じ device
  （`"auto"` または明示 `"directml"`）で `prepare_runtime(base_dir, device=...)`
  を呼んでください。captioner の構築時に ONNX Runtime が import され、それ以降の
  コア差し替えは効かないため、後から `build_tagger` を呼ぶと CPU へ
  フォールバックします。
- **モデルファイルと manifest 解決**: レジストリの captioner エントリから
  `network.files` を解決します。役割候補は basename が `.onnx` で終わり、役割名を
  ちょうど 1 つだけ含むものに限定します。`.onnx.data` や `*_config.json` は役割名を
  含んでいても無視し、役割名を 2 つ以上含む basename（統合版の
  `encoder_model_decoder_model_merged.onnx` 等）も役割候補にしません。必要な 4 つの
  ONNX は役割名 `vision_encoder` / `embed_tokens` / `encoder_model` /
  `decoder_model_merged`（basename に役割名を含むもので判定）で、同一役割に候補が
  複数ある場合は既定名 `<role>_quantized.onnx` がちょうど 1 件ならそれを選び、
  それ以外は曖昧として error にします。manifest に無い役割は従来の
  `onnx/<role>_quantized.onnx` へフォールバックします。同じファイルが 2 役割に
  選ばれた場合も error です。tokenizer は basename が `tokenizer.json` の候補から
  モデル直下（パス区切りなし）の 1 件を優先し、複数候補が残る場合は曖昧として
  error、候補が無ければモデル直下の `tokenizer.json` へフォールバックします。
  安全でない役割・tokenizer 候補パス（絶対パス・`..`・バックスラッシュ・
  ドライブ/コロン）は `error` にします。設定検証は manifest の `captioner` 節
  （ある場合は dict 必須）と `preprocessor_config.json` を読み、`max_new_tokens`
  は manifest を正本とし、resampling はファイルが無い・読めない・未知のとき
  `bilinear` にフォールバックします。消費される値は `ValueError`（`unsupported`
  として報告）で検証します: manifest の `captioner` 節の未知キー（typo 等）は
  拒否し、`decoder_layers` / `decoder_attention_heads` / `decoder_head_dim` /
  `image_size` / `max_new_tokens` は正の整数（bool・float は切り捨てず拒否）で
  実用上限（`decoder_layers <= 1000000`、`decoder_attention_heads <= 4096`、
  `decoder_head_dim <= 4096`、`image_size <= 2048`（float32 CHW で約 48 MiB）、
  `max_new_tokens <= 4096`）以下、組合せ上限
  （`decoder_attention_heads * decoder_head_dim <= 16384`、
  `decoder_layers * decoder_attention_heads * decoder_head_dim <= 4194304`）、
  `d_model` を指定する場合は `decoder_head_dim` 併記時も正の整数で
  `decoder_attention_heads` で割り切れることを検証し、両方ある場合は
  `decoder_head_dim == d_model // decoder_attention_heads` も照合する。
  `d_model` / `decoder_head_dim` の明示 `null` は拒否、`normalize_mean` /
  `normalize_std` は長さ 3 の有限数で float32 変換後も有限（std は float32 で
  0 以外）かつ x∈[0,1] で `(x - mean) / std` の float32 結果が有限であること
  （subnormal std や商がオーバーフローする組は拒否）、`eos_token_id` /
  `decoder_start_token_id` は非負の符号付き 64-bit 整数（語彙範囲は構築時に
  解析済み tokenizer のサイズと照合）、`tasks` はある場合に文字列から空でない
  文字列への dict（`null` は拒否、無指定か `{}` が空）で、読み取り専用として
  公開し `CaptionerConfig` はハッシュ可能（hash は検証済みフィールドだけを対象と
  するため未検証フィールドに任意値が入っても壊れない）、`default_task` は
  文字列。未使用の `image_seq_length` / `bos_token_id` / `pad_token_id` は
  検証しません。`preprocessor_config.json` は `O_NONBLOCK` で開いて `fstat` で
  開いた実体が通常ファイルであることを確認し（stat→open の差し替え競合を閉じる）、
  実読込上限 64 KiB（最大 64 KiB + 1 バイトだけ読み、FIFO・デバイス symlink・
  stat 後の差し替え・成長ファイルも含めて上限超過は `bilinear`）、欠落・過大・
  解析不能（深いネストの `RecursionError` や桁数超過の `ValueError` を含む）も
  `bilinear` にフォールバックします。resampling の許容名は core の単一表を
  import します。役割ファイル重複は解決パスと既存通常ファイルの
  `(st_dev, st_ino)` の両方で検出し（hardlink も拒否。`st_ino` が 0 の FS では
  inode 判定を行わない）、役割ファイルと同じ解決パスまたは inode を指す
  tokenizer パスも同様に拒否します。全構築・検証診断は単一行かつ有界（表示名
  100 文字は上限までの先頭だけを走査して切り詰め、パス 200 文字、例外型名
  100 文字、例外詳細 500 文字、制御文字を escape、一覧は先頭 5 件＋残件数。
  unknown `model_id`/model type、欠落パス、安全でない/曖昧な名前、不正 KV 名、
  manifest/`model_files` 未知キー、tokenizer/ONNX Runtime 例外文、`get_string`
  由来文字列を含む）です。型名取得や例外文字列化が失敗しても既定の有界名へ
  倒します。tokenizer の語彙サイズは 10,000,000 を上限とし、超過は有界な
  `ImportError` にします。
- **引数と直接構築**: `build_captioner(model_id, models_root, *, onnx_threads=0,
  resource_root=None, get_string=None, base_dir=None)` の `onnx_threads` は 4
  セッションの `intra_op_num_threads` 上限（0 は ORT 既定）、`resource_root` は
  `models_root` の後に検索する同梱設定ルート、`get_string` はメッセージ差し替え、
  `base_dir` はランタイム準備へ渡す基準ディレクトリです。
  `Florence2Captioner(config, get_string=None, intra_op_num_threads=0, *,
  model_files=None, tokenizer_path=None, base_dir=None)` は `CaptionerConfig` から
  直接構築します（duck-typed config は `ValueError`、`CaptionerConfig.model_dir`
  は `pathlib.Path` 必須。`build_captioner_config(model_dir, model_config)` も
  `pathlib.Path` と dict manifest 必須で、それ以外は `ValueError`）。
  `model_files` は役割ごとの ONNX パス、`tokenizer_path` は tokenizer パスの上書きで、
  省略時は `config.model_dir` 配下の固定配置）。直接渡すモデルファイルと
  tokenizer パスは FIFO・デバイスファイルを拒否し（既存の非通常ファイルは
  `ValueError`）、`model_files` は 4 役割名をキーとするマッピングで値はパス必須、
  `tokenizer_path` と `base_dir` はパス必須（bytes を返す PathLike は拒否）、
  `get_string` は指定時に callable 必須（`__bool__` が False の callable も保持し、
  不正は `ValueError`）。引数型検証は依存確認より前に実行するため extra 未導入でも
  不正引数は `ValueError`、依存不足は従来どおり `ImportError` です。空文字の
  ルートや不正型のルートは cwd を検索せず `build_captioner` の有界な `error`
  結果で返します。直接指定の `intra_op_num_threads` も `build_captioner` の
  `onnx_threads` と同様に正規化・クランプします。`CaptionerConfig` は構築時に
  同じ消費フィールドを検証し（`max_new_tokens <= 0`、`image_size <= 0`、dict でない
  `tasks`、空の task prompt、未知の `resampling` 名、範囲外の token id 等は
  `ValueError`）、直接構築でも manifest 経路と同じ不正値を拒否します。resampling は
  `resampling_filter` が受け付ける 6 名のいずれか必須です（タイポは拒否、manifest の
  `preprocessor_config.json` 読み込みは従来どおり無い・読めない・未知なら
  `bilinear` フォールバック）。`model_files` のキーは 4 役割名のみを受け付け
  （未知キーは無言で無視せず `ValueError`）、同じ解決パスまたは同じ
  `(st_dev, st_ino)` inode を 2 役割に割り当てることも拒否します。4 セッションは
  `tokenizer.json` を解析した後に構築するため、破損・欠落した tokenizer は
  セッション構築前に失敗します。tokenizer ファイルは非ブロッキングで開いて
  `fstat` で実体を確認しバイト列を読み、`from_buffer` が使える実装
  （固定版 `tokenizers` 0.23.1）ではそのバイト列から解析して stat→open の
  FIFO 差し替えを閉じます。`from_file` の例外と不正な戻り値（callable な
  `encode`/`decode`/`get_vocab_size` の欠落、正の整数でない・上限超過の語彙
  サイズ）は元のエラーを保持して `ImportError` に正規化し、`Tokenizer` /
  `from_file` の遅延属性失敗も同様です。続いて `eos_token_id` /
  `decoder_start_token_id` を tokenizer の語彙サイズと照合します。decoder は必須の
  基本入力名と `logits` 出力の存在を照合し、KV 層番号は正規表記（ASCII 数字・`0`
  以外の先行ゼロなし・6 桁以下）で `decoder_layers` と両方向完全一致することを
  要求します（余剰 KV 層は拒否）。残り 3 セッション（vision encoder は
  `pixel_values`、embedding は `input_ids`、encoder は `inputs_embeds` と
  `attention_mask`）は必須入力名と 3 出力（image features / token embeddings /
  encoder hidden state）を構築時に照合します。可変長の sequence 次元は入力では
  symbolic/動的必須（固定値・0 は拒否）、出力では symbolic または正の静的値
  （0 は拒否）とし、静的 logits は `(1, 1, vocab)`、present KV の系列次元は
  動的必須です。さらに比較可能な静的 int 次元と宣言 tensor 型を固定契約に
  照らして照合します
  （`pixel_values` は `[1, 3, image_size, image_size]` の float32、int64 の
  token/attention id、encoder/decoder の embedding と encoder hidden states の
  最終次元は `decoder_attention_heads * decoder_head_dim`、bool の
  `use_cache_branch`、静的なら KV の batch/heads/head_dim と past 長 0、静的なら
  `logits` 最終次元は解析済み tokenizer の語彙サイズ、float の
  `logits`/`present.*`）。静的な負次元（制約の無い位置も含む）と空 shape リスト
  （rank 0）は期待 rank・次元不一致として拒否し、symbolic/`None`/動的次元と
  未知の型は照合しません。
  ONNX Runtime の Python API は余剰グラフ入力が任意入力かを区別できないため、
  その他の余剰入力名（decoder の非 KV 入力を含む）は拒否しません。不一致は
  `ValueError`（`build_captioner` では `kind="error"`、診断は短い一覧に上限）です。
  `generate` は非文字列・空・空白のみの task prompt を画像前処理前に拒否し、
  トークン 0 件に符号化される prompt も vision encoder 実行前に拒否します。
  tokenizer の encode 戻り値（`.ids` が `[0, vocab_size)` の int の list/tuple）、
  生成 id（デコードで再利用する前に検証）、logits の実行時形状
  `(1, 1, vocab_size)`（batch 1・seq 1・語彙次元完全一致。小さい側も拒否）、
  decode 戻り値（`str` 必須）も検証し、破損・例外は `ImportError` に正規化します。
  ONNX Runtime の import も任意例外を欠落依存の `ImportError` に
  正規化します。
  `CaptionerConfig` のフィールド名と既定値は層A の保証対象です
  （Public API contract を参照）。
- **1 枚単位の入口**: `Florence2Captioner.generate(image, task_prompt,
  stop_checker=None)` が 4 セッションを KV-cache 契約どおりに実行し
  `(text, cancelled)` を返します。`stop_checker` は 1 トークンごとに 1 回呼ばれ、
  `cancelled=True` の `text` は途中断片なので既存 caption へ上書きしてはなりません。
  画像列の反復・既存ファイル判定・書き込み/配置・進捗/停止 UI は利用側に残ります。
  同一 captioner インスタンスの並行 `generate` 呼び出しは保証外で、利用側が直列化
  します（タガーと同じ）。
- **結果**: `build_captioner` は `CaptionerBuildResult`（`captioner` / `entry` /
  `reason` / `model_dir` / `kind`）を返します。`kind` は `BuildResult` と同じ
  `ok` / `missing` / `unknown_model` / `unsupported` / `error` で、`captioner` を
  使えるのは `ok` のときだけです。`unknown_model` は `entry`/`model_dir` が `None`。
  非 captioner モデルと不正設定は `unsupported`（前者は `captioner`/`model_dir` が
  `None`、後者は `entry`/`model_dir` 設定）、captioner エントリ確定後の
  ファイル欠落・依存不足・安全でない/曖昧なファイル名・構築時例外（破損 ONNX /
  tokenizer 等）は `missing` または `error` として `entry`/`model_dir` を保持します。
  不足依存は `error` として `reason` に `ImportError` と不足依存名を返します:
  `tokenizers` は `tagger_engine[captioner]` extra、`onnxruntime` は固定版の
  provider extra（`tagger_engine[cpu]` / `tagger_engine[gpu]` /
  `tagger_engine[directml]`、例 `tagger_engine[cpu,captioner]`）を案内します。
  `onnxruntime` または `tokenizers` が導入済みで import に失敗した場合
  （`tokenizers` の `Tokenizer` 属性欠落を含む）は、extra 再導入ではなく
  元の例外内容を残します。
- **ゲート**: 実モデル資産は同梱しないため CI に**実モデル golden ゲートは
  ありません**。captioner の構築・実行経路は合成 4 ONNX＋極小 tokenizer の
  fixture（`tests/test_captioner.py`）で検証し、ライブラリ責務分のアプリ側
  caption テスト（設定検証・resampling フォールバック・alpha 合成・EXIF 回転・
  resampling 選択）もここへ移しました。

## Model configuration (`model_config.json`)

Each model directory carries a `model_config.json`; `build_inference_config`
reads its `inference` / `tags_csv` blocks. Omitted keys keep their defaults, so
manifests that use only documented values keep working unchanged; the
resampling validation below is a breaking change for a manifest that relied on
an unrecognised value being silently accepted.

- `inference.max_batch` (optional) declares the model's batch upper bound:
  - a positive integer applies to every provider class;
  - an object maps provider classes to positive integers: `"gpu"` (the GPU
    execution providers: CUDA, DirectML and TensorRT) and `"cpu"`
    (`CPUExecutionProvider`). Per-EP keys are not supported: one cap covers
    the whole `gpu` class.
  - Omitting the key means no cap. The key's presence is what is validated: an
    explicit `null`, unknown keys, and non-positive or non-integer values
    (booleans included) are invalid and reported through `unsupported_reason`.
    An empty object `{}` is accepted and means no cap; a map that lists only
    one class (for example `{"gpu": 2}`) caps only that class — the other class
    has no declared cap.

  The declared cap applies to the automatic batch value **and** to an explicit
  `batch_setting`: a request above the cap is clamped down to the cap (not
  rejected). Workers are not affected. A model whose ONNX graph declares a
  fixed batch dimension keeps that dimension even when it exceeds the declared
  cap (the fixed dimension takes precedence without a warning, as before).
  Models without the key are unchanged (no cap). The cap is applied by the
  pipeline entry points (`run_tagging`, `collect_tag_results`,
  `iter_tag_results`); direct low-level calls (`infer_prepared`,
  `infer_prepared_scores`, `infer_batch`) run the batch the caller passes and
  are not clamped. Declaration example — the measured limits for the Mexes
  PixAI Tagger v1.0 FP16 export (`gpu` = 2, measured on CUDA with a 12 GB card
  where batch 4 exhausted VRAM; this is **not** a DirectML-verified limit —
  DirectML is unverified; `cpu` = 1):

  ```json
  {
    "inference": {
      "max_batch": {"gpu": 2, "cpu": 1}
    }
  }
  ```

- `inference.resampling` (optional, default `lanczos`) accepts the same names
  as `resampling_filter`: `nearest`, `bilinear`, `bicubic`, `lanczos`, `box`,
  `hamming`. Surrounding whitespace and letter case are normalized for the
  check, but the configured string is kept as written (so valid values, even
  with case or whitespace, behave exactly as before). A missing key keeps the
  default. Any other value — an unknown name, `null`, an empty string or a
  non-string — is no longer silently mapped to `lanczos`: it is reported
  through `unsupported_reason` and the model is treated as unsupported. This is
  a breaking change for a manifest that relied on that silent fallback; no
  such manifest is known in the bundled model set. To migrate, set
  `inference.resampling` to one of the six allowed names or remove the key.
  Valid values and manifests without the key are unaffected.

### Adding a tagger model (English)

A new tagger model does not need engine code changes when it fits the
preprocessing and output contract below. Put a directory directly under a
models root with `model_config.json`, the ONNX file and the tag file:

```
<models_root>/<directory>/
    model_config.json
    model.onnx                 # or the single .onnx file named in network.files
    selected_tags.csv          # or tags_csv.file_name / selected_tags*.csv fallback
```

How `discover_models(models_roots, pixai_model_dir)` finds entries:

- Roots are scanned in order (`models_root`, then optional `resource_root`).
  Only **immediate child directories** containing a regular `model_config.json`
  are considered, in directory-name order within each root. If the same
  directory name exists in multiple roots, the first root wins. `model_dir` is
  always `<models_root>/<directory>` (the first/user-writable root), even when
  the config itself was read from `resource_root`.
- `model_config.json` must be a UTF-8 JSON object. An unreadable/invalid JSON
  file, non-object, invalid `model_id`, unknown `model_type`, or duplicate
  `model_id` is skipped (with a debug log).
- `model_id` (optional): defaults to the directory name; must be a non-empty
  string after trimming; the first duplicate wins. `pixai-tagger-v0.9` is the
  reserved synthesized pseudo-entry (no `model_config.json` on disk); a
  manifest using that ID is skipped as a duplicate.
- `model_type` (optional): defaults to `"tagger"` and accepts only `"tagger"` /
  `"captioner"`. Set `"tagger"` (or omit) for a tagger; a captioner entry is
  rejected by `build_tagger` as `unsupported`.
- `model_name` (optional): display name string; defaults to `model_id` when
  omitted, non-string, or blank.
- **Display order**: listed IDs use the curated order in
  `_MODEL_DISPLAY_ORDER`: `pixai-tagger-v1.0`, `pixai-tagger-v0.9`,
  `wd_eva02_large_v3`, `oppaioracle_v1_1`, `camie_tagger_v2`,
  `cl_tagger_1_02`, `cl_tagger_v2_01a`, `wd14_convnextv2`,
  `wd_eva02_2026_canary`, `florence2_base_ft`. Any `model_id` not in that list
  is accepted and sorted **after all listed IDs, alphabetically by
  `model_id`** (`order.get(id, len(order)), id`). The relative order among
  unlisted IDs can therefore change when another unlisted ID is added; adding a
  model does not change the position of listed IDs.
- `manual_download` (optional, truthy): hides the entry until all files declared
  in `network.files` are present. When truthy, `network.files` must be a
  non-empty object and every key must exist as a file under the resolved model
  directory (`<models_root>/<directory>/<filename>`); otherwise the model is
  omitted from `discover_models` (debug log). Once complete it behaves like any
  other model.

Manifest keys read by the tagger engine (only these keys have read sites in
`tagger_engine`; consumer-only metadata such as `license`, `ui.supports_*`, or
`tags_csv.default_category` is not read by this package):

- **`network` / `network.files`** (object mapping filename to URL string): the
  engine reads the mapping keys as the declared download/required file names;
  values are used by the consumer/downloader. For ONNX resolution
  (`primary_onnx_file_name`): exactly one key ending in `.onnx` is used; if
  there are zero or multiple such keys, `"model.onnx"` is used when present,
  otherwise the fallback is `"model.onnx"` (with a debug log). ONNX and
  `tags_csv.file_name` must be safe single path components: non-empty string,
  not `.` or `..`, and containing no `/`, `\`, or `:`; unsafe names make
  `build_tagger` return `kind="error"`.
- **`inference`** (object; missing/non-object means all defaults):

  | Key | Type / allowed values | Default | Behavior on invalid value |
  |---|---|---|---|
  | `input_size` | positive integer (not bool) | `448` | falls back to 448 and records `unsupported_reason` |
  | `layout` | `"nchw"` or `"nhwc"` | `"nchw"` | raises `ValueError` (build result `error`) |
  | `channel_order` | `"rgb"` or `"bgr"` | `"rgb"` | raises `ValueError` (build result `error`) |
  | `rescale_to_unit` | boolean | `true` | falls back to `true` and records `unsupported_reason` |
  | `pad_color_rgb` | list/tuple of 3 integers 0–255; `null` also accepted | `[0, 0, 0]` | falls back to default and records `unsupported_reason` |
  | `alpha_background_rgb` | list/tuple of 3 integers 0–255, or `null` | `[255, 255, 255]` | falls back to white and records `unsupported_reason`; `null` disables alpha flattening and uses `convert("RGB")` |
  | `normalize_mean`, `normalize_std` | each `null` or list/tuple of exactly 3 non-bool numbers | `[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]` | wrong type/length raises `ValueError` (`error`); non-finite values or `std <= 0` disable both (set `null`) and record `unsupported_reason`; if either is `null`, normalization is skipped |
  | `extra_inputs` | list/tuple of strings | `[]` | falls back to `[]` and records `unsupported_reason`; the only generated extra input is `padding_mask` (bool, `[N, input_size, input_size]`); any other name makes the session `unsupported` |
  | `output_name` | string or `null` (stored as `InferenceConfig.output_name_hint`) | `null` | non-string falls back to `null` and records `unsupported_reason` |
  | `output_activation` | `"sigmoid"` or `"none"` | `"sigmoid"` | raises `ValueError` (`error`) |
  | `resampling` | `nearest`, `bilinear`, `bicubic`, `lanczos`, `box`, `hamming` (case/outer whitespace ignored for validation; original string kept) | `"lanczos"` | unknown/invalid falls back to `lanczos` and records `unsupported_reason` |
  | `max_batch` | omitted = no cap; positive integer (all classes); or object with only `"gpu"`/`"cpu"` keys and positive integer values; `{}` = no cap | omitted (no cap) | explicit `null`, unknown keys, non-positive/non-integer/bool values disable the cap and record `unsupported_reason` |

  `max_batch` caps automatic and explicit batch settings in the pipeline entry
  points (`run_tagging`, `collect_tag_results`, `iter_tag_results`); direct
  low-level calls (`infer_prepared`, `infer_prepared_scores`, `infer_batch`) are
  not clamped. A fixed ONNX batch dimension takes precedence over the declared
  cap in the pipeline (see the example in the `max_batch` bullet above).
  `output_name` resolution order: use the hint if it is present in session
  outputs; otherwise if there is exactly one output use it; otherwise try
  `"prediction"` then `"logits"`; if still ambiguous the tagger is
  `unsupported` (`出力テンソルを特定できません`).
- **`tags_csv`** (object; missing/non-object means defaults):
  - `file_name` (optional string): safe single path component resolved relative
    to the model directory. Unsafe name -> `kind="error"`; missing file ->
    `kind="missing"`. If omitted or empty, the engine searches the model
    directory in order: `selected_tags.csv`, `selected_tags_v3.csv`,
    `selected_tags_v3c.csv`, then sorted `selected_tags*.csv`; the first
    existing file is used.
  - `format` (default `"pixai6col"`): one of `pixai6col`, `simple3col`,
    `wd4col`, `idx_json`, `pixai_v1_config`, `camie_metadata_json`. The builder
    does not validate this value; an unknown format fails in
    `load_selected_tags` with `ValueError` (build result `error`). Loader shapes:
    - `pixai6col`: CSV with header skipped; columns by zero-based index: name
      at 2, category at 3, count at 4 (non-integer/blank -> `None`), IPS JSON
      list at 5.
    - `simple3col`: header skipped; name at 1, category at 2.
    - `wd4col`: header skipped; name at 1, category at 2, count at 3.
    - `idx_json`: JSON index mapping in v1 form (`{"<idx>": {"tag": ..., "category": ...}}`),
      v2 form (`idx_to_tag` / `tag_to_category` / optional `idx_to_category`),
      a list of `{"tag"|"name": ..., "category": ...}`, or a dict with a `tags`
      list; numeric index keys must be contiguous from 0 and duplicates are
      rejected.
    - `pixai_v1_config`: JSON object with ordered `tags` list and
      `tags_split` list of `[category_name, count]` pairs covering all tags.
    - `camie_metadata_json`: JSON with
      `dataset_info.tag_mapping.idx_to_tag` and `tag_to_category` (contiguous
      numeric indices).
    Category names are matched case-insensitively; an unrecognized category is
    mapped to `general` so tag rows are never dropped.
- **`ui`** (object; defaults apply for missing keys):
  - `categories`: list of category name strings (default
    `["general", "character"]`); recognized names are `general`, `character`,
    `rating`, `copyright`, `artist`, `meta`, `model`, `quality`, `year`,
    `style`. These select which categories are seeded; in enum-keyed seeding an
    unknown name is skipped.
  - `default_threshold`: number; fallback threshold for categories without a
    category-specific value; default `0.40` for `general`, otherwise `0.50`
    (with the character rule below).
  - `default_character_threshold`: number; character override; precedence is
    `default_thresholds["character"]` (if present) -> this key ->
    `default_threshold` -> `0.85`.
  - `default_thresholds`: object mapping category name to number; highest
    precedence per category (checked before `default_threshold` /
    `default_character_threshold`).
  - `default_limits`: object mapping category name to integer; highest
    precedence per-category max-tag limit (fallbacks: `general` 55,
    `character` 1, others 0).

Example manifest for a manually downloaded tagger:

```json
{
  "model_id": "my-tagger",
  "model_name": "My Tagger",
  "model_type": "tagger",
  "manual_download": true,
  "network": {
    "files": {
      "model.onnx": "https://example.invalid/my-tagger/model.onnx",
      "selected_tags.csv": "https://example.invalid/my-tagger/selected_tags.csv"
    }
  },
  "inference": {
    "input_size": 448,
    "layout": "nchw",
    "channel_order": "rgb",
    "rescale_to_unit": true,
    "pad_color_rgb": [0, 0, 0],
    "alpha_background_rgb": [255, 255, 255],
    "normalize_mean": [0.485, 0.456, 0.406],
    "normalize_std": [0.229, 0.224, 0.225],
    "extra_inputs": [],
    "output_name": null,
    "output_activation": "sigmoid",
    "resampling": "lanczos",
    "max_batch": {"gpu": 2, "cpu": 1}
  },
  "tags_csv": {
    "file_name": "selected_tags.csv",
    "format": "pixai6col"
  },
  "ui": {
    "categories": ["general", "character"],
    "default_threshold": 0.40,
    "default_character_threshold": 0.85,
    "default_thresholds": {"general": 0.40},
    "default_limits": {"general": 55, "character": 1}
  }
}
```

What configuration cannot express (these require code changes, not another
manifest key): arbitrary preprocessing steps or image transforms (only the
fixed Pillow decode/EXIF/alpha-flatten/aspect-fit resize/center-pad sequence
above; normalization is a 3-element mean/std only); extra model inputs other
than the generated `padding_mask` (an unknown extra input name makes the tagger
unsupported); a different tag-file syntax (only the six formats above exist);
a different output contract (the main input must be 4D `tensor(float)` with 3
channels and fixed spatial dimensions matching `input_size`; fixed batch must
be <= 64; the selected output must be a 2D score tensor whose runtime rows equal
the batch and columns are at least the tag count, with float/float16/double/
integer/bool metadata accepted; activations are only `sigmoid` and `none`;
extra columns beyond the tag count are ignored); and changing the curated
display-order position of an ID requires updating `_MODEL_DISPLAY_ORDER` in the
engine. A model with special preprocessing or an incompatible output format
needs a carefully reviewed engine extension rather than guessing new manifest
fields.

### tagger モデルの追加方法（日本語）

新しい tagger モデルは、下記の前処理・出力契約に収まる範囲ならエンジン側の
コード変更なしで追加できます。models ルート直下にディレクトリを作り、
`model_config.json`、ONNX ファイル、タグファイルを置きます:

```
<models_root>/<directory>/
    model_config.json
    model.onnx                 # または network.files で指定した唯一の .onnx
    selected_tags.csv          # または tags_csv.file_name / selected_tags*.csv
```

`discover_models(models_roots, pixai_model_dir)` の列挙規則:

- ルートは指定順（`models_root`、必要なら `resource_root`）に走査します。
  各ルート直下の**直接の子ディレクトリ**だけをディレクトリ名順に調べ、
  通常ファイル `model_config.json` があるものだけを対象にします。同じ
  ディレクトリ名が複数ルートにある場合は先のルートを採用し、`model_dir` は
  常に `<models_root>/<directory>`（先頭のユーザー書き込み可能ルート）です
  （`resource_root` から読んだ設定でも同じ）。
- `model_config.json` は UTF-8 の JSON オブジェクトである必要があります。
  読めない/不正 JSON、オブジェクト以外、不正な `model_id`、未知の
  `model_type`、重複 `model_id` はデバッグログを残して列挙から除外されます。
- `model_id`（任意）: 省略時はディレクトリ名。前後空白除去後の非空文字列が
  必要で、重複時は最初の1件だけ採用。`pixai-tagger-v0.9` はコード内で合成
  される予約済み疑似エントリ（ディスク上の `model_config.json` 不要）で、
  同じ ID のマニフェストは重複として除外されます。
- `model_type`（任意）: 既定は `"tagger"`、`"tagger"` / `"captioner"` のみ
  有効。tagger では `"tagger"` 指定または省略にします（captioner エントリは
  `build_tagger` で `unsupported` になります）。
- `model_name`（任意）: 表示名の文字列。省略・文字列以外・空白のみなら
  `model_id` にフォールバックします。
- **表示順**: 登録済み ID は `_MODEL_DISPLAY_ORDER` の固定順
  （`pixai-tagger-v1.0`, `pixai-tagger-v0.9`, `wd_eva02_large_v3`,
  `oppaioracle_v1_1`, `camie_tagger_v2`, `cl_tagger_1_02`,
  `cl_tagger_v2_01a`, `wd14_convnextv2`, `wd_eva02_2026_canary`,
  `florence2_base_ft`）に並びます。リストに無い `model_id` も追加可能で、
  **全登録 ID の後ろに `model_id` の昇順**（`order.get(id, len(order)), id`）
  で並びます。未登録 ID 同士の相対順は別の未登録 ID 追加で変わり得ますが、
  登録済み ID の位置は変わりません。
- `manual_download`（任意、真値）: 真の間は `network.files` に宣言した全
  ファイルが揃うまでエントリを表示しません。真の場合は `network.files` が
  非空オブジェクトで、その全キーが解決後のモデルディレクトリ
  （`<models_root>/<directory>/<filename>`）にファイルとして存在する必要が
  あります。1つでも欠ける・`network.files` が無い/空なら列挙から隠され
  ます（デバッグログ）。揃えば通常モデルと同じように表示・構築されます。

tagger エンジンが実際に読むマニフェストキー（`tagger_engine` 内に読み取り
箇所があるキーだけを記載します。`license`、`ui.supports_*`、
`tags_csv.default_category` などの利用側メタデータは本パッケージでは読み
ません）:

- **`network` / `network.files`**（ファイル名 → URL 文字列のオブジェクト）:
  エンジンはダウンロード/必須ファイル名としてキーを読み、値は利用側の
  ダウンローダー向けです。ONNX 解決（`primary_onnx_file_name`）は、キーの
  うち `.onnx` で終わるものがちょうど1件ならそれを採用し、0件または複数件
  なら `"model.onnx"` があればそれを、無ければ `"model.onnx"` にフォール
  バックします（デバッグログ）。ONNX 名と `tags_csv.file_name` は安全な単一
  パス要素（空でない文字列、`.`/`..` 以外、`/`・`\`・`:` を含まない）が
  必要で、不正なら `build_tagger` は `kind="error"` を返します。
- **`inference`**（オブジェクト。無い/オブジェクト以外なら全項目既定値）:

  | キー | 型・許容値 | 既定値 | 不正時の挙動 |
  |---|---|---|---|
  | `input_size` | 正の整数（bool 不可） | `448` | 448 に戻し `unsupported_reason` を記録 |
  | `layout` | `"nchw"` / `"nhwc"` | `"nchw"` | `ValueError`（構築結果 `error`） |
  | `channel_order` | `"rgb"` / `"bgr"` | `"rgb"` | `ValueError`（`error`） |
  | `rescale_to_unit` | 真偽値 | `true` | `true` に戻し `unsupported_reason` |
  | `pad_color_rgb` | 0–255 の整数3要素の配列/タプル、`null` も可 | `[0, 0, 0]` | 既定値に戻し `unsupported_reason` |
  | `alpha_background_rgb` | 0–255 の整数3要素の配列/タプル、または `null` | `[255, 255, 255]` | 白に戻し `unsupported_reason`。`null` は透過合成を行わず `convert("RGB")` |
  | `normalize_mean`, `normalize_std` | 各 `null` または非 bool 数値3要素の配列/タプル | `[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]` | 型/要素数不正は `ValueError`（`error`）。非有限・`std <= 0` は両方 `null` にして正規化無効＋`unsupported_reason`。どちらかが `null` なら正規化なし |
  | `extra_inputs` | 文字列の配列/タプル | `[]` | `[]` に戻し `unsupported_reason`。エンジンが生成できる追加入力は `padding_mask`（bool、`[N, input_size, input_size]`）のみで、それ以外の名前はセッション `unsupported` |
  | `output_name` | 文字列または `null`（`InferenceConfig.output_name_hint` に保持） | `null` | 文字列以外は `null` に戻し `unsupported_reason` |
  | `output_activation` | `"sigmoid"` / `"none"` | `"sigmoid"` | `ValueError`（`error`） |
  | `resampling` | `nearest` / `bilinear` / `bicubic` / `lanczos` / `box` / `hamming`（検証時は大小文字・前後空白を無視、保持は元文字列） | `"lanczos"` | 未知/不正は `lanczos` に戻し `unsupported_reason` |
  | `max_batch` | 省略=上限なし、正の整数=全クラス、`"gpu"`/`"cpu"` のみのキーと正の整数値のオブジェクト、`{}`=上限なし | 省略（上限なし） | 明示 `null`、未知キー、非正/非整数/bool は上限なしにして `unsupported_reason` |

  `max_batch` はパイプライン入口（`run_tagging`、`collect_tag_results`、
  `iter_tag_results`）の自動・明示 batch の両方に上限として効きます。低水準
  呼び出し（`infer_prepared`、`infer_prepared_scores`、`infer_batch`）は
  クランプしません。ONNX の固定 batch 次元がある場合はパイプラインで宣言
  上限より固定次元が優先されます。`output_name` の解決順は、ヒントがセッション
  出力に存在すれば採用、無ければ出力が1件ならそれ、複数なら `"prediction"` →
  `"logits"` の順で探し、特定できなければ `unsupported`
  （`出力テンソルを特定できません`）です。
- **`tags_csv`**（オブジェクト。無い/オブジェクト以外なら既定値）:
  - `file_name`（任意文字列）: モデルディレクトリ基準の安全な単一パス要素。
    不正名は `kind="error"`、ファイル欠落は `kind="missing"`。省略/空なら
    モデルディレクトリを `selected_tags.csv` → `selected_tags_v3.csv` →
    `selected_tags_v3c.csv` → 名前順の `selected_tags*.csv` の順で検索し、
    最初に見つかった既存ファイルを使います。
  - `format`（既定 `"pixai6col"`）: `pixai6col`、`simple3col`、`wd4col`、
    `idx_json`、`pixai_v1_config`、`camie_metadata_json` のいずれか。設定
    ビルダーでは検証されず、未知の名前は `load_selected_tags` で `ValueError`
    （構築結果 `error`）になります。各形式:
    - `pixai6col`: ヘッダー行を読み飛ばす CSV。0 始まりで列2=タグ名、列3=カテゴリ、列4=件数（空/非整数は `None`）、列5=IPS の JSON 配列。
    - `simple3col`: ヘッダー読み飛ばし、列1=タグ名、列2=カテゴリ。
    - `wd4col`: ヘッダー読み飛ばし、列1=タグ名、列2=カテゴリ、列3=件数。
    - `idx_json`: v1 形式（`{"<idx>": {"tag": ..., "category": ...}}`）、v2 形式（`idx_to_tag` / `tag_to_category` / 任意の `idx_to_category`）、`{"tag"|"name": ..., "category": ...}` の配列、または `tags` 配列を持つオブジェクト。数値インデックスは 0 から連番で、重複キーは拒否。
    - `pixai_v1_config`: 順序付き `tags` 配列と、全タグを覆う `[category_name, count]` の `tags_split` 配列を持つ JSON。
    - `camie_metadata_json`: `dataset_info.tag_mapping.idx_to_tag` と `tag_to_category`（連番数値インデックス）を持つ JSON。
    カテゴリ名は大小文字を無視して照合し、未知カテゴリは行を落とさず
    `general` に割り当てます。
- **`ui`**（オブジェクト。無いキーは既定値）:
  - `categories`: カテゴリ名文字列の配列（既定 `["general", "character"]`）。認識名は `general`, `character`, `rating`, `copyright`, `artist`, `meta`, `model`, `quality`, `year`, `style`。列挙対象カテゴリを選び、enum キー生成では未知名を無視します。
  - `default_threshold`: 数値。カテゴリ別値が無い場合の既定しきい値。`general` は既定 `0.40`、それ以外は `0.50`（`character` は次項優先）。
  - `default_character_threshold`: 数値。`character` 用上書き。優先順位は `default_thresholds["character"]` → 本キー → `default_threshold` → `0.85`。
  - `default_thresholds`: カテゴリ名 → 数値のオブジェクト。カテゴリ別の最優先しきい値（`default_threshold` 等より先に参照）。
  - `default_limits`: カテゴリ名 → 整数のオブジェクト。カテゴリ別の最優先最大タグ数（既定値: `general` 55、`character` 1、その他 0）。

手動ダウンロード用 tagger のマニフェスト例:

```json
{
  "model_id": "my-tagger",
  "model_name": "My Tagger",
  "model_type": "tagger",
  "manual_download": true,
  "network": {
    "files": {
      "model.onnx": "https://example.invalid/my-tagger/model.onnx",
      "selected_tags.csv": "https://example.invalid/my-tagger/selected_tags.csv"
    }
  },
  "inference": {
    "input_size": 448,
    "layout": "nchw",
    "channel_order": "rgb",
    "rescale_to_unit": true,
    "pad_color_rgb": [0, 0, 0],
    "alpha_background_rgb": [255, 255, 255],
    "normalize_mean": [0.485, 0.456, 0.406],
    "normalize_std": [0.229, 0.224, 0.225],
    "extra_inputs": [],
    "output_name": null,
    "output_activation": "sigmoid",
    "resampling": "lanczos",
    "max_batch": {"gpu": 2, "cpu": 1}
  },
  "tags_csv": {
    "file_name": "selected_tags.csv",
    "format": "pixai6col"
  },
  "ui": {
    "categories": ["general", "character"],
    "default_threshold": 0.40,
    "default_character_threshold": 0.85,
    "default_thresholds": {"general": 0.40},
    "default_limits": {"general": 55, "character": 1}
  }
}
```

config で表現できない範囲（新しいマニフェストキーではなくコード拡張が
必要なもの）: 任意の前処理・画像変換（上記の固定 Pillow デコード / EXIF /
alpha 合成 / 縦横比維持 resize / 中央パディング列以外は不可、正規化も
3要素 mean/std のみ）；生成済み `padding_mask` 以外の追加入力（未知の
追加入力名は tagger を `unsupported` にします）；上記6形式以外のタグ
ファイル構文；異なる出力契約（主入力は 4 次元 `tensor(float)`、3 チャネル、
固定空間次元は `input_size` と一致、固定 batch は 64 以下；選択出力は
2 次元スコアテンソルで実行時行数=バッチ、列数>=タグ数、メタデータ型は
float/float16/double/整数/bool を許容、活性化は `sigmoid` と `none` のみ、
タグ数超過列は無視）；および既存 ID の表示順位置の変更（エンジン内の
`_MODEL_DISPLAY_ORDER` 更新が必要）。特殊な前処理や既存想定と違う出力形式の
モデルは、新しい manifest 項目を推測で足すのではなく、エンジン側の拡張を
レビュー付きで追加する必要があります。


## Public API contract

This section is the contract. It is enforced by
`tests/test_public_api_contract.py`, which pins the `__all__` name set, checks
that every name listed below is importable, and checks that `__version__`
matches `pyproject.toml`. Adding a guaranteed name means updating this section,
`__all__` and that test together.

### Layer A — guaranteed API

Stable for the 0.x line: only a breaking change (see
[Versioning and compatibility policy](#versioning-and-compatibility-policy))
may alter these names, their argument meanings/defaults, or their return values.

- Construction: `build_tagger`, `BuildResult`. `BuildResult.kind` is one of
  `ok` / `missing` / `unknown_model` / `unsupported` / `error`; failures are
  returned through `kind` and `reason`, never raised as exceptions for
  "the model is simply not there". `tagger` is usable only when `kind == "ok"`;
  `unsupported` comes in two shapes — a non-tagger model type returns
  `tagger is None` with `entry` set, while a built but unusable tagger returns
  a non-`None` `tagger` that must not be used for inference (see
  [Usage](#usage) for the full per-kind field matrix). `missing` covers both a
  missing model file and a construction-time `FileNotFoundError` such as a
  missing tag CSV, where `entry` / `model_path` stay `None`.
- Captioner: `build_captioner`, `CaptionerBuildResult`, `CaptionerConfig`,
  `build_captioner_config`, `Florence2Captioner`, and `Florence2Captioner`'s
  method `generate` and public attribute `config`. `Florence2Captioner`'s
  constructor is `(config, get_string=None, intra_op_num_threads=0, *,
  model_files=None, tokenizer_path=None, base_dir=None)`; its `get_string`,
  `intra_op_num_threads`, and keyword-only `model_files`, `tokenizer_path` and
  `base_dir` arguments are guaranteed (`model_files` must be a mapping from a
  role to its ONNX path and accepts only the four role keys, rejecting an
  unknown key, a non-path value, or the same resolved path/inode assigned to
  two roles with `ValueError`; `tokenizer_path` overrides the tokenizer path
  and is rejected when it resolves to or shares an inode with a role file;
  non-regular direct files are rejected, direct `intra_op_num_threads` is
  normalized/clamped, `get_string` must be callable when provided, `base_dir`
  must be a path, and the config argument must be a `CaptionerConfig` instance
  with a `pathlib.Path` `model_dir`). `CaptionerConfig`'s
  field names and defaults are fixed (model_dir, image_size, normalize_mean,
  normalize_std, image_seq_length, bos_token_id, eos_token_id, pad_token_id,
  decoder_start_token_id, max_new_tokens, decoder_layers,
  decoder_attention_heads, decoder_head_dim, tasks, default_task, resampling),
  with read-only `tasks` and a working hash over validated fields (unvalidated
  fields never break hashing), and direct construction validates the consumed
  fields with `ValueError` just like the manifest path (including the six
  allowed resampling names, non-empty task prompts, float32-safe normalize
  values and signed 64-bit token ids). Argument type validation runs before
  dependency checks; PathLike values returning bytes and empty roots are
  rejected, and a falsey callable `get_string` is retained.
  `build_captioner(model_id, models_root, *, onnx_threads=0, resource_root=None,
  get_string=None, base_dir=None)` builds a captioner on CPU only
  (`CPUExecutionProvider`; no `device` argument): `onnx_threads` caps the
  session intra-op threads, `resource_root` is searched after `models_root` for
  config-only bundled entries, `get_string` supplies localized messages, and
  `base_dir` is passed to runtime preparation. It resolves the four ONNX roles
  and `tokenizer.json` from the manifest `network.files`: role candidates must
  end in `.onnx` and contain exactly one role name (multi-role basenames are
  ignored), multiple candidates prefer the default `<role>_quantized.onnx` when
  unique and are otherwise rejected as ambiguous, a file selected for two roles
  is rejected, tokenizer candidates prefer the root-level `tokenizer.json` when
  unique and are otherwise rejected as ambiguous, and a role or tokenizer
  missing from the manifest falls back to the fixed layout. Runtime preparation
  runs before ONNX Runtime is imported (see Layer B); if a successful
  preparation already happened in the process it is reused without running
  preparation again, and a GPU-unavailable preparation that safely restored
  the core is also reused while preserving the caller's device selection and
  failure reason. A preparation that failed with an unknown/unsafe core state
  is retried with CPU preparation; when the failed preparation had a GPU
  device/kind selection, that selection and failure reason are saved and
  restored around the retry so core restoration does not erase them. A failed
  CPU preparation aborts construction with the failure reason. An omitted
  device keeps its implicit-auto semantics (the captioner CPU preparation does
  not record `cpu` as the selected device). The ONNX Runtime loader adopts only
  a complete entry from `sys.modules` (required callable attributes; a
  duck-typed non-module object is accepted, attribute lookup exceptions never
  escape, partial initialization is never cached) and retries after external
  repair. A DirectML core
  intended for a tagger in the same process (including `device="auto"`
  resolving to DirectML) must be prepared before building the captioner. `CaptionerBuildResult` carries `captioner`, `entry`, `reason`,
  `model_dir`, `kind`; `kind` uses the same `ok` / `missing` / `unknown_model` /
  `unsupported` / `error` vocabulary, where `unsupported` covers a non-captioner
  model (`captioner` and `model_dir` are `None`) and an invalid captioner config
  (`entry` and `model_dir` are set); `unknown_model` has `entry` and `model_dir`
  `None`; once a captioner entry is resolved, `missing` and `error` keep
  `entry` and `model_dir` set; and `captioner` is usable only when `kind ==
  "ok"`. `build_captioner_config` validates the consumed manifest `captioner`
  fields with `ValueError` (the `captioner` block must be an object when
  present and unknown keys are rejected, positive integers reject booleans and
  floats and are bounded by the practical and combined limits documented in
  the Captioner section, `d_model` is validated even when `decoder_head_dim`
  is also present and both must agree with `d_model // decoder_attention_heads`;
  explicit null for either is rejected, normalize triples are length-3 finite
  numbers that remain finite in float32 with non-zero std and finite
  `(x - mean) / std` for x in `[0, 1]`, `tasks` is a
  string-to-non-empty-string object when present, token ids are non-negative
  signed 64-bit integers) and reads the resampling name from
  `preprocessor_config.json` (regular file verified after a non-blocking open
  with `fstat`, real read cap 64 KiB; missing/non-regular/replaced/oversized/
  unparseable or unknown falls back to `bilinear`). Duplicate role files are
  detected by resolved path and by `(st_dev, st_ino)` hardlink identity (inode
  identity is skipped when st_ino is 0), and a tokenizer path sharing a
  resolved path or inode with a role file is rejected. Tokenizer bytes are read
  through a non-blocking open/fstat/read and parsed from buffer when supported,
  closing the FIFO swap for the pinned tokenizer.
  Token ids are checked against the parsed tokenizer vocabulary at construction
  and the vocabulary size is capped at 10,000,000; `tokenizer.from_file`
  exceptions and invalid return objects are normalized to `ImportError`;
  `generate` validates encode `.ids`, generated ids before reuse, exact
  runtime logits shape `(1, 1, vocab)` and decode string results (normalizing
  failures to `ImportError`). For the other three sessions required input
  names are checked (`pixel_values`, `input_ids`, `inputs_embeds` plus
  `attention_mask`; extra inputs are not rejected) and the three session
  outputs are checked with the same geometry; variable sequence dimensions must
  be dynamic for inputs (fixed/zero static rejected) and dynamic or positive
  for outputs (zero rejected); static logits use `(1, 1, vocab)` and present KV
  sequence dimensions must be dynamic; comparable static integer dimensions
  and tensor types including the hidden dimension
  (`decoder_attention_heads * decoder_head_dim`) are checked (empty shape lists
  and negative static dimensions, including at unconstrained positions, fail
  rank/dimension checks; symbolic/`None` dimensions and unknown types are
  skipped); the decoder KV layer indices must be canonical decimal names
  matching `decoder_layers` exactly in both directions (a mismatch is an
  error). A non-string/blank task prompt is rejected by `generate` before
  image preprocessing, and a prompt that encodes to zero tokens is rejected
  before the vision encoder runs. All diagnostics are bounded and single-line:
  display names 100 characters, paths 200, exception type names 100 and
  exception details 500, control characters escaped, list diagnostics at most
  five items plus a count. `Florence2Captioner`'s
  `generate(image, task_prompt, stop_checker=None)` is the single-image entry
  returning `(text, cancelled)` and polling `stop_checker` once per decoded
  token; generated ids are checked before reuse and invalid logits shapes are
  rejected as `ImportError`; `cancelled=True` means `text` is a truncated
  fragment. Image loops,
  file writes and stop UI remain in the caller; concurrent calls on one
  captioner instance are not guaranteed. The `tokenizers` dependency is only in
  the optional `captioner` extra (not the base install), and importing the
  package loads neither `tokenizers` nor ONNX Runtime. Model assets are not
  bundled. A missing `onnxruntime` names the pinned provider extras in the
  `ImportError` reason, while an installed `onnxruntime` or `tokenizers` that
  fails to import preserves the original exception instead of suggesting an
  extra reinstall.
- Batch: `collect_tag_results`, `TaggingResults`, `run_tagging`,
  `PipelineHooks`, `PipelineResult`, `EngineItemContext`, `ItemStatus`.
  Results keep input order and correspondence; a failed, corrupt or cancelled
  item is `None` at its own position (`collect_tag_results`) and one failed item
  never aborts the run.
- Streaming: `iter_tag_results`, `StreamItem`, and the standalone duplicate
  detector `duplicate_output_indices`. `iter_tag_results` takes a **sized,
  indexable sequence** only (`str` / `bytes` / mapping / set / general iterable
  raises `TypeError`, because the total and random access are needed), returns
  one `StreamItem` per input in **completion order** (input order is not
  guaranteed) with the fields `index`, `path`, `status`, `result`, `scores`,
  `error`, and yields every `index` exactly once. `status` is `success` /
  `corrupt` (image load failed) / `error` (inference failed or the model is
  unsupported) / `cancelled` (a stop was requested before the item was
  inferred); items are classified one by one, so a single failure never aborts
  the run. `error` is a `"TypeName: message"` string — the exception object is
  not retained; for `cancelled` it is the reason string `stopped`. The state
  machine is the same core as the ordered batch path (eligibility, preparation
  pool, pixel budget, one inference attempt per batch including the split retry
  and the halving on failure); only *when* a result is returned differs, and
  there are no write, ASK or accounting hooks. A slow consumer stops new
  submission (the preparation window is the same cap as the batch path): held
  memory is the input list, one byte per index of bookkeeping and the in-flight
  window (prepared, running and undelivered items) — results, failed-path lists
  and the stop/error remainder are not accumulated (the remainder is generated
  one item at a time, so the first yield after a stop or an errorize does not
  scan or materialise the rest of the input); a completed batch is delivered
  before the next inference starts, and a classified item is delivered before
  the next inference starts rather than waiting for it.
  Batches form up to the effective batch size; a full window alone does not
  trigger an early flush, and at the tail (everything submitted, no more work
  can arrive) prepared items are not held back waiting for a full batch.
  `raw_scores=True` returns the score row from the **same** inference (never a
  second run) as a float64 copy with the same values as `infer_prepared_scores`
  (`scores` is `None` otherwise); a tagger that cannot provide both from one
  inference raises `TypeError` before any item is returned. The guaranteed way
  to provide both is `OnnxTagger.infer_prepared_with_scores`; the fallback for
  third-party taggers (`infer_prepared_scores` together with a private
  `_postprocess_scores`) is best-effort and not part of the guaranteed surface.
  `raw_scores=True` is not available on the serial fallback path (a tagger
  without the pipeline interface raises `TypeError`). Stopping
  (`stop_checker`) is checked before each delivered item and at each scheduling
  step; it stops new submission and inference, cancels unstarted preparations,
  records the stop position in `stats` (`stopped_at`, on the pipeline path as
  well as the serial fallback), and yields the remaining items as `cancelled` —
  items already inferred or already
  classified (a load/inference error, including a preparation that finished
  while inference was running) keep their status, matching the ordered path; `close()`, `break` or an exception on the consumer side stops new
  submission, cancels unstarted preparations, waits for the running ones to
  finish, tears the pool down, and drops the undelivered items (their count is
  recorded, see below). There is no dedicated context manager: use the
  generator's `close()` contract (e.g. `contextlib.closing`) when you `break`
  out of the loop — holding only a `break` without closing leaves the worker
  pool alive until the garbage collector runs. Holding the generator and
  calling `next()` later resumes where it stopped. `stats` is filled up to the
  items actually returned and adds `stream` / `stream_raw_scores` /
  `stream_yielded` / `stream_errors` / `stream_cancelled` / `stream_dropped`
  plus the same effective-value keys as the batch path; every streaming key
  (the `stream_*` counters, the effective values, the mismatch detail keys and
  `stopped_at`) is reset when `iter_tag_results` is called — so an unstarted
  close or an input `TypeError` also leaves no previous values — and the
  counters are finalised when the run finishes or is closed (while it is
  suspended they show 0, not per-item progress). Closing before the first item
  is requested records the input size as `stream_dropped` (nothing was
  delivered); an input `TypeError` has no defined total and leaves
  `stream_dropped` at 0. `onnx_threads_setting` never rebuilds the
  session (the construction-time value stays); it is only the input to the
  automatic worker count, and a mismatch with the tagger is recorded as
  `stream_onnx_threads_mismatch` (with `onnx_threads_setting` /
  `onnx_threads_session` when they differ). The check applies when the tagger
  exposes its construction-time `onnx_threads` (that attribute is not part of
  the guaranteed surface; taggers without it skip the check).
  Concurrent calls on one tagger are not guaranteed, as in the rest of the
  public API.
  `duplicate_output_indices(image_paths, output_path_for, *, casefold=True)`
  returns `{duplicate index: first index}` and writes nothing; deciding what to
  do with a duplicate (skip, rename, overwrite) is the caller's job.
- Single image and raw scores (methods on `OnnxTagger`): `prepare_one`,
  `infer_prepared`, `infer_prepared_scores`, `infer_prepared_with_scores`,
  `tag_image_file`. `infer_prepared_with_scores(prepared_list, thresholds=None,
  max_tags=None, stats=None)` runs one inference and returns
  `(results, scores)`: the same `TagResult` list as `infer_prepared` and the
  `infer_prepared_scores` rows as a float64 copy (padded rows removed, shape
  `(len(prepared_list), len(tags))`; empty input gives `([], (0, n_tags))`).
  Public tagger attributes: `effective_provider`, `session_providers`,
  `input_batch_dim`, `unsupported_reason`, `model_id`, `tags`,
  `inference_config`. Touching the `session` attribute directly is not
  guaranteed.
- Types: `TagResult`, `TagPrediction`, `TagMeta`, `TagCategory`,
  `PreparedItem`, `InferenceConfig`, `ModelEntry`, `OnnxTagger`.
- Registry and settings: `discover_models`, `get_model_entry`,
  `primary_onnx_file_name`, `build_inference_config`, `load_selected_tags`,
  `discover_labels_csv`, `filter_tags_by_solo_rule`.
- Thresholds and automatic values: `seed_thresholds_limits`,
  `thresholds_limits_for_tagger`, `model_default_threshold`,
  `model_default_limit`, `resolve_batch_workers`, `auto_batch_value`,
  `auto_workers_value`. `resolve_batch_workers(..., max_batch=None)` accepts an
  optional model-declared batch upper bound: a positive integer caps the
  returned batch (both the automatic value and an explicit `batch_setting` are
  clamped to it, never rejected); omitting it keeps the previous results.
- Version and effective values: `__version__`, `engine_version()`,
  `ort_version()`, `preprocess_version()`, `PREPROCESS_VERSION`,
  `tagger_identity()`. `tagger_identity()` returns a flat dict whose keys are
  exactly: `model_id`, `weights_partial_fingerprint`, `weights_fingerprint`,
  `preprocess`, `engine_version`, `ort_version`, `preprocess_version`,
  `effective_provider`, `providers`, `input_batch_dim`, `unsupported_reason`,
  `tag_count`, `tags_fingerprint`, `input_size`. `weights_fingerprint` is an
  alias of `weights_partial_fingerprint` (a size plus first/last 1 MiB hash,
  `"unavailable"` when the weights cannot be read); `providers` holds provider
  names only; `preprocess` holds the `InferenceConfig` fields described by that
  type. Adding a key is additive; removing or renaming one is a breaking
  change.
- Logging injection: `set_log_fn`.

### Layer B — distribution integration API

Guaranteed, but a minor release may change it; every such change needs a
CHANGELOG entry.

- `prepare_runtime`, `prepare_failure_reason`, `preload_gpu_dlls`,
  `set_default_base_dir`. A `base_dir` / `models_root` **argument** is a path;
  the *default* base directory is injected as a zero-argument **callable** via
  `set_default_base_dir` (not as a path) and is used when a `base_dir` argument
  is omitted. Passing a path to `set_default_base_dir` fails at the first call
  that needs it (the callable is invoked without arguments).
  Without injection the default is the parent of the package directory
  (`tagger_engine/..`), never the current working directory. When ONNX Runtime
  is not yet loaded, construction of a tagger or captioner prepares the runtime
  before importing it. Captioner construction runs the CPU preparation
  (restoring a swapped core) only when no successful preparation and no
  core-safe GPU-unavailable preparation has happened yet in the process (a
  preparation with device omitted that resolves to the CPU path counts as
  successful). After a successful DirectML, CUDA, or CPU preparation, or a
  GPU-unavailable preparation that safely restored the core (preserving the
  recorded device, kind and failure reason), it reuses that state and does not
  call `prepare_runtime` again (so a different `base_dir` does not re-evaluate
  or overwrite the prepared state). A preparation that left an unknown/unsafe
  core state is not reused: the captioner retries the CPU preparation (saving
  and restoring any prior GPU device/kind selection and failure reason around
  the retry) and, if that also fails, fails construction with
  `prepare_failure_reason()` instead of importing ONNX Runtime. A preparation
  that leaves the core known-safe clears the in-process ONNX Runtime
  import-failure cache. The loader adopts only a complete module from
  `sys.modules` (required attributes callable), waits through the normal import
  for a partial module instead of caching it, and retries an import after
  external repair. To use
  a DirectML tagger in the same process as a captioner — including a tagger
  using device="auto" that resolves to DirectML — call
  `prepare_runtime(base_dir, device=...)` with the tagger's device ("auto" or
  explicit "directml") before building the captioner; a swap requested after
  the captioner has imported ONNX Runtime cannot take effect and the tagger
  falls back to CPU. The captioner builder and constructor accept `base_dir`
  for this purpose.
- `make_session`, `resolve_providers`, `classify_provider`,
  `GPU_PROVIDER_NAMES`, `last_runtime_fallback_reason`. The return type of
  `resolve_providers` is `list[str | tuple[str, dict]]`.
- From `tagger_engine.providers`: `gpu_runtime_dir`, `gpu_runtime_ready`,
  `gpu_runtime_partial`, `route_from_vendor_ids`, `resolve_runtime_route`,
  `prompt_kind_for_device`, `enumerate_gpu_vendor_ids`, `has_nvidia_gpu`.

### Not guaranteed

- Any name not listed above. In particular `tagger_engine.text_io` as a whole,
  every underscore-prefixed name, and any submodule import other than the layer
  B names listed for `tagger_engine.providers` (other submodules are internal
  and may be renamed at any time).
- These names are not part of either layer and are **no longer in `__all__`**:
  `DEFAULT_CHARACTER_THRESHOLD`, `DEFAULT_TAG_OUTPUT_CAP`,
  `flatten_alpha_to_rgb`, `make_cpu_session_options`,
  `normalize_hidden_onnx_value`, `pixai_fallback_entry`,
  `resampling_filter`. 0.2.0 removed them from `__all__` (and stopped
  re-exporting them at the package root); import them from the submodule that
  defines them (`tagger_engine.core`, `tagger_engine.registry`) if needed.
  They stay unguaranteed there — the submodule itself may change. `__all__`
  now holds 55 names: the layer A and layer B surface only.

### Behaviour contract

- Importing the package has no side effects: no file writes, no config reads,
  no device probes. The engine is Qt-free and never imports PySide6. No model
  assets (weights, tag CSVs, translation data, captioner ONNX/tokenizer files)
  are bundled; model, label-CSV, output and base directories are supplied by
  the caller. The captioner's `tokenizers` dependency is an optional extra and
  importing the package loads neither `tokenizers` nor ONNX Runtime. `base_dir` is
  optional: when it is omitted the engine uses the `set_default_base_dir`
  callable if one was injected, and otherwise the parent of the package
  directory (never the current working directory). The engine never reads the
  application's settings files.
- Two execution paths exist. `run_tagging` (and therefore
  `collect_tag_results`) uses the batched pipeline when the tagger has the
  pipeline interface, and a serial `infer_batch` fallback otherwise. Both
  paths honour the contract; where they differ it is stated explicitly below.
- A tagger whose `unsupported_reason` is set runs the pipeline path in
  eligibility-only mode: no inference happens, the worker count is forced to 1,
  the batch size is forced to 1 unless the model declares a fixed batch
  dimension (that dimension is used), `stats["final_cap"]` is set to 0 only when
  a stats dict was passed, and every eligible item is reported as `error` with
  `reason` **empty** (the unsupported reason is not copied into the item).
- Effective batch size: when the model declares `inference.max_batch` (see
  [Model configuration](#model-configuration-model_configjson)), the automatic
  batch value and an explicit `batch_setting` are both clamped to the cap for
  the effective provider class (`gpu` / `cpu`); a request above the cap is
  clamped, not rejected. `effective_batch` and `stats["final_cap"]` report the
  value after the declared cap (`final_cap` can be lowered further when an
  inference failure halves the batch cap, as before), and `stats["batch_hist"]`
  records the batch sizes actually inferred. Configs without the key keep the
  previous behaviour. A fixed ONNX batch dimension (`input_batch_dim`) still
  takes precedence over the automatic and explicit choice, even when it
  exceeds a declared cap. The cap is applied by the pipeline entry points
  only; direct low-level calls (`infer_prepared`, `infer_prepared_scores`,
  `infer_batch`) are not clamped.
- Hook exceptions are not uniform — the contract depends on the hook and, for
  a few hooks, on which path and which phase is running:
  - `write_fn`: an ordinary exception (or an unknown return kind) becomes that
    item's `error`, on both paths. If it already called the `account(...)`
    callback before raising, the item stays counted as `written` (the write is
    not un-accounted and is not counted twice). `MemoryError` and other
    `BaseException`s propagate.
  - `on_accounted`: an ordinary exception is logged and ignored (the item is
    already accounted for), on both paths. `MemoryError` **and any other
    `BaseException`** propagate, so a `KeyboardInterrupt` from this callback
    aborts the run.
  - `relative_path_for`: pipeline path — **fatal**; serial path — that item's
    `error` and the run continues.
  - `output_path_for`, `ask_target_fn`: **fatal** on both paths.
  - `exists_fn`: **fatal** during eligibility and during the ASK flush (it is
    re-checked there). In the stop sweep it is consulted only on the pipeline
    path and only for `mode="skip"` / resolver-less `mode="ask"`; an exception
    there is fatal *after* the stop. The pipeline's write-time re-check is
    wrapped by the write step, so an ordinary exception there becomes that
    item's `error`; the serial path has no such wrapper there, so its write-time
    `exists_fn` exception is fatal.
  - `resolve_ask_fn`: **fatal** at the ASK flush and, in `mode="ask"`, at the
    pipeline's write-time re-check (where an ordinary exception is caught by the
    write step and becomes that item's `error`). It is not called during
    eligibility or the stop sweep. The serial path calls it in its own
    eligibility phase (fatal) and also at its write-time re-check without a
    wrapper (fatal).
  - `progress_cb`, `log_fn`, `localize`, `stop_checker`: propagate on both
    paths — they are never caught. `log_fn` and `localize` are only used by the
    pipeline path: the serial fallback logs through the module logger and never
    calls them.
- Fatal means different things per path:
  - Pipeline: `_fatal_cleanup` runs first. It accounts only the items already
    reached — the contiguous run from the current head whose eligibility
    result or context exists (their dispositions are finalized; the rest count
    as `error`). Items never reached are left untouched: they appear in
    neither the status list nor `failed`. Then the exception is re-raised.
  - Serial: there is no cleanup; the exception propagates and the partially
    built `PipelineResult` is not returned.
  - If `_fatal_cleanup` itself raises (for example a `log_fn` / `localize`
    exception while finalizing a disposition), that new exception propagates
    and replaces the original one as the exception the caller sees; the
    original is not re-raised afterwards.
  - Construction-time failures are not covered by this cleanup at all:
    `OnnxTagger(...)` raises (`FileNotFoundError`, `ImportError`, session
    creation errors) are reported through `build_tagger`'s `kind` / `reason`,
    and `make_session` raises directly.
- Hooks and progress callbacks are invoked serially from the coordinator
  thread. Preprocessing workers are owned by the engine and are always shut
  down on exit.
- Progress is reported after an item is finally disposed of, throttled by a
  budget: the pipeline calls back when `done % step == 0 or done == total`, and
  the serial path when `(index + 1) % step == 0 or index == total - 1`. On the
  pipeline path a stop still ends with a `total`/`total` callback; on the
  serial path the stop breaks out before the closing progress call, so the last
  reported value is the last **throttled checkpoint** before the stop (it can be
  well below the number of processed items) and the run can end below `total`.
- On stop (pipeline path) items that were already inferred are still finalized
  and written out, so completed results are not lost. Exceptions:
  - an item already classified as `error` / `corrupt` keeps that status — the
    sweep never turns a recorded error into `cancelled`;
  - an `mode="ask"` item whose `resolve_ask_fn` is set, whose output appeared
    during inference and where the stop is seen at the write-time re-check, is
    `cancelled` (the re-check stops before asking);
  - a `mode="skip"` (or resolver-less `mode="ask"`) item whose output appeared
    during inference is `skipped_existing`, not written.
- The items the stop cannot reach are reported as `cancelled` with reason
  `stopped`, with two conditions:
  - duplicates are classified first and keep `skipped_duplicate` (counted as
    `skipped`) in any mode;
  - an already-existing output keeps `skipped_existing` only in `mode="skip"`,
    or in `mode="ask"` when `resolve_ask_fn` is not set. In every other mode —
    including the default `overwrite` — it is `cancelled` like the rest,
    because the sweep applies the existence check only for those two cases;
    `overwrite`, `append` and `ask` with a resolver do not consult it.
- On stop (serial path) every remaining item — including duplicates and
  already-existing outputs — is reported as `cancelled` with reason `stopped`
  and counted in `errors`/`failed`; the duplicate/existing distinction is not
  made once the stop is seen.
- `PipelineHooks.mode` is one of `overwrite` (default), `append`, `skip`,
  `ask`; neither path validates it. An unknown value matches none of the
  branches, so the item keeps `decision = None` and is still written on both
  paths — it is not treated as `overwrite` (no decision is recorded). `ItemStatus.status` is one of `written`, `unchanged`, `corrupt`,
  `error`, `skipped_existing`, `skipped_duplicate`, `cancelled`; `reason` is a
  human-readable string and is never machine-parsed. `PipelineResult.errors`
  counts every item with `status` `error` / `corrupt` / `cancelled`.
- Concurrent calls on the same tagger or captioner instance are not guaranteed;
  the caller serializes them.
- Multiprocess: instances are constructed inside the process that uses them.
  Pickling a tagger or a session is not guaranteed. Runtime preparation (DLL
  mirroring, manifest repair, core swapping) is file-level mutation of
  `gpu_runtime/` and of ONNX Runtime's `capi/`, so it must be done once in the
  parent process before starting children. It is *not* skipped by
  construction: `build_tagger` → `OnnxTagger(...)` → `prepare_runtime()` runs
  again in every process that builds a tagger, and `prepare_runtime` has no
  "already prepared" fast path. Safe patterns:
  - prepare in the parent, then build in the children before any process starts
    inferring (builds after another process is already inferring are not
    guaranteed: the mirror step rewrites the DLLs it may be running on);
  - every process must pass the same `device` it prepared for. A child that
    builds with the default `device="cpu"` asks `prepare_runtime` to *restore*
    the original core, which undoes another process's DirectML core swap;
  - running preparation (that is, building) in two processes at the same time
    is not guaranteed.
  Inferring concurrently from already-built instances is fine. Automatic values
  are per-process; dividing them by the number of processes is the caller's job.

### Providers

- Detection, selection and fallback live in the engine. `device` is `auto` /
  `cpu` / `cuda` / `directml`; an empty string, `None`, or any other value is
  treated as `auto`. The default differs per entry point:
  `build_tagger(device="cpu")` but `make_session(prefer="auto")`.
- `auto` first checks which providers this ONNX Runtime build offers and, for
  each GPU route, whether the `gpu_runtime/` components are ready. Only those
  eligible routes are considered. When several are eligible, the route is
  detected as follows: `has_nvidia_gpu()` (an `nvidia-smi` probe) decides CUDA
  first; if it says no, the GPU vendor ids are enumerated
  (`enumerate_gpu_vendor_ids()`) and an NVIDIA vendor id selects CUDA, while
  everything else — including a failed enumeration or an empty list — selects
  DirectML. The detected route is tried first, then the other GPU route, then
  CPU. If no route is eligible, neither the probe nor the enumeration runs and
  CPU is returned; the slot was already cleared on entry, so
  `last_runtime_fallback_reason()` reports no reason for that path.
- When exactly one route is eligible and it differs from the detected route,
  the candidate list is not empty, so the probe/enumeration still runs and the
  reason slot records `auto fell back from <detected> to <eligible>`; when the
  single eligible route *is* the detected route the slot stays clear.
- An explicit `cuda` / `directml` request is tried without the readiness gate
  when the provider is offered; when it is not offered, a reason is recorded
  and CPU is returned.
- `resolve_providers()` has a preparation side effect: when it is called with
  the default ONNX Runtime module and onnxruntime is not yet loaded, it calls
  `prepare_runtime(base_dir, device=prefer)` before deciding, so the core swap
  happens before the first import. The side effect is skipped when an explicit
  module is passed, when onnxruntime is already loaded, and when the value
  resolves to `cpu` (`cpu` returns before the preparation call). `make_session`
  is a different entry point: when it is called with the default module and
  onnxruntime is not yet loaded it calls
  `prepare_runtime(base_dir, device=prefer)` itself *before* resolving providers,
  so in that case `make_session(prefer="cpu")` still
  runs the preparation (the core restore path) while `resolve_providers("cpu")`
  does not.
- `resolve_providers()` clears the reason slot on entry, so an early CPU
  return (`device="cpu"`, or `auto` with onnxruntime missing) reports no
  reason instead of a stale one; an explicit `cuda` / `directml` request with
  onnxruntime missing records why it fell back.
- Fallback stops at the session. `make_session` retries on CPU when the session
  creation fails, but it does **not** try the other GPU route: `auto`'s
  "other GPU route" choice happens in `resolve_providers` before the session
  exists. On the CUDA/CPU path that retry records
  `<label>: session creation with [...] failed (...); retrying on CPU`, and a
  session that was created but reports a different effective provider records
  `<label>: requested [...] but the active provider is <name>; GPU inference is
  not in effect`. (The DirectML path records its per-candidate reasons instead.)
- `build_tagger` does not fail because of the device: an unusable GPU route
  becomes a CPU session. `make_session` itself can fail — it raises
  `ImportError` when onnxruntime is unavailable, and a CPU session creation
  failure propagates to the caller. Only the CPU fallback *after* a failed GPU
  attempt is swallowed.
- Runtime restore scope (what `prepare_runtime` restores, reports and ignores).
  The restore set is the required `capi/` files, the files the manifest declares
  for `capi/`, and files with a leftover record; `<name>.bak` stems are added as
  *candidates* so a manifest-less leftover is still noticed. Inside the restore
  set: a file that is provably ours (or missing) is restored when its `.bak` has
  a usable version stamp, a `.bak` without a usable stamp is reported, a swapped
  file with no `.bak` at all is reported, and a file that is not provably ours
  is left untouched **silently** (a stale `.bak` next to someone else's file is
  not used to overwrite it). Outside the restore set: a name whose `.bak` exists
  (with or without a destination, stamped or not) is never restored and never
  blocks the verified restores; it is recorded as residue and logged instead.
  Provider DLLs that were merely copied in are exempt from that residue note
  only in this outside-set case. A `DirectML.dll` that is never copied into
  `capi/` is therefore outside the restore set: a `.bak` next to it is a residue
  note (not a restoration), and no `capi/` file is touched. `runtime_residue_notes()`
  is a diagnostic helper (not part of the guaranteed surface); it is refreshed at
  the start of every `prepare_runtime` call, so a launch that never reaches the
  restore path (for example a DirectML-ready run) reports no stale residue.
- Distribution logistics (DLL mirroring, manifest repair, core swapping) are
  done by the engine through injected paths; downloading and producing the
  distribution artifacts is the application's job. Swapping must happen before
  ONNX Runtime is imported; swapping after the import is not guaranteed.
- The ONNX Runtime version is owned by the engine: the `cpu`, `gpu` and
  `directml` extras all pin `1.23.0`, and the caller selects exactly one extra.
- DirectML adapter selection. The candidate order is
  1. `("DmlExecutionProvider", {"performance_preference": "high_performance"})`
  2. `("DmlExecutionProvider", {"device_id": 0})`
  3. `CPUExecutionProvider`

  `resolve_providers()` returns this chain and `make_session()` is what
  consumes it: each candidate is tried as its own session, so handing the
  returned list straight to `onnxruntime.InferenceSession` does **not** get the
  retry or effective-provider semantics described here.
- A candidate fails when creating the session raises (any exception), or when
  `session.get_providers()[0]` after creation is not `DmlExecutionProvider`
  (an invalid provider option does not raise: ONNX Runtime silently runs on the
  CPU, so the effective provider must be checked). The next candidate is tried,
  and if the final CPU session creation fails, that exception propagates.
- On every DirectML attempt the engine forces `enable_mem_pattern=False` and
  `execution_mode=ORT_SEQUENTIAL`. A `SessionOptions` object owned by the
  caller is only changed for those two fields while the candidates are tried
  and is restored before returning; the final CPU fallback is created with the
  caller's original options, and no other field is touched at any point.
- `last_runtime_fallback_reason()` is a single slot, not a log: candidate
  failures overwrite each other, a successful DirectML session clears them, and
  the final CPU reason carries the last candidate failure's detail. On the
  CUDA/CPU path the session-failure reason is likewise overwritten by the later
  "requested ... but the active provider is ..." reason, so only the last one
  remains. A
  route-level reason produced by `auto` (for example
  `auto fell back from cuda to directml`) is preserved even when a later
  candidate succeeds.
- The effective adapter name is not guaranteed, and `tagger_identity`'s
  `providers` entry lists provider **names only**. Preferring the
  high-performance adapter is best effort: whether a discrete GPU is actually
  chosen on a machine with both an iGPU and a dGPU has not been verified.

#### Model × provider verification status

Verification is per model × execution provider. "measured" means a recorded
run in the environment below; "not verified" means no result is claimed. The
per-model rows use one image (`frame_f0025.png`, 520×420, from the existing
verification images): per provider, two calls were run on that image in this
order — a raw score call (`infer_prepared_scores`) followed by a post-processed
call (`infer_prepared`). The second call runs warmed (after initialization and
kernel setup), so its time is not directly comparable with the raw call's time
(the first call may include initialization; this holds for every model). The
PixAI batch figures come from the earlier 10-image measurements. The captioner
row is measured separately: two `Florence2Captioner.generate` calls on the same
image with the documented task prompt (first call and warmed second call, no
raw/post split). Timings are single samples in WSL2, RTX 4070 12 GB, ONNX
Runtime 1.23 (20 logical CPUs) and are guidance only, not guarantees for other
hardware. Every successful run used the requested effective provider
(`CPUExecutionProvider` / `CUDAExecutionProvider`); no session fell back to CPU.

| Model | CPU | CUDA | DirectML |
|---|---|---|---|
| PixAI Tagger v1.0 ONNX (`pixai-tagger-v1.0`; community conversion by nocturna, not an official pixai-labs release; fp16 weights, fixed batch 1, float32 input/output, manifest bilinear) | measured, 1 image: pass, 17.4 s raw / 19.0 s post-processed, output `[1, 30877]` | measured, 1 image: pass, 0.53 s raw / 0.23 s post-processed, output `[1, 30877]`; batch 1 pipeline (10 images) ≈ 4.4 img/s, VRAM increase ≈ 2.2 GB | **not verified** |
| PixAI Tagger ONNX 0.9 (`pixai-tagger-v0.9`, pseudo-entry model; community conversion by deepghs from pixai-labs PixAI Tagger v0.9; 448 px, manifest default `lanczos`) | measured, 1 image: pass, 1.70 s raw / 1.78 s post-processed, output `[1, 13461]` | measured, 1 image: pass, 0.17 s raw / 0.07 s post-processed, output `[1, 13461]` | **not verified** |
| PixAI Tagger v1.0 (Mexes FP16 community export, `pixai-tagger-v1.0-mexes-fp16`, bicubic) | measured, batch 1 (10 images): ≈ 0.05 img/s (≈ 17–19 s/image), peak RSS ≈ 6.7–8.5 GB | measured, batch 1 (10 images): pipeline ≈ 4.7 img/s (raw ≈ 5.0), VRAM increase ≈ 6.3 GB; batch 2: ≈ +10.4 GB with no slowdown; **batch 4 exhausted 12 GB VRAM** | **not verified** |
| wd14_convnextv2 (wd-14, fixed batch 1) | measured, 1 image: pass, 0.41 s raw / 0.37 s post-processed, output `[1, 9083]` | measured, 1 image: pass, 0.97 s raw / 0.02 s post-processed, output `[1, 9083]` | **not verified** |
| wd_eva02_large_v3 | measured, 1 image: pass, 1.59 s raw / 1.61 s post-processed, output `[1, 10861]` | measured, 1 image: pass, 0.15 s raw / 0.06 s post-processed, output `[1, 10861]` | **not verified** |
| wd_eva02_2026_canary | measured, 1 image: pass, 1.60 s raw / 1.62 s post-processed, output `[1, 16473]` | measured, 1 image: pass, 0.17 s raw / 0.07 s post-processed, output `[1, 16473]` | **not verified** |
| camie_tagger_v2 | measured, 1 image: pass, 0.54 s raw / 0.52 s post-processed, output `[1, 70527]` | measured, 1 image: pass, 0.14 s raw / 0.02 s post-processed, output `[1, 70527]` | **not verified** |
| cl_tagger_1_02 | measured, 1 image: pass, 1.64 s raw / 1.69 s post-processed, output `[1, 51213]` | measured, 1 image: pass, 0.17 s raw / 0.07 s post-processed, output `[1, 51213]` | **not verified** |
| oppaioracle_v1_1 (requires a `padding_mask` input; CUDA model) | **build error**: ONNX Runtime CPU 1.23 cannot implement its `MemcpyToHost` node (`NotImplemented: … Memcpy_token_68`), no inference | measured, 1 image: pass, 0.13 s raw / 0.04 s post-processed, output `[1, 19294]` | **not verified** |
| cl_tagger_v2_01a | **not confirmed — assets absent** (`manual_download`; in this measurement environment only `model_config.json` is present, build returns `unknown_model`) | **not confirmed — assets absent** (same) | **not verified** |
| florence2_base_ft (captioner; CPU only through `build_captioner`) | measured, 1 image: pass, CPU session load 1.36 s, generate 1.65 s first / 1.52 s warmed, caption generated (`CPUExecutionProvider`) | **not supported by the captioner API (CPU only)**; measured through ONNX Runtime CUDA EP: runs without fallback, 2.57 s first / 2.39 s warmed (≈1.6× slower than CPU), VRAM increase ≈1.1–1.7 GB (≈1.7 GB), caption text differs from CPU, ONNX Runtime emits many Memcpy warnings (455/90/148/135 nodes across the 4 graphs) | **not verified** |

- DirectML is **unverified for every model** here, and small-VRAM behaviour is
  only known for the CUDA sample above. Do not assume a model fits a 4–8 GB
  card: the fp16 export above needs about 6.3 GB at batch 1 and 10.4 GB at
  batch 2 on CUDA (which is why its example declaration caps `gpu` at 2).
- CPU fallback guidance (for example when a GPU request falls back to CPU): the
  CPU figures apply. For the Mexes FP16 export at 1008 px that is about
  0.05 img/s (17–19 s per image) at batch 1 with a peak RSS of roughly
  6.7–8.5 GB on 20 logical CPUs (batch 4 ≈ 17 GB, batch 8 ≈ 30 GB — OOM risk on
  a 32 GB machine), so declare `cpu` = 1. `build_tagger` does not fail because
  of `device` (the fallback contract above is unchanged): a failed GPU session
  falls back to CPU and records `last_runtime_fallback_reason()`; a declared
  `cpu` cap still applies after the fallback.
- `oppaioracle_v1_1` is the one measured tagger that fails to build with the
  CPU execution provider of the tested ONNX Runtime 1.23 build: its ONNX graph
  contains a `MemcpyToHost` node that CPU execution provider does not
  implement; on CUDA it runs. Its DirectML behaviour is unverified.
- For the captioner, `build_captioner` exposes CPU only; its CUDA column is a
  reference measurement (not selectable through the API) and DirectML is
  unverified.

#### モデル×provider 検証状況（日本語）

検証はモデル×実行プロバイダ単位です。「実測」は下記環境での記録あり、「未検証」は
結果を主張しないことを表します。モデル別の行は既存の検証画像 1 枚
（`frame_f0025.png`、520×420）について、provider ごとに同じ画像で 2 回の呼び出しを
この順で実行した結果です — 先に raw スコア呼び出し（`infer_prepared_scores`）、
次に後処理込み呼び出し（`infer_prepared`）。2 回目は温まった状態（初期化・カーネル
準備済み）で実行されるため、その時間を raw 呼び出しの時間と単純比較することは
できません（初回呼び出しには初期化が含まれ得るのは全モデル共通です）。PixAI の
バッチ数値は以前の 10 枚計測の値です。所要時間は WSL2・RTX 4070 12 GB・
ONNX Runtime 1.23（20 論理 CPU）での単発値であり、他ハードウェアの保証では
ありません。成功した実行はすべて要求どおりの実効 provider
（`CPUExecutionProvider` / `CUDAExecutionProvider`）で、CPU へのセッション
フォールバックは発生していません。

| モデル | CPU | CUDA | DirectML |
|---|---|---|---|
| PixAI Tagger v1.0 ONNX（`pixai-tagger-v1.0`。nocturna によるコミュニティ変換。公式 pixai-labs 配布物ではない。fp16 重み、固定 batch 1、float32 入出力、manifest bilinear） | 実測・1 枚: 成功、raw 17.4 秒 / 後処理込み 19.0 秒、出力 `[1, 30877]` | 実測・1 枚: 成功、raw 0.53 秒 / 後処理込み 0.23 秒、出力 `[1, 30877]`。batch 1 pipeline（10 枚）≈ 4.4 枚/秒、VRAM 増加 ≈ 2.2 GB | **未検証** |
| PixAI Tagger ONNX 0.9（`pixai-tagger-v0.9`、疑似エントリのモデル。deepghs による pixai-labs PixAI Tagger v0.9 のコミュニティ変換。448 px、manifest 既定 `lanczos`） | 実測・1 枚: 成功、raw 1.70 秒 / 後処理込み 1.78 秒、出力 `[1, 13461]` | 実測・1 枚: 成功、raw 0.17 秒 / 後処理込み 0.07 秒、出力 `[1, 13461]` | **未検証** |
| PixAI Tagger v1.0（Mexes FP16 コミュニティ版、`pixai-tagger-v1.0-mexes-fp16`、bicubic） | 実測・batch 1（10 枚）: ≈ 0.05 枚/秒（≈ 17–19 秒/枚）、ピーク RSS ≈ 6.7–8.5 GB | 実測・batch 1（10 枚）: pipeline ≈ 4.7 枚/秒（raw ≈ 5.0）、VRAM 増加 ≈ 6.3 GB。batch 2: ≈ +10.4 GB で速度劣化なし、**batch 4 は 12 GB VRAM を使い切り失敗** | **未検証** |
| wd14_convnextv2（wd-14、固定 batch 1） | 実測・1 枚: 成功、raw 0.41 秒 / 後処理込み 0.37 秒、出力 `[1, 9083]` | 実測・1 枚: 成功、raw 0.97 秒 / 後処理込み 0.02 秒、出力 `[1, 9083]` | **未検証** |
| wd_eva02_large_v3 | 実測・1 枚: 成功、raw 1.59 秒 / 後処理込み 1.61 秒、出力 `[1, 10861]` | 実測・1 枚: 成功、raw 0.15 秒 / 後処理込み 0.06 秒、出力 `[1, 10861]` | **未検証** |
| wd_eva02_2026_canary | 実測・1 枚: 成功、raw 1.60 秒 / 後処理込み 1.62 秒、出力 `[1, 16473]` | 実測・1 枚: 成功、raw 0.17 秒 / 後処理込み 0.07 秒、出力 `[1, 16473]` | **未検証** |
| camie_tagger_v2 | 実測・1 枚: 成功、raw 0.54 秒 / 後処理込み 0.52 秒、出力 `[1, 70527]` | 実測・1 枚: 成功、raw 0.14 秒 / 後処理込み 0.02 秒、出力 `[1, 70527]` | **未検証** |
| cl_tagger_1_02 | 実測・1 枚: 成功、raw 1.64 秒 / 後処理込み 1.69 秒、出力 `[1, 51213]` | 実測・1 枚: 成功、raw 0.17 秒 / 後処理込み 0.07 秒、出力 `[1, 51213]` | **未検証** |
| oppaioracle_v1_1（`padding_mask` 入力必須の CUDA 向けモデル） | **構築エラー**: ONNX Runtime CPU 1.23 が `MemcpyToHost` ノードを実装しておらず（`NotImplemented: … Memcpy_token_68`）、推論不可 | 実測・1 枚: 成功、raw 0.13 秒 / 後処理込み 0.04 秒、出力 `[1, 19294]` | **未検証** |
| cl_tagger_v2_01a | **未確認・資産なし**（`manual_download`。この計測環境には `model_config.json` のみ存在し、構築は `unknown_model`） | **未確認・資産なし**（同上） | **未検証** |
| florence2_base_ft（キャプショナー。`build_captioner` では CPU のみ対応） | 実測・1 枚: 成功、CPU セッション読込 1.36 秒、生成 1.65 秒（初回）/ 1.52 秒（温）、caption 生成（`CPUExecutionProvider`） | **captioner API では非対応（CPU のみ）**; ONNX Runtime CUDA EP での実測: フォールバックなしで動作、2.57 秒（初回）/ 2.39 秒（温）で CPU より約 1.6 倍遅い、VRAM 増加 約 1.1–1.7 GB（約 1.7 GB）、caption の内容が CPU と異なる、ONNX Runtime が Memcpy 警告を多数出力（4 グラフ合計 455/90/148/135 ノード） | **未検証** |

- DirectML は**全モデルで未検証**で、小容量 VRAM の挙動も上記 CUDA 標本の範囲だけ
  が既知です。4–8 GB のカードに収まるとは仮定しないでください（上記 fp16 版は
  CUDA で batch 1 に約 6.3 GB、batch 2 に 10.4 GB が必要で、これが宣言例の
  `gpu` = 2 の根拠です）。
- CPU フォールバック時の目安: CPU の数値が適用されます。Mexes FP16 版の 1008 px
  では batch 1 で約 0.05 枚/秒（17–19 秒/枚）、20 論理 CPU でピーク RSS 約
  6.7–8.5 GB（batch 4 ≈ 17 GB、batch 8 ≈ 30 GB — 32 GB 機では OOM の恐れ）なの
  で `cpu` = 1 を宣言してください。`build_tagger` は `device` 起因では失敗しません
  （上記フォールバック契約は不変）: GPU セッションに失敗すると CPU へフォールバック
  し `last_runtime_fallback_reason()` に記録します。宣言した `cpu` 上限は
  フォールバック後も効きます。
- `oppaioracle_v1_1` は実測したタガーの中で唯一、検証に使った ONNX Runtime 1.23 の
  CPU 実行プロバイダで構築に失敗するモデルです: ONNX グラフに CPU 実行プロバイダが
  実装していない `MemcpyToHost` ノードを含み、CUDA では動作します。DirectML での
  挙動は未検証です。
- captioner は `build_captioner` では CPU のみ対応です。CUDA 列は参考計測であり
  API からは選択できません。DirectML は未検証です。

### Versioning and compatibility policy

- First release `0.1.0`, tag `v0.1.0`. Consumers pin the tag plus the commit
  SHA.
- While the major version is 0: breaking changes bump the minor version;
  backward-compatible additions and fixes bump the patch version. From `1.0.0`
  ordinary semantic versioning applies.
- Breaking changes: removing or renaming a layer A name; changing the meaning
  or default of an argument; changing a return value or the `kind` / status
  vocabulary; weakening the error, threading or cancellation contracts;
  incompatibly changing the model layout or the manifest format (including
  tightening manifest validation so a value that was previously accepted
  silently becomes `unsupported_reason`); raising the Python floor (currently
  `>=3.10`); changing the pinned ONNX Runtime version.
- Changing the semantics of preprocessing (resize, padding, normalisation,
  channel order, extra inputs) bumps `PREPROCESS_VERSION` and is treated as a
  breaking change even though no signature changes: a minor bump while the
  major version is 0, and a `Breaking` entry in the CHANGELOG.
- The CHANGELOG separates Added / Changed / Breaking / Fixed per release, and
  every breaking entry states how to migrate.
- Adding a model (a new model directory/manifest with a new `model_id`) is a
  non-breaking addition: existing model IDs, the default model selection
  (`pixai-tagger-v1.0`) and behaviour are unchanged. Display order is stable
  for the listed model IDs; models not in the display-order list sort after
  the listed ones alphabetically by `model_id`, so the relative order among
  unlisted models can change when another one is added.
- Model IDs are published identifiers: once a model ID has been released it is
  never renamed or reused for different weights or preprocessing; a new variant
  gets a new ID.

## Development

```bash
pip install -e ".[cpu,captioner]" ruff pyright pytest
python -m pytest -q
python tools/ci_gate.py ruff
python tools/ci_gate.py pyright
```

`tools/ci_gate.py` compares the current ruff / pyright finding counts against
`tools/ci_baselines.json` so that new warnings cannot be introduced; lower the
baseline after fixing findings. The package can also be imported without being
installed when the repository root is on `sys.path` (what `tests/conftest.py`
does):

```bash
python -c "import tagger_engine; print(tagger_engine.__version__)"
```

### Synthetic ONNX fixture gate

Real-model golden outputs cannot run in CI because the model assets are not
in this repository: there is **no real-model golden gate** in CI. Instead
`tests/test_model_batch_limits.py` builds a tiny synthetic ONNX model (pure
Python protobuf bytes, CPU ONNX Runtime; a spatially sensitive Conv so layout,
channel-order, padding and resize regressions change the scores) and freezes
model enumeration and display order (default selection), the fixture's
preprocessing outputs (golden scores for a bilinear config, a config with the
resampling key omitted and a normalised `" Box "` config) and the automatic
batch/worker defaults. For the captioner, `tests/test_captioner.py` builds four
tiny synthetic ONNX sessions and a minimal WordLevel tokenizer and exercises
`build_captioner`, CPU session creation, manifest file resolution, config
validation, the KV-cache decoder contract, greedy decoding and cancellation.
Both cover the fixture configurations only, not every real model configuration,
and are not a substitute for real-model verification, which is done outside CI
with the actual assets.

## Engine bench (S0 measurement infrastructure)

`python -m tagger_engine.bench` (module `tagger_engine/bench.py`) measures the engine through the public API only
(`build_tagger` + `collect_tag_results`) and writes a JSON payload. The
measurement *definitions* live in `tagger_engine/measure.py` (not part of the
guaranteed surface) so that later slices compare like with like.

```bash
python -m tagger_engine.bench run \
    --models-root models --model-id MODEL_ID --images inputs --limit 3 \
    --provider cpu --batch 2 --workers 1 --warmup 1 --iterations 2 \
    --thresholds general=0.35 --max-tags general=10 \
    --output bench.json --write-legacy legacy.json
python -m tagger_engine.bench run ... --stream --output stream.json
python -m tagger_engine.bench compare --legacy legacy.json --current bench.json
python -m tagger_engine.bench plan --conditions conditions.json --budget-min 30
```

`run --stream` is the streaming entry: the same condition is measured through
`iter_tag_results` instead of `collect_tag_results`, the files are keyed and
compared in the same shape, and each iteration also records `first_item_s`
(time to the first yielded item), `stream_yielded` and `stream_dropped`. The
mode is recorded as `condition.mode` (`batch` / `stream`); a payload recorded in
one mode is never resumed into the other (the condition fingerprint is
unchanged, so the mode check is explicit). A streaming run is a different
measurement from a batch run and the two are not compared against each other.

Fixed definitions:

- **Agreement**: the bench writes no txt, so a file agrees only when its tag
  **set** (order-insensitive), its `status` and its rounded scores are all
  identical; a score difference, a missing `scores` block on either side, or a
  status difference (`written` vs `error`, ...) counts as a mismatch, not as a
  match. Zero comparable files mean *unmeasured*, not 1.0. The GUI owns
  legacy result generation (`generated_by` in the payload); the engine bench
  reads it (`--legacy`) and compares it in the same run, failing the run when
  the comparison does not hold. `concurrent` / `score` modes stay on the GUI
  side, and DirectML conditions are excluded from `concurrent` comparisons.
- **Coordinator time** is exclusive: `coordinator_<state>_s` for eligibility /
  inference / postprocess / write / wait / ask / other / teardown, plus
  `coordinator_total_s` for the whole call. `head_blocked_s` and `budget_wait_s`
  are subsets of the wait time, measured over the wait window itself (never
  before it, never including inference or writes), and they are never added to
  the total. The **measurement interval** is from the first item submission to
  the last result being fixed (streaming closes after the last delivered item is
  consumed by the caller, or in the generator's close/break/islice cleanup when
  all items have already been delivered; consumer processing time between
  yields is included in the interval as `other`, symmetrically for the last item
  as well); its wall clock (`measurement.wall_s`) is the denominator. Session
  creation,
  warm-up and startup are recorded separately (`session_create_s`,
  `warmup_s`, `startup_s`) and stay outside the interval. Delivery,
  finalisation, logging and progress callbacks are outside the `inference`
  state; the exclusive `inference` state is aligned with the core's
  stack + session.run time (activation + selection are reclassified into
  `postprocess`; other call overhead is moved to `other`). If a reclassification
  would move more time than the source state actually has, that scope is marked
  unmeasured (`reclassify_overflow`) instead of silently truncating; the
  whole-run and interval scopes track overflow separately, so a large
  whole-run history cannot contaminate a clean interval (or vice versa).
  The whole-run accounting is always published separately in
  `full_accounting` (also aliased as `coordinator_full`) with its own
  `unmeasured` flag and no stage-threshold block (thresholds apply to the
  measurement interval only); `measurement.unmeasured` depends only on the
  interval accounting. `coordinator_<state>_s` and
  `coordinator_unmeasured_reason` are always written from the current run
  (including unmeasured runs and `no_submission`), so reused stats dicts never
  retain stale values from a previous run. A run with no submitted item has no
  interval and both `measurement` and the coordinator flag report
  `no_submission`. Streaming stop sweeps mark the interval `stream_stopped`
  only when a cancelled item is actually produced: a stop after all remaining
  results are already ready as success is a normal completion, and a stop or
  error delivery before any submission reports `no_submission` rather than a
  sweep reason. If a stopped streaming run is closed after receiving ready
  successes but before the sweep has generated a cancelled item, teardown still
  uses `stream_stopped` when cancelled items could have been generated (or when
  the stop checker is already true at teardown, including before sweep setup),
  not `teardown_before_last_result`, while a fully delivered all-ready run
  remains normal completion. Errorize sweeps mark
  `stream_errorized`; normal completion remains judged. The 5 % `other`
  boundary, its unmeasured reason and `other_ratio_check_applies` are evaluated
  from the same rounded `wall_s` and stored `other_ratio` (6 decimals) that the
  payload contains. If `other` exceeds 5 % of the interval or the
  interval states do not close to the interval wall (within
  `max(1 % of wall, 100 µs)` rounding allowance), the measurement is marked
  unmeasured with a reason and the stage thresholds are not judged
  (`threshold_checks.judged = false`). The 50 ms minimum applies **only** to
  the `other` ratio check (exactly 50 ms is judged, shorter runs are exempt);
  the residual closure check always applies regardless of wall length. The
  uninstrumented `raw_scores` fallback path (a tagger with
  `infer_prepared_scores` + `_postprocess_scores` but no
  `infer_prepared_with_scores`) is recorded as unmeasured with reason
  `raw_scores_fallback_uninstrumented`. Even when a run is unmeasured, observed
  fields such as `head_blocked_s`, `budget_wait_s`, `coordinator_postprocess_s`
  and `queue_depth_max` are retained. Reusing a stats dict resets a common
  per-run key set at every entry point (pipeline, serial fallback,
  `collect_tag_results` before input `list()` validation, unsupported-model
  path, streaming including unstarted close and input-type errors, and the
  pipeline teardown): `preprocess_wall_s`,
  `effective_batch`, `effective_workers`, `final_cap`, `failed_items`,
  `fixed_batch_dim`, `measurement`, `halved`, `onnx_threads_setting` /
  `onnx_threads_session`, coordinator/measurement keys, `stream` / `stream_*`
  keys, `pixel_budget*` keys, and all stage/detail accumulators (`decode_*`,
  `resize_*`, `normalize_*`, `stack_*`, `session_run_*`, `activate_*`,
  `select_*`, `load_s`, `preprocess_worker_s`, `preprocess_s`,
  `preprocess_total_s`, `inference_s`, `postprocess_s`,
  `write_s`, `eligibility_s`, `infer_calls`, `infer_failed_calls`,
  `inference_errors`, `batch_hist`, `shape_hist`, `infer_failed_by_stage`).
  Serial fallbacks write their current values (`effective_batch=1`,
  `effective_workers=1`, `final_cap=1`, current `failed_items` also via
  `finally` when a callback/exception interrupts the loop), and entry errors
  retain reset defaults (0 / absent).
  Non-string stats keys are preserved safely. `preprocess_wall_s` is the span
  from first submission to last collection, or to teardown when a submitted run
  never collected, and is 0 only when no item was submitted.
  `pixel_budget_oversize_active` is always present as a boolean when a
  budget-capable run has a budget (false when not oversize) and is removed when
  the current run has no budget; `coordinator_postprocess_s` is the whole-run
  postprocess state total (the interval value is
  `measurement.state_s.postprocess`).
- **Stage judgement (double numerator)**: each interval measurement records
  both `exclusive_ratio` (each exclusive state's seconds / interval wall) and
  `second_indicator` = `(preprocess_total_s / workers) / interval wall`, where
  `preprocess_total_s = decode_s + preprocess_worker_s` (decode is part of
  preprocessing) and `preprocess_worker_s` is the summed resize + normalize
  worker time. `stage_breakdown` records the `_s` values for `decode_s` /
  `resize_s` / `normalize_s`, `stack_s` / `session_run_s`, and `activate_s` /
  `select_s`, plus `preprocess_worker_s`, `preprocess_total_s`, `inference_s`,
  `postprocess_s` and their `ratio_to_wall` map; the `_n` / `_avg_s` / `_max_s`
  timers remain in `stats` / `stats_per_iteration`, not inside
  `stage_breakdown` (the per-stage `_n` counts are stored in
  `stage_breakdown.counts`; schema v4 requires the exact counts key set,
  validates decode/resize/normalize count equality and bounds only those
  image-unit stages by fixture count, and checks count identities:
  `stack_n` equals `failed_attempts.infer_calls` and the total
  `batch_distribution` (ok + failed) calls, `session_run_n` equals `stack_n`
  minus stack failures, `activate_n` equals attempted calls before activate
  (subtracting stack/session_run/validate failures), and `select_n` equals
  `activate_n` minus activate failures. Inference/postprocess stage counts are
  attempt-based, so split-retry runs may legitimately exceed the fixture image
  count. `failed_attempts.by_stage` keys are limited to
  `stack`/`session_run`/`validate`/`activate`/`select`, values must be
  non-negative integers, and `sum(by_stage) == infer_failed_calls ==
  batch_distribution failed total` (bad types are reported without raising).
  `batch_distribution` keys must be canonical positive decimal integer strings
  (no `0`, leading zero, sign or text) not exceeding effective batch, buckets
  must be exactly `ok`/`failed`, `batch_distribution` must equal `batch_hist`,
  and, because keys are positive, the weighted batch-size sum is automatically
  at least the batch call count; its upper bound is `decode_n` without
  failures (with failures bounded by
  `decode_n + infer_failed_calls * effective_batch`). The fixture object and its
  `count` are mandatory; every iteration's `files` count must equal
  `fixture.count` and both form the preprocess-counts upper bound (so deleting
  or inflating `fixture.count` cannot bypass the bound). Older schema payloads
  (including schema v3 without counts) are rejected and must be **regenerated**;
  offline backfilling of counts is not supported or documented as a migration
  path.
  Threshold checks compare inference >= 70 %, preprocess +
  postprocess <= 15 % (second indicator + postprocess exclusive ratio), and
  preprocess alone <= 25 % / <= 20 % (S1 after) against the second indicator.
  Measurements also carry the condition and fixture fingerprints, environment
  summary, `batch_distribution` (same shape as `batch_hist`), `queue_depth_max`,
  `head_blocked_s`, and `failed_attempts` (calls, failed calls, item failures
  and failed-stage attribution). The representative iteration rule is recorded
  as `representative_definition`: 1 iteration uses that run; 2 use the larger
  wall; 3 or more use the iteration closest to the median wall value (for an
  even iteration count the median is the average of the two middle wall values,
  and ties choose the earliest index). Ratio values are computed from the same
  6-decimal rounded state and wall values used by the schema, so a ~0.2 ms
  interval cannot fail validation from independent rounding. Result payloads
  are schema validated before execution on `run --resume` targets, on CLI
  `run` output, and on the `compare --current` input: missing/invalid keys
  (including requested/applied conditions, `condition_clamped`,
  `applied_condition_model`, `run.contract.condition` with matching provider,
  `fixture.count`, `files` counts, `interval_closed`,
  `other_ratio_check_applies` as a non-null boolean, and accepted unmeasured
  reasons only with their preconditions: `interval_incomplete` requires an
  open interval, `no_submission` requires an open zero-wall interval,
  `other_ratio` requires the other rule to apply with ratio > 5 % (checked on
  both stored and rounded recomputed ratio, consistency tolerance 2e-6),
  `residual` requires an interval sum mismatch beyond tolerance,
  `missing_stage_stats` requires zero stage counts, zero stage times and zero
  `infer_calls` / `infer_failed_calls` / `inference_errors` / `failed_items`,
  and `raw_scores_fallback_uninstrumented` requires zero inference/postprocess
  stage counts and times), non-finite
  numbers, inconsistent ratios or stage/residual accounting, canonical
  representative definition/index, top/representative measurement mismatch,
  iteration wall vs measurement wall, threshold mismatches, missing contract
  fingerprints, or an interval state sum differing from `wall_s` by more than
  `max(1 %, 100 µs)` exit non-zero (direct Python `compare()` /
  `resume_check()` keep their primitive contract checks).
  Top `effective.batch` / `effective.workers` are generated from the selected
  representative iteration (so iterations with different effective values do
  not conflict); `measurement.workers` must match the effective workers
  recorded in the corresponding iteration (`iteration.effective_workers`, and
  top `effective.workers` for the representative); effective workers must satisfy
  `1 <= effective <= min(applied_condition.workers, 16)` (unsupported models
  use 1). Effective batch must equal a non-null model fixed dimension (which
  overrides applied/64 limits and is shared by all iterations) or, for dynamic
  models, satisfy `1 <= effective.batch <= min(applied_condition.batch, 64)`
  and match the representative iteration's `effective_batch`.
  `effective.provider` must
  match the mandatory `run.effective_provider` and
  `environment.effective_provider`; the `effective.cell` key and
  `run.contract.cell` are mandatory and must match. Generated payloads record
  `provider_state` (`known` / `mixed` / `unknown`) at top level, in `run`, and
  in `run.contract`; validation derives it from provider/cell when the
  top-level key is absent, requires and matches `run.provider_state` when the
  top-level key is present, and requires/matches `run.contract.provider_state`
  when the top-level key is present or the contract includes
  `node_assignment` (duplicates must agree; deleting both
  `node_assignment` and `contract.provider_state` from a generated payload is
  rejected). `node_assignment`, when present, must have a `providers` string
  list and its `classes` / `effective_class` / `has_cpu_fallback` /
  `gpu_classes` / `unknown_classes` / `mixed` fields must match a fresh
  `node_assignment(providers)` recomputation; `unknown_classes` entries must
  be unknown provider strings (non-strings and known classes are rejected).
  Deleting only `node_assignment` is accepted when `contract.provider_state`
  remains (documented limitation: the assignment evidence check applies when
  the field is present). `known` requires a known effective provider and a
  non-null cell matching its class; `mixed` requires a known effective
  provider, a null cell, non-empty string `run.contract.provider_issues`, and
  (when `node_assignment` is present) mixed/unknown-class/effective-class-
  mismatch evidence; `unknown` requires an unknown effective provider, a null
  cell, and non-empty string issues. Known payloads cannot carry
  `node_assignment.mixed=true`, non-empty `unknown_classes`, or a
  `mixed execution` issue. Provider issue entries must be non-empty strings.
  Mixed/unknown-provider payloads are schema-valid even when
  `measurement.unmeasured=false` (the run-success gate still rejects provider
  issues separately). When both the condition provider and effective provider
  name known classes, they must match, except that an exact recorded
  `expected <condition-class> but effective is <effective-class>` issue (a
  provider failure rejected by the success gate) is accepted for a known
  provider mismatch as well; `auto` and unknown classes are skipped.
  A condition mismatch without that recorded issue is rejected.
  `condition_model` and `applied_condition_model` must agree with the
  requested/applied batch/workers and the contract provider. A run marked
  unmeasured must have a non-empty reason from the generated reason set, and
  `interval_closed=false` requires `unmeasured=true`. Stage identities are
  checked with rounding-derived and counts-bounded tolerances: inference and
  postprocess equality and state-vs-stage use rounding tolerance, while
  `preprocess_worker_s` vs `resize_s + normalize_s` allows 0.1 ms per validated
  resize count plus 0.05 ms, and is still checked when a run is unmeasured
  (except the explicitly uninstrumented raw_scores fallback). Iteration
  `wall_s` is the measurement-interval wall (used for representative selection
  and throughput), while the whole collect call wall is recorded as
  `raw_wall_s`; `raw_wall_s` must be at least the interval wall (within 1 µs
  rounding), at least the full-run `coordinator_total_s` from
  `stats_per_iteration` when available, and at most that full-run wall +
  `max(2 s, 50 %)` (falling back to interval wall + `max(2 s, 50 %)` when full
  stats are absent). When `stats_per_iteration` is present, its length must
  match `iterations`; if the key is omitted, validation falls back to the
  interval-only anchors (per-iteration coordinator checks are skipped and
  `raw_wall_s` uses the interval-wall upper bound). Each
  `stats_per_iteration` entry must be an object with finite non-negative
  `coordinator_total_s` >= interval wall that matches the sum of the
  `coordinator_<state>_s` keys plus the recorded
  `full_accounting.residual_s` (within unified tolerance). `full_accounting`
  must be internally consistent in wall/state/residual, and its
  `state_s.<state>` values are cross-checked state-by-state against
  `coordinator_<state>_s`. A large legitimate teardown residual is accepted
  while inflating `coordinator_total_s` alone is still rejected. The stored
  `residual_s` must match `max(0, wall_s - state sum)` within the 6-decimal
  rounding upper bound (`5.5e-6`), preventing boundary tampering such as
  lowering `residual_s` by `1e-5` to push a 5.01 % `other` ratio to 4.99 %.
  `fixed_batch_dim` is recorded at top level, `run.fixed_batch_dim`, every
  iteration, and each `stats_per_iteration` entry; when the model has a fixed
  dimension (`fixed_batch_dim` is non-null), those anchors are mandatory and
  must match (for dynamic models the keys may be omitted, and are checked if
  present). Using the full-run wall
  as the upper-bound anchor allows legitimate slow teardown/GC/shutdown while
  still rejecting arbitrary values. Sweep conditions are
  clamped to the fixture: `batch <= image count` and
  `workers <= floor(image count / batch)`; requested and applied batch/workers
  are both recorded (`condition_clamped`), and `plan` deduplicates collapsed
  conditions and reports them as duplicates. Invalid batch / workers /
  fixture-count values are rejected with an error.
  For stats-less collection shims (external/fake `collect_tag_results`
  implementations that omit coordinator or measurement stats), `bench.py`
  records explicit fallback anchors: a missing `coordinator_total_s` is filled
  with the rounded iteration wall and all wall time attributed to
  `coordinator_other_s` (other states 0), and any supplied
  `full_accounting` / `coordinator_full` is dropped so the synthetic
  allocation cannot conflict with the original full accounting. If a
  `measurement` block already exists, its own `unmeasured` flag and stage data
  are preserved unchanged (coordinator fallback alone does not mark a measured
  interval unmeasured). A missing `measurement` is synthesized with
  `state_s.other = wall_s`, zero residual and zero stage stats/errors, marked
  `unmeasured=true` with reason `missing_stage_stats`; only this
  missing-measurement fallback is marked unmeasured. Real pipeline stats are
  used unchanged.
- **Histograms**: `batch_hist` = `{"ok": {"4": n}, "failed": {...}}` and
  `shape_hist` = `{"real": {"Bx3xHxW": n}, "padded": {...}}` (padded rows are
  counted separately from real rows). `infer_calls` counts attempts including
  failures (`infer_failed_calls` is the failed subset).
- **Stage timings** are recorded once, inside `infer_prepared`
  (`stack_*`, `session_run_*`, `activate_*`, `select_*` with `_s` / `_n` /
  `_avg_s` / `_max_s`). `inference_s` = stack + session.run and
  `postprocess_s` = activate + select; the coordinator does not add them again
  (no double counting). Each stage is timed with `try/finally`, so the time a
  stage spent before failing is kept too (a slow `session.run` that raises still
  shows up in `session_run_s`). Preprocessing records `decode_*`, `resize_*`
  and `normalize_*` in the worker (`decode` = open/EXIF/load, `resize` = RGB /
  alpha conversion, resize and canvas paste, `normalize` = channel order,
  scaling, mean/std, layout and batch stack). Failed inference attempts are
  attributed to the failing stage in `infer_failed_by_stage` and summarised in
  `failed_attempts`.
- **Environment metadata** records OS / Python / NumPy / Pillow / ORT / logical
  CPUs / affinity / RAM / GPU identification, plus `physical_cpu` with the
  method that produced it. Physical cores are never derived from half the
  logical CPUs: when the OS API is unavailable the value is `null` and the
  source says `unavailable`. Session creation and warm-up are separate,
  out-of-interval keys and are **measured** by the bench (`session_create_s`
  around tagger construction, `warmup_s` around the warm-up loop,
  `startup_s` before construction);
  `environment.providers` holds the session's provider list, and the payload
  records the model-config **content** fingerprint plus the fingerprint of the
  tag CSV that `build_tagger` actually uses (the file named by
  `model_config.json`'s `tags_csv.file_name`, falling back to the
  `selected_tags*.csv` search), so a custom-named tag CSV or a relocated config
  cannot be resumed over. The fixture fingerprint is taken relative to the
  scanned fixture root, so swapping same-named files between subdirectories is
  detected too.
- **Fixture metadata** records format counts, pixel median / p90 / max, alpha
  and EXIF-rotation counts; augmented fixtures are split out and the run is
  marked unmeasured when the augmentation ratio exceeds 25 %.
- **Resume**: the payload carries a resume key (engine version, commit, model
  fingerprint, fixture fingerprint, condition schema, environment summary,
  order, grouping) and a condition fingerprint (batch / workers / provider /
  threads / warmup / iterations / thresholds / caps / fingerprints / effective
  provider / budget / provider options). A mismatch refuses to resume; the
  environment comparison uses a relative tolerance only for the timing keys.
  Split groupings and the condition order are part of the key, so a split that
  mixes condition groups cannot be resumed.
- **Version ownership** covers NumPy, Pillow and ONNX Runtime: the versions must
  match the legacy run exactly, and a mismatch marks the comparison *unmeasured*
  (the gate is never lowered). Each of the three pins must be present on **both**
  sides: a key missing from either payload (or both) makes that version
  unverifiable, which also makes the comparison unmeasured — a missing
  `environment` block or a partial one is not treated as a match. The bench
  writes the versions into the legacy JSON it emits for this reason, and a legacy
  payload whose `provider` is null or unknown is rejected as unmeasured.
- **Provider runs use separate process environments**: the caller selects the
  extra / venv / runtime components *before* starting the process, so one
  process never switches providers at run time. Conditions of different
  providers therefore run in separate processes with their own legacy result
  (`grouping` keeps them apart, so a split cannot mix them), and the legacy
  baseline is re-taken per provider environment.
- **Provider identity is three-valued** (`cuda` / `directml` / `cpu`); a value
  that cannot be interpreted is *unknown* and gets no cell (it is never counted
  as CPU). `session.get_providers()` is the EP list, not a node assignment, and
  the CUDA / DirectML candidate chains legitimately read `[GPU, CPU]`, so a CPU
  entry alone is **not** mixing. A run is treated as mixed (no cell) only when
  the effective provider is CPU while a GPU class is also listed, when two
  different GPU classes are listed, or when the tagger's `effective_provider`
  disagrees with the session's first provider, or when the session lists an
  execution provider the engine does not know (it is recorded in the issues and
  keeps the measurement out of every cell). `--provider auto` is not a provider
  request, so it is not reported as a mismatch. DirectML results are
  stored under their own cell — never written back into the CUDA/GPU cell.
  Freezing a cell keeps the existing rule: unstable self-agreement (< 0.95) or a
  legacy ratio below the threshold means *unmeasured*, not a lowered gate.
- **Time budget**: the estimate counts the fixed cost (child startup, session
  creation, legacy pass, score comparison) **once per run** and adds a marginal
  cost per condition (iterations included, warm-up per condition). The reduction
  order is fixed: iterations first (each condition drops to 1), then optional
  conditions are dropped. Dropped conditions are recorded as unmeasured; if the mandatory cells
  alone exceed the budget the plan reports `within_budget: false` instead of
  silently dropping them. The budget applies to **one run** — the total of a
  split execution is recorded separately and is not compared against it.
- **Run success**: `run` exits non-zero (and `ok` is false) when the provider
  check reports issues, no cell could be assigned, any iteration wrote nothing or
  reported item errors (all iterations are checked, not only the last), the
  self-agreement is unstable (< 0.95), or the `--legacy` comparison does not hold
  (contract problems, unmeasured agreement, agreement below the gate, or
  unverifiable versions). Artefacts are written **only** when the run succeeds:
  a failed run reports the paths it refused to overwrite, so a failing run can
  never become the legacy baseline for the next comparison.
  `compare` follows the same rule. A successful `run` also records the effective
  batch / workers so the requested and effective conditions can be compared
  later, plus per-iteration stats.
- **Install provenance**: the payload records the commit, whether the working
  tree is dirty and whether the install is editable, so M1/M2 runs can be tied
  to fixed tags. Peak memory is read from `VmHWM` where available and the
  sampler never spawns `nvidia-smi` inside the measurement interval.

Pixel budget (S2, provisional): the engine now has a two-stage entry
(`OnnxTagger.probe_one` → `OnnxTagger.prepare_probed`). Header probing only reads
dimensions/format/mode/EXIF and closes the handle (no FD is held); the decode
step re-opens the file and verifies size + mtime before using it. The
coordinator owns the budget and acquires it in submission order before a decode
is submitted (both the first submission and re-submissions such as ASK-answered
items pass the same gate), releasing it when the decode finishes (including
error, stop and cancel paths). Order is strict FIFO: small followers may not
overtake a large head, so a large head blocks the queue until it releases (the
ASK look-ahead window is unchanged by the budget). A single item larger than the
whole budget runs alone. The cap is
configured on the tagger (`tagger.pixel_budget_bytes`) or via
`TAGGER_ENGINE_PIXEL_BUDGET_MB`; the default is 1 GiB. Header failures become
`load` errors and keep only stringified error text (no exception object or
traceback is retained). Pillow's own limits still apply before the budget does:
an image above `Image.MAX_IMAGE_PIXELS` raises `DecompressionBombError` at decode
time (Pillow only warns between `MAX_IMAGE_PIXELS` and twice that limit, and
raises `DecompressionBombError` above twice the limit) and is reported as a
`load` error, not as an oversized budget item. Tests
for the budget use small synthetic images plus explicit estimates; a header-only
giant does not reproduce real decode cost, so full-scale budget tests use
synthetic pixel data with the estimate injected. A tagger that has a callable
`prepare_one` but lacks the rest of the pipeline interface is rejected instead of
being silently serialized (`prepare_one = None` remains an explicit opt-out).

Where the budget does **not** apply: the serial fallback (`infer_batch` for
taggers without the pipeline interface) and single-image inference
(`tag_image_file`) do not take the coordinator-owned budget, because neither
goes through the batched submission path; they keep their previous memory
behaviour. The gated path is the batched pipeline (`run_tagging` /
`collect_tag_results`) with a two-stage tagger.

## License

MIT. See [LICENSE](LICENSE). This project was extracted from ImageTaggerGUI;
see [MIGRATION.md](MIGRATION.md) for provenance.
