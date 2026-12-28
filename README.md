# tagger_engine

[English](README.md) | [日本語](README_ja.md)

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

The package is not currently published on PyPI (`pip install tagger_engine`
does not resolve); install it from this Git repository with the required
extra in a PEP 508 direct reference. The current release is `0.4.0` (tag
`v0.4.0`, commit `166457f80e9aef08079c08ba5d56f3a494eb618d`):

```bash
pip install "tagger_engine[cpu] @ git+https://github.com/wai55555/tagger_engine.git@v0.4.0"
pip install "tagger_engine[gpu] @ git+https://github.com/wai55555/tagger_engine.git@v0.4.0"
pip install "tagger_engine[directml] @ git+https://github.com/wai55555/tagger_engine.git@v0.4.0"
pip install "tagger_engine[cpu,captioner] @ git+https://github.com/wai55555/tagger_engine.git@v0.4.0"
```

The `cpu` / `gpu` / `directml` extras pin ONNX Runtime to `1.23.0`; choose
exactly **one** ONNX Runtime provider extra (the optional `captioner` extra adds
`tokenizers==0.23.1` for `build_captioner` and can be combined with the chosen
provider extra, e.g. `[cpu,captioner]`; it is not a second ORT extra and is not
part of the base install). `requires-python = ">=3.10"` with no declared
upper bound (CI verifies Python 3.10 on Ubuntu and Windows, plus extra
resolution there; DirectML is Windows-only). The `gpu` extra requires a
compatible `onnxruntime-gpu==1.23.0` wheel for the target OS/Python, and model
assets/extra runtime DLLs are not bundled.

Consumers pin the release tag **and** the commit it points at (see
[Versioning and compatibility policy](#versioning-and-compatibility-policy)):

```bash
# tag pin with an extra
pip install "tagger_engine[cpu] @ git+https://github.com/wai55555/tagger_engine.git@v0.4.0"
# commit pin (same release, immune to a moved tag)
pip install "tagger_engine[cpu] @ git+https://github.com/wai55555/tagger_engine.git@166457f80e9aef08079c08ba5d56f3a494eb618d"
```

## Usage

```python
from pathlib import Path

import tagger_engine

models = Path("models")
built = tagger_engine.build_tagger(
    "wd_eva02_large_v3", models, device="auto",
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
The engine does not read `ui` from a manifest automatically: the caller obtains
`raw_ui = entry.config.get("ui")` from the `ModelEntry.config` returned by
`discover_models`/`get_model_entry`, checks it is a dict (`ui_cfg = raw_ui if
isinstance(raw_ui, dict) else {}`), and passes it to `seed_thresholds_limits` /
`thresholds_limits_for_tagger`. If no thresholds are passed to
`run_tagging`/`collect_tag_results`, they use the `0.0` threshold behavior
described above regardless of `ui`.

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
pip install "tagger_engine[cpu,captioner] @ git+https://github.com/wai55555/tagger_engine.git@v0.4.0"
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

## Model configuration (`model_config.json`)

Each model directory carries a `model_config.json`; `build_inference_config`
reads its `inference` / `tags_csv` blocks. Omitted keys keep their defaults, so
manifests that use only documented values keep working unchanged; the
resampling validation below is a breaking change for a manifest that relied on
an unrecognised value being silently accepted.

Only keys documented below are read. Unknown keys at the manifest block level
(top-level, `network`, `inference`, `tags_csv`, and `ui`) are silently ignored
(no typo detection; the captioner block is different and rejects unknown keys).
This exception is the contents of a validated mapping such as
`inference.max_batch`: unknown keys inside the `max_batch` object are rejected
as invalid (it sets `unsupported_reason`), not silently ignored.
When `build_inference_config` records a reason, only the **first** reason is
kept (`unsupported_reason`), and any non-empty `unsupported_reason` makes
`build_tagger` return `kind="unsupported"` (the tagger object may still exist
but must not be used for inference). Validation errors raised as `ValueError`
(`layout`, `channel_order`, `output_activation`, wrong normalize vector
type/length) make `build_tagger` return `kind="error"`.

- `inference.max_batch` (optional) declares the model's batch upper bound:
  - a positive integer applies to every provider class;
  - an object maps provider classes to positive integers: `"gpu"` (the GPU
    execution providers: `CUDAExecutionProvider`, `DmlExecutionProvider`,
    `TensorRTExecutionProvider`/`TensorrtExecutionProvider`) and `"cpu"`
    (everything else, including `CPUExecutionProvider` and any unknown/
    unlisted EP). Per-EP keys are not supported: one cap covers the whole
    `gpu` class.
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

### Adding a tagger model

A new tagger model does not need engine code changes when it fits the
preprocessing and output contract below. Put a directory directly under a
models root with `model_config.json`, the ONNX file and the tag file:

```
<models_root>/<directory>/
    model_config.json
    model.onnx                 # or the single .onnx file named in network.files
    selected_tags.csv          # or tags_csv.file_name / selected_tags*.csv fallback
```

How `discover_models(models_roots, pixai_model_dir, *, include_missing_pixai=True)`
finds entries (`models_roots` is a sequence of root paths in priority order;
there is no `resource_root` keyword—`build_tagger` passes `[models_root,
resource_root]` when a resource root is supplied):

- `include_missing_pixai` (keyword-only, default `True`) controls whether the
  synthesized PixAI v0.9 pseudo-entry is included even when
  `<models_root>/pixai-tagger-v0.9/model.onnx` is absent; with `False` the
  pseudo-entry is included only when that file exists. Regardless of this
  flag, `pixai-tagger-v0.9` is always pre-reserved as a seen `model_id`, so a
  manifest using that ID is always skipped as a duplicate.
- Roots are scanned in order (`models_root`, then optional `resource_root`).
  Only **immediate child directories** containing a regular `model_config.json`
  are considered, in directory-name order within each root. A directory name is
  reserved as seen as soon as the first root has a directory containing a
  regular `model_config.json`, **before** that JSON is parsed. Therefore an
  unreadable/invalid JSON file or non-object in the first root still hides a
  same-named valid directory in a later root (a directory without
  `model_config.json` does not reserve the name). `model_dir` is always
  `<models_root>/<directory>` (the first/user-writable root), even when the
  config itself was read from `resource_root` (a config-only bundled root).
- `model_config.json` must be a UTF-8 JSON object without a BOM (a BOM makes
  parsing fail). An unreadable/invalid JSON file, non-object, invalid
  `model_id`, unknown `model_type`, or duplicate `model_id` is skipped. Skips
  are reported only through the debug logger injected by `set_log_fn`; with no
  logger injected they are silent.
- `model_id` (optional): defaults to the directory name; must be a non-empty
  string after trimming; duplicate checking uses the set of already accepted
  (listed) IDs. `pixai-tagger-v0.9` is reserved by the synthesized pseudo-entry
  (no `model_config.json` on disk); a manifest using that ID is skipped as a
  duplicate. Entries skipped for an unknown `model_type` or hidden by an
  incomplete `manual_download` are **not** added to the seen ID set, so a later
  entry with the same `model_id` can still be accepted.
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
  omitted from `discover_models` (debug log). Discovery itself joins each key
  directly as `model_dir / name` and does not apply the safe-single-component
  check: a subdirectory/separator key, a `../` traversal key, or an absolute
  path can satisfy discovery if that path exists (possibly outside the model
  directory), then building the tagger fails with `kind="error"` when that name
  is selected as the ONNX or tags file. Once complete it behaves like any other
  model.

Manifest keys read by the tagger engine (only these keys have read sites in
`tagger_engine`; consumer-only metadata such as `license`, `ui.*`, or
`tags_csv.default_category` is not read by this package):

- **`network` / `network.files`** (object mapping filename to URL string): the
  engine reads the mapping keys as the declared download/required file names;
  values are used by the consumer/downloader. For ONNX resolution
  (`primary_onnx_file_name`): exactly one key whose lowercased name ends in
  `.onnx` (case-insensitive suffix) is used; if there are zero or multiple such
  keys, `"model.onnx"` is used when present, otherwise the fallback is
  `"model.onnx"` (with a debug log). ONNX and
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
  | `pad_color_rgb` | list/tuple of 3 integers 0–255; `null` is accepted and is equivalent to omitting the key | `[0, 0, 0]` | falls back to default and records `unsupported_reason` |
  | `alpha_background_rgb` | list/tuple of 3 integers 0–255, or `null` | `[255, 255, 255]` | falls back to white and records `unsupported_reason`; `null` disables alpha flattening and uses `convert("RGB")` (different from `pad_color_rgb`) |
  | `normalize_mean`, `normalize_std` | each `null` or list/tuple of exactly 3 non-bool numbers | `[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]` | wrong type/length raises `ValueError` (`error`); non-finite values or `std <= 0` disable both (set `null`) and record `unsupported_reason`; if either is `null`, normalization is skipped |
  | `extra_inputs` | list/tuple of strings | `[]` | falls back to `[]` and records `unsupported_reason`; the only generated extra input is `padding_mask`; any other declared name makes the session `unsupported` (see the extra-input rules below) |
  | `output_name` | string or `null` (stored as `InferenceConfig.output_name_hint`) | `null` | non-string falls back to `null` and records `unsupported_reason` |
  | `output_activation` | `"sigmoid"` or `"none"` | `"sigmoid"` | raises `ValueError` (`error`) |
  | `resampling` | `nearest`, `bilinear`, `bicubic`, `lanczos`, `box`, `hamming` (case/outer whitespace ignored for validation; original string kept) | `"lanczos"` | unknown/invalid falls back to `lanczos` and records `unsupported_reason` |
  | `max_batch` | omitted = no cap; positive integer (all classes); or object with only `"gpu"`/`"cpu"` keys and positive integer values; `"cpu"` means all non-GPU classes including unknown EP; `{}` = no cap | omitted (no cap) | explicit `null`, unknown keys, non-positive/non-integer/bool values disable the cap and record `unsupported_reason` |

  `max_batch` caps automatic and explicit batch settings in the pipeline entry
  points (`run_tagging`, `collect_tag_results`, `iter_tag_results`); direct
  low-level calls (`infer_prepared`, `infer_prepared_scores`, `infer_batch`) are
  not clamped. A fixed ONNX batch dimension takes precedence over the declared
  cap in the pipeline (see the example in the `max_batch` bullet above).
  `output_name` resolution order: use the hint if it is present in session
  outputs; otherwise if there is exactly one output use it; otherwise try
  `"prediction"` then `"logits"`; if still ambiguous the tagger is
  `unsupported` (the output tensor cannot be identified).

  Extra-input/session-shape rules (construction and first inference):
  - The primary image input must be the **first** session input (`inputs[0]`);
    its name must not be `padding_mask`; it must be 4D `tensor(float)` with
    fixed channel dimension 3 (if fixed), fixed spatial dimensions equal to
    `input_size` (if fixed), and a fixed batch dimension of at most 64. Any
    violation makes the tagger `unsupported`.
  - If `extra_inputs` lists `padding_mask`, the session must contain an input
    named `padding_mask` (missing -> unsupported with
    `生成する追加入力がセッション入力にありません`). Its shape rank must be
    exactly 3 unconditionally (`len(shape) == 3`); if its metadata is declared,
    its dtype must be `tensor(bool)`, any fixed spatial dimension must equal
    `input_size`, and any fixed batch dimension must equal the main input's
    fixed batch dimension (mismatch -> unsupported). The engine generates this
    bool mask with `False` on the pasted image region and `True` on padding.
  - If `extra_inputs` lists any name other than `padding_mask`, construction
    returns `unsupported` (`コードが生成できない追加入力が指定されています`).
  - If the session has an extra input not listed in `extra_inputs` (after the
    first input), construction can still return `ok`; if inference then fails
    before any successful inference (single-item/fixed-batch failure, or the
    final split retry), the pipeline marks the tagger `unsupported_reason`
    `生成対象外の必須セッション入力があり推論できません` (an ungenerated required
    session input prevents inference), sets `stats["final_cap"] = 0`, and
    stops; the undeclared input is never fed.
- **`tags_csv`** (object; missing/non-object means defaults):
  - `file_name` (optional string): safe single path component resolved relative
    to the model directory. Unsafe truthy name -> `kind="error"`; missing file
    -> `kind="missing"`. `null`, `false`, or any other falsey value is treated
    as omitted and falls through to the search below. If omitted/empty, the
    engine searches the model directory in order: `selected_tags.csv`,
    `selected_tags_v3.csv`, `selected_tags_v3c.csv`, then sorted
    `selected_tags*.csv`; the first existing file is used.
  - `format` (default `"pixai6col"`): exact case-sensitive match against one of
    `pixai6col`, `simple3col`, `wd4col`, `idx_json`, `pixai_v1_config`,
    `camie_metadata_json` (no trimming or case folding). The builder does not
    validate this value; an unknown format fails in `load_selected_tags` with
    `ValueError` (build result `error`). Loader shapes:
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
    Category names are trimmed and lowercased before matching; numeric codes
    are `0`=general, `1`=artist, `2`=rating, `3`=copyright, `4`=character,
    `5`=meta, `6`=model, `7`=quality, `8`=year, and `9`=rating for
    wd-14/wd-eva02 manifests (`9` is **not** style; style is only the string
    `"style"`). An unrecognized category is mapped to `general` so tag rows are
    never dropped.
- **Consumer-side `ui` seed metadata (not read by `tagger_engine`)**: the
  engine does not read a manifest's `ui` key during discovery or build. These
  keys are consumed only when the caller extracts `ui_cfg =
  entry.config.get("ui", {})` from the `ModelEntry` and passes it to
  `seed_thresholds_limits` / `thresholds_limits_for_tagger` /
  `model_default_threshold` / `model_default_limit`; without that wiring the
  keys have no effect and inference thresholds default as described in Usage.
  - `categories`: list of category name strings (default
    `["general", "character"]`); recognized names are exactly lowercase
    `general`, `character`, `rating`, `copyright`, `artist`, `meta`, `model`,
    `quality`, `year`, `style` (matching is exact and case-sensitive here,
    unlike tag-file category matching). These are the seed targets; in
    enum-keyed seeding an unknown name is skipped.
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
  - Category keys in `ui.categories` and in `default_thresholds` /
    `default_limits` require the exact lowercase names above; mixed-case or
    unknown keys are not matched (unlike tag-file categories, which are trimmed
    and lowercased).
  - The helper functions do not validate `ui_cfg` types: passing a non-object
    `ui` (`null`, string, list) directly can raise `AttributeError` on `.get`;
    `default_thresholds`/`default_limits` set to `null` or a non-object likewise
    fail when `.get(category)` is called; `categories` is iterated as supplied,
    so a string iterates characters (all unknown to enum-keyed seeding, leaving
    every category blocked at threshold `1.1` / limit `0`), and non-string
    entries are skipped. Extract a dict defensively as shown in Usage.
- **Unknown keys** in the manifest blocks documented here are silently ignored
  (no typo detection). Use the exact key names in this table; a typo falls back
  to the default and does not set `unsupported_reason`.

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

## Public API contract

This section is the contract. The English `README.md` is the authoritative
text; `README_ja.md` is the Japanese translation (its contract and bench
sections are condensed summaries and the English text takes precedence), and
the test suite pins that its contract subsection lists the same guaranteed
names in the same layers. It is enforced by
`tests/test_public_api_contract.py`, which pins the `__all__` name set, checks
that every name listed below is importable, and checks that `__version__`
matches `pyproject.toml`. Adding a guaranteed name means updating this section,
`__all__`, `README_ja.md` and that test together.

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
- Calibration core (`tagger_engine.calibration`, re-exported at the package
  root): `CALIBRATION_SCHEMA_VERSION`, `CALIBRATION_MATERIAL_SOURCES`
  (`original` / `augmented` / `synthetic` / `mixed` / `unknown`),
  `CALIBRATION_COMPOSITIONS` (`measured` / `synthetic` / `safe_fallback`),
  `CalibrationValues`, `CalibrationSample`, `CalibrationSelection`,
  `CalibrationAutoResolution`, `CalibrationContext`, `CalibrationApplication`,
  `CalibrationTransition`, `select_calibration`, `resolve_auto_calibration`,
  `resolve_batch_workers_with_calibration`, `calibration_payload_problems`,
  `calibration_save_problems`, `make_calibration_payload`,
  `serialize_calibration`, `deserialize_calibration`, `apply_calibration`,
  `calibration_proposal_suppressed`, `transition_calibration_storage`.
  `resolve_auto_calibration` and `resolve_batch_workers_with_calibration`
  take `provider_class` from `classify_provider` (`"gpu"` / `"cpu"`); any other
  value (such as `"directml"`) makes the table lookup fail. The safe-side
  candidate is adopted only for automatic items that need the table result;
  when explicit settings and calibration values already fill both items (and
  no fixed dimension applies), no safe-side fallback is used and `reason` is
  `ok`.
  Candidate selection only considers samples inside the clamp ranges batch
  1..64 and workers 1..16; out-of-range samples are excluded, not clamped.
  Samples may be `CalibrationSample` objects or mappings whose accepted keys
  are `batch`, `workers`, `throughput` and `failed`. A successful mapping
  sample with any other key (for example `cancelled` or `error`) is invalid and
  excluded. Failure, cancellation and errors are represented by a truthy
  `failed` value (`True`, `1`, non-empty strings and values whose truthiness
  raises are failures, fail-closed); a failed mapping sample with a valid
  condition is recorded as a failed condition even when diagnostic keys
  (such as `error`) are present, so it still prunes itself and every condition
  at or above it (both batch and workers at least as large).
  Duplicate
  measurements of one condition aggregate to the maximum throughput, and any
  failure excludes the condition. Adoption is the smallest configuration
  reaching the caller-supplied knee fraction of the maximum throughput
  (undetermined cases return no adoption). A fixed batch dimension takes
  precedence over the model-declared batch cap (a fixed dimension above the
  cap is kept) and over explicit, calibration and table values; the model cap
  clamps automatic and explicit values when no fixed dimension exists. A
  When an automatic item needs the table result and the table lookup fails, the
  safe-side candidate (`batch=1, workers=1`, or `batch=fixed_batch_dim,
  workers=1` when a fixed dimension applies) is adopted without requiring full
  confirmation; when explicit settings and calibration values already fill both
  items, no safe-side fallback is used and `reason` is `ok`. Resolution reports `reason` `ok` or
  `table_failed_safe`, and `batch_source` / `workers_source` as `fixed` /
  `explicit` / `calibration` / `table` / `safe_fallback`.
  Saved results carry a required schema version, app, model identity, effective
  provider, onnx_threads, material source category, batch, workers, composition
  and full_verification. Unknown keys, a missing or future schema version,
  out-of-range values, NaN/infinity, bools or strings where numbers are
  required, unencodable strings (lone surrogates), a batch above the declared
  cap (without a fixed dimension) and a batch conflicting with the fixed
  dimension are rejected and fall back to the table lookup. Model identity,
  effective provider, onnx_threads and a fixed-dimension batch mismatch
  invalidate an old result; a changed `max_batch` invalidates it only when the
  stored batch exceeds the new cap (and no fixed dimension applies), and a
  changed material source category invalidates it only when the context
  specifies one. A synthetic composition is not saved until it has full
  confirmation; `safe_fallback` does not require full confirmation but is only
  saved/applied when its batch/workers match the safe-side candidate definition
  (workers=1, batch 1 or the fixed dimension for the context). Because the
  fixed dimension is known only from `context.fixed_batch_dim`, a fixed-dimension
  `safe_fallback` (`batch=fixed_batch_dim, workers=1`) passes saving, applying and
  proposal suppression only when the context is supplied; without a context
  only the `batch=1, workers=1` safe candidate passes.
  `calibration_payload_problems`, `calibration_save_problems`,
  `serialize_calibration`, `apply_calibration`, `calibration_proposal_suppressed`
  and `transition_calibration_storage` accept a dict or its JSON string form and
  treat unparseable, deeply nested or semantically invalid input as not-applied
  (the transition payload is always returned as a dict).
  `calibration_payload_problems`, `calibration_save_problems`,
  `serialize_calibration` and `calibration_proposal_suppressed` treat
  `context=None` as omitting the condition check; `apply_calibration` and
  `transition_calibration_storage` require a real `CalibrationContext` and treat
  `None` or any non-context value as not-applied / dropped (with problems). `serialize_calibration`
  parses a string payload and serializes the dict, so it never double-encodes;
  `deserialize_calibration` takes the JSON text. `make_calibration_payload` and
  `deserialize_calibration` validate the format only; they do not imply
  saveability (use `calibration_save_problems` or `serialize_calibration` for
  the save gate). Injected calibration values use the distinct
  `CalibrationValues` type and apply only to automatic (0) items (one-sided
  `None` values fall through to the table lookup per item); explicit settings
  are never overwritten by calibration values (a fixed batch dimension is a
  separate higher-priority constraint that also overrides an explicit batch).
  Proposal suppression is a pure decision over a valid saved result (dict or
  JSON string) or explicit settings. Storage transitions keep an old valid
  result on recalibration failure only while it is still valid for the current
  conditions; callers pass `new=None` when calibration failed, was cancelled or
  was undetermined (passing a substitute payload such as `safe_fallback` makes
  it a valid new result and overwrites the old one).
- Calibration supervision and sweep orchestration (`tagger_engine.calibration_sweep`,
  re-exported at the package root): `SUPERVISION_SCHEMA_VERSION`,
  `SweepCondition`, `SweepResult`, `SupervisionResult`,
  `supervision_payload_problems`, `write_supervision_result`,
  `run_supervised_condition`, `run_calibration_sweep`.
  `run_supervised_condition` starts one child process (no shell or helper
  process, stdin/stdout/stderr routed to DEVNULL) and passes a caller-unique run
  identifier, the absolute result path and the batch/workers condition through
  environment variables; `run_id` must be unique per execution and `result_path`
  must be exclusive to one run (no concurrent runs sharing a result path). If
  `env` is given it replaces the environment completely (`os.environ` is not
  inherited) and the supervision variables are added/overwritten. Results are
  read only from the result file: it must be a regular file (symlink, FIFO,
  device, Windows reparse point, oversized file over the protocol limit,
  non-UTF-8 and duplicate JSON keys are rejected), and only a complete file
  whose schema version, run id and batch/workers condition match is adopted.
  Partial, stale, mismatched, invalid, non-zero-exit and ok-with-error results
  are rejected; a stale file already present at the result path is cleared
  before spawning. The result path is made absolute by resolving only its
  parent directory and keeping the final component: an existing symlink at that
  path is unlinked itself (never its target), and a symlink created later is
  rejected. `SupervisionResult.adopted` validates status ok, payload schema,
  returncode 0 (integer), recovered true (bool) and empty problems; an ok
  payload carrying an error is not adopted. A per-condition timeout terminates the child, waits for the
  caller-supplied grace period and then kills it, returning a timeout failure.
  Cancellation terminates the child, removes the result file and returns no
  payload; recovery failure on timeout or cancellation is reported in
  `problems`, with `recovered=False` and the pid when known. The clock returning
  NaN/infinity or raising falls to timeout without infinite waiting, and any
  exception after spawn (including KeyboardInterrupt) stops the child, removes
  the result file and re-raises. On POSIX the supervisor captures the process
  group at spawn (for `subprocess.Popen` handles) only when pgid equals the
  child pid; a custom `spawn` that ignores the supervision kwargs and lands in
  another process group, or that reaps the child before returning so pgid
  cannot be verified, gets no group signalling (direct child only): problems
  records that group signalling is disabled, `recovered` becomes false, the
  result is not adopted, and the sweep aborts instead of continuing with a
  possibly leftover descendant. A non-Popen wrapper handle is supervised by
  direct-child operations only and has no process-group guarantee; production
  spawn implementations should return `subprocess.Popen`. It sends SIGTERM to the group and SIGKILL after the
  grace period on timeout/cancel, and also drains/kills leftover group members
  after a child exits; a normal exit that leaves descendants in the captured
  group is invalid (not adopted). This group check is limited to descendants
  that stay in the captured process group: a grandchild that leaves via
  setsid/setpgid is not detected and its exit may still be ok. When the
  supervisor is a subreaper, zombie grandchildren can keep the group-liveness
  check succeeding and consume grace+recovery (fail-safe, no orphan escape).
  On Windows only the direct child is terminated/killed: descendant/process-tree
  cleanup is not guaranteed (no Job Object integration). The child contract is
  not to create grandchildren; the supervisor does not prevent that on Windows.
  The `spawn` contract requires honouring the supervision kwargs
  (start_new_session on POSIX, creationflags on Windows, shell, env, cwd,
  stdin/stdout/stderr), returning immediately without waiting for/reaping the
  child (otherwise pgid verification fails and the result is not adopted), and
  if spawn raises after creating the child the spawn implementation must clean
  the child up (the supervisor never receives a handle).
  `write_supervision_result` writes a validated result file atomically.
  `run_calibration_sweep` takes a caller-supplied measurement callable (the
  engine does not acquire, compose or validate material), sweeps ascending from
  the smallest condition with caller-supplied step and ceiling values (the
  ceiling is an upper bound; it is measured only when a step lands on it, and
  each step must not exceed its ceiling), prunes a failed condition and every
  condition at or above it while continuing with the rest, stops as undetermined
  without a payload when the caller-supplied budget is exceeded (a non-finite or
  raising clock counts as exceeded), and returns a payload only after the
  calibration save gate (synthetic compositions require full verification;
  safe-side fallback takes priority over full verification). An ok mapping or
  child result carrying any present non-None error (including an empty string),
  an ok supervision result with a non-zero/missing return code, and an
  unrecovered child are failures; `failed` must be a real bool (non-bool fails),
  and an unrecovered process aborts the sweep with no payload. A POSIX pgid
  mismatch or unverifiable group on a normal-exit child returns status ok with
  group problems, `recovered=False` and `adopted=False`, so the sweep records a
  failure/prunes instead of adopting it. `max_batch` can only
  tighten (never loosen) `context.max_batch`; a fixed batch dimension is
  resolved against the context first. A `rejected` sweep result exposes an
  undetermined selection (not adopted) and no payload. Timeouts,
  grace/recovery bounds, poll interval, budget, step and ceiling values are
  validated arguments without fixed numeric defaults.
- Calibration material (test charts) (`tagger_engine.calibration_material`,
  re-exported at the package root): `MATERIAL_MANIFEST_SCHEMA_VERSION`,
  `CHART_ALGORITHM_VERSION`, `CALIBRATION_MATERIAL_PROVENANCES`,
  `CalibrationChartSpec`, `CalibrationMaterial`, `CalibrationMaterialFetch`,
  `material_source_for_provenance`, `default_chart_specs`,
  `render_calibration_chart`, `material_manifest_problems`,
  `verify_material_files`, `generate_calibration_charts`,
  `load_calibration_material`, `fetch_calibration_material`.
  `generate_calibration_charts` deterministically writes the test-chart set and
  a manifest with version, file list, SHA256, sizes, formats, resolutions and
  compression settings (no timestamps). `material_manifest_problems` and
  `verify_material_files` validate the manifest, SHA256, regular files, format
  and dimensions; for generated_test_charts verification also checks encoding
  markers directly from the bytes (JPEG frame header segment must be progressive
  SOF2 with 4:4:4 sampling; WebP first chunk FourCC must be VP8L for lossless
  and VP8 for lossy) even when `verify_image_headers=False`, and the manifest
  composition is pinned as documented below. `fetch_calibration_material` downloads from a Release asset
  manifest URL only when explicitly called, verifies every downloaded file,
  caches under the version directory and never refetches the same version;
  corruption, hash/size mismatch, offline or fetch failure returns status
  failed with no material so calibration is not saved and the caller uses the
  table automatic values. Retrieval/verification time is returned separately in
  elapsed_s (not part of the calibration budget). Material provenance maps
  generated_test_charts to synthetic and extracted_real to original, and
  `CalibrationMaterial.material_source` can be passed directly to
  `run_calibration_sweep` so saved results retain the material source category;
  real-image extraction itself is not implemented. See
  [Calibration material (test charts)](#calibration-material-test-charts) for
  the composition table, deterministic design and the measured decode-cost
  result (per-format median ratios JPEG 0.97x / PNG 0.91x / WebP 0.92x, all
  within 0.8x-1.25x; equivalent per format within
  the scope of the fixed 88-image real set, charts/real ratio, ms/Mpx and the
  measured environment described there).
### Not guaranteed

- Any name not listed above. In particular `tagger_engine.text_io` as a whole,
  every underscore-prefixed name, and any submodule import other than the layer
  B names listed for `tagger_engine.providers`,
  `tagger_engine.calibration`, `tagger_engine.calibration_sweep` and
  `tagger_engine.calibration_material` (other submodules are internal and may be
  renamed at any time).
- These names are not part of either layer and are **no longer in `__all__`**:
  `DEFAULT_CHARACTER_THRESHOLD`, `DEFAULT_TAG_OUTPUT_CAP`,
  `flatten_alpha_to_rgb`, `make_cpu_session_options`,
  `normalize_hidden_onnx_value`, `pixai_fallback_entry`,
  `resampling_filter`. 0.2.0 removed them from `__all__` (and stopped
  re-exporting them at the package root); import them from the submodule that
  defines them (`tagger_engine.core`, `tagger_engine.registry`) if needed.
  They stay unguaranteed there — the submodule itself may change. `__all__`
  now holds 98 names: the layer A and layer B surface only.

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
- `prompt_kind_for_device` is the Windows setup-prompt contract: `auto` with
  `has_nvidia=False` and missing or empty vendor ids returns `directml`
  (DirectML is Windows-only). Callers on non-Windows platforms must not offer a
  DirectML download. `enumerate_gpu_vendor_ids()` tries PowerShell CIM,
  `nvidia-smi`, `pnputil /enum-devices /connected /class Display`, and then the
  registry display-adapter and PCI fallbacks, stopping at the first path that
  yields vendor ids.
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
  `directml` extras all pin `1.23.0`, and the caller selects exactly one ONNX
  Runtime provider extra (`cpu`, `gpu`, or `directml`); the optional `captioner`
  extra can be combined with that chosen provider extra (`[cpu,captioner]`).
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
| florence2_base_ft (captioner; CPU only through `build_captioner`) | measured, 1 image: pass, CPU session load 1.36 s, generate 1.65 s first / 1.52 s warmed, caption generated (`CPUExecutionProvider`) | **not supported by the captioner API (CPU only)**; measured through ONNX Runtime CUDA EP: runs without fallback, 2.57 s first / 2.39 s warmed (≈1.6× slower than CPU), VRAM increase ≈1.1–1.7 GB (≈1.7 GB), caption text differs from CPU, ONNX Runtime emits many Memcpy warnings (per-graph node counts 455/90/148/135 across the 4 graphs) | **not verified** |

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
guaranteed surface) so that later slices compare like with like. The English
`README.md` is authoritative for this section too (README_ja.md is a condensed
Japanese summary). The bench module, CLI options, and output JSON schema are
**not part of the guaranteed public API** (neither Layer A nor Layer B) and may
change without notice; payloads carry a schema version and older schema payloads
are rejected and must be regenerated.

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

## Calibration material (test charts)

The calibration material is a curated test-chart set, not a collection of
meaningless noise images. It is generated deterministically by the repository
script `tools/generate_calibration_charts.py` using
`tagger_engine.calibration_material.generate_calibration_charts`. Release
publication, tagging and asset upload are separate operations and are not done
by this module.

### Composition table

The default set has **18 files, 9,903,831 bytes (9.44 MiB)** total. The 18
chart designs each appear exactly once, paired with one format, one resolution
and one compression setting; the set is not a few images duplicated across
conditions. Formats: 6 JPEG / 6 PNG / 6 WebP. Resolutions: 640x480 x4,
1024x768 x5, 1280x720 x4, 1600x1200 x5 (all above 448px-class model input).
Each format uses its two compression labels 3 times each (JPEG quality 74/78
progressive 4:4:4, PNG compress_level 8/9, WebP lossless and quality 98).

| # | Design (`variant`) | What it stresses | Format | Resolution | Compression |
|---:|---|---|---|---|---|
| 01 | siemens-star (9) | dense radial edges, aliasing at all orientations | JPEG | 1600x1200 | quality 78 progressive 4:4:4 |
| 02 | gradient-smooth (4) | smooth color ramps and hue bands (no fine detail) | JPEG | 1280x720 | quality 74 progressive 4:4:4 |
| 03 | compression-texture (14) | coarse RGB blocks, fine noise and hard diagonal bands | JPEG | 1600x1200 | quality 74 progressive 4:4:4 |
| 04 | calibration-board (17) | combined checker, wedge, star, grid and texture | JPEG | 1024x768 | quality 78 progressive 4:4:4 |
| 05 | sharp-edges (5) | hard tonal edges and concentric shapes | JPEG | 1024x768 | quality 74 progressive 4:4:4 |
| 06 | line-art (7) | thin black strokes on white (large flat areas, few colors) | JPEG | 640x480 | quality 78 progressive 4:4:4 |
| 07 | color-checker (0) | 6x4 color patches and a 21-step grayscale strip | PNG | 1024x768 | compress_level 8 |
| 08 | gray-wedge (1) | 21-step gray wedge, smooth gray ramp and patches | PNG | 640x480 | compress_level 9 |
| 09 | halftone-dots (10) | dot-coverage gradient and a solid color strip | PNG | 1600x1200 | compress_level 8 |
| 10 | text-lines (6) | dense short dark runs in rows (text-like layout) | PNG | 1280x720 | compress_level 9 |
| 11 | checkerboard (8) | six checker cell sizes from 2 to 64 pixels | PNG | 1280x720 | compress_level 8 |
| 12 | resolution-wedges (11) | 16 spatial-frequency bands from period 2 to 96 pixels | PNG | 640x480 | compress_level 9 |
| 13 | noise-fine (12) | full-frame grayscale noise with reference patches | WebP | 1600x1200 | lossless |
| 14 | noise-color (13) | full-frame RGB noise with a smooth band | WebP | 1280x720 | quality 98 |
| 15 | photo-texture (16) | soft color field with fine fabric-like texture and hard objects | WebP | 1024x768 | quality 98 |
| 16 | color-bars (3) | saturated color bars and neutral blocks (flat areas, few colors) | WebP | 640x480 | quality 98 |
| 17 | flat-shapes (2) | large flat circles, rectangles and a triangle (few colors) | WebP | 1024x768 | lossless |
| 18 | photo-like (15) | soft multi-scale color field with a glow (photo-like smoothness) | WebP | 1600x1200 | lossless |

Every design is drawn deterministically with fixed NumPy seeds and Pillow
primitives, then receives a design-specific fine grain amplitude
(`_CHART_DESIGN_GRAIN`, 0.10 to 0.24 for the 18 designs; checker/wedge/star
and resolution designs use the smaller values, noise/photo-like designs the
larger ones) and a shared calibration frame (dark border, corner ticks and red
and blue corner alignment bars). `render_calibration_chart(width, height,
variant=<design index>, grain=1.0)` draws design `variant` (0..17; unknown
indices raise ValueError); `grain` (0..1, ValueError out of range or
non-finite, TypeError for non-numbers) scales the full-frame fine grain only
and does not move or resize structural targets. The generator calls it with
`grain=1.0`, so the default material is rendered with each design's own
amplitude. Compression settings are explicit (`_SAVE_PARAMS`; JPEG progressive
+ 4:4:4, WebP VP8L lossless and VP8 lossy) and the generator keeps only the
most recent rendered image in memory (designs differ in content, so each
design is rendered once); a large custom spec (up to 8192x8192) needs several
GB for one render buffer. 18 images keep each sweep condition's material pass
short relative to the roughly two-minute calibration budget (the material is
fetched once per version and is not re-downloaded for every condition or run).

### Test chart design and determinism

The 18 designs cover meaningfully different decode workloads: flat
few-color regions (flat-shapes, color-bars, line-art, text-lines), smooth
gradients (gradient-smooth, photo-like), hard edges and high-frequency
patterns (sharp-edges, checkerboard, resolution-wedges, halftone-dots,
siemens-star), fine and color noise (noise-fine, noise-color), dense
compression textures (compression-texture, photo-texture) and a combined
calibration board (calibration-board). Each design gets one format,
resolution and compression setting (see the table above); names in filenames
are `chart-NN-<design>-<width>x<height>-<format>-<compression>.<ext>` and the
manifest records the exact per-file SHA256, byte size, format, width, height,
compression label and design index (`variant`), plus the aggregated
composition summary. The drawing uses only Pillow primitives and NumPy with
fixed seeds and no timestamps, fonts, EXIF or environment-dependent metadata.
`CHART_ALGORITHM_VERSION` is 3; the manifest version is caller supplied.
Running the generator twice with the same version and specs produces identical
image bytes and an identical manifest (in the measured environment Python
3.12.3, Pillow 13.0.0, NumPy 2.5.5, x86_64 Linux; different Pillow/libwebp
encoder versions can change encoded bytes, in which case the manifest
generated in that release environment is the source of truth).

### Decode cost measurement (format-wise equivalent within the measured scope)

Decode cost was measured with `tools/measure_calibration_chart_decode.py` on
the full 18-chart set and the same local real-image set of 88 images
(82 PNG, 4 WebP, 2 JPEG; 22,987,437 bytes / 21.92 MiB). The operation per file
is PIL open + load + RGB convert (matching the engine's decode/preprocess RGB
path), after warming up 3 files, taking the median of 5 repeats per file in one
process. The real set was passed with repeated `--real-dir` arguments; real
images are not bundled or fetched by this repository. Units below are
**milliseconds per megapixel** (ms/Mpx). The ratio direction is charts / real;
a value inside 0.8x-1.25x is treated as equivalent.

Measurement environment (also emitted by the tool's `environment` object as
`python`/`platform`/`machine`/`cpu`/`logical_cpus`/`pillow`/`numpy`): Python
3.12.3, Pillow 13.0.0, NumPy 2.5.5, Linux-6.18.40.1-microsoft-standard-WSL2
x86_64 (glibc 2.39), 13th Gen Intel Core i5-13600KF (20 logical CPUs).

Real-image resolution distribution: 1100x606 x70, 1100x688 x7, 520x420 x2, and
one each of 1002x1029, 1289x1077, 1342x1080, 1915x1080, 1930x1074, 915x1001,
924x1029, 977x1007, 977x1109. Chart resolution distribution: 640x480 x4,
1024x768 x5, 1280x720 x4, 1600x1200 x5.

Representative measurement run (charts 18 vs real 88):

| Metric | Test charts (18) | Real images (88) | Ratio (charts / real) |
|---|---:|---:|---:|
| Mean decode time per file | 14.09 ms | 9.28 ms | 1.52x |
| Median decode time per file | 9.94 ms | 8.40 ms | 1.18x |
| Mean decode ms per megapixel | 13.12 | 12.65 | 1.04x |
| Median decode ms per megapixel | 10.72 | 12.47 | 0.86x |
| Overall ms per megapixel (total time / total pixels) | 13.75 | 12.69 | 1.08x |

Per-format comparison (median ms/Mpx; the real set has only 2 JPEG and 4 WebP):

| Format | Charts (n) | Charts ms/Mpx | Real (n) | Real ms/Mpx | Ratio median ms/Mpx |
|---|---:|---:|---:|---:|---:|
| JPEG | 6 | 8.53 | 2 | 8.62 | 0.99x |
| PNG | 6 | 11.28 | 82 | 12.38 | 0.91x |
| WebP | 6 | 17.39 | 4 | 18.90 | 0.92x |

Across five repeated measurement runs, the per-run median ms/Mpx ratios were
JPEG 0.96x-1.03x (median 0.97x), PNG 0.89x-0.96x (median 0.91x), WebP
0.89x-0.99x (median 0.92x), and overall 0.85x-0.90x (median 0.87x); the
per-format mean-ms/Mpx ratios were JPEG 0.94x-1.01x, PNG 0.87x-0.93x and WebP
1.08x-1.11x. All per-format ratios (median and mean) and the aggregate ratios
were within the 0.8x-1.25x range in every run.

The test charts are therefore treated as decode-cost equivalent at the
per-format level, **within the scope of this measurement**: the same fixed
88-image real set (JPEG 2 / WebP 4 / PNG 82), ratio direction charts / real,
per-image decode time in **ms per megapixel** (PIL open + load + RGB convert),
measured in the environment above. Because the chart set was tuned against
this same real set, these ratios are not independent validation; re-measure
against another real corpus for a different workload. The per-file mean/median
time ratios (~1.5x / ~1.2x) are higher than the per-megapixel ratios because
the real set is dominated by 1100x606 images while the charts include larger
resolutions (the 1600x1200 charts are 1.92 MP), i.e. a resolution-mix
difference, not a per-pixel cost difference. The "overall" row is total time
divided by total pixels (not the median of per-file ratios); the five-run
overall figure is the median of per-run median ms/Mpx ratios, and the
five-run values are reported separately from the representative run.
**Intended workload**: the calibration sweep decodes the mixed-format chart set
as a workload, so the effective cost is the average over the format composition
(6 JPEG / 6 PNG / 6 WebP across 18 distinct designs), not a single isolated
format. A caller that feeds only one format should compare that format's ratio
and re-measure in its own environment. Decode time depends on hardware and
library versions; re-run `tools/measure_calibration_chart_decode.py` in the
target environment when changing the decoder stack.

### Retrieval, verification and cache

`fetch_calibration_material` takes a Release manifest URL, a version and a cache
directory, and an optional fetcher callable for explicit injection/testing. It
downloads the manifest and files only on an explicit call (the default urllib
fetcher is imported lazily); each file is checked for byte size, SHA256, regular
file, format and dimensions and is actually decoded (`image.load()`) so a
truncated or transcoded body with a matching hash/header is rejected. A failed download,
offline condition, bad hash or corrupt cached material returns status failed
with material None and elapsed_s (the retrieval time reported separately for UI
display, not included in the calibration budget); the caller must treat
calibration as undetermined, not save a result, and use the table automatic
values.

Trust boundary and limits: `manifest_url` must be `https` with no query or
fragment, and the default fetcher's opener also rejects redirects to any
non-https URL (https-to-https redirects such as GitHub Release asset redirects
are allowed). The opener is built for each request (it does not call
`urllib.request.install_opener()`, and there is no process-wide opener cache);
its https-only blocker also rejects `file:` and `data:` URLs before the standard
FileHandler/DataHandler can run (multi-layer defense);
proxy settings are read from the environment variables at request time
(`HTTP_PROXY`/`HTTPS_PROXY`/`NO_PROXY`, case-insensitive as in
`urllib.request.getproxies_environment()`), and OS-level system proxies
(Windows registry / macOS sysconf) and application-installed openers are not
used. Because the opener is rebuilt per request (manifest and every file),
changing proxy environment variables takes effect from the next request (for
example the next file in the same fetch), not only the next fetch call.
`Proxy-authorization` credentials are stripped on NO_PROXY bypass and on every
redirect request so proxy credentials never reach an origin server.
Chart file names are safe ASCII names from the
manifest joined to the manifest's base URL; manifest files may declare at most
64 entries, 64 MiB per file and 256 MiB in total (`MAX_MATERIAL_FILES`,
`MAX_MATERIAL_FILE_BYTES`, `MAX_MATERIAL_TOTAL_BYTES`). Declared overruns fail
before any file download; the default fetcher also aborts while reading when a
response exceeds the manifest/file size limit, using a per-request timeout of
30 s (`DEFAULT_MATERIAL_FETCH_TIMEOUT_S` when `timeout_s` is omitted) and an
overall fetch deadline of 300 s (`DEFAULT_MATERIAL_MAX_FETCH_S` when
`max_fetch_s` is omitted). The overall deadline applies to **redirects, headers and body, including
chunk-size and trailer lines**: the default opener wraps the connection socket
so every read (header line, chunk-size line, trailer line, body chunk)
recomputes the remaining time and sets the socket timeout to the smaller of the
per-request timeout and the remaining time, reads with `read1` when available,
and aborts with a deadline failure once the deadline has passed even for a slow
drip response. Sending request bytes also recomputes the remaining time before
each send. The connect stage is **not bounded** by the overall deadline. DNS resolution
(`getaddrinfo`) has no timeout at all and can block indefinitely in the OS
resolver. TCP connect per resolved address, proxy CONNECT and TLS handshake
set the socket timeout to the remaining time before each address connect and
before the handshake, but that is an inactivity timeout only: a slow-drip
peer can reset it and block indefinitely, and the wall-clock deadline is not
re-enforced inside those blocking OS/TLS calls. The deadline is checked again
as soon as connect/handshake returns, so a past-deadline success is never
returned, but the calling thread can block past `max_fetch_s`. Redirect response
bodies are not read (the response file object is closed without reading); the
only bytes retained are those already received in the same recv as the headers
(at most 64 KiB), so a huge or slow redirect body is bounded and cannot exceed
the deadline, while https-to-https redirects keep working. Location headers are
normalized (spaces to `%20`, percent-encoding including non-ASCII values) and
the `uri` fallback header is accepted; a redirect without a Location/uri header
closes the response without reading and returns the normal HTTP error. A custom `fetcher` is not passed a
timeout and must manage its own deadlines; the limit and deadline checks still
apply after it returns. The manifest itself is not signed; integrity relies on
the HTTPS Release asset delivery plus SHA256 verification. Verification decodes
each image body with `image.load()`, so a large image such as 8192x8192
temporarily needs about 201 MB of RGB pixels plus working memory (about 268 MB
for RGBA or CMYK; files are decoded one at a time). Peak memory during a fetch
also includes the compressed bytes retained in memory (manifest up to 1 MiB,
each file up to 64 MiB, total declared up to 256 MiB). The cache is keyed by version
and a valid cached version is never re-downloaded; a changed version fetches a
new cache directory. Cache corruption fails permanently for that version until
the cache directory `cache_dir/<version>/` is removed and the fetch is retried.
Concurrent fetches that race on the final cache rename re-validate and return
the existing valid cache. Version and result files follow the same safety rules
as the rest of the calibration API (safe version names, no path traversal,
safe manifest names, manifest size checked before reading, no symlinked result
files for cache validation).

For `generated_test_charts`, the manifest composition is fixed: by default it
must match the 18-file default chart specs (names, formats, dimensions,
compression and design index), and callers that generate custom specs must pass
`expected_specs` to `load_calibration_material` / `fetch_calibration_material`
to pin their composition; a mismatch fails. `extracted_real` is not pinned by
default but can be pinned by passing `expected_specs` explicitly. `chart_algorithm_version` is a required manifest
schema field for both provenances and must equal 3 (`CHART_ALGORITHM_VERSION`);
for
`extracted_real` it identifies the metadata/verification contract rather than
the image generator. The CLI default material version is `a<chart algorithm
version>` (currently `a3`), so regenerating with a new algorithm version does
not reuse an old cache directory; a caller reusing a fixed version across
algorithm changes must bump the material version (or delete the cached
version directory) or fetching will fail on the mismatched manifest.
`extracted_real` has no generator algorithm, so its version bump follows the
metadata/verification contract, not the chart algorithm version. The generator writes into the target directory without
deleting existing files (`generate_calibration_charts` is an explicit offline
authoring tool; the manifest is replaced atomically and generated output is
re-verified before returning). The image files themselves are written in place
one by one, so the set is not atomic across a crash during regeneration: old
and new images can be mixed until a full rerun (to swap a whole set atomically,
generate into a new directory first). Generating at 8192x8192 needs several GB
for the working arrays (the default specs max out at 1600x1200), so it is for
large-memory environments.

### Known limitations

- **12 GiB VRAM and sweep ceilings**: on a 12,282 MiB RTX 4070, `haruka_tagger_large`
  batch16 reaches a steady ~11.85 GiB (8.5 GiB on the first pass, +4 GiB on the
  second pass as the ORT CUDA arena grows), and batch32 spills into WDDM shared
  memory on 5 of 9 dynamic-batch models (VRAM 11,558–11,875 MiB; throughput
  collapses to 0.36–0.44 img/s versus 13.7–19.2 img/s at batch8/16). With 12 GiB
  VRAM, keep the calibration sweep ceiling at **batch ≤8**, measure each
  condition in its own child process for at least two passes, and prune a failed
  condition plus all conditions above it when the VRAM peak exceeds 0.95× device
  memory or throughput drops below 0.5× the reference. Process-internal
  `nvidia-smi` polling can be starved while a CUDA kernel holds the context, so
  external monitoring or the throughput check is required.
- **Additional abnormal inputs**: all twelve models (including
  `oppaioracle_x1_1`) handled EXIF-rotated JPEG, 16-bit PNG, animated WebP and
  animated GIF (first frame) without errors or hangs. JPEG XL remains
  unverified (Pillow 13.0.0 has no JXL codec).
- **Direct model-file check-time race**: the captioner tokenizer is opened via
  a non-blocking fd with `fstat` regular-file verification and `from_buffer`,
  but ONNX Runtime session creation still takes a path string, so replacing a
  previously checked model path with a FIFO/symlink between check and session
  creation cannot be fully excluded. Loading serialized model bytes from the fd
  would roughly double peak memory for multi-hundred-MB models and break
  external-data ONNX layouts, so the path-based session is kept.
- **CPU support**: `oppaioracle_v1_1` cannot build a CPU ONNX Runtime 1.23
  session (`MemcpyToHost` is not implemented); CUDA only, as noted in the
  model × provider table above.

## License

MIT. See [LICENSE](LICENSE). This project was extracted from ImageTaggerGUI;
see [MIGRATION.md](MIGRATION.md) for provenance. The MIT license applies to
this engine's source code only. Model weights, tag CSVs, and other model assets
are not bundled; verifying and complying with their licenses/terms is the
consumer's responsibility.
