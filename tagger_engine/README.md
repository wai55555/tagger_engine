# tagger-engine

ONNX tagger engine extracted from ImageTaggerGUI: model registry, inference
config validation, preprocessing, batched inference pipeline, provider
resolution, and tag postprocessing. Qt-free; no import-time side effects
(no file writes, no config reads, no probes at import).

## Installing (Git dependency, pinned by tag/commit)

The engine ships no model assets and is not currently published on PyPI.
Consumers depend on this standalone repository with an exact release tag or
commit pin and select the ONNX Runtime flavour via extras:

```bash
pip install "tagger_engine[cpu] @ git+https://github.com/wai55555/tagger_engine.git@v0.4.0"
pip install "tagger_engine[gpu] @ git+https://github.com/wai55555/tagger_engine.git@v0.4.0"
pip install "tagger_engine[directml] @ git+https://github.com/wai55555/tagger_engine.git@v0.4.0"
pip install "tagger_engine[cpu,captioner] @ git+https://github.com/wai55555/tagger_engine.git@v0.4.0"
```

Extras: `cpu` (onnxruntime), `gpu` (onnxruntime-gpu), `directml`
(onnxruntime-directml; Windows only), all pinned to the same ORT version
(1.23.0); choose exactly one ONNX Runtime provider extra. The optional
`captioner` extra (`tokenizers==0.23.1`) for `build_captioner` /
`Florence2Captioner` can be combined with the chosen provider extra
(`[cpu,captioner]`). `requires-python = ">=3.10"` with no
declared upper bound; CI verifies Python 3.10 on Ubuntu/Windows and resolves
the extras there (DirectML on Windows only). The `gpu` extra requires a
compatible `onnxruntime-gpu==1.23.0` wheel for the target platform/Python.

## Model layout (injected by the caller)

The engine never reads an application config file. Base paths are injected:

```
<models_root>/<model_id>/
    model.onnx            (or the file named in model_config.json network.files)
    model_config.json     (model_id, model_type, inference, tags_csv, network.files;
                           ui is consumer-side seed metadata, not read by this engine)
    selected_tags.csv     (or the tags_csv.file_name from the manifest)
```

- `build_tagger(model_id, models_root, resource_root=...)` discovers entries
  under `models_root` (user-writable, downloaded models land here) and an
  optional bundled `resource_root` (config-only copies).
- PixAI Tagger v0.9 has no `model_config.json` on disk; its synthesized
  pseudo-entry config lives in `tagger_engine/registry.py`. Its files are
  expected at `<models_root>/pixai-tagger-v0.9/`; pass
  `fallback_model_path` to point at a legacy download location instead.
- Tag CSVs / translation data are read from the model directory (or the
  manifest's `tags_csv.file_name`); nothing else is bundled.

## Public API (summary)

```python
import tagger_engine

built = tagger_engine.build_tagger(
    "pixai-tagger-v1.0", models_root, device="auto", onnx_threads=0,
    resource_root=bundled_models_root, base_dir=app_base_dir,
)
if built.tagger is None:
    raise RuntimeError(built.reason)  # kind: missing / unknown_model / error
if built.kind == "unsupported":
    ...  # tagger exists but must not be used for inference

results = tagger_engine.collect_tag_results(
    built.tagger, image_paths,
    thresholds=thresholds, max_tags=max_tags,
    batch_setting=0, workers_setting=0, onnx_threads_setting=0,
    progress_cb=lambda done, total: ..., stop_checker=is_stopped,
)
# results.results[i]: TagResult | None, results.statuses[i]: ItemStatus
print(tagger_engine.tagger_identity(built.tagger))
```

- Hooks (`PipelineHooks`) are called on the coordinator thread. `write_fn`
  must return `("written" | "unchanged" | "error", change)` and may call the
  `account(change)` callback at most once per item, immediately after a
  successful write. Unknown kinds and ordinary exceptions from `write_fn`
  are accounted as that item's error; `MemoryError` and `BaseException`
  propagate into the fatal path.
- Progress callbacks are throttled (same budget as the app) and run on the
  coordinator thread after each item is finalized.
- `tagger_engine.__version__`, `ort_version()`, `preprocess_version()`, and
  per-tagger `tagger_identity()` (model id, tags fingerprint, effective
  provider, fixed batch dim, unsupported reason) provide separation-key
  material; defining equivalence classes is the caller's job.

## GPU / DirectML routing

- `onnx_device` values: `auto` / `cpu` / `cuda` / `directml`. `auto` first
  tries the detected route (NVIDIA vendor id -> CUDA, everything else
  including enumeration failure -> DirectML), then the other GPU route,
  then CPU. Explicit `cuda` / `directml` requests try that provider and
  fall back to CPU with a logged reason when unavailable.
- `resolve_providers()` returns `list[str | tuple[str, dict]]`: provider names
  for the CUDA and CPU routes, and a **candidate chain** for the DirectML
  route. The chain is, in order:

  1. `("DmlExecutionProvider", {"performance_preference": "high_performance"})`
  2. `("DmlExecutionProvider", {"device_id": 0})`
  3. `"CPUExecutionProvider"`

  Only the DirectML route is affected; CUDA and CPU return exactly the same
  lists as before.
- `make_session()` walks the DirectML chain one candidate at a time and treats
  a candidate as **failed** when creating the session raises **any** exception,
  or when `session.get_providers()[0]` is not `DmlExecutionProvider`. The second
  check is mandatory: an invalid provider option does not raise in ONNX Runtime,
  it silently runs on the CPU, so only the effective provider proves the adapter
  option was honoured. The next candidate is then tried; if the final CPU
  candidate itself fails, that exception propagates.
- `last_runtime_fallback_reason()` is a single slot, not a log. A candidate
  failure is stored there and overwritten by the next one; the reason recorded
  when the CPU fallback becomes final keeps the last candidate failure's detail.
  A successful DirectML session clears the candidate failures, but keeps a
  route-level reason (`resolve_providers()`' `auto` fallback such as
  `auto fell back from cuda to directml`), so the reason for taking an unusual
  route is not lost.
- Every DirectML attempt gets `enable_mem_pattern = False` and
  `execution_mode = ORT_SEQUENTIAL` (DirectML cannot use memory patterns or
  parallel execution). A `sess_options` object supplied by the caller is used
  as-is for the attempts with only those two fields changed, and the caller's
  values are restored before returning, so the object the caller owns is never
  left modified; other fields such as `intra_op_num_threads` are untouched
  throughout. When `sess_options` is `None` a new `SessionOptions` is created
  for the attempts. The final CPU fallback session is created with the
  caller's original options.
- To annotate the return value of `resolve_providers()`, use
  `list[str | tuple[str, dict]]` (or the `tagger_engine.providers.ProviderSpec`
  alias for the element type; the alias is a convenience and is not itself part
  of the guaranteed surface). Read a name with
  `entry[0] if isinstance(entry, tuple) else entry`.
- The engine does **not** guarantee which physical adapter is used, nor that an
  adapter name is reported anywhere: the candidate options are hints, and
  `tagger_identity()`'s `providers` entry lists provider **names only** (no
  provider option dicts, no adapter id). Callers must not derive a device
  identity from it.
- The app entry calls `tagger_engine.providers.preload_gpu_dlls()` before
  creating inference sessions so downloaded provider DLLs can be mirrored into
  `capi/`. The engine imports onnxruntime lazily: importing `tagger_engine`
  does not import onnxruntime, and the first build/preparation step performs
  the runtime preparation before importing it. A source launcher must still
  call `preload_gpu_dlls()`/`prepare_runtime()` before the first build or
  session; a runtime swap requested after onnxruntime has already been
  imported is unsupported and reported as a failure.
- The `gpu` extra alone is not enough for CUDA: the CUDA provider DLL and
  NVIDIA runtime libraries must also be present (pip `nvidia-*-cu12`
  wheels in a source environment, or the downloadable `gpu_runtime/`
  components in the frozen app). Without a valid `gpu_runtime/`
  manifest, `auto` falls back to CPU.

## License

MIT. The MIT license applies to this engine's source code only. Model weights,
tag CSVs, and other model assets are not bundled; verifying and complying with
their licenses/terms is the consumer's responsibility.
