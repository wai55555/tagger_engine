# tagger_engine

ONNX tagger engine extracted from
[ImageTaggerGUI](https://github.com/wai55555/ImageTaggerGUI): model registry,
inference-config validation, preprocessing, batched inference pipeline, ONNX
Runtime provider resolution, and tag postprocessing.

- Qt-free: importing the engine never imports PySide6.
- No import-time side effects: no file writes, no config reads, no probes.
- No model assets are shipped (weights, tag CSVs and translation data are
  supplied by the consumer).

## Install

```bash
pip install "tagger_engine[cpu]"       # onnxruntime
pip install "tagger_engine[gpu]"       # onnxruntime-gpu
pip install "tagger_engine[directml]"  # onnxruntime-directml (Windows only)
```

All three extras pin ONNX Runtime to `1.23.0`. `requires-python = ">=3.10"`.

For a pinned, unreleased state:

```bash
pip install "git+https://github.com/wai55555/tagger_engine.git@v0.1.0"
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
    exists_fn=lambda image_path: output_path_for(image_path).exists(),
    write_fn=write_tags,
)
result = tagger_engine.run_tagging(
    built.tagger,
    [Path("sample.png")],
    thresholds={},
    max_tags={},
    workers_setting=2,
    hooks=hooks,
    stop_checker=lambda: False,
    stats={},
)
print(result.written, result.total)
```

`build_tagger` returns a `BuildResult` (`tagger`, `entry`, `reason`,
`model_path`, `kind`) whose `kind` is `ok` / `missing` / `unknown_model` /
`unsupported` / `error`. It never raises for "the model is simply not
installed"; failures are reported through `kind` and `reason`. With
`unsupported` the tagger is not `None` but must not be used for inference.
`PipelineHooks` requires `output_path_for`, `relative_path_for`, `exists_fn`
and `write_fn`; the rest have defaults.

The guaranteed surface, the compatibility policy and the behaviour contracts
are declared in [Public API contract](#public-api-contract). Anything not listed
there is internal and may change without notice.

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
  "the model is simply not there". With `unsupported` the tagger is not `None`
  but must not be used for inference.
- Batch: `collect_tag_results`, `TaggingResults`, `run_tagging`,
  `PipelineHooks`, `PipelineResult`, `EngineItemContext`, `ItemStatus`.
  Results keep input order and correspondence; a failed, corrupt or cancelled
  item is `None` at its own position (`collect_tag_results`) and one failed item
  never aborts the run.
- Single image and raw scores (methods on `OnnxTagger`): `prepare_one`,
  `infer_prepared`, `infer_prepared_scores`, `tag_image_file`. Public tagger
  attributes: `effective_provider`, `session_providers`, `input_batch_dim`,
  `unsupported_reason`, `model_id`, `tags`, `inference_config`. Touching the
  `session` attribute directly is not guaranteed.
- Types: `TagResult`, `TagPrediction`, `TagMeta`, `TagCategory`,
  `PreparedItem`, `InferenceConfig`, `ModelEntry`, `OnnxTagger`.
- Registry and settings: `discover_models`, `get_model_entry`,
  `primary_onnx_file_name`, `build_inference_config`, `load_selected_tags`,
  `discover_labels_csv`, `filter_tags_by_solo_rule`.
- Thresholds and automatic values: `seed_thresholds_limits`,
  `thresholds_limits_for_tagger`, `model_default_threshold`,
  `model_default_limit`, `resolve_batch_workers`, `auto_batch_value`,
  `auto_workers_value`.
- Version and effective values: `__version__`, `engine_version()`,
  `ort_version()`, `preprocess_version()`, `PREPROCESS_VERSION`,
  `tagger_identity()`.
- Logging injection: `set_log_fn`.

### Layer B — distribution integration API

Guaranteed, but a minor release may change it; every such change needs a
CHANGELOG entry.

- `prepare_runtime`, `prepare_failure_reason`, `preload_gpu_dlls`,
  `set_default_base_dir`. Base directories are injected by the caller as paths.
- `make_session`, `resolve_providers`, `classify_provider`,
  `GPU_PROVIDER_NAMES`, `last_runtime_fallback_reason`. The return type of
  `resolve_providers` is `list[str | tuple[str, dict]]`.
- From `tagger_engine.providers`: `gpu_runtime_dir`, `gpu_runtime_ready`,
  `gpu_runtime_partial`, `route_from_vendor_ids`, `resolve_runtime_route`,
  `prompt_kind_for_device`, `enumerate_gpu_vendor_ids`, `has_nvidia_gpu`.

### Not guaranteed

- Any name not listed above: `tagger_engine.text_io` as a whole, direct
  submodule access, and every underscore-prefixed name.
- Names that are still in `__all__` but are not part of layer A or layer B are
  **not guaranteed but importable**: `DEFAULT_CHARACTER_THRESHOLD`,
  `DEFAULT_TAG_OUTPUT_CAP`, `flatten_alpha_to_rgb`, `make_cpu_session_options`,
  `normalize_hidden_onnx_value`, `pixai_fallback_entry`, `resampling_filter`.
  They are kept in `__all__` (54 names in total) so that their removal can ride
  on the next breaking change (0.2.0) instead of happening silently.

### Behaviour contract

- Importing the package has no side effects: no file writes, no config reads,
  no device probes. The engine is Qt-free and never imports PySide6. No model
  assets (weights, tag CSVs, translation data) are bundled; every path is
  injected by the caller. The engine never reads the application's settings
  files.
- An ordinary exception raised by a hook (or by `write_fn`) becomes that single
  item's error. `MemoryError` and other `BaseException`s propagate into the
  fatal path.
- Hooks and progress callbacks are invoked serially from the coordinator
  thread. Preprocessing workers are owned by the engine and are always shut
  down on exit.
- Progress is reported after an item is finally disposed of, throttled by a
  budget. On stop, items that were already inferred are still finalized and
  written out, so completed results are not lost; the remaining items are
  reported as `cancelled` with reason `stopped`.
- Concurrent calls on the same tagger instance are not guaranteed; the caller
  serializes them.
- Multiprocess: instances are constructed inside the process that uses them.
  Pickling a tagger or a session is not guaranteed. Runtime preparation (DLL
  mirroring, manifest repair, core swapping) must be done once in the parent
  process before starting children; building and inferring concurrently from an
  already-prepared state is fine, but running the preparation itself
  concurrently is not guaranteed. Automatic values are per-process; dividing
  them by the number of processes is the caller's job.

### Providers

- Detection, selection and fallback live in the engine. `device` is `auto` /
  `cpu` / `cuda` / `directml`. `auto` tries the detected route (NVIDIA vendor
  id -> CUDA, anything else including enumeration failure -> DirectML), then the
  other GPU route, then CPU. An explicit request tries that provider and, when
  it is unusable, records a reason and falls back to CPU; construction never
  fails because of it.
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

  A candidate fails when creating the session raises, or when
  `session.get_providers()[0]` after creation is not `DmlExecutionProvider`
  (an invalid provider option does not raise: ONNX Runtime silently runs on the
  CPU, so the effective provider must be checked). On every DirectML attempt the
  engine forces `enable_mem_pattern=False` and `execution_mode=ORT_SEQUENTIAL`
  in the session options. The effective adapter name is not guaranteed, and
  `tagger_identity`'s `providers` entry lists provider **names only**.
  Preferring the high-performance adapter is best effort: whether a discrete GPU
  is actually chosen on a machine with both an iGPU and a dGPU has not been
  verified.

### Versioning and compatibility policy

- First release `0.1.0`, tag `v0.1.0`. Consumers pin the tag plus the commit
  SHA.
- While the major version is 0: breaking changes bump the minor version;
  backward-compatible additions and fixes bump the patch version. From `1.0.0`
  ordinary semantic versioning applies.
- Breaking changes: removing or renaming a layer A name; changing the meaning
  or default of an argument; changing a return value or the `kind` / status
  vocabulary; weakening the error, threading or cancellation contracts;
  incompatibly changing the model layout or the manifest format; raising the
  Python floor (currently `>=3.10`); changing the pinned ONNX Runtime version.
- Changing the semantics of preprocessing means bumping `PREPROCESS_VERSION`
  and saying so in the CHANGELOG.
- The CHANGELOG separates Added / Changed / Breaking / Fixed per release, and
  every breaking entry states how to migrate.

## Development

```bash
pip install -e ".[cpu]" ruff pyright pytest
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

## License

MIT. See [LICENSE](LICENSE). This project was extracted from ImageTaggerGUI;
see [MIGRATION.md](MIGRATION.md) for provenance.
