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

built = tagger_engine.build_tagger("wd-eva02-large-tagger-v3", Path("models"))
if built.kind != "ok":
    raise SystemExit(built.unsupported_reason or built.kind)

hooks = tagger_engine.PipelineHooks(
    should_stop=lambda: False,
    on_progress=None,
)
result = tagger_engine.run_tagging(
    built.tagger,
    [Path("sample.png")],
    thresholds={},
    max_tags={},
    workers_setting=2,
    hooks=hooks,
    stats={},
)
print(result.written, result.total)
```

`build_tagger` returns a `BuildResult` whose `kind` is one of `ok`, `missing`,
`unknown_model` or `captioner`; it never raises for "the model is simply not
installed".

The public surface is listed in `tagger_engine/__init__.py`'s docstring.
Everything else is internal and may change without notice.

### DirectML adapter selection

On the DirectML route `resolve_providers()` returns a candidate chain instead of
a flat name list — `("DmlExecutionProvider", {"performance_preference":
"high_performance"})`, then `("DmlExecutionProvider", {"device_id": 0})`, then
`CPUExecutionProvider` — and `make_session()` retries the next candidate when a
session raises **or** when the effective provider comes back as something other
than `DmlExecutionProvider` (an invalid adapter option makes ONNX Runtime run
silently on the CPU).

DirectML attempts always force `enable_mem_pattern = False` and
`execution_mode = ORT_SEQUENTIAL`. A `SessionOptions` object owned by the caller
is only changed for those two fields while the candidates are tried and is
restored before returning, and the final CPU fallback is created with the
caller's original options. `last_runtime_fallback_reason()` holds a single,
most-recent reason: candidate failures overwrite each other, a successful
DirectML session clears them, and a route-level `auto` fallback reason (for
example `auto fell back from cuda to directml`) is kept. CUDA and CPU routes are
unchanged, and no adapter name is guaranteed or reported. See
[tagger_engine/README.md](tagger_engine/README.md#gpu--directml-routing).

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
