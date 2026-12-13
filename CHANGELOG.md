# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-13

Initial release: the tagger engine extracted from
[ImageTaggerGUI](https://github.com/wai55555/ImageTaggerGUI) as a standalone,
Qt-free package.

### Added

- `build_tagger` / `run_tagging` public entry points with `PipelineHooks`
  (progress, stop, per-item status, accounting) and no import-time side effects.
- ONNX Runtime provider resolution (`classify_provider`, `resolve_providers`,
  `make_session`, `preload_gpu_dlls`) with CUDA / DirectML / CPU routing by
  detected GPU vendor, including CPU fallback on session failure.
- `prepare_runtime` / `prepare_failure_reason` bootstrap so the DirectML core
  swap happens before ONNX Runtime is imported.
- Model registry (`discover_models`, `get_model_entry`, `ModelEntry`) and
  label/tag helpers (`discover_labels_csv`, `load_selected_tags`,
  `filter_tags_by_solo_rule`, `seed_thresholds_limits`).
- Batched inference pipeline with preprocessing pool, serial fallback, atomic
  write accounting, and per-item `ItemStatus` / failure reasons.
- Version/effective-value introspection: `__version__`, `engine_version()`,
  `ort_version()`, `preprocess_version()`, `effective_provider`,
  `input_batch_dim`, `unsupported_reason`.
- Selectable provider extras: `cpu` (`onnxruntime==1.23.0`), `gpu`
  (`onnxruntime-gpu==1.23.0`), `directml` (`onnxruntime-directml==1.23.0`).

### Notes

- No model assets (ONNX weights, label CSVs, translation data) are shipped.
  Consumers provide a model directory and label CSV.
- History was extracted from ImageTaggerGUI; see [MIGRATION.md](MIGRATION.md)
  for provenance and the exact source commit.

[0.1.0]: https://github.com/wai55555/tagger_engine/releases/tag/v0.1.0
