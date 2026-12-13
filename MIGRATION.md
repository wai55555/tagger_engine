# Migration record (R0)

This repository was created by extracting a subset of
[ImageTaggerGUI](https://github.com/wai55555/ImageTaggerGUI) history, so that
the tagger engine can be consumed (and versioned) as a standalone package.

## Source

| Item | Value |
|---|---|
| Source repository | `wai55555/ImageTaggerGUI` |
| Source branch | `dev` |
| Source head at extraction | `0002d58c4aecf4879c05add807ad782def5c6546` |
| Extraction date | 2026-12-13 |
| Extraction tool | `git filter-repo` on a duplicate clone (the source clone was left untouched) |
| Extracted paths | `tagger_engine/`, `tests/test_tagger_engine_boundary.py`, `tests/test_runtime_routing.py` |
| Commits preserved | 20 |
| Files carried over | 10 |

## Pre-publication provenance check

Executed in the source clone (all refs, before extraction):

```
git log --all --name-only --format= -- tagger_engine/ tests/test_tagger_engine_boundary.py tests/test_runtime_routing.py
```

Result — the only paths ever touched under the extracted set, 10 files total:

- `tagger_engine/`: `README.md`, `__init__.py`, `core.py`, `pipeline.py`,
  `providers.py`, `pyproject.toml`, `registry.py`, `text_io.py`
- `tests/`: `test_runtime_routing.py`, `test_tagger_engine_boundary.py`

Findings:

- No model assets (no `model_config.json`, no tag CSV, no translation data) are
  present in the extracted history.
- No third-party code, vendored binaries, wheels, DLLs, archives, or fixtures
  are present.
- No files outside the three allowed paths are present.
- Commit messages for the 20 extracted commits were reviewed: all are
  conventional `feat:` / `fix:` / `test:` messages about engine extraction,
  provider routing, pipeline contracts and boundary tests. No credentials,
  secrets, private URLs, customer data or other non-publishable content.

**Verdict: clean — nothing unexpected, safe to publish.**

## Layout changes against the source head

| Change | Reason |
|---|---|
| `tagger_engine/pyproject.toml` → `pyproject.toml` (`git mv`, rename tracked) | The package is now the repository root, not a subdirectory of ImageTaggerGUI. |
| `project.name`: `tagger-engine` → `tagger_engine` | Requested distribution name. Import name stays `tagger_engine`. |
| `[tool.setuptools] package-dir` removed, `packages = ["tagger_engine"]` kept | With `package-dir = {"tagger_engine" = "."}` the package directory was the subdirectory itself; at the repository root the default layout applies. |
| `version`, `requires-python`, extras (`cpu` / `gpu` / `directml`) and their `==1.23.0` ONNX Runtime pins | Unchanged from the source head. |

## Test changes against the source head

`tests/test_tagger_engine_boundary.py`:

- Removed the three shim tests, which only make sense next to
  `src/tagging_core.py` inside ImageTaggerGUI:
  `test_tagging_core_shim_patch_reaches_engine`, `test_shim_patch_reverse_direction`,
  `test_shim_internal_log_and_image_follow_engine_patch`.
- Removed the bench `--help` / source-launch checks from
  `test_source_launch_forms_resolve_engine` (and therefore the whole test), which
  drove `tools/bench_onnx_pipeline.py` and `src/image_tagger_gui.py` — neither is
  part of this repository.
- Removed the two `sys.path` insertions pointing at `src/` and the repository
  root; the root is now provided by `tests/conftest.py`.

`tests/test_runtime_routing.py`:

- Removed the `sys.path` insertion pointing at `src/`.

New files that have no source-head counterpart: `tests/conftest.py` (adds the
repository root to `sys.path` so the package imports without installation) and
`pytest.ini` (`testpaths = tests`).

## Lint / type gates

- `ruff.toml` copied verbatim from the source head.
- `pyrightconfig.json` copied from the source head with `include` changed to
  `["tagger_engine", "tests"]`.
- `tools/ci_gate.py` copied verbatim: it already lints/type-checks the whole
  repository (ruff runs against `.`, pyright against `include`), which matches
  this repository's scope.
- `tools/ci_baselines.json` re-measured for this repository: `ruff: 29`,
  `pyright: 43` (the source repository's values, 430 / 90, covered the GUI code
  and must not be inherited).

## Open item

`tests/test_runtime_routing.py` also contains 15 tests that import the
application-side `gpu_runtime` module (`src/gpu_runtime.py`) or load
`tools/gen_gpu_components.py`. Neither path is part of the extracted set, so
those tests cannot run here. See the migration report for the decision taken.
