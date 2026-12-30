# Engine bench

`python -m tagger_engine.bench` measures the engine through the public API
(`build_tagger` + `collect_tag_results`, or `iter_tag_results` for streaming)
and writes a JSON payload. Measurement definitions live in
`tagger_engine/measure.py`. The bench module, CLI options and output JSON
schema are **not part of the guaranteed public API** (neither Layer A nor
Layer B) and may change without notice; payloads carry a schema version, and
older schema payloads are rejected and must be regenerated.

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

`run --stream` measures the same condition through `iter_tag_results` and
records `first_item_s`, `stream_yielded` and `stream_dropped` per iteration.
The mode is stored in `condition.mode` (`batch` / `stream`); a payload recorded
in one mode is never resumed into the other, and the two modes are not compared
against each other.

Measurement definitions:

- **Agreement**: a file agrees only when its tag **set** (order-insensitive),
  status and rounded scores are all identical. Zero comparable files are
  *unmeasured*, not 1.0.
- **Exclusive stage time**: `coordinator_<state>_s` covers eligibility,
  inference, postprocess, write, wait, ask, other and teardown;
  `coordinator_total_s` covers the whole call. `head_blocked_s` and
  `budget_wait_s` are subsets of wait time and are not added to the total.
- **Measurement interval**: from the first item submission to the last result
  being fixed; its `measurement.wall_s` is the denominator for stage ratios.
  Session creation, warm-up and startup are recorded separately and stay
  outside the interval. Whole-run accounting is published separately in
  `full_accounting`.
- **Pixel budget**: `OnnxTagger.probe_one` → `OnnxTagger.prepare_probed`
  separates header probing from decode; the coordinator acquires a FIFO byte
  budget before decode and releases it on completion (including errors, stop
  and cancel). Configured via `tagger.pixel_budget_bytes` or
  `TAGGER_ENGINE_PIXEL_BUDGET_MB` (default 1 GiB). Pillow's
  `Image.MAX_IMAGE_PIXELS` applies before the budget.
- **Provenance and memory**: payloads record the commit, working-tree state
  and install mode; peak memory uses `VmHWM` where available.
