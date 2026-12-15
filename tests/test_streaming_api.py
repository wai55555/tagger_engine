"""ストリーミング入口（iter_tag_results）の意味論を固定する。

固定するもの: 完了順（head-of-line 解消）、各 index のちょうど 1 回の yield、
停止・close・break・消費側例外の各経路の処分、背圧、件単位エラーの非停止、
raw_scores の同一推論と形状、stats の部分集計、重複検出ユーティリティ。
"""
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from tagger_engine import (
    PreparedItem,
    StreamItem,
    TagCategory,
    TagPrediction,
    TagResult,
    duplicate_output_indices,
    iter_tag_results,
)
from tagger_engine.core import Image as _PILImage
from tagger_engine.core import np


def _new_image(size, color):
    """小さな RGB 画像を作る（PIL の Image モジュールは core から借りる）。"""
    assert _PILImage is not None
    return _PILImage.new("RGB", size, color)


def _raises(exc_type, match, func, *args, **kwargs):
    """``pytest.raises`` 相当の最小ヘルパー（このファイルは pytest を import しない）。"""
    try:
        func(*args, **kwargs)
    except exc_type as error:
        if match is not None:
            assert match in str(error), f"{match!r} not in {error!r}"
        return error
    raise AssertionError(f"{exc_type.__name__} was not raised")


class _StreamTagger:
    """パイプライン経路のインターフェースだけを持つフェイク（遅延を注入できる）。"""

    def __init__(self, *, delays=None, fail_load=(), fail_infer=(), fixed_dim=None,
                 scores=None, unsupported_reason=None, prepare_error=None,
                 infer_calls_per_batch=None):
        self.session = object()
        self.inference_config = SimpleNamespace(input_size=8, extra_inputs=())
        self.tags = [SimpleNamespace(name="t0", category=TagCategory.GENERAL),
                     SimpleNamespace(name="t1", category=TagCategory.GENERAL)]
        self.tag_meta_lookup = {}
        self.effective_provider = "CPUExecutionProvider"
        self.input_batch_dim = fixed_dim
        self.unsupported_reason = unsupported_reason
        self.delays = dict(delays or {})
        self.fail_load = set(fail_load)
        self.fail_infer = set(fail_infer)
        self.scores = scores
        self.prepare_error = prepare_error  # index -> ワーカーが送出する例外
        self.infer_calls_per_batch = infer_calls_per_batch
        self.prepare_calls = 0
        self.prepare_completed = 0
        self.infer_calls: list[int] = []
        self.infer_indices: list[int] = []
        self.infer_prepared_calls = 0
        self.infer_with_scores_calls = 0
        self.onnx_threads = 0
        self._lock = threading.Lock()

    def _index(self, image_path) -> int:
        return int(Path(image_path).stem.split("-")[-1])

    def prepare_one(self, image_path):
        idx = self._index(image_path)
        with self._lock:
            self.prepare_calls += 1
        delay = self.delays.get(idx, 0.0)
        if delay:
            time.sleep(delay)
        if self.prepare_error and idx in self.prepare_error:
            # ワーカー側の致命的例外（MemoryError 等）は値ではなく例外として出る。
            raise self.prepare_error[idx]
        item = PreparedItem()
        if idx in self.fail_load:
            item.error_kind = "load"
            item.error = RuntimeError("broken image")
        else:
            item.tensor = np.full((3, 2, 2), fill_value=float(idx), dtype=np.float32)
            item.nbytes = int(item.tensor.nbytes)
        with self._lock:
            self.prepare_completed += 1
        return item

    def _row(self, item):
        if self.scores is not None:
            return np.asarray(self.scores[int(item.tensor[0, 0, 0])], dtype=np.float64)
        return np.full(len(self.tags), 0.5, dtype=np.float64)

    def _result(self, item):
        return TagResult(tags=[TagPrediction(name="t0", score=0.9, category=TagCategory.GENERAL)])

    def infer_prepared(self, prepared_list, thresholds=None, max_tags=None, stats=None):
        items = list(prepared_list)
        self.infer_prepared_calls += 1
        self.infer_calls.append(len(items))
        for item in items:
            idx = int(item.tensor[0, 0, 0])
            if idx in self.fail_infer:
                raise RuntimeError(f"inference failed for {idx}")
        return [self._result(item) for item in items]

    def infer_prepared_scores(self, prepared_list):
        return np.stack([self._row(item) for item in prepared_list])

    def infer_prepared_with_scores(self, prepared_list, thresholds=None, max_tags=None,
                                   stats=None):
        items = list(prepared_list)
        self.infer_with_scores_calls += 1
        self.infer_calls.append(len(items))
        self.infer_indices.extend(int(item.tensor[0, 0, 0]) for item in items)
        for item in items:
            idx = int(item.tensor[0, 0, 0])
            if idx in self.fail_infer:
                raise RuntimeError(f"inference failed for {idx}")
        results = [self._result(item) for item in items]
        scores = np.stack([self._row(item) for item in items]) if items else np.empty((0, 2))
        return results, scores

    def infer_batch(self, images, thresholds=None, max_tags=None):
        return [TagResult(tags=[TagPrediction(name="t0", score=0.9,
                                              category=TagCategory.GENERAL)])]


def _paths(tmp_path: Path, count: int, *, suffix: str = ".webp") -> list[Path]:
    out = []
    for index in range(count):
        path = tmp_path / f"img-{index}{suffix}"
        path.write_bytes(b"x")
        out.append(path)
    return out


def test_slow_first_item_does_not_block_later_results(tmp_path):
    """head-of-line 解消: 先頭が遅くても後続が先に返る（入力順ではない）。"""
    paths = _paths(tmp_path, 4)
    tagger = _StreamTagger(delays={0: 0.4})
    items = list(iter_tag_results(tagger, paths, batch_setting=1, workers_setting=2))
    order = [item.index for item in items]
    assert order[-1] == 0, order
    assert sorted(order) == [0, 1, 2, 3]
    assert all(item.status == "success" for item in items)
    assert all(item.path == paths[item.index] for item in items)


def test_every_index_is_yielded_exactly_once(tmp_path):
    """成功・件単位エラー・非対応が混ざっても、各 index はちょうど 1 回返る。"""
    paths = _paths(tmp_path, 5)
    tagger = _StreamTagger(fail_load={1}, fail_infer={3})
    items = list(iter_tag_results(tagger, paths, batch_setting=2))
    indexes = [item.index for item in items]
    assert sorted(indexes) == [0, 1, 2, 3, 4]
    assert len(indexes) == len(set(indexes))
    status = {item.index: item.status for item in items}
    assert status[1] == "corrupt"          # 読込失敗は corrupt
    assert status[3] == "error"            # 推論失敗は error（全体は止まらない）
    assert status[0] == status[2] == status[4] == "success"
    assert "broken image" in next(i for i in items if i.index == 1).error


def test_item_errors_do_not_stop_the_run(tmp_path):
    paths = _paths(tmp_path, 4)
    tagger = _StreamTagger(fail_infer={0, 1})
    items = list(iter_tag_results(tagger, paths, batch_setting=1))
    assert [item.status for item in items].count("success") == 2
    assert [item.status for item in items].count("error") == 2


def test_unsupported_tagger_reports_every_item_as_error(tmp_path):
    paths = _paths(tmp_path, 3)
    tagger = _StreamTagger(unsupported_reason="unsupported model")
    items = list(iter_tag_results(tagger, paths))
    assert [item.status for item in items] == ["error", "error", "error"]
    assert all("unsupported model" in item.error for item in items)


def test_fixed_batch_failure_errorises_the_remaining_items(tmp_path):
    """固定バッチ推論の失敗は現行どおり「残りも推論せず error」で閉じる。"""
    paths = _paths(tmp_path, 4)
    tagger = _StreamTagger(fixed_dim=2, fail_infer={0})
    items = list(iter_tag_results(tagger, paths))
    assert [item.status for item in items] == ["error"] * 4
    assert len(tagger.infer_calls) == 1  # 再試行で推論を重ねない


def test_non_sized_input_is_rejected(tmp_path):
    paths = _paths(tmp_path, 2)
    generator = iter_tag_results(_StreamTagger(), (path for path in paths))
    _raises(TypeError, "sized sequence", next, generator)


def test_raw_scores_come_from_the_same_inference(tmp_path):
    """raw_scores は 1 回の推論で結果とスコア行の両方を出す（二重推論しない）。"""
    paths = _paths(tmp_path, 4)
    scores = {index: [0.1 * index, 0.9 - 0.1 * index] for index in range(4)}
    tagger = _StreamTagger(scores=scores)
    items = list(iter_tag_results(tagger, paths, batch_setting=2, raw_scores=True))
    assert tagger.infer_prepared_calls == 0          # 旧入口は使わない
    # バッチの切り方は実行タイミングで変わりうるが、推論は 1 バッチ 1 回だけで、
    # どの item もちょうど 1 回しか推論されない（二重推論しない）。
    assert sorted(tagger.infer_indices) == [0, 1, 2, 3]
    assert tagger.infer_with_scores_calls == len(tagger.infer_calls)
    assert sum(tagger.infer_calls) == len(paths)
    for item in items:
        assert item.scores is not None
        assert item.scores.dtype == np.float64
        assert item.scores.shape == (len(tagger.tags),)
        np.testing.assert_allclose(item.scores, scores[item.index])
        # 行はコピー（保持した行を書き換えても他の item に影響しない）。
        item.scores[0] = 123.0
    assert np.allclose([item.scores[1] for item in items],
                       [0.9 - 0.1 * item.index for item in items])


class _ScorelessTagger:
    """生スコアを結果と同時に返せないタガー（推論 2 回は許さない）。"""

    def __init__(self):
        self.session = object()
        self.inference_config = SimpleNamespace(input_size=8, extra_inputs=())
        self.tags = [SimpleNamespace(name="t0", category=TagCategory.GENERAL)]
        self.tag_meta_lookup = {}
        self.effective_provider = "CPUExecutionProvider"
        self.input_batch_dim = None
        self.unsupported_reason = None
        self.infer_calls = 0

    def prepare_one(self, image_path):
        item = PreparedItem()
        item.tensor = np.zeros((3, 2, 2), dtype=np.float32)
        item.nbytes = int(item.tensor.nbytes)
        return item

    def infer_prepared(self, prepared_list, thresholds=None, max_tags=None, stats=None):
        self.infer_calls += 1
        return [TagResult() for _ in prepared_list]

    def infer_prepared_scores(self, prepared_list):
        return np.full((len(prepared_list), 1), 0.5, dtype=np.float64)


def test_raw_scores_without_capability_raises_before_any_result(tmp_path):
    tagger = _ScorelessTagger()
    paths = _paths(tmp_path, 2)
    generator = iter_tag_results(tagger, paths, raw_scores=True)
    _raises(TypeError, "raw_scores", next, generator)
    assert tagger.infer_calls == 0          # 推論を 1 回も走らせない


def test_scores_absent_when_raw_scores_is_false(tmp_path):
    paths = _paths(tmp_path, 2)
    items = list(iter_tag_results(_StreamTagger(), paths))
    assert all(item.scores is None for item in items)


def test_stop_yields_cancelled_for_the_rest(tmp_path):
    """停止: 未配送分は cancelled として 1 回ずつ返る。"""
    paths = _paths(tmp_path, 6)
    state = {"calls": 0}

    def stop_checker():
        state["calls"] += 1
        return state["calls"] > 2

    stats = {}
    items = list(iter_tag_results(_StreamTagger(), paths, batch_setting=1,
                                  stop_checker=stop_checker, stats=stats))
    indexes = [item.index for item in items]
    assert sorted(indexes) == list(range(6))       # 正確に一度だけ
    assert [item.status for item in items].count("cancelled") >= 1
    assert stats["stream_cancelled"] == [i.status for i in items].count("cancelled")
    assert stats["stream_dropped"] == 0            # 停止でも全件返す


def test_break_and_close_drop_the_rest_and_wait_for_running_work(tmp_path):
    """break / close: 新規投入を止め、実行中の完了を待ち、残りは破棄する。"""
    paths = _paths(tmp_path, 8)
    tagger = _StreamTagger(delays={index: 0.05 for index in range(8)})
    stats = {}
    iterator = iter_tag_results(tagger, paths, batch_setting=1, stats=stats)
    first = next(iterator)
    submitted_before_close = tagger.prepare_calls
    started = time.perf_counter()
    iterator.close()
    close_s = time.perf_counter() - started
    # 実行中の前処理は完了まで待ってから戻る（未完了のまま捨てない）。
    assert tagger.prepare_completed == submitted_before_close
    assert close_s >= 0.0
    assert stats["stream_yielded"] == 1
    assert first.index in range(8)
    assert stats["stream_dropped"] == len(paths) - 1
    # close 後は新規投入が起きない。
    time.sleep(0.05)
    assert tagger.prepare_calls == submitted_before_close


def test_consumer_exception_propagates_and_releases_resources(tmp_path):
    paths = _paths(tmp_path, 6)
    tagger = _StreamTagger()

    class _Boom(Exception):
        pass

    def _consume():
        for _item in iter_tag_results(tagger, paths, batch_setting=1):
            raise _Boom()

    _raises(_Boom, None, _consume)
    # 例外で抜けても新規投入は残らない（実行中は完了済み）。
    assert tagger.prepare_completed == tagger.prepare_calls


def test_backpressure_bounds_preparation_behind_a_slow_consumer(tmp_path):
    """消費側が遅い間は前処理の投入が止まる（全件を先に処理しない）。"""
    paths = _paths(tmp_path, 40)
    tagger = _StreamTagger()
    iterator = iter_tag_results(tagger, paths, batch_setting=1, workers_setting=1)
    seen = []
    for item in iterator:
        seen.append(item.index)
        # 1 件受け取るたびに、投入済み件数が上限付近で止まっていることを見る。
        assert tagger.prepare_calls <= 8, tagger.prepare_calls
        if len(seen) == 5:
            break
    paused = tagger.prepare_calls
    time.sleep(0.1)
    # 消費しない間は新しい投入が起きない（投入済みワーカーの起動ぶんだけ遅れて増えうる）。
    assert tagger.prepare_calls - paused <= 4
    iterator.close()
    after_close = tagger.prepare_calls
    time.sleep(0.1)
    assert tagger.prepare_calls == after_close


def test_stats_partial_aggregation_counts_yielded_items(tmp_path):
    paths = _paths(tmp_path, 6)
    stats = {}
    iterator = iter_tag_results(_StreamTagger(), paths, batch_setting=1, stats=stats)
    for _ in range(2):
        next(iterator)
    iterator.close()
    assert stats["stream_yielded"] == 2
    assert stats["stream_dropped"] == 4
    assert stats["stream_errors"] == 0
    assert stats["stream"] is True
    # 実効値・計測キーは一括経路と同じ名前で入る。
    assert stats["effective_batch"] == 1
    assert stats["effective_workers"] >= 1
    assert "coordinator_total_s" in stats
    assert stats["stream_raw_scores"] is False


def test_onnx_threads_setting_does_not_rebuild_the_session_but_is_checked(tmp_path):
    paths = _paths(tmp_path, 2)
    # 設定値は CPU 数へクランプされるため、どの環境でも通る小さな値で確かめる。
    tagger = _StreamTagger()
    tagger.onnx_threads = 1
    stats = {}
    list(iter_tag_results(tagger, paths, onnx_threads_setting=2, stats=stats))
    assert stats["stream_onnx_threads_mismatch"] is True
    assert stats["onnx_threads_setting"] == 2
    assert stats["onnx_threads_session"] == 1

    stats2 = {}
    list(iter_tag_results(tagger, paths, onnx_threads_setting=1, stats=stats2))
    assert stats2["stream_onnx_threads_mismatch"] is False


def test_streaming_never_writes_outputs(tmp_path):
    paths = _paths(tmp_path, 2)
    before = sorted(p.name for p in tmp_path.iterdir())
    list(iter_tag_results(_StreamTagger(), paths))
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_duplicate_inputs_are_two_items_when_streaming(tmp_path):
    paths = _paths(tmp_path, 2)
    doubled = [paths[0], paths[0], paths[1]]
    items = list(iter_tag_results(_StreamTagger(), doubled))
    assert [item.index for item in items] == [0, 1, 2]
    assert all(item.status == "success" for item in items)


def test_preprocess_start_failure_propagates(tmp_path):
    """前処理ワーカーの致命的例外（MemoryError）は現行どおり伝播する。"""
    paths = _paths(tmp_path, 2)
    tagger = _StreamTagger(prepare_error={0: MemoryError()})
    iterator = iter_tag_results(tagger, paths, batch_setting=1)
    _raises(MemoryError, None, list, iterator)


def test_duplicate_output_indices_is_pure(tmp_path):
    first = tmp_path / "a.webp"
    second = tmp_path / "b.webp"
    same_name = tmp_path / "sub" / "a.webp"
    (tmp_path / "sub").mkdir()
    for path in (first, second, same_name):
        path.write_bytes(b"x")
    paths = [first, second, same_name]
    duplicates = duplicate_output_indices(paths, lambda path: Path(path.name))
    assert duplicates == {2: 0}
    # 大文字小文字を区別しない場合は衝突し、区別すれば衝突しない。
    upper = [tmp_path / "X.txt", tmp_path / "x.txt"]
    assert duplicate_output_indices(upper, lambda path: path) == {1: 0}
    assert duplicate_output_indices(upper, lambda path: path, casefold=False) == {}
    # 何も書かない（既存ファイルの有無を変えない）。
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.webp", "b.webp", "sub"]


def test_serial_fallback_streams_one_item_at_a_time(tmp_path):
    """パイプライン非対応のタガーは直列で 1 件ずつ返す（全件を貯めない）。"""
    class _SerialOnly:
        def __init__(self):
            self.batches = 0

        def infer_batch(self, images, thresholds=None, max_tags=None):
            self.batches += 1
            return [TagResult(tags=[TagPrediction(name="t0", score=0.5,
                                                  category=TagCategory.GENERAL)])]

    paths = []
    for index in range(3):
        path = tmp_path / f"pic-{index}.png"
        _new_image((4, 4), (index * 10, 0, 0)).save(path)
        paths.append(path)
    tagger = _SerialOnly()
    stats = {}
    iterator = iter_tag_results(tagger, paths, stats=stats)
    first = next(iterator)
    assert first.index == 0 and first.status == "success"
    assert tagger.batches == 1                 # 先に全件処理しない
    rest = list(iterator)
    assert [item.index for item in rest] == [1, 2]
    assert stats["stream_yielded"] == 3
    assert stats["stream_dropped"] == 0
    assert stats["stream_onnx_threads_mismatch"] is False


def test_serial_fallback_classifies_load_errors(tmp_path):
    class _SerialOnly:
        def infer_batch(self, images, thresholds=None, max_tags=None):
            return [TagResult()]

    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    good = tmp_path / "good.png"
    _new_image((4, 4), (1, 2, 3)).save(good)
    items = list(iter_tag_results(_SerialOnly(), [broken, good]))
    assert [item.status for item in items] == ["corrupt", "success"]


class _HalfPipeline:
    """prepare_one は呼べるが推論入口が欠けたタガー（黙って直列へ落とさない）。"""

    def __init__(self):
        self.session = object()
        self.inference_config = SimpleNamespace(input_size=8, extra_inputs=())
        self.tags = [SimpleNamespace(name="t0", category=TagCategory.GENERAL)]
        self.tag_meta_lookup = {}
        self.effective_provider = "CPUExecutionProvider"
        self.input_batch_dim = None
        self.unsupported_reason = None

    def prepare_one(self, image_path):
        return PreparedItem()

    def infer_prepared_scores(self, prepared_list):
        return np.zeros((len(prepared_list), 1), dtype=np.float64)


def test_pipeline_entry_problem_still_fails_loudly(tmp_path):
    paths = _paths(tmp_path, 1)
    generator = iter_tag_results(_HalfPipeline(), paths)
    _raises(TypeError, "refusing to fall back", next, generator)


def test_stream_item_fields_are_fixed():
    import dataclasses

    fields = [(field.name, field.default) for field in dataclasses.fields(StreamItem)]
    missing = dataclasses.MISSING
    assert fields == [
        ("index", missing),
        ("path", missing),
        ("status", missing),
        ("result", None),
        ("scores", None),
        ("error", ""),
    ]


def test_unsupported_serial_only_tagger_still_reports_errors(tmp_path):
    """非対応理由つきの直列タガーも、推論せず全件を error として返す。"""
    class _SerialUnsupported:
        unsupported_reason = "unsupported model"

        def infer_batch(self, images, thresholds=None, max_tags=None):
            raise AssertionError("must not infer an unsupported model")

    paths = _paths(tmp_path, 2)
    items = list(iter_tag_results(_SerialUnsupported(), paths))
    assert [item.status for item in items] == ["error", "error"]
    assert all("unsupported model" in item.error for item in items)


def test_stats_counts_are_per_run_when_the_dict_is_reused(tmp_path):
    tagger = _StreamTagger()
    stats = {}
    paths = _paths(tmp_path, 4)
    list(iter_tag_results(tagger, paths, batch_setting=1, stats=stats))
    assert stats["stream_yielded"] == 4
    # 同じ dict を使い回しても前回の件数が混ざらない（部分集計は毎回入れ直す）。
    iterator = iter_tag_results(tagger, paths, batch_setting=1, stats=stats)
    next(iterator)
    iterator.close()
    assert stats["stream_yielded"] == 1
    assert stats["stream_dropped"] == 3
