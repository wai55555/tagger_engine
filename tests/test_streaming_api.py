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
from tagger_engine.pipeline import _stream_hooks, _StreamingPipeline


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
        self.started_indices: list[int] = []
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
            self.started_indices.append(idx)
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
    """消費側例外: 実行中の前処理の完了を待ち、新規投入は起きない。"""
    paths = _paths(tmp_path, 8)
    # 遅延を入れて「実行中の future がある状態」で例外を起こす（待機経路を通す）。
    tagger = _StreamTagger(delays={index: 0.05 for index in range(8)})

    class _Boom(Exception):
        pass

    def _consume():
        for _item in iter_tag_results(tagger, paths, batch_setting=1):
            raise _Boom()

    _raises(_Boom, None, _consume)
    # 例外で抜けても新規投入は残らない（実行中は完了まで待ってから後片付け）。
    assert tagger.prepare_completed == tagger.prepare_calls
    after = tagger.prepare_calls
    time.sleep(0.1)
    assert tagger.prepare_calls == after


def test_backpressure_bounds_preparation_behind_a_slow_consumer(tmp_path):
    """消費側が遅い間は前処理の投入が止まる（全件を先に処理しない）。

    上限は実効ウィンドウ（``window_cap = 2 * cap``、ここでは cap=1 なので 2）から
    導く。ウィンドウを広げる退行や、配送済み件数を超えた先読みを通さない。
    """
    paths = _paths(tmp_path, 40)
    tagger = _StreamTagger()
    iterator = iter_tag_results(tagger, paths, batch_setting=1, workers_setting=1)
    window_cap = 2          # 2 * effective_batch (batch_setting=1, workers=1)
    seen = []
    for item in iterator:
        seen.append(item.index)
        # 配送済み k 件の時点で、未消費の投入は window_cap - 1 件まで
        # （配送済みの 1 件がウィンドウから抜けた直後なので上乗せは 1 件だけ）。
        assert tagger.prepare_calls <= len(seen) + window_cap - 1, (
            len(seen), tagger.prepare_calls)
        if len(seen) == 5:
            break
    paused = tagger.prepare_calls
    time.sleep(0.1)
    # 消費しない間は新しい投入が起きない（起動中のワーカー 1 件ぶんだけ遅れて増えうる）。
    assert tagger.prepare_calls - paused <= 1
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
    # 入力順は保証しない（完了順）。各 index がちょうど 1 回返ることだけを見る。
    assert sorted(item.index for item in items) == [0, 1, 2]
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
    # 反復中は前回の値を見せない（開始時に 0 へ戻し、終了／close 時に確定）。
    assert stats["stream_yielded"] == 0
    assert stats["stream_dropped"] == 0
    iterator.close()
    assert stats["stream_yielded"] == 1
    assert stats["stream_dropped"] == 3


# --- 回帰テスト ------------------------------------------------------------

def test_serial_tagger_with_raw_scores_fails_loudly(tmp_path):
    """直列経路は同一推論のスコア行を返せない（無言で None を返さない）。"""
    class _SerialOnly:
        def infer_batch(self, images, thresholds=None, max_tags=None):
            raise AssertionError("must not infer when raw_scores is requested")

    paths = _paths(tmp_path, 2)
    generator = iter_tag_results(_SerialOnly(), paths, raw_scores=True)
    _raises(TypeError, "raw_scores", next, generator)


def _pipeline_with_state(paths, *, batch, prepared=(), futures=(), elig_ptr=None,
                         pending_submit=()):
    """flush 判定だけを見るための、スレッドを動かさないパイプライン状態。"""
    pipeline = _StreamingPipeline(
        tagger=_StreamTagger(), image_paths=paths, thresholds=None, max_tags=None,
        batch_setting=batch, workers_setting=1, onnx_threads_setting=0,
        hooks=_stream_hooks(), progress_cb=None, stop_checker=None,
        failed_paths=None, stats=None, unsupported_reason=None)
    pipeline.prepared = {idx: PreparedItem() for idx in prepared}
    pipeline.futures = {idx: None for idx in futures}
    pipeline.elig_ptr = len(paths) if elig_ptr is None else elig_ptr
    pipeline.pending_submit = __import__("collections").deque(pending_submit)
    return pipeline


def test_flush_policy_does_not_flush_only_because_the_window_is_full(tmp_path):
    """ウィンドウ満杯だけで flush しない（前処理律速でバッチが 1 件に潰れない）。"""
    paths = _paths(tmp_path, 20)
    pipeline = _pipeline_with_state(paths, batch=4, prepared=(0, 1),
                                    futures=(2, 3, 4, 5, 6, 7), elig_ptr=8)
    # 窓は満杯（prepared 2 + futures 6 = window_cap 8）だが、まだ投入の余地がある
    # うえ 2 件では満杯に満たない → 待つ。
    assert pipeline._window_allows() is False
    assert pipeline._flush_allowed([0, 1]) is False
    # cap に到達したら flush する。
    pipeline.prepared = {0: PreparedItem(), 1: PreparedItem(),
                         8: PreparedItem(), 9: PreparedItem()}
    assert pipeline._flush_allowed([0, 1, 8, 9]) is True
    # 前処理がもう動いていないなら flush する。
    pipeline = _pipeline_with_state(paths, batch=4, prepared=(0, 1), futures=(), elig_ptr=2)
    assert pipeline._flush_allowed([0, 1]) is True


def test_flush_policy_does_not_block_prepared_items_at_the_tail(tmp_path):
    """末尾（新規投入がもう無い）では、満杯にできない準備済みを塞がない。"""
    paths = _paths(tmp_path, 12)
    # 全件投入済み・投入待ち無し・準備済み 1 + 実行中 2 = 3 <= cap 4 → 待たずに返す。
    pipeline = _pipeline_with_state(paths, batch=4, prepared=(1,), futures=(0, 2),
                                    elig_ptr=12)
    assert pipeline._submission_exhausted() is True
    assert pipeline._flush_allowed([1]) is True
    # 合計が cap を超えるなら満杯を作れるので待つ。
    pipeline = _pipeline_with_state(paths, batch=4, prepared=(1, 2, 3),
                                    futures=(0, 4), elig_ptr=12)
    assert pipeline._flush_allowed([1, 2, 3]) is False


def test_prep_bound_condition_keeps_full_batches(tmp_path):
    """前処理が推論より遅い条件でもバッチが 1 件ずつに潰れない。"""
    paths = _paths(tmp_path, 12)
    tagger = _StreamTagger(delays={index: 0.03 for index in range(12)})
    items = list(iter_tag_results(tagger, paths, batch_setting=4, workers_setting=4))
    assert len(items) == 12
    assert sum(tagger.infer_calls) == 12
    # 最初のバッチは cap=4 まで溜まる（ウィンドウ満杯だけで即 flush しない）。
    assert tagger.infer_calls[0] == 4, tagger.infer_calls
    # 満杯のバッチは 1 回以上ある（全て 1 件ずつではない）。
    assert max(tagger.infer_calls) >= 3, tagger.infer_calls


def test_tail_does_not_wait_for_a_slow_first_item(tmp_path):
    """N<2cap・先頭だけ遅い場合でも、準備済みの後続が先に返る（末尾）。"""
    release = threading.Event()

    class _BlockingFirst(_StreamTagger):
        def prepare_one(self, image_path):
            if self._index(image_path) == 0:
                release.wait(timeout=5)
            return super().prepare_one(image_path)

    paths = _paths(tmp_path, 3)
    tagger = _BlockingFirst()
    iterator = iter_tag_results(tagger, paths, batch_setting=8, workers_setting=2)
    try:
        first = next(iterator)          # item0 はまだブロック中
        assert first.index != 0, "prepared items must not wait for the blocked head"
        assert first.status == "success"
    finally:
        release.set()
    rest = list(iterator)
    indexes = sorted([first.index] + [item.index for item in rest])
    assert indexes == [0, 1, 2]


def test_stop_cancels_unstarted_preparations(tmp_path):
    """停止後は未開始の前処理を実行しない（実行中だけ完了を待つ）。"""
    paths = _paths(tmp_path, 8)
    tagger = _StreamTagger(delays={index: 0.15 for index in range(8)})
    stop = {"on": False}
    iterator = iter_tag_results(tagger, paths, batch_setting=2, workers_setting=1,
                                stop_checker=lambda: stop["on"])
    first = next(iterator)
    stop["on"] = True
    rest = list(iterator)
    statuses = {item.index: item.status for item in [first] + rest}
    assert sorted(statuses) == list(range(8))
    assert statuses[first.index] == "success"
    # 投入は window_cap=4 件まで。停止時点で 2 件は配送済み・1 件実行中・1 件待ち。
    # 待ちの 1 件（index 3）は取り消され、実行されない。
    assert tagger.prepare_calls <= 3, tagger.prepare_calls
    assert any(status == "cancelled" for status in statuses.values())


def test_fixed_batch_failure_cancels_unstarted_preparations(tmp_path):
    """固定バッチ失敗の errorize でも未開始の前処理は実行しない。"""
    paths = _paths(tmp_path, 8)
    tagger = _StreamTagger(fixed_dim=2, fail_infer={0},
                           delays={index: 0.15 for index in range(8)})
    items = list(iter_tag_results(tagger, paths, workers_setting=1))
    assert [item.status for item in items] == ["error"] * 8
    assert len(tagger.infer_calls) == 1
    # 投入は 4 件（window_cap）。0,1 を推論して失敗、2 は実行中、3 は未開始で取り消し。
    assert tagger.prepare_calls <= 3, tagger.prepare_calls


def test_dispositions_are_processed_within_the_window(tmp_path):
    """非対応モデルでも初回 next() で入力全件を走査しない。"""
    paths = _paths(tmp_path, 200)
    pipeline = _StreamingPipeline(
        tagger=_StreamTagger(), image_paths=paths, thresholds=None, max_tags=None,
        batch_setting=1, workers_setting=1, onnx_threads_setting=0,
        hooks=_stream_hooks(), progress_cb=None, stop_checker=None,
        failed_paths=None, stats=None, unsupported_reason="unsupported model")
    generator = pipeline.stream()
    first = next(generator)
    assert first.index == 0 and first.status == "error"
    assert pipeline.elig_ptr <= 2, pipeline.elig_ptr
    generator.close()


def test_probe_failures_are_processed_within_the_window(tmp_path):
    """ヘッダ確認が全件失敗しても、初回 next() までに走査するのは有界。"""
    class _ProbeFail(_StreamTagger):
        def __init__(self):
            super().__init__()
            self.probe_calls = 0

        def probe_one(self, image_path):
            self.probe_calls += 1
            return SimpleNamespace(error_kind="load",
                                   error=RuntimeError("header probe failed"),
                                   estimate_bytes=0)

        def prepare_probed(self, header):  # pragma: no cover - 呼ばれない
            raise AssertionError("prepare_probed must not run for a failed probe")

    paths = _paths(tmp_path, 200)
    tagger = _ProbeFail()
    iterator = iter_tag_results(tagger, paths, batch_setting=1, workers_setting=1)
    first = next(iterator)
    assert first.index == 0 and first.status == "corrupt"
    assert tagger.probe_calls <= 2, tagger.probe_calls
    iterator.close()


def test_stop_keeps_already_computed_and_classified_items(tmp_path):
    """停止時、推論済み・分類済みの項目は cancelled にしない（README の定義）。"""
    paths = _paths(tmp_path, 4)
    tagger = _StreamTagger()
    stop = {"on": False}
    stats = {}
    iterator = iter_tag_results(tagger, paths, batch_setting=2, workers_setting=2,
                                stop_checker=lambda: stop["on"], stats=stats)
    first = next(iterator)
    stop["on"] = True
    rest = list(iterator)
    statuses = {item.index: item.status for item in [first] + rest}
    assert sorted(statuses) == [0, 1, 2, 3]
    # 先頭バッチ（2 件）は両方推論済みなので、2 件目も cancelled にならない。
    # どちらの index が先に届くかは完了順なので、集合として数える。
    assert sorted(idx for idx, status in statuses.items() if status == "success") == [0, 1]
    assert sorted(idx for idx, status in statuses.items()
                  if status == "cancelled") == [2, 3]
    assert stats["stream_cancelled"] == 2
    assert stats["stream_errors"] == 0


def test_stop_keeps_classified_inference_errors(tmp_path):
    """停止時、推論失敗として分類済みの項目は error のまま返る（cancelled にしない）。"""
    paths = _paths(tmp_path, 4)
    # 最初のバッチ（2 件）は両方とも推論失敗。半減再試行で 1 件ずつ error になり、
    # 2 件目は配送待ちのまま停止に入る。
    tagger = _StreamTagger(fail_infer={0, 1})
    stop = {"on": False}
    iterator = iter_tag_results(tagger, paths, batch_setting=2, workers_setting=2,
                                stop_checker=lambda: stop["on"])
    first = next(iterator)
    stop["on"] = True
    rest = list(iterator)
    statuses = {item.index: item.status for item in [first] + rest}
    assert statuses == {0: "error", 1: "error", 2: "cancelled", 3: "cancelled"}


def test_raw_scores_survive_the_split_retry(tmp_path):
    """分割再試行でも、各 item のスコア行が正しく対応する。"""
    scores = {index: [0.1 * (index + 1), 0.5, 0.9 - 0.05 * index] for index in range(12)}

    class _FailBigBatch(_StreamTagger):
        def infer_prepared_with_scores(self, prepared_list, thresholds=None,
                                       max_tags=None, stats=None):
            items = list(prepared_list)
            self.infer_with_scores_calls += 1
            self.infer_calls.append(len(items))
            self.infer_indices.extend(int(item.tensor[0, 0, 0]) for item in items)
            if len(items) >= 3:
                raise RuntimeError("too big")
            return ([self._result(item) for item in items],
                    np.stack([self._row(item) for item in items]))

    tagger = _FailBigBatch(scores=scores)
    paths = _paths(tmp_path, 12)
    stats = {}
    items = list(iter_tag_results(tagger, paths, batch_setting=4, raw_scores=True,
                                  stats=stats))
    assert len(items) == 12
    assert all(item.status == "success" for item in items)
    for item in items:
        np.testing.assert_allclose(item.scores, scores[item.index])
        assert item.scores.dtype == np.float64
    # 最初は cap=4 で失敗し、半減後の 2 件ずつで成功している。
    assert tagger.infer_calls[0] == 4
    assert max(tagger.infer_calls[1:]) <= 2
    assert stats["final_cap"] == 2


def test_score_row_count_mismatch_becomes_item_errors(tmp_path):
    """スコア行数が入力と合わない推論は、IndexError で全体を落とさず error にする。"""
    class _ShortScores(_StreamTagger):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._short = True

        def infer_prepared_with_scores(self, prepared_list, thresholds=None,
                                       max_tags=None, stats=None):
            items = list(prepared_list)
            self.infer_with_scores_calls += 1
            self.infer_calls.append(len(items))
            # 常に 1 行足りないスコアを返す。
            return ([self._result(item) for item in items],
                    np.zeros((max(0, len(items) - 1), len(self.tags)), dtype=np.float64))

    tagger = _ShortScores()
    paths = _paths(tmp_path, 4)
    items = list(iter_tag_results(tagger, paths, batch_setting=2, raw_scores=True))
    assert [item.status for item in items] == ["error"] * 4
    assert all("scores for" in item.error for item in items)


def test_input_must_be_an_indexable_sequence(tmp_path):
    paths = _paths(tmp_path, 2)
    tagger = _StreamTagger()
    for bad in ("a.webp", b"a.webp", {0: paths[0]}, {paths[0]}, (p for p in paths)):
        generator = iter_tag_results(tagger, bad)
        _raises(TypeError, "image_paths must be a sized sequence", next, generator)
    # tuple は列として受ける。
    items = list(iter_tag_results(tagger, tuple(paths)))
    assert sorted(item.index for item in items) == [0, 1]


def test_real_tagger_infer_prepared_with_scores_matches_infer_prepared():
    """実 OnnxTagger の 1 推論スコア入口（詰め行除去・空入力・等価性）。"""
    from tagger_engine.core import InferenceConfig, OnnxTagger, TagMeta

    rows = np.array([[0.9, 0.1, 0.2],
                     [0.3, 0.8, 0.4],
                     [0.99, 0.99, 0.99],    # 詰め行 1（破棄されるべき）
                     [0.99, 0.99, 0.99]],   # 詰め行 2
                    dtype=np.float64)

    class _StubTagger(OnnxTagger):
        def _run_scores(self, batch, extras):
            return rows

    tagger = object.__new__(_StubTagger)
    tagger.tags = [TagMeta(name=f"t{index}", category=TagCategory.GENERAL)
                   for index in range(3)]
    tagger._build_tag_arrays()
    tagger.inference_config = InferenceConfig()
    tagger.input_batch_dim = 4          # 固定バッチ: 2 件は 4 行へ詰められる

    items = []
    for index in range(2):
        item = PreparedItem()
        item.tensor = np.full((3, 2, 2), fill_value=float(index), dtype=np.float32)
        items.append(item)

    stats_a: dict = {}
    results_a = tagger.infer_prepared(items, stats=stats_a)
    stats_b: dict = {}
    results_b, scores_b = tagger.infer_prepared_with_scores(items, stats=stats_b)

    # 等価性: 同じ結果列（タグ・スコア）を返す。
    assert [[(t.name, round(t.score, 9)) for t in r.tags] for r in results_a] == \
           [[(t.name, round(t.score, 9)) for t in r.tags] for r in results_b]
    # 詰め行を落とし、float64 の (入力件数, タグ数) を返す。
    assert scores_b.dtype == np.float64
    assert scores_b.shape == (2, 3)
    plain = tagger.infer_prepared_scores(items)
    np.testing.assert_allclose(scores_b, plain)
    assert stats_a.get("infer_calls") == stats_b.get("infer_calls") == 1
    assert stats_b.get("batch_hist") == stats_a.get("batch_hist")

    # 空入力は (0, タグ数) の float64 と空の結果列。
    empty_results, empty_scores = tagger.infer_prepared_with_scores([])
    assert empty_results == []
    assert empty_scores.shape == (0, 3)
    assert empty_scores.dtype == np.float64


def test_capable_serial_tagger_with_raw_scores_fails_loudly(tmp_path):
    """能力を持つ直列タガーでも raw_scores=True は TypeError（無言で None にしない）。

    能力の形ごとに別クラスにする（片方だけ退行して素通りするのを捉える）。
    """
    class _SerialBase:
        def __init__(self):
            self.infer_batch_calls = 0

        def infer_batch(self, images, thresholds=None, max_tags=None):
            self.infer_batch_calls += 1
            return [TagResult()]

    class _SerialWithScoresEntry(_SerialBase):
        """1 推論スコア入口だけを持つ直列タガー。"""

        def infer_prepared_with_scores(self, items, thresholds=None, max_tags=None,
                                       stats=None):   # pragma: no cover - 呼ばれない
            raise AssertionError("serial path must not call this")

    class _SerialScoreSplit(_SerialBase):
        """生スコア入口＋後処理だけを持つ直列タガー。"""

        def infer_prepared_scores(self, items):     # pragma: no cover - 呼ばれない
            raise AssertionError("serial path must not call this")

        def _postprocess_scores(self, scores, thresholds, max_tags):  # pragma: no cover
            raise AssertionError("serial path must not call this")

    paths = _paths(tmp_path, 2)
    for cls in (_SerialWithScoresEntry, _SerialScoreSplit):
        tagger = cls()
        generator = iter_tag_results(tagger, paths, raw_scores=True)
        _raises(TypeError, "serial fallback path", next, generator)
        assert tagger.infer_batch_calls == 0


def _sweep_pipeline(tagger, paths, **kwargs):
    return _StreamingPipeline(
        tagger=tagger, image_paths=paths, thresholds=None, max_tags=None,
        batch_setting=kwargs.pop("batch", 2), workers_setting=1,
        onnx_threads_setting=0, hooks=_stream_hooks(), progress_cb=None,
        stop_checker=kwargs.pop("stop_checker", None), failed_paths=None,
        stats=kwargs.pop("stats", None), unsupported_reason=None, **kwargs)


def test_stop_sweep_is_lazy_and_bounded(tmp_path):
    """停止時の残件は全件を材料化しない（走査・保持が有界）。"""
    total = 2000
    paths = [tmp_path / f"img-{index}.webp" for index in range(total)]
    pipeline = _sweep_pipeline(_StreamTagger(), paths, stop_checker=lambda: True)
    generator = pipeline.stream()
    first = next(generator)
    assert first.index == 0 and first.status == "cancelled"
    # 初回 yield までに走査・保持したのは残件全体ではない。
    assert pipeline._sweep_cursor <= 1
    assert len(pipeline._ready) == 0
    assert len(pipeline.contexts) == 0
    assert pipeline.result.failed == []          # 失敗パスの一覧を蓄積しない
    rest = list(generator)
    assert len([first] + rest) == total
    assert {item.status for item in [first] + rest} == {"cancelled"}
    assert sorted([first.index] + [item.index for item in rest]) == list(range(total))
    assert pipeline.result.failed == []


def test_errorize_sweep_is_lazy_and_bounded(tmp_path):
    """固定バッチ失敗の errorize でも残件を全件走査・保持しない。"""
    total = 2000
    paths = [tmp_path / f"img-{index}.webp" for index in range(total)]
    tagger = _StreamTagger(fixed_dim=2, fail_infer={0})
    pipeline = _sweep_pipeline(tagger, paths)
    generator = pipeline.stream()
    first = next(generator)
    assert first.status == "error"
    assert pipeline._sweep_cursor <= 1
    assert len(pipeline._ready) <= 4              # 投入ウィンドウ分だけ
    assert len(pipeline.contexts) <= 4            # 投入ウィンドウ分だけ
    assert pipeline.result.failed == []
    rest = list(generator)
    everything = [first] + rest
    assert len(everything) == total
    assert {item.status for item in everything} == {"error"}
    assert sorted(item.index for item in everything) == list(range(total))
    assert pipeline.result.failed == []


def test_stop_cancellation_holds_while_reading_cancelled_slowly(tmp_path):
    """停止後の cancelled をゆっくり読む間も、未開始の前処理は実行されない。

    停止フラグは最初のバッチの推論中に立てる（最初の yield と停止要求の間に
    時間窓を作らないので、実行タイミングに依存しない）。
    """
    paths = _paths(tmp_path, 8)
    stop = {"on": False}

    class _StopDuringInfer(_StreamTagger):
        def infer_prepared(self, prepared_list, thresholds=None, max_tags=None,
                           stats=None):
            stop["on"] = True        # 最初のバッチ推論の完了時点で停止要求
            return super().infer_prepared(prepared_list, thresholds=thresholds,
                                          max_tags=max_tags, stats=stats)

    tagger = _StopDuringInfer(delays={index: 0.03 for index in range(8)})
    iterator = iter_tag_results(tagger, paths, batch_setting=2, workers_setting=1,
                                stop_checker=lambda: stop["on"])
    first = next(iterator)
    assert stop["on"] is True
    statuses = {first.index: first.status}
    for item in iterator:
        statuses[item.index] = item.status
        time.sleep(0.04)                 # ゆっくり読む（退行なら待ちの前処理が走る）
        # 起動済みは 0,1（最初のバッチ）と実行中の 2 まで。待ちの 3 は起動しない。
        assert tagger.prepare_calls <= 3, tagger.prepare_calls
    assert sorted(statuses) == list(range(8))
    assert statuses[first.index] == "success"
    assert 3 not in tagger.started_indices


def test_finished_preparation_is_classified_as_corrupt_on_stop(tmp_path):
    """推論中に完了した読込失敗は、回収前に停止しても corrupt のまま返る。"""
    from concurrent.futures import Future

    paths = _paths(tmp_path, 4)
    pipeline = _sweep_pipeline(_StreamTagger(), paths)
    done = Future()
    prepared = PreparedItem()
    prepared.error_kind = "load"
    prepared.error = RuntimeError("broken image")
    done.set_result(prepared)
    pipeline.futures[2] = done
    pending = Future()                       # 未完了の前処理
    pipeline.futures[3] = pending
    pipeline._stop_and_sweep()
    statuses = {item.index: item.status for item in pipeline._ready}
    assert statuses.get(2) == "corrupt"
    assert "broken image" in next(item for item in pipeline._ready if item.index == 2).error
    # 未完了の 3 は cancelled（掃引で生成される）。
    pipeline._sweep_cursor = 0
    sweep = []
    while pipeline._sweep_status is not None:
        item = pipeline._next_sweep_item()
        if item is None:
            pipeline._sweep_status = None
            break
        sweep.append((item.index, item.status))
    queued = {item.index for item in pipeline._ready}
    assert (3, "cancelled") in sweep
    assert 2 not in {idx for idx, _ in sweep if idx in queued}


def test_stats_reuse_clears_mismatch_details_and_serial_effective_values(tmp_path):
    tagger = _StreamTagger()
    tagger.onnx_threads = 1
    paths = _paths(tmp_path, 2)
    stats = {}
    list(iter_tag_results(tagger, paths, onnx_threads_setting=2, stats=stats))
    assert stats["stream_onnx_threads_mismatch"] is True
    assert stats["onnx_threads_setting"] == 2
    assert stats["onnx_threads_session"] == 1
    # 一致する設定で再実行すると、前回の詳細キーは消える。
    list(iter_tag_results(tagger, paths, onnx_threads_setting=1, stats=stats))
    assert stats["stream_onnx_threads_mismatch"] is False
    assert "onnx_threads_setting" not in stats
    assert "onnx_threads_session" not in stats
    # 直列経路は実効値を 1 で上書きする（前回の 0 や別の値を残さない）。
    class _SerialOnly:
        def infer_batch(self, images, thresholds=None, max_tags=None):
            return [TagResult()]

    serial_paths = _paths(tmp_path, 1, suffix=".png")
    _new_image((4, 4), (1, 2, 3)).save(serial_paths[0])
    stats["effective_batch"] = 99
    stats["final_cap"] = 99
    stats["onnx_threads_setting"] = 7
    list(iter_tag_results(_SerialOnly(), serial_paths, stats=stats))
    assert stats["effective_batch"] == 1
    assert stats["effective_workers"] == 1
    assert stats["final_cap"] == 1
    assert "onnx_threads_setting" not in stats
    assert stats["stream_raw_scores"] is False


def test_stats_are_reset_when_the_generator_fails_before_starting(tmp_path):
    """TypeError で始まらない場合も、前回の stream_* を残さない。"""
    paths = _paths(tmp_path, 2)
    stats = {}
    list(iter_tag_results(_StreamTagger(), paths, batch_setting=1, stats=stats))
    assert stats["stream_yielded"] == 2
    generator = iter_tag_results(_ScorelessTagger(), paths, raw_scores=True, stats=stats)
    _raises(TypeError, "raw_scores", next, generator)
    assert stats["stream_yielded"] == 0
    assert stats["stream_dropped"] == 0
    assert stats["stream_raw_scores"] is True
    assert stats["effective_batch"] == 0


def test_real_tagger_infer_prepared_with_scores_forwards_thresholds_and_caps():
    """実 OnnxTagger の 1 推論スコア入口が thresholds / max_tags を後処理へ渡す。"""
    from tagger_engine.core import InferenceConfig, OnnxTagger, TagMeta

    captured = {}

    class _StubTagger(OnnxTagger):
        def _run_scores(self, batch, extras):
            return np.array([[0.9, 0.2], [0.1, 0.8]], dtype=np.float64)

        def _postprocess_scores(self, scores, thresholds=None, max_tags=None):
            captured["thresholds"] = thresholds
            captured["max_tags"] = max_tags
            captured["shape"] = scores.shape
            return super()._postprocess_scores(scores, thresholds, max_tags)

    tagger = object.__new__(_StubTagger)
    tagger.tags = [TagMeta(name=f"t{i}", category=TagCategory.GENERAL) for i in range(2)]
    tagger._build_tag_arrays()
    tagger.inference_config = InferenceConfig()
    tagger.input_batch_dim = None
    items = []
    for _ in range(2):
        item = PreparedItem()
        item.tensor = np.zeros((3, 2, 2), dtype=np.float32)
        items.append(item)
    thresholds = {TagCategory.GENERAL: 0.5}
    max_tags = {TagCategory.GENERAL: 1}
    results, scores = tagger.infer_prepared_with_scores(
        items, thresholds=thresholds, max_tags=max_tags, stats={})
    assert captured["thresholds"] == thresholds
    assert captured["max_tags"] == max_tags
    assert captured["shape"] == (2, 2)
    assert len(results) == 2 and scores.shape == (2, 2)


def test_classified_item_is_delivered_before_starting_inference(tmp_path):
    """分類済み（読込失敗など）の配送待ちがある間は、推論を始める前に返す。"""
    from collections import deque

    paths = _paths(tmp_path, 4)
    tagger = _StreamTagger()
    pipeline = _sweep_pipeline(tagger, paths, batch=1)
    item = PreparedItem()
    item.tensor = np.zeros((3, 2, 2), dtype=np.float32)
    pipeline.prepared = {1: item}
    pipeline._ready = deque([StreamItem(
        index=0, path=paths[0], status="corrupt", error="RuntimeError: broken image")])
    pipeline.elig_ptr = len(paths)
    pipeline._advance()
    # 分類済みの 1 件を返すためだけにバッチ推論（cap=1）を走らせない。
    assert tagger.infer_calls == []
    assert [ready.index for ready in pipeline._ready] == [0]


def test_stop_harvest_propagates_worker_exceptions(tmp_path):
    """停止時に回収する前処理 future の例外は、通常経路と同じく致命的として伝播する。"""
    from concurrent.futures import Future

    paths = _paths(tmp_path, 4)
    for exc in (RuntimeError("worker failed"), MemoryError()):
        pipeline = _sweep_pipeline(_StreamTagger(), paths, stop_checker=lambda: True)
        failed = Future()
        failed.set_exception(exc)
        pipeline.futures[0] = failed
        generator = pipeline.stream()
        error = _raises(type(exc), str(exc) if str(exc) else None, list, generator)
        assert error is exc
        # 件単位 error に変換されていない（配送待ちにも掃引にも入っていない）。
        assert list(pipeline._ready) == []
        assert pipeline._sweep_status is None


def test_stop_harvest_still_keeps_classified_load_errors(tmp_path):
    """停止競合でも、分類済み（error_kind 付き）の読込失敗は corrupt のまま。"""
    from concurrent.futures import Future

    paths = _paths(tmp_path, 3)
    pipeline = _sweep_pipeline(_StreamTagger(), paths, stop_checker=lambda: True)
    prepared = PreparedItem()
    prepared.error_kind = "load"
    prepared.error = RuntimeError("broken image")
    done = Future()
    done.set_result(prepared)
    pipeline.futures[1] = done
    pipeline._stop_and_sweep()
    assert [(item.index, item.status) for item in pipeline._ready] == [(1, "corrupt")]


def test_stats_are_reset_when_the_input_type_is_rejected(tmp_path):
    """入力型の TypeError でも前回の stream_* を残さない（リセットは呼び出し時）。

    入力型エラーでは総数が未定義なので、破棄件数は 0 のまま（未開始 close と
    違って総数を確定できない）。
    """
    paths = _paths(tmp_path, 2)
    stats = {}
    list(iter_tag_results(_StreamTagger(), paths, batch_setting=1, stats=stats))
    assert stats["stream_yielded"] == 2
    stats["stream_errors"] = 4
    stats["stream_cancelled"] = 4
    stats["stream_dropped"] = 4
    stats["onnx_threads_setting"] = 9
    stats["onnx_threads_session"] = 8
    stats["stopped_at"] = 1
    generator = iter_tag_results(_StreamTagger(), "not-a-sequence.webp", stats=stats)
    # 呼び出した時点で初期化され、次の next() で TypeError。
    assert stats["stream"] is True
    assert stats["stream_raw_scores"] is False
    assert stats["stream_yielded"] == 0
    assert stats["stream_errors"] == 0
    assert stats["stream_cancelled"] == 0
    assert stats["stream_dropped"] == 0
    assert stats["stream_onnx_threads_mismatch"] is False
    assert stats["effective_batch"] == 0
    assert stats["effective_workers"] == 0
    assert stats["final_cap"] == 0
    assert "onnx_threads_setting" not in stats
    assert "onnx_threads_session" not in stats
    assert "stopped_at" not in stats
    _raises(TypeError, "image_paths must be a sized sequence", next, generator)


def test_unstarted_close_with_invalid_input_keeps_dropped_at_zero(tmp_path):
    """総数が未定義の入力は、未開始 close でも破棄件数を確定できない。"""
    stats = {}
    generator = iter_tag_results(_StreamTagger(), "bad", stats=stats)
    generator.close()
    assert stats["stream_dropped"] == 0
    assert stats["stream_yielded"] == 0


def test_stats_are_reset_even_when_the_generator_is_closed_unstarted(tmp_path):
    """未開始のまま close すると、全件が未配送なので破棄件数は総数で確定する。"""
    paths = _paths(tmp_path, 3)
    stats = {}
    list(iter_tag_results(_StreamTagger(), paths, batch_setting=1, stats=stats))
    assert stats["stream_yielded"] == 3
    stats["onnx_threads_setting"] = 9
    stats["stopped_at"] = 2
    stats["stream_errors"] = 5
    stats["stream_cancelled"] = 5
    stats["stream_onnx_threads_mismatch"] = True
    generator = iter_tag_results(_StreamTagger(), paths, stats=stats)
    generator.close()                       # 一度も next() していない
    assert stats["stream"] is True
    assert stats["stream_raw_scores"] is False
    assert stats["stream_yielded"] == 0
    assert stats["stream_errors"] == 0
    assert stats["stream_cancelled"] == 0
    assert stats["stream_dropped"] == 3     # 総数（1 件も配送していない）
    assert stats["stream_onnx_threads_mismatch"] is False
    assert stats["effective_batch"] == 0
    assert stats["effective_workers"] == 0
    assert stats["final_cap"] == 0
    assert "onnx_threads_setting" not in stats
    assert "onnx_threads_session" not in stats
    assert "stopped_at" not in stats


def test_serial_stats_do_not_keep_stopped_at_from_a_previous_run(tmp_path):
    """直列経路で停止した後の再実行に、前回の stopped_at が残らない。"""
    class _SerialOnly:
        def infer_batch(self, images, thresholds=None, max_tags=None):
            return [TagResult()]

    paths = []
    for index in range(3):
        path = tmp_path / f"pic-{index}.png"
        _new_image((4, 4), (index, 0, 0)).save(path)
        paths.append(path)
    stats = {}
    consumed = {"n": 0}

    def stop_after_one():
        consumed["n"] += 1
        return consumed["n"] > 1

    stopped = list(iter_tag_results(_SerialOnly(), paths,
                                    stop_checker=stop_after_one, stats=stats))
    assert len(stopped) == 3 and stats["stopped_at"] == 1
    # 停止しない再実行では stopped_at が消える。
    list(iter_tag_results(_SerialOnly(), paths, stats=stats))
    assert "stopped_at" not in stats
    assert stats["stream_yielded"] == 3


def test_sweep_cursor_starts_after_the_delivered_prefix(tmp_path):
    """掃引 cursor は配送済み接頭辞の後ろから始まる（先頭を走査し直さない）。"""
    total = 100
    paths = [tmp_path / f"img-{index}.webp" for index in range(total)]
    pipeline = _sweep_pipeline(_StreamTagger(), paths, stop_checker=lambda: True)
    # 0..59 まで配送済み（完了順でも、接頭辞が埋まっていれば cursor は 60 へ）。
    for index in range(60):
        pipeline._emit(StreamItem(index=index, path=paths[index], status="success"))
    pipeline._stop_and_sweep()
    assert pipeline._sweep_cursor == 60
    item = pipeline._next_sweep_item()
    assert item is not None and item.index == 60 and item.status == "cancelled"


def test_pipeline_stop_records_stopped_at_in_stats(tmp_path):
    """パイプライン停止でも stats に stopped_at を残す（直列経路と揃える）。"""
    paths = _paths(tmp_path, 4)
    stats = {}
    items = list(iter_tag_results(_StreamTagger(), paths, batch_setting=1,
                                  stop_checker=lambda: True, stats=stats))
    assert len(items) == 4 and {item.status for item in items} == {"cancelled"}
    assert stats["stopped_at"] == 0
    # 停止しなかった run には stopped_at が無い。
    stats2 = {}
    list(iter_tag_results(_StreamTagger(), paths, stats=stats2))
    assert "stopped_at" not in stats2


def test_sweep_cursor_follows_the_delivered_prefix_with_holes(tmp_path):
    """穴あり配送でも cursor は配送件数ではなく配送済み接頭辞から始まる。"""
    paths = [tmp_path / f"img-{index}.webp" for index in range(6)]
    pipeline = _sweep_pipeline(_StreamTagger(), paths, stop_checker=lambda: True)
    # 0,1,3 を配送（index 2 が未配送）: 接頭辞は 2、配送件数は 3。
    for index in (0, 1, 3):
        pipeline._emit(StreamItem(index=index, path=paths[index], status="success"))
    assert pipeline._prefix == 2
    pipeline._stop_and_sweep()
    assert pipeline._sweep_cursor == 2      # 配送件数 3 ではない
    first = pipeline._next_sweep_item()
    assert first is not None and first.index == 2
    following = pipeline._next_sweep_item()
    assert following is not None and following.index == 4   # 3 は配送済みなので飛ばす


def test_sweep_cursor_follows_prefix_while_draining_after_errorize(tmp_path):
    """errorize 後の掃引 cursor は、配送待ちの排出で伸びた接頭辞に追随する。"""
    paths = [tmp_path / f"img-{index}.webp" for index in range(6)]
    pipeline = _sweep_pipeline(_StreamTagger(), paths, stop_checker=lambda: True)
    pipeline._emit(StreamItem(index=0, path=paths[0], status="success"))
    pipeline._errorize_remaining([1, 2], RuntimeError("bad batch"), "bad batch")
    assert pipeline._sweep_cursor == 1
    assert {item.index for item in pipeline._ready} == {1, 2}
    # 配送待ち 1,2 を排出すると接頭辞は 3 へ伸びる。
    for index in (1, 2):
        pipeline._emit(StreamItem(index=index, path=paths[index], status="error"))
    assert pipeline._prefix == 3
    # cursor が追随しているので、最初の掃引は配送済み区間を走査せず 3 を返す。
    item = pipeline._next_sweep_item()
    assert item is not None and item.index == 3 and item.status == "error"


def test_stop_harvest_propagates_worker_exception_end_to_end(tmp_path):
    """実タイミング経路: 推論中に前処理が例外で完了し、停止回収で伝播する。"""
    paths = _paths(tmp_path, 4)
    stop = {"on": False}

    class _Tagger(_StreamTagger):
        def __init__(self):
            super().__init__(prepare_error={1: RuntimeError("worker failed")},
                             delays={1: 0.05})

        def infer_prepared(self, prepared_list, thresholds=None, max_tags=None,
                           stats=None):
            time.sleep(0.15)         # item1 の前処理（例外）がこの間に完了する
            stop["on"] = True        # 回収より前に停止を立てる
            return super().infer_prepared(prepared_list, thresholds=thresholds,
                                          max_tags=max_tags, stats=stats)

    tagger = _Tagger()
    stats = {}
    iterator = iter_tag_results(tagger, paths, batch_setting=1, workers_setting=2,
                                stop_checker=lambda: stop["on"], stats=stats)
    # 停止は最初の推論中に立つので、配送待ちの 1 件目を返す前の掃引で伝播する。
    _raises(RuntimeError, "worker failed", next, iterator)
    # 例外で抜けても stats は部分確定し、未配送は破棄件数になる。
    assert stats["stream_yielded"] == 0
    assert stats["stream_dropped"] == 4
    assert stats["stream_errors"] == 0
    # 投入は最初のウィンドウ（2 件）まで。停止後の追加投入は無い。
    assert tagger.prepare_calls == 2


def test_classified_corrupt_kept_once_on_stop_end_to_end(tmp_path):
    """分類済みの読込失敗は停止後も corrupt のまま 1 回だけ返る（二重配送なし）。"""
    paths = _paths(tmp_path, 4)
    tagger = _StreamTagger(fail_load={0}, delays={1: 0.05})
    stop = {"on": False}
    iterator = iter_tag_results(tagger, paths, batch_setting=1, workers_setting=2,
                                stop_checker=lambda: stop["on"])
    first = next(iterator)
    stop["on"] = True
    rest = list(iterator)
    items = [first] + rest
    assert sorted(item.index for item in items) == [0, 1, 2, 3]
    statuses = {item.index: item.status for item in items}
    assert statuses[0] == "corrupt"
    assert all(statuses[index] == "cancelled" for index in (1, 2, 3))


def test_exception_path_tears_down_executor_and_releases_budget(tmp_path):
    """致命的例外でも executor を閉じ、バジェットを解放し、stats を部分確定する。"""
    from concurrent.futures import Future

    from tagger_engine.budget import MemoryBudget

    paths = _paths(tmp_path, 4)
    stats = {}
    pipeline = _sweep_pipeline(_StreamTagger(), paths, stop_checker=lambda: True,
                               stats=stats)
    pipeline._ensure_executor()
    pipeline.budget = MemoryBudget(1 << 20)
    acquired, _oversize = pipeline.budget.try_acquire(1024)
    assert acquired is True
    pipeline.budget_held[0] = 1024
    failed = Future()
    failed.set_exception(RuntimeError("worker failed"))
    pipeline.futures[0] = failed
    _raises(RuntimeError, "worker failed", list, pipeline.stream())
    assert pipeline.executor is None
    assert pipeline.budget_held == {}
    assert pipeline.budget.reserved_bytes == 0
    assert stats["stream_yielded"] == 0
    assert stats["stream_dropped"] == 4
    assert stats["stream_errors"] == 0
    assert stats["stream_cancelled"] == 0
