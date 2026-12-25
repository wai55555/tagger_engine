# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.4.3] - 2026-12-26

### Added

- Calibration core (Layer B, re-exported at the package root from
  `tagger_engine.calibration`): knee-point candidate selection with explicit
  clamp ranges, model-declared batch cap, fixed batch dimension, failure
  pruning, and safe-side adoption when the table lookup fails; a per-app
  calibration schema with a required schema version, material source category,
  effective provider and onnx_threads invalidation keys, invalid-value rejection
  with table fallback, and a full-confirmation save gate for synthetic
  compositions; calibration injection into automatic settings without
  overwriting explicit settings; a pure proposal-suppression decision; and a
  storage transition that keeps the old valid result on recalibration failure
  only while it remains valid for the current conditions. No material-dependent
  sample acquisition or measurement values are included.
- 較正コア（層B、`tagger_engine.calibration` からパッケージルートへ再輸出）:
  明示クランプ範囲・モデル宣言 batch 上限・固定 batch 次元・失敗条件の除外を
  守った膝点候補選択と、表引き失敗時の安全側候補採用。アプリごとの保存
  スキーマ（必須スキーマ版、材料の出所区分、実効 provider、onnx_threads の
  無効化キー、不正値の拒否と表引きフォールバック、合成構成の全体確認保存
  ゲート）。明示設定を上書きせず自動項目にだけ効く較正値注入、有効な保存結果
  または明示設定による提案抑止の純粋判定、再較正失敗時に条件が変わっていない
  旧有効結果だけを保持する保存層の遷移。材料依存のサンプル取得や実測値は
  含みません。

- Child process supervision and sweep orchestration (Layer B): added
  `SUPERVISION_SCHEMA_VERSION`, `SweepCondition`, `SweepResult`,
  `SupervisionResult`, `supervision_payload_problems`,
  `write_supervision_result`, `run_supervised_condition` and
  `run_calibration_sweep`. The supervisor passes a unique run identifier, an
  absolute result path and condition by environment (`env` replaces the
  environment completely when supplied), reads results only from a regular
  result file (stdout/stderr discarded; symlink/FIFO/device/reparse point,
  oversized, non-UTF-8 and duplicate JSON keys rejected), rejects partial,
  stale, mismatched, invalid, non-zero-exit and ok-with-error results, enforces
  per-condition timeouts, cancel termination without saving, bounded recovery
  waits, finite-clock checks and cleanup on exceptions including
  KeyboardInterrupt. POSIX captures the process group at spawn, terminates and
  kills the group on timeout/cancel and drains leftover group members after
  child exit (leftover descendants make the result invalid); Windows only
  terminates the direct child and does not guarantee process-tree cleanup (no
  Job Object integration). The sweep takes a caller-supplied measurement
  callable, sweeps ascending from the smallest condition, prunes failed
  conditions and all conditions at or above them while continuing, treats
  non-empty-error ok results, non-zero-returncode ok supervision results and
  unrecovered children as failures (unrecovered aborts without payload), stops
  as undetermined without a payload when the budget is exceeded (non-finite
  clock counts as exceeded), only tightens `context.max_batch`, requires step
  values not exceeding ceilings (ceilings are upper bounds), clears the
  selection on rejected results, and returns a payload only after the
  calibration save gate (synthetic requires full verification; safe-side
  fallback takes priority). The result path resolves only its parent directory
  and keeps the final component (an existing symlink is unlinked itself, never
  its target), POSIX process-group signalling is used only when pgid equals the
  child pid (otherwise direct-child signalling only is recorded in problems),
  the spawn contract requires honouring supervision kwargs (including
  creationflags on Windows), returning without reaping the child, and cleaning
  up if spawn raises after child creation. POSIX group signalling is disabled
  (with recovered=False and sweep abort) when pgid cannot be verified, including
  a reaped child returned by spawn; a non-Popen wrapper has no process-group
  guarantee. The docs note that setsid/setpgid escapees are not detected while
  zombie grandchildren under a subreaper remain visible to group-liveness checks
  and may consume grace+recovery (fail-safe, no orphan escape). `failed`
  requires a bool in mappings/samples, `recovered`/`returncode` are type-strict,
  and `adopted` validates the payload including identity fields (ok+error and
  ok with empty-string error are not adopted).
  Steps, ceilings, timeout/grace/recovery/poll and budget are required
  validated arguments with no fixed numeric defaults. No material acquisition,
  real-image extraction, measured values or UI were added.
- 子プロセス監督と掃引オーケストレーション（層B）: `SUPERVISION_SCHEMA_VERSION`、
  `SweepCondition`、`SweepResult`、`SupervisionResult`、
  `supervision_payload_problems`、`write_supervision_result`、
  `run_supervised_condition`、`run_calibration_sweep` を追加。監督は一意な実行
  識別子・絶対化した結果パス・条件を環境変数で渡し（`env` 指定時は環境を丸ごと
  置換）、通常ファイルの結果だけを読んで標準出力・標準エラーは捨てます
  （symlink・FIFO・デバイス・reparse point・上限超過・非 UTF-8・重複 JSON キーは
  拒否）。部分結果・古い結果・識別子不一致・不正結果・非ゼロ終了・error 付き ok
  結果を採用せず、条件単位タイムアウト、キャンセル時の終了と非保存、回収待ち
  上限、時計の有限性チェック、KeyboardInterrupt を含む例外時の子停止と後始末を
  実装しました。POSIX は spawn 時にプロセスグループを捕捉し、タイムアウト・
  キャンセル時にグループを terminate/kill し、子終了後の残存グループも回収します
  （残存した正常終了は invalid）。Windows は直接の子のみ終了し、ツリー終了は
  保証しません（Job Object 未導入）。掃引は呼び出し側の測定 callable を受け、
  最小条件から昇順に掃引し、失敗条件とその条件以上を除外して継続し、error 付き
  ok 結果・非ゼロ returncode の ok 監督結果・回収不能な子を失敗として扱い
  （回収不能は payload なしで中断）、予算超過（時計が非有限を含む）は判定不能と
  して payload を返さず、`context.max_batch` は締める方向のみ、刻みは天井以下を
  要求（天井は上限）、rejected では選択を不採用にし、較正の保存ゲートを通った
  payload だけを返します（合成構成は全体確認必須、安全側採用は全体確認より優先）。
  結果パスは親ディレクトリだけ解決して最終名を保持し（既存 symlink はリンク自体
  のみ削除してリンク先を保持）、POSIX のプロセスグループ信号は pgid == 子 pid の
  場合だけ使用し（不一致時は直接の子のみ＋problems に明記）、`spawn` は監督
  kwargs（Windows の creationflags を含む）の遵守・子を回収せず返すこと・子生成後
  例外時の spawn 側後始末を契約とし、pgid 検証不能（回収済みの子を含む）では
  グループ信号を無効化して `recovered=False`・掃引中断に倒し、実 Popen でない
  ラッパーはプロセスグループ保証なしとしました。setsid/setpgid で離脱した孫は
  検出できず、subreaper 下のゾンビ孫はグループ生存確認に残り grace+recovery を
  使い切ることがある（fail-safe で孤児化なし）旨を文書化しました。`failed` は
  Mapping/サンプルとも bool 必須、`recovered`/`returncode` は型厳密、`adopted` は
  識別子フィールドを含む payload 検証を行い ok+error と空文字 error を不採用に
  します。
  刻み・
  天井・タイムアウト・余裕幅・回収上限・ポーリング間隔・予算は固定既定値のない
  必須の検証済み引数です。材料の取得・実画像抽出・実測値・UI は追加していません。

- Calibration material test charts (Layer B): added
  `MATERIAL_MANIFEST_SCHEMA_VERSION`, `CHART_ALGORITHM_VERSION`,
  `CALIBRATION_MATERIAL_PROVENANCES`, `CalibrationChartSpec`,
  `CalibrationMaterial`, `CalibrationMaterialFetch`,
  `material_source_for_provenance`, `default_chart_specs`,
  `render_calibration_chart`, `material_manifest_problems`,
  `verify_material_files`, `generate_calibration_charts`,
  `load_calibration_material` and `fetch_calibration_material`.
  The generator deterministically creates 24 intentional calibration test charts
  (4 resolutions above 448px model input x 3 formats x 2 compression tiers,
  13,353,282 bytes / 12.74 MiB total, chart algorithm version 2) with a
  versioned manifest containing SHA256, format/resolution/compression
  composition, and visual targets (color checker, grayscale wedge, resolution
  wedges, Siemens star, compression texture, fine grain, grid, alignment bars).
  Format compression and chart complexity were rebalanced for decode-cost
  equivalence: JPEG quality 74/78 progressive 4:4:4 (grain 0.30), PNG
  compress_level 8/9 (grain 0.14), WebP lossless and quality 98 (grain 0.50),
  keeping 8 JPEG / 8 PNG / 8 WebP and shared resolutions/variants. Decode cost
  (PIL open+load+RGB convert, ms per megapixel) was measured against the same
  local 88-image real set: representative per-format median ratios 0.97x
  (JPEG, 2 real files), 1.13x (PNG, 82) and 1.01x (WebP, 4), aggregate median
  1.13x / mean 1.08x / total 1.08x; over five runs the per-format median ratios
  were JPEG 0.97x (0.94x-0.98x), PNG 1.14x (1.13x-1.16x), WebP 0.99x
  (0.95x-1.01x) and overall 1.14x (1.13x-1.16x), all within 0.8x-1.25x. The
  intended workload is the mixed-format chart set averaged over its format
  composition, documented in README.
  Retrieval enforces https-only manifest URLs (no query/fragment) and rejects
  redirects to non-https URLs in the default opener (https-to-https redirects
  are allowed) and its https-only blocker also rejects file:/data: URLs; the
  opener is built per request with an env-only ProxyHandler
  (environment variables read at request time, no system proxies, no cache),
  `Proxy-authorization` is stripped on NO_PROXY bypass and on every redirect
  (never sent to an origin server), safe ASCII file names, declared file count/file/total byte
  limits (64 files, 64 MiB per file, 256 MiB total), streaming abort on limit
  overflow, default timeouts (30 s per request, 300 s overall deadline) with
  the overall deadline enforced during redirects/headers/body reading
  (remaining time lowered into the response socket timeout per chunk, `read1`
  where available, slow-drip bodies aborted at the deadline; the connect stage
  is not bounded by the overall deadline: DNS getaddrinfo has no timeout and
  TCP/CONNECT/TLS use only an inactivity timeout that a slow-drip peer can
  reset, so the calling thread can block indefinitely and the wall-clock
  deadline is not re-enforced inside those blocking calls; a past-deadline
  success is never returned), actual image decode verification
  (transcoded/truncated bodies rejected; 8192x8192 temporarily needs about
  201 MB of RGB pixels plus working memory, about 268 MB for RGBA/CMYK, plus
  retained compressed bytes up to the declared limits), per-version cache without
  refetching the same version, and failed results with no material so
  calibration is undetermined and table automatic values are used; retrieval
  time is returned separately as elapsed_s. Generated-test-chart material is
  pinned to the default 24-file specs (or caller-supplied expected_specs),
  including rejecting self-consistent 24-file manifests with a changed
  compression label, file name, variant or format, and manifest names colliding
  with chart names are rejected; generated output is re-verified before return
  (the manifest is replaced atomically; image files are written in place one by
  one, so the set is not atomic across a crash during regeneration).
  Material provenance maps generated_test_charts to synthetic and
  extracted_real to original and can be passed to the sweep so saved results
  keep the material source category. Per-format grain is wired explicitly into
  generation (PNG and WebP lossless decoded pixels equal
  `render_calibration_chart(..., grain=<format grain>)`), and each compression
  label maps to an explicit save-parameter table (JPEG progressive + 4:4:4
  sampling, WebP VP8L lossless and VP8 lossy, PNG levels 8/9) with unknown
  labels raising an error; grain is bounded to 0..1 (ValueError for out-of-range
  or non-finite values, TypeError for non-numbers) and only the most recent
  rendered image is retained. `verify_material_files` also checks generated
  chart encoding markers from the bytes (JPEG segment-scan SOF2 + 4:4:4
  sampling, WebP first-chunk FourCC VP8L/VP8) even when
  `verify_image_headers=False`, and `material_manifest_problems`
  pins the generated composition. The CLI default material version
  is `a<chart algorithm version>` (`a2`), so a new algorithm version does not
  reuse an old cache directory; changing the material version is documented.
  Decode-cost equivalence is explicitly scoped to the same fixed 88-image real
  set (JPEG 2 / WebP 4 / PNG 82), charts/real ratio, ms/Mpx, the measured
  environment, resolution-mix explanation for the per-file ratio, and the
  overall-row definition; it is tuning, not independent validation. The decode
  measurement tool rejects missing/empty/unreadable inputs on both chart and
  real sides and reports per-format median/mean ms/Mpx ratios (charts / real),
  resolution distributions and the measured environment including cpu and
  logical_cpus.
  No Release publishing, tagging, upload, network at import, real-image
  extraction or Layer A changes are included.
- 較正材料テストチャート（層B）: `MATERIAL_MANIFEST_SCHEMA_VERSION`、
  `CHART_ALGORITHM_VERSION`、`CALIBRATION_MATERIAL_PROVENANCES`、
  `CalibrationChartSpec`、`CalibrationMaterial`、`CalibrationMaterialFetch`、
  `material_source_for_provenance`、`default_chart_specs`、
  `render_calibration_chart`、`material_manifest_problems`、
  `verify_material_files`、`generate_calibration_charts`、
  `load_calibration_material`、`fetch_calibration_material` を追加。生成器は
  意図を持った較正専用テストチャート 24 ファイル（448px 級入力より大きい
  4 解像度 × 3 形式 × 2 圧縮、合計 13,353,282 バイト / 12.74 MiB、チャート
  アルゴリズム版 2）を決定論的に生成し、版・SHA256・形式/解像度/圧縮構成を
  含むマニフェストを出します（カラーチェッカー、グレースケール段階、解像度
  ウェッジ、ジーメンススター、圧縮テクスチャ、微細グレイン、グリッド、位置合わせ
  バー）。形式別のデコードコスト同等化のため圧縮とチャート複雑さを再配分し、
  JPEG は quality 74/78 プログレッシブ 4:4:4（グレイン 0.30）、PNG は
  compress_level 8/9（0.14）、WebP は lossless と quality 98（0.50）、形式
  構成は 8 JPEG / 8 PNG / 8 WebP のまま解像度・variant を共通にしました。
  同じローカル実画像 88 枚とのデコードコスト（PIL open+load+RGB convert、
  ms/Mpx）実測は代表計測の形式別中央値比が JPEG 0.97x（実画像2枚）・PNG 1.13x
  （82枚）・WebP 1.01x（4枚）、全体が中央値 1.13x・平均 1.08x・総時間/総画素
  1.08x。5 回計測の中央値比は JPEG 0.97x（0.94x〜0.98x）・PNG 1.14x
  （1.13x〜1.16x）・WebP 0.99x（0.95x〜1.01x）・全体 1.14x（1.13x〜1.16x）で、
  すべて 0.8x〜1.25x 内です。想定ワークロードは形式構成の平均で効く前提である
  旨を README に明記しました。取得は manifest_url を https のみ（query/fragment
  なし）とし、既定 opener は https 以外へのリダイレクトも拒否（https→https は
  許可）、https 限定ブロッカーで file:/data: URL も拒否、ファイル名を安全な ASCII 名に限定し、宣言ファイル数・1ファイル・合計の
  上限（64 件・64 MiB・256 MiB）と読み込み中の上限打ち切り、既定 timeout（30
  秒／全体 300 秒）を追加。全体期限はリダイレクト・ヘッダ・本文の読み込み中に
  強制し、チャンクごとに残り時間を応答ソケットの timeout へ反映、可能なら
  `read1` を使い、低速 drip でも期限超過で打ち切ります。接続段階は全体期限で有界
  ではありません（DNS getaddrinfo は timeout なし、TCP/CONNECT/TLS は無通信 timeout
  のみで低速 drip によりリセットされ無期限にブロックし得る。ブロッキング呼び出し
  内部で wall-clock 期限は再強制しませんが、戻った直後の再確認で期限超過後の成功は
  返しません）。opener はリクエストごとに構築し、環境変数プロキシだけを呼び出し時に
  読む（システムプロキシ・キャッシュなし）。Proxy-authorization は NO_PROXY bypass と
  リダイレクトで除去します。実際の画像デコード確認（transcoded/切り詰め画像の拒否、8192x8192
  は RGB 画素で約 201MB＋作業領域、RGBA/CMYK は約 268MB、取得中は宣言上限までの
  圧縮バイトも保持）も実施。版ごとにキャッシュして同じ版は再取得
  せず、失敗・破損・オフラインは material=None の失敗で較正を判定不能として表引き
  自動値へ戻し、取得時間を elapsed_s で別途返します。生成テストチャートは既定 24
  ファイル仕様（または呼び出し側の expected_specs）へ固定し、24 件のままでも圧縮
  ラベル・ファイル名・variant・形式が違う自己整合マニフェストを拒否し、チャート名と
  衝突する manifest_name も拒否、返却前に再検証します（マニフェストは原子的に置換、
  画像は 1 枚ずつ in-place のため再生成中のクラッシュで集合は非原子的）。材料出所は
  generated_test_charts → synthetic、extracted_real → original に対応し、掃引へ
  渡すと保存結果の material_source に残ります。形式別 grain は生成へ明示配線し
  （PNG と WebP lossless の復号画素が形式別 grain 指定の
  `render_calibration_chart` と一致）、圧縮ラベルは明示保存対応表（JPEG は
  progressive・4:4:4、WebP は VP8L/VP8、PNG は level 8/9）で符号化し未知ラベルは
  例外にします。grain は 0..1 に制限し（範囲外・非有限は ValueError、非数値は
  TypeError）、保持描画画像は直前の 1 枚だけにします。`verify_material_files` は
  `verify_image_headers=False` でも生成チャートの符号化マーカー（JPEG はセグメント
  走査で SOF2・4:4:4 サンプリング、WebP は先頭チャンク FourCC の VP8L/VP8）を
  バイト列から検査し、`material_manifest_problems` が生成構成を固定します。
  CLI の既定材料版を `a<チャートアルゴリズム版>`（現在 `a2`）にして新アルゴリズムで
  旧キャッシュ版を再利用しないようにし、材料版を上げる運用も文書化しました。
  デコードコスト同等の結論は同じ固定実画像 88 枚（JPEG 2 / WebP 4 / PNG 82）・
  charts/real 比・ms/Mpx・実測環境・解像度構成差の説明・overall の定義まで範囲を
  明記し、独立検証ではないことを記載しました。計測ツールはチャート側・実画像側とも
  不存在・空・読取不能をエラー終了とし、形式別の中央値/平均 ms/Mpx 比（charts /
  real）・解像度分布・cpu と logical_cpus を含む実測環境を出力します。Release 公開・
  タグ・アップロード・import 時ネットワーク・実画像抽出・層A変更は含みません。

### Breaking

- No breaking changes. This release only adds new Layer B modules and
  re-exports (calibration core, child-process sweep supervision, deterministic
  calibration test-chart material), plus tests, tools and documentation; there
  are no changes to existing public APIs, preprocessing semantics,
  `PREPROCESS_VERSION`, the ONNX Runtime pins or the Python lower bound.
- 破壊的変更なし。本リリースは層Bの新規モジュールと再輸出（較正コア、
  子プロセス掃引監督、決定論的な較正テストチャート材料）およびテスト・
  ツール・文書の追加のみで、既存公開API・前処理意味論・`PREPROCESS_VERSION`・
  ONNX Runtime 固定版・Python 下限の変更はありません。

### Fixed

- Calibration core hardening: `safe_fallback` saved/applied values must match the
  safe-side candidate definition (workers=1, batch=1 or the fixed batch
  dimension); failed sample flags are judged by truthiness (fail-closed), not
  only `True`; deeply nested JSON and huge integer inputs no longer leak
  `RecursionError`/`OverflowError` and fall back to not-applied; JSON string
  payloads are accepted consistently at every calibration entry point (including
  storage transitions and proposal suppression); a fixed batch dimension takes
  precedence over the declared `max_batch` across selection, resolution and
  validation; unknown payload keys are rejected; the material source and
  composition vocabularies are exported and documented; resolution source/reason
  values are unified (`fixed`, `ok`, `table_failed_safe`). Tests cover the knee
  minimum/threshold properties, one-sided `None` calibration values, all
  material source categories, and frozen public signatures/defaults.
- 較正コアの堅牢化: `safe_fallback` は安全側候補の定義（workers=1、batch=1
  または固定 batch 次元）に一致する値だけを保存・適用する。失敗サンプルの
  フラグは `True` だけでなく真値で判定する（fail-closed）。深い入れ子の JSON と
  巨大整数入力で `RecursionError` / `OverflowError` を漏らさず不適用へ倒す。
  JSON 文字列 payload を全入口（保存層遷移・提案抑止を含む）で一貫して受け取る。
  固定 batch 次元を選択・解決・検証の全経路で宣言 `max_batch` より優先する。
  未知キー付き payload を拒否する。材料の出所区分と構成区分の語彙を輸出し
  文書化する。解決結果の source / reason を統一する（`fixed`、`ok`、
  `table_failed_safe`）。膝点の最小性・閾値到達、片側 `None` の較正値、全材料
  出所区分、公開署名・既定値の固定テストを追加。

- Calibration payload and contract fixes: `serialize_calibration` now parses a
  JSON string payload and serializes the dict (no double encoding); lone
  surrogates are rejected by validation and by serialization; sample mappings
  accept only `batch`/`workers`/`throughput`/`failed`: a successful mapping
  sample with other keys is invalid and excluded, while a failed mapping sample
  with a valid condition and a truthy `failed` value is still recorded as a
  failed condition even with diagnostic keys (failure/cancellation/error are
  represented by a truthy `failed` value including values whose truthiness
  raises); fixed-dimension
  `safe_fallback` (batch=fixed dimension, workers=1) requires a context;
  resolution documents the `provider_class` vocabulary (`gpu`/`cpu` from
  `classify_provider`); storage transitions document passing `new=None` on
  failed/cancelled/undetermined recalibration; README wording for out-of-range
  samples (excluded, not clamped), `max_batch` invalidation scope and explicit
  settings versus fixed dimensions was aligned with the implementation. Tests
  pin the knee minimum/threshold properties with non-vacuous coverage counters,
  raising truthiness, unknown sample keys, fixed-dimension safe fallback,
  surrogate rejection, deep nesting at every entry point, serialize round-trips
  and result dataclass signatures.
- 較正 payload と契約の修正: `serialize_calibration` は JSON 文字列入力を解釈
  して dict を直列化する（二重エンコードしない）。孤立サロゲートは検証と
  直列化で拒否する。Mapping サンプルが認めるキーは `batch` / `workers` /
  `throughput` / `failed` だけ（成功サンプルに他のキーがあれば不正として除外し、
  失敗サンプルは条件が妥当で `failed` が真値なら診断キーが付いていても失敗条件
  として記録する。失敗・キャンセル・エラーは `failed` の真値で表し、真値判定が
  例外を投げる値も失敗）。固定次元の `safe_fallback`（batch=固定次元、workers=1）は context
  が必要。解決系の `provider_class` 語彙（`classify_provider` の `gpu`/`cpu`）
  を文書化。保存層の遷移は再較正の失敗・キャンセル・判定不能時に `new=None`
  を渡す規約を文書化。README の範囲外サンプル（クランプせず除外）、
  `max_batch` 無効化の範囲、明示設定と固定次元の関係の記述を実装に合わせた。
  膝点の最小性・閾値到達の非空転カウンタ、真値判定の例外、未知サンプル
  キー、固定次元の安全側フォールバック、サロゲート拒否、全入口の深い入れ子、
  serialize 往復、結果 dataclass の署名をテストで固定。

- Calibration failed-sample pruning and diagnostics fixes: a failed mapping
  sample with a valid condition is recorded as a failed condition even when
  unknown diagnostic keys (such as `error`) are present, so it still prunes its
  own condition and every condition at or above it; successful mapping samples
  with unknown keys remain excluded. Unknown key names in diagnostics are
  ASCII-escaped (lone surrogates never make problem or error messages
  unencodable), including unknown keys whose `str` raises. A
  non-`CalibrationContext` context never leaks `AttributeError`:
  `calibration_payload_problems`, `calibration_save_problems`,
  `serialize_calibration` and `calibration_proposal_suppressed` return problems
  or `ValueError`; `apply_calibration` and `transition_calibration_storage`
  require a real `CalibrationContext` and treat `None` or any non-context value
  as not-applied / dropped for measured and `safe_fallback` payloads (the other
  four entry points keep `context=None` as omitting the condition check).
  Unreadable mappings are diagnosed without leaking exceptions.
  README/docstrings/CHANGELOG wording was
  aligned (provider_class applies to the resolve functions only, safe-side
  fallback only for automatic items needing the table result, safe-side
  candidate `batch`, fixed-dimension candidate spelling). Tests pin failed
  samples with unknown keys versus successful ones, surrogate unknown keys,
  non-context objects at every entry point, and dataclass frozen/field-order/
  defaults/kw_only shape for the result types.
- 較正の失敗サンプル剪定と診断の修正: 失敗サンプルの Mapping は条件が妥当なら
  未知の診断キー（`error` など）が付いていても失敗条件として記録し、その条件
  自身と条件以上の全構成を剪定します。成功サンプルの Mapping の未知キーは引き
  続き除外します。診断に現れる未知キー名は ASCII エスケープし、孤立サロゲート
  が問題・エラー文字列を符号化不能にしません。
  `CalibrationContext` でない context（`None` を含み、`str` が例外を投げる未知
  キー名や読めない Mapping も例外を漏らさず診断）は `AttributeError` を漏らし
  ません。`calibration_payload_problems`、`calibration_save_problems`、
  `serialize_calibration`、`calibration_proposal_suppressed` は problems
  （serialize は `ValueError`）を返し、`apply_calibration` と
  `transition_calibration_storage` は実 `CalibrationContext` を必須として
  `None`・非 context を measured / `safe_fallback` の両 payload で不適用・
  dropped に倒します（残り4入口は `context=None` を条件照合の省略として維持）。
  README・
  docstring・CHANGELOG の記述を合わせました（`provider_class` は解決系のみ、
  安全側フォールバックは表引き結果を必要とする自動項目のみ、安全側候補の
  `batch`、固定次元候補の表記）。未知キー付き失敗サンプルと成功サンプル、
  サロゲートの未知キー、全入口の非 context オブジェクト、結果型 dataclass の
  frozen・フィールド順・既定値・kw_only をテストで固定します。

## [0.4.2] - 2026-12-21

### Added

- No new public API was added.
- 新規公開 API の追加はない。

### Changed

- GPU vendor detection now tries PowerShell CIM, `nvidia-smi`,
  `pnputil /enum-devices /connected /class Display`, registry display-adapter
  class, and registry PCI enumeration (display ClassGUID only) in order,
  stopping at the first path that yields vendor ids; `prompt_kind_for_device`
  with `auto` returns `"directml"` when NVIDIA is not detected and vendor ids
  are missing or empty (the Windows-only setup-prompt contract), while explicit
  device choices and `has_nvidia` priority are unchanged. `has_nvidia_gpu()`
  caches its result process-wide when no custom runner is supplied.
- GPU ベンダー検出は PowerShell CIM、`nvidia-smi`、
  `pnputil /enum-devices /connected /class Display`、レジストリ ディスプレイ
  アダプタクラス、レジストリ PCI 列挙（ディスプレイ ClassGUID のみ）の順に
  試し、最初にベンダーIDが得られた経路で確定する。`prompt_kind_for_device` の
  `auto` は NVIDIA 未検出かつ vendor IDs が欠落・空のとき `"directml"` を返す
  （Windows 向けの起動プロンプト契約）。明示指定と `has_nvidia` 優先は不変。
  `has_nvidia_gpu()` はカスタム runner なしの場合に結果をプロセス内で
  キャッシュする。

### Breaking

- No breaking changes.
- 破壊的変更なし。

### Fixed

- No separate fixes beyond the detection behavior changes described above.
- 上記の検出挙動の変更以外に独立した修正はない。

## [0.4.1] - 2026-12-20

### Added

- README: English and Japanese documentation for adding a tagger model
  (directory layout, discovery and display order, `manual_download` gating,
  manifest key reference, and configuration limits), plus a separated Japanese
  README (`README_ja.md`) with mutual language links and a contract-name gate.
- README: 新しい tagger モデルの追加方法（ディレクトリ配置、探索・表示順、
  `manual_download` の扱い、マニフェストキー一覧、設定で表現できない範囲）と、
  分離した日本語 README（`README_ja.md`、相互リンクと契約名ゲート付き）を
  追加。

### Changed

- README: installation examples now use extra-qualified Git references because
  PyPI is unpublished, and the API, bench, UI, and manifest contracts were
  aligned with current behavior; the package README distribution note was
  updated.
- README: PyPI 未公開のためインストール例を extra 付き Git 参照にし、公開 API・
  bench・UI・マニフェスト契約を現行挙動に合わせ、パッケージ README の配布経路の
  記述を更新。

### Breaking

- No breaking changes; no new public API was added.
- 破壊的変更なし。新規公開 API の追加もない。

### Fixed

- Stage measurement round-thirteen fixes: timing-sensitive assertions in the
  measurement/budget test suite were stabilized without weakening stale-key
  detection (no upper elapsed-time bounds or tight Windows sleep thresholds);
  huge-integer formatting in schema/error paths and dict-key path reporting is
  now safe; `node_assignment` fields are recomputed from `providers` and
  cross-checked, `unknown_classes` entries are restricted to unknown provider
  strings, and `contract.provider_state` is mandatory when the top-level
  provider state is present; the coordinator fallback drops inconsistent
  full-accounting fields while preserving an existing measurement's unmeasured
  flag as documented; residual acceptance, missing-stage time/error positions,
  huge count/worker values, mixed evidence, and stale-key paths gained isolated
  regression tests; historical changelog wording was made consistent with the
  current contract.
- 段別計測の第13回レビュー修正: 計測・予算テストの実時間依存アサーションを
  stale 検出力を落とさず安定化（経過時間の上限比較や Windows の厳しい sleep
  閾値を除去）。schema・エラー表示・辞書キー経路の巨大整数文字列化を安全化。
  `node_assignment` を `providers` から再計算して照合し、`unknown_classes`
  要素を未知 provider 文字列に限定、トップレベル provider_state がある場合は
  `contract.provider_state` を必須化。coordinator フォールバックでは整合しない
  full_accounting を落とし、既存 measurement の unmeasured フラグは保持する
  実装に文書を一致。residual の陽性境界、missing_stage_stats の時間・エラー
  位置別、巨大 count/worker、mixed 証拠、stale キー経路の個別回帰テストを追加。
  履歴 CHANGELOG の旧仕様記述も現行契約に合わせて一貫化。
- Stage measurement round-twelve fixes: recorded provider-condition mismatches
  in known payloads are schema-valid when the exact mismatch issue is present
  (missing records still reject); huge integers in numeric fields are reported
  as validation problems instead of raising `OverflowError`/`ValueError`;
  unknown providers always record an effective-provider issue even with an
  empty session provider list and `auto` condition; `provider_state` duplicate
  anchors (top/run/contract), mixed known-provider requirements, node_assignment
  consistency, and non-string provider issues are validated; full-accounting
  states are cross-checked state-by-state; the residual tolerance is tightened
  to the `5.5e-6` rounding bound and `missing_stage_stats` requires zero stage
  times and zero inference/failure/error counts; documentation and stale-key
  tests cover the real fallback and non-overwrite paths.
- 段別計測の第12回レビュー修正: 既知 provider の条件不一致は、生成側が記録した
  完全一致の不一致 issue がある場合にスキーマ有効化（無記録の不一致は拒否）。
  数値フィールド全般の巨大整数を例外ではなく problems として報告。未知
  provider はセッション provider 列が空で条件 auto でも issue を必ず記録。
  `provider_state` の top/run/contract 重複アンカー、mixed の既知 provider
  要件、node_assignment 整合、provider_issues の文字列要素を検証。
  full_accounting の状態別値を coordinator 状態値と照合。residual 許容を
  丸め上限 `5.5e-6` に絞り、`missing_stage_stats` に段時間ゼロと推論・失敗・
  エラー件数ゼロを追加。文書と stale キーテストを実フォールバック・非上書き
  経路に合わせて更新。
- Stage measurement round-eleven fixes: mixed and unknown provider payloads are
  representable with recorded `provider_state` anchors (validated, and derived
  from provider/cell when the top-level key is absent; mixed/unknown allow a
  null cell with non-empty `provider_issues` without forcing `unmeasured`);
  `stats_per_iteration.coordinator_total_s` reconciles state totals plus
  `full_accounting.residual_s` while single-field inflation stays rejected; the
  stored residual rounding tolerance is tightened to close `other_ratio`
  boundary tampering (subsequently tightened to `5.5e-6`); oversized
  `batch_distribution` keys are rejected without integer-conversion crashes;
  broken `stats_per_iteration` entries are reported; condition and effective
  provider classes must agree (later relaxed for exact recorded mismatch
  issues); `missing_stage_stats` also requires `infer_calls=0` (later
  extended to zero stage times and inference/failure/error counts);
  `fixed_batch_dim` anchors cover run and stats entries;
  isolated mutation tests cover remaining validation sub-branches; and stale
  stats cleanup plus README now list `preprocess_total_s` and the enumerated
  preprocessing keys consistently.
- 段別計測の第11回レビュー修正: 混成・未知 provider payload を記録された
  `provider_state` アンカーで表現可能にし（検証時にトップレベル欠落時は
  provider/cell から導出、mixed／unknown は null cell と非空
  `provider_issues` を許容し、未計測を強制しない）、
  `stats_per_iteration.coordinator_total_s` を状態合計＋
  `full_accounting.residual_s` で照合しつつ単独水増しを拒否。保存 residual の
  丸め許容を絞り other_ratio 境界の改ざんを遮断（後に `5.5e-6` へ厳格化）。
  巨大な batch_distribution キーを整数変換例外なしで拒否し、壊れた
  stats_per_iteration entry を problems 化。条件 provider と実効 provider の
  クラス一致を検証（後に完全一致の記録済み不一致 issue を例外化）し、
  `missing_stage_stats` に `infer_calls=0` を追加（後に段時間・推論/失敗/
  エラー件数ゼロまで拡張）。`fixed_batch_dim` アンカーを run・stats entry
  まで拡張し、残る検証
  サブ分岐の孤立変異テストを追加。stale stats 全消去と README に
  `preprocess_total_s` と列挙キーを反映。
- Stage measurement round-ten fixes: `fixed_batch_dim` is recorded per
  payload/iteration and fixed-batch models validate effective batch against
  that fixed dimension instead of applied/64 limits (including >64 and
  unsupported fixed-dimension cases); provider/cell anchors and
  `effective.cell` key are mandatory with known-provider non-null class
  matching and unknown/null requiring unmeasured;
  `stats_per_iteration.coordinator_total_s` is validated against interval wall
  and coordinator state sum with matching list length;
  `failed_attempts.by_stage` stage keys/types are safely validated with
  sum == failed calls == batch failed total; batch-distribution keys/buckets/
  batch_hist equality/weighted-sum bounds are enforced; unmeasured reason
  exemptions require support conditions and other-ratio consistency uses a
  2e-6 rounding bound with recomputed threshold checking; reused stats clear
  all public per-run keys (halved, onnx_threads_*, stage/detail accumulators)
  and serial finally writes partial `failed_items`; mutation tests cover stack
  failure retries, actual split-retry/fixed-dimension payloads and branch
  preconditions.
- 段別計測の第10回レビュー修正: `fixed_batch_dim` を payload／反復に記録し、
  固定バッチモデルは applied／64 上限ではなく固定次元と effective.batch を
  照合（128 や非対応固定次元も受理）。provider／cell アンカーと
  `effective.cell` キーを必須化し、既知 provider は非 null・クラス一致、未知
  provider／null は未計測を要求。`stats_per_iteration.coordinator_total_s` を
  区間 wall・coordinator 状態合計・配列長で検証。`failed_attempts.by_stage`
  の段キー・型を安全に検証し、合計＝失敗回数＝失敗バッチ合計を照合。
  batch_distribution のキー・bucket・batch_hist 一致・加重和境界を検証。
  未計測理由の免除に裏付け条件を付け、other_ratio の再計算許容を 2e-6 に
  絞って再計算側でも境界判定。stats 再利用で halved・onnx_threads・段累計を
  含む公開 per-run キーを全リセットし、直列 finally で部分 failed_items を
  確定。stack 失敗再試行・実生成の分割再試行／固定次元・理由前提の変異テストを
  追加。
- Stage measurement round-eight supplementary follow-up: top `effective.batch`
  and `effective.workers` are taken from the representative iteration (not the
  last iteration), so runs whose effective values change between iterations
  validate consistently; `collect_tag_results` resets reused stats before
  `list(image_paths)` input validation; and streaming close with the stop
  checker already true uses `stream_stopped` even when sweep setup has not run,
  matching the next()-observed stop reason.
- 段別計測の第8回補足2修正: トップの `effective.batch`／`effective.workers` を
  最終反復ではなく代表反復の値から生成し、反復間で実効値が変わる run も整合
  検証。`collect_tag_results` は入力 `list()` 検証より前に再利用 stats を
  リセット。停止チェッカーが真のまま掃引セットアップ前に close しても
  `stream_stopped` として next() 観測時と同じ理由に統一。
- Stage measurement round-eight fixes: fixture must be an object with a
  mandatory non-negative integer `count`; every iteration's `files` count must
  match it and both form the preprocess-counts upper bound so deleting or
  inflating the count cannot widen it; preprocess counts are fixture-bounded
  while attempt-stage counts are cross-checked with
  `failed_attempts.infer_calls` / failure-stage attribution and
  `batch_distribution` (allowing split-retry counts to exceed fixture count);
  per-run reset keys now include
  `effective_batch`/`effective_workers`/`final_cap`/`failed_items`/`stream*`
  across serial, `collect_tag_results`, unsupported and entry-error paths;
  `raw_wall_s` upper bound uses the full-run `coordinator_total_s` so slow
  teardown remains valid; reason preconditions (`interval_incomplete`,
  `no_submission`, `other_ratio`, `residual`) and effective batch/provider/cell
  consistency are validated; and mutation tests cover top/iteration/
  representative positions independently with direct cancelled/dropped asserts.
- 段別計測の第8回レビュー修正: fixture を必須オブジェクトとし `count` を必須の
  非負整数化。各反復の `files` 件数と一致させ、双方を前処理 counts 上限として
  削除・水増しによる上限回避を防止。前処理件数は fixture 上限、試行段は
  `failed_attempts.infer_calls`・失敗段帰属・`batch_distribution` との恒等式で
  照合し、分割再試行で試行段が fixture 件数を超える正当 payload を許容。stats リセット対象に effective_batch/effective_workers/final_cap/
  failed_items/stream 系を追加し、直列・collect_tag_results・非対応モデル・
  入口エラー経路まで統一。`raw_wall_s` 上限は全体 `coordinator_total_s` 基準に
  して遅い teardown を許容。未計測理由ごとの前提と effective の batch／
  provider／cell 整合を検証。トップ／反復／代表の位置別変異テストと、停止掃引の
  cancelled 未生成・未配送件数の直接検証を追加。
- Stage measurement round-seven fixes: `measurement.workers` is validated
  against effective workers (`iteration.effective_workers` / top
  `effective.workers`) with the `1 <= effective <= min(applied, 16)` relation
  (unsupported models fixed at 1), so capped effective worker counts are valid
  while forged 999 values still fail; pending `stream_stopped` is preserved
  when a stopped streaming run is closed before cancelled sweep items are
  generated; stage counts are required (exact key set, decode/resize/normalize
  equality and preprocess-only fixture-count bound) and schema v4 documents
  that older payloads must be regenerated (no backfill migration); null `other_ratio_check_applies`, provider
  mismatches, null/unknown unmeasured reasons and open measured intervals are
  rejected; the 5 % `other` boundary uses the rounded stored ratio; `raw_wall_s`
  bounds are explicit; mutation tests isolate top/iteration/representative
  objects; and reused stats are reset on serial, streaming, unstarted-close and
  input-error paths with non-string keys preserved and submitted-without-collect
  `preprocess_wall_s` defined to teardown.
- 段別計測の第7回レビュー修正: `measurement.workers` を実効 workers
  （`iteration.effective_workers` / トップ `effective.workers`）と照合し、
  `1 <= effective <= min(applied, 16)`（非対応モデルは 1）の関係を検証。
  実効値が上限で丸められた正当な payload を通しつつ 999 捏造は拒否。
  cancelled 掃引生成前に close した停止ストリーミングでも保留中の
  `stream_stopped` を保持。段件数 counts を必須化（キー集合・
  decode/resize/normalize 一致・fixture 件数上限）し、スキーマ v4 で旧
  payload は再生成のみで、補完移行は非対応と明記。
  `other_ratio_check_applies=null`、provider 不一致、null／未知の未計測理由、
  未閉区間の計測済み扱いを拒否。5% other 境界は丸め後記録値で統一。
  `raw_wall_s` の上下限を明示。変異テストはトップ／反復／代表を独立
  オブジェクト化し、直列・ストリーミング・未開始 close・入力型エラー経路でも
  stats をリセットし、非文字列キーを保持し、投入後未回収の
  `preprocess_wall_s` を teardown までのスパンに定義。
- Stage measurement round-six fixes: streaming close/break/islice completion
  paths finalize a fully delivered interval as normal (and preserve stop/error
  reasons when cancelled/error items were actually produced); stop with all
  remaining results ready as success is normal while pre-submission stop/error
  stays `no_submission`; `measurement.workers` is checked against
  `applied_condition.workers`; the 50 ms boundary uses rounded wall
  consistently; reused stats reset `preprocess_wall_s` and stale
  `pixel_budget*` keys; schema validation requires `condition_model` requested
  match, `run.contract.condition`, `interval_closed` and
  `other_ratio_check_applies`, enforces unmeasured when the interval is not
  closed, tightens stage tolerances and applies them to unmeasured payloads;
  `raw_wall_s` is recorded and validated while representative selection uses
  the interval wall; `coordinator_postprocess_s` is documented as the
  whole-run postprocess total.
- 段別計測の第6回レビュー修正: ストリーミングの close／break／islice 完了経路でも
  全件配送済みなら正常完了として区間を閉じ、停止・errorize は実際に
  cancelled／error を生成した場合のみ理由を保持。残件が全て success で配送待ちの
  停止は正常完了、投入前の停止・error は `no_submission` を維持。
  `measurement.workers` を `applied_condition.workers` と照合。50ms 境界は
  丸め後 wall で統一。stats 再利用時に `preprocess_wall_s` と古い
  `pixel_budget*` をリセット。スキーマ検証で `condition_model` の要求値一致、
  `run.contract.condition`、`interval_closed`、`other_ratio_check_applies` を
  必須化し、未閉区間の未計測整合、段許容差の厳格化と未計測時の照合を追加。
  `raw_wall_s` を記録・検証し、代表選択は区間 wall 基準と文書化。
  `coordinator_postprocess_s` は全体会計であることを明記。
- Stage measurement round-five fixes: streaming stop/errorize sweeps close the
  interval as unmeasured with explicit reasons while normal completion stays
  judged; consumer time between streaming yields is documented as included in
  `other` symmetrically (including the last item); `coordinator_<state>_s` and
  `coordinator_unmeasured_reason` are always written per run so reused stats
  dicts cannot retain stale state; `CoordinatorClock` itself reports
  `no_submission` consistently; `other_ratio_check_applies` is derived from
  `wall_s`; whole-run and interval overflow flags are separated and
  `full_accounting` has no misleading threshold block; the uninstrumented
  `raw_scores` fallback is unmeasured with a documented reason; ratios use
  rounded wall/state values; schema validation checks canonical representative
  selection, top/representative/iteration consistency, stage/residual/ratio
  accounting, contract fingerprints and requested/applied condition records;
  the 50 ms exemption is documented as applying only to `other_ratio`; and
  resume schema validation runs before the benchmark starts.
- 段別計測の第5回レビュー修正: ストリーミングの停止・errorize 掃引は理由付きで
  未計測にし、正常完了は判定を維持。yield 間の消費者時間は最終件も含めて `other`
  に含める定義として文書化。`coordinator_<state>_s` と
  `coordinator_unmeasured_reason` を毎回明示的に上書きして再利用時の前回値を
  排除し、`CoordinatorClock` 単体でも `no_submission` を一致させる。
  `other_ratio_check_applies` は `wall_s` から導出し、全体と区間の overflow を
  分離して `full_accounting` から紛らわしい閾値ブロックを除去。未計装の
  `raw_scores` フォールバックは文書化した理由で未計測化。比率は丸め後の
  wall/state 値から計算し、スキーマ検証は代表値の正準一致・選択再計算・
  トップ／代表／反復の整合・段／残差／比率の照合・contract 指紋必須・
  要求／適用条件の検証を追加。50ms 免除は `other_ratio` のみと文書化し、
  resume のスキーマ検証をベンチ実行前に移動。
- Stage measurement review fixes: streaming runs close the interval on the
  last delivered item; interval unmeasured decisions no longer inherit
  whole-run `other`/residual reasons (whole-run accounting is published under
  `full_accounting`); runs with no submission are unmeasured with
  `no_submission`; result schema validation rejects inconsistent ratios,
  thresholds, fingerprints, NaN/Inf and broken run/iteration/representative
  shapes; CLI resume/compare inputs validate the schema; requested and applied
  batch/workers are both recorded and `plan` deduplicates collapsed conditions;
  reused stats dicts diff every stage key; the second indicator includes decode;
  exclusive inference excludes delivery/finalisation/log/progress; the 50 ms
  ratio boundary and even-count representative rule are documented and tested;
  interval tolerance is unified to `max(1 %, 100 µs)`; reclassification overflow
  becomes unmeasured; unmeasured runs keep observed subset/queue values; and
  invalid batch/workers/fixture counts are rejected.
- 段別計測のレビュー修正: ストリーミングは最後の配送で区間を閉じ、区間の未計測判定が
  全体の other／残差理由を引き継がないよう全体会計を `full_accounting` に分離。
  投入なしは `no_submission` で未計測。結果スキーマ検証は比率・閾値・指紋の不一致、
  NaN/Inf、run／反復／代表値の形状崩れを拒否し、CLI の resume／compare 入力にも
  適用。要求値と適用値の batch/workers を両方記録し、plan は縮小で重複した条件を
  排除して明示。stats dict 再利用時は全段別キーを差分化し、第二指標に decode を
  含め、排他 inference から配送・最終処分・ログ・進捗を除外。50ms 境界と偶数反復の
  代表値規則を文書化・テスト化し、区間許容を `max(1%, 100µs)` に統一。付け替え量が
  実測を超えた場合は未計測とし、未計測でも観測済みの内数・キュー深度を保持。
  不正な batch/workers/fixture 件数はエラーにする。
- Stage measurement for M1 fixed: coordinator states now include postprocess as
  an exclusive state; decode/resize/normalize, stack/session.run and
  activation/selection substage timings are recorded; the measurement interval
  is first submission to last result with wall-clock ratio and worker-adjusted
  second indicator; `other > 5 %` marks a measurement unmeasured without
  judging; result JSONs record fingerprints, environment summary, batch
  distribution, queue depth, head-blocked time, failed-attempt attribution and
  the representative-value definition; schema validation exits non-zero on
  missing keys or interval-sum mismatch beyond 1 %; sweep conditions are
  bounded by fixture count and batch size.
- M1 の段別計測を修正: コーディネータの排他状態に後処理を追加し、
  デコード／縮小／正規化、stack／session.run、活性化／選別の段内訳を記録。
  計測区間を最初の投入から最後の結果確定までとし、壁時計比とワーカー数で
  調整した第二指標を併記。`other > 5%` は判定せず未計測とし、結果 JSON に
  条件・fixture 指紋、環境要約、バッチ分布、キュー深度、先頭ブロック時間、
  失敗試行の帰属、代表値定義を記録。必須キー欠落・区間合計の 1% 超不一致は
  非ゼロ終了。掃引条件は枚数とバッチで上限を制限する。
- Florence-2 captioner edge hardening: `CaptionerConfig` exposes `tasks` as a
  read-only mapping and is hashable; diagnostics bound dynamic exception type
  names, broken exception stringification and preprocessor log messages and
  open the preprocessor config in binary mode; static negative dimensions are
  rejected even at otherwise unconstrained positions; generated token ids are
  validated before reuse and invalid logits shapes are reported as
  `ImportError`; invalid roots return a bounded error result instead of
  raising; manifest entries that exist but are not regular files are reported
  as `error`; direct constructor argument types are validated and a tokenizer
  path sharing a role file path or inode is rejected.
- Florence-2 captioner follow-up hardening: ONNX Runtime completion checks
  never leak attribute exceptions and pin non-module duck-typed adoption;
  tokenizer vocabulary size is capped at 10,000,000 with bounded large-int
  diagnostics and inode identity is skipped when `st_ino == 0`; all direct
  argument type checks run before dependency checks, PathLike values returning
  bytes and empty roots are rejected, and falsey callable `get_string` is
  retained; diagnostics bound exception type-name retrieval, bounded-prefix
  truncation scanning and `get_string`-derived text/logs; static checks cover
  the three session outputs, dynamic/positive sequence rules and exact dynamic
  logits shape `(1, 1, vocab)`; `CaptionerConfig` hash covers validated fields
  only; tokenizer files are read through non-blocking open/`fstat`/bytes with
  `from_buffer` when available to close the FIFO swap.
- Florence-2 captioner の境界強化: `CaptionerConfig` の `tasks` を読み取り専用
  として公開しハッシュ可能にした（hash は検証済みフィールドのみ）。診断は動的な
  例外型名・壊れた例外文字列化・`get_string` 由来文字列・preprocessor ログも
  有界化し、表示名の切り詰めは入力全体を走査せず上限までで止め、preprocessor
  設定をバイナリモードで開く。静的な負次元は制約の無い位置でも拒否し、3 セッション
  の出力契約・可変長 sequence の固定/0 拒否・動的 logits の `(1, 1, vocab)` 完全
  一致を検証し、生成トークン ID は再利用前に検証して不正な logits 形状は
  `ImportError` で報告する。語彙サイズに上限を設け巨大 int の診断整形を有界化し、
  `st_ino==0` では inode 同一判定を行わない。不正なルートは例外を投げず有界な
  error 結果で返し、manifest 上で存在する非通常ファイルは `error` として報告する。
  直接構築の全引数型を依存確認より前に検証し、bytes を返す PathLike・空ルートを
  拒否し、falsey な callable `get_string` を保持する。役割ファイルとパスまたは
  inode を共有する tokenizer パスを拒否し、tokenizer は非ブロッキング open と
  `fstat`・バイト読み取り・`from_buffer` で stat→open の FIFO 差し替えを閉じる。
  ONNX Runtime 完成判定は属性取得の例外を漏らさず、非モジュールのダックタイピング
  採用をテストで固定する。

## [0.4.0] - 2026-12-19

### Added

- Per-model batch upper bound: `model_config.json` may declare
  `inference.max_batch` as a positive integer (all provider classes) or an
  object mapping the provider classes `gpu` / `cpu` to positive integers. It is
  carried as `InferenceConfig.max_batch` (normalized tuple) and accepted by
  `resolve_batch_workers(..., max_batch=None)`; configs without the key behave
  exactly as before. Omitting the key means no cap; an explicit `null` is
  invalid (`unsupported_reason`), an empty object `{}` is accepted as no cap,
  and a one-class map caps only that class. The README documents a declaration
  example whose limits are batch 2 for the GPU class (measured on CUDA, not a
  DirectML-verified limit) and batch 1 for CPU.
- Validation of `inference.resampling`: the allowed names are exactly the
  `resampling_filter` table (`nearest` / `bilinear` / `bicubic` / `lanczos` /
  `box` / `hamming`; case and surrounding whitespace are normalized for the
  check, and valid values are still stored as written). An unknown value,
  `null`, an empty string or a non-string is reported through
  `unsupported_reason` instead of silently falling back to `lanczos` (see
  Breaking). Configs using one of the six allowed names, or omitting the key,
  are unaffected.
- README: a model × provider verification table (DirectML and small-VRAM
  behaviour unverified; CPU fallback speed and RSS guidance), the compatibility
  statement that adding a model is non-breaking with immutable published model
  IDs, and the note that CI has a synthetic ONNX fixture gate but no real-model
  golden gate.
- Florence-2 captioner support in the library: `build_captioner` /
  `CaptionerBuildResult` / `CaptionerConfig` / `build_captioner_config` /
  `Florence2Captioner` (with `generate`), moving the captioner implementation
  from the application's `caption_core.py`. Provider is CPU only
  (`CPUExecutionProvider`); the four ONNX files and tokenizer are resolved from
  the manifest `network.files` (multiple ONNX roles with the existing
  fixed-layout fallback), config validation and the KV-cache decoder contract
  are preserved, and image loops / file writes / stop UI stay in the caller.
  Existing tagger models, defaults, display order and the `build_tagger`
  contract are unchanged (`build_tagger` still rejects a captioner entry as
  `unsupported`).
- Optional `captioner` extra (`tokenizers==0.23.1`); base dependencies are
  unchanged and importing the package loads neither `tokenizers` nor ONNX
  Runtime. Synthetic four-ONNX + minimal-tokenizer fixture tests cover captioner
  construction and generation (no real-model golden gate in CI);
  library-responsibility captioner tests from the application are migrated.
- README: bilingual captioner section and provider table row (CPU supported;
  CUDA reference measurement about 1.6× slower, about 1.7 GB more VRAM,
  different caption text, many Memcpy warnings; DirectML unverified), and the
  Usage example no longer describes a captioner config as an unusable tagger.
- Florence-2 captioner をライブラリへ受け入れ: `build_captioner` /
  `CaptionerBuildResult` / `CaptionerConfig` / `build_captioner_config` /
  `Florence2Captioner`（`generate`）を追加し、アプリ側 `caption_core.py` の
  captioner 実装を移した。provider は CPU のみ（`CPUExecutionProvider`）で、
  4 つの ONNX と tokenizer は manifest の `network.files` から解決（複数 ONNX
  の役割解決と従来固定配置へのフォールバック）、設定検証と KV-cache デコード
  契約は維持し、画像列の反復・ファイル書き込み・停止 UI は利用側に残す。既存
  tagger モデルの挙動・既定・表示順と `build_tagger` の契約は不変（captioner
  エントリは従来どおり `unsupported`）。
- `captioner` optional extra（`tokenizers==0.23.1`）を追加。本体依存は増やさず、
  パッケージ import 時に `tokenizers` も ONNX Runtime も読み込まない。合成
  4 ONNX＋極小 tokenizer の fixture テストで captioner の構築・実行経路を検証し
  （CI に実モデル golden ゲートは無し）、アプリ側のライブラリ責務分 caption
  テストを移行した。
- README に英日併記の captioner 節と provider 対応表の行（CPU 対応、CUDA 実測
  参考: 約 1.6 倍遅い / VRAM 約 1.7 GB 増 / caption 内容が CPU と異なる /
  Memcpy 警告多数、DirectML 未検証）を追加し、Usage 例の captioner 表記不整合を
  修正した。

### Changed

- When a model declares `inference.max_batch`, both the automatic batch value
  and an explicit `batch_setting` are clamped to that cap (a request above the
  cap uses the cap instead of being rejected); `effective_batch` and
  `stats["final_cap"]` reflect the value after the declared cap (it can drop
  further when an inference failure halves the cap) and `stats["batch_hist"]`
  records the batch sizes actually inferred. Existing models without the key
  and fixed-ONNX-batch models are unchanged.

### Breaking

- `inference.resampling`: a manifest value outside the allowed enumeration
  (`nearest` / `bilinear` / `bicubic` / `lanczos` / `box` / `hamming`) —
  including an unknown name, `null`, an empty string or a non-string — was
  previously accepted and silently treated as `lanczos`; the model is now
  reported as unsupported through `unsupported_reason`
  (`inference.resampling が未知の値です`). Existing manifests without the key
  and manifests using one of the allowed names (any letter case or surrounding
  whitespace) are unchanged. To migrate, set `inference.resampling` to one of
  the six allowed names, or remove the key to keep the `lanczos` default.

### Fixed

- Florence-2 captioner hardening: captioner construction now prepares ONNX
  Runtime before importing it (CPU restore of a swapped core unless a
  DirectML/CUDA preparation already happened) and accepts `base_dir`;
  `build_captioner` validates consumed manifest settings with `ValueError`
  (`unsupported` result), resolves ONNX roles only from `.onnx` basenames with
  default-name preference and explicit ambiguity errors, prefers root-level
  `tokenizer.json`, reports missing dependency names and the
  `tagger_engine[captioner]` extra in `ImportError`, keeps `entry` and
  `model_dir` for failures after the entry is resolved, and parses the tokenizer
  before loading the four ONNX sessions. `Florence2Captioner`'s constructor and
  `CaptionerConfig` fields are part of the documented and tested Layer A
  surface. README (English and Japanese), package metadata and the bundled
  README extras list are aligned, and the Japanese captioner example now loads
  an image and derives the prompt like the English one. Concurrent `generate`
  calls on one captioner instance are documented as not guaranteed.
- Florence-2 captioner の強化: captioner 構築時に ONNX Runtime を import する前
  へ準備を行うようにし（DirectML/CUDA 向けの準備が無ければ CPU コアへ復元）、
  `base_dir` を受け取るようにした。`build_captioner` は消費する manifest 設定を
  `ValueError`（結果は `unsupported`）で検証し、ONNX 役割は `.onnx` basename の
  みから既定名優先・曖昧さ明示エラーで解決し、tokenizer は直下の
  `tokenizer.json` を優先する。依存不足の `ImportError` には不足依存名と
  `tagger_engine[captioner]` extra を含め、エントリ確定後の失敗では `entry` と
  `model_dir` を保持し、tokenizer を 4 つの ONNX セッションより先に解析する。
  `Florence2Captioner` コンストラクタと `CaptionerConfig` フィールドは層A の
  文書化・テスト対象に含めた。README（英日）・パッケージメタデータ・同梱
  README の extras 列挙を合わせ、日本語の captioner 例も英語例と同じく画像を
  読み込んで prompt を求める形にした。同一 captioner インスタンスの並行
  `generate` 呼び出しが保証外であることを明記した。
- Florence-2 captioner follow-up hardening: ONNX role resolution excludes
  basenames containing two or more role names and rejects a file selected for
  two roles; captioner construction reuses an existing runtime preparation
  without calling `prepare_runtime` again (including across different
  `base_dir` values), including CPU-prepared state; `CaptionerConfig` validates
  directly constructed values, `model_files` rejects unknown role keys, the
  `captioner` manifest block must be an object, `d_model` is validated even with
  `decoder_head_dim`, `tasks` must be an object when present, normalize values
  are checked after float32 conversion, token ids are bounded to signed 64-bit
  range, decoder session input/output names are checked against `decoder_layers`
  at construction, and missing/import-failed `onnxruntime` reasons name the
  pinned provider extras or preserve the original import error. README (English
  and Japanese) documents the rules, including `device="auto"` DirectML order
  and defined example variables.
- Florence-2 captioner の追加強化: ONNX 役割解決で複数役割名を含む basename を
  候補から外し、同一ファイルが 2 役割に選ばれた場合も拒否した。captioner 構築は
  既存のランタイム準備（CPU 準備済みを含む）があれば別 `base_dir` でも
  `prepare_runtime` を再実行せず再利用する。`CaptionerConfig` は直接構築時も
  値を検証し、`model_files` の未知キーを拒否し、manifest の `captioner` 節は
  dict 必須、`d_model` は `decoder_head_dim` 併記時も検証、`tasks` はある場合に
  dict 必須、normalize は float32 変換後も検証、token id は符号付き 64-bit 範囲に
  制限し、decoder セッションの入出力名を構築時に `decoder_layers` と照合する。
  依存不足/import 失敗の `onnxruntime` reason は固定版 provider extra の案内か
  元の import 例外を残す。英日 README に規則と `device="auto"` の DirectML 順序、
  例の変数定義を反映した。
- Florence-2 captioner hardening follow-up: decoder KV layer indices are
  compared against `decoder_layers` in both directions (extra and missing
  layers are errors, diagnostics are capped for huge values); runtime
  preparation success is tracked internally so a successful CPU preparation
  (including device-omitted) is reused across `base_dir` while a failed
  preparation is retried and aborts construction with the preparation failure
  reason; `d_model` / `decoder_head_dim` must agree when both are set
  and explicit nulls are rejected; `model_files` rejects duplicate resolved
  paths and all four sessions' required input names are checked at
  construction; installed-but-broken `tokenizers` preserves the original
  import error instead of suggesting the extra; empty task prompts, token ids
  outside the parsed tokenizer vocabulary, zero-token generated prompts and
  unknown direct `CaptionerConfig.resampling` values are rejected. README
  (English and Japanese) and tests are updated.
- Florence-2 captioner の更なる強化: decoder の KV 層インデックスを
  `decoder_layers` と両方向で照合し（余分・欠落を error、巨大値でも診断を短縮）、
  ランタイム準備の成功を内部状態で記録して `device` 省略の CPU 準備も成功と
  して別 `base_dir` で再利用し、失敗した準備は再試行して失敗理由付きで構築を
  中止する。`d_model` と `decoder_head_dim` の併記時は一致を要求し明示
  null を拒否、`model_files` の同一解決先重複を拒否し 4 セッション全ての必須
  入力名を構築時に照合、導入済み破損 `tokenizers` は元の import 例外を保持し、
  空 task prompt・語彙外 token id・0 トークン生成 prompt・直接構築の未知
  `resampling` を拒否する。英日 README とテストを更新した。
- Florence-2 captioner hardening round 4: a GPU-unavailable preparation that
  safely restored the core is reused by captioner construction without
  overwriting the caller's device selection or failure reason, while an
  unknown/unsafe core failure is still retried; a preparation that leaves the
  core known-safe clears the ONNX Runtime import-failure cache; decoder KV
  layer names must use canonical ASCII decimal indices (no leading zeros, at
  most 6 digits) and malformed names are diagnostic errors; `preprocessor_config.json`
  is read with a 64 KiB limit and any parse failure (including deep nesting and
  long integer literals) falls back to `bilinear`; consumed numeric fields get
  practical upper bounds and unknown keys in the manifest `captioner` block are
  rejected; ambiguous candidate errors are capped; the resampling name table is
  imported from the core definition; tokenizer lazy attribute/from_file failures
  and non-`ImportError` ONNX Runtime import failures preserve their original
  error; zero-token prompts are rejected before the vision encoder runs; the
  session input check is documented as required-name presence (extra inputs are
  not rejected). English/Japanese README and tests are updated.
- Florence-2 captioner の第4回強化: GPU 未整備でコア復元済みの安全な準備失敗は
  captioner 構築で再利用し利用側の device 選択と失敗理由を保持し、コア状態不明の
  失敗のみ再試行する。コアが安全な状態に戻る準備は ONNX Runtime の import 失敗
  キャッシュを解除する。decoder KV 層名は正規の ASCII 10進表記（先行ゼロなし・6桁
  以下）を要求し不正名は診断エラーにし、`preprocessor_config.json` は 64 KiB 上限
  で読み解析不能（深いネスト・長い整数リテラルを含む）は `bilinear` にフォール
  バックする。消費する数値フィールドに実用上限を設け、manifest の `captioner` 節
  の未知キーを拒否し、曖昧候補の error を上限化し、resampling 名は core の単一
  定義を import する。tokenizer の遅延属性/from_file 失敗と `ImportError` 以外の
  ONNX Runtime import 失敗も元のエラーを保持し、0 トークン prompt は vision
  encoder 実行前に拒否する。セッション入力検証は必須名の存在確認（余剰入力は
  拒否しない）として明記した。英日 README とテストを更新した。
- Florence-2 captioner hardening round 5: GPU-selection identity and failure
  reason are preserved across captioner CPU retries after unsafe GPU
  preparation failures (mirror/capi/pending-uninstall); ONNX Runtime loading
  adopts an already-imported `sys.modules` module and retries after external
  repair instead of caching failure permanently; `preprocessor_config.json`
  must be a regular file and is read with a real 64 KiB cap (cap+1 bytes);
  internal runtime-preparation state helpers are private; decoder output-only
  noncanonical KV names are covered; comparable static shape/type contracts
  are checked (symbolic dims skipped); combined decoder limits and
  normalization quotient finiteness for x in [0,1] are enforced; error name
  diagnostics are truncated and capped including `model_files`; invalid
  `tokenizer.from_file` results/exceptions are normalized to `ImportError` and
  non-string/blank prompts are rejected before image preprocessing.
  English/Japanese README and tests are updated.
- Florence-2 captioner の第5回強化: mirror/capi/保留アンインストール等のコア安全でない
  GPU 準備失敗後に captioner が CPU 再準備しても、GPU の device/種別選択と失敗理由を
  退避・復元して保持する; ONNX Runtime ローダーは `sys.modules` に既にあるモジュールを
  採用し、外部修復後の import を再試行して失敗を恒久キャッシュしない;
  `preprocessor_config.json` は通常ファイル必須で実読込 64 KiB 上限（cap+1 バイト）;
  ランタイム準備状態ヘルパーは私有化; decoder 出力側のみの非正規 KV 名をテスト固定;
  比較可能な静的 shape/type 契約を照合（symbolic は素通し）; decoder の組合せ上限と
  x∈[0,1] の正規化商の有限性を検証; `model_files` を含むエラー診断の名前を切り詰め
  件数上限化; 不正な `tokenizer.from_file` 戻り値・例外を `ImportError` に正規化し、
  非文字列・空 prompt を画像前処理前に拒否する。英日 README とテストを更新した。
- Florence-2 captioner hardening round 6: ONNX Runtime import adopts only a
  complete module from `sys.modules` (partial modules go through normal import
  and are never cached; repair is retried); device-omitted implicit-auto
  selection is preserved across captioner CPU preparation; diagnostics are
  bounded and single-line across unknown model ids/types, paths, exception
  text, control characters and list entries; static shape/type checks cover
  hidden dimensions, static logits vocabulary size, empty shape lists (rank 0)
  and static negative dimensions with independent mismatch tests; tokenizer
  encode/decode results are validated with normalized `ImportError`; the
  preprocessor config read uses `O_NONBLOCK` + `fstat` and duplicate role files
  are detected by path and `(st_dev, st_ino)` hardlinks; direct construction
  requires a `CaptionerConfig` with a `Path` model_dir, rejects non-regular
  model/tokenizer files, clamps direct threads, validates config argument
  types, and the bundled README now documents lazy ONNX Runtime import.
  English/Japanese README and tests are updated.
- Florence-2 captioner の第6回強化: ONNX Runtime import は `sys.modules` の
  完成モジュールだけを採用し（部分初期化は通常 import に倒してキャッシュせず、
  修復後は再試行）、`device` 省略の暗黙 auto 選択を captioner の CPU 準備後も保持
  する。診断は unknown model id/type・パス・例外文・制御文字・一覧項目まで
  単一行かつ有界化し、静的 shape/type 照合は hidden 次元・静的 logits 語彙
  サイズ・空 shape（rank 0）・静的負次元まで対象にして独立テストで固定する。
  tokenizer の encode/decode 戻り値を検証して `ImportError` に正規化し、
  preprocessor_config の読み込みは `O_NONBLOCK` + `fstat`、役割ファイル重複は
  パスと `(st_dev, st_ino)` hardlink の両方で検出する。直接構築は
  `CaptionerConfig` と `Path` の model_dir を必須にし、非通常モデル/tokenizer
  ファイルを拒否し、直接指定スレッドをクランプし、config 引数型を検証する。
  同梱 README の ONNX Runtime 遅延 import 記述も整合させ、英日 README とテストを
  更新した。

## [0.3.0] - 2026-12-15

### Added

- S0 measurement infrastructure: `tagger_engine/measure.py` fixes the definitions
  (exclusive coordinator states and their JSON keys, histogram shapes, per-stage
  timing with counts/averages/maxima, three-valued provider identity with mixing
  detection, resume keys and condition fingerprints, the legacy comparison
  contract, and the time-budget estimate) and `tagger_engine/bench.py` (`python -m tagger_engine.bench`) measures
  the engine through the public API (`run` / `compare` / `plan`) with fixture and
  environment metadata, legacy JSON input/output, resume refusal and a budget
  gate.
- Pipeline stats now record `coordinator_<state>_s`, `coordinator_total_s`,
  `head_blocked_s`, `budget_wait_s`, `queue_depth_max`, `batch_hist`,
  `shape_hist`, `infer_calls` and `infer_failed_calls`; `infer_prepared` records
  the stage breakdown and `inference_s` / `postprocess_s` once (the coordinator no
  longer adds them, removing a double count), including partial times for failed
  attempts.
- Provisional S2 pixel budget: a two-stage preparation entry
  (`OnnxTagger.probe_one` / `OnnxTagger.prepare_probed`), a coordinator-owned
  memory budget acquired in submission order and released on completion, error,
  stop and cancel, single-item oversize execution, and a header-probe failure
  that becomes a `load` error with stringified error text only.
- Streaming API: `iter_tag_results` returns one `StreamItem` per input in
  completion order (input order is not guaranteed) from a sized sequence,
  sharing the ordered pipeline's core (eligibility, preparation pool, pixel
  budget, one inference attempt per batch including the split retry) and
  differing only in batch formation, flush, delivery order and the stop/close
  sweep. Each index is yielded exactly once; a stop yields the rest as
  `cancelled`, while `close()` / `break` stops submission, waits for running
  preparations, tears down and drops the rest. `raw_scores=True` returns the
  float64 score row from the same inference (never a second run), the no-write
  entry has no ASK/write/accounting hooks, and `stats` is finalised up to the
  items actually returned (`stream_yielded` / `stream_errors` /
  `stream_cancelled` / `stream_dropped`). `onnx_threads_setting` never rebuilds
  the session and a mismatch with the constructed tagger is recorded.
  `duplicate_output_indices` exposes duplicate-output detection as a pure
  function separated from the write hook.
- Bench streaming entry: `python -m tagger_engine.bench run --stream` measures a
  condition through `iter_tag_results` (recording `first_item_s`,
  `stream_yielded`, `stream_dropped` and `condition.mode`); the mode is never
  resumed across batch and streaming payloads.
- `OnnxTagger.infer_prepared_with_scores` runs one inference and returns both
  the `TagResult` list and the `infer_prepared_scores` rows (float64 copy).

### Fixed

- Runtime preparation no longer succeeds silently when only a `.bak` is left
  behind: a backup whose original cannot be verified is reported, and deferred
  cleanup that finds a marker-listed `capi/` file (other than a provider DLL
  that was merely copied in) missing with an unusable backup keeps the backup (it
  may be the only copy), skips the degraded reason for added-only components, and
  joins the degraded reasons instead of overwriting them with the last one (an
  I/O failure of the cleanup step itself still replaces them with its retry
  message). The reporting split is: targets inside
  the base set (required `capi/` files, manifest `capi/` entries, leftover
  records) report a `.bak` without a usable stamp; outside that base set a
  stray `.bak` is reported as residue (`runtime_residue_notes()`) without
  blocking the verified restore, and provider DLLs that were merely copied in
  are exempt only in that outside-base-set case. `DirectML.dll` is not copied
  into `capi/`, so a `.bak` next to it is never a restore target and can keep
  being reported.
- A restore interrupted by an I/O error now says that the remaining swapped
  files are left in place and retried on a later launch that still reaches the
  restore path (`device=cpu`, `cuda`, or an unready kind) with onnxruntime not
  yet loaded; a DirectML-ready launch does not run the restore, and a persistent
  I/O failure is reported again instead of completing.
- `gpu_runtime_ready()` without a provider accepts a complete kinds-only
  manifest (one valid kind is enough) instead of reporting "not ready", and the
  kind the readiness decision picks is the same kind handed to
  `prepare_runtime` / `preload_gpu_dlls`: both follow the manifest declaration
  order (top-level `kind` first, then the `kinds` order), so a `kind=cuda`
  manifest whose `kinds` list starts with a complete DirectML entry no longer
  mirrors DirectML and then preloads CUDA.
- Aliased per-category caps (string name together with an enum / int slot for
  the same category) now resolve deterministically to the enum / int value,
  matching how thresholds already behaved.
- Restoring a DirectML `SessionOptions` object removes the attributes the engine
  had to add, so a duck-typed options object is returned to its original shape
  (real ORT `SessionOptions` always has both fields and is unchanged).
- Version ownership and provider identity now fail closed: every pinned version
  (NumPy / Pillow / ONNX Runtime) must be present on both sides of a legacy
  comparison, a legacy payload with a null or unknown `provider` is rejected, a
  missing `scores` block or a differing `status` is no longer counted as a
  match, and an execution provider the engine does not recognise keeps a
  session out of every measurement cell.
- Bench runs no longer write artefacts on failure: payload and legacy JSON are
  saved only after the success check, which now looks at every iteration (not
  only the last) and rejects an unstable self-agreement (< 0.95) even without
  `--legacy`, so a failing run cannot become the next baseline.
- The fixture fingerprint is taken against the scanned fixture root (reordering
  same-named files between subdirectories is detected), and files outside the
  root keep their full path in the results instead of collapsing to a basename.
- The tag-CSV fingerprint follows the file `build_tagger` actually loads
  (`model_config.json`'s `tags_csv.file_name`, including custom names), and the
  model-config fingerprint hashes the config content, so a relocated config is
  still compared.
- The time-budget plan applies the fixed cost when deciding whether to reduce
  iterations, and divides the warm-up estimate by the worker count.
- The pixel-budget leak check covers both a finished decode whose release was
  skipped and a release call that never happened, and a stop only releases the
  budget of futures it actually cancelled (a running decode keeps its
  reservation until teardown). Wait-window subsets (`head_blocked_s`,
  `budget_wait_s`) are recorded even when collection raises, and
  `coordinator_postprocess_s` is the current run's delta so reusing a stats dict
  cannot mix runs.
- The pipeline entry check now binds the call signatures exactly as the pipeline
  calls them (`prepare_one`, `infer_prepared_scores` with one positional
  argument, `infer_prepared` with `thresholds` / `max_tags` / `stats`
  keywords), so zero-argument, keyword-only-required, partially-parameterised
  and signature-less taggers fail loudly instead of silently taking the serial
  path.

- The engine bench now applies the condition it records: `--onnx-threads` is
  passed to tagger construction and to the batch API (it was only fingerprinted),
  so different thread counts are different measurements.
- Provider identity is three-valued and unknown values get no cell instead of
  being counted as CPU. A normal `[GPU, CPU]` episode chain is no longer treated
  as mixed execution (that hid every GPU measurement), while an effective CPU
  with a GPU listed, two GPU classes, or a disagreement between the tagger's
  effective provider and the session's first provider still are. `--provider
  auto` no longer reports a false mismatch.
- Header probing and fixture metadata treat Pillow's `DecompressionBombError`
  as a single `load` error (it is not an `OSError`), so one oversized image does
  not abort the batch; header failures are classified as `corrupt` like other
  load errors.
- The coordinator subset timers are measured over the wait window (`head_blocked`
  is no longer recorded before the wait starts, `budget_wait` stays inside the
  wait), post-processing is reported as a subset of the inference state instead
  of a state that is always zero, partial-flush inference is counted as
  inference, and a stage that fails keeps the time it spent.
- Pixel-budget leaks are measured before the teardown safety release, so a
  missing release path shows up as `pixel_budget_leaked_bytes` instead of always
  reading 0.
- The pipeline entry check validates the signatures too (`infer_prepared` must
  accept `stats`), so a partially compatible tagger fails loudly instead of
  silently taking the serial path.
- Legacy comparison fails closed: score differences are counted even when the
  tag set matches, status differences are recorded, zero comparable files means
  unmeasured, a missing environment block makes the versions unverifiable, and
  `compare` / `run --legacy` exit non-zero unless the contract holds and the
  agreement meets the gate. `run --legacy` now actually performs the comparison.
- Fixture fingerprints include file content (so a replaced file or a moved
  fixture is detected), results are keyed by relative path (same-named files in
  different directories no longer overwrite each other), and Linux physical cores
  are counted per package instead of per logical CPU block.
- The bench records the real `session_create_s`, the session provider list and
  the tag-CSV fingerprint, counts the fixed time-budget cost once per run, and
  records the effective batch / workers plus per-iteration stats in the payload.
  `generated_by` now names the module that actually writes the payload.

### Changed

- The public API contract spells out the remaining details it left implicit:
  path arguments vs the callable default base directory, the single-eligible
  `auto` route and when the fallback reason is recorded or cleared, the
  preparation side effect of `resolve_providers()`, the CUDA session-failure
  reasons, per-phase fatal behaviour for `exists_fn` / `resolve_ask_fn`
  (eligibility, ASK flush, stop sweep), the progress throttling rule on both
  paths, `log_fn` / `localize` not being used by the serial path, the fatal
  scope (cleanup-time and construction-time failures), the unsupported-tagger
  pipeline mode (fixed-dimension batch, empty `ItemStatus.reason`, `final_cap`
  only with stats), the `mode` / `status` vocabularies (including that neither
  path rejects an unknown `mode`), the write-time re-check phase, the
  account-then-exception accounting of `write_fn`, `on_accounted` propagating
  any `BaseException`, the `errors` counting rule, and the single reason slot
  (a later reason overwrites the earlier one). The install example now shows the
  tag-plus-SHA pin the policy asks for.

- A tagger that has a callable `prepare_one` but is missing the rest of the
  pipeline interface now raises instead of silently falling back to the serial
  path (`prepare_one = None` stays an explicit opt-out).
- Dropped bench conditions are recorded as unmeasured (never silently excluded),
  and the workspace/editable state and commit are recorded with each payload.

## [0.2.1] - 2026-12-14

### Fixed

- Runtime preparation now restores the replaced `capi/` files (core,
  `onnxruntime_pybind11_state.pyd`, `onnxruntime_providers_shared.dll`, and any
  file the manifest declares for `capi/` or that carries a leftover record) from
  their version-stamped backups. All targets are validated first and nothing is
  replaced when any of them has a problem, so a stale backup cannot leave a
  half-restored set. Files that were merely copied in (provider DLLs) need no
  backup, and files that were never copied into `capi/` are not treated as
  swapped, so a second prepare no longer fails.
- Deferred uninstall cleanup never deletes the core, the Python binding or the
  shared DLL when no usable backup exists; when the file is our swapped copy it
  is kept, the leftover provenance is recorded and a degraded reason is
  reported (someone else's file is left untouched and only the stale backup is
  dropped).
- A DirectML `gpu_runtime/` manifest is only ready when
  `onnxruntime.dll`, `onnxruntime_pybind11_state.pyd`,
  `onnxruntime_providers_shared.dll` and `DirectML.dll` are all declared and
  present, and the first three are declared for `capi/` (otherwise nothing is
  mirrored and only the core would be swapped). The check uses the caller's
  requested kind, or the manifest's own `kind` when the caller omits it.
- `resolve_providers()` clears the fallback reason on entry, so `device="cpu"`
  and an `auto` call without onnxruntime no longer report a stale reason.

### Changed

- The README usage example and its note now state exactly what empty
  `thresholds` / `max_tags` (or omitting them) mean: per-category threshold
  `0.0` with the `1e-4` score floor, the `DEFAULT_TAG_OUTPUT_CAP` total, and
  the rule that per-category caps sum into the image-wide cap. A cap counts
  only when its key resolves to a category slot (exact lowercase category name,
  `TagCategory` member, or in-range integer slot); if none is recognised the
  image-wide cap stays `DEFAULT_TAG_OUTPUT_CAP` instead of collapsing.
- The stop contract now scopes `skipped_existing` on the pipeline path: an
  already-existing output keeps it only in `mode="skip"` or resolver-less
  `mode="ask"`, and is `cancelled` in every other mode; duplicates keep
  `skipped_duplicate` in any mode. The serial fallback classifies every
  remaining item — duplicates and existing outputs included — as `cancelled`.

## [0.2.0] - 2026-12-14

### Added

- DirectML sessions ask for a high-performance adapter first and fall back per
  candidate: `("DmlExecutionProvider", {"performance_preference":
  "high_performance"})`, then `("DmlExecutionProvider", {"device_id": 0})`, then
  the CPU session. A candidate counts as failed when creating the session raises
  or when `session.get_providers()[0]` is not `DmlExecutionProvider`, because an
  invalid adapter option makes ONNX Runtime run silently on the CPU.
- DirectML attempts force `enable_mem_pattern=False` and
  `execution_mode=ORT_SEQUENTIAL`; a caller-supplied `SessionOptions` object is
  only changed while the candidates are tried and is restored before returning,
  and the final CPU fallback uses the caller's original options.
- `last_runtime_fallback_reason()` keeps a route-level `auto` fallback reason
  when a DirectML candidate later succeeds, and the final CPU reason carries the
  last candidate failure's detail.
- `README.md` declares the public API contract: the guaranteed layer A names,
  the distribution-integration layer B names, the explicitly unguaranteed
  surface (including the `__all__` names kept "unguaranteed but importable"
  until the next breaking release), the behaviour contracts (no import side
  effects, per-hook exception handling, cancellation/threading semantics,
  multiprocess usage), the provider responsibilities, and the versioning and
  compatibility policy.
- `tests/test_public_api_contract.py` pins that declaration: the `__all__` name
  set, importability of every guaranteed name, the per-section README name
  lists (and that no name is listed under the wrong layer), callable tagger
  methods, `__version__` / `requires-python` / the ONNX Runtime pins against
  `pyproject.toml`, the `tagger_identity()` key set, and the entry-point
  signatures and defaults.
- `tagger_engine/__init__.py`'s module docstring now uses the same layer A /
  layer B / unguaranteed structure as the README.

### Changed

- Stopping a run now reports the items it cannot reach as `cancelled` with
  reason `stopped` (the serial path already did), and a final progress callback
  reports `total`/`total`, so progress always reaches the end.
- The README usage example matches the real API: `BuildResult`'s fields, the
  `ok` / `missing` / `unknown_model` / `unsupported` / `error` vocabulary, the
  required `PipelineHooks` arguments, `run_tagging`'s arguments, and
  `exists_fn` receiving the output path.
- The contract now describes the code as it is instead of as intended:
  per-hook exception behaviour, the `auto` routing preconditions and its silent
  CPU return, `make_session`'s own failure modes, `set_default_base_dir` taking
  a callable, `base_dir`'s default, the multiprocess preparation being re-run by
  construction, the `missing` / `unsupported` field matrix, and the
  `tagger_identity()` key set.

### Breaking

- `resolve_providers()` now returns `list[str | tuple[str, dict]]` instead of
  `list[str]`: the DirectML route returns a candidate chain whose first two
  entries are `(name, provider_options)` tuples. `onnxruntime.InferenceSession`
  accepts that list as it is, and `make_session` builds it internally, so
  neither caller has to change. Code that inspects the returned list itself
  must handle the tuples: read a name with
  `entry[0] if isinstance(entry, tuple) else entry`, and annotate as
  `list[str | tuple[str, dict]]` (or use the
  `tagger_engine.providers.ProviderSpec` element alias). Nothing else in the
  list — CUDA and CPU routes — changed shape.
- Seven names that were never part of the declared surface are no longer in
  `__all__` and are no longer re-exported at the package root:
  `DEFAULT_CHARACTER_THRESHOLD`, `DEFAULT_TAG_OUTPUT_CAP`,
  `flatten_alpha_to_rgb`, `make_cpu_session_options`,
  `normalize_hidden_onnx_value`, `pixai_fallback_entry`,
  `resampling_filter`. `__all__` now lists the 47 layer A / layer B names only.
  Migration: import them from the submodule that defines them
  (`tagger_engine.core` for all but the first and `pixai_fallback_entry`,
  which live in `tagger_engine.registry`). They remain unguaranteed — the
  submodules may change — so prefer the public tags/thresholds helpers.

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
[0.2.0]: https://github.com/wai55555/tagger_engine/releases/tag/v0.2.0
[0.2.1]: https://github.com/wai55555/tagger_engine/releases/tag/v0.2.1
[0.3.0]: https://github.com/wai55555/tagger_engine/compare/v0.2.1...v0.3.0
[0.4.0]: https://github.com/wai55555/tagger_engine/compare/v0.3.0...v0.4.0
[0.4.1]: https://github.com/wai55555/tagger_engine/compare/v0.4.0...v0.4.1
[0.4.2]: https://github.com/wai55555/tagger_engine/compare/v0.4.1...v0.4.2
[0.4.3]: https://github.com/wai55555/tagger_engine/compare/v0.4.2...v0.4.3
[Unreleased]: https://github.com/wai55555/tagger_engine/compare/v0.4.3...HEAD
