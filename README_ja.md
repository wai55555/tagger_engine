# tagger_engine

[English](README.md) | 日本語

ONNX タガーおよび Florence-2 キャプショナーエンジンです。モデルレジストリ、
推論設定の検証、前処理、バッチ推論パイプライン、ONNX Runtime の provider
解決、タグ後処理、単一画像のキャプション生成を含みます。

- Qt 非依存: エンジンを import しても PySide6 は import しません。
- import 時の副作用なし: ファイル書き込み、設定読み込み、プローブを行いません。
- モデル資産は同梱しません（重み、タグ CSV、翻訳データは利用側が用意します）。

## インストール

このパッケージは現在 PyPI に未公開です（`pip install tagger_engine` は解決
しません）。この Git リポジトリから、必要な extra を付けた PEP 508 の direct
reference でインストールします。現行リリースは `0.4.0`（タグ `v0.4.0`、コミット
`166457f80e9aef08079c08ba5d56f3a494eb618d`）です:

```bash
pip install "tagger_engine[cpu] @ git+https://github.com/wai55555/tagger_engine.git@v0.4.0"
pip install "tagger_engine[gpu] @ git+https://github.com/wai55555/tagger_engine.git@v0.4.0"
pip install "tagger_engine[directml] @ git+https://github.com/wai55555/tagger_engine.git@v0.4.0"
pip install "tagger_engine[cpu,captioner] @ git+https://github.com/wai55555/tagger_engine.git@v0.4.0"
```

`cpu` / `gpu` / `directml` extra は ONNX Runtime を `1.23.0` に固定します。
ONNX Runtime provider extra は**1つだけ**選びます。任意の `captioner` extra は
`build_captioner` 用に `tokenizers==0.23.1` を追加し、選んだ provider extra と
併用できます（例 `[cpu,captioner]`。2つ目の ORT extra ではなく、基本インストール
にも含まれません）。`requires-python = ">=3.10"` で
上限は宣言されておらず、CI は Ubuntu/Windows の Python 3.10 と extra 解決
（DirectML は Windows のみ）を検証します。`gpu` extra は対象 OS/Python に
対応する `onnxruntime-gpu==1.23.0` wheel が必要で、モデル資産や追加ランタイム
DLL は同梱しません。

利用側はリリースタグ**と**そのタグが指すコミットの両方を固定します
（[バージョニングと互換性ポリシー](#バージョニングと互換性ポリシー) 参照）:

```bash
# タグ固定（extra 付き）
pip install "tagger_engine[cpu] @ git+https://github.com/wai55555/tagger_engine.git@v0.4.0"
# コミット固定（同じリリース。タグ移動の影響を受けない）
pip install "tagger_engine[cpu] @ git+https://github.com/wai55555/tagger_engine.git@166457f80e9aef08079c08ba5d56f3a494eb618d"
```

## 使い方

```python
from pathlib import Path

import tagger_engine

models = Path("models")
built = tagger_engine.build_tagger(
    "wd_eva02_large_v3", models, device="auto",
)
if built.kind != "ok":
    # kind は機械可読な語彙、reason は人間可読な理由。
    raise SystemExit(f"{built.kind}: {built.reason}")


def output_path_for(image_path: Path) -> Path:
    return image_path.with_suffix(".txt")


def write_tags(ctx, tag_result, account) -> tuple[str, object]:
    target = output_path_for(ctx.image_path)
    target.write_text(
        ", ".join(tag.name for tag in tag_result.tags), encoding="utf-8")
    change = {"path": target}
    account(change)  # 各項目の書き込み直後にちょうど1回呼ぶ
    return "written", change


hooks = tagger_engine.PipelineHooks(
    output_path_for=output_path_for,
    relative_path_for=lambda image_path: image_path.name,
    # exists_fn は画像パスではなく出力パスを受け取る。
    exists_fn=lambda output_path: output_path.exists(),
    write_fn=write_tags,
)
result = tagger_engine.run_tagging(
    built.tagger,
    [Path("sample.png")],
    # カテゴリ別しきい値。エントリの無いカテゴリは GENERAL を使う。
    thresholds={"general": 0.35, "character": 0.45},
    # カテゴリ別上限。合計が画像全体の上限にもなる（下記参照）。
    max_tags={"general": 10, "character": 5},
    workers_setting=2,
    hooks=hooks,
    stop_checker=lambda: False,
    stats={},
)
print(result.written, result.total)
```

`thresholds={}` / `max_tags={}` を渡すこと（または何も渡さない `None`、
同じ扱い）は「モデル既定値」を意味しません。「カテゴリ別指定なし」を意味し、
次の規則が使われます:
- 全カテゴリのしきい値は `0.0`。スコアが `1e-4` 以上なら保持されます
  （`1e-4` ちょうども保持。床はそれ未満を捨てるだけ）。`GENERAL` エントリは
  個別指定の無いカテゴリのフォールバックなので、`GENERAL` を含まない部分
  マップではそれらのカテゴリは `0.0` のままです。
- カテゴリ別上限なし。画像全体の上限は `DEFAULT_TAG_OUTPUT_CAP`（100 タグ）。
  空でない `max_tags` は合計も設定します: 画像全体の上限は認識された
  カテゴリ別上限の**合計**になります（上限の無いカテゴリはその合計内で無制限）。
  キーがカテゴリのスロットへ解決できれば認識されます（小文字の正確な
  カテゴリ名 `"general"`, `"character"` など、`TagCategory` メンバー、範囲内の
  整数スロット）。未知の名前、大小混在、範囲外スロットは無視され、認識された
  キーが1つも無ければ画像全体の上限は `DEFAULT_TAG_OUTPUT_CAP` のまま
  （`0` には潰れません）。

この経路では `model_default_threshold()` / `model_default_limit()` は参照
されません（モデル設定ヘルパー用）。モデル自身の値を使うには、例えば
`seed_thresholds_limits(ui_cfg, as_enum=True)` が返すシード（未設定カテゴリの
`1.1` / `0` の遮断済み既定値を含むカテゴリ別しきい値と上限）を明示的に
渡します。エンジンはマニフェストの `ui` を自動では読みません。呼び出し側が
`discover_models`/`get_model_entry` の `ModelEntry.config` から
`raw_ui = entry.config.get("ui")` を取り出し、dict か確認して
`ui_cfg = raw_ui if isinstance(raw_ui, dict) else {}` として
`seed_thresholds_limits` / `thresholds_limits_for_tagger` へ渡します（または
自前のマッピングを渡します）。`run_tagging`/`collect_tag_results` へ thresholds を
渡さない場合は、`ui` の有無に関わらず上記のしきい値 `0.0` 挙動になります。

`build_tagger` は `BuildResult`（`tagger`, `entry`, `reason`, `model_path`,
`kind`）を返します。`kind` は `ok` / `missing` / `unknown_model` /
`unsupported` / `error` です。「モデルが単に未インストール」の場合に例外を
投げることはなく、失敗は `kind` と `reason` で返します。`PipelineHooks` は
`output_path_for`、`relative_path_for`、`exists_fn`、`write_fn` が必須で、
残りは既定値があります。

`tagger` が使えるのは `kind == "ok"` のときだけです。他の kind は設定される
フィールドが異なります:

- `unsupported`（非 tagger モデル、`entry.model_type != "tagger"`）:
  `tagger` は `None`、`entry` は設定、`model_path` は `None`。
- `unsupported`（構築されたが使用不可。例: 非対応セッション形状）:
  `tagger` は **`None` ではない**ので呼び出し側は
  `tagger.effective_provider` / `tagger.unsupported_reason` を読めますが、
  推論に使ってはいけません。
- `missing`: モデルファイルが無い（`entry`/`model_path` が設定されることあり）、
  または構築中に `FileNotFoundError`（例: タグ CSV の無いモデルディレクトリ）。
  後者では `entry` と `model_path` は `None` で例外テキストが `reason` に
  入ります。
- `unknown_model`: レジストリエントリもフォールバックモデルパスも無い
  （`tagger`/`entry` は `None`）。
- `error`: その他すべて。安全でないファイル名を含む（`tagger` は `None`、
  `entry`/`model_path` は `None` のことあり）。

使用前に必ず `kind` で分岐し、`tagger is not None` を確認してください。

保証する公開面、互換性ポリシー、振る舞い契約は
[公開API契約](#公開api契約) で宣言しています。そこに無いものは内部実装であり、
予告なく変更されることがあります。

## キャプショナー（Florence-2）

`tagger_engine` は captioner モデル種別（`model_config.json` の
`model_type: "captioner"`）も受け入れます。API は追加型で、`build_tagger` の
契約は変わりません（captioner エントリは従来どおり `unsupported`、
`model_type=captioner is not a tagger` を返します）。

`tokenizers` は optional extra です。モデル資産は同梱せず、利用側が配置した
モデルディレクトリを読みます（ダウンロードは利用側の責務）。

```bash
pip install "tagger_engine[cpu,captioner] @ git+https://github.com/wai55555/tagger_engine.git@v0.4.0"
```

```python
from pathlib import Path

from PIL import Image

import tagger_engine

models = Path("models")
image_path = Path("image.png")
built = tagger_engine.build_captioner("florence2_base_ft", models)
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
    ...  # 画像列の反復・書き込み・停止 UI は利用側
```

- **provider は CPU のみ**: `build_captioner` に `device` 引数は無く、全セッションを
  `CPUExecutionProvider` だけで構築します。CUDA での実測は対応表のとおりです
  （動作はするが CPU より約 1.6 倍遅い、VRAM が約 1.7 GB 増える、caption の内容が
  CPU と異なる、Memcpy 警告が多数出る）。DirectML は**未検証**です。他の provider
  へのフォールバックは行いません。
- **ランタイム準備と DirectML**: ONNX Runtime が未ロードのとき、captioner は
  import の前にランタイムを準備します。CUDA/DirectML 向けの準備が GPU
  コンポーネント未整備のためだけに false（コア復元済み、または差し替えなし）と
  なった場合はコア安全な再利用可状態として扱い、captioner は `prepare_runtime` を
  再実行せず、利用側の device 選択（記録済みの device と種別）と GPU 未整備の
  失敗理由を保持します。プロセス内で準備が未実行か、保留アンインストールや
  コア復元失敗、mirror/capi 失敗などコア状態が不明な失敗があった場合のみ
  `prepare_runtime(base_dir, device="cpu")` を呼び、前回起動で差し替えた DirectML
  コアが残っていれば元の CPU コアへ復元します（`base_dir` は tagger と同じ既定に
  従う `gpu_runtime/` の基準ディレクトリ）。GPU 向けの device/種別選択があった
  失敗では、CPU 再準備の前後でその device/種別と失敗理由を退避・復元するため、
  コア復元で利用側の選択や GUI の失敗理由を消しません。`device` 省略（暗黙 auto）
  の場合は captioner の CPU 準備で `cpu` を利用側の device 選択として記録せず、
  省略のまま保持するため、後続の device 省略 `prepare_runtime`/`preload_gpu_dlls`
  も auto/manifest 順で解決します。コアが安全な状態に戻る準備（成功または GPU
  未整備の復元）では ORT の import 失敗キャッシュも解除し、コア復元後の再 import を
  可能にします。ONNX Runtime ローダーは必須属性が callable な完成モジュールだけを
  `sys.modules` から採用し、部分初期化モジュールは採用せず通常 import（import
  lock 待ち）に倒してキャッシュせず、外部修復後は import 失敗を恒久的にキャッシュ
  せず再試行します。完成判定は必須属性が callable な完成オブジェクト（必須属性を
  持つ非モジュールのダックタイピングも含む）だけを採用し、属性取得の例外は外へ
  漏らさず不完全扱いにします。CPU 準備が false を返した場合は不明なコア状態のまま ONNX
  Runtime を import せず、`prepare_failure_reason()` を含む `RuntimeError` で
  構築を失敗させます。コア状態不明の失敗は再利用せず再試行します。
  DirectML/CUDA/CPU のいずれかで準備が成功済みなら、その状態を再利用して
  `prepare_runtime` を再実行しません（別の `base_dir` で再判定せず、準備状態も
  上書きしません）。同じプロセスでタガーに DirectML を使う場合——
  `build_tagger(device="directml")` または `device="auto"` が DirectML に
  解決される場合——は、captioner を構築する**前に**タガーと同じ device
  （`"auto"` または明示 `"directml"`）で `prepare_runtime(base_dir, device=...)`
  を呼んでください。captioner の構築時に ONNX Runtime が import され、それ以降の
  コア差し替えは効かないため、後から `build_tagger` を呼ぶと CPU へ
  フォールバックします。
- **モデルファイルと manifest 解決**: レジストリの captioner エントリから
  `network.files` を解決します。役割候補は basename が `.onnx` で終わり、役割名を
  ちょうど 1 つだけ含むものに限定します。`.onnx.data` や `*_config.json` は役割名を
  含んでいても無視し、役割名を 2 つ以上含む basename（統合版の
  `encoder_model_decoder_model_merged.onnx` 等）も役割候補にしません。必要な 4 つの
  ONNX は役割名 `vision_encoder` / `embed_tokens` / `encoder_model` /
  `decoder_model_merged`（basename に役割名を含むもので判定）で、同一役割に候補が
  複数ある場合は既定名 `<role>_quantized.onnx` がちょうど 1 件ならそれを選び、
  それ以外は曖昧として error にします。manifest に無い役割は従来の
  `onnx/<role>_quantized.onnx` へフォールバックします。同じファイルが 2 役割に
  選ばれた場合も error です。tokenizer は basename が `tokenizer.json` の候補から
  モデル直下（パス区切りなし）の 1 件を優先し、複数候補が残る場合は曖昧として
  error、候補が無ければモデル直下の `tokenizer.json` へフォールバックします。
  安全でない役割・tokenizer 候補パス（絶対パス・`..`・バックスラッシュ・
  ドライブ/コロン）は `error` にします。設定検証は manifest の `captioner` 節
  （ある場合は dict 必須）と `preprocessor_config.json` を読み、`max_new_tokens`
  は manifest を正本とし、resampling はファイルが無い・読めない・未知のとき
  `bilinear` にフォールバックします。消費される値は `ValueError`（`unsupported`
  として報告）で検証します: manifest の `captioner` 節の未知キー（typo 等）は
  拒否し、`decoder_layers` / `decoder_attention_heads` / `decoder_head_dim` /
  `image_size` / `max_new_tokens` は正の整数（bool・float は切り捨てず拒否）で
  実用上限（`decoder_layers <= 1000000`、`decoder_attention_heads <= 4096`、
  `decoder_head_dim <= 4096`、`image_size <= 2048`（float32 CHW で約 48 MiB）、
  `max_new_tokens <= 4096`）以下、組合せ上限
  （`decoder_attention_heads * decoder_head_dim <= 16384`、
  `decoder_layers * decoder_attention_heads * decoder_head_dim <= 4194304`）、
  `d_model` を指定する場合は `decoder_head_dim` 併記時も正の整数で
  `decoder_attention_heads` で割り切れることを検証し、両方ある場合は
  `decoder_head_dim == d_model // decoder_attention_heads` も照合する。
  `d_model` / `decoder_head_dim` の明示 `null` は拒否、`normalize_mean` /
  `normalize_std` は長さ 3 の有限数で float32 変換後も有限（std は float32 で
  0 以外）かつ x∈[0,1] で `(x - mean) / std` の float32 結果が有限であること
  （subnormal std や商がオーバーフローする組は拒否）、`eos_token_id` /
  `decoder_start_token_id` は非負の符号付き 64-bit 整数（語彙範囲は構築時に
  解析済み tokenizer のサイズと照合）、`tasks` はある場合に文字列から空でない
  文字列への dict（`null` は拒否、無指定か `{}` が空）で、読み取り専用として
  公開し `CaptionerConfig` はハッシュ可能（hash は検証済みフィールドだけを対象と
  するため未検証フィールドに任意値が入っても壊れない）、`default_task` は
  文字列。未使用の `image_seq_length` / `bos_token_id` / `pad_token_id` は
  検証しません。`preprocessor_config.json` は `O_NONBLOCK` で開いて `fstat` で
  開いた実体が通常ファイルであることを確認し（stat→open の差し替え競合を閉じる）、
  実読込上限 64 KiB（最大 64 KiB + 1 バイトだけ読み、FIFO・デバイス symlink・
  stat 後の差し替え・成長ファイルも含めて上限超過は `bilinear`）、欠落・過大・
  解析不能（深いネストの `RecursionError` や桁数超過の `ValueError` を含む）も
  `bilinear` にフォールバックします。resampling の許容名は core の単一表を
  import します。役割ファイル重複は解決パスと既存通常ファイルの
  `(st_dev, st_ino)` の両方で検出し（hardlink も拒否。`st_ino` が 0 の FS では
  inode 判定を行わない）、役割ファイルと同じ解決パスまたは inode を指す
  tokenizer パスも同様に拒否します。全構築・検証診断は単一行かつ有界（表示名
  100 文字は上限までの先頭だけを走査して切り詰め、パス 200 文字、例外型名
  100 文字、例外詳細 500 文字、制御文字を escape、一覧は先頭 5 件＋残件数。
  unknown `model_id`/model type、欠落パス、安全でない/曖昧な名前、不正 KV 名、
  manifest/`model_files` 未知キー、tokenizer/ONNX Runtime 例外文、`get_string`
  由来文字列を含む）です。型名取得や例外文字列化が失敗しても既定の有界名へ
  倒します。tokenizer の語彙サイズは 10,000,000 を上限とし、超過は有界な
  `ImportError` にします。残りの tokenizer ファイル（`vocab.json`,
  `merges.txt`, `tokenizer_config.json`, …）はエンジンが読みません。
- **引数と直接構築**: `build_captioner(model_id, models_root, *, onnx_threads=0,
  resource_root=None, get_string=None, base_dir=None)` の `onnx_threads` は 4
  セッションの `intra_op_num_threads` 上限（0 は ORT 既定）、`resource_root` は
  `models_root` の後に検索する設定のみの同梱ルート、`get_string` はメッセージ差し替え、
  `base_dir` はランタイム準備へ渡す基準ディレクトリです。
  `Florence2Captioner(config, get_string=None, intra_op_num_threads=0, *,
  model_files=None, tokenizer_path=None, base_dir=None)` は `CaptionerConfig` から
  直接構築します（duck-typed config は `ValueError`、`CaptionerConfig.model_dir`
  は `pathlib.Path` 必須。`build_captioner_config(model_dir, model_config)` も
  `pathlib.Path` と dict manifest 必須で、それ以外は `ValueError`）。
  `model_files` は役割ごとの ONNX パス、`tokenizer_path` は tokenizer パスの上書きで、
  省略時は `config.model_dir` 配下の固定配置です。直接渡すモデルファイルと
  tokenizer パスは FIFO・デバイスファイルを拒否し（既存の非通常ファイルは
  `ValueError`）、`model_files` は 4 役割名をキーとするマッピングで値はパス必須、
  `tokenizer_path` と `base_dir` はパス必須（bytes を返す PathLike は拒否）、
  `get_string` は指定時に callable 必須（`__bool__` が False の callable も保持し、
  不正は `ValueError`）。引数型検証は依存確認より前に実行するため extra 未導入でも
  不正引数は `ValueError`、依存不足は従来どおり `ImportError` です。空文字の
  ルートや不正型のルートは cwd を検索せず `build_captioner` の有界な `error`
  結果で返します。直接指定の `intra_op_num_threads` も `build_captioner` の
  `onnx_threads` と同様に正規化・クランプします。`CaptionerConfig` は構築時に
  同じ消費フィールドを検証し（`max_new_tokens <= 0`、`image_size <= 0`、dict でない
  `tasks`、空の task prompt、未知の `resampling` 名、範囲外の token id 等は
  `ValueError`）、直接構築でも manifest 経路と同じ不正値を拒否します。resampling は
  `resampling_filter` が受け付ける 6 名のいずれか必須です（タイポは拒否、manifest の
  `preprocessor_config.json` 読み込みは従来どおり無い・読めない・未知なら
  `bilinear` フォールバック）。`model_files` のキーは 4 役割名のみを受け付け
  （未知キーは無言で無視せず `ValueError`）、同じ解決パスまたは同じ
  `(st_dev, st_ino)` inode を 2 役割に割り当てることも拒否します。4 セッションは
  `tokenizer.json` を解析した後に構築するため、破損・欠落した tokenizer は
  セッション構築前に失敗します。tokenizer ファイルは非ブロッキングで開いて
  `fstat` で実体を確認しバイト列を読み、`from_buffer` が使える実装
  （固定版 `tokenizers` 0.23.1）ではそのバイト列から解析して stat→open の
  FIFO 差し替えを閉じます。`from_file` の例外と不正な戻り値（callable な
  `encode`/`decode`/`get_vocab_size` の欠落、正の整数でない・上限超過の語彙
  サイズ）は元のエラーを保持して `ImportError` に正規化し、`Tokenizer` /
  `from_file` の遅延属性失敗も同様です。続いて `eos_token_id` /
  `decoder_start_token_id` を tokenizer の語彙サイズと照合します。decoder は必須の
  基本入力名と `logits` 出力の存在を照合し、KV 層番号は正規表記（ASCII 数字・`0`
  以外の先行ゼロなし・6 桁以下）で `decoder_layers` と両方向完全一致することを
  要求します（余剰 KV 層は拒否）。残り 3 セッション（vision encoder は
  `pixel_values`、embedding は `input_ids`、encoder は `inputs_embeds` と
  `attention_mask`）は必須入力名と 3 出力（image features / token embeddings /
  encoder hidden state）を構築時に照合します。3 出力は float テンソルで batch 1、
  最終次元 `decoder_attention_heads * decoder_head_dim` が必要です。可変長の sequence 次元は入力では
  symbolic/動的必須（固定値・0 は拒否）、出力では symbolic または正の静的値
  （0 は拒否）とし、静的 logits は `(1, 1, vocab)`、present KV の系列次元は
  動的必須です。さらに比較可能な静的 int 次元と宣言 tensor 型を固定契約に
  照らして照合します
  （`pixel_values` は `[1, 3, image_size, image_size]` の float32、int64 の
  token/attention id、encoder/decoder の embedding と encoder hidden states の
  最終次元は `decoder_attention_heads * decoder_head_dim`、bool の
  `use_cache_branch`、静的なら KV の batch/heads/head_dim と past 長 0、静的なら
  `logits` 最終次元は解析済み tokenizer の語彙サイズ、float の
  `logits`/`present.*`）。静的な負次元（制約の無い位置も含む）と空 shape リスト
  （rank 0）は期待 rank・次元不一致として拒否し、symbolic/`None`/動的次元と
  未知の型は照合しません。
  ONNX Runtime の Python API は余剰グラフ入力が任意入力かを区別できないため、
  その他の余剰入力名（decoder の非 KV 入力を含む）は拒否しません。不一致は
  `ValueError`（`build_captioner` では `kind="error"`、診断は短い一覧に上限）です。
  `generate` は非文字列・空・空白のみの task prompt を画像前処理前に拒否し、
  トークン 0 件に符号化される prompt も vision encoder 実行前に拒否します。
  tokenizer の encode 戻り値（`.ids` が `[0, vocab_size)` の int の list/tuple）、
  生成 id（デコードで再利用する前に検証）、logits の実行時形状
  `(1, 1, vocab_size)`（batch 1・seq 1・語彙次元完全一致。小さい側も拒否）、
  decode 戻り値（`str` 必須）も検証し、破損・例外は `ImportError` に正規化します。
  ONNX Runtime の import も任意例外を欠落依存の `ImportError` に
  正規化します。
  `CaptionerConfig` のフィールド名と既定値は層A の保証対象です
  （Public API contract を参照）。
- **1 枚単位の入口**: `Florence2Captioner.generate(image, task_prompt,
  stop_checker=None)` が 4 セッションを KV-cache 契約どおりに実行し
  `(text, cancelled)` を返します。`stop_checker` は 1 トークンごとに 1 回呼ばれ、
  `cancelled=True` の `text` は途中断片なので既存 caption へ上書きしてはなりません。
  画像列の反復・既存ファイル判定・書き込み/配置・進捗/停止 UI は利用側に残ります。
  同一 captioner インスタンスの並行 `generate` 呼び出しは保証外で、利用側が直列化
  します（タガーと同じ）。
- **結果**: `build_captioner` は `CaptionerBuildResult`（`captioner` / `entry` /
  `reason` / `model_dir` / `kind`）を返します。`kind` は `BuildResult` と同じ
  `ok` / `missing` / `unknown_model` / `unsupported` / `error` で、`captioner` を
  使えるのは `ok` のときだけです。`unknown_model` は `entry`/`model_dir` が `None`。
  非 captioner モデルと不正設定は `unsupported`（前者は `captioner`/`model_dir` が
  `None`、後者は `entry`/`model_dir` 設定）、captioner エントリ確定後の
  ファイル欠落・依存不足・安全でない/曖昧なファイル名・構築時例外（破損 ONNX /
  tokenizer 等）は `missing` または `error` として `entry`/`model_dir` を保持します。
  不足依存は `error` として `reason` に `ImportError` と不足依存名を返します:
  `tokenizers` は `tagger_engine[captioner]` extra、`onnxruntime` は固定版の
  provider extra（`tagger_engine[cpu]` / `tagger_engine[gpu]` /
  `tagger_engine[directml]`、例 `tagger_engine[cpu,captioner]`）を案内します。
  `onnxruntime` または `tokenizers` が導入済みで import に失敗した場合
  （`tokenizers` の `Tokenizer` 属性欠落を含む）は、extra 再導入ではなく
  元の例外内容を残します。
- **ゲート**: 実モデル資産は同梱しないため CI に**実モデル golden ゲートは
  ありません**。captioner の構築・実行経路は合成 4 ONNX＋極小 tokenizer の
  fixture（`tests/test_captioner.py`）で検証し、ライブラリ責務分のアプリ側
  caption テスト（設定検証・resampling フォールバック・alpha 合成・EXIF 回転・
  resampling 選択）もここへ移しました。


## モデル設定（`model_config.json`）

各モデルディレクトリは `model_config.json` を持ちます。`build_inference_config`
はその `inference` / `tags_csv` ブロックを読みます。省略したキーは既定値を保つ
ため、文書化された値だけを使うマニフェストは従来どおり動作します。下記の
resampling 検証は、未知の値を黙って受け入れていたことに依存していたマニフェスト
には破壊的変更です。

読み取るのは下記に文書化したキーだけです。tagger マニフェストのブロック階層の
未知キー（トップレベル、`network`、`inference`、`tags_csv`、`ui`）は黙って無視
されます（タイプミス検出なし。captioner ブロックは異なり未知キーを拒否します）。
この例外は `inference.max_batch` のような検証対象マッピングの内部には及びません:
`max_batch` オブジェクト内の未知キーは黙って無視されず不正として
`unsupported_reason` を設定します。
`build_inference_config` が理由を記録する場合に保持するのは**最初の1件**だけで
（`unsupported_reason`）、`unsupported_reason` が非空なら `build_tagger` は
`kind="unsupported"` を返します（tagger オブジェクトは存在しても推論に使用
禁止）。`ValueError` を送出する検証エラー（`layout`、`channel_order`、
`output_activation`、normalize ベクトルの型/要素数）は `build_tagger` が
`kind="error"` を返します。

- `inference.max_batch`（任意）はモデルの batch 上限を宣言します:
  - 正の整数は全 provider クラスに適用。
  - オブジェクトは provider クラスを正の整数へ対応付けます: `"gpu"`
    （`CUDAExecutionProvider`, `DmlExecutionProvider`,
    `TensorRTExecutionProvider`/`TensorrtExecutionProvider`）と `"cpu"`
    （それ以外すべて。`CPUExecutionProvider` と未知/未登録 EP を含む）。
    EP 単位のキーは非対応で、1つの上限が `gpu` クラス全体を覆います。
  - キー省略は上限なし。キーの存在自体が検証対象で、明示 `null`、未知キー、
    非正/非整数（bool を含む）は不正となり `unsupported_reason` へ報告されます。
    空オブジェクト `{}` は上限なしとして受理され、片方のクラスだけを書いた
    マップ（例 `{"gpu": 2}`）はそのクラスだけ上限、他方は上限なしです。

  宣言上限は自動 batch 値と明示 `batch_setting` の両方に適用され、上限超過の
  要求は拒否せず上限へ切り下げられます。workers には影響しません。ONNX グラフ
  が固定 batch 次元を持つモデルは、その固定次元が宣言上限を超えても固定次元を
  維持します（固定次元優先、警告なし）。キーの無いモデルは従来どおり上限なし。
  上限はパイプライン入口（`run_tagging`, `collect_tag_results`,
  `iter_tag_results`）で適用され、低水準呼び出し（`infer_prepared`,
  `infer_prepared_scores`, `infer_batch`）は呼び出し側の batch をクランプ
  しません。宣言例（Mexes PixAI Tagger v1.0 FP16 版の実測上限。`gpu`=2 は
  CUDA 12GB で batch4 が VRAM を消費し尽くした実測。DirectML は未検証で
  `cpu`=1）:

  ```json
  {
    "inference": {
      "max_batch": {"gpu": 2, "cpu": 1}
    }
  }
  ```

- `inference.resampling`（任意、既定 `lanczos`）は `resampling_filter` と同じ
  名前一覧 `nearest`, `bilinear`, `bicubic`, `lanczos`, `box`, `hamming` を
  受け付けます。検証時は前後空白と大小文字を正規化しますが、設定文字列はその
  まま保持します。キー省略は既定値。それ以外の値（未知の名前、`null`、空文字、
  非文字列）はもはや黙って `lanczos` にせず、`unsupported_reason` に報告して
  モデルを非対応扱いにします。これは silent fallback に依存していたマニフェスト
  への破壊的変更ですが、既知の同梱モデルには該当しません。移行には
  `inference.resampling` を6つの許容名のいずれかにするかキーを削除します。
  有効値とキー省略のマニフェストは影響を受けません。


### tagger モデルの追加方法

新しい tagger モデルは、下記の前処理・出力契約に収まる範囲ならエンジン側の
コード変更なしで追加できます。models ルート直下にディレクトリを作り、
`model_config.json`、ONNX ファイル、タグファイルを置きます:

```
<models_root>/<directory>/
    model_config.json
    model.onnx                 # または network.files で指定した唯一の .onnx
    selected_tags.csv          # または tags_csv.file_name / selected_tags*.csv
```

`discover_models(models_roots, pixai_model_dir, *, include_missing_pixai=True)`
の列挙規則（`models_roots` は優先順のルートパス列で、`resource_root` という
キーワードはありません。`build_tagger` がリソースルート指定時に
`[models_root, resource_root]` を渡します）:

- `include_missing_pixai`（キーワード専用、既定 `True`）は、
  `<models_root>/pixai-tagger-v0.9/model.onnx` が無くても合成 PixAI v0.9
  疑似エントリを常に含めるかを制御します。`False` ではそのファイルが存在する
  ときだけ疑似エントリを含めます。この引数の値に関わらず
  `pixai-tagger-v0.9` は常に seen な `model_id` として予約されるため、同じ ID の
  マニフェストは常に重複として除外されます。
- ルートは指定順（`models_root`、必要なら `resource_root`）に走査します。
  各ルート直下の**直接の子ディレクトリ**だけをディレクトリ名順に調べ、
  通常ファイル `model_config.json` があるものだけを対象にします。ディレクトリ名は
  先のルートで通常ファイル `model_config.json` を持つものが見つかった時点で
  **JSON を解析する前**に seen として予約されます。そのため先のルートの
  読めない/不正 JSON やオブジェクト以外のファイルでも、後続ルートの同名の
  正常ディレクトリを隠します（`model_config.json` の無いディレクトリは名前を
  予約しません）。`model_dir` は常に `<models_root>/<directory>`（先頭の
  ユーザー書き込み可能ルート）で、設定を `resource_root`（設定のみの同梱ルート）
  から読んだ場合も同じです。
- `model_config.json` は BOM 無しの UTF-8 JSON オブジェクトである必要が
  あります（BOM 付きは解析失敗）。読めない/不正 JSON、オブジェクト以外、不正な
  `model_id`、未知の `model_type`、重複 `model_id` は除外されます。除外時の
  デバッグログは `set_log_fn` で注入した logger にだけ出し、未注入なら無言です。
- `model_id`（任意）: 省略時はディレクトリ名。前後空白除去後の非空文字列が
  必要で、重複判定は既に採用（列挙）された ID 集合に対して行います。
  `pixai-tagger-v0.9` はコード内で合成される疑似エントリ（ディスク上の
  `model_config.json` 不要）が予約します。未知の `model_type` でスキップされた
  項目や `manual_download` 未完了で隠れた項目は seen ID に追加されないため、
  後続の同じ `model_id` は採用され得ます。
- `model_type`（任意）: 既定は `"tagger"`、`"tagger"` / `"captioner"` のみ
  有効。tagger では `"tagger"` 指定または省略にします（captioner エントリは
  `build_tagger` で `unsupported` になります）。
- `model_name`（任意）: 表示名の文字列。省略・文字列以外・空白のみなら
  `model_id` にフォールバックします。
- **表示順**: 登録済み ID は `_MODEL_DISPLAY_ORDER` の固定順
  （`pixai-tagger-v1.0`, `pixai-tagger-v0.9`, `wd_eva02_large_v3`,
  `oppaioracle_v1_1`, `camie_tagger_v2`, `cl_tagger_1_02`,
  `cl_tagger_v2_01a`, `wd14_convnextv2`, `wd_eva02_2026_canary`,
  `florence2_base_ft`）に並びます。リストに無い `model_id` も追加可能で、
  **全登録 ID の後ろに `model_id` の昇順**（`order.get(id, len(order)), id`）
  で並びます。未登録 ID 同士の相対順は別の未登録 ID 追加で変わり得ますが、
  登録済み ID の位置は変わりません。
- `manual_download`（任意、真値）: 真の間は `network.files` に宣言した全
  ファイルが揃うまでエントリを表示しません。真の場合は `network.files` が
  非空オブジェクトで、その全キーが解決後のモデルディレクトリ
  （`<models_root>/<directory>/<filename>`）にファイルとして存在する必要が
  あります。1つでも欠ける・`network.files` が無い/空なら列挙から隠され
  ます（デバッグログ）。列挙時は各キーを `model_dir / name` としてそのまま
  結合し、安全な単一パス要素の検査を行わないため、サブディレクトリ/区切り、
  `../` による上位参照、絶対パスを含むキーでもそのパスが存在すれば（モデル
  ディレクトリ外でも）列挙を通過し得ます。その名前が ONNX/タグファイルとして
  選ばれると構築時に `kind="error"` になります。揃えば通常モデルと同じように
  表示・構築されます。

tagger エンジンが実際に読むマニフェストキー（`tagger_engine` 内に読み取り
箇所があるキーだけを記載します。`license`、`ui.*`、
`tags_csv.default_category` などの利用側メタデータは本パッケージでは読み
ません）:

- **`network` / `network.files`**（ファイル名 → URL 文字列のオブジェクト）:
  エンジンはダウンロード/必須ファイル名としてキーを読み、値は利用側の
  ダウンローダー向けです。ONNX 解決（`primary_onnx_file_name`）は、キーの
  小文字化した名前が `.onnx` で終わるもの（大小文字無視）がちょうど1件なら
  それを採用し、0件または複数件
  なら `"model.onnx"` があればそれを、無ければ `"model.onnx"` にフォール
  バックします（デバッグログ）。ONNX 名と `tags_csv.file_name` は安全な単一
  パス要素（空でない文字列、`.`/`..` 以外、`/`・`\`・`:` を含まない）が
  必要で、不正なら `build_tagger` は `kind="error"` を返します。
- **`inference`**（オブジェクト。無い/オブジェクト以外なら全項目既定値）:

  | キー | 型・許容値 | 既定値 | 不正時の挙動 |
  |---|---|---|---|
  | `input_size` | 正の整数（bool 不可） | `448` | 448 に戻し `unsupported_reason` を記録 |
  | `layout` | `"nchw"` / `"nhwc"` | `"nchw"` | `ValueError`（構築結果 `error`） |
  | `channel_order` | `"rgb"` / `"bgr"` | `"rgb"` | `ValueError`（`error`） |
  | `rescale_to_unit` | 真偽値 | `true` | `true` に戻し `unsupported_reason` |
  | `pad_color_rgb` | 0–255 の整数3要素の配列/タプル、`null` も可（`null` は省略と同一） | `[0, 0, 0]` | 既定値に戻し `unsupported_reason` |
  | `alpha_background_rgb` | 0–255 の整数3要素の配列/タプル、または `null` | `[255, 255, 255]` | 白に戻し `unsupported_reason`。`null` は透過合成を行わず `convert("RGB")`（`pad_color_rgb` と意味が異なる） |
  | `normalize_mean`, `normalize_std` | 各 `null` または非 bool 数値3要素の配列/タプル | `[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]` | 型/要素数不正は `ValueError`（`error`）。非有限・`std <= 0` は両方 `null` にして正規化無効＋`unsupported_reason`。どちらかが `null` なら正規化なし |
  | `extra_inputs` | 文字列の配列/タプル | `[]` | `[]` に戻し `unsupported_reason`。エンジンが生成できる追加入力は `padding_mask` のみで、それ以外の宣言名はセッション `unsupported`（下記の追加入力規則参照） |
  | `output_name` | 文字列または `null`（`InferenceConfig.output_name_hint` に保持） | `null` | 文字列以外は `null` に戻し `unsupported_reason` |
  | `output_activation` | `"sigmoid"` / `"none"` | `"sigmoid"` | `ValueError`（`error`） |
  | `resampling` | `nearest` / `bilinear` / `bicubic` / `lanczos` / `box` / `hamming`（検証時は大小文字・前後空白を無視、保持は元文字列） | `"lanczos"` | 未知/不正は `lanczos` に戻し `unsupported_reason` |
  | `max_batch` | 省略=上限なし、正の整数=全クラス、`"gpu"`/`"cpu"` のみのキーと正の整数値のオブジェクト（`"cpu"` は未知 EP を含む GPU 以外すべて）、`{}`=上限なし | 省略（上限なし） | 明示 `null`、未知キー、非正/非整数/bool は上限なしにして `unsupported_reason` |

  `max_batch` はパイプライン入口（`run_tagging`、`collect_tag_results`、
  `iter_tag_results`）の自動・明示 batch の両方に上限として効きます。低水準
  呼び出し（`infer_prepared`、`infer_prepared_scores`、`infer_batch`）は
  クランプしません。ONNX の固定 batch 次元がある場合はパイプラインで宣言
  上限より固定次元が優先されます。`output_name` の解決順は、ヒントがセッション
  出力に存在すれば採用、無ければ出力が1件ならそれ、複数なら `"prediction"` →
  `"logits"` の順で探し、特定できなければ `unsupported`
  （`出力テンソルを特定できません`）です。

  追加入力・セッション形状規則（構築時と初回推論）:
  - 主画像入力はセッション入力の**先頭**（`inputs[0]`）であり、名前が
    `padding_mask` であってはなりません。4次元 `tensor(float)`、固定 channel
    次元は 3（固定時）、固定空間次元は `input_size` と一致（固定時）、固定
    batch 次元は 64 以下が必要です。違反は tagger を `unsupported` にします。
  - `extra_inputs` に `padding_mask` を宣言した場合、セッションに同名入力が
    必要です（欠落は `生成する追加入力がセッション入力にありません` で
    unsupported）。shape の次元数は無条件にちょうど3次元（`len(shape) == 3`）
    が必要です。メタデータが宣言されていれば dtype は `tensor(bool)`、固定
    空間次元は `input_size` と一致、固定 batch 次元があれば主入力の固定 batch
    と一致が必要です（不一致は構築時 `unsupported`）。エンジンは画像の
    貼り付け領域を `False`、パディング領域を `True` とする bool マスクを生成
    します。
  - `extra_inputs` に `padding_mask` 以外の名前を宣言すると構築時
    `unsupported`（`コードが生成できない追加入力が指定されています`）です。
  - セッション側に `extra_inputs` で宣言していない追加入力（先頭以外）がある
    場合、構築は `ok` になり得ますが、初回推論が成功する前に推論失敗すると
    （単一項目・固定 batch の失敗、または分割再試行の最終失敗）、パイプラインは
    tagger を `unsupported_reason = 生成対象外の必須セッション入力があり推論
    できません` にし、`stats["final_cap"] = 0` にして停止します。未宣言入力は
    供給されません。
- **`tags_csv`**（オブジェクト。無い/オブジェクト以外なら既定値）:
  - `file_name`（任意文字列）: モデルディレクトリ基準の安全な単一パス要素。
    真値の不正名は `kind="error"`、ファイル欠落は `kind="missing"`。
    `null`・`false`・その他の偽値は省略扱いとなり下記検索へ落ちます。
    省略/空ならモデルディレクトリを `selected_tags.csv` →
    `selected_tags_v3.csv` → `selected_tags_v3c.csv` → 名前順の
    `selected_tags*.csv` の順で検索し、最初に見つかった既存ファイルを使います。
  - `format`（既定 `"pixai6col"`）: `pixai6col`、`simple3col`、`wd4col`、
    `idx_json`、`pixai_v1_config`、`camie_metadata_json` との完全一致
    （大小文字変換・前後空白除去なし）。設定ビルダーでは検証されず、未知の
    名前は `load_selected_tags` で `ValueError`（構築結果 `error`）になります。
    各形式:
    - `pixai6col`: ヘッダー行を読み飛ばす CSV。0 始まりで列2=タグ名、列3=カテゴリ、列4=件数（空/非整数は `None`）、列5=IPS の JSON 配列。
    - `simple3col`: ヘッダー読み飛ばし、列1=タグ名、列2=カテゴリ。
    - `wd4col`: ヘッダー読み飛ばし、列1=タグ名、列2=カテゴリ、列3=件数。
    - `idx_json`: v1 形式（`{"<idx>": {"tag": ..., "category": ...}}`）、v2 形式（`idx_to_tag` / `tag_to_category` / 任意の `idx_to_category`）、`{"tag"|"name": ..., "category": ...}` の配列、または `tags` 配列を持つオブジェクト。数値インデックスは 0 から連番で、重複キーは拒否。
    - `pixai_v1_config`: 順序付き `tags` 配列と、全タグを覆う `[category_name, count]` の `tags_split` 配列を持つ JSON。
    - `camie_metadata_json`: `dataset_info.tag_mapping.idx_to_tag` と `tag_to_category`（連番数値インデックス）を持つ JSON。
    カテゴリ名は前後空白除去と小文字化の後に照合します。数値コードは
    `0`=general, `1`=artist, `2`=rating, `3`=copyright, `4`=character,
    `5`=meta, `6`=model, `7`=quality, `8`=year、wd-14/wd-eva02 系の `9`=rating
    です（`9` は style ではなく、style は文字列 `"style"` のみ）。未知カテゴリは
    行を落とさず `general` に割り当てます。
- **利用側の `ui` seed メタデータ（`tagger_engine` は読まない）**: エンジンは
  探索・構築時にマニフェストの `ui` キーを読みません。呼び出し側が `ModelEntry`
  から `ui_cfg = entry.config.get("ui", {})` を取り出して
  `seed_thresholds_limits` / `thresholds_limits_for_tagger` /
  `model_default_threshold` / `model_default_limit` へ渡したときだけ効きます。
  配線しない場合 `ui` のキーは無効で、しきい値は使い方の既定挙動になります。
  - `categories`: カテゴリ名文字列の配列（既定 `["general", "character"]`）。認識名は完全一致の小文字 `general`, `character`, `rating`, `copyright`, `artist`, `meta`, `model`, `quality`, `year`, `style` のみ（ここの照合は大小文字完全一致で、タグファイル側の大小無視と異なる）。seed 対象カテゴリを選び、enum キー生成では未知名を無視します。
  - `default_threshold`: 数値。カテゴリ別値が無い場合の既定しきい値。`general` は既定 `0.40`、それ以外は `0.50`（`character` は次項優先）。
  - `default_character_threshold`: 数値。`character` 用上書き。優先順位は `default_thresholds["character"]` → 本キー → `default_threshold` → `0.85`。
  - `default_thresholds`: カテゴリ名 → 数値のオブジェクト。カテゴリ別の最優先しきい値（`default_threshold` 等より先に参照）。
  - `default_limits`: カテゴリ名 → 整数のオブジェクト。カテゴリ別の最優先最大タグ数（既定値: `general` 55、`character` 1、その他 0）。
  - `ui.categories` と `default_thresholds` / `default_limits` のカテゴリキーは
    上記の完全一致小文字名が必要で、大小混在や未知キーは一致しません
    （タグファイル側カテゴリは前後空白除去・小文字化されるのと異なる）。
  - ヘルパー関数は `ui_cfg` の型を検証しません。非オブジェクトの `ui`（`null`・
    文字列・配列）をそのまま渡すと `.get` で `AttributeError` になり得ます。
    `default_thresholds` / `default_limits` が `null` や非オブジェクトでも
    `.get(category)` 呼び出しで失敗します。`categories` は渡されたまま反復される
    ため、文字列なら1文字ずつになり（enum キー生成ではすべて未知名として扱われ、
    全カテゴリが閾値 `1.1` / 上限 `0` で遮断される）、非文字列要素はスキップ
    されます。Usage のように dict か確認して取り出してください。
- ここに文書化したブロックの**未知キー**は黙って無視されます（タイプミス検出
  なし）。表の正確なキー名を使ってください。タイプミスは既定値に戻り、
  `unsupported_reason` も設定しません。

手動ダウンロード用 tagger のマニフェスト例:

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

config で表現できない範囲（新しいマニフェストキーではなくコード拡張が
必要なもの）: 任意の前処理・画像変換（上記の固定 Pillow デコード / EXIF /
alpha 合成 / 縦横比維持 resize / 中央パディング列以外は不可、正規化も
3要素 mean/std のみ）；生成済み `padding_mask` 以外の追加入力（未知の
追加入力名は tagger を `unsupported` にします）；上記6形式以外のタグ
ファイル構文；異なる出力契約（主入力は 4 次元 `tensor(float)`、3 チャネル、
固定空間次元は `input_size` と一致、固定 batch は 64 以下；選択出力は
2 次元スコアテンソルで実行時行数=バッチ、列数>=タグ数、メタデータ型は
float/float16/double/整数/bool を許容、活性化は `sigmoid` と `none` のみ、
タグ数超過列は無視）；および既存 ID の表示順位置の変更（エンジン内の
`_MODEL_DISPLAY_ORDER` 更新が必要）。特殊な前処理や既存想定と違う出力形式の
モデルは、新しい manifest 項目を推測で足すのではなく、エンジン側の拡張を
レビュー付きで追加する必要があります。



## 公開API契約

この節は契約です。英語版 `README.md` を正本とし、`README_ja.md` は日本語訳です
（契約節・bench 節は要約を含み、英語版を優先します）。契約節の保証名一覧が
英語版と同じ層・同じ名前集合であることはテストで固定します。
`tests/test_public_api_contract.py` が `__all__` の名前集合、
下記の全名前の import 可能性、`__version__` と `pyproject.toml` の一致を固定して
います。保証名を増やすときは本節・`__all__`・`README_ja.md`・テストを同時に更新します。

### Layer A — 保証API

0.x 系では安定です。破壊的変更（[バージョニングと互換性ポリシー](#バージョニングと互換性ポリシー)）
だけが名前・引数の意味や既定値・戻り値を変更できます。

- 構築: `build_tagger`, `BuildResult`。`BuildResult.kind` は `ok` / `missing` /
  `unknown_model` / `unsupported` / `error` で、失敗は `kind` と `reason` で返し、
  「モデルが無いだけ」で例外を投げません。`tagger` は `kind == "ok"` のときだけ
  使用可能。`unsupported` は非 tagger モデル（`tagger is None`、`entry` あり）と、
  構築されたが推論に使えない tagger（`tagger` 非 `None`）の2形態があります。
  `missing` はモデルファイル欠落と構築時 `FileNotFoundError`（例: タグ CSV 欠落）を
  含み、後者では `entry`/`model_path` は `None` です。
- Captioner: `build_captioner`, `CaptionerBuildResult`, `CaptionerConfig`,
  `build_captioner_config`, `Florence2Captioner`、そのメソッド `generate` と公開属性
  `config`。`Florence2Captioner` のコンストラクタは `(config, get_string=None,
  intra_op_num_threads=0, *, model_files=None, tokenizer_path=None, base_dir=None)`。
  `get_string` / `intra_op_num_threads` / キーワード専用 `model_files`・
  `tokenizer_path`・`base_dir` は保証対象です。`model_files` は役割→ONNX パスの
  マッピングで4役割キーのみ受け付け、未知キー・パス以外・同一解決パス/inode の
  重複を `ValueError` で拒否します。`tokenizer_path` はトークナイザパスを上書きし、
  役割ファイルと解決パス/inode を共有すると拒否されます。通常ファイルでない直接
  指定は拒否、直接の `intra_op_num_threads` は正規化/クランプ、`get_string` は
  呼び出し可能必須、`base_dir` はパス必須、`config` は `CaptionerConfig` で
  `model_dir` は `pathlib.Path` 必須です。`CaptionerConfig` のフィールド名と既定値
  （`model_dir`, `image_size`, `normalize_mean`, `normalize_std`, `image_seq_length`,
  `bos_token_id`, `eos_token_id`, `pad_token_id`, `decoder_start_token_id`,
  `max_new_tokens`, `decoder_layers`, `decoder_attention_heads`, `decoder_head_dim`,
  `tasks`, `default_task`, `resampling`）は固定で、`tasks` は読み取り専用、ハッシュは
  検証済みフィールドに対して機能し、直接構築もマニフェスト経路と同じく
  `ValueError` で検証します（6つの resampling 名、非空タスクプロンプト、
  float32 安全な正規化値、符号付き64bit トークン ID を含む）。
  `build_captioner(model_id, models_root, *, onnx_threads=0, resource_root=None,
  get_string=None, base_dir=None)` は CPU 専用（`CPUExecutionProvider`、`device`
  引数なし）で、`models_root` の後に設定のみの同梱ルート `resource_root` を探し、
  4つの ONNX 役割と `tokenizer.json` をマニフェスト `network.files` から解決します。役割候補は
  `.onnx` 終端で役割名を1つだけ含むもの（複数役割 basename は無視）、複数候補は
  既定 `<role>_quantized.onnx` が一意なら優先し、それ以外は曖昧として拒否、同一
  ファイルの2役割割当は拒否。トークナイザ候補はルート `tokenizer.json` が一意なら
  優先、曖昧なら拒否。役割/トークナイザがマニフェストに無ければ固定配置へ
  フォールバックします。ランタイム準備は ONNX Runtime import 前に実行され、
  成功済み準備は再利用され、GPU 不可でもコアを安全に復元した準備は再利用されます
  （端末選択と失敗理由は保持）。未知/安全でないコア状態の準備失敗は CPU 準備で
  再試行し、失敗した GPU 選択と理由を保存・復元してから再試行します。CPU 準備も
  失敗すれば構築中止。`device` 省略は暗黙 auto の意味を保ちます。ORT ローダは
  `sys.modules` から完全なモジュールだけを採用し、外部修復後の再 import も
  行います。同一プロセスの tagger 用 DirectML コア（`device="auto"` が DirectML に
  解決する場合を含む）は captioner 構築前に準備する必要があります。
  `CaptionerBuildResult` は `captioner`, `entry`, `reason`, `model_dir`, `kind` を
  持ち、`kind` は同じ5語彙。非 captioner は `unsupported`（`captioner`/`model_dir`
  は `None`）、不正設定は `unsupported`（`entry`/`model_dir` あり）、
  `unknown_model` は `entry`/`model_dir` `None`、エントリ解決後の `missing`/`error`
  は両方保持し、`captioner` は `kind == "ok"` のみ使用可能です。
  `build_captioner_config` はマニフェスト `captioner` ブロックを `ValueError` で
  検証します（存在時はオブジェクト必須・未知キー拒否、正の整数は bool/float 拒否と
  実用上限・複合上限、`d_model` と `decoder_head_dim` は両方検証し
  `d_model // decoder_attention_heads` と一致、明示 null は拒否、正規化3要素は
  float32 で有限・std 非ゼロ・`(x-mean)/std` が `[0,1]` で有限、`tasks` は
  文字列→非空文字列オブジェクト、トークン ID は非負符号付き64bit 整数）。
  `preprocessor_config.json` は非ブロッキング open+fstat 後に通常ファイル・
  64KiB 実読み上限を確認し、欠落・非通常・置換・過大・解析不能・未知は
  `bilinear` へフォールバックします。役割重複は解決パスと `(st_dev, st_ino)` で
  検出し（`st_ino == 0` は inode 比較を省略）、トークナイザもパス/inode 共有を
  拒否。トークナイザは非ブロッキング open/fstat/read で読み、語彙サイズ上限は
  10,000,000、構築時にトークン ID を語彙と照合します。`generate` は encode の
  `.ids`、再利用前の生成 ID、実行時 logits 形状 `(1,1,vocab)`、decode 文字列を
  検証し、失敗は `ImportError` に正規化します。他3セッションの必須入力名
  （`pixel_values`, `input_ids`, `inputs_embeds`, `attention_mask`；追加入力は
  拒否しない）と出力形状を検証し、可変 sequence 次元は入力が動的必須（固定/0は
  拒否）、出力は動的または正（0拒否）、静的 logits は `(1,1,vocab)`、present KV
  の sequence は動的必須、比較可能な整数次元と型（hidden 次元
  `decoder_attention_heads * decoder_head_dim` を含む）を検証します（空 shape
  リスト・負の静的次元は rank/次元検査失敗、symbolic/`None` と未知型はスキップ）。
  デコーダ KV 層番号は `decoder_layers` と双方向で完全一致する正準10進名が必要です。
  非文字列/空白タスクプロンプトは画像前処理前に、0トークンに符号化される
  プロンプトは vision encoder 前に拒否。診断は単一行・有界（表示名100文字、パス
  200、例外型100、詳細500、制御文字エスケープ、一覧は最大5件+件数）。
  `generate(image, task_prompt, stop_checker=None)` は単一画像入口で
  `(text, cancelled)` を返し、トークンごとに `stop_checker` を確認します。
  画像ループ・ファイル書き込み・停止 UI は呼び出し側、同一インスタンスの並行
  呼び出しは非保証。`tokenizers` は任意 extra のみで、パッケージ import は
  `tokenizers` も ORT も読み込みません。モデル資産は同梱しません。
- バッチ: `collect_tag_results`, `TaggingResults`, `run_tagging`, `PipelineHooks`,
  `PipelineResult`, `EngineItemContext`, `ItemStatus`。結果は入力順と対応を保ち、
  失敗・破損・キャンセル項目はその位置で `None`（`collect_tag_results`）、1件の
  失敗で全体を中断しません。
- ストリーミング: `iter_tag_results`, `StreamItem`, `duplicate_output_indices`。
  `iter_tag_results` はサイズ付き・インデックス可能な列のみ受け付け（`str` /
  `bytes` / mapping / set / 一般 iterable は `TypeError`）、入力を**完了順**で
  1件ずつ `StreamItem`（`index`, `path`, `status`, `result`, `scores`, `error`）
  として返し、全 index をちょうど1回返します。`status` は `success` / `corrupt`
  （画像読込失敗）/ `error`（推論失敗または非対応）/ `cancelled`（推論前停止）。
  `error` は `"TypeName: message"` 文字列で例外オブジェクトは保持しません。
  `cancelled` の `error` は理由文字列 `stopped` です。
  状態機械は順序保証バッチ経路と同じ（eligibility、prep pool、pixel budget、
  1バッチ1推論試行、分割再試行・失敗時 halving）で、結果を返すタイミングだけが
  異なり、書き込み・ASK・会計フックはありません。遅い消費者は新規投入を止め、
  保持メモリは入力リスト・index ごとの管理情報・処理中ウィンドウのみ。停止/エラー
  残りは1件ずつ生成します。バッチは実効 batch まで形成され、ウィンドウ満杯だけ
  では早期 flush せず、末尾では prepared を保持せず流します。`raw_scores=True` は
  同じ推論のスコア行を float64 コピーで返し（`infer_prepared_scores` と同じ値）、
  提供不能な tagger は最初の結果前に `TypeError`。この両方提供の保証経路は
  `OnnxTagger.infer_prepared_with_scores` で、第三者の `infer_prepared_scores` +
  非公開 `_postprocess_scores` fallback は best-effort で保証外です。
  `raw_scores=True` は直列フォールバックでは利用不可。停止は各配送前とスケジュール段階で確認され、新規
  投入・推論を止め、未開始準備をキャンセルし、`stats` に `stopped_at` を記録し、
  残りを `cancelled` にします（推論済み・分類済み項目は状態維持）。`close()` /
  `break` / 消費側例外は新規投入停止・未開始キャンセル・実行中待機・プール解体・
  未配送破棄（件数記録）を行います。コンテキストマネージャは無く、`break` 時は
  `close()`（例 `contextlib.closing`）を使ってください。`break` のみで close しないと
  worker pool が garbage collector 実行まで残ります。`stats` は実際に返した
  項目までを反映し、`stream`, `stream_raw_scores`, `stream_yielded`,
  `stream_errors`, `stream_cancelled`, `stream_dropped` と有効値キーを追加します。
  全ストリーミングキーは `iter_tag_results` 呼び出し時にリセットされ、未開始
  close や入力 `TypeError` でも前回値を残しません。カウンタは run 完了または
  close 時に確定し、実行中サスペンド中は 0 を示します（項目ごとの途中経過では
  ありません）。最初の項目要求前 close は入力件数を `stream_dropped` に記録し、
  入力 `TypeError` は総数未定義で 0 のまま。
  `onnx_threads_setting` はセッションを再構築せず自動 worker 数の入力のみで、
  tagger の構築時値との不一致は `stream_onnx_threads_mismatch` に記録します
  （`onnx_threads` 属性公開時のみ検査）。`duplicate_output_indices(image_paths,
  output_path_for, *, casefold=True)` は `{重複 index: 最初の index}` を返し
  何も書きません（重複の扱いは呼び出し側）。
- 単一画像・生スコア（`OnnxTagger` のメソッド）: `prepare_one`,
  `infer_prepared`, `infer_prepared_scores`, `infer_prepared_with_scores`,
  `tag_image_file`。`infer_prepared_with_scores` は1回の推論で
  `(results, scores)` を返し、`scores` は `(len(prepared_list), len(tags))` の
  float64 コピー（pad 行除去、空入力は `([], (0, n_tags))`）。公開属性:
  `effective_provider`, `session_providers`, `input_batch_dim`,
  `unsupported_reason`, `model_id`, `tags`, `inference_config`。`session` 属性の
  直接参照は非保証。
- 型: `TagResult`, `TagPrediction`, `TagMeta`, `TagCategory`, `PreparedItem`,
  `InferenceConfig`, `ModelEntry`, `OnnxTagger`。
- レジストリ・設定: `discover_models`, `get_model_entry`,
  `primary_onnx_file_name`, `build_inference_config`, `load_selected_tags`,
  `discover_labels_csv`, `filter_tags_by_solo_rule`。
- しきい値・自動値: `seed_thresholds_limits`, `thresholds_limits_for_tagger`,
  `model_default_threshold`, `model_default_limit`, `resolve_batch_workers`,
  `auto_batch_value`, `auto_workers_value`。`resolve_batch_workers(...,
  max_batch=None)` はモデル宣言の任意 batch 上限を受け付け、正の整数は自動値と
  明示 `batch_setting` の両方をクランプし拒否しません。省略時は従来結果。
- バージョン・実効値: `__version__`, `engine_version()`, `ort_version()`,
  `preprocess_version()`, `PREPROCESS_VERSION`, `tagger_identity()`。
  `tagger_identity()` はフラット dict で、キーはちょうど `model_id`,
  `weights_partial_fingerprint`, `weights_fingerprint`, `preprocess`,
  `engine_version`, `ort_version`, `preprocess_version`, `effective_provider`,
  `providers`, `input_batch_dim`, `unsupported_reason`, `tag_count`,
  `tags_fingerprint`, `input_size`。`weights_fingerprint` は
  `weights_partial_fingerprint` の別名（サイズ+先頭/末尾1MiB ハッシュ、読めなければ
  `"unavailable"`）、`providers` は provider 名のみ、`preprocess` は
  `InferenceConfig` の該当フィールド。キー追加は加算的、削除/改名は破壊的変更。
- ログ注入: `set_log_fn`。

### Layer B — 配布統合API

保証対象ですがマイナーリリースで変更可能で、変更ごとに CHANGELOG 記載が必要です。

- `prepare_runtime`, `prepare_failure_reason`, `preload_gpu_dlls`,
  `set_default_base_dir`。`base_dir`/`models_root` 引数はパス、デフォルト base
  ディレクトリは `set_default_base_dir` に引数なし callable として注入し、引数
  省略時に使用します（パスを渡すと最初の呼び出しで失敗）。未注入時はパッケージ
  ディレクトリの親（`tagger_engine/..`）で、カレントディレクトリではありません。
  ORT 未ロード時は tagger/captioner 構築が import 前にランタイム準備を行います。
  captioner 構築は成功済み準備もコア安全な GPU 不可準備も無いときだけ CPU 準備を
  実行します。準備の再利用、失敗時の CPU 再試行と GPU 選択/理由の保存・復元、
  失敗時 `prepare_failure_reason()` による中止、ONNX Runtime import 失敗キャッシュ
  のクリア、`sys.modules` の完全モジュールのみ採用と部分初期化待ち・修復後再試行、
  DirectML tagger と captioner の同一プロセス利用時は tagger 用に
  `prepare_runtime(base_dir, device=...)` を先行、の各契約は上記 Layer A の
  captioner 説明どおりです。
- `make_session`, `resolve_providers`, `classify_provider`, `GPU_PROVIDER_NAMES`,
  `last_runtime_fallback_reason`。`resolve_providers` の戻り値型は
  `list[str | tuple[str, dict]]`。
- `tagger_engine.providers` から: `gpu_runtime_dir`, `gpu_runtime_ready`,
  `gpu_runtime_partial`, `route_from_vendor_ids`, `resolve_runtime_route`,
  `prompt_kind_for_device`, `enumerate_gpu_vendor_ids`, `has_nvidia_gpu`。
- 較正コア（`tagger_engine.calibration` から再輸出）:
  `CALIBRATION_SCHEMA_VERSION`, `CALIBRATION_MATERIAL_SOURCES`
  （`original` / `augmented` / `synthetic` / `mixed` / `unknown`）,
  `CALIBRATION_COMPOSITIONS`（`measured` / `synthetic` / `safe_fallback`）,
  `CalibrationValues`, `CalibrationSample`, `CalibrationSelection`,
  `CalibrationAutoResolution`, `CalibrationContext`, `CalibrationApplication`,
  `CalibrationTransition`, `select_calibration`, `resolve_auto_calibration`,
  `resolve_batch_workers_with_calibration`, `calibration_payload_problems`,
  `calibration_save_problems`, `make_calibration_payload`,
  `serialize_calibration`, `deserialize_calibration`, `apply_calibration`,
  `calibration_proposal_suppressed`, `transition_calibration_storage`。
  `resolve_auto_calibration` と `resolve_batch_workers_with_calibration` の
  `provider_class` は `classify_provider` の語彙（`"gpu"` / `"cpu"`）を渡します。
  それ以外（`"directml"` など）は表引き失敗として扱います。安全側候補を採用
  するのは表引きの結果を必要とする自動項目がある場合だけで、明示設定と較正値で
  両項目が埋まっていれば（固定次元も無ければ）安全側へは倒さず `reason` は
  `ok` です。候補選択は
  batch 1〜64・workers 1〜16 のクランプ範囲内のサンプルだけを見て、範囲外
  サンプルはクランプせず除外します。サンプルは `CalibrationSample` または
  Mapping で、認めるキーは `batch` / `workers` / `throughput` / `failed` です。
  成功サンプルの Mapping にそれ以外のキー（`cancelled` や `error` など）がある
  場合は不正サンプルとして除外します。失敗・キャンセル・エラーは `failed` の
  真値で表し（`True`・`1`・非空文字列・真値判定が例外を投げる値も失敗とする
  fail-closed）、失敗サンプルの Mapping は診断キー（`error` など）が付いていても
  条件が妥当なら失敗条件として記録し、失敗条件とその条件以上（batch/workers の
  両方が同じか大きい）を除外します。同一条件の重複計測は最大スループットへ集約し、
  失敗が 1 件でもある条件は失敗として扱います。採用は、呼び出し側が渡す割合
  （値域検証あり）で最大スループットの膝点に届く最小構成です（判定不能では
  採用しません）。固定 batch 次元はモデル宣言上限より優先し（上限を超える固定
  次元も保持）、明示設定・較正値・表引きよりも優先します。固定次元が無いときは
  モデル宣言上限が自動値と明示値をクランプします。表引きの結果を必要とする
  自動項目があり、表引きが失敗した場合は安全側候補（`batch=1, workers=1`、
  固定次元時は `batch=固定次元, workers=1`）を全体確認なしで採用します。
  明示設定と較正値で両項目が埋まっていれば安全側へは倒さず `reason` は `ok` です。解決結果の `reason` は `ok` / `table_failed_safe`、
  `batch_source` / `workers_source` は `fixed` / `explicit` / `calibration` /
  `table` / `safe_fallback` です。保存形式は必須のスキーマ版、アプリ、モデル
  同一性、実効 provider、onnx_threads、材料の出所区分、batch、workers、構成区分、
  全体確認有無を持ちます。未知キー・版欠落・未来版・範囲外・NaN/無限大・数値で
  あるべき位置の bool/文字列・符号化できない文字列（孤立サロゲート）・宣言上限
  超え（固定次元なし）・固定次元と矛盾する値は適用せず表引きへ戻します。モデル
  同一性・実効 provider・onnx_threads・固定次元との batch 不一致は旧結果を
  無効化し、`max_batch` の変更は保存済み batch が新しい上限を超える場合（かつ
  固定次元が無い場合）だけ、材料の出所区分の変更は context が指定したときだけ
  無効化します。合成構成は全体確認が通るまで保存しません。`safe_fallback` は
  全体確認を要求しませんが、安全側候補の定義（workers=1、batch 1 または文脈の
  固定次元）と一致する場合だけ保存・適用します。固定次元は
  `context.fixed_batch_dim` からのみ分かるため、固定次元の `safe_fallback`
  （`batch=固定次元, workers=1`）は context を渡したときだけ保存・適用・提案
  抑止を通ります（context 省略時は `batch=1, workers=1` のみ）。
  `calibration_payload_problems`、`calibration_save_problems`、
  `serialize_calibration`、`apply_calibration`、`calibration_proposal_suppressed`、
  `transition_calibration_storage` は dict とその JSON 文字列の両方を受け取り、
  解釈不能・深すぎる入れ子・意味的に不正な入力は不適用に倒します（遷移の
  payload は常に dict で返します）。`calibration_payload_problems`、
  `calibration_save_problems`、`serialize_calibration`、
  `calibration_proposal_suppressed` は `context=None` を条件照合の省略として
  扱い、`apply_calibration` と `transition_calibration_storage` は実
  `CalibrationContext` を必須として `None` や非 context を problems 付きの
  不適用・dropped に倒します。`serialize_calibration` は文字列入力を解釈
  して dict を直列化するため二重エンコードしません。`deserialize_calibration` は
  JSON テキストを受け取ります。`make_calibration_payload` と
  `deserialize_calibration` は形式検証のみで保存可能を意味しません（保存ゲートは
  `calibration_save_problems` または `serialize_calibration`）。注入する較正値は
  明示設定と区別する `CalibrationValues` 型で渡し、自動（0）の項目にだけ効きます
  （片側 `None` は項目ごとに表引きへフォールバック）。明示設定は較正値で
  上書きしません（固定 batch 次元は別のより高優先の制約で、明示 batch も上書き
  します）。提案抑止は有効な保存結果（dict または JSON 文字列）または明示設定に
  よる純粋判定です。保存層の遷移は再較正失敗時に条件が変わっていない旧有効結果
  だけを保持します。較正が失敗・キャンセル・判定不能だったときは呼び出し側が
  `new=None` を渡します（`safe_fallback` などの代替 payload を渡すと正当な新結果
  として旧結果を上書きします）。
- 較正の子プロセス監督と掃引（`tagger_engine.calibration_sweep` から再輸出）:
  `SUPERVISION_SCHEMA_VERSION`, `SweepCondition`, `SweepResult`,
  `SupervisionResult`, `supervision_payload_problems`,
  `write_supervision_result`, `run_supervised_condition`,
  `run_calibration_sweep`。`run_supervised_condition` は子プロセスを1つ起動し
  （シェル・補助プロセスなし、標準入出力・標準エラーは DEVNULL）、呼び出し側が
  一意に発行する実行識別子・絶対化した結果パス・batch/workers 条件を環境変数で
  渡します（`run_id` は実行ごとに一意、`result_path` は同時実行で共有しない排他
  パスが契約）。`env` を指定した場合は環境を丸ごと置換し（`os.environ` を継承
  しない）、監督用の環境変数を上書き付与します。結果は結果ファイルだけから読み、
  通常ファイルであること（symlink・FIFO・デバイス・Windows の reparse point・
  プロトコル上限超過・非 UTF-8・重複 JSON キーは拒否）と、スキーマ版・実行
  識別子・batch/workers 条件が一致し complete であることを要求します。部分結果・
  古い結果・識別子不一致・不正結果・非ゼロ終了・error 付き ok 結果は採用せず、
  結果パスに残る古いファイルは起動前に削除します。結果パスは親ディレクトリだけ
  解決して最終名を保持した絶対パスにし、そこに既存の symlink があればリンク自体
  だけを削除してリンク先実ファイルは保持します（後から作られた symlink は拒否）。
  `SupervisionResult.adopted` は status ok・payload スキーマ・returncode 0（整数）・
  recovered true（bool）・problems 空を検証し、error を伴う ok payload は採用
  しません。条件単位タイムアウトは子を
  terminate し、呼び出し側指定の余裕幅後に kill してタイムアウト失敗を返します。
  キャンセルは子を終了させ結果ファイルを消して payload を返さず、タイムアウト・
  キャンセルで回収できなかった場合は problems に明記し `recovered=False` と
  分かる場合は pid を返します。時計が NaN/無限大を返す／例外を投げる場合も無限
  待ちせずタイムアウトへ倒し、spawn 後の例外（KeyboardInterrupt を含む）でも子を
  止めて結果ファイルを消してから再送出します。POSIX では spawn が返す `subprocess.Popen` について、spawn 時にプロセス
  グループを捕捉しますが採用するのは pgid == 子 pid の場合だけです。監督 kwargs を
  無視して別グループに入ったカスタム `spawn` や、子を wait して回収してから返す
  `spawn`（pgid 検証不能）ではグループ信号を使わず直接の子のみを終了し、problems
  にグループ信号無効を明記、`recovered=False`・不採用として掃引を中断します。
  実 Popen でないラッパーハンドルは直接の子のみでプロセスグループ保証なしです。
  本番の spawn は `subprocess.Popen` を返す契約です。
  タイムアウト・キャンセル時は
  グループへ SIGTERM → 余裕幅後 SIGKILL を行い、リーダー終了後もグループ残存を
  確認して終了・回収します。正常終了でも捕捉グループに子孫が残っていれば終了
  させたうえで invalid（不採用）にします。このグループ検査は捕捉したプロセス
  グループに残る子孫だけが対象で、setsid/setpgid でグループを離脱した孫は検出
  できず ok になり得ます。監督者が subreaper の場合、死んだ孫がゾンビとして
  グループに残りグループ生存確認が成功し続けて grace+recovery を使い切ることが
  あります（fail-safe 側で孤児化はしません）。Windows は直接の子の terminate/kill
  のみで、孫プロセスを含むツリー終了は保証しません（Job Object 未導入）。子は
  孫プロセスを作らない契約ですが Windows では監督側で防止しません。`spawn` は
  監督 kwargs（POSIX の start_new_session、Windows の creationflags、shell・env・
  cwd・stdin/stdout/stderr）を遵守し、子を待たず回収せずに返す契約です（子を
  wait/回収すると pgid 検証不能として不採用）。子生成後に spawn 自身が例外を投げる
  場合は spawn 側が子を後始末します（監督者はハンドルを受け取れません）。
  `write_supervision_result` は検証済み結果ファイルを原子的に
  書きます。`run_calibration_sweep` は呼び出し側が渡す測定 callable を受け
  （材料の取得・構成・検証はエンジンが行わない）、呼び出し側指定の刻み・天井で
  最小条件から昇順に掃引します（天井は上限で、刻みが一致した点だけを測る。刻みは
  天井以下であること）。失敗条件とその条件以上を除外して残りで継続し、予算超過
  （時計が非有限・例外の場合を含む）は判定不能として payload を返さず、較正の
  保存ゲートを通った payload だけを返します（合成構成は全体確認必須、安全側採用は
  全体確認より優先）。キーが存在して非 None の error（空文字を含む）が付いた ok
  Mapping／子結果、非ゼロまたは欠落した returncode の ok 監督結果、回収不能な子は
  失敗として扱い、`failed` は真の bool のみ受理します（非 bool は失敗）。回収不能時
  は掃引を payload なしで中断します。POSIX の pgid 不一致・pgid 検証不能で正常終了
  した子は status ok にグループの問題と `recovered=False`・`adopted=False` が付き、
  掃引では失敗として剪定されます。`max_batch` は `context.max_batch` を緩めず締める方向
  のみ有効です。`rejected` の掃引結果は判定不能な選択（不採用）と payload なしを
  返します。タイムアウト・余裕幅・回収上限・ポーリング間隔・予算・刻み・天井は
  固定既定値を持たない検証済み引数です。
- 較正材料テストチャート（`tagger_engine.calibration_material` から再輸出）:
  `MATERIAL_MANIFEST_SCHEMA_VERSION`, `CHART_ALGORITHM_VERSION`,
  `CALIBRATION_MATERIAL_PROVENANCES`, `CalibrationChartSpec`,
  `CalibrationMaterial`, `CalibrationMaterialFetch`,
  `material_source_for_provenance`, `default_chart_specs`,
  `render_calibration_chart`, `material_manifest_problems`,
  `verify_material_files`, `generate_calibration_charts`,
  `load_calibration_material`, `fetch_calibration_material`。
  `generate_calibration_charts` はテストチャート群と版・ファイル一覧・SHA256・
  サイズ・形式・解像度・圧縮構成のマニフェストを決定論的に生成します（時刻なし）。
  `material_manifest_problems` と `verify_material_files` はマニフェスト・
  SHA256・通常ファイル・形式・寸法を検証します。`generated_test_charts` では
  `verify_image_headers` の値に関係なく、バイト列から符号化マーカー（JPEG は
  セグメント走査で progressive SOF2・4:4:4 サンプリング、WebP は先頭チャンク
  FourCC の VP8L/VP8）も検査します。`fetch_calibration_material` は
  明示呼び出し時だけ Release 資産 URL を取得し、全ファイルを検証して版ごとに
  キャッシュし、同じ版は再取得しません。取得失敗・オフライン・破損・ハッシュ／
  サイズ不一致では material=None の失敗を返し、較正は判定不能として保存せず
  表引き自動値へ戻します。取得・検証の所要は elapsed_s で別途返し、較正本体の
  予算には含めません。材料出所は generated_test_charts → synthetic、
  extracted_real → original に対応し、`CalibrationMaterial.material_source` を
  `run_calibration_sweep` へ渡すことで保存結果へ残せます。実画像抽出の実装は
  含みません。構成表・決定論性・デコードコスト実測結果（形式別中央値比は
  JPEG 0.97x / PNG 0.91x / WebP 0.92x で全て 0.8x〜1.25x 内、計測範囲内で
  形式別同等。ただし固定の実画像参照セット・charts/real 比・ms/Mpx・実測環境の範囲内）は
  [較正材料（テストチャート）](#較正材料テストチャート) を参照。
### 保証外

- 上記以外の名前。特に `tagger_engine.text_io` 全体、アンダースコア始まりの全名前、
  `tagger_engine.providers`・`tagger_engine.calibration`・
  `tagger_engine.calibration_sweep`・`tagger_engine.calibration_material` の
  Layer B 名以外のサブモジュール import は内部実装で予告なく改名され得ます。
- 次の名前はどちらの層にも含まれず **`__all__` からも削除済み**です:
  `DEFAULT_CHARACTER_THRESHOLD`, `DEFAULT_TAG_OUTPUT_CAP`,
  `flatten_alpha_to_rgb`, `make_cpu_session_options`,
  `normalize_hidden_onnx_value`, `pixai_fallback_entry`, `resampling_filter`。
  0.2.0 で `__all__` から外し、パッケージルート再輸出も止めました。必要なら定義
  サブモジュール（`tagger_engine.core`, `tagger_engine.registry`）から import
  しますが、そこでも非保証です。`__all__` は現在98名（Layer A/B のみ）。

### 振る舞い契約

- import 副作用なし（ファイル書き込み・設定読み込み・デバイスプローブなし）。
  Qt 非依存で PySide6 を import しません。モデル資産は同梱せず、モデル・ラベル CSV・
  出力・base ディレクトリは呼び出し側が用意します。`tokenizers` は任意 extra で、
  import 時に `tokenizers` も ORT も読み込みません。`base_dir` 省略時は
  `set_default_base_dir` callable が注入されていればそれ、無ければパッケージ親
  （カレントディレクトリではありません）を使います。アプリ設定ファイルは読みません。
- 実行経路は2つ: `run_tagging`（および `collect_tag_results`）は tagger が
  パイプライン interface を持てばバッチパイプライン、持たなければ直列
  `infer_batch` フォールバック。両経路は契約を守り、差異は明記された箇所のみです。
- `unsupported_reason` が設定された tagger はパイプライン経路で eligibility 専用
  モード: 推論せず、workers=1、batch=1（モデル固定 batch 次元があればその次元）、
  stats dict が渡されたときだけ `stats["final_cap"]=0`、到達可能な全項目を
  `error` にし `reason` は空（unsupported 理由を項目へコピーしない）。
- 実効 batch: モデルの `inference.max_batch` があれば自動 batch と明示
  `batch_setting` の両方を実効 provider クラス（`gpu`/`cpu`）の上限へクランプ
  （超過は拒否せず切り下げ）。`effective_batch` と `stats["final_cap"]` は上限適用後
  の値を報告し（推論失敗時 halving でさらに下がることは従来どおり）、
  `stats["batch_hist"]` は実際に推論した batch を記録。キー無しは従来どおり。
  ONNX 固定 batch 次元は上限より優先。上限はパイプライン入口のみで、低水準
  呼び出しはクランプしません。
- フック例外の扱い: `write_fn` の通常例外/未知 return kind はその項目の `error`
  （両経路）。ただし `account(...)` を先に呼んでいれば `written` のままで二重計上
  しない。`MemoryError` と他の `BaseException` は伝播。`on_accounted` の通常例外
  はログして無視、`MemoryError` と全 `BaseException` は伝播。`relative_path_for` は
  パイプラインでは致命的、直列では項目 `error` で継続。`output_path_for` /
  `ask_target_fn` は両経路で致命的。`exists_fn` は eligibility と ASK flush で
  致命的、停止掃引ではパイプラインの `mode="skip"` / resolver 無し `mode="ask"`
  のみ参照し例外は停止後致命的、書き込み時再検査は write 段で捕捉され通常例外は
  項目 `error`（直列はラップなしで致命的）。`resolve_ask_fn` は ASK flush と
  `mode="ask"` のパイプライン書き込み時再検査で致命的（write 段捕捉時は項目
  `error`）。パイプラインの eligibility と停止掃引では呼ばれません。直列経路では
  自身の eligibility 段階でも呼ばれて致命的（ラップなし）で、書き込み時再検査でも
  ラップなしで致命的です。`progress_cb`, `log_fn`, `localize`,
  `stop_checker` は両経路で伝播し捕捉しません。`log_fn`/`localize` はパイプライン
  のみ使用し、直列はモジュール logger を使います。
- 致命的エラー: パイプラインは `_fatal_cleanup` が先に走り、現在の head から
  連続して到達した（eligibility 結果または context がある）項目だけを確定し、
  未到達は状態一覧にも `failed` にも入れずに例外を再送出。直列は cleanup 無しで
  例外伝播し部分 `PipelineResult` を返しません。`_fatal_cleanup` 自体の例外は
  元の例外を置き換えて伝播します。構築時失敗（`OnnxTagger(...)` の例外）はこの
  cleanup 対象外で、`build_tagger` の `kind`/`reason` で返るか `make_session` が
  直接送出します。
- フックと進捗コールバックはコーディネータスレッドから直列に呼ばれます。前処理
  worker はエンジン所有で終了時に必ず shutdown されます。
- 進捗は項目確定後に予算で間引いて通知。パイプラインは `done % step == 0 or
  done == total`、直列は `(index+1) % step == 0 or index == total-1`。停止時の
  パイプラインは最後に `total`/`total` を呼び、直列は閉じの呼び出し前に抜けるため
  最後の通知は停止前の間引きチェックポイント（`total` 未満になり得る）。
- 停止時（パイプライン）は推論済み項目を確定・書き出しします。ただし既に
  `error`/`corrupt` の項目は状態維持、`mode="ask"` で `resolve_ask_fn` があり
  推論中に出力が現れ書き込み時再検査で停止を検知した場合は `cancelled`、
  `mode="skip"`（または resolver 無し `mode="ask"`）で推論中に出力が現れた場合は
  `skipped_existing`（書き込みなし）。停止が届かない残りは `cancelled`（理由
  `stopped`）ですが、重複は先に分類されどのモードでも `skipped_duplicate`
  （`skipped` 集計）、既存出力は `mode="skip"` または resolver 無し `mode="ask"`
  でのみ `skipped_existing` を維持し、それ以外（既定 `overwrite`、`append`、
  resolver あり `ask`）は `cancelled` です。
- 停止時（直列）は残り全項目（重複・既存含む）を `cancelled`（理由 `stopped`）と
  し `errors`/`failed` に数えます。停止後は重複/既存の区別をしません。
- `PipelineHooks.mode` は `overwrite`（既定）, `append`, `skip`, `ask` のいずれか
  ですが両経路とも検証しません。未知値はどの分岐にも合わず `decision = None` の
  まま書き込まれます（`overwrite` 扱いではなく decision も記録しない）。
  `ItemStatus.status` は `written`, `unchanged`, `corrupt`, `error`,
  `skipped_existing`, `skipped_duplicate`, `cancelled`。`reason` は人間可読文字列で
  機械解析しません。`PipelineResult.errors` は `error`/`corrupt`/`cancelled` の
  合計です。
- 同一 tagger/captioner インスタンスへの並行呼び出しは非保証（呼び出し側で直列化）。
- マルチプロセス: インスタンスは使用プロセス内で構築します。tagger/session の
  pickle は非保証。ランタイム準備（DLL ミラー、マニフェスト修復、コア入替）は
  `gpu_runtime/` と ORT `capi/` のファイル変更なので、子プロセス開始前に親で
  1回行う必要があります。`build_tagger` → `OnnxTagger(...)` → `prepare_runtime()`
  は各プロセスで再度走り、「準備済み」高速路はありません。安全な手順は、親で
  準備してから子で推論開始前に構築する（他プロセス推論開始後の構築は非保証）、
  各プロセスが準備時と同じ `device` を渡す（既定 `cpu` の子は元コア復元を行い
  他プロセスの DirectML 入替を戻す）、準備（構築）を2プロセスで同時実行しない、
  です。構築済みインスタンスからの並行推論は問題ありません。自動値はプロセス
  単位で、プロセス数で割るのは呼び出し側の責務です。

### Providers

- 検出・選択・フォールバックはエンジン内。`device` は `auto` / `cpu` / `cuda` /
  `directml`、空文字・`None`・その他は `auto` 扱い。既定は入口ごとに異なり、
  `build_tagger(device="cpu")`、`make_session(prefer="auto")` です。
- `auto` はこの ORT ビルドが提供する provider と各 GPU ルートの `gpu_runtime/`
  準備状態を確認し、利用可能なルートだけを対象にします。複数可能なら
  `has_nvidia_gpu()`（`nvidia-smi` プローブ）を先に確認して CUDA、否なら GPU
  vendor ID を列挙して NVIDIA なら CUDA、それ以外（列挙失敗・空含む）は DirectML。
  検出ルートを先に、次に他の GPU ルート、最後に CPU を試します。利用可能ルートが
  無ければプローブも列挙もせず CPU を返し、入口で理由スロットをクリア済みなので
  `last_runtime_fallback_reason()` は理由なし。
- `prompt_kind_for_device` は Windows 向けの起動プロンプト契約です。`auto` で
  `has_nvidia=False` かつ vendor IDs が欠落・空の場合は `directml` を返します
  （DirectML は Windows 専用）。非 Windows の呼び出し側は DirectML の導入を
  提案しないでください。`enumerate_gpu_vendor_ids()` は PowerShell CIM、
  `nvidia-smi`、`pnputil /enum-devices /connected /class Display`、続いて
  レジストリのディスプレイアダプタクラスと PCI 列挙を順に試し、最初に
  ベンダーIDが得られた経路で確定します。
- 利用可能ルートが1つだけで検出ルートと異なる場合も候補リストは空でないため
  プローブ/列挙は走り、理由スロットに `auto fell back from <detected> to
  <eligible>` を記録します。1つが検出ルートと同じならスロットは空のまま。
- 明示 `cuda`/`directml` は provider が提供されていれば readiness ゲートなしで
  試し、提供されていなければ理由を記録して CPU を返します。
- `resolve_providers()` は準備の副作用を持ちます: 既定 ORT モジュールかつ未ロード
  なら決定前に `prepare_runtime(base_dir, device=prefer)` を呼び、最初の import 前
  にコア入替を行います。明示モジュール指定時・既ロード時・`cpu` 解決時はスキップ。
  `make_session` は別入口で、既定モジュールかつ未ロードなら provider 解決の前に
  `prepare_runtime(base_dir, device=prefer)` を呼ぶため、`make_session(prefer="cpu")`
  も準備（コア復元）を行いますが `resolve_providers("cpu")` は行いません。
- `resolve_providers()` は入口で理由スロットをクリアし、`device="cpu"` や ORT
  欠落の `auto` は古い理由を出さず理由なし、明示 `cuda`/`directml` で ORT 欠落は
  フォールバック理由を記録します。
- フォールバックはセッションで止まり、`make_session` はセッション作成失敗時に
  CPU で再試行しますが他の GPU ルートは試しません（`auto` の「他 GPU ルート」は
  `resolve_providers` でセッション前に決定）。CUDA/CPU 経路の再試行理由は
  `<label>: session creation with [...] failed (...); retrying on CPU`、作成後に
  実効 provider が異なる場合は `<label>: requested [...] but the active provider
  is <name>; GPU inference is not in effect` を記録します（DirectML は候補ごとの
  理由）。
- `build_tagger` は device 起因で失敗せず、使えない GPU ルートは CPU セッションに
  なります。`make_session` 自体は失敗可能（ORT 不可で `ImportError`、CPU セッション
  作成失敗は伝播）。失敗した GPU 試行後の CPU フォールバックだけが握られます。
- ランタイム復元範囲: 必須 `capi/` ファイル、マニフェストが `capi/` に宣言する
  ファイル、残留記録のあるファイル、`<name>.bak` stem 候補。復元集合内では自分の
  ものと証明できる（または欠落）ファイルは利用可能なバージョン stamp 付き `.bak`
  から復元、stamp 無し `.bak` は報告、`.bak` 無しの入替ファイルは報告、自分のものと
  証明できないファイルは黙って触りません（他人のファイル横の古い `.bak` で上書き
  しない）。復元集合外の `.bak` は復元せず検証済み復元も妨げず、残留として記録・
  ログします（単にコピーされた provider DLL はこの集合外ケースのみ残留注記から
  除外）。`capi/` にコピーされない `DirectML.dll` は集合外で、横の `.bak` は残留
  注記であり復元ではなく `capi/` を触りません。`runtime_residue_notes()` は診断
  ヘルパー（非保証）で各 `prepare_runtime` 開始時に更新され、復元経路に到達しない
  起動では古い残留を報告しません。
- 配布物流（DLL ミラー、マニフェスト修復、コア入替）はエンジンが注入パスで行い、
  ダウンロードと配布物生成はアプリの責務。入替は ORT import 前必須、import 後は
  非保証。ORT 版はエンジン所有で `cpu`/`gpu`/`directml` extra すべて `1.23.0` 固定、
  呼び出し側は ONNX Runtime provider extra（`cpu`/`gpu`/`directml`）を1つ選択し、
  任意の `captioner` extra は選んだ provider extra と併用できます（`[cpu,captioner]`）。
- DirectML アダプタ選択の候補順は
  1. `("DmlExecutionProvider", {"performance_preference": "high_performance"})`
  2. `("DmlExecutionProvider", {"device_id": 0})`
  3. `CPUExecutionProvider`
  `resolve_providers()` はこの列を返し、`make_session()` が各候補を別セッションとして
  試します。返り値をそのまま `onnxruntime.InferenceSession` に渡しても再試行・
  実効 provider 検証の意味は得られません。候補はセッション作成例外、または作成後
  `session.get_providers()[0]` が `DmlExecutionProvider` でない場合に失敗（不正
  provider オプションは例外にならず CPU で動くため実効 provider 確認が必須）。
  最終 CPU セッション作成失敗は伝播。全 DirectML 試行で
  `enable_mem_pattern=False`、`execution_mode=ORT_SEQUENTIAL` を強制し、呼び出し側
  所有の `SessionOptions` はその2フィールドだけ候補試行中に変更し返却前に復元、
  最終 CPU フォールバックは元のオプションで作成します。
- `last_runtime_fallback_reason()` は単一スロット（ログではない）で、候補失敗は
  上書きし合い、成功した DirectML セッションはクリアし、最終 CPU 理由は最後の候補
  失敗詳細を保持。CUDA/CPU 経路も後の「requested ... but active ...」理由が前を
  上書き。`auto` のルート理由（例 `auto fell back from cuda to directml`）は後の
  候補成功でも保持されます。
- 実効アダプタ名は非保証で、`tagger_identity` の `providers` は provider **名のみ**。
  高性能アダプタ優先は best effort で、iGPU+dGPU 環境で discrete GPU が選ばれるかは
  未検証です。

#### モデル×provider 検証状況

検証はモデル×実行プロバイダ単位です。「実測」は下記環境での記録あり、「未検証」は
結果を主張しないことを表します。captioner 行は別計測で、同じ画像に文書化された
task prompt で `Florence2Captioner.generate` を2回（初回と温まった2回目、raw/post
分割なし）実行した結果です。モデル別の行は既存の検証画像 1 枚
（520×420 RGB の検証画像 1 枚）について、provider ごとに同じ画像で 2 回の呼び出しを
この順で実行した結果です — 先に raw スコア呼び出し（`infer_prepared_scores`）、
次に後処理込み呼び出し（`infer_prepared`）。2 回目は温まった状態（初期化・カーネル
準備済み）で実行されるため、その時間を raw 呼び出しの時間と単純比較することは
できません（初回呼び出しには初期化が含まれ得るのは全モデル共通です）。PixAI の
バッチ数値は以前の 10 枚計測の値です。所要時間は WSL2・RTX 4070 12 GB・
ONNX Runtime 1.23（20 論理 CPU）での単発値であり、他ハードウェアの保証では
ありません。成功した実行はすべて要求どおりの実効 provider
（`CPUExecutionProvider` / `CUDAExecutionProvider`）で、CPU へのセッション
フォールバックは発生していません。

| モデル | CPU | CUDA | DirectML |
|---|---|---|---|
| PixAI Tagger v1.0 ONNX（`pixai-tagger-v1.0`。nocturna によるコミュニティ変換。公式 pixai-labs 配布物ではない。fp16 重み、固定 batch 1、float32 入出力、manifest bilinear） | 実測・1 枚: 成功、raw 17.4 秒 / 後処理込み 19.0 秒、出力 `[1, 30877]` | 実測・1 枚: 成功、raw 0.53 秒 / 後処理込み 0.23 秒、出力 `[1, 30877]`。batch 1 pipeline（10 枚）≈ 4.4 枚/秒、VRAM 増加 ≈ 2.2 GB | **未検証** |
| PixAI Tagger ONNX 0.9（`pixai-tagger-v0.9`、疑似エントリのモデル。deepghs による pixai-labs PixAI Tagger v0.9 のコミュニティ変換。448 px、manifest 既定 `lanczos`） | 実測・1 枚: 成功、raw 1.70 秒 / 後処理込み 1.78 秒、出力 `[1, 13461]` | 実測・1 枚: 成功、raw 0.17 秒 / 後処理込み 0.07 秒、出力 `[1, 13461]` | **未検証** |
| PixAI Tagger v1.0（Mexes FP16 コミュニティ版、`pixai-tagger-v1.0-mexes-fp16`、bicubic） | 実測・batch 1（10 枚）: ≈ 0.05 枚/秒（≈ 17–19 秒/枚）、ピーク RSS ≈ 6.7–8.5 GB | 実測・batch 1（10 枚）: pipeline ≈ 4.7 枚/秒（raw ≈ 5.0）、VRAM 増加 ≈ 6.3 GB。batch 2: ≈ +10.4 GB で速度劣化なし、**batch 4 は 12 GB VRAM を使い切り失敗** | **未検証** |
| wd14_convnextv2（wd-14、固定 batch 1） | 実測・1 枚: 成功、raw 0.41 秒 / 後処理込み 0.37 秒、出力 `[1, 9083]` | 実測・1 枚: 成功、raw 0.97 秒 / 後処理込み 0.02 秒、出力 `[1, 9083]` | **未検証** |
| wd_eva02_large_v3 | 実測・1 枚: 成功、raw 1.59 秒 / 後処理込み 1.61 秒、出力 `[1, 10861]` | 実測・1 枚: 成功、raw 0.15 秒 / 後処理込み 0.06 秒、出力 `[1, 10861]` | **未検証** |
| wd_eva02_2026_canary | 実測・1 枚: 成功、raw 1.60 秒 / 後処理込み 1.62 秒、出力 `[1, 16473]` | 実測・1 枚: 成功、raw 0.17 秒 / 後処理込み 0.07 秒、出力 `[1, 16473]` | **未検証** |
| camie_tagger_v2 | 実測・1 枚: 成功、raw 0.54 秒 / 後処理込み 0.52 秒、出力 `[1, 70527]` | 実測・1 枚: 成功、raw 0.14 秒 / 後処理込み 0.02 秒、出力 `[1, 70527]` | **未検証** |
| cl_tagger_1_02 | 実測・1 枚: 成功、raw 1.64 秒 / 後処理込み 1.69 秒、出力 `[1, 51213]` | 実測・1 枚: 成功、raw 0.17 秒 / 後処理込み 0.07 秒、出力 `[1, 51213]` | **未検証** |
| oppaioracle_v1_1（`padding_mask` 入力必須の CUDA 向けモデル） | **構築エラー**: ONNX Runtime CPU 1.23 が `MemcpyToHost` ノードを実装しておらず（`NotImplemented: … Memcpy_token_68`）、推論不可 | 実測・1 枚: 成功、raw 0.13 秒 / 後処理込み 0.04 秒、出力 `[1, 19294]` | **未検証** |
| cl_tagger_v2_01a | **未確認・資産なし**（`manual_download`。この計測環境には `model_config.json` のみ存在し、構築は `unknown_model`） | **未確認・資産なし**（同上） | **未検証** |
| florence2_base_ft（キャプショナー。`build_captioner` では CPU のみ対応） | 実測・1 枚: 成功、CPU セッション読込 1.36 秒、生成 1.65 秒（初回）/ 1.52 秒（温）、caption 生成（`CPUExecutionProvider`） | **captioner API では非対応（CPU のみ）**; ONNX Runtime CUDA EP での実測: フォールバックなしで動作、2.57 秒（初回）/ 2.39 秒（温）で CPU より約 1.6 倍遅い、VRAM 増加 約 1.1–1.7 GB（約 1.7 GB）、caption の内容が CPU と異なる、ONNX Runtime が Memcpy 警告を多数出力（4 グラフそれぞれのノード数 455/90/148/135） | **未検証** |

- DirectML は**全モデルで未検証**で、小容量 VRAM の挙動も上記 CUDA 標本の範囲だけ
  が既知です。4–8 GB のカードに収まるとは仮定しないでください（上記 fp16 版は
  CUDA で batch 1 に約 6.3 GB、batch 2 に 10.4 GB が必要で、これが宣言例の
  `gpu` = 2 の根拠です）。
- CPU フォールバック時の目安: CPU の数値が適用されます。Mexes FP16 版の 1008 px
  では batch 1 で約 0.05 枚/秒（17–19 秒/枚）、20 論理 CPU でピーク RSS 約
  6.7–8.5 GB（batch 4 ≈ 17 GB、batch 8 ≈ 30 GB — 32 GB 機では OOM の恐れ）なの
  で `cpu` = 1 を宣言してください。`build_tagger` は `device` 起因では失敗しません
  （上記フォールバック契約は不変）: GPU セッションに失敗すると CPU へフォールバック
  し `last_runtime_fallback_reason()` に記録します。宣言した `cpu` 上限は
  フォールバック後も効きます。
- `oppaioracle_v1_1` は実測したタガーの中で唯一、検証に使った ONNX Runtime 1.23 の
  CPU 実行プロバイダで構築に失敗するモデルです: ONNX グラフに CPU 実行プロバイダが
  実装していない `MemcpyToHost` ノードを含み、CUDA では動作します。DirectML での
  挙動は未検証です。
- captioner は `build_captioner` では CPU のみ対応です。CUDA 列は参考計測であり
  API からは選択できません。DirectML は未検証です。


### バージョニングと互換性ポリシー

- 最初のリリースは `0.1.0`、タグ `v0.1.0`。利用側はタグとそのコミット SHA を固定します。
- メジャーが 0 の間: 破壊的変更はマイナー上げ、互換な追加・修正はパッチ上げ。
  `1.0.0` 以降は通常の semver に従います。
- 破壊的変更: Layer A 名の削除/改名、引数の意味・既定値変更、戻り値や
  `kind`/status 語彙の変更、エラー・スレッド・キャンセル契約の弱体化、モデル
  レイアウトやマニフェスト形式の非互換変更（以前黙って受理していた値が
  `unsupported_reason` になる検証厳格化を含む）、Python 下限（現在 `>=3.10`）の
  引き上げ、固定 ORT 版の変更。
- 前処理の意味（resize、padding、正規化、channel order、extra inputs）を変えると
  `PREPROCESS_VERSION` を上げ、シグネチャが変わらなくても破壊的変更として扱います
  （0.x ではマイナー上げ、CHANGELOG に `Breaking` 記載）。
- CHANGELOG はリリースごとに Added / Changed / Breaking / Fixed を分け、破壊的
  エントリには移行方法を記載します。
- モデル追加（新しい `model_id` のディレクトリ/マニフェスト追加）は非破壊の追加です。
  既存モデル ID、既定モデル選択（`pixai-tagger-v1.0`）、挙動は変わりません。表示順は
  登録済み ID で安定し、表示順リストに無いモデルは登録済みの後ろに `model_id`
  昇順で並ぶため、未登録モデル同士の相対順は別モデル追加で変わり得ます。
- モデル ID は公開識別子です。一度リリースした ID は改名せず、別の重み・前処理に
  再利用しません。新しい派生には新しい ID を付けます。

## 開発

```bash
pip install -e ".[cpu,captioner]" ruff pyright pytest
python -m pytest -q
python tools/ci_gate.py ruff
python tools/ci_gate.py pyright
```

`tools/ci_gate.py` は現在の ruff / pyright 指摘数を `tools/ci_baselines.json` と
比較し、新しい警告の増加を防ぎます。修正したら baseline を下げます。リポジトリ
ルートを `sys.path` に置けば未インストールでも import 可能です（`tests/conftest.py`
が行う方法）:

```bash
python -c "import tagger_engine; print(tagger_engine.__version__)"
```

### 合成 ONNX fixture ゲート

実モデルの資産はリポジトリに無いため、CI に**実モデル golden ゲートはありません**。
代わりに `tests/test_model_batch_limits.py` が極小の合成 ONNX モデル（純 Python
protobuf バイト列、CPU ONNX Runtime、空間依存 Conv で layout・channel order・
padding・resize 回帰がスコアに出る）を作り、モデル列挙・表示順（既定選択）、
fixture の前処理出力（bilinear 設定、resampling キー省略、正規化 `" Box "` の
golden スコア）、自動 batch/worker 既定値を固定します。captioner は
`tests/test_captioner.py` が4つの極小合成 ONNX セッションと最小 WordLevel
トークナイザを作り、`build_captioner`、CPU セッション作成、マニフェストファイル
解決、設定検証、KV-cache デコーダ契約、greedy decoding、キャンセルを検証します。
どちらも fixture 設定のみを覆い、実モデル検証の代替ではなく、実モデル検証は資産を
使って CI 外で行います。

## 較正材料（テストチャート）

較正材料は無意味なノイズ画像群ではなく、較正専用に設計したテストチャート群です。
`tools/generate_calibration_charts.py`（`tagger_engine.calibration_material.generate_calibration_charts`）
が決定論的に生成します。Release 公開・タグ・アップロードは別操作で、本モジュールは
行いません。

- **構成表**: 合計 **18ファイル・9,903,831 バイト（9.44 MiB）**。18 種の絵柄
  （デザイン）を 1 ファイル 1 絵柄で形式・解像度・圧縮条件へ 1 対 1 に割り当て、
  条件違いで同じ絵柄を複製しません。形式は 6 JPEG / 6 PNG / 6 WebP、解像度は
  640x480×4 / 1024x768×5 / 1280x720×4 / 1600x1200×5（すべて 448px 級モデル
  入力より大きい原画像帯）。各形式の 2 つの圧縮ラベルは 3 枚ずつです
  （JPEG quality 74/78 プログレッシブ 4:4:4、PNG compress_level 8/9、
  WebP lossless と quality 98）。

  | # | 絵柄 (`variant`) | 負荷の特徴 | 形式 | 解像度 | 圧縮 |
  |---:|---|---|---|---|---|
  | 01 | siemens-star (9) | 全方向の細い放射エッジとエイリアス | JPEG | 1600x1200 | quality 78 progressive 4:4:4 |
  | 02 | gradient-smooth (4) | 滑らかな色勾配と色相帯（細部なし） | JPEG | 1280x720 | quality 74 progressive 4:4:4 |
  | 03 | compression-texture (14) | 粗い RGB ブロック・細ノイズ・硬い斜め帯 | JPEG | 1600x1200 | quality 74 progressive 4:4:4 |
  | 04 | calibration-board (17) | チェッカー・段階・スター・格子・テクスチャの総合 | JPEG | 1024x768 | quality 78 progressive 4:4:4 |
  | 05 | sharp-edges (5) | 硬い濃淡エッジと同心図形 | JPEG | 1024x768 | quality 74 progressive 4:4:4 |
  | 06 | line-art (7) | 白地の細い黒線（面が広く色数が少ない） | JPEG | 640x480 | quality 78 progressive 4:4:4 |
  | 07 | color-checker (0) | 6x4 カラーパッチと 21 段階調 | PNG | 1024x768 | compress_level 8 |
  | 08 | gray-wedge (1) | 21 段グレーウェッジ・滑らかな灰ランプ・パッチ | PNG | 640x480 | compress_level 9 |
  | 09 | halftone-dots (10) | 網点カバレッジ勾配と無地カラー帯 | PNG | 1600x1200 | compress_level 8 |
  | 10 | text-lines (6) | 行状に並ぶ短い暗色ラン（文字組風） | PNG | 1280x720 | compress_level 9 |
  | 11 | checkerboard (8) | 2〜64px の 6 種チェッカーセル | PNG | 1280x720 | compress_level 8 |
  | 12 | resolution-wedges (11) | 周期 2〜96px の 16 帯の空間周波数 | PNG | 640x480 | compress_level 9 |
  | 13 | noise-fine (12) | 全面グレースケールノイズと参照パッチ | WebP | 1600x1200 | lossless |
  | 14 | noise-color (13) | 全面 RGB ノイズと滑らかな帯 | WebP | 1280x720 | quality 98 |
  | 15 | photo-texture (16) | 柔らかい色面に布状の細テクスチャと硬い物体 | WebP | 1024x768 | quality 98 |
  | 16 | color-bars (3) | 彩度の高いカラーバーと無彩色ブロック（面・少色） | WebP | 640x480 | quality 98 |
  | 17 | flat-shapes (2) | 大きな円・矩形・三角形（面・少色） | WebP | 1024x768 | lossless |
  | 18 | photo-like (15) | 柔らかい多スケール色面と光のにじみ（写真風の滑らかさ） | WebP | 1600x1200 | lossless |

  各絵柄は固定 NumPy seed と Pillow プリミティブで決定論的に描画し、絵柄固有の
  微細グレイン振幅（`_CHART_DESIGN_GRAIN`、18 絵柄で 0.10〜0.24。チェッカー・
  ウェッジ・スター・解像度楔は小さめ、ノイズ・写真風は大きめ）と共通の較正枠
  （暗い縁・目盛り・赤青の四隅バー）を付けます。`render_calibration_chart(width,
  height, variant=<絵柄 index>, grain=1.0)` は絵柄 `variant`（0..17、未知は
  ValueError）を描画し、`grain`（0..1、範囲外・非有限は ValueError、非数値は
  TypeError）は全面の微細グレインだけをスケールして構造ターゲットの位置・大きさを
  変えません。生成器は `grain=1.0` で呼ぶため、既定材料は各絵柄の設計振幅で
  描画されます。圧縮設定は明示対応表（`_SAVE_PARAMS`、JPEG progressive+4:4:4、
  WebP VP8L/VP8）で固定し、生成器が保持する描画画像は直前の 1 枚だけです。
  8192x8192 級の大きなカスタム仕様は 1 枚の作業配列に数 GB を要します。
  18 枚は 1 条件の材料パスを短く保ち、版ごとに 1 回だけキャッシュすれば約2分の
  較正予算とダウンロード負担に見合う容量です。
- **チャート設計と決定論性**: 18 種の絵柄はデコード負荷の観点で意味の異なる
  内容を持ちます: 面が広く色数の少ない図形（flat-shapes、color-bars、line-art、
  text-lines）、滑らかなグラデーション（gradient-smooth、photo-like）、硬い
  エッジと高周波パターン（sharp-edges、checkerboard、resolution-wedges、
  halftone-dots、siemens-star）、細ノイズと色ノイズ（noise-fine、noise-color）、
  密度の高い圧縮テクスチャ（compression-texture、photo-texture）、総合較正ボード
  （calibration-board）。各絵柄に 1 つの形式・解像度・圧縮条件を割り当てます。
  ファイル名は `chart-NN-<絵柄>-<幅>x<高さ>-<形式>-<圧縮>.<拡張子>` で、マニフェストは
  ファイルごとの SHA256・バイト数・形式・寸法・圧縮ラベル・絵柄 index（`variant`）と
  集計構成を持ちます。Pillow プリミティブと NumPy の固定 seed のみを使い、時刻・
  フォント・EXIF・環境依存メタデータを含めません。`CHART_ALGORITHM_VERSION` は 3
  です。同じ版・同じ仕様の再生成は同一バイト列と同一マニフェストになります
  （実測環境: Python 3.12.3 / Pillow 13.0.0 / NumPy 2.5.5 / x86_64 Linux。
  Pillow/libwebp の版が変わると符号化バイト列は変わり得るため、その環境で生成した
  マニフェストのハッシュを正とします）。
- **デコードコスト実測（形式別・計測範囲内で同等）**:
  `tools/measure_calibration_chart_decode.py` で 18 チャートと固定の実画像
  参照セット（リポジトリ非同梱）を PIL open+load+RGB convert、3枚ウォームアップ、
  各ファイル5回の中央値、単一プロセスで計測しました。単位は **ms/Mpx（ミリ秒／メガピクセル）**、比は
  charts / real で、0.8x〜1.25x を同等目安とします。実測環境（ツールの
  `environment` も `python`/`platform`/`machine`/`cpu`/`logical_cpus`/`pillow`/
  `numpy` を出力）は Python 3.12.3 / Pillow 13.0.0 / NumPy 2.5.5 /
  Linux-6.18.40.1-microsoft-standard-WSL2 x86_64 (glibc 2.39) /
  13th Gen Intel Core i5-13600KF（20 論理 CPU）です。
  チャートの解像度分布は 640x480×4、1024x768×5、1280x720×4、1600x1200×5 です。
  実画像参照セットはリポジトリに同梱しません。

  代表計測（チャート 18 枚 vs 実画像参照セット）:

  | 指標 | テストチャート (18) | 実画像 (88) | 比 (charts / real) |
  |---|---:|---:|---:|
  | 1ファイルあたり平均デコード時間 | 14.09 ms | 9.28 ms | 1.52x |
  | 1ファイルあたり中央値デコード時間 | 9.94 ms | 8.40 ms | 1.18x |
  | 平均デコード ms/Mpx | 13.12 | 12.65 | 1.04x |
  | 中央値デコード ms/Mpx | 10.72 | 12.47 | 0.86x |
  | 総時間/総画素 ms/Mpx | 13.75 | 12.69 | 1.08x |

  形式別比較（中央値 ms/Mpx。実画像は JPEG 2 枚・WebP 4 枚）:

  | 形式 | チャート (n) | チャート ms/Mpx | 実画像 (n) | 実画像 ms/Mpx | 中央値 ms/Mpx 比 |
  |---|---:|---:|---:|---:|---:|
  | JPEG | 6 | 8.53 | 2 | 8.62 | 0.99x |
  | PNG | 6 | 11.28 | 82 | 12.38 | 0.91x |
  | WebP | 6 | 17.39 | 4 | 18.90 | 0.92x |

  5 回繰り返し計測の各回中央値比の中央値は JPEG 0.97x（範囲 0.96x〜1.03x）、
  PNG 0.91x（0.89x〜0.96x）、WebP 0.92x（0.89x〜0.99x）、全体 0.87x
  （0.85x〜0.90x）でした。すべての回で形式別比（中央値・平均とも）と全体比が
  0.8x〜1.25x の範囲内です（形式別の平均 ms/Mpx 比は JPEG 0.94x〜1.01x、
  PNG 0.87x〜0.93x、WebP 1.08x〜1.11x）。したがってテストチャートは形式別とも
  デコードコスト同等と扱います。ただし**この計測の範囲内**（同じ固定の実画像
  固定の実画像参照セット、比は charts / real、1 画像あたりのデコード
  時間を **ms/Mpx** で評価、PIL open+load+RGB convert、上記環境）での結論です。
  この比は環境・参照セット固有で独立検証ではないため、別の環境やワークロードでは
  再計測してください。1 ファイルあたりの平均・中央値時間比（約 1.5x・
  1.2x）が 1 画素あたり比より大きいのは、実画像参照セットとチャート
  （1600x1200 / 1.92MP を含む）の解像度構成差によるもので、1 画素あたり
  コスト差ではありません。表の「総時間/総画素」行は総時間÷総画素（ファイル別比の
  中央値ではない）で、5 回計測の「全体 0.87x」は各回中央値比の中央値です
  （代表計測と 5 回計測は別に記載）。**想定ワークロード**: 較正掃引は混在形式の
  チャートセットをまとめてデコードするため、実効コストは形式構成（6 JPEG /
  6 PNG / 6 WebP、18 種の異なる絵柄）の平均で効く前提です。単一形式だけを
  入力する呼び出し側はその形式の比を確認し、対象環境で再計測してください。
  ハードウェアやライブラリ版を変えた場合は対象環境で再計測してください。
- **取得・検証・キャッシュ**: `fetch_calibration_material` は Release マニフェスト
  URL から明示呼び出し時だけ取得し、各ファイルのサイズ・SHA256・通常ファイル・
  形式・寸法を検証し、実際にデコード（`image.load()`）して切り詰め画像・
  transcoded 画像も拒否します。失敗・オフライン・破損・不一致は material=None の失敗と elapsed_s
  （取得・検証の所要。較正本体の予算外で UI 表示用）を返し、較正は判定不能として
  保存せず表引き自動値で処理します。

  信頼境界と上限: `manifest_url` は https のみで query・fragment を含みません。
  既定 fetcher の opener は https 以外へのリダイレクトも拒否します（GitHub
  Release の https→https リダイレクトは許可）。https 限定ブロッカーは標準の
  FileHandler/DataHandler より先に `file:`・`data:` URL も拒否します（多層防御）。
  opener はリクエストごとに構築し
  （`urllib.request.install_opener()` を使用せず、プロセス全体の opener キャッシュ
  も持ちません）、プロキシはリクエスト時点の環境変数（`HTTP_PROXY`/`HTTPS_PROXY`/
  `NO_PROXY`、`urllib.request.getproxies_environment()` と同様に大小文字無視）だけを
  使います。OS のシステムプロキシ（Windows レジストリ／macOS sysconf）やアプリ側で
  install した opener は使いません。opener はリクエストごと（マニフェストと
  各ファイル）に構築するため、環境変数の変更は次のリクエスト（同一取得内の
  次ファイル）から反映されます。`Proxy-authorization` は NO_PROXY での bypass 時
  とリダイレクトのたびに除去し、プロキシ資格情報がオリジンへ届かないようにします。
  ファイル名はマニフェスト側の安全な ASCII 名だけを結合します。
  マニフェストのファイル数は最大 64（`MAX_MATERIAL_FILES`）、1ファイル最大
  64 MiB（`MAX_MATERIAL_FILE_BYTES`）、合計最大 256 MiB
  （`MAX_MATERIAL_TOTAL_BYTES`）で、宣言超過はファイル取得前に失敗します。
  既定 fetcher は読み込み中にマニフェスト／ファイルサイズ上限を超えたら打ち切り、
  リクエストごとの timeout（`timeout_s` 省略時 30 秒、
  `DEFAULT_MATERIAL_FETCH_TIMEOUT_S`）と取得全体の期限（`max_fetch_s` 省略時
  300 秒、`DEFAULT_MATERIAL_MAX_FETCH_S`）を持ちます。全体期限は **リダイレクト・
  ヘッダ・本文（chunk-size/trailer 行を含む）** の全体で強制し、既定 opener が
  接続ソケットを包んで、ヘッダ行・chunk-size 行・trailer 行・本文チャンクのどの
  読み込みでも残り時間を再計算してソケット timeout をリクエスト timeout と残り
  時間の小さい方へ更新し、可能なら `read1` で読み、低速 drip でも期限超過で
  打ち切ります。送信も 1 回ごとに残り時間を再計算します。接続段階（`getaddrinfo`
  による DNS、解決アドレスごとの TCP 接続、プロキシ CONNECT、TLS ハンドシェイク）
  は、各アドレス接続前とハンドシェイク前に残り時間でソケット timeout を絞りますが、
  これは無通信 timeout であり接続段階は全体期限で有界ではありません。DNS
  （`getaddrinfo`）は timeout 自体がなく OS リゾルバの待ちで無期限にブロックし得ます。
  TCP 接続・プロキシ CONNECT・TLS ハンドシェイクも低速 drip の相手では timeout が
  リセットされて無期限にブロックし得ます。これらのブロッキングな OS/TLS 呼び出しの
  内部で wall-clock の全体期限は再強制しません（接続・ハンドシェイクから戻った直後に
  期限を再確認するため、期限超過後の成功は返しません）。リダイレクト応答の本文は読まずに閉じます
  （ヘッダと同じ recv で受信済みの最大 64KiB のバッファ分だけは保持され得るため、
  巨大・低速なリダイレクト本文は有界で期限も超えません）。Location は正規化
  （空白は `%20`、非 ASCII を含め percent-encode）し、`uri` フォールバックも
  受け付けます。Location/uri が無いリダイレクトは本文を読まずに応答を閉じて通常の
  HTTP エラーを返します。https→https リダイレクトは維持します。カスタム fetcher には timeout を渡さないため期限管理は
  呼び出し側の責務ですが、返却後に上限・期限の検査を行います。マニフェスト自体の
  署名検証は行わず、完全性は HTTPS の Release 資産配信と SHA256 照合に依存します。
  検証は `image.load()` で実デコードするため、8192x8192 のような大寸法画像では
  RGB 画素で約 201MB と作業領域を一時的に要します（RGBA/CMYK では約 268MB、
  1 ファイルずつ順次デコード）。取得中のピークメモリには保持する圧縮バイト
  （マニフェスト最大 1MiB、1ファイル最大 64MiB、合計宣言最大 256MiB）も含まれます。キャッシュは版ごとで、
  有効な同じ版は再取得しません。キャッシュ破損時は同じ版では失敗し続けるため、
  `cache_dir/<version>/` を削除して再実行して復旧します。同時取得で rename が競合
  した場合は既存キャッシュを再検証して使います。版名・マニフェスト名は安全名のみ、
  マニフェストはサイズ確認後に読み、symlink は拒否します。

  `generated_test_charts` は構成を固定し、既定では 18 ファイルの既定仕様（名前・
  形式・寸法・圧縮・絵柄 index）と完全一致を要求します。カスタム構成を生成した場合は
  `load_calibration_material` / `fetch_calibration_material` に `expected_specs`
  を渡して固定し、不一致は失敗します。`extracted_real` は既定では固定しませんが、
  `expected_specs` を明示すれば同様に固定できます。`chart_algorithm_version` は
  両出所で必須のマニフェスト項目で 3（`CHART_ALGORITHM_VERSION`）固定です。
  `extracted_real` では画像生成器ではなく検証・メタデータ契約の版を表します。
  CLI の既定材料版は `a<chart algorithm version>`（現在 `a3`）で、アルゴリズム版を
  上げて再生成しても旧キャッシュ版を再利用しません。固定版を使い回す場合は材料版を
  上げる（またはキャッシュの版ディレクトリを削除する）必要があります。
  `extracted_real` には生成アルゴリズムがないため、版の更新はチャートアルゴリズム
  版ではなくメタデータ・検証契約に従います。生成器は出力先の既存ファイルを
  削除せず（明示的なオフライン生成ツール）、マニフェストは一時ファイルから原子的に
  置換し、返却前に全体を再検証します。画像ファイル群は 1 枚ずつ in-place で書く
  ため集合としての原子性はなく、再生成中のクラッシュで旧材料と新材料が混在し得ます
  （集合ごと入れ替えるなら新しいディレクトリへ生成してください）。8192x8192 級の
  生成は作業配列に数 GB を要するため大容量環境専用です。

### 既知の制限

- **12 GiB VRAM と掃引天井**: 12,282 MiB の RTX 4070 では `haruka_tagger_large` の
  batch16 が定常約 11.85 GiB（初回パス約 8.5 GiB、2 パス目以降に ORT CUDA
  アリーナが約 4 GiB 伸長）、batch32 は動的 batch 9 模型中 5 モデルで WDDM
  共有メモリへスピルします（VRAM 11,558〜11,875 MiB、batch8/16 の 13.7〜19.2
  img/s に対し 0.36〜0.44 img/s へ崩壊）。12 GiB では較正掃引の天井を
  **batch ≤8** に抑え、1 条件 1 子プロセス・最低 2 パスで測り、VRAM peak が
  総量の 0.95 倍超または参照スループットの 0.5 倍未満になった失敗条件とその
  以上を剪定してください。CUDA カーネル占有中はプロセス内 nvidia-smi が
  応答停止し得るため、外部監視またはスループット判定を併用します。
- **異常入力の追加確認**: 全 12 モデル（`oppaioracle_x1_1` を含む）で EXIF 回転
  JPEG・16bit PNG・アニメーション WebP／GIF（先頭フレーム扱い）はエラー・
  ハングなしで成功しました。JPEG XL は未確認です（Pillow 13.0.0 に JXL
  コーデックなし）。
- **モデル直接ファイルの検査時競合**: captioner の tokenizer は非ブロッキング
  open＋`fstat` 通常ファイル確認＋`from_buffer` で守られているが、ONNX Runtime
  のセッション生成はパス文字列を受け取るため、検査後・生成前の FIFO／symlink
  差し替えを完全には排除できない。fd から直列化バイト列を読んで渡す方式は
  数百 MB 級モデルでピークメモリが約 2 倍になり外部データ ONNX も扱えない
  ため、パス指定を維持している。
- **CPU 対応**: `oppaioracle_v1_1` は ONNX Runtime 1.23 CPU が `MemcpyToHost`
  を実装しておらず CPU セッションを構築できません（CUDA のみ。上記の
  モデル×provider 表を参照）。

## ライセンス

MIT。[LICENSE](LICENSE) を参照。MIT ライセンスは本エンジンの
ソースコードのみに適用されます。モデル重み・タグ CSV・その他のモデル資産は同梱
されておらず、それらのライセンス・利用条件を確認して遵守するのは利用側の責務です。
