# VSI-Bench の動画フレームサンプリング

LLaVA-OneVision 0.5B の Baseline を単一 GPU、バッチサイズ 1、32 フレームで比較する。追加の3方式は Decord で動画を読み込む。

| `sampling_method` | 選択基準 |
| --- | --- |
| `uniform`（既定） | Baseline と同じ `np.linspace` インデックス。予算未満の動画は全フレームを1回ずつ選ぶ。 |
| `motion` | 時間順の候補間で RGB の絶対画素差平均を求め、変化量の上位を選ぶ。 |
| `spatial` | L2 正規化した CLIP ViT-B/32 画像特徴量上で、最初の候補を起点に Greedy K-Center を適用する。 |
| `question` | データ行の `question` と各候補の CLIP コサイン類似度が高い順に選ぶ。 |

候補集合は全方式で共有する。既定は最大128枚で、従来の Uniform のインデックスをその中に含める。Uniform は選択フレームのデコードだけを行う。すべての方式で選択結果を時間順に並べ、同点は時間的に早い候補を優先する。`sampling_candidate_frames` はフレーム予算以上に切り上げられる。

Spatial は2D 画像上の視覚的多様性を測る。Motion の上位フレームは短い時間区間に集中し得る。Question に使う CLIP の類似度には左右関係や距離関係を捉える限界があり、該当カテゴリのスコアで比較できる。

## Colab T4 のセットアップ

この作業ツリーを配置した Python 3.10 または 3.11 のランタイムで実行する。

```bash
git -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --recursive -- transformers LLaVA-NeXT
python -m pip install 'pip>=25.3'
clip_build_constraints=$(mktemp)
printf '%s\n' 'setuptools<82' > "$clip_build_constraints"
python -m pip install --build-constraint "$clip_build_constraints" \
  -e ./transformers -e '.[clip_sampling]' 'pyarrow<21' \
  's2wrapper @ git+https://github.com/bfshi/scaling_on_scales'
```

固定した OpenAI CLIP はビルド時と実行時に `pkg_resources` を使う。Uniform と Motion だけを使う環境では `-e .` を指定できる。既存の VSI-Bench タスク設定は Hugging Face の認証を使う。ランタイムで認証が済んでいない場合は `hf auth login` で設定する。

CLIP は最初に必要になった時点でロードする。既定デバイスは CPU で、`sampling_clip_device=cuda` を指定すると LLaVA と同じ GPU で特徴量を計算し、その処理後に CLIP を CPU に戻す。一度に処理する画像は `sampling_clip_batch_size` で指定でき、既定は8枚。

## 4方式の比較

比較対象は元の行番号で共通にする。以下は既存の比較範囲 `[523, 624)` の先頭3問で確認してから、101問を実行する例。Greedy decoding と temperature 0 は VSI-Bench タスクの設定を使う。

```bash
run_sampling() {
  local start="$1" end="$2" output="$3" cache="$4"
  local method
  for method in uniform motion spatial question; do
    env -u LMMS_EVAL_SHUFFLE_DOCS DATASET_START="$start" DATASET_END="$end" \
      python -m lmms_eval --model llava_onevision --tasks vsibench --batch_size 1 \
      --model_args "pretrained=lmms-lab/llava-onevision-qwen2-0.5b-ov,model_name=llava_qwen,conv_template=qwen_1_5,max_frames_num=32,sampling_method=$method,sampling_cache_dir=$cache/$method,enable_performance_metrics=true" \
      --log_samples --log_samples_suffix "$method" --output_path "$output/$method" || return
  done
}

mkdir -p logs/frame_sampling
run_dir=$(mktemp -d logs/frame_sampling/run.XXXXXX)
run_sampling 523 526 "$run_dir/smoke" "$run_dir/smoke-cache" &&
  run_sampling 523 624 "$run_dir/cold" "$run_dir/clip-cache"
```

新しいディレクトリを渡すと画像特徴量キャッシュが空の状態から始まる。同じ動画の後続の質問はその実行中にもキャッシュにヒットする。同じ101問を温まったキャッシュで比較する場合は、ログの出力先を分けて `run_sampling 523 624 "$run_dir/warm" "$run_dir/clip-cache"` を実行する。

既定のキャッシュ先は `${HF_HOME:-~/.cache/huggingface}/lmms_eval_frame_features` で、保存上限は128 MiB。`sampling_cache=false` で無効化できる。キーに動画のパスとファイルの更新情報、候補インデックス、CLIP と前処理の設定を含める。質問特徴量は各質問で計算する。

## ログの読み方

- サンプル JSONL の `performance.sampling` に動画パス、候補と選択のインデックス、選択枚数、CLIP 画像キャッシュの状態を記録する。 `video_decode_seconds` は Decord の初期化、候補の読み出し、選択フレームの読み出しの合計。 `frame_sampling_seconds` は候補の作成と選択計算。 `sampling_seconds` は候補読み出し、CLIP の準備と画像・質問エンコード、キャッシュ I/O を含む選択処理全体。
- `clip_image_encoding_seconds` と `clip_text_encoding_seconds` は独立した値。画像キャッシュがヒットすると画像エンコードは0秒になり、Question はその場合も質問をエンコードする。
- `performance.answer` に Vision Tower の実行時間、最初の LLM forward（prefill）の時間、回答生成時間、TPOT、LLM に渡した Visual Token 数を記録する。 `generation_seconds` は `generate()` 全体、`decode_seconds` は最初の回答トークンから `generate()` 終了まで。
- `performance.total.e2e_ttft_seconds` は動画読み込み開始から最初の回答トークンまで。 `inference_seconds` と `peak_memory_bytes` はサンプル全体の計測値で、CLIP 処理も計測区間に入る。非同期の GPU 区間は CUDA 同期して計測する。
- 結果 JSON の `results.vsibench` に Overall とカテゴリ別の標準スコアが入る。 `performance.configuration.sampling` で実行設定を確認でき、`performance.by_clip_image_cache_status` でヒットとミスの集計を参照できる。

CPU テストは `python -m unittest discover -s tests -p test_video_frame_sampling.py` で実行する。
