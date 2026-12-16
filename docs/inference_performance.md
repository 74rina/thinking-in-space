# Inference performance and traces

Performance instrumentation is shared by Baseline answer generation, Cognitive
Map generation, and map-conditioned answer generation. It does not change the
prompts, decoding settings, stopping criteria, returned answers, or VSI-Bench
accuracy metrics. This implementation targets one GPU and batch size 1.

## Flags

| Environment variable | Default | Purpose |
|---|---|---|
| `ENABLE_PERFORMANCE_METRICS` | `false` | Record numerical timing, generated-token, and GPU memory metrics |
| `ENABLE_PROFILER` | `false` | Export PyTorch CPU/CUDA execution traces |
| `PROFILER_MAX_SAMPLES` | `3` | Positive maximum number of samples to trace |

These flags are independent of `ENABLE_COGMAP` and `ENABLE_SELF_EXPLANATION`.
When instrumentation is enabled, the launcher passes `enable_performance_metrics`,
`enable_profiler`, and `profiler_max_samples` through `--model_args` to
LLaVA-OneVision. Unsupported model families fail before any selected model starts.
With both instrumentation flags disabled, the existing generation path does not
add a timing streamer, CUDA synchronization, or a profiler.

## Baseline and Cognitive Map comparisons

Use numerical metrics with the profiler disabled for ordinary comparisons:

```bash
ENABLE_COGMAP=false \
ENABLE_SELF_EXPLANATION=false \
ENABLE_PERFORMANCE_METRICS=true \
ENABLE_PROFILER=false \
bash evaluate_all_in_one.sh \
  --model llava_one_vision_qwen2_0p5b_ov_32f \
  --num_processes 1 \
  --output_path logs/comparison/baseline
```

```bash
ENABLE_COGMAP=true \
ENABLE_SELF_EXPLANATION=false \
ENABLE_PERFORMANCE_METRICS=true \
ENABLE_PROFILER=false \
bash evaluate_all_in_one.sh \
  --model llava_one_vision_qwen2_0p5b_ov_32f \
  --num_processes 1 \
  --output_path logs/comparison/cogmap
```

Set the same `DATASET_START` and `DATASET_END` for both runs, choosing a range
containing the Relative Distance questions of interest. Compare the
`object_rel_distance` performance summaries when the range also contains other
question types. The CogMap implementation still applies only to
`object_rel_distance`.

Keep the model, GPU, software versions, frame sampling, batch size, generation
settings, sample order, and warmup conditions identical. Each experiment starts
with an empty map cache. No automatic warmup inference is added. If warming up
manually, exclude those requests from the recorded results and clear the map cache
before the measured experiment. Cached final responses are not fresh inference
measurements.

## Metric definitions

- **Generation Time:** `time.perf_counter()` around the existing
  `model.generate()` call, with CUDA synchronization before and after on CUDA.
  This includes visual feature processing, prefill, and decoding inside that
  call. It excludes video loading and prompt preparation outside the call.
- **TTFT:** the first generated token callback time minus the generation start
  time. A `BaseStreamer` subclass observes token IDs and excludes the initial
  prompt callback, including an empty prompt callback from an embedding-based
  generation path.
- **TPOT:** `(last_token_time - first_token_time) / (output_tokens - 1)`.
  Zero or one generated token gives `null`.
- **Output Tokens:** generated token IDs actually observed by the streamer,
  including generated EOS/special tokens. Text is not retokenized for this count.
- **Peak GPU Memory:** maximum allocated tensor bytes reported by PyTorch's CUDA
  allocator, including live model weights, KV cache, and intermediate tensors.
  This is not device-wide memory usage or another process's allocations.

The sample's `total.generation_seconds` is the sum of its executed map and answer
generation calls. `total.inference_seconds` starts before video preprocessing and
ends after answer decoding; it excludes model loading, dataset downloads,
accuracy scoring, result saving, and trace serialization. `total.ttft_seconds`
ends at the first token of the **final answer**, so it includes map generation
and intervening work on CogMap cache misses.

GPU peak statistics are collected over nonoverlapping intervals, including video
preprocessing, generation preparation, both generation stages, and answer
postprocessing. The total peak is their maximum, never the sum of map and answer
peaks. Instrumentation does not call `torch.cuda.empty_cache()` or add explicit
per-token CUDA synchronization. On CPU, CUDA APIs are skipped and GPU memory
values are `null`.

Token callbacks involve CPU transfers and introduce measurement overhead.
Unsupported token-observation paths report unavailable values as `null` with a
reason instead of estimating them or changing generation settings.
These include beam search, multiple return sequences, assisted/token-chunk
generation, an existing user streamer, and generation implementations that do
not deliver token callbacks. Reasons are saved in `unavailable_metrics` for the
affected stage.

## Saved results

The existing sample JSONL records gain a `performance` object with separate
`map`, `answer`, and `total` measurements, plus `cogmap_applied` and
`map_cache_hit`. The same object records `profiler_enabled`, whether this sample
was `profiled`, and its `trace_path`. Task, split, and document identity preserve
correspondence even when inference reorders requests.

For Baseline and tasks where CogMap is not applied, `map` and `map_cache_hit` are
`null`. On a map-cache hit, the map entry records zero generation seconds, zero
new output tokens, and `null` TTFT, TPOT, and peak memory. It does not count the
cached text as newly generated tokens.

Aggregated performance is included in the existing results JSON, separately from
accuracy metrics. It contains `sample_count`, `profiler_enabled`, `overall`, and
`by_question_type`. Each summary distinguishes `map`, `answer`, and `total`, and
includes `cogmap_applied_count`, `map_cache_hit_count`, and `map_cache_hit_rate`.
Time/token statistics use `sum`, `mean`, and `valid_samples`; GPU peak statistics
use `max`, `mean`, and `valid_samples`; TTFT/TPOT use `mean` and `valid_samples`.
The map's `cache_miss_generation_seconds` distinguishes cache-miss generation
time from per-question time including hits. Missing measurements are excluded
from averages and remain `null` when no valid values exist.

## Detailed traces

Run detailed analysis separately from normal comparison runs:

```bash
ENABLE_COGMAP=true \
ENABLE_SELF_EXPLANATION=false \
ENABLE_PERFORMANCE_METRICS=true \
ENABLE_PROFILER=true \
PROFILER_MAX_SAMPLES=3 \
bash evaluate_all_in_one.sh \
  --model llava_one_vision_qwen2_0p5b_ov_32f \
  --num_processes 1 \
  --output_path logs/profiling/cogmap \
  --limit 3
```

Choose a dataset range containing CogMap-supported questions. Traces are written
under `traces/` in the existing experiment/model results directory, alongside
`results_*.json` and `samples_*.jsonl`. Filenames identify their corresponding
samples using a run ID, task, split, document ID, identity hash, and sequence
number. Open a trace JSON in [Perfetto](https://ui.perfetto.dev/) using **Open trace
file**.

PyTorch Profiler records CPU activity and, on CUDA, GPU kernels and transfers,
with `profile_memory=True`, `record_shapes=False`, and `with_stack=False`.
The trace labels are `video_preprocessing`, `cogmap_cache_lookup`,
`map_generation`, `answer_generation`, and `answer_decoding`. Baseline and map
cache hits do not create a `map_generation` region. The existing inference is
executed once; enabling the profiler does not run it again.

Profiler settings are recorded with the experiment. Profiling can alter timing
and memory use, so do not directly compare numerical measurements from runs with
different profiler settings. The profiler is capped at three samples by default.

## Verification and environment limits

Lightweight tests use mocked generation, CUDA, profiler, and saving boundaries.
They do not download model checkpoints or execute large inference experiments.

The development environment does not have PyTorch, transformers, or LLaVA
installed, and the local LLaVA/transformers submodule directories are empty.
The repository declares `torch>=2.1.0` and `transformers==4.45.0.dev0`; these are
dependency requirements rather than verified runtime versions. Actual CUDA
memory behavior, device traces, and timing overhead require confirmation in the
target GPU environment.

The source-level streamer contract was checked against the repository's pinned
[LLaVA commit](https://github.com/LLaVA-VL/LLaVA-NeXT/blob/48890b0cb5da882ab584689244e74802ddbd4f75/llava/model/language_model/llava_qwen.py)
and [transformers commit](https://github.com/huggingface/transformers/blob/8bd2b1e8c23234cd607ca8d63f53c1edfea27462/src/transformers/generation/utils.py).
LLaVA performs visual encoding before delegating to transformers with
`inputs_embeds`; transformers sends one initial prompt callback followed by
generated-token callbacks. Timing wraps the outer LLaVA call, so visual encoding
is included even though token streaming starts later.
