# Cognitive Map inference with LLaVA-OneVision

This implements the Relative Distance experiment in Section 6.2 of
[Thinking in Space](https://arxiv.org/pdf/2412.14171#page=8), using the map prompt
from [Appendix B.4](https://arxiv.org/pdf/2412.14171#page=15) and the
[reference Gemini implementation](https://github.com/74rina/thinking-in-space/blob/cogmap/lmms_eval/models/gemini_api.py).

```bash
ENABLE_COGMAP=true bash evaluate_all_in_one.sh \
    --model llava_one_vision_qwen2_7b_ov_32f
```

`ENABLE_COGMAP` defaults to `false`. When enabled, the launcher adds
`use_cogmap=true` to the LLaVA-OneVision model arguments. Other model families
produce an error before any selected model is launched. `ENABLE_SELF_EXPLANATION`
is independent, and either or both flags can be enabled.

Only documents with `question_type=object_rel_distance` use Cognitive Maps. Other
question types retain baseline inference. Category extraction reads the question
template's four candidate objects followed by its reference object, removes exact
duplicates in first-occurrence order, and preserves their spelling. It never
reads ground truth. Unsupported Relative Distance question formats raise an error.

1. Decode and sample the video using the existing pipeline. The evaluated model
   generates a map of all instances in the requested categories on a 10×10 grid.
   Generation uses `temperature=0`, `do_sample=false`, `num_beams=1`, and `top_p=1`.
2. Send the same video tensor and the complete generated map to a second
   `model.generate()` call. The prompt includes the reference instruction
   “According to the original video and the predicted objects' center locations,
   answer the following question:” followed by the full original context,
   including all options and the answer-format instruction. This call retains the
   original answer generation settings. Only its answer is returned for scoring.

The per-model, in-memory map cache uses
`(video_path, tuple(categories), grid_size, max_frames_num, prompt_version)`.
Identical video/category requests reuse a map; changing either causes a miss.
Only nonempty, successfully generated text is stored. Empty maps, generation
errors, and video decoding errors raise errors without falling back to baseline.
There is no persistent map cache, and the existing response cache is separate.

With `--log_samples`, each sample that used a map includes `cogmap.text` in
`samples_<task>_*.jsonl`. The field contains the generated text supplied to
the answer model, including any formatting errors, and is also saved on map
cache hits. Sample logging works without the performance recorder.

## Oracle Cognitive Map

```bash
DATASET_START=523 DATASET_END=624 \
ENABLE_COGMAP=false ENABLE_ORACLE_COGMAP=A ENABLE_PERFORMANCE_METRICS=true \
bash evaluate_all_in_one.sh \
    --model llava_one_vision_qwen2_0p5b_ov_32f \
    --num_processes 1 --output_path logs/comparison/oracle
```

The example selects the 101 questions from the existing comparison in VSI-Bench
`full/test`. Use the same zero-based, end-exclusive row range, model, and frame
settings for Baseline, predicted CogMap, and oracle runs. `ENABLE_ORACLE_COGMAP`
defaults to `false`. Set `ENABLE_COGMAP=false` and choose one of these modes.

| Mode | JSON payload |
|---|---|
| `A` | Each category maps to all its instance centers as `[x, y]` cells on a 10×10 grid. The grid uses a centered square around the scene's annotated horizontal bounds and indexes cells from 0 to 9. |
| `B` | Each category maps to its instances' oriented 3D bounding boxes with `centroid`, `axesLengths`, and `normalizedAxes`. |
| `C` | Every pair of question categories maps to the minimum 3D center-to-center distance in meters across their instances, for example `"chair-table": 0.42`. |

Oracle mode applies to Relative Distance questions in the selected range and
requires the corresponding scene and object annotations in `data/meta_info`.
The benchmark asks for distance between closest points. The center-based
representations in A and C can change which object is closest.

The answer step receives the selected JSON and the original video. `cogmap.text`
stores the JSON supplied to the model. `performance.map` and `map_cache_hit` are
`null` for oracle samples. End-to-end timing includes reading the annotations and
computing the map, and generation metrics cover the answer call.

The map token budget defaults to 512 and can be set through the model constructor
or CLI model arguments, for example:

```text
--model_args pretrained=lmms-lab/llava-onevision-qwen2-7b-ov,conv_template=qwen_1_5,model_name=llava_qwen,max_frames_num=32,use_cogmap=true,cogmap_max_new_tokens=1024
```

This budget is an implementation setting, not a paper hyperparameter. It does
not replace VSI-Bench's 16-token answer limit.

The paper's experiment uses Gemini-1.5 Pro; this implementation uses
LLaVA-OneVision and its existing uniformly sampled video frames. The reference
Gemini adapter retains the map through a chat session, whereas this adapter
explicitly supplies the map in a fresh second prompt. Both preserve the logical
map-then-answer sequence. Like the reference, map output is used as text despite
the prompt's JSON-like coordinate format. Unlike the reference branch's
conversation serialization, only the final answer is returned, preserving the
current VSI-Bench evaluation interface and metrics. Direction questions supported
by the reference branch are outside this implementation's scope.

Run the lightweight tests without downloading or loading a model:

```bash
python3 -m unittest discover -s tests -p 'test_*cogmap*.py' -v
bash -n evaluate_all_in_one.sh
git diff --check
```

The tests execute the adapter methods with mocked model/video dependencies and
exercise the existing result-processing functions. They do not measure model
accuracy or replace a GPU inference experiment.
