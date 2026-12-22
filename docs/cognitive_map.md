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
   generates a map of the requested categories on a 10×10 grid using the
   Appendix B.4 prompt. Generation uses `temperature=0`, `do_sample=false`,
   `num_beams=1`, and `top_p=1`.
2. Convert the generated coordinates to the JSON format shared with Oracle A.
   The JSON lists the requested categories in map prompt order and maps each
   category to a list of `[x, y]` pairs.
   Parsing accepts JSON and legacy tuples, and wraps a single pair in a list.
   Finite coordinates retain their values, including coordinates outside the
   nominal grid. A category with no usable coordinates gets an empty list.
   Nonempty output without a readable map produces empty lists for all categories.
3. Send the same video tensor and the JSON map to a second `model.generate()`
   call. Predicted CogMap and Oracle A share the `[Cognitive Map]` heading and
   the same answer instructions. For the same question, only the map payload
   differs in the answer prompt. The prompt retains the original question,
   options, and answer format. The second call keeps the original generation
   settings and returns the answer for scoring.

The per-model, in-memory map cache uses
`(video_path, tuple(categories), grid_size, max_frames_num, prompt_version)`.
Identical video/category requests reuse a map; changing either causes a miss.
The cache stores the JSON created from nonempty generation output. Blank
generation output, generation errors, and video decoding errors stop inference.
There is no persistent map cache, and the existing response cache is separate.

With `--log_samples`, each sample that used a map includes `cogmap.text` in
`samples_<task>_*.jsonl`. The field contains the JSON supplied to the answer
model, including on map cache hits. Sample logging works without the performance
recorder.

## Reference-first comparison

Set `VSIBENCH_REFERENCE_FIRST=true` to put the reference object before the four
candidate names in the answer question. Both runs use the same question and
labeled A–D options. In the CogMap run, the map-generation prompt and the JSON
map in the answer prompt also list the reference first, followed by the
candidates in question order.

The commands below run the same 101 Relative Distance questions with
LLaVA-OneVision Qwen2 0.5B and 32 video frames in both conditions.

```bash
(
    set -e
    for use_cogmap in false true; do
        DATASET_START=523 DATASET_END=624 VSIBENCH_REFERENCE_FIRST=true \
        VSIBENCH_CANDIDATE_ORDER=ABCD ENABLE_COGMAP="$use_cogmap" \
        ENABLE_ORACLE_COGMAP=false ENABLE_SELF_EXPLANATION=false \
        bash evaluate_all_in_one.sh \
            --model llava_one_vision_qwen2_0p5b_ov_32f --benchmark vsibench \
            --num_processes 1 --num_frames 32 \
            --output_path "logs/reference-first/cogmap-$use_cogmap"
    done
)
```

## Oracle Cognitive Map

```bash
DATASET_START=523 DATASET_END=624 \
ENABLE_COGMAP=false ENABLE_ORACLE_COGMAP=A ENABLE_PERFORMANCE_METRICS=true \
bash evaluate_all_in_one.sh \
    --model llava_one_vision_qwen2_0p5b_ov_32f \
    --num_processes 1 --output_path logs/comparison/oracle
```

The example selects the 101 questions from the existing comparison in VSI-Bench
`full/test`. Run baseline, predicted CogMap, and Oracle A on the same commit with
the same zero-based, end-exclusive row range, model, and frame settings.
`ENABLE_ORACLE_COGMAP` defaults to `false`. Set `ENABLE_COGMAP=false` and choose
one of these modes.

| Mode | JSON payload |
|---|---|
| `A` | The same JSON shape and category order as predicted CogMap, with annotated instance centers as `[x, y]` cells. The grid uses a centered square around the scene's annotated horizontal bounds and indexes cells from 0 to 9. |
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

The paper's experiment uses Gemini-1.5 Pro. This implementation uses
LLaVA-OneVision and its existing uniformly sampled video frames. The reference
Gemini adapter retains the map through a chat session. This adapter supplies the
map in a fresh second prompt. The VSI-Bench evaluator receives the final answer
and computes the existing metrics. Direction questions supported by the
reference branch are outside this implementation's scope.

Run the lightweight tests without downloading or loading a model:

```bash
python3 -m unittest discover -s tests -p 'test_*cogmap*.py' -v
bash -n evaluate_all_in_one.sh
git diff --check
```

The tests cover grid-map formatting and shared answer prompts. Measuring model
accuracy requires a GPU inference run.
