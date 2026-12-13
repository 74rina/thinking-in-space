import argparse
import json
from pathlib import Path


EXPLANATION_PROMPT = """Explain the visual evidence for your previous answer in 3-5 complete sentences.
The earlier instruction to answer with only a number, option letter, word, or short phrase applied only to your previous answer. For this follow-up, give an explanation instead.
Describe the objects, locations, and spatial relationships you can actually see in the video frames, and connect those observations to your previous answer.
Explicitly state any uncertainty or assumptions. If the visible evidence does not support your previous answer, say so rather than inventing observations or measurements to justify it.
Do not simply repeat your previous answer or give generic instructions for solving the task."""

EXPLANATION_TASK_HINTS = {
    "object_counting": "Identify the distinct objects and their locations that support the count. Explain how you distinguish different objects from repeated views of the same object across frames.",
    "object_size_estimation": "Identify the object and dimension being estimated. Describe any visible scale references and distinguish a rough estimate from a measurement; say if no reliable scale reference is visible.",
    "object_abs_distance": "Identify the objects whose distance is being estimated. Describe their relative positions and any visible scale references; say if the frames do not provide a reliable distance estimate.",
    "room_size_estimation": "Describe the visible room boundaries and any scale references used for the size estimate. State assumptions about boundaries or areas that are not visible.",
}


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)

    parser.add_argument("--pretrained", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="llava_qwen")
    parser.add_argument("--conv_template", type=str, default="qwen_1_5")
    parser.add_argument("--max_frames_num", type=positive_int, default=32)
    parser.add_argument("--max_new_tokens", type=positive_int, default=1024)

    return parser.parse_args()


def load_samples(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_original_prompt(sample):
    if "arguments" not in sample:
        from lmms_eval.tasks.vsibench.utils import vsibench_doc_to_text

        # Selected samples may omit the logged arguments.
        return vsibench_doc_to_text(sample["doc"], {})

    arguments = sample["arguments"]
    if isinstance(arguments, list) and arguments:
        prompt = arguments[0]
    elif isinstance(arguments, dict) and isinstance(arguments.get("gen_args_0"), dict):
        # EvaluationTracker serializes a string argument as indexed characters.
        characters = arguments["gen_args_0"]
        try:
            prompt = "".join(characters[f"arg_{index}"] for index in range(len(characters)))
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid logged prompt in arguments.gen_args_0") from exc
    else:
        raise ValueError("Invalid logged arguments: expected the original prompt")

    if not isinstance(prompt, str):
        raise ValueError("The original prompt must be a string")
    return prompt


def build_explanation_prompt(doc):
    task_hint = EXPLANATION_TASK_HINTS.get(doc.get("question_type"))
    if task_hint:
        return EXPLANATION_PROMPT + "\n" + task_hint
    return EXPLANATION_PROMPT


def build_conversation(sample):
    original_prompt = get_original_prompt(sample)

    # Use the original, unfiltered model response.
    responses = sample.get("resps")
    if not (
        isinstance(responses, list)
        and responses
        and isinstance(responses[0], list)
        and responses[0]
        and isinstance(responses[0][0], str)
    ):
        raise ValueError("Expected an unfiltered response string in resps[0][0]")
    original_prediction = responses[0][0]

    try:
        conversation = json.loads(original_prompt)
    except json.JSONDecodeError:
        conversation = None

    if isinstance(conversation, list):
        if not (
            len(conversation) % 2 == 1
            and all(isinstance(turn, dict) and isinstance(turn.get("value"), str) for turn in conversation)
        ):
            raise ValueError("Expected a conversation ending with a user turn")
    else:
        conversation = [{"value": original_prompt}]

    # Keep the image token inside the JSON so the model recognizes the turns.
    if not any("<image>" in turn["value"] for turn in conversation):
        conversation[0]["value"] = "<image>\n" + conversation[0]["value"]

    conversation.extend(
        [
            {"value": original_prediction},
            {"value": build_explanation_prompt(sample["doc"])},
        ]
    )

    return json.dumps(conversation, ensure_ascii=False)


def main():
    args = parse_args()

    # 1. Load selected error samples.
    samples = load_samples(args.input_path)

    if not samples:
        raise ValueError("No samples found.")

    if args.output_path.exists():
        raise FileExistsError(args.output_path)

    # 2. Validate all conversations and video paths before loading the model.
    contexts = [build_conversation(sample) for sample in samples]
    docs = [sample["doc"] for sample in samples]

    from lmms_eval.tasks.vsibench.utils import vsibench_doc_to_visual

    for doc in docs:
        vsibench_doc_to_visual(doc)

    # 3. Load the same model as the baseline.
    from lmms_eval.api.instance import Instance
    from lmms_eval.models.llava_onevision import Llava_OneVision

    model = Llava_OneVision(
        pretrained=args.pretrained,
        model_name=args.model_name,
        conv_template=args.conv_template,
        max_frames_num=args.max_frames_num,
        batch_size=1,
        video_decode_backend="decord",
        token_strategy="single",
    )

    task = "vsibench"
    split = "test"

    model.task_dict[task] = {split: docs}

    # 4. Generate and save self-explanations.
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    with args.output_path.open("x", encoding="utf-8") as f:
        for index, (sample, context) in enumerate(zip(samples, contexts)):
            generation_kwargs = {
                "max_new_tokens": args.max_new_tokens,
                "temperature": 0,
                "top_p": 1.0,
                "num_beams": 1,
                "do_sample": False,
            }

            request = Instance(
                request_type="generate_until",
                arguments=(
                    context,
                    generation_kwargs,
                    vsibench_doc_to_visual,
                    index,
                    task,
                    split,
                ),
                idx=0,
                metadata={
                    "task": task,
                    "doc_id": index,
                    "repeats": 1,
                },
            )

            print(f"[Self explanation] {index + 1}/{len(samples)} started", flush=True)
            explanation = model.generate_until([request])[0]

            # Preserve the original baseline result.
            result = {
                **sample,
                "self_explanation": explanation,
            }

            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()

            print(f"[Self explanation] {index + 1}/{len(samples)} completed", flush=True)

    print(f"Saved to: {args.output_path}")


if __name__ == "__main__":
    main()
