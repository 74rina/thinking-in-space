"""Run and compare four candidate orders on the VSI-Bench baseline subset."""

import argparse
import csv
import json
import os
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from lmms_eval.vsibench_text import CANDIDATE_ORDER_ENV, CANDIDATE_ORDERS, OPTION_LABELS, REFERENCE_FIRST_ENV, fuzzy_matching, reorder_relative_distance_question


REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_START, DATASET_END = 523, 624
MODEL = "llava_one_vision_qwen2_0p5b_ov_32f"
MODEL_ARGS = {
    "pretrained": "lmms-lab/llava-onevision-qwen2-0.5b-ov",
    "conv_template": "qwen_1_5",
    "model_name": "llava_qwen",
    "max_frames_num": "32",
}
DECODING_ARGS = {"max_new_tokens": 16, "temperature": 0, "top_p": 1, "num_beams": 1, "do_sample": False}
QUESTION_FIELDS = ("dataset", "scene_name", "question", "options", "ground_truth")


@dataclass(frozen=True)
class Run:
    samples_path: Path
    results_path: Path
    model_args: str
    git_hash: str
    samples: dict


def request_argument(sample, index):
    arguments = sample["arguments"]
    if isinstance(arguments, list):
        return arguments[index]
    return arguments[f"gen_args_{index}"]["arg_0"]


def read_run(samples_path, order, baseline):
    is_jsonl = samples_path.suffix == ".jsonl"
    if is_jsonl:
        results_path = samples_path.with_name(samples_path.stem.replace("samples_vsibench_", "results_", 1) + ".json")
    else:
        results_path = samples_path.with_name("results.json")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    config = results["config"]
    model_args = dict(part.split("=", 1) for part in config["model_args"].split(",") if part)
    for name in ("enable_performance_metrics", "enable_profiler", "profiler_max_samples"):
        model_args.pop(name, None)
    for name in ("use_cogmap", "oracle_cogmap", "load_4bit"):
        if model_args.get(name, "").lower() == "false":
            del model_args[name]
    if model_args != MODEL_ARGS or config["model"] != "llava_onevision" or str(config["batch_size"]) != "1":
        raise ValueError(f"{results_path}: expected the LLaVA-OneVision 0.5B baseline with 32 frames and batch size 1")

    samples = {}
    with samples_path.open(encoding="utf-8") as stream:
        if is_jsonl:
            records = (json.loads(line) for line in stream if line.strip())
        else:
            records = json.load(stream)["logs"]
        for sample in records:
            doc = sample["doc"]
            question_id = doc["id"]
            location = f"{samples_path}, question {question_id}"
            if question_id in samples:
                raise ValueError(f"{location}: duplicate question ID")
            if doc["question_type"] != "object_rel_distance" or sample.get("cogmap") is not None:
                raise ValueError(f"{location}: expected a Relative Distance sample from the baseline")
            if sample["target"].upper() not in set(OPTION_LABELS) or sample["target"].upper() != doc["ground_truth"].upper():
                raise ValueError(f"{location}: invalid or mismatched answer label")

            prompt = request_argument(sample, 0)
            decoding = request_argument(sample, 1)
            if any(decoding.get(key) != value for key, value in DECODING_ARGS.items()):
                raise ValueError(f"{location}: expected the VSI-Bench greedy answer settings")
            question = reorder_relative_distance_question(doc, order)
            options_block = "\nOptions:\n" + "\n".join(doc["options"]) + "\n"
            question_block = question + options_block
            if question_block not in prompt:
                raise ValueError(f"{location}: logged prompt does not match the {order} candidate order and original Options block")
            if baseline is not None:
                original = baseline.samples.get(question_id)
                if original is None or any(doc[key] != original["doc"][key] for key in QUESTION_FIELDS):
                    raise ValueError(f"{location}: question does not match the ABCD sample")
                original_prompt = prompt.replace(question_block, doc["question"] + options_block, 1)
                if original_prompt != request_argument(original, 0) or decoding != request_argument(original, 1):
                    raise ValueError(f"{location}: prompt or decoding differs from ABCD beyond the candidate order")
            samples[question_id] = sample

    if len(samples) != DATASET_END - DATASET_START:
        raise ValueError(f"{samples_path}: expected {DATASET_END - DATASET_START} distinct questions, found {len(samples)}")
    return Run(samples_path, results_path, config["model_args"], results.get("git_hash"), samples)


def find_samples(directory):
    paths = [*directory.rglob("vsibench.json"), *directory.rglob("samples_vsibench_*.jsonl")]
    if len(paths) != 1:
        raise ValueError(f"{directory}: expected exactly one VSI-Bench sample log, found {len(paths)}")
    return paths[0]


def evaluate_order(output_dir, order, baseline, analyze_only):
    destination = output_dir / order
    if destination.exists() or analyze_only:
        return read_run(find_samples(destination), order, baseline)

    env = os.environ.copy()
    env.pop("LMMS_EVAL_SHUFFLE_DOCS", None)
    env.update(
        {
            CANDIDATE_ORDER_ENV: order,
            REFERENCE_FIRST_ENV: "false",
            "DATASET_START": str(DATASET_START),
            "DATASET_END": str(DATASET_END),
            "ENABLE_COGMAP": "false",
            "ENABLE_ORACLE_COGMAP": "false",
            "ENABLE_SELF_EXPLANATION": "false",
            "ENABLE_PERFORMANCE_METRICS": "false",
            "ENABLE_PROFILER": "false",
        }
    )
    # Keep raw evaluator files available when a run or its validation fails.
    staging = Path(mkdtemp(dir=output_dir, prefix=f".{order}-"))
    print(f"Evaluating question order {order}. Logs for this attempt: {staging}", flush=True)
    subprocess.run(
        ["bash", "evaluate_all_in_one.sh", "--model", MODEL, "--num_processes", "1", "--output_path", str(staging)],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )
    run = read_run(find_samples(staging), order, baseline)
    staging.rename(destination)
    return replace(
        run,
        samples_path=destination / run.samples_path.relative_to(staging),
        results_path=destination / run.results_path.relative_to(staging),
    )


def answer_label(sample):
    label = fuzzy_matching(sample["filtered_resps"][0]).upper()
    return label if label in set(OPTION_LABELS) else None


def comparison_rows(order, run, baseline):
    rows = []
    for question_id in sorted(baseline.samples):
        sample = run.samples[question_id]
        doc = sample["doc"]
        label = answer_label(sample)
        target = sample["target"].upper()
        rows.append(
            {
                "question_id": question_id,
                "dataset": doc["dataset"],
                "scene_name": doc["scene_name"],
                "candidate_order": order,
                "last_label": order[-1],
                "answer_text": sample["filtered_resps"][0],
                "answer_label": label,
                "answer_position": order.index(label) + 1 if label is not None else None,
                "target_label": target,
                "correct": int(label == target),
                "baseline_answer_label": answer_label(baseline.samples[question_id]),
            }
        )
    return rows


def summarize(order, rows):
    count = len(rows)
    d_answers = sum(row["answer_label"] == "D" for row in rows)
    last_answers = sum(row["answer_label"] == row["last_label"] for row in rows)
    baseline_d = [row for row in rows if row["baseline_answer_label"] == "D"]
    return {
        "candidate_order": order,
        "last_label": order[-1],
        "question_count": count,
        "d_count": d_answers,
        "d_rate": d_answers / count,
        "last_count": last_answers,
        "last_rate": last_answers / count,
        "accuracy": sum(row["correct"] for row in rows) / count,
        "invalid_count": sum(row["answer_label"] is None for row in rows),
        "baseline_d_count": len(baseline_d),
        "baseline_d_kept_count": sum(row["answer_label"] == "D" for row in baseline_d),
        "baseline_d_to_new_last_count": sum(row["answer_label"] == row["last_label"] for row in baseline_d) if order != OPTION_LABELS else None,
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_analysis(output_dir, runs, reused_baseline):
    comparison = []
    summary = []
    for order, run in runs.items():
        rows = comparison_rows(order, run, runs[OPTION_LABELS])
        comparison.extend(rows)
        summary.append(summarize(order, rows))

    manifest = {
        "dataset_range": [DATASET_START, DATASET_END],
        "reused_baseline": reused_baseline,
        "runs": {
            order: {
                "samples": str(run.samples_path),
                "results": str(run.results_path),
                "git_hash": run.git_hash,
                "model_args": run.model_args,
            }
            for order, run in runs.items()
        },
    }
    with TemporaryDirectory(dir=output_dir, prefix=".analysis-") as staging_dir:
        staging = Path(staging_dir)
        write_csv(staging / "comparison.csv", comparison)
        write_csv(staging / "summary.csv", summary)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for filename in ("comparison.csv", "summary.csv", "manifest.json"):
            (staging / filename).replace(output_dir / filename)
    print(f"Saved {len(comparison)} comparison rows, the summary, and the run manifest to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--baseline-samples", type=Path, help="Reuse an existing ABCD vsibench.json or samples_vsibench_*.jsonl with its adjacent results JSON.")
    parser.add_argument("--analyze-only", action="store_true", help="Read completed runs without running inference.")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        runs = {}
        for order in CANDIDATE_ORDERS:
            if order == OPTION_LABELS and args.baseline_samples is not None:
                runs[order] = read_run(args.baseline_samples.resolve(), order, None)
            else:
                runs[order] = evaluate_order(output_dir, order, runs.get(OPTION_LABELS), args.analyze_only)
        write_analysis(output_dir, runs, reused_baseline=args.baseline_samples is not None)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
