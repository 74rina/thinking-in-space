import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lmms_eval.vsibench_text import reorder_relative_distance_question
from tools import vsibench_candidate_order as experiment


def write_run(directory, order, *, jsonl=False):
    directory.mkdir(parents=True, exist_ok=True)
    doc = {
        "id": 1334,
        "dataset": "arkitscenes",
        "scene_name": "42446103",
        "question_type": "object_rel_distance",
        "question": "Measuring from the closest point of each object, which of these objects (chair, stool, stove, sofa) is the closest to the tv?",
        "options": ["A. chair", "B. stool", "C. stove", "D. sofa"],
        "ground_truth": "A",
    }
    question = reorder_relative_distance_question(doc, order)
    prompt = "\n".join(["These are frames of a video.", question, "Options:", *doc["options"], "Answer with the option's letter from the given choices directly."])
    decoding = {**experiment.DECODING_ARGS, "until": ["\n\n"]}
    sample = {"doc": doc, "target": "A", "arguments": [prompt, decoding, 0, "vsibench", "test"], "filtered_resps": [order[-1]]}
    results = {
        "config": {
            "model": "llava_onevision",
            "model_args": ",".join(f"{key}={value}" for key, value in experiment.MODEL_ARGS.items()),
            "batch_size": 1,
        }
    }

    if jsonl:
        sample["arguments"] = {f"gen_args_{index}": {"arg_0": arg} for index, arg in enumerate(sample["arguments"])}
        samples_path = directory / "samples_vsibench_test.jsonl"
        samples_path.write_text(json.dumps(sample) + "\n", encoding="utf-8")
        results_path = directory / "results_test.json"
    else:
        samples_path = directory / "vsibench.json"
        samples_path.write_text(json.dumps({"logs": [sample]}), encoding="utf-8")
        results_path = directory / "results.json"
    results_path.write_text(json.dumps(results), encoding="utf-8")
    return samples_path


class CandidateOrderLogsTest(unittest.TestCase):
    def test_pairs_plain_evaluator_json_with_baseline_in_either_format(self):
        for jsonl in (False, True):
            with self.subTest(jsonl=jsonl), TemporaryDirectory() as directory, patch.object(experiment, "DATASET_END", experiment.DATASET_START + 1):
                root = Path(directory)
                original_path = write_run(root / "ABCD", "ABCD", jsonl=jsonl)
                variant_path = write_run(root / "DCBA" / "vsibench" / "evaluation", "DCBA")
                self.assertEqual(experiment.find_samples(root / "ABCD"), original_path)
                self.assertEqual(experiment.find_samples(root / "DCBA"), variant_path)
                baseline = experiment.read_run(original_path, "ABCD", None)
                variant = experiment.read_run(variant_path, "DCBA", baseline)
                row, = experiment.comparison_rows("DCBA", variant, baseline)
                self.assertEqual((row["baseline_answer_label"], row["answer_label"], row["answer_position"], row["correct"]), ("D", "A", 4, 1))

    def test_validation_failure_leaves_evaluator_files_available(self):
        def write_incomplete_log(command, **kwargs):
            write_run(Path(command[-1]), "ABCD")

        with TemporaryDirectory() as directory, patch.object(experiment.subprocess, "run", side_effect=write_incomplete_log):
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "distinct questions, found 1"):
                experiment.evaluate_order(root, "ABCD", None, analyze_only=False)
            self.assertFalse((root / "ABCD").exists())
            samples_path, = root.rglob("vsibench.json")
            self.assertTrue(samples_path.with_name("results.json").is_file())
