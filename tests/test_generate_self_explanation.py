import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import generate_self_explanation
from lmms_eval.api.instance import Instance


class SelfExplanationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.input = Path(temp.name) / "input.jsonl"
        self.output = Path(temp.name) / "output.jsonl"
        self.sample = {
            "doc": {
                "question_type": "object_rel_distance",
                "question": "Which object is closest to the chair?",
                "options": ["A. Table", "B. Sofa"],
                "ground_truth": "hidden evaluation target",
            },
            "resps": [["B (my original choice)"]],
            "filtered_resps": ["filtered baseline value"],
            "arguments": ["Please answer using a single word or phrase.", {"max_new_tokens": 16}],
        }
        self.input.write_text(json.dumps(self.sample) + "\n", encoding="utf-8")
        self.load_model = Mock()
        self.model = self.load_model.return_value
        self.model.task_dict = {}
        self.visual = Mock(return_value=["scene.mp4"])
        self.log = io.StringIO()

    def generate(self, *replies):
        self.model.generate_until.side_effect = [[reply] for reply in replies]
        modules = {
            "lmms_eval.models.llava_onevision": SimpleNamespace(Llava_OneVision=self.load_model),
            "lmms_eval.tasks.vsibench.utils": SimpleNamespace(vsibench_doc_to_visual=self.visual),
        }
        argv = ["generate_self_explanation.py", "--input_path", str(self.input), "--output_path",
                str(self.output), "--pretrained", "test-model", "--max_new_tokens", "128"]
        with patch.dict(sys.modules, modules), patch.object(sys, "argv", argv):
            with redirect_stdout(self.log), redirect_stderr(self.log):
                generate_self_explanation.main()
        result = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual({key: result[key] for key in self.sample}, self.sample)
        return result

    def test_request_explains_raw_prediction_without_benchmark_instructions(self):
        evidence = ("The sofa stands directly beside the chair in several frames. "
                    "The table is visible across the room. This supports the earlier choice.")
        self.assertEqual(self.generate(evidence)["self_explanation"], evidence)
        self.model.generate_until.assert_called_once()
        request, = self.model.generate_until.call_args.args[0]
        self.assertIsInstance(request, Instance)
        prompt, kwargs, visual, index, task, split = request.args
        self.assertEqual(self.model.task_dict[task][split][index], self.sample["doc"])
        self.assertIs(visual, self.visual)
        self.assertEqual(kwargs["max_new_tokens"], 128)
        try:
            turns = json.loads(prompt)
        except json.JSONDecodeError:
            pass  # Plain text is one user turn in the OneVision adapter.
        else:
            self.assertEqual(len(turns), 1)
            prompt = turns[0]["value"]
        for required in [self.sample["doc"]["question"], *self.sample["doc"]["options"], self.sample["resps"][0][0]]:
            self.assertIn(required, prompt)
        for excluded in ["single word or phrase", self.sample["doc"]["ground_truth"], self.sample["filtered_resps"][0]]:
            self.assertNotIn(excluded, prompt)
        self.assertIn("[Self explanation] 1/1 started", self.log.getvalue())

    def test_retry_can_recover(self):
        evidence = ("The sofa is immediately behind the chair in the doorway view. "
                    "A gap separates the chair from the table, which supports choosing the sofa.")
        result = self.generate("1", evidence)
        self.assertEqual(result["self_explanation"], evidence)
        self.assertEqual(result["self_explanation_attempts"], ["1", evidence])
        first, retry = self.model.generate_until.call_args_list
        self.assertNotEqual(first.args[0][0].args[0], retry.args[0][0].args[0])

    def test_two_fragments_are_recorded_as_failed_attempts(self):
        replies = ["Furniture, carpet, dining table", "1"]
        result = self.generate(*replies)
        self.assertIsNone(result["self_explanation"])
        self.assertEqual(result["self_explanation_attempts"], replies)

    def test_existing_output_is_preserved(self):
        self.output.write_text("previous run\n", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.generate()
        self.assertEqual(self.output.read_text(encoding="utf-8"), "previous run\n")
        self.load_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
