from copy import deepcopy
import unittest

from ioa.correctness import compare_records
from ioa.correctness_dataset import cases


class CorrectnessTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(id="a", prompt_token_ids=[1, 2], category="short", max_tokens=2,
                        token_ids=[3, 4], text="result", finish_reason="length",
                        stop_reason=None, logprobs=[-0.1, -0.2])

    def test_fixed_corpus(self):
        rows = cases()
        self.assertEqual(len(rows), 100)
        self.assertEqual(len({r["id"] for r in rows}), 100)

    def test_matching_and_different_tokens(self):
        before = {"a": self.row}
        after = deepcopy(before)
        self.assertTrue(compare_records(["a"], before, after, 0)["passed"])
        after["a"]["token_ids"][1] = 7
        report = compare_records(["a"], before, after, 0)
        self.assertFalse(report["passed"])
        self.assertEqual(report["token_differences"][0]["first_different_token_index"], 1)

    def test_missing_and_numeric_drift(self):
        before = {"a": self.row}
        self.assertFalse(compare_records(["a"], before, {}, 1)["passed"])
        after = deepcopy(before)
        after["a"]["logprobs"][0] = -0.3
        self.assertFalse(compare_records(["a"], before, after, 0.1)["passed"])
        self.assertTrue(compare_records(["a"], before, after, 0.3)["passed"])
