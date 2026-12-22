import json
from pathlib import Path
import unittest

from replay import TRACE


class TestEvidence(unittest.TestCase):
    def test_native_steps(self):
        archive = json.loads((Path(__file__).parent / "evidence/scheduler.json").read_bytes())
        trace = json.loads(TRACE.read_bytes())["requests"]
        self.assertEqual(archive["mode"], "mock_model_output")
        self.assertEqual([r["budget"] for r in archive["results"]], [128,1024])
        for result in archive["results"]:
            budget = result["budget"]
            self.assertEqual(result["completed"],len(trace))
            self.assertEqual(result["mock_tokens"],sum(r["max_tokens"] for r in trace))
            self.assertEqual(result["mixed_step"],dict(stream=1,incoming=min(355,budget-1)))
            self.assertEqual(result["after_abort"],0)
            self.assertEqual(result["cached_followup"],352)
            self.assertEqual(sum(result["seed_prefill"]),355)
            steps = result["steps"]
            self.assertEqual(len(steps),result["iterations"])
            self.assertEqual(set().union(*steps),{str(r["id"]) for r in trace})
            self.assertEqual(sum(sum(s.values()) for s in steps),result["scheduled"])
            for step in steps:
                self.assertTrue(0 < len(step) <= 16)
                self.assertTrue(0 < sum(step.values()) <= budget)
                self.assertGreater(min(step.values()),0)
