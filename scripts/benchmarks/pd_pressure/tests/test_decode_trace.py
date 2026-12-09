"""Check generated vLLM traces against both recorded holdout inputs."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest


class DecodeTraceTests(unittest.TestCase):
    def test_recorded_holdout_traces(self):
        generator = Path(__file__).resolve().parents[1] / "decode_trace.py"
        fixtures = [
            (
                "low",
                20,
                "328cfcf5323c47907c2e2d0d0724b6330966105fd7656abe6d125614572a8358",
            ),
            (
                "uneven",
                13,
                "ec22c01014174a9ddca9d6ebf9bf36b7be23b2d689121715164b168cea2bfd66",
            ),
        ]
        for scenario, expected_count, recorded_sha in fixtures:
            with self.subTest(scenario=scenario):
                result = subprocess.check_output(
                    [
                        sys.executable,
                        str(generator),
                        "--scenario",
                        scenario,
                        "--seed",
                        "173",
                    ],
                    text=True,
                )
                self.assertEqual(
                    hashlib.sha256(result.encode()).hexdigest(), recorded_sha
                )
                rows = [json.loads(line) for line in result.splitlines()]
                self.assertEqual(len(rows), expected_count)
                self.assertTrue(
                    all(len(r["hash_ids"]) * 128 == r["input_length"] for r in rows)
                )
