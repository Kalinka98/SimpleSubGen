import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.__main__ import main
from benchmarks.artifacts import write_json


class BatchEvaluationCLITests(unittest.TestCase):
    def test_pending_is_allowed_but_failed_evaluation_has_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary)
            for statuses, expected in [
                ({"complete": 5, "pending": 55}, 0),
                ({"complete": 4, "pending": 55, "evaluation_failed": 1}, 1),
                ({"failed": 1, "pending": 59}, 1),
            ]:
                with self.subTest(statuses=statuses):
                    write_json(
                        report / "report.json",
                        {"schema_version": 1, "summary": {"statuses": statuses}},
                    )
                    with (
                        patch("benchmarks.asr_batch_reports.evaluate_batch", return_value=report),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        actual = main(
                            [
                                "asr-batch-evaluate",
                                "--plan",
                                "/unused-plan.json",
                                "--state",
                                "/unused-state.json",
                                "--output-root",
                                str(report),
                            ]
                        )
                    self.assertEqual(actual, expected)
                    self.assertTrue((report / "report.json").exists())
