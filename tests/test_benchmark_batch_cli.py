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

    def test_methodology_dispatch_binds_all_explicit_paths_and_reports_cell_failures(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary)
            for statuses, expected in [
                (["complete", "complete"], 0),
                (["complete", "evaluation_failed"], 1),
                (["complete", "incomplete"], 1),
                (["excluded_holdout"], 1),
            ]:
                with self.subTest(statuses=statuses):
                    write_json(
                        report / "report.json",
                        {"schema_version": 1, "cells": [{"status": status} for status in statuses]},
                    )
                    stdout = io.StringIO()
                    with (
                        patch(
                            "benchmarks.methodology_reports.evaluate_methodologies",
                            return_value=report,
                        ) as evaluate,
                        contextlib.redirect_stdout(stdout),
                    ):
                        actual = main(
                            [
                                "asr-methodology-evaluate",
                                "--plan",
                                "/frozen/plan.json",
                                "--state",
                                "/frozen/state.json",
                                "--legacy-report",
                                "/prior/report.json",
                                "--output-root",
                                str(report),
                            ]
                        )
                    evaluate.assert_called_once_with(
                        Path("/frozen/plan.json"),
                        Path("/frozen/state.json"),
                        Path("/prior/report.json"),
                        report,
                    )
                    self.assertEqual(actual, expected)
                    self.assertIn(f"Methodology report: {report}", stdout.getvalue())

    def test_methodology_dispatch_errors_are_nonzero_without_claiming_a_report(self):
        stderr, stdout = io.StringIO(), io.StringIO()
        with (
            patch(
                "benchmarks.methodology_reports.evaluate_methodologies",
                side_effect=ValueError("stale state"),
            ),
            contextlib.redirect_stderr(stderr),
            contextlib.redirect_stdout(stdout),
        ):
            status = main(
                [
                    "asr-methodology-evaluate",
                    "--plan",
                    "/frozen/plan.json",
                    "--state",
                    "/frozen/state.json",
                    "--legacy-report",
                    "/prior/report.json",
                    "--output-root",
                    "/new/output",
                ]
            )
        self.assertEqual(status, 2)
        self.assertIn("stale state", stderr.getvalue())
        self.assertNotIn("Methodology report:", stdout.getvalue())

    def test_single_evaluation_defaults_to_legacy_and_accepts_explicit_selector(self):
        for method in (None, "legacy-v1", "dialogue-v1"):
            for issues, expected in (([], 0), (["reference mismatch"], 1)):
                with self.subTest(method=method, issues=issues):
                    arguments = [
                        "benchmark-evaluate",
                        "--mode",
                        "asr-only",
                        "--candidate",
                        "/saved/transcript.json",
                        "--reference",
                        "/references/en.json",
                    ]
                    if method is not None:
                        arguments += ["--methodology", method]
                    with (
                        patch(
                            "benchmarks.reference_evaluation.evaluate_candidate",
                            return_value={
                                "schema_version": 1,
                                "kind": "dataset_evaluation",
                                "issues": issues,
                            },
                        ) as evaluate,
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        status = main(arguments)
                    evaluate.assert_called_once_with(
                        Path("/saved/transcript.json"),
                        Path("/references/en.json"),
                        "asr-only",
                        source_path=None,
                        run_dir=None,
                        methodology=method or "legacy-v1",
                    )
                    self.assertEqual(status, expected)

    def test_invalid_methodology_and_missing_legacy_report_are_rejected_before_dispatch(self):
        for arguments in (
            [
                "benchmark-evaluate",
                "--mode",
                "asr-only",
                "--candidate",
                "/candidate.json",
                "--reference",
                "/reference.json",
                "--methodology",
                "latest",
            ],
            [
                "asr-methodology-evaluate",
                "--plan",
                "/plan.json",
                "--state",
                "/state.json",
                "--output-root",
                "/output",
            ],
        ):
            with (
                self.subTest(arguments=arguments),
                patch("benchmarks.reference_evaluation.evaluate_candidate") as single,
                patch("benchmarks.methodology_reports.evaluate_methodologies") as matrix,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as raised:
                    main(arguments)
                self.assertEqual(raised.exception.code, 2)
                single.assert_not_called()
                matrix.assert_not_called()
