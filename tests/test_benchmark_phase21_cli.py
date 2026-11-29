import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.__main__ import main, parser
from benchmarks.artifacts import write_json


class Phase21CLITests(unittest.TestCase):
    def test_explicit_registration_paths_and_no_inference(self):
        arguments = [
            "asr-register-reviewed",
            "--plan",
            "/frozen/plan.json",
            "--selection",
            "/frozen/selection.json",
            "--corrections-root",
            "/manual",
            "--output-root",
            "/new",
        ]
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "report.json"
            for status, expected in (("complete", 0), ("blocked", 1)):
                with self.subTest(status=status):
                    write_json(report, {"schema_version": 1, "status": status})
                    with (
                        patch(
                            "benchmarks.reviewed_references.register_references",
                            return_value=report,
                        ) as register,
                        patch(
                            "benchmarks.__main__.run_experiment",
                            side_effect=AssertionError("Inference forbidden"),
                        ),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        self.assertEqual(main(arguments), expected)
                    register.assert_called_once_with(
                        Path("/frozen/plan.json"),
                        Path("/frozen/selection.json"),
                        Path("/manual"),
                        Path("/new"),
                    )

    def test_new_evaluation_binding_paths_and_failed_cell_exit(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            for status, expected in (("complete", 0), ("evaluation_failed", 1)):
                with self.subTest(status=status):
                    write_json(output / "report.json", {"schema_version": 1, "cells": [{"status": status}]})
                    with (
                        patch(
                            "benchmarks.reviewed_evaluation.evaluate_reviewed", return_value=output
                        ) as evaluate,
                        patch(
                            "benchmarks.__main__.run_experiment",
                            side_effect=AssertionError("Inference forbidden"),
                        ),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        actual = main(
                            [
                                "asr-reviewed-evaluate",
                                "--plan",
                                "/frozen/plan.json",
                                "--state",
                                "/frozen/state.json",
                                "--selection",
                                "/new/selection.json",
                                "--embedded-report",
                                "/old/embedded.json",
                                "--methodology-report",
                                "/old/methodology.json",
                                "--output-root",
                                str(output),
                            ]
                        )
                    self.assertEqual(actual, expected)
                    evaluate.assert_called_once_with(
                        Path("/frozen/plan.json"),
                        Path("/frozen/state.json"),
                        Path("/new/selection.json"),
                        Path("/old/embedded.json"),
                        Path("/old/methodology.json"),
                        output,
                    )

    def test_reference_annotations_have_separate_selection_and_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            for status, expected in (("complete", 0), ("incomplete", 1)):
                with self.subTest(status=status):
                    write_json(output / "report.json", {"schema_version": 1, "status": status})
                    with (
                        patch(
                            "benchmarks.reference_disagreements.analyze_disagreements",
                            return_value=output,
                        ) as analyze,
                        patch(
                            "benchmarks.__main__.run_experiment",
                            side_effect=AssertionError("Inference forbidden"),
                        ),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        actual = main(
                            [
                                "asr-reference-disagreements",
                                "--alignment-report",
                                "/frozen/alignment.json",
                                "--selection",
                                "/new/selection.json",
                                "--output-root",
                                str(output),
                            ]
                        )
                    self.assertEqual(actual, expected)
                    analyze.assert_called_once_with(
                        Path("/frozen/alignment.json"), Path("/new/selection.json"), output
                    )

    def test_registration_validation_failure_is_nonzero_without_success_claim(self):
        out, err = io.StringIO(), io.StringIO()
        with (
            patch(
                "benchmarks.reviewed_references.register_references",
                side_effect=ValueError("Parent reference mismatch"),
            ),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            status = main(
                [
                    "asr-register-reviewed",
                    "--plan",
                    "/plan",
                    "--selection",
                    "/selection",
                    "--corrections-root",
                    "/manual",
                    "--output-root",
                    "/new",
                ]
            )
        self.assertEqual(status, 2)
        self.assertIn("Parent reference mismatch", err.getvalue())
        self.assertNotIn("Registered reviewed references:", out.getvalue())

    def test_cpu_commands_require_explicit_bindings_and_have_no_inference_switch(self):
        for arguments in (
            ["asr-register-reviewed", "--plan", "/plan"],
            ["asr-reviewed-evaluate", "--selection", "/selection"],
            ["asr-reference-disagreements", "--selection", "/selection"],
            [
                "asr-reference-disagreements",
                "--alignment-report",
                "/report",
                "--selection",
                "/selection",
                "--output-root",
                "/new",
                "--allow-download",
            ],
        ):
            with (
                self.subTest(arguments=arguments),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parser().parse_args(arguments)
