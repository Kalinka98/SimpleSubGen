import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmarks.__main__ import main


class Phase34CliTests(unittest.TestCase):
    def test_child_plan_compatibility_requires_explicit_parent_argument(self):
        base = ["translation-cohort-evaluate", "--plan", "child", "--state", "state",
                "--cohort", "cohort", "--output-root", "new"]
        for extra in ([], ["--parent-plan", "parent"]):
            with self.subTest(explicit=bool(extra)), \
                 patch("benchmarks.translation_cohort_evaluation.evaluate_translation_cohorts", return_value=Path("fresh")) as evaluate, \
                 patch("benchmarks.__main__.run_experiment", side_effect=AssertionError("No inference")), \
                 redirect_stdout(io.StringIO()):
                self.assertEqual(main(base + extra), 0)
            kwargs = {"semantic_assessment_path": None}
            if extra:
                kwargs["parent_plan_path"] = Path("parent")
            evaluate.assert_called_once_with(Path("child"), Path("state"), Path("cohort"), Path("new"), **kwargs)

    def test_comparison_uses_exact_reports_without_execution_path(self):
        with patch("benchmarks.translation_comparison.compare_translation_matrices", return_value=Path("fresh")) as compare, \
             patch("benchmarks.__main__.run_experiment", side_effect=AssertionError("No inference")), \
             patch("subprocess.Popen", side_effect=AssertionError("No subprocess")), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(main(["translation-matrix-compare", "--parent-report", "original.json",
                                   "--child-report", "refinement.json", "--output-root", "new"]), 0)
        compare.assert_called_once_with(Path("original.json"), Path("refinement.json"), Path("new"))
