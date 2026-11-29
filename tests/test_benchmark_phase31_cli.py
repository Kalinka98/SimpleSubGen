import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmarks.__main__ import main, parser
from benchmarks.artifacts import write_json


class Phase31CliTests(unittest.TestCase):
    def test_execution_defaults_to_preview_and_has_explicit_bound(self):
        args = parser().parse_args(["translation-batch", "--plan", "plan.json", "--state", "state.json"])
        self.assertFalse(args.execute)
        self.assertFalse(args.retry_failed)
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            write_json(directory / "report.json", {"schema_version": 1, "status": "complete"})
            with patch("benchmarks.translation_execution.run_execution", return_value=directory) as run, \
                 redirect_stdout(io.StringIO()):
                result = main(["translation-batch", "--plan", "plan.json", "--state", "state.json",
                               "--job-id", "severance-01--nllb-sentences", "--max-new-jobs", "1"])
            self.assertEqual(result, 0)
            run.assert_called_once_with(Path("plan.json"), Path("state.json"),
                                        job_ids=["severance-01--nllb-sentences"], max_new_jobs=1,
                                        execute=False, retry_failed=False)

    def test_initialization_uses_frozen_plan_without_inference(self):
        with patch("benchmarks.translation_execution.initialize_execution", return_value=Path("new/state.json")) as init, \
             patch("benchmarks.__main__.run_experiment", side_effect=AssertionError("inference")), \
             redirect_stdout(io.StringIO()):
            result = main(["translation-execution-init", "--plan", "frozen.json", "--output-root", "new"])
        self.assertEqual(result, 0)
        init.assert_called_once_with(Path("frozen.json"), Path("new"))

    def test_binding_has_no_bulgarian_reference_argument_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "binding.json"
            with patch("benchmarks.prepared_translation_evaluation.bind_prepared_translation",
                       return_value={"schema_version": 1, "kind": "prepared_translation_evaluation_binding", "status": "complete"}) as bind, \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                argv = ["translation-bind", "--plan", "plan.json", "--job-id", "sample--model-sentences",
                        "--run", "explicit-run", "--output", str(output)]
                self.assertEqual(main(argv), 0)
                self.assertEqual(main(argv), 2)
            bind.assert_called_once_with(Path("plan.json"), "sample--model-sentences", Path("explicit-run"))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser().parse_args(argv + ["--reference", "forbidden.json"])

    def test_evaluator_compatibility_is_explicit_and_legacy_call_is_unchanged(self):
        base = ["benchmark-evaluate", "--mode", "translation-only", "--candidate", "candidate.json",
                "--reference", "synthetic.json", "--source", "source.json", "--run", "run"]
        for extra in ([], ["--prepared-plan", "plan.json", "--prepared-job-id", "sample--sentences"]):
            with self.subTest(prepared=bool(extra)), \
                 patch("benchmarks.reference_evaluation.evaluate_candidate",
                       return_value={"schema_version": 1, "kind": "dataset_evaluation", "issues": []}) as evaluate, \
                 redirect_stdout(io.StringIO()):
                self.assertEqual(main(base + extra), 0)
            expected = {"source_path": Path("source.json"), "run_dir": Path("run"), "methodology": "legacy-v1"}
            if extra:
                expected.update(prepared_plan_path=Path("plan.json"), prepared_job_id="sample--sentences")
            evaluate.assert_called_once_with(Path("candidate.json"), Path("synthetic.json"), "translation-only", **expected)

    def test_negative_limit_fails_before_state_or_any_execution(self):
        with redirect_stderr(io.StringIO()), patch("benchmarks.__main__.run_experiment", side_effect=AssertionError("inference")):
            self.assertEqual(main(["translation-batch", "--plan", "missing", "--state", "missing",
                                   "--max-new-jobs", "-1", "--execute"]), 2)
