import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmarks.__main__ import main, parser
from benchmarks.artifacts import read_json, sha256_file, write_json
from benchmarks.prepared_translation_evaluation import _expected_spec
from benchmarks.translation_execution import initialize_execution, run_execution
from benchmarks.translation_refinement import prepare_refinement
from tests import test_benchmark_translation_preparation as fixtures


class TranslationRefinementTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.TranslationPreparationTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        for model in self.fixture.models.values():
            root = Path(model["model_path"])
            root.mkdir(parents=True)
            (root / "weights.bin").write_bytes(b"xx")
            model["historical_model_identity"] = {"files": {"weights.bin": {"size_bytes": 2, "sha256": sha256_file(root / "weights.bin")}}}
        self.parent = self.fixture.prepare()
        self.plan = self.parent / "report.json"
        self.output = self.fixture.root / "refinement"

    def prepare(self, **kwargs):
        original_open = Path.open

        def guard(path, *args, **options):
            if ".bg." in path.name or path.name == "weights.bin":
                raise AssertionError("No Bulgarian reference or model-weight reads")
            return original_open(path, *args, **options)

        with patch("benchmarks.translation_refinement._english_lineage"), \
             patch.object(Path, "open", guard), \
             patch("subprocess.Popen", side_effect=AssertionError("No inference")):
            return prepare_refinement(self.plan, self.output, **kwargs)

    def test_twenty_jobs_share_exact_bounded_bytes_and_preserve_original_segments(self):
        before = {p: p.read_bytes() for p in self.parent.rglob("*") if p.is_file()}
        result = self.prepare()
        report = read_json(result / "report.json")
        parent = read_json(self.plan)
        self.assertEqual(report["design"]["job_count"], 20)
        self.assertEqual({job["condition"] for job in report["jobs"]}, {
            "nllb-segments-v1-like", "nllb-bounded", "translategemma-bounded", "eurollm-bounded"})
        for scene, original in zip(report["scenes"], parent["scenes"], strict=True):
            self.assertEqual(scene["transcript"]["sha256"], original["transcript"]["sha256"])
            self.assertEqual(scene["frozen_units"]["segments"]["sha256"], original["frozen_units"]["segments"]["sha256"])
            bounded = [j for j in report["jobs"] if j["sample_id"] == scene["sample_id"] and j["strategy"] == "bounded"]
            self.assertEqual(len(bounded), 3)
            self.assertTrue(all(j["frozen_units"] == bounded[0]["frozen_units"] for j in bounded))
            units = read_json(scene["frozen_units"]["bounded"]["path"])
            self.assertEqual("".join(u["text"] for u in units["units"]), units["canonical_text"])
            self.assertEqual(units["reconstruction_version"], "bounded-dialogue-v1")
            self.assertEqual(units["configuration"]["context_units"], 0)
        for job in report["jobs"]:
            spec = _expected_spec(job)
            self.assertNotIn("context_output", spec)
            if job["strategy"] == "bounded":
                self.assertEqual((spec["min_chars"], spec["target_chars"], spec["max_chars"]), (250, 350, 500))
            self.assertEqual(job["future_command_argv"][job["future_command_argv"].index("--network") + 1], "none")
        for p in (result / "inference-inputs").rglob("*.json"):
            self.assertNotIn("FORBIDDEN_BULGARIAN_MARKER", p.read_text())
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        for name, digest in read_json(result / "manifest.json")["files"].items():
            self.assertEqual(sha256_file(result / name), digest)

    def test_reuses_existing_launcher_with_twenty_pending_and_zero_execution(self):
        result = self.prepare()
        state_path = initialize_execution(result / "report.json", self.fixture.root / "execution")
        before = state_path.read_bytes()
        with patch("benchmarks.translation_execution._execute", side_effect=AssertionError("No GPU")):
            invocation = run_execution(result / "report.json", state_path, max_new_jobs=0, execute=True)
        report = read_json(invocation / "report.json")
        self.assertEqual(report["new_job_count"], 0)
        self.assertEqual(report["remaining_job_count"], 20)
        self.assertTrue(all(job["status"] == "bounded_not_started" for job in report["jobs"]))
        self.assertEqual(state_path.read_bytes(), before)

    def test_fails_for_changed_parent_or_invalid_sizes_and_uses_new_directories(self):
        first, second = self.prepare(), self.prepare()
        self.assertNotEqual(first, second)
        with self.assertRaises(ValueError):
            self.prepare(min_chars=500, target_chars=250)
        with self.assertRaises(ValueError):
            prepare_refinement(self.plan, self.parent)
        write_json(self.plan, {"schema_version": 1, "kind": "changed"})
        with self.assertRaisesRegex(ValueError, "immutable"):
            self.prepare()

    def test_cli_preparation_and_review_commands_are_cpu_only(self):
        for command, target, argv, expected in (
            ("translation-refinement-prepare", "benchmarks.translation_refinement.prepare_refinement",
             ["--plan", "parent", "--output-root", "new"],
             ((Path("parent"), Path("new")), {"min_chars": 250, "target_chars": 350, "max_chars": 500})),
            ("translation-quality-report", "benchmarks.translation_quality_reports.quality_report",
             ["--plan", "parent", "--state", "state", "--output-root", "new"],
             ((Path("parent"), Path("state"), Path("new")), {})),
        ):
            with self.subTest(command=command), patch(target, return_value=Path("fresh")) as run, \
                 patch("benchmarks.__main__.run_experiment", side_effect=AssertionError("No inference")), \
                 redirect_stdout(io.StringIO()):
                self.assertEqual(main([command, *argv]), 0)
            run.assert_called_once_with(*expected[0], **expected[1])
        args = parser().parse_args(["experiment-translate", "--backend", "nllb", "--model-path", "cache",
                                   "--transcript", "source", "--strategy", "bounded"])
        self.assertEqual(args.strategy, "bounded")

    def test_prepared_bounded_command_round_trip_through_real_cli_dispatch(self):
        result = self.prepare()
        report = read_json(result / "report.json")
        job = next(j for j in report["jobs"] if j["strategy"] == "bounded")
        argv = job["future_command_argv"]
        argv = argv[argv.index("experiment-translate"):]
        for flag, value in (("--model-path", self.fixture.models["nllb"]["model_path"]),
                            ("--transcript", job["transcript"]["path"]),
                            ("--frozen-units", job["frozen_units"]["path"])):
            argv[argv.index(flag) + 1] = value
        fake_run = self.fixture.root / "fake-run"
        write_json(fake_run / "manifest.json", {"schema_version": 1, "status": "complete"})
        with patch("benchmarks.experiment_cli.run_experiment", return_value=fake_run) as run, \
             redirect_stdout(io.StringIO()):
            self.assertEqual(main(argv), 0)
        spec = run.call_args.kwargs["experiment"]
        self.assertEqual((spec["min_chars"], spec["target_chars"], spec["max_chars"]), (250, 350, 500))
        self.assertEqual(spec["context_units"], 0)
        self.assertNotIn("context_output", spec)


if __name__ == "__main__":
    unittest.main()
