import copy
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmarks.__main__ import main
from benchmarks.artifacts import file_identity, read_json, write_json
from benchmarks.reference_evaluation import QUALITY_TIERS, reference_quality
from benchmarks.translation_cohort_evaluation import evaluate_translation_cohorts


class TranslationCohortEvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "sources" / "en.json"
        self.candidate = self.root / "run" / "translation.bg.json"
        write_json(self.source, {"schema_version": 1, "kind": "transcript"})
        self.units = self.root / "sources" / "units.json"
        write_json(self.units, {"schema_version": 1, "kind": "frozen_units"})
        write_json(self.candidate, {"schema_version": 1, "units": [{"text": "Синтетичен превод."}]})
        self.original = self.root / "references" / "original.bg.json"
        self.corrected = self.root / "cohort" / "ai.bg.json"
        provenance = {"cohort": "ai_assisted_text_review", "human_reviewed": False,
                      "audio_verified": False, "verified_verbatim": False}
        for path, text in ((self.original, "Първоначален текст."), (self.corrected, "Предложен текст.")):
            write_json(path, {"schema_version": 1, "kind": "reference", "language": "bg",
                              "quality_tier": "unverified_embedded", "text": text})
        self.provenance = provenance
        self.plan_path = self.root / "prepared" / "report.json"
        self.job = {"job_id": "sample--nllb", "condition": "nllb-sentences", "sample_id": "sample",
                    "strategy": "sentences",
                    "transcript": file_identity(self.source)}
        self.plan = {"schema_version": 1, "scenes": [{"sample_id": "sample"}],
                     "jobs": [self.job, {**self.job, "job_id": "sample--pending"}]}
        write_json(self.plan_path, self.plan)
        self.state_path = self.root / "execution" / "state.json"
        self.binding = {"job_id": self.job["job_id"], "run_id": "run", "run_path": str(self.candidate.parent)}
        write_json(self.state_path, {"schema_version": 1, "kind": "translation_execution_state",
                                    "plan": file_identity(self.plan_path), "jobs": {
                                        self.job["job_id"]: {"status": "complete", "binding": self.binding},
                                        "sample--pending": {"status": "pending"}}})
        self.cohort_path = self.root / "cohort" / "report.json"
        write_json(self.cohort_path, {"schema_version": 1})
        self.cohort = {"plan": file_identity(self.plan_path), "references": [{
            "sample_id": "sample", "transcript": file_identity(self.source),
            "english_source": file_identity(self.source), "original_reference": file_identity(self.original),
            "frozen_units": {"sentences": file_identity(self.units)},
            "reference": file_identity(self.corrected)}]}
        self.prepared = {"candidate": file_identity(self.candidate), "transcript": file_identity(self.source),
                         "english_lineage": {"reviewed_english_source": file_identity(self.source)},
                         "frozen_units": file_identity(self.units), "unit_count": 1,
                         "model": {"backend": "nllb"}, "configuration": {"backend": "nllb"}}

    def evaluate(self, **kwargs):
        def scored(candidate, reference, mode, **options):
            return {"issues": [], "reference_quality": {"tier": "unverified_embedded"},
                    "metrics": {"chrf_plus_plus": 12.0, "bleu": 3.0},
                    "reference_sha256": file_identity(reference)["sha256"]}

        with (
            patch("benchmarks.ai_assisted_references.read_ai_assisted_cohort", return_value=self.cohort),
            patch("benchmarks.translation_cohort_evaluation._validate_saved_binding") as checked,
            patch("benchmarks.translation_cohort_evaluation.bind_prepared_translation", return_value=self.prepared),
            patch("benchmarks.translation_cohort_evaluation.evaluate_candidate", side_effect=scored) as evaluate,
            patch("subprocess.Popen", side_effect=AssertionError("No inference or subprocess permitted")),
        ):
            path = evaluate_translation_cohorts(self.plan_path, self.state_path, self.cohort_path,
                                                kwargs.pop("output_root", self.root / "evaluations"), **kwargs)
        return path, checked, evaluate

    def test_pairs_both_cohorts_without_executing_pending_jobs_or_changing_inputs(self):
        before = {p: p.read_bytes() for p in self.root.rglob("*.json")}
        path, checked, evaluate = self.evaluate()
        report = read_json(path / "report.json")
        self.assertEqual((report["evaluated_candidate_count"], report["evaluated_reference_pairs"],
                          report["unexecuted_job_count"]), (1, 2, 1))
        self.assertFalse(report["inference_performed"])
        self.assertEqual([p["cohort"] for p in report["candidates"][0]["paired_evaluations"]],
                         ["original_embedded", "ai_assisted_text_review"])
        checked.assert_called_once_with(self.binding, self.job)
        self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(len(report["corpus_metrics"]), 2)
        self.assertIsNone(report["source_semantic_assessment"])
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        second, _, _ = self.evaluate()
        self.assertNotEqual(second, path)

    def test_rejects_different_plan_and_source_before_scoring(self):
        for changed in ("plan", "source", "units"):
            with self.subTest(changed=changed):
                original = copy.deepcopy(self.cohort)
                if changed == "plan":
                    self.cohort["plan"]["sha256"] = "mismatch"
                elif changed == "source":
                    self.cohort["references"][0]["english_source"]["sha256"] = "mismatch"
                else:
                    self.cohort["references"][0]["frozen_units"]["sentences"]["sha256"] = "mismatch"
                with self.assertRaisesRegex(ValueError, "immutable preparation|English source|frozen translation units"):
                    self.evaluate()
                self.cohort = original

    def test_report_output_cannot_be_inside_frozen_preparation_or_reference_directory(self):
        for output in (self.plan_path.parent, self.original.parent, self.cohort_path.parent):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "outside immutable"):
                self.evaluate(output_root=output)

    def test_cli_registration_and_evaluation_have_no_inference_path(self):
        with (
            patch("benchmarks.ai_assisted_references.register_ai_assisted", return_value=Path("new/cohort")) as register,
            patch("benchmarks.translation_cohort_evaluation.evaluate_translation_cohorts", return_value=Path("new/evaluation")) as evaluate,
            patch("benchmarks.__main__.run_experiment", side_effect=AssertionError("No inference")),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(["translation-register-ai-references", "--plan", "plan", "--review-directory", "review",
                                   "--output-root", "new"]), 0)
            self.assertEqual(main(["translation-cohort-evaluate", "--plan", "plan", "--state", "state", "--cohort", "cohort",
                                   "--output-root", "new", "--semantic-assessment", "semantic"]), 0)
        register.assert_called_once_with(Path("plan"), Path("review"), Path("new"))
        evaluate.assert_called_once_with(Path("plan"), Path("state"), Path("cohort"), Path("new"),
                                        semantic_assessment_path=Path("semantic"))

    def test_quality_contract_is_unchanged_and_ai_provenance_cannot_claim_human_review(self):
        self.assertEqual(QUALITY_TIERS, {"unverified_embedded", "human_reviewed_subtitle", "verified_verbatim"})
        reference = {"quality_tier": "unverified_embedded"}
        legacy = reference_quality(reference)
        self.assertNotIn("evaluation_provenance", legacy)
        reference["evaluation_provenance"] = self.provenance
        result = reference_quality(reference)
        self.assertEqual(result["tier"], "unverified_embedded")
        self.assertTrue(result["approximate"])
        self.assertFalse(result["verbatim"])
        self.assertEqual(result["evaluation_provenance"], self.provenance)
        for key in ("human_reviewed", "audio_verified", "verified_verbatim"):
            bad = copy.deepcopy(reference)
            bad["evaluation_provenance"][key] = True
            with self.subTest(key=key), self.assertRaises(ValueError):
                reference_quality(bad)
        with self.assertRaises(ValueError):
            reference_quality({**reference, "quality_tier": "human_reviewed_subtitle"})
