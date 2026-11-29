import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.artifacts import read_json, sha256_file, write_json
from benchmarks.asr_batch import _digest
from benchmarks.asr_batch_reports import evaluate_batch
from benchmarks.evaluation import text_metrics
from benchmarks.methodology_reports import evaluate_methodologies
from benchmarks.reviewed_evaluation import COHORTS, corpus, evaluate_reviewed, oracle_benchmark


class ReviewedEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.run = self.root / "runs" / "saved"
        self.embedded = self.root / "references" / "embedded.json"
        self.reviewed = self.root / "reviewed" / "reference.json"
        self.sample_manifest = self.root / "samples" / "manifest.json"
        self.plan_path = self.root / "batch" / "plan.json"
        self.state_path = self.root / "batch" / "state.json"
        self.selection_path = self.root / "registration" / "selection.json"
        self.output = self.root / "new-evaluations"
        self.candidate_path = self.run / "transcript.json"
        self.candidate = {
            "schema_version": 1,
            "kind": "transcript", "language": "en", "input_provenance": "asr_experimental",
            "input_identity": {"sha256": "audio"}, "text": "Hello, hello.",
            "segments": [{"start": 0, "end": 2, "text": "Hello, hello."}],
        }
        self.manifest = {
            "schema_version": 1,
            "kind": "run", "run_id": "saved", "mode": "experiment-asr", "status": "complete",
            "input": {"sha256": "audio"},
            "origin": {"media_identity": {"sha256": "media", "selected_stream_index": 2}},
            "configuration": {"backend": "parakeet", "chunk_seconds": 30},
            "models": {"parakeet": {"revision": "frozen", "files": {"model.nemo": {"sha256": "model"}}}},
            "artifacts": {"transcript": "transcript.json"},
        }
        write_json(self.candidate_path, self.candidate)
        write_json(self.run / "manifest.json", self.manifest)
        self.original_reference = {
            "schema_version": 1,
            "kind": "reference", "language": "en", "quality_tier": "unverified_embedded",
            "input_identity": {"audio_sha256": "audio"},
            "segments": [{"start": 0, "end": 2, "text": "<i>ANNOUNCER:</i> Hello, hello. [LAUGHING]"}],
        }
        write_json(self.embedded, self.original_reference)
        write_json(self.sample_manifest, {"schema_version": 1, "kind": "dataset_sample"})
        self.job = {
            "job_id": "sample--parakeet", "sample_id": "groundhog-day-01", "title": "Groundhog Day",
            "split": "development", "condition": "parakeet-control",
            "inference": {"audio_sha256": "audio", "source_offset_seconds": 300,
                          "media_identity": {"sha256": "media", "selected_stream_index": 2}},
            "configuration": self.manifest["configuration"],
            "model": {"identity": self.manifest["models"]["parakeet"]},
        }
        self.plan = {
            "schema_version": 1,
            "kind": "asr_batch_plan", "jobs": [self.job],
            "evaluation": {"samples": {self.job["sample_id"]: {
                "reference_path": str(self.embedded), "reference_sha256": sha256_file(self.embedded),
                "reference_quality_tier": "unverified_embedded", "reference_revision": "embedded.json",
                "sample_manifest_path": str(self.sample_manifest),
                "sample_manifest_sha256": sha256_file(self.sample_manifest),
            }}},
        }
        self.plan["plan_id"] = _digest(self.plan)
        write_json(self.plan_path, self.plan)
        self.state = {
            "schema_version": 1,
            "kind": "asr_batch_state", "plan_id": self.plan["plan_id"], "plan_sha256": sha256_file(self.plan_path),
            "jobs": {self.job["job_id"]: {
                "status": "complete", "run_dir": str(self.run), "run_id": "saved",
                "manifest_sha256": sha256_file(self.run / "manifest.json"),
                "transcript_sha256": sha256_file(self.candidate_path),
            }},
        }
        write_json(self.state_path, self.state)
        self.legacy_path = evaluate_batch(self.plan_path, self.state_path, self.root / "legacy") / "report.json"
        self.method_path = evaluate_methodologies(self.plan_path, self.state_path, self.legacy_path, self.root / "methods") / "report.json"
        self.revised = {
            **self.original_reference, "quality_tier": "human_reviewed_subtitle",
            "parent_reference_sha256": sha256_file(self.embedded), "segments": self.candidate["segments"],
        }
        write_json(self.reviewed, self.revised)
        self.selection = {
            "schema_version": 1,
            "kind": "asr_selection", "inference_plan": {
                "path": str(self.plan_path), "sha256": sha256_file(self.plan_path), "plan_id": self.plan["plan_id"],
            },
            "samples": [{
                "sample_id": self.job["sample_id"], "title": self.job["title"], "split": "development",
                "audio_sha256": "audio", "audio_stream": 2, "start_seconds": 300,
                "media_identity": {"sha256": "media"},
                "sample_manifest": str(self.sample_manifest), "sample_manifest_sha256": sha256_file(self.sample_manifest),
                "reference_path": str(self.reviewed), "reference_sha256": sha256_file(self.reviewed),
                "reference_quality_tier": "human_reviewed_subtitle", "reference_revision": "reviewed-v1",
                "original_reference_sha256": sha256_file(self.embedded),
            }],
        }
        write_json(self.selection_path, self.selection)

    def tearDown(self):
        self.temporary.cleanup()

    def evaluate(self):
        return evaluate_reviewed(self.plan_path, self.state_path, self.selection_path, self.legacy_path, self.method_path, self.output)

    def test_three_cohorts_are_immutable_and_reviewed_scores_can_differ(self):
        inputs = [self.plan_path, self.state_path, self.selection_path, self.legacy_path, self.method_path,
                  self.embedded, self.reviewed, self.candidate_path, self.run / "manifest.json"]
        identities = {path: sha256_file(path) for path in inputs}
        destination = self.evaluate()
        other = self.evaluate()
        self.assertNotEqual(destination, other)
        self.assertEqual(identities, {path: sha256_file(path) for path in inputs})
        report = read_json(destination / "report.json")
        self.assertEqual(report["summary"]["complete"], 1)
        cell = report["cells"][0]
        legacy = read_json(self.legacy_path)["cells"][0]
        methods = read_json(self.method_path)["cells"][0]["methodologies"]
        self.assertEqual(cell["cohorts"][COHORTS[0]]["metrics"], legacy["metrics"])
        self.assertEqual(cell["cohorts"][COHORTS[1]], methods["dialogue-v1"])
        self.assertEqual(cell["metrics"]["wer"]["normalized"]["rate"], 0)
        self.assertGreater(legacy["metrics"]["wer"]["normalized"]["rate"], 0)
        self.assertEqual(cell["reference_quality_tier"], "human_reviewed_subtitle")
        self.assertEqual(cell["inference_measurements"], legacy["inference_measurements"])
        self.assertEqual(cell["native_timing"], legacy["native_timing"])
        binding = read_json(destination / "evaluation-binding.json")
        self.assertEqual(binding["run_bindings"], self.state["jobs"])
        self.assertEqual(binding["selection"]["sha256"], sha256_file(self.selection_path))
        self.assertEqual(report["sensitivity"][-1]["candidate_interval_exclusions"], [])

    def test_reference_revision_sha_audio_parent_and_quality_are_checked(self):
        for field, value, expected in (
            ("reference_sha256", "wrong", "SHA256"),
            ("audio_sha256", "wrong", "audio identity"),
            ("audio_stream", 3, "media identity"),
            ("start_seconds", 301, "offset"),
            ("original_reference_sha256", "wrong", "parent"),
            ("reference_quality_tier", "verified_verbatim", "quality tier"),
        ):
            with self.subTest(field=field):
                changed = copy.deepcopy(self.selection)
                changed["samples"][0][field] = value
                write_json(self.selection_path, changed)
                cell = read_json(self.evaluate() / "report.json")["cells"][0]
                self.assertEqual(cell["status"], "evaluation_failed")
                self.assertIn(expected, cell["issues"][0])

    def test_historical_candidate_and_envelope_sha_must_match(self):
        historical = read_json(self.method_path)
        for field in ("candidate_sha256", "evaluation_sha256"):
            with self.subTest(field=field):
                changed = copy.deepcopy(historical)
                changed["cells"][0][field] = "wrong"
                write_json(self.method_path, changed)
                report = read_json(self.evaluate() / "report.json")
                self.assertEqual(report["cells"][0]["status"], "evaluation_failed")
        write_json(self.method_path, historical)

    def test_candidate_configuration_changes_fail_without_invoking_inference(self):
        changed = {**self.manifest, "configuration": {"backend": "parakeet", "chunk_seconds": 999}}
        write_json(self.run / "manifest.json", changed)
        with patch("benchmarks.asr_batch.execute_batch") as executor:
            cell = read_json(self.evaluate() / "report.json")["cells"][0]
            self.assertIn("manifest changed", cell["issues"][0])
            executor.assert_not_called()

    def test_new_reference_parent_audio_declarations_cannot_be_omitted(self):
        for field in ("parent_reference_sha256", "input_identity"):
            with self.subTest(field=field):
                changed = {key: value for key, value in self.revised.items() if key != field}
                write_json(self.reviewed, changed)
                self.selection["samples"][0]["reference_sha256"] = sha256_file(self.reviewed)
                write_json(self.selection_path, self.selection)
                cell = read_json(self.evaluate() / "report.json")["cells"][0]
                self.assertEqual(cell["status"], "evaluation_failed")

    def test_output_isolation_and_exact_plan_selection_binding(self):
        for output in (self.run / "new", self.reviewed.parent / "new", self.legacy_path.parent / "new"):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "outside historical"):
                evaluate_reviewed(self.plan_path, self.state_path, self.selection_path, self.legacy_path, self.method_path, output)
        changed = copy.deepcopy(self.selection)
        changed["inference_plan"]["sha256"] = "changed"
        write_json(self.selection_path, changed)
        with self.assertRaisesRegex(ValueError, "unchanged inference plan"):
            self.evaluate()

    def test_holdout_reservations_are_not_opened_or_evaluated(self):
        self.selection["samples"].append({
            "sample_id": "holdout", "title": "Black Mirror", "split": "holdout",
            "reference_path": "/missing/holdout.json",
        })
        write_json(self.selection_path, self.selection)
        self.assertEqual(read_json(self.evaluate() / "report.json")["summary"]["complete"], 1)


def synthetic_cell(sample, condition, reference, hypothesis, tier="human_reviewed_subtitle"):
    return {
        "status": "complete", "sample_id": sample, "condition": condition,
        "job_id": sample + condition, "run_id": "saved-" + sample + condition,
        "manifest_sha256": "manifest-" + sample + condition,
        "candidate_sha256": "candidate-" + sample + condition,
        "reference_sha256": "reference-" + sample,
        "cohorts": {cohort: {
            "metrics": text_metrics(reference, hypothesis), "reference_quality": {"tier": tier},
            "reference_sha256": "reference-" + sample,
        } for cohort in COHORTS},
    }


class ReviewedOracleTests(unittest.TestCase):
    def test_scene_oracle_uses_saved_whole_candidates_and_weighted_counts(self):
        cells = [
            synthetic_cell("a", "whisper-v1", "one two", "one"),
            synthetic_cell("a", "parakeet-control", "one two", "one two"),
            synthetic_cell("b", "whisper-v1", "one two three four", "one two three four"),
            synthetic_cell("b", "parakeet-control", "one two three four", "one two"),
        ]
        result = oracle_benchmark(cells, COHORTS[2])[0]
        fixed = result["level_1_best_globally_fixed_condition"]
        scene = result["level_2_best_existing_candidate_per_scene"]
        self.assertEqual(fixed["condition"], "whisper-v1")
        self.assertEqual(fixed["metrics"]["wer"]["normalized"]["rate"], 1 / 6)
        self.assertEqual([row["condition"] for row in scene["choices"]], ["parakeet-control", "whisper-v1"])
        self.assertEqual(scene["metrics"]["wer"]["normalized"]["rate"], 0)
        improvement = result["level_2_improvement_over_level_1"]["wer"]["normalized"]
        self.assertEqual(improvement["relative_rate_reduction"], 1)
        self.assertEqual(improvement["remaining_errors"], 0)
        self.assertEqual(result["level_3_aligned_span_oracle"]["status"], "not_implemented")
        self.assertNotIn("text", scene)

    def test_ties_are_explicit_deterministic_and_zero_baseline_has_reason(self):
        rows = [synthetic_cell("a", condition, "word", "word") for condition in ("parakeet-control", "whisper-v1")]
        first = oracle_benchmark(rows, COHORTS[2])
        self.assertEqual(first, oracle_benchmark(list(reversed(rows)), COHORTS[2]))
        fixed = first[0]["level_1_best_globally_fixed_condition"]
        self.assertEqual(fixed["condition"], "whisper-v1")
        self.assertEqual(fixed["tied_conditions"], ["whisper-v1", "parakeet-control"])
        improvement = first[0]["level_2_improvement_over_level_1"]["wer"]["normalized"]
        self.assertIsNone(improvement["relative_rate_reduction"])
        self.assertIn("Zero", improvement["relative_rate_reduction_reason"])

    def test_tiers_never_mix_and_missing_conditions_block_oracle(self):
        rows = [
            synthetic_cell("a", "whisper-v1", "word word", "word"),
            synthetic_cell("b", "whisper-v1", "word", "word", "verified_verbatim"),
        ]
        self.assertEqual(len(corpus(rows)[COHORTS[2]]), 2)
        self.assertEqual(len(oracle_benchmark(rows, COHORTS[2])), 2)
        rows.append(synthetic_cell("c", "parakeet-control", "word", "word"))
        approximate = oracle_benchmark(rows, COHORTS[2])[0]
        self.assertEqual(approximate["status"], "unavailable")

    def test_duplicate_reference_denominators_and_empty_references_are_rejected(self):
        rows = [synthetic_cell("a", "whisper-v1", "word", "word"),
                synthetic_cell("a", "parakeet-control", "word word", "word")]
        with self.assertRaisesRegex(ValueError, "denominator"):
            oracle_benchmark(rows, COHORTS[2])
        self.assertEqual(oracle_benchmark([synthetic_cell("a", "whisper-v1", "", "word")], COHORTS[2])[0]["status"], "unavailable")

    def test_incomplete_planned_condition_cannot_disappear_from_oracle(self):
        rows = [synthetic_cell("a", "whisper-v1", "word", "word"),
                {"sample_id": "a", "condition": "parakeet-control", "status": "evaluation_failed"}]
        result = oracle_benchmark(rows, COHORTS[2])
        self.assertEqual(result[0]["status"], "unavailable")
        self.assertIn("planned matrix", result[0]["reason"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            oracle_benchmark([rows[0], rows[0]], COHORTS[2])


if __name__ == "__main__":
    unittest.main()
