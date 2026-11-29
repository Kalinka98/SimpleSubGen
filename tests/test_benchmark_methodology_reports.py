import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.artifacts import read_json, sha256_file, write_json
from benchmarks.asr_batch import _digest
from benchmarks.asr_batch_reports import evaluate_batch
from benchmarks.evaluation import text_metrics
from benchmarks.methodology_reports import _corpus, _pair, evaluate_methodologies


class MethodologyReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.run = self.root / "runs" / "saved"
        self.reference = self.root / "references" / "embedded.v1.json"
        self.sample_manifest = self.root / "samples" / "manifest.json"
        self.plan_path = self.root / "batch" / "plan.json"
        self.state_path = self.root / "batch" / "state.json"
        self.output = self.root / "new-methodology-evaluations"
        self.candidate_path = self.run / "transcript.json"
        self.candidate = {
            "schema_version": 1,
            "kind": "transcript",
            "language": "en",
            "input_provenance": "asr_experimental",
            "input_identity": {"sha256": "audio"},
            "text": "Hello, hello.",
            "segments": [{"start": 0, "end": 2, "text": "Hello, hello."}],
        }
        self.manifest = {
            "schema_version": 1,
            "kind": "run",
            "run_id": "saved",
            "mode": "experiment-asr",
            "status": "complete",
            "input": {"sha256": "audio"},
            "origin": {"media_identity": {"sha256": "media", "selected_stream_index": 2}},
            "configuration": {"backend": "parakeet", "chunk_seconds": 30},
            "models": {
                "parakeet": {"revision": "frozen", "files": {"model.nemo": {"sha256": "model"}}}
            },
            "artifacts": {"transcript": "transcript.json"},
        }
        write_json(self.candidate_path, self.candidate)
        write_json(self.run / "manifest.json", self.manifest)
        write_json(
            self.reference,
            {
                "schema_version": 1,
                "kind": "reference",
                "language": "en",
                "quality_tier": "unverified_embedded",
                "input_identity": {"audio_sha256": "audio"},
                "segments": [
                    {
                        "id": "cue-7",
                        "start": 0,
                        "end": 2,
                        "text": "<i>ANNOUNCER:</i> Hello, hello. [LAUGHING]",
                    }
                ],
            },
        )
        write_json(self.sample_manifest, {"schema_version": 1, "kind": "dataset_sample"})
        self.job = {
            "job_id": "sample-01--parakeet-control",
            "sample_id": "groundhog-day-01",
            "title": "Groundhog Day",
            "split": "development",
            "condition": "parakeet-control",
            "inference": {
                "audio_sha256": "audio",
                "media_identity": {"sha256": "media", "selected_stream_index": 2},
            },
            "configuration": self.manifest["configuration"],
            "model": {"identity": self.manifest["models"]["parakeet"]},
        }
        self.plan = {
            "schema_version": 1,
            "kind": "asr_batch_plan",
            "jobs": [self.job],
            "evaluation": {
                "samples": {
                    self.job["sample_id"]: {
                        "reference_path": str(self.reference),
                        "reference_sha256": sha256_file(self.reference),
                        "reference_quality_tier": "unverified_embedded",
                        "reference_revision": "embedded.v1.json",
                        "sample_manifest_path": str(self.sample_manifest),
                        "sample_manifest_sha256": sha256_file(self.sample_manifest),
                    }
                }
            },
        }
        self.state = {
            "schema_version": 1,
            "kind": "asr_batch_state",
            "jobs": {
                self.job["job_id"]: {
                    "status": "complete",
                    "run_dir": str(self.run),
                    "run_id": "saved",
                    "manifest_sha256": sha256_file(self.run / "manifest.json"),
                    "transcript_sha256": sha256_file(self.candidate_path),
                }
            },
        }
        self.save_batch()
        self.legacy_dir = evaluate_batch(self.plan_path, self.state_path, self.root / "legacy")
        self.legacy_path = self.legacy_dir / "report.json"
        self.legacy = read_json(self.legacy_path)

    def tearDown(self):
        self.temporary.cleanup()

    def save_batch(self):
        self.plan["plan_id"] = _digest(
            {key: value for key, value in self.plan.items() if key != "plan_id"}
        )
        write_json(self.plan_path, self.plan)
        self.state["plan_id"] = self.plan["plan_id"]
        self.state["plan_sha256"] = sha256_file(self.plan_path)
        write_json(self.state_path, self.state)

    def evaluate(self):
        return evaluate_methodologies(
            self.plan_path, self.state_path, self.legacy_path, self.output
        )

    def test_legacy_exact_match_paired_cleaning_and_immutable_repeated_exports(self):
        inputs = [
            self.plan_path,
            self.state_path,
            self.reference,
            self.candidate_path,
            self.run / "manifest.json",
            self.legacy_path,
        ]
        originals = {path: sha256_file(path) for path in inputs}
        destination = self.evaluate()
        repeated = self.evaluate()
        self.assertNotEqual(destination, repeated)
        self.assertEqual(originals, {path: sha256_file(path) for path in inputs})
        report = read_json(destination / "report.json")
        self.assertEqual(report["summary"]["legacy_exact_matches"], 1)
        self.assertEqual(report["summary"]["complete"], 1)
        cell = report["cells"][0]
        self.assertEqual(
            cell["methodologies"]["legacy-v1"]["metrics"], self.legacy["cells"][0]["metrics"]
        )
        self.assertEqual(
            cell["methodologies"]["dialogue-v1"]["metrics"]["wer"]["normalized"]["rate"], 0
        )
        self.assertEqual(cell["reference_quality_tier"], "unverified_embedded")
        self.assertEqual(cell["paired"]["reference_word_counts"]["transformed"]["normalized"], 2)
        self.assertGreater(cell["paired"]["reference_word_counts"]["original"]["normalized"], 2)
        self.assertEqual(
            report["scene_diagnostics"][0]["reference_sha256"], sha256_file(self.reference)
        )
        self.assertIsNotNone(report["scene_diagnostics"][0]["reference_normalization"])
        envelope = read_json(destination / cell["evaluation_artifact"])
        self.assertEqual(envelope["candidate"]["sha256"], sha256_file(self.candidate_path))
        self.assertEqual(envelope["model_identity"], self.manifest["models"])
        self.assertEqual(envelope["job"]["configuration"], self.job["configuration"])
        self.assertTrue(envelope["legacy_reproducibility"]["exact_metrics_match"])
        self.assertIn("reference_evaluation.py", report["evaluator_adapter_sha256"])
        self.assertEqual(report["sensitivity"][1]["corpus"], {"legacy-v1": [], "dialogue-v1": []})
        self.assertTrue(report["sensitivity"][1]["diagnostic_only"])
        self.assertIn("singing", (destination / "report.md").read_text().casefold())

    def test_legacy_metric_drift_fails_and_preserves_failed_envelope(self):
        self.legacy["cells"][0]["metrics"]["wer"]["normalized"]["rate"] = 0.123
        write_json(self.legacy_path, self.legacy)
        destination = self.evaluate()
        report = read_json(destination / "report.json")
        cell = report["cells"][0]
        self.assertEqual(cell["status"], "evaluation_failed")
        self.assertIn("not exactly reproducible", cell["issues"][0])
        self.assertEqual(report["corpus"], {"legacy-v1": [], "dialogue-v1": []})
        envelope = read_json(destination / cell["evaluation_artifact"])
        self.assertEqual(envelope["status"], "evaluation_failed")
        self.assertEqual(set(envelope["methodologies"]), {"legacy-v1", "dialogue-v1"})
        self.assertEqual(read_json(destination / "manifest.json")["status"], "incomplete")

    def test_legacy_identity_or_historical_envelope_mismatch_cannot_be_scored(self):
        for field in ("candidate_sha256", "reference_sha256", "evaluation_sha256"):
            with self.subTest(field=field):
                altered = copy.deepcopy(self.legacy)
                altered["cells"][0][field] = "changed"
                write_json(self.legacy_path, altered)
                destination = self.evaluate()
                report = read_json(destination / "report.json")
                self.assertEqual(report["summary"]["complete"], 0)
                self.assertEqual(report["cells"][0]["status"], "evaluation_failed")

    def test_changed_reference_and_candidate_fail_without_altering_inputs(self):
        original = self.reference.read_bytes()
        self.reference.write_bytes(original + b" ")
        destination = self.evaluate()
        cell = read_json(destination / "report.json")["cells"][0]
        self.assertIn("reference SHA256 changed", cell["issues"][0])
        self.reference.write_bytes(original)
        write_json(self.candidate_path, {**self.candidate, "text": "different"})
        destination = self.evaluate()
        cell = read_json(destination / "report.json")["cells"][0]
        self.assertIn("transcript changed", cell["issues"][0])

    def test_frozen_state_and_historical_plan_binding_are_required(self):
        changed = {**self.legacy, "plan_id": "another-plan"}
        write_json(self.legacy_path, changed)
        with self.assertRaisesRegex(ValueError, "exact plan"):
            self.evaluate()
        write_json(self.legacy_path, self.legacy)
        write_json(self.state_path, {**self.state, "plan_sha256": "changed"})
        with self.assertRaisesRegex(ValueError, "exact frozen plan"):
            self.evaluate()

    def test_output_cannot_enter_old_report_reference_or_inference_directory(self):
        for output in (self.legacy_dir, self.reference.parent / "new", self.run / "new"):
            with (
                self.subTest(output=output),
                self.assertRaisesRegex(ValueError, "outside historical"),
            ):
                evaluate_methodologies(self.plan_path, self.state_path, self.legacy_path, output)

    def test_holdout_is_rejected_before_references_are_opened(self):
        self.job["title"] = "Black Mirror"
        self.save_batch()
        with patch("benchmarks.methodology_reports._reference_binding") as reference_reader:
            with self.assertRaisesRegex(ValueError, "holdout"):
                self.evaluate()
            reference_reader.assert_not_called()

    def test_corpus_is_weighted_and_quality_partitions_stay_separate(self):
        cells = []
        for sample, tier, reference, hypothesis in (
            ("a", "unverified_embedded", "a b", "a"),
            ("b", "unverified_embedded", "a b c d e f g h", "a b c d e f g h"),
            ("c", "verified_verbatim", "a", "b"),
        ):
            measured = text_metrics(reference, hypothesis)
            cells.append(
                {
                    "status": "complete",
                    "sample_id": sample,
                    "condition": "parakeet-control",
                    "reference_quality_tier": tier,
                    "methodologies": {
                        method: {"metrics": measured} for method in ("legacy-v1", "dialogue-v1")
                    },
                }
            )
        corpus = _corpus(cells)
        for groups in corpus.values():
            self.assertEqual(len(groups), 2)
            approximate, verified = groups
            self.assertEqual(approximate["metrics"]["wer"]["normalized"]["rate"], 0.1)
            self.assertEqual(approximate["metrics"]["wer"]["normalized"]["reference_units"], 10)
            self.assertEqual(verified["metrics"]["wer"]["normalized"]["rate"], 1)
        self.assertEqual(
            _pair(
                {
                    "legacy-v1": {"metrics": text_metrics("", "a")},
                    "dialogue-v1": {"metrics": text_metrics("", "")},
                }
            )["rate_delta_dialogue_minus_legacy"]["wer"]["normalized"],
            None,
        )


if __name__ == "__main__":
    unittest.main()
