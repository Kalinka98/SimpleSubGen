import copy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.artifacts import read_json, sha256_file, write_json
from benchmarks.asr_batch import _digest
from benchmarks.asr_batch_reports import (
    _boundary_diagnostics,
    _control_regressions,
    _inference_measurements,
    _timing_availability,
    aggregate_cells,
    evaluate_batch,
)
from benchmarks.evaluation import text_metrics


class ASRBatchReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.run = self.root / "runs" / "source"
        self.run.mkdir(parents=True)
        self.reference = self.root / "references" / "en.v1.json"
        self.sample_manifest = self.root / "samples" / "manifest.json"
        self.plan_path = self.root / "batch" / "plan.json"
        self.state_path = self.root / "batch" / "state.json"
        self.output = self.root / "reports-output"
        self.candidate = {
            "schema_version": 1,
            "kind": "transcript",
            "language": "en",
            "input_provenance": "asr_experimental",
            "input_identity": {"sha256": "audio"},
            "segments": [{"start": 0, "end": 2, "text": "Hello world."}],
            "text": "Hello world.",
            "native_evidence": {"word_timestamps": None},
        }
        self.manifest = {
            "schema_version": 1,
            "kind": "run",
            "run_id": "frozen-run",
            "status": "complete",
            "mode": "experiment-asr",
            "artifacts": {"transcript": "transcript.json"},
            "input": {"sha256": "audio"},
            "origin": {"media_identity": {"sha256": "media", "selected_stream_index": 2}},
            "configuration": {"backend": "parakeet", "chunk_seconds": 30},
            "models": {
                "parakeet": {"revision": "frozen", "files": {"model.nemo": {"sha256": "model"}}}
            },
            "timings_seconds": {"model_load": 20, "transcription": 4, "wall_total": 26},
            "resources": {"peak_process_gpu_memory_mib": 3000, "peak_process_tree_rss_bytes": 4000},
        }
        write_json(self.run / "transcript.json", self.candidate)
        write_json(self.run / "manifest.json", self.manifest)
        write_json(
            self.reference,
            {
                "schema_version": 1,
                "kind": "reference",
                "language": "en",
                "quality_tier": "verified_verbatim",
                "input_identity": {"audio_sha256": "audio"},
                "segments": [{"start": 0, "end": 2, "text": "hello world"}],
            },
        )
        write_json(self.sample_manifest, {"schema_version": 1, "kind": "dataset_sample"})
        self.job = {
            "job_id": "sample-01--parakeet-control",
            "sample_id": "sample-01",
            "title": "Groundhog Day",
            "split": "development",
            "condition": "parakeet-control",
            "inference": {
                "audio_sha256": "audio",
                "media_identity": {
                    "sha256": "media",
                    "selected_stream_index": 2,
                },
            },
            "configuration": self.manifest["configuration"],
            "model": {"identity": self.manifest["models"]["parakeet"]},
        }
        self.plan = {
            "schema_version": 1,
            "kind": "asr_batch_plan",
            "plan_id": "frozen-plan",
            "jobs": [self.job],
            "evaluation": {
                "samples": {
                    "sample-01": {
                        "reference_path": str(self.reference),
                        "reference_sha256": sha256_file(self.reference),
                        "reference_quality_tier": "verified_verbatim",
                        "reference_revision": "en.v1.json",
                        "sample_manifest_path": str(self.sample_manifest),
                        "sample_manifest_sha256": sha256_file(self.sample_manifest),
                    }
                }
            },
        }
        self.state = {
            "schema_version": 1,
            "kind": "asr_batch_state",
            "plan_id": "frozen-plan",
            "jobs": {
                self.job["job_id"]: {
                    "status": "complete",
                    "run_dir": str(self.run),
                    "run_id": "frozen-run",
                    "manifest_sha256": sha256_file(self.run / "manifest.json"),
                    "transcript_sha256": sha256_file(self.run / "transcript.json"),
                    "operation": "existing",
                }
            },
        }
        self.save_batch()

    def tearDown(self):
        self.temporary.cleanup()

    def save_batch(self):
        self.plan["plan_id"] = _digest(
            {key: value for key, value in self.plan.items() if key != "plan_id"}
        )
        self.state["plan_id"] = self.plan["plan_id"]
        write_json(self.plan_path, self.plan)
        self.state["plan_sha256"] = sha256_file(self.plan_path)
        write_json(self.state_path, self.state)

    def evaluate(self):
        # Execution's binding validator has its own independent model/config tests.
        # Here a controlled immutable inference manifest isolates evaluator behavior.
        with patch("benchmarks.asr_batch_reports._validate_binding", return_value=self.manifest):
            return evaluate_batch(self.plan_path, self.state_path, self.output)

    def report(self):
        destination = self.evaluate()
        return destination, read_json(destination / "report.json")

    def test_immutable_unique_exports_bind_exact_inputs_and_preserve_sources(self):
        inputs = [
            self.reference,
            self.sample_manifest,
            self.run / "manifest.json",
            self.run / "transcript.json",
        ]
        originals = {path: sha256_file(path) for path in inputs}
        destination, report = self.report()
        repeated = self.evaluate()
        self.assertNotEqual(destination, repeated)
        self.assertEqual(originals, {path: sha256_file(path) for path in inputs})
        cell = report["cells"][0]
        self.assertEqual(cell["status"], "complete")
        self.assertEqual(cell["metrics"]["wer"]["normalized"]["rate"], 0)
        self.assertEqual(cell["metrics"]["wer"]["raw"]["rate"], 1)
        envelope = read_json(destination / cell["evaluation_artifact"])
        self.assertEqual(envelope["reference"]["reference_sha256"], sha256_file(self.reference))
        self.assertEqual(envelope["candidate"]["sha256"], sha256_file(self.run / "transcript.json"))
        self.assertEqual(envelope["job"]["sample_id"], "sample-01")
        self.assertEqual(envelope["model_identity"], self.manifest["models"])
        self.assertIn("reference_evaluation.py", envelope["evaluator_adapter_sha256"])
        self.assertIn("quadratic", report["required_optimization"])

    def test_execution_validator_integrates_exact_configuration_and_model_binding(self):
        destination = evaluate_batch(self.plan_path, self.state_path, self.output)
        report = read_json(destination / "report.json")
        self.assertEqual(report["summary"]["complete"], 1)
        self.job["configuration"]["chunk_seconds"] = 25
        self.save_batch()
        destination = evaluate_batch(self.plan_path, self.state_path, self.output)
        report = read_json(destination / "report.json")
        self.assertEqual(report["summary"]["complete"], 0)
        self.assertIn("configuration", report["cells"][0]["issues"][0])

    def test_pending_failed_and_running_cells_remain_visible_without_reference_reads(self):
        self.plan["jobs"] = []
        self.state["jobs"] = {}
        for index, status in enumerate([None, "failed", "running"]):
            job = {**self.job, "job_id": f"job-{index}", "condition": f"condition-{index}"}
            self.plan["jobs"].append(job)
            if status:
                self.state["jobs"][job["job_id"]] = {
                    "status": status,
                    "error": "failure" if status == "failed" else None,
                }
        self.save_batch()
        self.reference.unlink()
        _, report = self.report()
        self.assertEqual(
            [cell["status"] for cell in report["cells"]], ["pending", "failed", "running"]
        )
        self.assertEqual(report["corpus"], [])
        self.assertEqual(report["summary"]["expected_jobs"], 3)

    def test_frozen_reference_changed_or_wrong_tier_fails_without_scores(self):
        original = read_json(self.reference)
        write_json(self.reference, {**original, "quality_tier": "unverified_embedded"})
        _, report = self.report()
        self.assertIn("SHA256 changed", report["cells"][0]["issues"][0])
        self.plan["evaluation"]["samples"]["sample-01"]["reference_sha256"] = sha256_file(
            self.reference
        )
        self.save_batch()
        _, report = self.report()
        self.assertIn("quality tier", report["cells"][0]["issues"][0])
        self.assertEqual(report["corpus"], [])

    def test_reference_audio_mismatch_fails(self):
        reference = read_json(self.reference)
        reference["input_identity"]["audio_sha256"] = "another-scene"
        write_json(self.reference, reference)
        self.plan["evaluation"]["samples"]["sample-01"]["reference_sha256"] = sha256_file(
            self.reference
        )
        self.save_batch()
        _, report = self.report()
        self.assertIn("audio identity", report["cells"][0]["issues"][0])

    def test_candidate_changed_and_execution_binding_failure_are_not_scored(self):
        write_json(self.run / "transcript.json", {**self.candidate, "text": "changed"})
        _, report = self.report()
        self.assertIn("frozen state binding", report["cells"][0]["issues"][0])
        with patch(
            "benchmarks.asr_batch_reports._validate_binding",
            side_effect=ValueError("model mismatch"),
        ):
            destination = evaluate_batch(self.plan_path, self.state_path, self.output)
        report = read_json(destination / "report.json")
        self.assertEqual(report["cells"][0]["issues"], ["model mismatch"])
        self.assertEqual(report["summary"]["complete"], 0)

    def test_state_must_bind_exact_plan_and_duplicate_jobs_rejected(self):
        self.plan["plan_id"] = "changed"
        write_json(self.plan_path, self.plan)
        with self.assertRaisesRegex(ValueError, "identity changed"):
            self.evaluate()
        self.plan["plan_id"] = "frozen-plan"
        self.plan["jobs"].append(copy.deepcopy(self.job))
        self.save_batch()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.evaluate()

    def test_duplicate_sample_condition_is_not_counted_twice(self):
        self.plan["jobs"].append({**self.job, "job_id": "different-id-same-cell"})
        self.save_batch()
        with self.assertRaisesRegex(ValueError, "double-count"):
            self.evaluate()

    def test_holdout_even_mislabeled_does_not_open_reference(self):
        self.plan["jobs"][0]["title"] = "Black Mirror S01E01"
        self.save_batch()
        self.reference.unlink()
        with (
            patch("benchmarks.asr_batch_reports._reference_binding") as reference_reader,
            self.assertRaisesRegex(ValueError, "[Hh]oldout"),
        ):
            self.evaluate()
        reference_reader.assert_not_called()

    def test_output_inside_original_reference_or_candidate_directory_is_rejected(self):
        self.output = self.reference.parent / "new-reports"
        with self.assertRaisesRegex(ValueError, "outside original"):
            self.evaluate()
        self.output = self.run / "new-reports"
        with self.assertRaisesRegex(ValueError, "outside original"):
            self.evaluate()

    def test_sample_manifest_revision_change_is_rejected(self):
        write_json(
            self.sample_manifest, {"schema_version": 1, "kind": "dataset_sample", "changed": True}
        )
        _, report = self.report()
        self.assertIn("sample manifest", report["cells"][0]["issues"][0])

    def cell(self, sample, condition, tier, reference, hypothesis, digest="reference"):
        return {
            "job_id": f"{sample}-{condition}",
            "sample_id": sample,
            "condition": condition,
            "reference_quality_tier": tier,
            "reference_sha256": digest,
            "status": "complete",
            "metrics": text_metrics(reference, hypothesis),
        }

    def test_corpus_weights_reference_units_and_never_pools_quality_tiers(self):
        cells = [
            self.cell("one", "parakeet-control", "verified_verbatim", "one", "wrong"),
            self.cell(
                "two",
                "parakeet-control",
                "verified_verbatim",
                "one two three four",
                "one two three four",
            ),
            self.cell("three", "parakeet-control", "unverified_embedded", "one", "one extra"),
            {"status": "failed"},
        ]
        groups = aggregate_cells(cells)
        self.assertEqual(len(groups), 2)
        verified = next(
            group for group in groups if group["reference_quality_tier"] == "verified_verbatim"
        )
        self.assertEqual(verified["metrics"]["wer"]["normalized"]["rate"], 0.2)
        self.assertEqual(verified["metrics"]["wer"]["normalized"]["reference_units"], 5)
        self.assertEqual(verified["metrics"]["wer"]["normalized"]["substitutions"], 1)
        self.assertEqual(verified["sample_ids"], ["one", "two"])

    def test_regressions_require_same_sample_reference_and_tier(self):
        cells = [
            self.cell("one", "parakeet-control", "verified_verbatim", "one two", "one two"),
            self.cell("one", "parakeet-fixed-midpoint", "verified_verbatim", "one two", "one"),
            self.cell(
                "one", "qwen-asr-control", "verified_verbatim", "one two", "one", "new-reference"
            ),
            self.cell("one", "whisper-v1", "unverified_embedded", "one two", "one"),
        ]
        _control_regressions(cells)
        self.assertEqual(
            cells[1]["versus_parakeet_control"]["rate_delta"]["wer"]["normalized"], 0.5
        )
        self.assertIsNone(cells[2]["versus_parakeet_control"]["rate_delta"])
        self.assertIsNone(cells[3]["versus_parakeet_control"]["rate_delta"])

    def test_replay_measurements_are_historical_and_replay_separate(self):
        manifest = {
            **self.manifest,
            "historical_inference": {
                "source_run_id": "original-inference",
                "timings_seconds": {"model_load": 30},
                "resources": {"peak_process_gpu_memory_mib": 3100},
            },
        }
        measured = _inference_measurements(manifest)
        self.assertEqual(measured["measurement_source"], "historical_inference")
        self.assertEqual(measured["timings_seconds"]["model_load"], 30)
        self.assertEqual(measured["replay"]["timings_seconds"]["model_load"], 20)
        self.assertEqual(measured["resources"]["peak_process_gpu_memory_mib"], 3100)

    def test_native_timing_types_and_boundary_errors_are_not_invented(self):
        self.assertEqual(
            _timing_availability(self.candidate, {"backend": "whisper"})["classification"],
            "v1_reading_duration_adjusted_segments",
        )
        self.assertEqual(
            _timing_availability({"segments": []}, {"backend": "qwen-asr"})["classification"],
            "untimed_text",
        )
        candidate = {
            "raw": {
                "chunks": [
                    {"index": 0, "offset_seconds": 0, "duration_seconds": 30, "sha256": "chunk0"},
                    {"index": 1, "offset_seconds": 25, "duration_seconds": 30, "sha256": "chunk1"},
                ]
            },
            "native_evidence": {
                "word_timestamps": [],
                "overlap_reconciliation": {
                    "strategy": "midpoint-ownership",
                    "rejected_record_count": 5,
                    "disagreements": [{"text": "disputed"}],
                },
            },
        }
        self.assertEqual(
            _timing_availability(candidate, {})["classification"], "native_word_timestamps"
        )
        boundary = _boundary_diagnostics(candidate)
        self.assertEqual(boundary["seam_seconds"], [27.5])
        self.assertEqual(boundary["rejected_native_records"], 5)
        self.assertEqual(boundary["temporal_conflict_count"], 1)
        self.assertIsNone(boundary["error_metrics"])
        self.assertIn("independently verified", boundary["error_metrics_unavailable_reason"])

    def test_import_does_not_load_inference_libraries(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import benchmarks.asr_batch_reports; "
                    "assert not ({'torch','transformers','nemo','qwen_asr','numpy'} & set(sys.modules))"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
