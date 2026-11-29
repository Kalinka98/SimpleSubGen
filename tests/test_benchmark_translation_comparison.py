import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.artifacts import file_identity, read_json, sha256_file, write_json, write_text
from benchmarks.translation_comparison import compare_translation_matrices


class TranslationMatrixComparisonTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prepared = {}
        self.native = {}
        self.reports = []
        self.scenes = []
        self.references = []
        self.model = {"backend": "nllb", "files": {"weights": {"sha256": "pin"}},
                      "observed_settings": {"model_dtype": "float16"}}
        for index in range(5):
            sample = f"scene-{index}"
            english = self.root / "sources" / sample / "en.json"
            transcript = self.root / "sources" / sample / "transcript.json"
            write_json(english, {"schema_version": 1, "kind": "reference", "text": "No. Go."})
            write_json(transcript, {"schema_version": 1, "kind": "transcript", "text": "No. Go."})
            identities = {}
            for key in ("original_reference", "reference"):
                path = self.root / "references" / sample / (key + ".json")
                write_json(path, {"schema_version": 1, "kind": "reference", "text": "Синтетично."})
                identities[key] = file_identity(path)
            self.references.append({"sample_id": sample, "english_source": file_identity(english), **identities})
            self.scenes.append({"sample_id": sample, "split": "development", "audio_sha256": f"audio-{index}",
                                "english_source": file_identity(english), "transcript": file_identity(transcript)})
        self.cohort = self.root / "cohort" / "report.json"
        write_json(self.cohort, {"schema_version": 1, "references": self.references})
        for matrix, count in (("parent", 6), ("child", 4)):
            plan_path = self.root / matrix / "plan" / "report.json"
            plan = {"schema_version": 1, "kind": "translation_benchmark_preparation", "scenes": self.scenes,
                    "jobs": [], "models": {"nllb": self.model}}
            if matrix == "child":
                plan["parent_preparation"] = file_identity(self.root / "parent" / "plan" / "report.json")
            candidates, states = [], {}
            for condition_index in range(count):
                condition = f"{matrix}-{condition_index}"
                for scene in self.scenes:
                    sample = scene["sample_id"]
                    identifier = sample + "--" + condition
                    run = self.root / matrix / "runs" / identifier
                    unit_path = run / "units.json"
                    frozen = {"schema_version": 1, "units": [{"unit_id": "u1", "text": "No. Go.",
                        "source_ids": ["c1"], "start": 0.0, "end": 1.0, "owned_char_span": [0, 7]}]}
                    write_json(unit_path, frozen)
                    document = {"schema_version": 1, "kind": "translation", "source_language": "en", "language": "bg",
                        "units": [{"unit_id": "u1", "source_text": "No. Go.", "text": "Не. Върви.",
                                   "raw_output": "Не. Върви.", "source_ids": ["c1"], "start": 0.0, "end": 1.0,
                                   "source_ownership": {"owned_char_span": [0, 7]},
                                   "generation": {"input_tokens": 5, "output_tokens": 6, "ended_with_eos": True,
                                                  "output_token_limit_reached": False, "sequence_limit_reached": None},
                                   "screening": {"requires_review": False, "signals": []}}]}
                    candidate_path = run / "translation.bg.json"
                    write_json(candidate_path, document)
                    job = {"job_id": identifier, "condition": condition, "sample_id": sample, "backend": "nllb",
                           "strategy": "bounded" if matrix == "child" else "sentences"}
                    plan["jobs"].append(job)
                    lineage = {"reviewed_english_source": scene["english_source"],
                               "input_identity": {"audio_sha256": scene["audio_sha256"], "media_sha256": "media"},
                               "reference_quality_tier": "verified_verbatim"}
                    prepared = {**job, "run_id": identifier, "unit_count": 1, "configuration": {"backend": "nllb"},
                                "model": self.model, "candidate": file_identity(candidate_path),
                                "transcript": scene["transcript"], "frozen_units": file_identity(unit_path), "english_lineage": lineage}
                    self.prepared[identifier] = prepared
                    binding = {"run_path": str(run), "run_id": identifier}
                    states[identifier] = {"status": "complete", "binding": binding}
                    self.native[identifier] = {"assessment": {"actual_precision": {"matches_prepared_precision": True},
                            "execution_successful": True, "owned_unit_count": 1, "one_nonempty_output_per_owned_unit": True,
                            "raw_outputs_preserved": True, "structurally_valid": True},
                        "timings_seconds": {"translation_bg": 2.0, "wall_total": 12.0, "model_load": 3.0, "fingerprinting": 6.0},
                        "resources": {"peak_process_tree_rss_bytes": 100, "peak_process_gpu_memory_mib": 12,
                                      "peak_device_used_memory_mib": 15, "peak_scratch_bytes": 20, "peak_run_storage_bytes": 50},
                        "execution": {"offline_requested": True}, "runtime": {"python": "synthetic"}}
                    refs = next(reference for reference in self.references if reference["sample_id"] == sample)
                    pairs = []
                    for cohort_name, key in (("original_embedded", "original_reference"), ("ai_assisted_text_review", "reference")):
                        pairs.append({"cohort": cohort_name, "reference": refs[key], "evaluation": {
                            "issues": [], "candidate_sha256": prepared["candidate"]["sha256"],
                            "source_sha256": prepared["transcript"]["sha256"], "reference_sha256": refs[key]["sha256"],
                            "metrics": {"chrf_plus_plus": 20 + condition_index, "bleu": 2 + condition_index},
                            "reference_quality": {"tier": "unverified_embedded", "approximate": True}}})
                    candidates.append({**{key: value for key, value in prepared.items() if key != "english_lineage"},
                                       "paired_evaluations": pairs})
            write_json(plan_path, plan)
            state_path = self.root / matrix / "execution" / "state.json"
            write_json(state_path, {"schema_version": 1, "kind": "translation_execution_state",
                                    "plan": file_identity(plan_path), "jobs": states})
            corpus = [{"condition": f"{matrix}-{index}", "cohort": cohort_name,
                       "reference_quality_tier": "unverified_embedded", "metrics": {
                           "chrf_plus_plus": 85 + index, "bleu": 80 + index, "scene_count": 5,
                           "signature": {"bleu": "native-corpus-synthetic"}}}
                      for index in range(count) for cohort_name in ("original_embedded", "ai_assisted_text_review")]
            report = {"schema_version": 1, "kind": "translation_cohort_evaluation", "status": "complete",
                      "plan": file_identity(plan_path), "execution_state": file_identity(state_path),
                      "reference_cohort": file_identity(self.cohort), "candidates": candidates,
                      "evaluated_candidate_count": len(candidates), "evaluated_reference_pairs": 2 * len(candidates),
                      "unexecuted_job_count": 0, "corpus_metrics": corpus}
            for row in report["candidates"]:
                row["prepared_plan"] = report["plan"]
            if matrix == "child":
                report["child_reference_binding"] = {"status": "complete", "references_copied": False,
                    "parent_preparation": plan["parent_preparation"], "child_preparation": report["plan"],
                    "reference_cohort": file_identity(self.cohort)}
            report_path = self.root / matrix / "evaluation" / "report.json"
            self._save_report(report_path, report)
            self.reports.append(report_path)

    def _save_report(self, path, report):
        write_json(path, report)
        write_text(path.parent / "report.md", "Synthetic immutable report.\n")
        write_json(path.parent / "manifest.json", {"schema_version": 1, "kind": "translation_cohort_evaluation_manifest",
            "files": {name: sha256_file(path.parent / name) for name in ("report.json", "report.md")}})

    def compare(self, output=None):
        def prepared(plan_path, job_id, run):
            return copy.deepcopy(self.prepared[job_id])

        def native(plan, job, run, units):
            return copy.deepcopy(self.native[job["job_id"]])

        with (patch("benchmarks.translation_comparison._plan", side_effect=lambda path: (read_json(path), file_identity(path))),
              patch("benchmarks.translation_comparison._validate_saved_binding") as saved,
              patch("benchmarks.translation_comparison.bind_prepared_translation", side_effect=prepared),
              patch("benchmarks.translation_comparison.bind_run", side_effect=native),
              patch("subprocess.Popen", side_effect=AssertionError("No inference permitted"))):
            destination = compare_translation_matrices(*self.reports, output or self.root / "output")
        return destination, saved

    def test_complete_comparison_uses_native_corpus_scores_and_preserves_all_inputs(self):
        original = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        destination, saved = self.compare()
        report = read_json(destination / "report.json")
        self.assertEqual((report["candidate_count"], report["paired_evaluation_count"], report["condition_count"]), (50, 100, 10))
        self.assertEqual(saved.call_count, 50)
        condition = next(row for row in report["conditions"] if row["condition"] == "parent-0")
        self.assertEqual(condition["paired_corpus_metrics"][0]["metrics"]["bleu"], 80)
        self.assertEqual(condition["translation_seconds"], 10)
        self.assertEqual(condition["recorded_wall_seconds_sum"], 60)
        self.assertEqual(condition["source_characters_per_translation_second"], 3.5)
        self.assertEqual(condition["native_tokens"]["input_tokens"], 25)
        self.assertEqual(condition["resource_maxima"]["peak_process_gpu_memory_mib"], 12)
        self.assertFalse(report["inference_performed"])
        self.assertIsNone(report["semantic_assessment"])
        self.assertTrue(report["candidates"][0]["expanded_screening"]["frozen_source_units_validated"])
        self.assertEqual(original, {path: path.read_bytes() for path in original})
        self.assertNotEqual(destination, self.compare()[0])

    def test_missing_native_metrics_are_explicitly_unavailable_not_estimated(self):
        self.native["scene-0--parent-0"]["timings_seconds"].pop("translation_bg")
        self.native["scene-1--parent-0"]["timings_seconds"].pop("wall_total")
        self.native["scene-0--parent-0"]["resources"]["peak_process_gpu_memory_mib"] = None
        report = read_json(self.compare()[0] / "report.json")
        row = next(row for row in report["conditions"] if row["condition"] == "parent-0")
        self.assertIsNone(row["translation_seconds"])
        self.assertIsNone(row["recorded_wall_seconds_sum"])
        self.assertIsNone(row["source_characters_per_translation_second"])
        self.assertIsNotNone(row["translation_seconds_unavailable_reason"])
        self.assertIsNone(row["resource_maxima"]["peak_process_gpu_memory_mib"])

    def test_changed_report_manifest_and_candidate_are_rejected(self):
        for target in (self.reports[0], Path(self.prepared["scene-0--parent-0"]["candidate"]["path"])):
            before = target.read_bytes()
            target.write_bytes(before + b" ")
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "immutable|identity|mismatch"):
                self.compare()
            target.write_bytes(before)

    def test_reference_source_and_parent_binding_mismatches_rejected(self):
        for change in ("source", "reference", "parent", "child-binding"):
            report = read_json(self.reports[1])
            original = copy.deepcopy(report)
            if change == "source":
                report["candidates"][0]["transcript"]["sha256"] = "wrong"
            elif change == "reference":
                report["candidates"][0]["paired_evaluations"][0]["reference"] = self.references[1]["original_reference"]
            elif change == "parent":
                report["reference_cohort"]["sha256"] = "wrong"
            else:
                report["child_reference_binding"]["references_copied"] = True
            self._save_report(self.reports[1], report)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "identity|source|reference|compatibility"):
                self.compare()
            self._save_report(self.reports[1], original)

    def test_missing_scene_duplicate_job_and_corpus_coverage_rejected(self):
        for change in ("missing", "duplicate", "corpus"):
            report = read_json(self.reports[0])
            original = copy.deepcopy(report)
            if change == "missing":
                report["candidates"].pop()
            elif change == "duplicate":
                report["candidates"][-1] = copy.deepcopy(report["candidates"][0])
            else:
                report["corpus_metrics"][0]["metrics"]["scene_count"] = 4
            self._save_report(self.reports[0], report)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "every completed|every identical scene"):
                self.compare()
            self._save_report(self.reports[0], original)

    def test_audio_media_lineage_and_actual_model_configuration_mismatch_rejected(self):
        for change in ("lineage", "configuration", "model"):
            identifier = "scene-0--child-0"
            before = copy.deepcopy(self.prepared[identifier])
            if change == "lineage":
                self.prepared[identifier]["english_lineage"]["input_identity"]["media_sha256"] = "changed"
            else:
                self.prepared[identifier][change]["backend"] = "changed"
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "lineage|configuration|model"):
                self.compare()
            self.prepared[identifier] = before

    def test_output_cannot_be_inside_historical_inputs(self):
        with self.assertRaisesRegex(ValueError, "outside immutable"):
            self.compare(self.reports[0].parent)


if __name__ == "__main__":
    unittest.main()
