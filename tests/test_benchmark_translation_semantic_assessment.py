import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.artifacts import file_identity, read_json, write_json
from benchmarks.translation_semantic_assessment import validate_semantic_assessment


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TranslationSemanticAssessmentTests(unittest.TestCase):
    """Synthetic English/candidate metadata only; no dataset or reference reads."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "assessment" / "report.json"
        self.transcript_path = self.root / "inputs" / "transcript.json"
        self.units_path = self.root / "inputs" / "units.json"
        self.plan_path = self.root / "preparation" / "report.json"
        write_json(self.plan_path, {"schema_version": 1, "kind": "translation_benchmark_preparation"})
        self.transcript = {
            "schema_version": 1, "kind": "transcript", "language": "en",
            "input_provenance": "manually_corrected", "sample_id": "synthetic-01",
            "source_identity": {"sha256": "a" * 64},
            "source_quality_tier": "human_reviewed_subtitle",
            "text": "No, no. Stay here.", "canonical_text": "No, no. Stay here.",
            "segments": [{"start": 1, "end": 2, "text": "No, no."},
                         {"start": 3, "end": 4, "text": "Stay here."}],
        }
        write_json(self.transcript_path, self.transcript)
        self.units = [
            {"unit_id": "u1", "text": "No, no. ", "owned_char_span": [0, 8],
             "source_ids": ["r1"], "start": 1, "end": 2, "source_spans": [],
             "timing": {"kind": "source_bounds_only"}},
            {"unit_id": "u2", "text": "Stay here.", "owned_char_span": [8, 18],
             "source_ids": ["r2"], "start": 3, "end": 4, "source_spans": [],
             "timing": {"kind": "source_bounds_only"}},
        ]
        # Character spans retain the exact source, including its intentional repetition.
        self.units[1]["owned_char_span"][1] = len(self.transcript["text"])
        write_json(self.units_path, {
            "schema_version": 1, "kind": "frozen_translation_units", "language": "en",
            "strategy": "sentences", "transcript_sha256": file_identity(self.transcript_path)["sha256"],
            "source_sha256": "a" * 64, "reconstruction_version": "synthetic-v1",
            "configuration": {"max_chars": 1200, "max_seconds": 45.0, "gap_seconds": 1.5, "context_units": 1},
            "canonical_text": self.transcript["text"], "units": self.units,
        })
        self.report = {
            "schema_version": 1, "kind": "source_based_translation_semantic_assessment",
            "status": "complete", "methodology": {
                "methodology_id": "current-agent-source-only-text-review-v1",
                "assessor": "Synthetic AI text-based qualitative assessment",
                "independence_scope": "This is not an independent human review.",
                "reference_blinding": "No Bulgarian reference was read.",
                "assessment_inputs": "No new translation or ASR model execution.",
                "quality_tier_promotion": False, "audio_listened_to": False,
                "automatic_winner_selection": False, "model_ranking": False,
                "numeric_semantic_score": None,
                "rubric": ["fidelity", "omission_and_addition", "negation_temporal_and_participant_relationships",
                           "entities_and_terminology", "register_grammar_and_naturalness", "uncertainty"],
            },
            "source": {"sample_id": "synthetic-01", "transcript": file_identity(self.transcript_path),
                       "units": file_identity(self.units_path), "unit_count": 2,
                       "original_reviewed_english_source_identity": {"sha256": "a" * 64},
                       "source_quality_tier": "human_reviewed_subtitle"},
            "input_identities": [file_identity(self.plan_path), file_identity(self.transcript_path), file_identity(self.units_path)],
            "candidates": [], "assessments": [],
            "coverage": {"candidate_conditions": 2, "frozen_source_units": 2, "assessed_candidate_units": 4,
                         "missing_units": [], "duplicate_assessment_ids": []},
            "source_based_findings": ["Faithful alternatives do not require reference imitation."],
            "limitations": ["Synthetic fallible AI assessment, with no scalar score or human approval."],
        }
        self.rows = []
        for backend in ("first", "second"):
            run_id = f"run-{backend}"
            run = self.root / "outputs" / run_id
            configuration = {"backend": backend, "strategy": "sentences", "route": "direct",
                             "frozen_units_sha256": file_identity(self.units_path)["sha256"],
                             "max_chars": 1200, "block_seconds": 45.0, "gap_seconds": 1.5, "context_units": 1}
            model = {"backend": backend, "precision": "synthetic"}
            write_json(run / "request.json", {"schema_version": 1, "experiment": configuration})
            write_json(run / "manifest.json", {"schema_version": 1, "status": "complete", "run_id": run_id,
                                               "configuration": configuration, "models": {backend: model}})
            write_json(run / "source-transcript.json", self.transcript)
            write_json(run / "units.json", read_json(self.units_path))
            outputs = []
            for index, unit in enumerate(self.units):
                text = ["Не, не.", "Остани тук."][index]
                output = {"unit_id": unit["unit_id"], "source_ids": unit["source_ids"],
                          "start": unit["start"], "end": unit["end"], "source_text": unit["text"],
                          "text": text, "raw_output": text + " ",
                          "source_ownership": {key: unit[key] for key in ("owned_char_span", "source_spans", "timing")}}
                outputs.append(output)
                self.report["assessments"].append({
                    "assessment_id": f"{backend}--{unit['unit_id']}", "sample_id": "synthetic-01",
                    "backend": backend, "job_id": f"synthetic-01--{backend}", "run_id": run_id,
                    "unit_id": unit["unit_id"], "candidate_json_pointer": f"/units/{index}",
                    "source_json_pointer": f"/units/{index}", "owned_char_span": unit["owned_char_span"],
                    "source_ids": unit["source_ids"], "source_seek_seconds": {
                        "start": unit["start"], "end": unit["end"],
                        "kind": "subtitle_source_bounds_not_verified_acoustic_alignment"},
                    "english_source_text": unit["text"], "english_source_text_utf8_sha256": text_hash(unit["text"]),
                    "bulgarian_candidate_text": text, "bulgarian_raw_output": text + " ",
                    "candidate_text_utf8_sha256": text_hash(text), "raw_output_utf8_sha256": text_hash(text + " "),
                    "dimensions": {key: "Synthetic qualitative observation." for key in self.report["methodology"]["rubric"]},
                    "issue_categories": [], "numeric_semantic_score": None,
                    "corrected_translation": None, "reference_comparison_performed": False,
                })
            write_json(run / "translation.bg.json", {
                "schema_version": 1, "language": "bg", "source_language": "en",
                "source_transcript_sha256": file_identity(self.transcript_path)["sha256"], "units": outputs,
            })
            files = {name: file_identity(run / name) for name in (
                "request.json", "manifest.json", "translation.bg.json", "source-transcript.json", "units.json")}
            self.report["input_identities"].extend(files.values())
            self.report["candidates"].append({
                "backend": backend, "job_id": f"synthetic-01--{backend}", "run_id": run_id,
                "run_directory": str(run), "files": files, "configuration": configuration,
                "configuration_canonical_json_sha256": text_hash(json.dumps(
                    configuration, sort_keys=True, separators=(",", ":"), ensure_ascii=False)),
                "model_identity_from_manifest": model,
            })
            self.rows.append({"job_id": f"synthetic-01--{backend}", "run_id": run_id,
                              "sample_id": "synthetic-01", "candidate": files["translation.bg.json"],
                              "transcript": file_identity(self.transcript_path), "frozen_units": file_identity(self.units_path),
                              "prepared_plan": file_identity(self.plan_path),
                              "configuration": configuration, "unit_count": 2})
        self.freeze()

    def freeze(self):
        write_json(self.path, self.report)
        markdown = self.path.parent / "report.md"
        markdown.write_text("Synthetic source-only review.\n", encoding="utf-8")
        self.manifest = {
            "schema_version": 1, "kind": "immutable_semantic_assessment_manifest",
            "artifact_files": {"report.json": file_identity(self.path), "report.md": file_identity(markdown)},
            "input_files": copy.deepcopy(self.report["input_identities"]),
            "input_hashes_rechecked_unchanged": True, "bulgarian_reference_accessed": False,
            "inference_executed": False,
        }
        write_json(self.path.parent / "manifest.json", self.manifest)

    def check(self):
        return validate_semantic_assessment(self.path, self.rows)

    def test_complete_source_only_binding_preserves_raw_evidence(self):
        with patch("benchmarks.translation_semantic_assessment.file_identity", wraps=file_identity) as identity:
            result = self.check()
        self.assertEqual(result["assessed_unit_count"], 4)
        self.assertNotIn("semantic_score", result)
        self.assertIsNone(result["methodology"]["numeric_semantic_score"])
        self.assertTrue(all("reference" not in str(call.args[0]) for call in identity.call_args_list))

    def test_report_and_markdown_hashes_are_checked(self):
        for name in ("report.json", "report.md"):
            with self.subTest(name=name):
                self.freeze()
                target = self.path.parent / name
                target.write_text(target.read_text() + " ", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    self.check()

    def test_changed_input_bytes_are_rejected(self):
        self.transcript_path.write_text(self.transcript_path.read_text() + " ", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Semantic input identity"):
            self.check()

    def test_exact_candidate_source_and_unit_hashes_are_required(self):
        for key in ("candidate", "transcript", "frozen_units"):
            with self.subTest(key=key):
                rows = copy.deepcopy(self.rows)
                rows[0][key]["sha256"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "evaluated candidate/source/plan identity"):
                    validate_semantic_assessment(self.path, rows)

    def test_missing_extra_and_duplicate_candidates_are_rejected(self):
        original = copy.deepcopy(self.report)
        for candidates in (original["candidates"][:1], original["candidates"] + [original["candidates"][0]]):
            self.report = copy.deepcopy(original)
            self.report["candidates"] = candidates
            self.freeze()
            with self.assertRaisesRegex(ValueError, "candidate job/run set"):
                self.check()
        with self.assertRaisesRegex(ValueError, "candidate job/run set"):
            validate_semantic_assessment(self.path, self.rows + [self.rows[0]])

    def test_configuration_and_original_source_identity_are_checked(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["configuration"]["route"] = "pivot"
        with self.assertRaisesRegex(ValueError, "configuration identity"):
            validate_semantic_assessment(self.path, rows)
        self.report["source"]["original_reviewed_english_source_identity"]["sha256"] = "0" * 64
        self.freeze()
        with self.assertRaisesRegex(ValueError, "original English source"):
            self.check()

    def test_unit_text_raw_hash_pointer_ownership_and_timing_are_checked(self):
        original = copy.deepcopy(self.report)
        mutations = {
            "unit_id": "other", "candidate_json_pointer": "/units/1", "source_json_pointer": "/units/1",
            "owned_char_span": [1, 8], "source_ids": ["other"], "english_source_text": "No.",
            "bulgarian_candidate_text": "Не.", "bulgarian_raw_output": "Не, не.",
            "english_source_text_utf8_sha256": "0" * 64, "candidate_text_utf8_sha256": "0" * 64,
            "raw_output_utf8_sha256": "0" * 64, "source_seek_seconds": {"start": 0, "end": 2},
        }
        for key, value in mutations.items():
            with self.subTest(key=key):
                self.report = copy.deepcopy(original)
                self.report["assessments"][0][key] = value
                self.freeze()
                with self.assertRaises(ValueError):
                    self.check()

    def test_missing_and_duplicate_assessments_are_rejected(self):
        original = copy.deepcopy(self.report)
        for values in (original["assessments"][:-1], original["assessments"] + [original["assessments"][0]]):
            self.report = copy.deepcopy(original)
            self.report["assessments"] = values
            self.freeze()
            with self.assertRaises(ValueError):
                self.check()

    def test_provenance_promotion_audio_ranking_and_inference_are_rejected(self):
        original = copy.deepcopy(self.report)
        for key in ("quality_tier_promotion", "audio_listened_to", "automatic_winner_selection", "model_ranking", "human_reviewed", "inference_executed"):
            with self.subTest(key=key):
                self.report = copy.deepcopy(original)
                self.report["methodology"][key] = True
                self.freeze()
                with self.assertRaises(ValueError):
                    self.check()
        self.report = copy.deepcopy(original)
        self.freeze()
        self.manifest["bulgarian_reference_accessed"] = True
        write_json(self.path.parent / "manifest.json", self.manifest)
        with self.assertRaisesRegex(ValueError, "bulgarian_reference_accessed"):
            self.check()

    def test_scalar_scores_corrections_and_reference_comparison_are_rejected(self):
        original = copy.deepcopy(self.report)
        for key, value in (("numeric_semantic_score", 1), ("corrected_translation", "Correction"), ("reference_comparison_performed", True)):
            self.report = copy.deepcopy(original)
            self.report["assessments"][0][key] = value
            self.freeze()
            with self.assertRaisesRegex(ValueError, "qualitative, source-only"):
                self.check()

    def test_duplicate_input_paths_and_incomplete_coverage_are_rejected(self):
        original = copy.deepcopy(self.report)
        self.report["input_identities"].append(self.report["input_identities"][0])
        self.freeze()
        with self.assertRaisesRegex(ValueError, "input identity set"):
            self.check()
        self.report = original
        self.report["coverage"]["assessed_candidate_units"] = 3
        self.freeze()
        with self.assertRaisesRegex(ValueError, "declared coverage"):
            self.check()

    def test_unrelated_declared_reference_is_rejected_before_it_is_opened(self):
        forbidden = self.root / "unrelated.bg.reference.json"
        write_json(forbidden, {"schema_version": 1, "kind": "reference", "text": "Never read me."})
        self.report["input_identities"].append(file_identity(forbidden))
        self.freeze()

        def guarded_identity(path):
            self.assertNotEqual(Path(path).resolve(), forbidden.resolve())
            return file_identity(path)

        with patch("benchmarks.translation_semantic_assessment.file_identity", side_effect=guarded_identity):
            with self.assertRaisesRegex(ValueError, "input paths must contain only"):
                self.check()


if __name__ == "__main__":
    unittest.main()
