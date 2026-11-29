import copy
import tempfile
import unittest
from pathlib import Path

from benchmarks.artifacts import read_json, sha256_file, write_json
from benchmarks.asr_batch import _digest
from benchmarks.reviewed_references import derive_corrections, register_references


class ReviewedReferenceRegistrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manual = self.root / "manual"
        self.manual.mkdir()
        self.sample = self.root / "sample"
        self.sample.mkdir()
        self.parent = self.sample / "english.json"
        self.audio_sha = "frozen-audio-sha"
        self.text = " No, no! I didn't say O'Neill.\nAgain, again. "
        self.kept = {"start": 3.1, "end": 5.5, "text": self.text}
        self.blank = {"start": 0.0, "end": 1.0, "text": " \n\t"}
        write_json(
            self.parent,
            {
                "schema_version": 1,
                "kind": "reference",
                "language": "en",
                "quality_tier": "unverified_embedded",
                "clip_duration_seconds": 10,
                "input_identity": {"audio_sha256": self.audio_sha},
                "segments": [self.blank, self.kept],
                "cues": [{**self.blank, "cue_id": "c0"}, {**self.kept, "cue_id": "c1"}],
            },
        )
        self.correction = self.manual / "scene.corrections.v1.json"
        write_json(
            self.correction,
            {
                "schema_version": 1,
                "kind": "reference_corrections",
                "parent_reference_sha256": sha256_file(self.parent),
                "segments": [self.blank, self.kept],
                "cue_edits": [
                    {**self.blank, "source_cue_id": "c0", "review_id": "original-0"},
                    {**self.kept, "source_cue_id": "c1", "review_id": "original-1"},
                ],
                "unintelligible_intervals": [],
            },
        )
        bg = self.sample / "bulgarian.json"
        write_json(
            bg,
            {
                "schema_version": 1,
                "kind": "reference",
                "language": "bg",
                "quality_tier": "unverified_embedded",
                "segments": [],
            },
        )
        manifest = self.sample / "manifest.json"
        write_json(
            manifest,
            {
                "schema_version": 1,
                "kind": "dataset_sample",
                "sample_id": "scene",
                "split": "development",
                "artifacts": {"reference_bg": {"path": bg.name, "sha256": sha256_file(bg)}},
            },
        )
        self.selection = self.root / "selection.json"
        write_json(
            self.selection,
            {
                "schema_version": 1,
                "kind": "asr_selection",
                "selection_id": "frozen",
                "samples": [
                    {
                        "sample_id": "scene",
                        "split": "development",
                        "title": "A development title",
                        "reference_path": str(self.parent),
                        "reference_sha256": sha256_file(self.parent),
                        "reference_quality_tier": "unverified_embedded",
                        "audio_sha256": self.audio_sha,
                        "sample_directory": str(self.sample),
                        "sample_manifest": str(manifest),
                        "sample_manifest_sha256": sha256_file(manifest),
                    },
                    {
                        "sample_id": "reserved",
                        "split": "holdout",
                        "reservation_only": True,
                        "reference_path": "/must/not/open/holdout-reference.json",
                    },
                ],
            },
        )
        self.plan = self.root / "plan.json"
        self.write_plan()

    def tearDown(self):
        self.temp.cleanup()

    def write_plan(self):
        plan = {
            "schema_version": 1,
            "kind": "asr_batch_plan",
            "selection": {"path": str(self.selection), "sha256": sha256_file(self.selection)},
            "jobs": [
                {"sample_id": "scene", "split": "development", "title": "A development title"}
            ],
        }
        plan["plan_id"] = _digest(plan)
        write_json(self.plan, plan)

    def register(self):
        return register_references(self.plan, self.selection, self.manual, self.root / "new")

    def test_registration_keeps_original_bytes_and_nonempty_values_exactly(self):
        originals = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        path = self.register()
        report = read_json(path)
        self.assertEqual(report["status"], "complete", report["issues"])
        self.assertEqual(report["summary"]["removed_whitespace_only_segment_records"], 1)
        row = report["references"][0]
        revised = read_json(row["reference"]["path"])
        self.assertEqual(revised["segments"], [self.kept])
        self.assertEqual(revised["quality_tier"], "human_reviewed_subtitle")
        self.assertEqual(revised["reviews"][-1]["reviewer"], "Operator (Phase2.1 supplied exports)")
        self.assertTrue(revised["reviews"][-1]["audio_checked"])
        self.assertEqual(row["cleanup"]["removed_segments"][0]["original_cue_id"], "c0")
        self.assertEqual(row["cleanup"]["removed_segments"][0]["source_cue_id"], "c0")
        self.assertEqual(row["cleanup"]["removed_segments"][0]["text"], " \n\t")
        effect = row["cleanup"]["duplicate_view_effects"][0]
        self.assertEqual(effect["linked_removed_segment_indices"], [0])
        derived = read_json(row["derived_correction"]["path"])
        self.assertEqual(derived["segments"], [self.kept])
        self.assertEqual(derived["cue_edits"][0]["text"], self.text)
        self.assertEqual(derived["source_correction"]["sha256"], sha256_file(self.correction))
        for original, payload in originals.items():
            self.assertEqual(original.read_bytes(), payload)
        selection = read_json(report["selection"]["path"])
        self.assertEqual(selection["samples"][1], read_json(self.selection)["samples"][1])
        self.assertEqual(
            selection["samples"][0]["original_reference_sha256"], sha256_file(self.parent)
        )

    def test_registration_creates_new_output_on_repeat(self):
        first = self.register()
        payload = first.read_bytes()
        second = self.register()
        self.assertNotEqual(first, second)
        self.assertEqual(first.read_bytes(), payload)

    def test_exact_parent_sha_required_and_no_reference_written_on_invalid_timings(self):
        document = read_json(self.correction)
        document["parent_reference_sha256"] = "wrong"
        write_json(self.correction, document)
        report = read_json(self.register())
        self.assertEqual(report["status"], "blocked")
        self.assertIn("parent SHA", report["issues"][0]["message"])
        document["parent_reference_sha256"] = sha256_file(self.parent)
        document["segments"][1]["end"] = 11
        write_json(self.correction, document)
        path = self.register()
        report = read_json(path)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("no automatic repair", report["issues"][0]["message"])
        self.assertFalse((path.parent / "references").exists())
        self.assertFalse((path.parent / "selection.json").exists())

    def test_frozen_selection_identity_cannot_be_substituted(self):
        copy_path = self.root / "copy.json"
        copy_path.write_bytes(self.selection.read_bytes())
        with self.assertRaisesRegex(ValueError, "exact selection"):
            register_references(self.plan, copy_path, self.manual, self.root / "new")
        selection = read_json(self.selection)
        selection["created_at"] = "changed"
        write_json(self.selection, selection)
        with self.assertRaisesRegex(ValueError, "Frozen selection identity"):
            self.register()

    def test_unexpected_export_is_rejected_without_opening_holdout(self):
        (self.manual / "reserved.corrections.v1.json").write_bytes(b"must not be read")
        with self.assertRaisesRegex(ValueError, "exactly match"):
            self.register()

    def test_existing_verbatim_reference_keeps_disputed_wording_and_declaration(self):
        reference = read_json(self.parent)
        reference.update(quality_tier="verified_verbatim", disputed_wording=["preserved"])
        write_json(self.parent, reference)
        selection = read_json(self.selection)
        row = selection["samples"][0]
        row.update(
            reference_quality_tier="verified_verbatim", reference_sha256=sha256_file(self.parent)
        )
        write_json(self.selection, selection)
        self.write_plan()
        self.correction.unlink()
        before = self.parent.read_bytes()
        report = read_json(self.register())
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["references"][0]["reference"]["path"], str(self.parent))
        self.assertEqual(before, self.parent.read_bytes())
        self.assertEqual(report["summary"]["preserved_verified_verbatim"], 1)

    def test_translation_preparation_is_inventory_only_with_isolated_contract(self):
        report = read_json(self.register())
        preparation = read_json(report["translation_preparation"]["path"])
        self.assertEqual(
            preparation["status"], "prepared_inventory_only_no_inference_inputs_exported"
        )
        self.assertEqual(
            preparation["scenes"][0]["bulgarian_evaluation_reference"]["quality_tier"],
            "unverified_embedded",
        )
        self.assertTrue(preparation["scenes"][0]["english_source_eligible"])
        self.assertNotIn("segments", preparation["scenes"][0]["english_source"])
        self.assertIn("Bulgarian", preparation["inference_input_contract"]["forbidden"])

    def test_derivation_retains_order_extra_fields_and_reports_ambiguous_id_basis(self):
        reference = read_json(self.parent)
        correction = read_json(self.correction)
        correction["segments"][1]["custom"] = {"evidence": "unchanged"}
        correction["segments"].append(
            {"start": 1, "end": 2, "text": "earlier time remains later in list"}
        )
        original = copy.deepcopy(correction)
        derived, cleanup = derive_corrections(correction, reference)
        self.assertEqual(correction, original)
        self.assertEqual(derived["segments"], original["segments"][1:])
        self.assertEqual(len(cleanup), 1)
        self.assertEqual(derived["structural_cleanup"]["removed_segment_count"], 1)


if __name__ == "__main__":
    unittest.main()
