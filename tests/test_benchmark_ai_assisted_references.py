import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.ai_assisted_references import read_ai_assisted_cohort, register_ai_assisted
from benchmarks.artifacts import file_identity, read_json, sha256_file, write_json


class AIAssistedReferenceTests(unittest.TestCase):
    """Synthetic text only; these tests never open local references or audio."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.prepared = self.root / "prepared"
        self.manual = self.root / "manual"
        self.sample = self.root / "sample"
        self.history = self.root / "registered"
        self.out = self.root / "evaluation"
        self.audio_hash = "a" * 64
        self.media_hash = "b" * 64
        self.sample_id = "synthetic-development-01"
        self.english = self.history / "en.reviewed.json"
        self.bg = self.sample / "references" / "clip.bg.reference.json"
        self.parent_cues = [
            {"cue_id": "c001", "start": 0, "end": 1, "text": "Здравей.",
             "source_start_seconds": 50, "source_end_seconds": 51, "boundary_clipped": False},
            {"cue_id": "c002", "start": 1, "end": 2, "text": "Добре.",
             "source_start_seconds": 51, "source_end_seconds": 52, "boundary_clipped": False},
            {"cue_id": "c003", "start": 89.9, "end": 90, "text": "Надпис",
             "source_start_seconds": 139.9, "source_end_seconds": 141, "boundary_clipped": True},
        ]
        stream = {"index": 5, "language": "bg", "codec_name": "subrip"}
        self.parent = {
            "schema_version": 1, "kind": "reference", "language": "bg",
            "quality_tier": "unverified_embedded", "timeline": "clip_relative",
            "source_offset_seconds": 50, "clip_duration_seconds": 90,
            "input_identity": {"audio_sha256": self.audio_hash},
            "provenance": {"source_media_sha256": self.media_hash, "stream": stream},
            "cues": self.parent_cues,
            "segments": [{key: cue[key] for key in ("start", "end", "text")}
                         for cue in self.parent_cues],
            "reviews": [], "limitations": ["Boundary cue text was preserved."],
        }
        write_json(self.bg, self.parent)
        self.english_doc = {
            "schema_version": 1, "kind": "reference", "language": "en",
            "quality_tier": "human_reviewed_subtitle",
            "input_identity": {"audio_sha256": self.audio_hash},
            "parent_reference_sha256": "c" * 64,
            "segments": [{"start": 0, "end": 1, "text": "Hello."},
                         {"start": 1, "end": 2, "text": "Okay."}],
        }
        write_json(self.english, self.english_doc)
        sample_document = {
            "schema_version": 1, "kind": "dataset_sample", "status": "complete",
            "sample_id": self.sample_id, "split": "development",
            "media": {"sha256": self.media_hash}, "streams": {"audio": {"index": 2}, "bg": stream},
            "selection": {"start_seconds": 50, "duration_seconds": 90},
            "artifacts": {"audio": {"sha256": self.audio_hash, "source_offset_seconds": 50},
                          "reference_bg": {"path": "references/clip.bg.reference.json",
                                           "sha256": sha256_file(self.bg),
                                           "quality_tier": "unverified_embedded"}},
        }
        write_json(self.sample / "manifest.json", sample_document)
        self.selection = {
            "schema_version": 1, "kind": "asr_selection", "samples": [{
                "sample_id": self.sample_id, "split": "development",
                "audio_sha256": self.audio_hash, "media_identity": {"sha256": self.media_hash},
                "audio_stream": 2, "start_seconds": 50, "duration_seconds": 90,
                "sample_manifest": str(self.sample / "manifest.json"),
                "sample_manifest_sha256": sha256_file(self.sample / "manifest.json"),
                "reference_path": str(self.english), "reference_sha256": sha256_file(self.english),
                "reference_quality_tier": "human_reviewed_subtitle",
            }],
        }
        write_json(self.history / "selection.json", self.selection)
        write_json(self.history / "inventory.json", {
            "schema_version": 1, "kind": "translation_evaluation_preparation", "scenes": [{
                "sample_id": self.sample_id, "split": "development",
                "english_source_eligible": True, "scope_confirmation_required": False,
                "english_source": {**file_identity(self.english), "quality_tier": "human_reviewed_subtitle"},
                "bulgarian_evaluation_reference": {
                    **file_identity(self.bg), "quality_tier": "unverified_embedded", "stream": stream,
                },
            }],
        })
        write_json(self.history / "registration.json", {
            "schema_version": 1, "kind": "reviewed_reference_registration", "status": "complete",
            "selection": file_identity(self.history / "selection.json"),
            "translation_preparation": file_identity(self.history / "inventory.json"),
            "references": [{"sample_id": self.sample_id,
                            "reference": {**file_identity(self.english), "quality_tier": "human_reviewed_subtitle"},
                            "original_reference": {"sha256": "c" * 64}}],
        })
        self.transcript = self.prepared / "inference-inputs" / self.sample_id / "transcript.json"
        write_json(self.transcript, {
            "schema_version": 1, "kind": "transcript", "language": "en", "sample_id": self.sample_id,
            "source_identity": file_identity(self.english), "source_quality_tier": "human_reviewed_subtitle",
            "segments": self.english_doc["segments"], "text": "Hello. Okay.",
        })
        units = self.transcript.parent / "units.sentences.json"
        write_json(units, {"schema_version": 1, "kind": "synthetic_units"})
        self.plan_path = self.prepared / "report.json"
        self.plan = {
            "schema_version": 1, "kind": "translation_benchmark_preparation", "status": "prepared_no_inference",
            "inventory": file_identity(self.history / "inventory.json"),
            "selection": file_identity(self.history / "selection.json"),
            "registration": file_identity(self.history / "registration.json"),
            "scenes": [{"sample_id": self.sample_id, "split": "development",
                        "english_source": file_identity(self.english), "quality_tier": "human_reviewed_subtitle",
                        "audio_sha256": self.audio_hash, "transcript": file_identity(self.transcript),
                        "frozen_units": {"sentences": file_identity(units)}}],
        }
        write_json(self.plan_path, self.plan)
        self._sync_plan()
        self.correction_path = self.manual / f"{self.sample_id}.bg.corrections.v1.json"
        self.correction = {
            "schema_version": 1, "kind": "reference_corrections", "sample_id": self.sample_id, "language": "bg",
            "parent_reference_sha256": sha256_file(self.bg), "english_source_sha256": sha256_file(self.english),
            "audio_sha256": self.audio_hash, "unintelligible_intervals": [],
            "cue_edits": [
                {"source_cue_id": "c001", "review_id": "original-0", "start": 0, "end": 1, "text": "Здравейте."},
                {"source_cue_id": "c002", "review_id": "original-1", "start": 1, "end": 2, "text": "Добре."},
            ],
            "deleted_source_cue_ids": ["c003"],
            "review_method": "AI-assisted text-only review", "timing_policy": "Original survivor times",
            "review_notes": ["No listening or human review."],
            "change_journal": [
                {"source_cue_id": "c001", "original_index": 0, "start": 0, "end": 1,
                 "original_text": "Здравей.", "corrected_text": "Здравейте.", "operation": "replace",
                 "english_segment_indices": [0], "english_text": ["Hello."], "reason": "Synthetic edit"},
                {"source_cue_id": "c003", "original_index": 2, "start": 89.9, "end": 90,
                 "original_text": "Надпис", "corrected_text": None, "operation": "delete",
                 "english_segment_indices": [], "english_text": [], "reason": "Synthetic sign"},
            ],
        }
        self.counts = {"original_cues": 3, "corrected_cues": 2, "modified_cues": 1,
                       "deleted_cues": 1, "unchanged_cues": 1}
        self.manual.mkdir()
        (self.manual / "bulgarian-translation-review.md").write_text("Synthetic AI review\n")
        self._sync_review()

    def _sync_plan(self):
        write_json(self.prepared / "manifest.json", {
            "schema_version": 1, "kind": "translation_preparation_manifest",
            "files": {str(path.relative_to(self.prepared)): sha256_file(path)
                      for path in self.prepared.rglob("*.json") if path.name != "manifest.json"},
        })

    def _sync_review(self):
        self.correction["segments"] = [{key: cue[key] for key in ("start", "end", "text")}
                                       for cue in self.correction["cue_edits"]]
        write_json(self.correction_path, self.correction)
        write_json(self.manual / "review-manifest.json", {
            "schema_version": 1, "kind": "ai_assisted_bulgarian_reference_review",
            "summary": self.counts, "input_archive_sha256": "d" * 64,
            "report_sha256": sha256_file(self.manual / "bulgarian-translation-review.md"),
            "scenes": [{"sample_id": self.sample_id, **self.counts,
                        "corrections_sha256": sha256_file(self.correction_path),
                        **{key: self.correction[key] for key in (
                            "parent_reference_sha256", "english_source_sha256", "audio_sha256"
                        )}}],
        })

    def _rebind_parent_metadata(self):
        """Re-pin synthetic metadata to exercise semantic checks after valid hashes."""
        sample_path = self.sample / "manifest.json"
        sample = read_json(sample_path)
        sample["artifacts"]["reference_bg"]["sha256"] = sha256_file(self.bg)
        write_json(sample_path, sample)
        selected = read_json(self.history / "selection.json")
        selected["samples"][0]["sample_manifest_sha256"] = sha256_file(sample_path)
        write_json(self.history / "selection.json", selected)
        inventory = read_json(self.history / "inventory.json")
        inventory["scenes"][0]["bulgarian_evaluation_reference"].update(file_identity(self.bg))
        write_json(self.history / "inventory.json", inventory)
        registration = read_json(self.history / "registration.json")
        registration["selection"] = file_identity(self.history / "selection.json")
        registration["translation_preparation"] = file_identity(self.history / "inventory.json")
        write_json(self.history / "registration.json", registration)
        for key, filename in (("inventory", "inventory.json"), ("selection", "selection.json"),
                              ("registration", "registration.json")):
            self.plan[key] = file_identity(self.history / filename)
        write_json(self.plan_path, self.plan)
        self._sync_plan()
        self.correction["parent_reference_sha256"] = sha256_file(self.bg)
        self._sync_review()

    def register(self, output_root=None):
        return register_ai_assisted(self.plan_path, self.manual, output_root or self.out)

    def test_registration_preserves_inputs_and_quality_and_versions(self):
        before = {path: sha256_file(path) for path in self.root.rglob("*") if path.is_file()}
        first, second = self.register(), self.register()
        self.assertNotEqual(first, second)
        report = read_ai_assisted_cohort(first / "report.json")
        self.assertEqual(report["summary"], self.counts)
        entry = report["references"][0]
        reference = read_json(entry["reference"]["path"])
        self.assertEqual(reference["quality_tier"], "unverified_embedded")
        self.assertEqual(reference["reviews"], [])
        self.assertEqual(reference["parent_reference_sha256"], sha256_file(self.bg))
        self.assertEqual(reference["cues"][1], self.parent_cues[1])
        self.assertEqual(reference["cues"][0]["source_start_seconds"], 50)
        self.assertEqual(len(reference["deletion_journal"]), 1)
        for key in ("human_reviewed", "audio_verified", "verified_verbatim"):
            self.assertIs(reference["evaluation_provenance"][key], False)
        self.assertEqual(before, {path: sha256_file(path) for path in before})
        self.assertIn("not supplied", report["input_archive"]["verification"])

    def test_derived_reference_drops_stale_parent_aggregate_text(self):
        from benchmarks.phase1_evaluation import _reference_text

        self.parent["text"] = "Original aggregate includes deleted subtitle text."
        write_json(self.bg, self.parent)
        self._rebind_parent_metadata()
        directory = self.register()
        report = read_ai_assisted_cohort(directory / "report.json")
        reference = read_json(report["references"][0]["reference"]["path"])
        self.assertNotIn("text", reference)
        text, _ = _reference_text(reference)
        self.assertEqual(text, "Здравейте. Добре.")
        self.assertEqual(read_json(self.bg)["text"], self.parent["text"])

    def test_correction_hash_and_review_report_hash(self):
        self.correction_path.write_text(self.correction_path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "Correction export SHA256"):
            self.register()
        self._sync_review()
        (self.manual / "bulgarian-translation-review.md").write_text("Tampered")
        with self.assertRaisesRegex(ValueError, "Review report SHA256"):
            self.register()
        self.assertFalse(self.out.exists())

    def test_frozen_english_and_parent_identity_tampering(self):
        for key in ("english_source_sha256", "parent_reference_sha256", "audio_sha256"):
            with self.subTest(key=key):
                original = self.correction[key]
                self.correction[key] = "f" * 64
                self._sync_review()
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    self.register()
                self.correction[key] = original
        self._sync_review()
        self.english.write_text(self.english.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.register()

    def test_timing_identity_order_and_deletion_checks(self):
        original = copy.deepcopy(self.correction)
        mutations = [
            lambda c: c["cue_edits"][0].update(start=0.01),
            lambda c: c["cue_edits"].reverse(),
            lambda c: c["cue_edits"][0].update(source_cue_id="unknown"),
            lambda c: c.update(deleted_source_cue_ids=["c003", "c003"]),
            lambda c: c["cue_edits"][0].update(review_id="original-1"),
            lambda c: c["change_journal"][1].update(corrected_text="Not deleted"),
            lambda c: c["change_journal"][0].update(original_text="Different parent"),
            lambda c: c["change_journal"][0].update(english_text=["Different English"]),
            lambda c: c["change_journal"][0].update(english_segment_indices=[99]),
            lambda c: c["change_journal"].append(copy.deepcopy(c["change_journal"][0])),
            lambda c: c.update(unintelligible_intervals=[{"start": 1, "end": 2}]),
        ]
        for mutation in mutations:
            self.correction = copy.deepcopy(original)
            mutation(self.correction)
            self._sync_review()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.register()
        self.assertFalse(self.out.exists())

    def test_manifest_counts_and_scene_set(self):
        path = self.manual / "review-manifest.json"
        manifest = read_json(path)
        manifest["summary"]["modified_cues"] += 1
        write_json(path, manifest)
        with self.assertRaisesRegex(ValueError, "total counts"):
            self.register()
        self._sync_review()
        manifest = read_json(path)
        manifest["scenes"].append(manifest["scenes"][0])
        write_json(path, manifest)
        with self.assertRaisesRegex(ValueError, "scene set"):
            self.register()

    def test_output_storage_isolation(self):
        for root in (self.manual, self.sample, self.transcript.parent, self.prepared / "execution-output"):
            with self.subTest(root=root), self.assertRaisesRegex(ValueError, "storage outside"):
                self.register(root)
        self.assertFalse(self.out.exists())

    def test_cohort_reader_detects_output_and_input_tampering(self):
        directory = self.register()
        report = read_ai_assisted_cohort(directory / "report.json")
        reference_path = Path(report["references"][0]["reference"]["path"])
        original = reference_path.read_text()
        reference_path.write_text(original + " ")
        with self.assertRaisesRegex(ValueError, "artifact SHA256"):
            read_ai_assisted_cohort(directory / "report.json")
        reference_path.write_text(original)
        self.bg.write_text(self.bg.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "cohort input SHA256"):
            read_ai_assisted_cohort(directory / "report.json")

    def test_no_audio_media_models_or_inference_execution(self):
        original = Path.open

        def guarded_open(path, *args, **kwargs):
            self.assertNotIn(path.suffix, {".wav", ".mkv", ".safetensors"})
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", guarded_open), patch("subprocess.run") as run:
            directory = self.register()
            read_ai_assisted_cohort(directory / "report.json")
            run.assert_not_called()

    def test_frozen_preparation_manifest_is_required(self):
        units = Path(self.plan["scenes"][0]["frozen_units"]["sentences"]["path"])
        units.write_text(units.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.register()
        self.assertFalse(self.out.exists())

    def test_human_reviewed_parent_cannot_be_mislabeled(self):
        self.parent["quality_tier"] = "human_reviewed_subtitle"
        write_json(self.bg, self.parent)
        self._rebind_parent_metadata()
        with self.assertRaisesRegex(ValueError, "quality/audio/media/stream/interval lineage"):
            self.register()

    def test_parent_audio_media_stream_and_interval_lineage(self):
        original = copy.deepcopy(self.parent)
        mutations = [
            lambda p: p["input_identity"].update(audio_sha256="f" * 64),
            lambda p: p["provenance"].update(source_media_sha256="f" * 64),
            lambda p: p["provenance"]["stream"].update(index=99),
            lambda p: p.update(source_offset_seconds=51),
            lambda p: p.update(clip_duration_seconds=89),
        ]
        for mutation in mutations:
            self.parent = copy.deepcopy(original)
            mutation(self.parent)
            write_json(self.bg, self.parent)
            self._rebind_parent_metadata()
            with self.subTest(mutation=mutation), self.assertRaisesRegex(
                ValueError, "quality/audio/media/stream/interval lineage"
            ):
                self.register()
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
