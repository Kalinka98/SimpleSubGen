import tempfile
import unittest
from pathlib import Path

from benchmarks.artifacts import read_json, sha256_file, write_json
from benchmarks.reference_review import bind_reference, review_pack


class ReferenceReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.sample = self.root / "samples" / "scene"
        audio = self.sample / "inference/asr/audio.wav"
        audio.parent.mkdir(parents=True)
        audio.write_bytes(b"controlled local audio")
        self.audio_sha = sha256_file(audio)
        self.reference = self.sample / "references/english.json"
        write_json(
            self.reference,
            {
                "schema_version": 1,
                "kind": "reference",
                "language": "en",
                "quality_tier": "unverified_embedded",
                "segments": [
                    {"start": 0, "end": 1, "text": '</textarea><script>alert("hello")</script>'}
                ],
                "input_identity": {"audio_sha256": self.audio_sha},
            },
        )
        write_json(
            self.sample / "manifest.json",
            {
                "schema_version": 1,
                "kind": "dataset_sample",
                "status": "complete",
                "sample_id": "scene",
                "split": "development",
                "artifacts": {
                    "audio": {"path": "inference/asr/audio.wav", "sha256": self.audio_sha}
                },
            },
        )
        self.selection = self.root / "selection.json"
        write_json(
            self.selection,
            {
                "schema_version": 1,
                "kind": "asr_selection",
                "samples": [
                    {
                        "sample_id": "scene",
                        "sample_directory": str(self.sample),
                        "split": "development",
                        "reference_path": str(self.reference),
                        "reference_sha256": sha256_file(self.reference),
                    }
                ],
            },
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_local_sheet_escapes_reference_and_never_modifies_originals(self):
        original = {p: p.read_bytes() for p in self.sample.rglob("*") if p.is_file()}
        page = review_pack(self.sample, self.reference, self.root / "reviews/scene")
        text = page.read_text()
        self.assertNotIn("</textarea><script>alert", text)
        self.assertIn("&lt;script&gt;", text)
        self.assertIn("inference/asr/audio.wav", text)
        self.assertIn(sha256_file(self.reference), text)
        self.assertNotIn("https://", text)
        self.assertEqual(original, {p: p.read_bytes() for p in original})
        self.assertEqual(
            read_json(page.parent / "review.json")["reference_quality_tier"], "unverified_embedded"
        )
        with self.assertRaises(FileExistsError):
            review_pack(self.sample, self.reference, page.parent)

    def test_wrong_audio_and_source_adjacent_output_are_rejected(self):
        with self.assertRaises(ValueError):
            review_pack(self.sample, self.reference, self.sample / "review")
        document = read_json(self.reference)
        document["input_identity"]["audio_sha256"] = "different"
        write_json(self.reference, document)
        with self.assertRaisesRegex(ValueError, "identify"):
            review_pack(self.sample, self.reference, self.root / "reviews")

    def test_explicit_reference_binding_creates_selection_revision(self):
        before = self.selection.read_bytes()
        reviewed = self.root / "english.reviewed.v1.json"
        document = read_json(self.reference)
        document.update(quality_tier="human_reviewed_subtitle", reviews=[{"reviewer": "Human"}])
        write_json(reviewed, document)
        output = self.root / "selection.v2.json"
        bind_reference(self.selection, "scene", reviewed, output)
        row = read_json(output)["samples"][0]
        self.assertEqual(row["reference_sha256"], sha256_file(reviewed))
        self.assertEqual(row["reference_revision_sha256"], sha256_file(reviewed))
        self.assertEqual(row["reference_revision"], reviewed.name)
        self.assertEqual(row["reference_quality_tier"], "human_reviewed_subtitle")
        self.assertEqual(before, self.selection.read_bytes())
        self.assertEqual(read_json(output)["parent_selection_sha256"], sha256_file(self.selection))
        with self.assertRaises(FileExistsError):
            bind_reference(self.selection, "scene", reviewed, output)

    def test_holdout_is_not_entered_into_development_review(self):
        manifest = read_json(self.sample / "manifest.json")
        manifest["split"] = "holdout"
        write_json(self.sample / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "holdout"):
            review_pack(self.sample, self.reference, self.root / "reviews")
