import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.artifacts import (
    artifact_path, create_run, file_identity, read_json, read_transcript, select_sample, write_json,
)
from benchmarks.runner import validate_bounds


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.media = self.root / "media"
        self.media.mkdir()
        self.source = self.media / "film.mkv"
        self.source.write_bytes(b"unchanged media")

    def tearDown(self):
        self.temporary.cleanup()

    def test_atomic_versioned_round_trip_and_nonfinite_rejection(self):
        path = self.root / "artifact.json"
        write_json(path, {"schema_version": 1, "text": "Здравей"})
        self.assertEqual(read_json(path)["text"], "Здравей")
        with self.assertRaises(ValueError):
            write_json(path, {"schema_version": 1, "value": float("nan")})
        self.assertEqual(read_json(path)["text"], "Здравей")
        self.assertEqual(list(self.root.glob(".artifact.json.*")), [])
        path.write_text('{"schema_version":1,"value":Infinity}')
        with self.assertRaises(ValueError):
            read_json(path)

    def test_each_run_is_unique_and_cannot_write_in_media_directory(self):
        first, _ = create_run(self.root / "state", self.source, "run")
        second, _ = create_run(self.root / "state", self.source, "run")
        self.assertNotEqual(first, second)
        with self.assertRaises(ValueError):
            create_run(self.media / "outputs", self.source, "run")
        self.assertEqual(self.source.read_bytes(), b"unchanged media")

    def test_fingerprints_and_artifact_escape(self):
        identity = file_identity(self.source)
        self.assertEqual(identity["size_bytes"], len(b"unchanged media"))
        self.assertEqual(len(identity["sha256"]), 64)
        for path in ("../secret.json", str(self.source)):
            with self.assertRaises(ValueError):
                artifact_path(self.root / "run", path)

    def test_reference_cannot_be_used_as_translation_input(self):
        reference = self.root / "reference.json"
        write_json(reference, {"schema_version": 1, "language": "en", "segments": []})
        with self.assertRaisesRegex(ValueError, "not an evaluation reference"):
            read_transcript(reference)
        write_json(reference, {
            "schema_version": 1, "kind": "transcript", "language": "en", "segments": [],
            "input_provenance": "manually_corrected",
        })
        self.assertEqual(read_transcript(reference)["input_provenance"], "manually_corrected")

    def test_manifest_annotations_do_not_reach_inference(self):
        manifest = self.root / "samples.json"
        value = {"schema_version": 1, "samples": [{
            "id": "en", "media_path": "media/film.mkv", "source_language": "bg",
            "start_seconds": 1, "duration_seconds": 2, "tags": ["annotation only"],
        }]}
        write_json(manifest, value)
        sample = select_sample(manifest, "en")
        self.assertNotIn("source_language", sample)
        self.assertNotIn("tags", sample)
        self.assertEqual(sample["file"], str(self.source))
        value["samples"][0]["reference_path"] = "private.json"
        write_json(manifest, value)
        with self.assertRaisesRegex(ValueError, "references outside"):
            select_sample(manifest, "en")

    def test_manifest_rejects_duplicates_and_unknown_sample(self):
        path = self.root / "manifest.json"
        sample = {"id": "duplicate", "media_path": str(self.source)}
        write_json(path, {"schema_version": 1, "samples": [sample, sample]})
        with self.assertRaises(ValueError):
            select_sample(path, "duplicate")
        write_json(path, {"schema_version": 1, "samples": [sample]})
        with self.assertRaises(ValueError):
            select_sample(path, "missing")

    def test_invalid_clip_bounds(self):
        for start, duration in ((-1, 1), (float("nan"), 1), (0, 0), (0, -1), (0, "1")):
            with self.subTest(start=start, duration=duration), self.assertRaises(ValueError):
                validate_bounds(start, duration)

    def test_example_contracts(self):
        examples = Path(__file__).resolve().parents[1] / "benchmarks" / "examples"
        if not examples.exists():
            self.skipTest("Example files not yet installed")
        manifest = read_json(examples / "manifest.json")
        self.assertEqual(len(manifest["samples"]), 13)
        self.assertEqual(len({s["id"] for s in manifest["samples"]}), 13)
        self.assertNotIn("reference", json.dumps(manifest).replace("qualitative-until-reference", ""))
        self.assertEqual(read_transcript(examples / "corrected-transcript.json")["language"], "it")
