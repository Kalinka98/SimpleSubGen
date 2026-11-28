import shutil
import unittest
from unittest.mock import patch

from benchmarks import dataset
from benchmarks.artifacts import read_json, sha256_file, write_json
from tests import test_benchmark_dataset as fixtures


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class ReferenceCacheTests(unittest.TestCase):
    setUp = fixtures.DatasetPreparationTests.setUp
    tearDown = fixtures.DatasetPreparationTests.tearDown
    prepare = fixtures.DatasetPreparationTests.prepare

    def test_cached_native_payloads_and_new_interval_match_fresh_extraction(self):
        original = self.prepare(sample_id="original")
        unchanged = {str(p): sha256_file(p) for p in original.rglob("*") if p.is_file()}
        args = (self.media, 1, 2, 3, 1, 1, self.root / "storage", "Synthetic fixture edition")
        fresh = dataset.prepare_sample(*args, sample_id="fresh")
        with patch.object(dataset, "_run", wraps=dataset._run) as extractor:
            cached = dataset.prepare_sample(*args, sample_id="cached", reference_cache=original)
        manifest = read_json(cached / "manifest.json")
        self.assertEqual(manifest["status"], "complete", manifest["error"])
        self.assertEqual(extractor.call_count, 2)  # Native PCM and encoded selected audio only.
        self.assertEqual(len(manifest["commands"]), 2)
        self.assertEqual(len(manifest["reference_cache_reuse"]["copies"]), 6)
        self.assertEqual(
            manifest["reference_cache_reuse"]["source_manifest_sha256"],
            sha256_file(original / "manifest.json"),
        )
        for language in ("en", "bg"):
            expected = read_json(fresh / f"references/clip.{language}.reference.json")
            actual = read_json(cached / f"references/clip.{language}.reference.json")
            for key in (
                "segments",
                "cues",
                "input_identity",
                "quality_tier",
                "source_pts_start_seconds",
            ):
                self.assertEqual(expected[key], actual[key], key)
            for suffix in ("original.mks", "source-packets.json", "converted.srt"):
                name = f"references/full.{language}.{suffix}"
                self.assertEqual(sha256_file(original / name), sha256_file(cached / name))
        self.assertEqual(
            sorted(p.name for p in (cached / "inference/asr").iterdir()),
            ["audio-origin.json", "audio.wav"],
        )
        self.assertEqual(
            unchanged, {str(p): sha256_file(p) for p in original.rglob("*") if p.is_file()}
        )

    def test_chained_cache_retains_actual_original_extraction_commands(self):
        original = self.prepare(sample_id="original")
        cached = self.prepare(sample_id="cached", reference_cache=original)
        chained = self.prepare(sample_id="chained", reference_cache=cached)
        result = read_json(chained / "manifest.json")
        self.assertEqual(result["status"], "complete", result["error"])
        recorded = result["reference_cache_reuse"]["extraction_commands"]
        self.assertEqual(
            recorded,
            read_json(cached / "manifest.json")["reference_cache_reuse"]["extraction_commands"],
        )
        self.assertTrue(any(str(original) in command[-1] for command in recorded))

    def test_media_stream_and_extraction_mismatch_rejected_before_audio(self):
        original = self.prepare(sample_id="original")
        original_manifest = read_json(original / "manifest.json")
        for name in ("media", "stream", "parameters"):
            with self.subTest(name=name):
                document = read_json(original / "manifest.json")
                if name == "media":
                    document["media"]["sha256"] = "0" * 64
                elif name == "stream":
                    document["streams"]["en"]["title"] = "different track"
                else:
                    for command in document["commands"]:
                        if "-copyts" in command:
                            command.remove("-copyts")
                write_json(original / "manifest.json", document)
                with patch.object(dataset, "_run") as extractor:
                    failed = self.prepare(sample_id=f"mismatch-{name}", reference_cache=original)
                manifest = read_json(failed / "manifest.json")
                self.assertEqual(manifest["status"], "failed")
                self.assertIn("Reference cache", manifest["error"])
                extractor.assert_not_called()
                write_json(original / "manifest.json", original_manifest)

    def test_corrupt_payload_and_reviewed_original_are_not_reused(self):
        original = self.prepare(sample_id="original")
        payload = original / "references/full.en.converted.srt"
        intact = payload.read_bytes()
        payload.write_bytes(intact + b"\ncorrupted")
        failed = self.prepare(sample_id="corrupt", reference_cache=original)
        self.assertIn("artifact SHA256 mismatch", read_json(failed / "manifest.json")["error"])
        payload.write_bytes(intact)
        full_path = original / "references/full.en.reference.json"
        full = read_json(full_path)
        full["quality_tier"] = "verified_verbatim"
        write_json(full_path, full)
        failed = self.prepare(sample_id="reviewed", reference_cache=original)
        self.assertIn("unreviewed original-media", read_json(failed / "manifest.json")["error"])

    def test_corrections_pin_their_parent_reference_when_declared(self):
        original = self.prepare(sample_id="original") / "references/clip.en.reference.json"
        corrections = self.root / "corrections.json"
        corrected = {
            "schema_version": 1,
            "segments": [{"start": 0, "end": 1, "text": "Checked text."}],
            "parent_reference_sha256": "0" * 64,
        }
        write_json(corrections, corrected)
        output = original.with_name("reviewed.v1.json")
        with self.assertRaisesRegex(ValueError, "parent_reference_sha256"):
            dataset.review_reference(
                original, output, "verified_verbatim", "Reviewer", "Listened", corrections, True
            )
        self.assertFalse(output.exists())
        corrected["parent_reference_sha256"] = sha256_file(original)
        write_json(corrections, corrected)
        result = dataset.review_reference(
            original, output, "verified_verbatim", "Reviewer", "Listened", corrections, True
        )
        self.assertEqual(result["parent_reference_sha256"], corrected["parent_reference_sha256"])
