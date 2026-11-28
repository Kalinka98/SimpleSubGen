import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import dataset
from benchmarks.artifacts import read_json, sha256_file, write_json
from benchmarks.reference_evaluation import evaluate_candidate


def stream(index, kind, language, codec=None, title=None, **flags):
    tags = {"language": language}
    if title:
        tags["title"] = title
    return {
        "index": index,
        "codec_type": kind,
        "codec_name": codec or ("subrip" if kind == "subtitle" else "aac"),
        "tags": tags,
        "disposition": {"default": 0, "forced": 0, **flags},
    }


class DatasetDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def inventory(self, entries):
        path = self.root / "inventory.json"
        write_json(
            path,
            {
                "schema_version": 1,
                "kind": "inventory",
                "files": entries,
                "roots": ["/fictional/media"],
                "errors": [],
            },
        )
        return path

    def entry(self, name, tracks):
        return {
            "path": f"/fictional/media/{name}/{name}.mkv",
            "status": "complete",
            "duration_seconds": 3600,
            "streams": tracks,
            "size_bytes": 100,
            "mtime_ns": 20,
        }

    def pair(self):
        return [
            stream(2, "audio", "eng"),
            stream(4, "subtitle", "en", title="SDH", hearing_impaired=1),
            stream(7, "subtitle", "bul"),
        ]

    def test_reuses_complete_inventory_without_probe_and_retains_exact_metadata(self):
        item = self.entry("Film", self.pair())
        item["external_subtitles"] = [{"filename": "Film.AI Generated.bg.srt"}]
        with patch.object(dataset, "probe_media") as probe:
            report = dataset.discover(self.inventory([item]))
        probe.assert_not_called()
        row = report["candidates"][0]
        self.assertEqual(row["recommended_streams"], {"audio": 2, "english": 4, "bulgarian": 7})
        self.assertEqual(row["reference_quality_tier"], "unverified_embedded")
        self.assertEqual(row["subtitle_streams"][0]["disposition"]["hearing_impaired"], 1)
        self.assertEqual(row["subtitle_streams"][0]["language_tag"], "en")
        self.assertEqual(report["summary"]["external_ai_filenames_ignored"], 1)
        self.assertIsNone(row["inventory_identity"]["sha256"])
        self.assertIn("No payload extraction", " ".join(report["limitations"]))

    def test_language_variants_and_title_conflicts(self):
        self.assertEqual(
            [dataset.normalize_language(s) for s in ("en", "eng", "en-US", "bg", "bul", "BG_bg")],
            ["en", "en", "en", "bg", "bg", "bg"],
        )
        track = dataset.stream_identity(stream(1, "audio", "eng", title="Bulgarian"))
        self.assertTrue(track["warnings"])

    def test_forced_commentary_and_known_ai_are_excluded(self):
        variants = [
            stream(4, "subtitle", "en", title="AI Generated"),
            stream(4, "subtitle", "en", title="English Forced"),
            stream(4, "subtitle", "en", title="Director commentary"),
        ]
        items = [
            self.entry(str(index), [stream(2, "audio", "eng"), track, stream(7, "subtitle", "bg")])
            for index, track in enumerate(variants)
        ]
        report = dataset.discover(self.inventory(items))
        self.assertEqual(report["summary"]["text_pair_candidates"], 0)
        self.assertEqual(len(report["rejected_pairs"]), 3)
        self.assertEqual(report["summary"]["known_ai_embedded_tracks_excluded"], 1)

    def test_external_ai_does_not_exclude_legitimate_embedded_reference(self):
        item = self.entry("Legit", self.pair())
        item["external_subtitles"] = [{"filename": "Legit.AI Generated.en.srt"}]
        report = dataset.discover(self.inventory([item]))
        self.assertEqual(len(report["candidates"]), 1)

    def test_explicit_known_ai_stream_declaration(self):
        item = self.entry("Known", self.pair())
        report = dataset.discover(
            self.inventory([item]),
            known_ai=[
                {
                    "media_path": item["path"],
                    "stream_index": 7,
                }
            ],
        )
        self.assertEqual(report["summary"]["known_ai_embedded_tracks_excluded"], 1)
        self.assertFalse(report["candidates"])

    def test_image_pair_reported_separately_and_text_sdh_preferred(self):
        image = self.entry(
            "Image",
            [
                stream(1, "audio", "eng"),
                stream(2, "subtitle", "eng", "hdmv_pgs_subtitle"),
                stream(3, "subtitle", "bul", "dvd_subtitle"),
            ],
        )
        text = self.entry(
            "Text", self.pair() + [stream(9, "subtitle", "eng", "hdmv_pgs_subtitle", "English")]
        )
        report = dataset.discover(self.inventory([image, text]))
        self.assertEqual(len(report["candidates"]), 1)
        self.assertEqual(len(report["image_candidates"]), 1)
        self.assertEqual(report["candidates"][0]["recommended_streams"]["english"], 4)
        self.assertIn("Image", dataset.render_discovery(report))

    def test_incomplete_metadata_probed_and_failure_preserved(self):
        broken = self.entry("Broken", [])
        with patch.object(
            dataset, "probe_media", return_value={"status": "failed", "error": "missing media"}
        ) as probe:
            report = dataset.discover(self.inventory([broken]))
        probe.assert_called_once()
        self.assertEqual(report["summary"]["probe_failures"], 1)
        self.assertIn("missing media", str(report["errors"]))

    def test_title_identity_groups_whole_series_for_holdout(self):
        first = dataset.title_identity("/media/TV Shows/Show/Season 1/Show - S01E01.mkv")
        second = dataset.title_identity("/media/TV Shows/Show/Season 2/Show - S02E01.mkv")
        self.assertEqual(first["title_id"], second["title_id"])
        self.assertEqual(first["media_type"], "episode")
        flat_first = dataset.title_identity("/media/movies/First Film (1993).mkv")
        flat_second = dataset.title_identity("/media/movies/Second Film (2001).mkv")
        self.assertNotEqual(flat_first["title_id"], flat_second["title_id"])

    def test_many_to_many_alignment_and_union_coverage(self):
        english = [
            {"cue_id": "e1", "start": 0, "end": 2},
            {"cue_id": "e2", "start": 1, "end": 3},
            {"cue_id": "e3", "start": 6, "end": 7},
        ]
        bulgarian = [
            {"cue_id": "b1", "start": 0, "end": 1.5},
            {"cue_id": "b2", "start": 1.5, "end": 3},
        ]
        result = dataset.align_references(english, bulgarian)
        self.assertEqual(len(result["edges"]), 4)
        self.assertEqual(
            result["groups"][0],
            {"english_cue_ids": ["e1", "e2"], "bulgarian_cue_ids": ["b1", "b2"]},
        )
        self.assertEqual(result["unmatched_english_cue_ids"], ["e3"])
        self.assertEqual(result["coverage"]["temporal_overlap_seconds"], 3)
        self.assertEqual(result["coverage"]["english_overlap_fraction"], 0.75)

    def test_clip_preserves_original_cue_text_and_marks_boundaries(self):
        cues = dataset.parse_srt(
            "1\n00:00:01,000 --> 00:00:03,000\nHello\nworld\n\n2\n00:00:05,000 --> 00:00:06,000\nOutside\n"
        )
        clipped = dataset.clip_reference(cues, 2, 2)
        self.assertEqual(len(clipped), 1)
        self.assertEqual(clipped[0]["start"], 0)
        self.assertEqual(clipped[0]["end"], 1)
        self.assertEqual(clipped[0]["source_start_seconds"], 1)
        self.assertTrue(clipped[0]["boundary_clipped"])
        self.assertEqual(clipped[0]["text"], "Hello\nworld")


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class DatasetPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.media_dir = self.root / "media"
        self.media_dir.mkdir()
        self.media = self.media_dir / "selected.mkv"
        en = self.root / "en.srt"
        bg = self.root / "bg.srt"
        en.write_text(
            "1\n00:00:00,200 --> 00:00:02,500\nHello, world!\n\n2\n00:00:02,700 --> 00:00:03,800\nQuiet dialogue.\n",
            encoding="utf-8",
        )
        bg.write_text(
            "1\n00:00:00,300 --> 00:00:01,000\nЗдравей,\n\n2\n00:00:01,100 --> 00:00:02,600\nсвят!\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=220:duration=4:sample_rate=24000",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=880:duration=4:sample_rate=24000",
                "-i",
                str(en),
                "-i",
                str(bg),
                "-map",
                "0:a",
                "-map",
                "1:a",
                "-map",
                "2:s",
                "-map",
                "3:s",
                "-c:a",
                "pcm_s16le",
                "-c:s",
                "srt",
                "-metadata:s:a:0",
                "language=ger",
                "-metadata:s:a:1",
                "language=eng",
                "-metadata:s:s:0",
                "language=eng",
                "-metadata:s:s:0",
                "title=SDH",
                "-metadata:s:s:1",
                "language=bul",
                str(self.media),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )

    def tearDown(self):
        self.temporary.cleanup()

    def prepare(self, **kwargs):
        return dataset.prepare_sample(
            self.media,
            1,
            2,
            3,
            0.5,
            2,
            self.root / "storage",
            "Synthetic fixture edition",
            **kwargs,
        )

    def test_actual_ffmpeg_selection_timestamps_originals_and_reference_separation(self):
        before_hash = sha256_file(self.media)
        before_files = list(self.media_dir.iterdir())
        sample = self.prepare(sample_id="fixture")
        manifest = read_json(sample / "manifest.json")
        self.assertEqual(manifest["status"], "complete", manifest["error"])
        self.assertEqual(before_hash, sha256_file(self.media))
        self.assertEqual(before_files, list(self.media_dir.iterdir()))
        self.assertEqual(manifest["streams"]["audio"]["index"], 1)
        self.assertEqual(manifest["streams"]["audio"]["sample_rate"], "24000")
        audio = sample / "inference/asr/audio.wav"
        self.assertAlmostEqual(dataset.probe_media(audio)["duration_seconds"], 2, places=3)
        original = read_json(sample / "references/full.en.source-packets.json")
        self.assertEqual(original["packets"][0]["pts_time"], "0.200000")
        self.assertIn("data", original["packets"][0])
        clip = read_json(sample / "references/clip.en.reference.json")
        self.assertEqual(clip["quality_tier"], "unverified_embedded")
        self.assertEqual(clip["segments"][0]["start"], 0)
        self.assertEqual(clip["segments"][0]["text"], "Hello, world!")
        self.assertTrue(clip["boundary_cues_require_review"])
        self.assertEqual(clip["input_identity"]["audio_sha256"], sha256_file(audio))
        self.assertEqual(
            sorted(p.name for p in (sample / "inference/asr").iterdir()),
            ["audio-origin.json", "audio.wav"],
        )
        origin = read_json(sample / "inference/asr/audio-origin.json")
        self.assertEqual(origin["kind"], "run")
        self.assertEqual(origin["input"]["selected_stream_index"], 1)
        self.assertEqual(origin["audio"]["source_offset_seconds"], 0.5)
        self.assertNotIn("references", str(origin))
        self.assertNotIn("bul", str(origin))
        self.assertFalse((sample / "inference/translation").exists())
        with self.assertRaisesRegex(ValueError, "Review"):
            dataset.export_translation_source(
                sample / "references/clip.en.reference.json", sample / "inference/translation"
            )

    def test_stream_and_storage_rejections_happen_before_extraction(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            dataset.prepare_sample(self.media, 1, 2, 3, 0, 1, self.media_dir / "output", "edition")
        with self.assertRaisesRegex(ValueError, "tagged en"):
            dataset.prepare_sample(self.media, 0, 2, 3, 0, 1, self.root / "output", "edition")
        with self.assertRaisesRegex(ValueError, "exceeds"):
            dataset.prepare_sample(self.media, 1, 2, 3, 3, 2, self.root / "output", "edition")

    def test_nonzero_container_clock_maps_references_to_accurate_pcm_clip(self):
        shifted = self.media.with_name("shifted.mkv")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(self.media),
                "-map",
                "0",
                "-c",
                "copy",
                "-output_ts_offset",
                "5",
                str(shifted),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
        sample = dataset.prepare_sample(
            shifted, 1, 2, 3, 0.5, 2, self.root / "clock-storage", "Synthetic offset clock"
        )
        manifest = read_json(sample / "manifest.json")
        self.assertEqual(manifest["status"], "complete", manifest["error"])
        self.assertEqual(manifest["selection"]["container_start_time_seconds"], 5)
        original = read_json(sample / "references/full.en.reference.json")
        clip = read_json(sample / "references/clip.en.reference.json")
        self.assertEqual(original["segments"][0]["start"], 5.2)
        self.assertEqual(clip["segments"][0]["start"], 0)
        self.assertEqual(clip["segments"][0]["end"], 2)
        self.assertEqual(clip["source_pts_start_seconds"], 5.5)

    def test_failed_preparation_retains_manifest_and_never_changes_media(self):
        before = sha256_file(self.media)
        with patch.object(dataset, "_run", side_effect=ValueError("simulated extraction failure")):
            sample = self.prepare()
        manifest = read_json(sample / "manifest.json")
        self.assertEqual(manifest["status"], "failed")
        self.assertIn("simulated extraction failure", manifest["error"])
        self.assertEqual(sha256_file(self.media), before)

    def test_whole_title_cannot_cross_development_and_holdout_splits(self):
        sample = self.prepare(split="development")
        self.assertEqual(read_json(sample / "manifest.json")["split"], "development")
        reference = read_json(sample / "references/clip.en.reference.json")
        self.assertEqual(reference["provenance"]["dataset_split"], "development")
        with (
            patch.object(dataset, "_run") as extractor,
            self.assertRaisesRegex(ValueError, "whole independent titles"),
        ):
            self.prepare(split="holdout")
        extractor.assert_not_called()
        same_split = self.prepare(split="development")
        self.assertEqual(read_json(same_split / "manifest.json")["status"], "complete")
        separate_title = self.root / "independent-title" / self.media.name
        separate_title.parent.mkdir()
        shutil.copyfile(self.media, separate_title)
        holdout = dataset.prepare_sample(
            separate_title,
            1,
            2,
            3,
            0.5,
            2,
            self.root / "storage",
            "Synthetic holdout edition",
            split="holdout",
        )
        self.assertEqual(read_json(holdout / "manifest.json")["split"], "holdout")

    def test_reviews_are_immutable_and_translation_export_has_english_only(self):
        sample = self.prepare()
        original = sample / "references/clip.en.reference.json"
        original_hash = sha256_file(original)
        reviewed = sample / "references/clip.en.reviewed.json"
        with self.assertRaisesRegex(ValueError, "audio-checked"):
            dataset.review_reference(
                original, reviewed, "verified_verbatim", "Reviewer", "Listened"
            )
        corrected = self.root / "corrected.json"
        write_json(
            corrected,
            {"schema_version": 1, "segments": [{"start": 0, "end": 2, "text": "Hello, world!"}]},
        )
        result = dataset.review_reference(
            original,
            reviewed,
            "verified_verbatim",
            "Reviewer",
            "Every word checked against audio",
            corrected,
            True,
        )
        self.assertEqual(result["quality_tier"], "verified_verbatim")
        self.assertEqual(sha256_file(original), original_hash)
        self.assertEqual(result["parent_reference_sha256"], original_hash)
        with self.assertRaises(FileExistsError):
            dataset.review_reference(
                original, reviewed, "human_reviewed_subtitle", "Reviewer", "Checked text"
            )
        exported = dataset.export_translation_source(reviewed, sample / "inference/translation")
        document = read_json(exported)
        self.assertEqual(document["reference_quality_tier"], "verified_verbatim")
        self.assertEqual(document["input_provenance"], "manually_corrected")
        self.assertEqual(document["source_reference_sha256"], sha256_file(reviewed))
        self.assertEqual(document["input_identity"], read_json(original)["input_identity"])
        self.assertNotIn("references/", exported.read_text())
        self.assertNotIn("Bulgarian", exported.read_text())
        self.assertNotIn("Здравей", exported.read_text())
        self.assertEqual(list(exported.parent.iterdir()), [exported])
        with self.assertRaises(FileExistsError):
            dataset.export_translation_source(reviewed, exported.parent)

    def test_cannot_export_translation_source_within_reference_mount(self):
        sample = self.prepare()
        original = sample / "references/clip.en.reference.json"
        reviewed = sample / "references/reviewed.json"
        dataset.review_reference(
            original, reviewed, "human_reviewed_subtitle", "Reviewer", "Compared all English cues"
        )
        with self.assertRaisesRegex(ValueError, "separate"):
            dataset.export_translation_source(reviewed, sample / "references/translation")

    def test_prepared_reviewed_source_can_be_evaluated_for_translation_only(self):
        sample = self.prepare()
        english = sample / "references/clip.en.reference.json"
        reviewed = sample / "references/english.reviewed.json"
        dataset.review_reference(
            english,
            reviewed,
            "human_reviewed_subtitle",
            "Reviewer",
            "Checked English reference against selected scene",
        )
        source = dataset.export_translation_source(reviewed, sample / "inference/translation")
        candidate = self.root / "saved-translation.json"
        write_json(
            candidate,
            {
                "schema_version": 1,
                "kind": "translation",
                "language": "bg",
                "source_transcript_sha256": sha256_file(source),
                "units": [{"text": "Здравей, свят!", "error": None}],
            },
        )
        result = evaluate_candidate(
            candidate,
            sample / "references/clip.bg.reference.json",
            "translation-only",
            source_path=source,
        )
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["input_identity_status"], "matched_declared_fields")
        self.assertEqual(result["source_reference_quality_tier"], "human_reviewed_subtitle")
        self.assertEqual(result["score_label"], "translation_lexical_similarity_not_accuracy")
        self.assertTrue(result["reference_quality"]["approximate"])


if __name__ == "__main__":
    unittest.main()
