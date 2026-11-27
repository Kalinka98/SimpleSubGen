import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import inspection


class InspectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_doctor_does_not_import_torch_by_default(self):
        calls = []

        def command(args, timeout=20):
            calls.append(args)
            return {"returncode": 0, "stdout": "version\n", "error": None}

        with patch.object(inspection, "command", side_effect=command):
            result = inspection.doctor(model_paths=[])
        self.assertEqual(result["model_caches"], [])
        self.assertFalse(result["gpu_smoke"]["requested"])
        self.assertFalse(any("-c" in call for call in calls))
        self.assertIn("stable-ts-whisperless", result["packages"])

    def test_command_failure_and_timeout_are_data(self):
        with patch("subprocess.run", side_effect=FileNotFoundError("missing")):
            self.assertIn("missing", inspection.command(["missing"])["error"])
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("probe", 20)):
            self.assertIsNone(inspection.command(["probe"])["returncode"])

    def test_inventory_deduplicates_and_preserves_unknown_duration(self):
        nested = self.root / "nested"
        nested.mkdir()
        first, second = nested / "first.mkv", nested / "second.mp4"
        first.touch()
        second.touch()

        def probe(path):
            return {"path": str(path), "status": "complete", "streams": [], "error": None,
                    "duration_seconds": 12.5 if path == first else None}

        with patch.object(inspection, "probe_media", side_effect=probe):
            result = inspection.inventory([self.root, nested])
        self.assertEqual(result["summary"]["media_files"], 2)
        self.assertEqual(result["summary"]["known_duration_seconds"], 12.5)
        self.assertEqual(result["summary"]["unknown_duration_files"], 1)
        self.assertIsNone(result["summary"]["total_duration_seconds"])

    def test_missing_root_and_failed_probe_do_not_become_zero(self):
        media = self.root / "broken.mkv"
        media.touch()
        with patch.object(inspection, "probe_media", return_value={
            "path": str(media), "status": "failed", "duration_seconds": None,
            "streams": [], "error": "bad media",
        }):
            result = inspection.inventory([self.root, self.root / "missing"])
        self.assertEqual(result["summary"]["probe_failures"], 1)
        self.assertIsNone(result["summary"]["known_duration_seconds"])
        self.assertIsNone(result["summary"]["total_duration_seconds"])

    def test_external_subtitle_content_is_not_read(self):
        media = self.root / "film.mkv"
        media.touch()
        (self.root / "film.en.srt").write_text("SECRET REFERENCE")
        with patch.object(inspection, "probe_media", return_value={
            "path": str(media), "status": "complete", "duration_seconds": 1,
            "streams": [], "error": None,
        }):
            result = inspection.inventory([self.root])
        self.assertEqual(result["files"][0]["external_subtitles"],
                         [{"filename": "film.en.srt", "extension": ".srt"}])
        self.assertNotIn("SECRET", json.dumps(result))

    def test_symlinks_outside_root_are_excluded(self):
        inside = self.root / "inside"
        inside.mkdir()
        outside = self.root / "outside.mkv"
        outside.touch()
        (inside / "escape.mkv").symlink_to(outside)
        with patch.object(inspection, "probe_media") as probe:
            result = inspection.inventory([inside])
        probe.assert_not_called()
        self.assertEqual(len(result["skipped"]), 1)
        self.assertIsNone(result["summary"]["total_duration_seconds"])

    def test_directory_symlinks_are_reported_as_incomplete_inventory(self):
        linked = self.root / "linked"
        linked.mkdir()
        outside = self.root / "outside"
        outside.mkdir()
        (linked / "directory").symlink_to(outside, target_is_directory=True)
        report = inspection.inventory([linked])
        self.assertEqual(report["summary"]["excluded_paths"], 1)
        self.assertIsNone(report["summary"]["total_duration_seconds"])

    def test_bad_probe_json_and_dash_filename(self):
        path = self.root / "-input.mkv"
        path.touch()
        with patch.object(inspection, "command", return_value={
            "returncode": 0, "stdout": "broken", "error": None,
        }) as command:
            result = inspection.probe_media(path)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(command.call_args.args[0][-1], str(path.resolve()))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_real_duration_and_stream_metadata_without_writes(self):
        path = self.root / "tracks.mkv"
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1.2",
            "-f", "lavfi", "-i", "sine=frequency=880:duration=1.2",
            "-map", "0:a", "-map", "1:a", "-metadata:s:a:0", "language=eng",
            "-metadata:s:a:1", "language=deu", "-c:a", "pcm_s16le", str(path),
        ], check=True, capture_output=True, timeout=30)
        before = sorted(self.root.iterdir())
        report = inspection.inventory([self.root])
        self.assertEqual(before, sorted(self.root.iterdir()))
        self.assertAlmostEqual(report["summary"]["total_duration_seconds"], 1.2, places=2)
        self.assertEqual([s["tags"]["language"] for s in report["files"][0]["streams"]],
                         ["eng", "deu"])
