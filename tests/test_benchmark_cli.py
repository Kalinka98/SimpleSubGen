import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.__main__ import main
from benchmarks.artifacts import read_json, write_json
from benchmarks.runner import run_experiment
from benchmarks.telemetry import supervise


class CLITests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_cli_import_does_not_import_inference_or_production_entrypoint(self):
        script = (
            "import sys; import benchmarks.__main__; "
            "assert not {'torch','transformers','faster_whisper','cli','workers.worker',"
            "'database.connection'} & sys.modules.keys()"
        )
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_inference_rejects_evaluation_arguments(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            main(["run", "--file", "/media/example.mkv", "--reference", "/evaluation/secret.json"])
        self.assertEqual(exc.exception.code, 2)

    def test_manifest_requires_one_sample_and_rejects_reference_fields(self):
        manifest = self.root / "samples.json"
        write_json(manifest, {"schema_version": 1, "samples": [{
            "id": "one", "media_path": "/media/file.mkv", "reference_path": "/private.json",
        }]})
        with patch("benchmarks.__main__.run_experiment") as run:
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["run", "--manifest", str(manifest)]), 2)
                self.assertEqual(main(["run", "--manifest", str(manifest), "--sample", "one"]), 2)
            run.assert_not_called()

    def test_reports_refuse_existing_destinations(self):
        output = self.root / "report.json"
        output.write_text("preserve this file")
        with contextlib.redirect_stderr(io.StringIO()), patch("benchmarks.__main__.doctor") as doctor:
            doctor.return_value = {"schema_version": 1, "kind": "doctor"}
            self.assertEqual(main(["doctor", "--output", str(output)]), 2)
        self.assertEqual(output.read_text(), "preserve this file")

    def test_evaluate_does_not_create_files_in_arbitrary_media_directory(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["evaluate", "--run", str(self.root)]), 2)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_inventory_will_not_write_reports_into_media_roots(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["inventory", str(self.root), "--output",
                                   str(self.root / "report.json")]), 2)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_failed_subprocess_has_durable_manifest_and_offline_environment(self):
        media = self.root / "media"
        media.mkdir()
        source = media / "fixture.wav"
        source.write_bytes(b"synthetic test; no inference")
        original_popen = subprocess.Popen
        captured = {}
        script = (
            "import json,pathlib,sys,time; "
            "p=pathlib.Path(sys.argv[1])/'manifest.json'; "
            "v=json.loads(p.read_text()); "
            "v.update(status='failed',error='controlled test failure'); "
            "p.write_text(json.dumps(v)); print('controlled log'); time.sleep(.3); sys.exit(7)"
        )

        def launch(argv, **kwargs):
            if "benchmarks._worker" not in argv:
                return original_popen(argv, **kwargs)
            captured.update(kwargs["env"])
            return original_popen([sys.executable, "-c", script, argv[-1]], **kwargs)

        with patch("benchmarks.runner.subprocess.Popen", side_effect=launch):
            run = run_experiment(source, "transcribe", self.root / "state",
                                 min_available_ram_mib=0, min_free_disk_gib=0)
        manifest = read_json(run / "manifest.json")
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["worker_exit_code"], 7)
        self.assertEqual(manifest["error"], "controlled test failure")
        self.assertEqual(captured["HF_HUB_OFFLINE"], "1")
        self.assertEqual(captured["TRANSFORMERS_OFFLINE"], "1")
        self.assertIn("controlled log", (run / "worker.log").read_text())
        self.assertFalse((run / "scratch").exists())

    def test_unavailable_gpu_telemetry_is_null_with_reason(self):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(.4)"],
                                   start_new_session=True)
        with patch("benchmarks.telemetry.command", return_value={
            "returncode": 9, "stdout": "", "error": "GPU unavailable",
        }):
            metrics = supervise(process, self.root, 0, 0)
        process.wait(timeout=5)
        self.assertIsNone(metrics["peak_process_gpu_memory_mib"])
        self.assertIsNone(metrics["peak_device_used_memory_mib"])
        self.assertEqual(metrics["process_gpu_memory_error"], "GPU unavailable")

    def test_memory_guard_only_stops_its_child_process_group(self):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                   start_new_session=True)
        with patch("benchmarks.telemetry.available_ram_bytes", return_value=1):
            metrics = supervise(process, self.root, 1, 0)
        self.assertIn("RAM", metrics["guard_error"])
        self.assertIsNotNone(process.poll())


if __name__ == "__main__":
    unittest.main()
