import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from benchmarks.artifacts import create_run, read_json, write_json
from benchmarks.experiments import execute
from benchmarks.runtime_provenance import V1_MODULES, v1_runtime_provenance


class RuntimeProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def backend(self):
        def language(value):
            return SimpleNamespace(iso639_1=value)
        config = SimpleNamespace(
            whisper=SimpleNamespace(model="/models/whisper", device="cuda"),
            languages=SimpleNamespace(
                targets=[language("en"), language("bg")],
                preferred_audio_languages=[language(value) for value in ("en", "fr", "it")],
            ),
        )
        return SimpleNamespace(
            _whisper_context=SimpleNamespace(_model=SimpleNamespace(config=config))
        )

    def test_import_does_not_load_application_or_inference_modules(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import benchmarks.runtime_provenance; "
                    "assert not ({'torch', 'transformers', 'config', 'transcription', 'core'} & set(sys.modules))"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_hashes_actual_module_paths_even_when_host_source_differs(self):
        host = self.root / "host"
        runtime = self.root / "container"
        host.mkdir()
        runtime.mkdir()
        host_file = host / "model.py"
        runtime_file = runtime / "model.py"
        host_file.write_bytes(b"host implementation")
        runtime_file.write_bytes(b"pinned runtime implementation")
        module = ModuleType("transcription.model")
        module.__file__ = str(runtime_file)
        value = v1_runtime_provenance(self.backend(), modules={"transcription.model": module})
        evidence = value["modules"]["transcription.model"]
        self.assertEqual(evidence["path"], str(runtime_file))
        self.assertEqual(evidence["sha256"], hashlib.sha256(runtime_file.read_bytes()).hexdigest())
        self.assertNotEqual(evidence["sha256"], hashlib.sha256(host_file.read_bytes()).hexdigest())
        self.assertIsNone(evidence["unavailable_reason"])
        self.assertEqual(set(value["modules"]), set(V1_MODULES))

    def test_missing_modules_files_and_mocked_context_have_null_reasons(self):
        virtual = ModuleType("config.defaults")
        missing = ModuleType("config.loader")
        missing.__file__ = str(self.root / "missing.py")
        value = v1_runtime_provenance(
            object(), modules={"config.defaults": virtual, "config.loader": missing}
        )
        for record in value["modules"].values():
            self.assertIsNone(record["sha256"])
            self.assertIsNotNone(record["unavailable_reason"])
        self.assertIsNone(value["effective_configuration"])
        self.assertIn("unavailable", value["effective_configuration_unavailable_reason"])

    def test_configuration_comes_from_loaded_wrapper_without_optional_fields(self):
        value = v1_runtime_provenance(self.backend(), modules={})
        self.assertEqual(
            value["effective_configuration"],
            {
                "whisper_model": "/models/whisper",
                "device": "cuda",
                "target_languages": ["en", "bg"],
                "preferred_audio_languages": ["en", "fr", "it"],
            },
        )
        self.assertIsNone(value["effective_configuration_unavailable_reason"])

    def test_worker_records_loaded_runtime_and_whisper_dependency_inventory(self):
        inputs = self.root / "inputs"
        inputs.mkdir()
        audio = inputs / "audio.wav"
        audio.write_bytes(b"controlled audio")
        model = self.root / "model"
        model.mkdir()
        (model / "model.bin").write_bytes(b"controlled weights")
        run, _ = create_run(self.root / "output", audio, "experiment-asr")
        spec = {
            "task": "asr",
            "backend": "whisper",
            "model_path": str(model),
            "language": "en",
            "source_offset": 0,
        }
        write_json(
            run / "request.json", {"schema_version": 1, "source": str(audio), "experiment": spec}
        )
        owner = self

        class Backend:
            def __init__(self, *args):
                self._whisper_context = None

            def load(self):
                self._whisper_context = owner.backend()._whisper_context

            def close(self):
                self._whisper_context = None

            def transcribe(self, *args):
                saved = read_json(run / "manifest.json")
                owner.assertEqual(
                    saved["runtime"]["v1_runtime"]["effective_configuration"]["target_languages"],
                    ["en", "bg"],
                )
                return {
                    "language": "en",
                    "text": "Hello.",
                    "segments": [{"start": 0, "end": 1, "text": "Hello."}],
                }

        with (
            patch(
                "benchmarks.experiments.probe_media",
                return_value={
                    "error": None,
                    "duration_seconds": 1,
                    "streams": [{"codec_type": "audio"}],
                },
            ),
            patch("benchmarks.experiments.importlib.metadata.version", return_value="controlled"),
        ):
            execute(run, asr_factory=Backend)
        manifest = read_json(run / "manifest.json")
        self.assertEqual(manifest["status"], "complete")
        for name in (
            "faster-whisper",
            "stable-ts-whisperless",
            "ctranslate2",
            "huggingface-hub",
            "torchaudio",
            "onnxruntime",
        ):
            self.assertEqual(manifest["runtime"]["packages"][name], "controlled")
        self.assertIn("runtime_provenance.py", manifest["runtime"]["adapter_sha256"])
        self.assertIn("host-mounted", manifest["runtime"]["adapter_sha256_note"])


if __name__ == "__main__":
    unittest.main()
