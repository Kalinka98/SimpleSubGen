import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from benchmarks.asr_backends import ASRBackend, _chunks, _json_native
from core.languages import get_language
from core.models import Segment, TranscriptionResult


class ASRBackendTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.inputs = self.root / "input"
        self.inputs.mkdir()
        self.audio = self.inputs / "audio.wav"
        self.audio.write_bytes(b"original audio must remain unchanged")
        self.model_path = self.root / "model"
        self.model_path.mkdir()
        self.scratch = self.root / "scratch"
        self.request = {"scratch_dir": str(self.scratch), "chunk_seconds": 30}

    def tearDown(self):
        self.temporary.cleanup()

    def fake_ffmpeg(self, command, **kwargs):
        self.assertEqual(command[:5], ["ffmpeg", "-nostdin", "-v", "error", "-n"])
        self.assertIn(str(self.audio), command)
        Path(command[-1]).write_bytes(b"bounded derived chunk")

    def nemo_modules(self, model):
        asr = ModuleType("nemo.collections.asr")
        calls = []

        def restore(**kwargs):
            calls.append(kwargs)
            return model

        asr.models = SimpleNamespace(ASRModel=SimpleNamespace(restore_from=restore))
        nemo, collections = ModuleType("nemo"), ModuleType("nemo.collections")
        nemo.collections, collections.asr = collections, asr
        return {"nemo": nemo, "nemo.collections": collections, "nemo.collections.asr": asr}, calls

    def test_import_does_not_import_inference_dependencies(self):
        process = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import benchmarks.asr_backends; "
                    "assert not ({'torch', 'transformers', 'nemo', 'qwen_asr'} & set(sys.modules))"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(process.returncode, 0, process.stderr)

    def test_only_local_models_and_bounded_chunks_accepted(self):
        with self.assertRaises(FileNotFoundError):
            ASRBackend("qwen-asr", Path("Qwen/Qwen3-ASR-1.7B"), self.request)
        for seconds in (0, -1, 31, float("inf"), float("nan")):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                ASRBackend("qwen-asr", self.model_path, {"chunk_seconds": seconds})

    def test_whisper_calls_v1_on_original_audio_with_explicit_local_model(self):
        events = []
        config = SimpleNamespace(whisper=SimpleNamespace(model="remote", device="cpu"))

        class Whisper:
            def __init__(self):
                self._model = SimpleNamespace(config=config)

            def __enter__(self):
                events.append("load")
                return self

            def __exit__(self, *args):
                events.append("unload")

            def transcribe(inner, path, language):
                self.assertEqual(path, self.audio)
                self.assertEqual(language, get_language("it"))
                events.append("transcribe")
                return TranscriptionResult(get_language("it"), [Segment(0.3, 0.3, " Antonio ")])

        deps = SimpleNamespace(WhisperTranscriber=Whisper, get_language=get_language)
        backend = ASRBackend("whisper", self.model_path, self.request)
        with patch("benchmarks.baseline._components", return_value=deps):
            backend.load()
            backend.load()
            result = backend.transcribe(self.audio, "it", 1)
            backend.close()
            backend.close()
        self.assertEqual(events, ["load", "transcribe", "unload"])
        self.assertEqual(config.whisper.model, str(self.model_path))
        self.assertEqual(config.whisper.device, "cuda")
        self.assertEqual(result["segments"], [{"start": 0.3, "end": 0.3, "text": " Antonio "}])
        self.assertIsNone(result["native_evidence"]["confidence"])
        self.assertFalse(self.scratch.exists())

    def test_parakeet_offsets_native_timing_preserves_raw_and_decoder_score(self):
        calls = []
        checkpoint = self.model_path / "parakeet.nemo"
        checkpoint.write_bytes(b"checkpoint")

        class NeMo:
            def eval(self):
                calls.append("eval")

            def transcribe(inner, audio, **kwargs):
                calls.append(kwargs)
                self.assertTrue(Path(audio[0]).exists())
                hypothesis = SimpleNamespace(
                    text="Ciao.",
                    score=-2.0,
                    word_confidence=[0.8],
                    timestamp={
                        "word": [{"start": 0.2, "end": 0.5, "word": "Ciao."}],
                        "segment": [{"start": 0.2, "end": 0.5, "segment": "Ciao."}],
                    },
                )
                return ([hypothesis], None)

        modules, restore = self.nemo_modules(NeMo())
        backend = ASRBackend("parakeet", self.model_path, self.request)
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {}, clear=False):
            backend.load()
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            with patch("benchmarks.asr_backends.subprocess.run", side_effect=self.fake_ffmpeg):
                result = backend.transcribe(self.audio, "it", 31)
            backend.close()
        self.assertEqual(restore, [{"restore_path": str(checkpoint), "map_location": "cuda"}])
        self.assertTrue(calls[1]["timestamps"])
        self.assertTrue(calls[1]["return_hypotheses"])
        self.assertEqual(result["segments"][1]["start"], 30.2)
        self.assertEqual(result["native_evidence"]["word_timestamps"][1]["end"], 30.5)
        self.assertEqual(result["raw"]["chunks"][0]["result"]["decoder_score"], -2)
        self.assertEqual(result["text"], "Ciao. Ciao.")
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.assertEqual(self.audio.read_bytes(), b"original audio must remain unchanged")
        json.dumps(result, allow_nan=False)

    def test_parakeet_missing_native_evidence_stays_unavailable(self):
        (self.model_path / "model.nemo").write_bytes(b"checkpoint")
        model = SimpleNamespace(
            eval=lambda: None,
            transcribe=lambda *a, **kw: [SimpleNamespace(text="Ciao.")],
        )
        modules, _ = self.nemo_modules(model)
        backend = ASRBackend("parakeet", self.model_path, self.request)
        with patch.dict(sys.modules, modules):
            backend.load()
        with patch("benchmarks.asr_backends.subprocess.run", side_effect=self.fake_ffmpeg):
            result = backend.transcribe(self.audio, "it", 1)
        self.assertEqual(result["segments"], [])
        self.assertIsNone(result["native_evidence"]["word_timestamps"])
        self.assertIsNone(result["native_evidence"]["confidence"])

    def test_qwen_uses_native_language_name_and_does_not_invent_timestamps(self):
        calls, loads = [], []

        class Qwen:
            @classmethod
            def from_pretrained(cls, path, **kwargs):
                loads.append((path, kwargs))
                wrapper = cls()
                wrapper.model = SimpleNamespace(dtype="float16", parameters=lambda: iter([]))
                return wrapper

            def transcribe(inner, **kwargs):
                calls.append(kwargs)
                return [SimpleNamespace(text="Ciao.", language="Italian")]

        qwen = ModuleType("qwen_asr")
        qwen.Qwen3ASRModel = Qwen
        torch = ModuleType("torch")
        torch.float16 = "float16"
        torch.cuda = SimpleNamespace(is_available=lambda: False)
        backend = ASRBackend("qwen-asr", self.model_path, self.request)
        with patch.dict(sys.modules, {"qwen_asr": qwen, "torch": torch}):
            backend.load()
            self.assertEqual(backend.observed_settings["model_dtype"], "float16")
            with patch("benchmarks.asr_backends.subprocess.run", side_effect=self.fake_ffmpeg):
                result = backend.transcribe(self.audio, "it", 31)
            backend.close()
        self.assertTrue(loads[0][1]["local_files_only"])
        self.assertEqual(loads[0][1]["max_inference_batch_size"], 1)
        self.assertEqual(calls[0]["language"], "Italian")
        self.assertFalse(calls[0]["return_time_stamps"])
        self.assertEqual(result["segments"], [])
        self.assertEqual(result["text"], "Ciao. Ciao.")
        self.assertIsNone(result["native_evidence"]["confidence"])
        self.assertIsNone(result["native_evidence"]["word_timestamps"])
        self.assertEqual(list(self.scratch.iterdir()), [])
        json.dumps(result, allow_nan=False)

    def test_unsupported_language_is_explicit_and_does_not_decode_audio(self):
        for backend_name, language in (("qwen-asr", "bg"), ("parakeet", "ja")):
            backend = ASRBackend(backend_name, self.model_path, self.request)
            backend.model = object()
            with patch("benchmarks.asr_backends.subprocess.run") as ffmpeg:
                with self.assertRaisesRegex(ValueError, "does not document support"):
                    backend.transcribe(self.audio, language, 1)
                ffmpeg.assert_not_called()

    def test_failed_inference_cleans_derived_audio_and_preserves_original(self):
        backend = ASRBackend("qwen-asr", self.model_path, self.request)

        def fail(**kwargs):
            raise RuntimeError("candidate failed")

        backend.model = SimpleNamespace(transcribe=fail)
        with (
            patch("benchmarks.asr_backends.subprocess.run", side_effect=self.fake_ffmpeg),
            self.assertRaisesRegex(RuntimeError, "candidate failed"),
        ):
            backend.transcribe(self.audio, "it", 60)
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.assertEqual(self.audio.read_bytes(), b"original audio must remain unchanged")

    def test_decoder_failure_cleans_temporary_directory(self):
        with (
            patch("benchmarks.asr_backends.subprocess.run", side_effect=RuntimeError("decode")),
            self.assertRaisesRegex(RuntimeError, "decode"),
        ):
            list(_chunks(self.audio, 1, 30, self.scratch))
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_nonfinite_native_numbers_remain_json_serializable(self):
        self.assertEqual(
            _json_native({"score": float("nan"), "values": [float("inf"), 0.5]}),
            {"score": None, "values": [None, 0.5]},
        )

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is unavailable")
    def test_real_ffmpeg_chunks_retain_bounded_duration_and_mono_16k(self):
        with wave.open(str(self.audio), "wb") as handle:
            handle.setnchannels(2)
            handle.setsampwidth(2)
            handle.setframerate(48000)
            handle.writeframes(b"\x00\x00\x00\x00" * 110400)
        identities = []
        for path, identity in _chunks(self.audio, 2.3, 1, self.scratch):
            with wave.open(str(path), "rb") as handle:
                self.assertEqual(handle.getnchannels(), 1)
                self.assertEqual(handle.getframerate(), 16000)
                self.assertLessEqual(handle.getnframes(), 16000)
                self.assertAlmostEqual(
                    handle.getnframes() / 16000, identity["duration_seconds"], places=4
                )
            identities.append(identity)
        self.assertEqual([item["offset_seconds"] for item in identities], [0, 1, 2])
        self.assertEqual(list(self.scratch.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
