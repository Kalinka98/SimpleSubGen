import ast
import os
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.artifacts import create_run, read_json, write_json
from benchmarks.baseline import execute, extract_clip
from benchmarks.inspection import probe_media
from core.languages import get_language
from core.models import Segment, SubtitleDocument, TranscriptionResult
from media.models import AudioTrack

ROOT = Path(__file__).resolve().parents[1]


def existing_class(path, name, namespace):
    """Load the actual production class without importing its optional ML dependencies."""
    tree = ast.parse((ROOT / path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, str(ROOT / path), "exec"), namespace)
    return namespace[name]


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        media = self.root / "media"
        media.mkdir()
        self.source = media / "episode.mkv"
        self.source.write_bytes(b"original source")
        self.events = []
        self.language = get_language("en")
        self.config = SimpleNamespace(
            whisper=SimpleNamespace(model="large-v3", device="cuda"),
            nllb=SimpleNamespace(model="facebook/nllb-200-distilled-600M"),
            languages=SimpleNamespace(targets=[get_language("en"), get_language("bg")],
                                      preferred_audio_languages=[get_language("en")]),
            output=SimpleNamespace(subtitle_suffix="ai"),
        )
        events, owner = self.events, self

        class Inspector:
            def inspect(self, source):
                events.append("inspect")
                return [AudioTrack(1, owner.language, "Original", "flac", 2, True)]

        class Selector:
            def select(self, tracks):
                events.append("select")
                return tracks[0]

            def score_audio(self, track):
                return 155

        class Extractor:
            def extract(self, source, track):
                events.append("extract")
                fd, name = tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                path = Path(name)
                path.write_bytes(b"original unenhanced audio")
                return path

            def extract_language_sample(self, audio):
                events.append("sample")
                directory = Path(tempfile.mkdtemp())
                sample = directory / "language.wav"
                sample.write_bytes(b"sample")
                return sample

            def cleanup(self, path):
                path = Path(path)
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)

        class Transcriber:
            def __enter__(self):
                events.append("whisper_load")
                return self

            def __exit__(self, *exc):
                events.append("whisper_unload")

            def detect_language(self, sample):
                events.append("detect")
                return get_language("en")

            def transcribe(self, audio, language=None):
                events.append("transcribe:" + language.iso639_1)
                return TranscriptionResult(get_language("en"), [Segment(.2, 1.4, " Hello world. ")])

        class Translator:
            def __enter__(self):
                events.append("nllb_load")
                return self

            def __exit__(self, *exc):
                events.append("nllb_unload")

            def translate(self, transcription, language):
                events.append("translate:" + language.iso639_1)
                return SubtitleDocument(language, [Segment(.2, 1.4, " Здравей, свят. ")])

        logger = SimpleNamespace(**{name: lambda *a: None
                                    for name in ("subtitle", "worker", "success", "error")})
        writer = existing_class("subtitles/writer.py", "SubtitleWriter", {
            "Path": Path, "SubtitleDocument": SubtitleDocument,
            "load_config": lambda: self.config, "logger": logger,
        })
        self.deps = SimpleNamespace(
            load_config=lambda: self.config, get_language=get_language, Segment=Segment,
            SubtitleDocument=SubtitleDocument, TranscriptionResult=TranscriptionResult,
            MediaInspector=Inspector, AudioSelector=Selector, AudioExtractor=Extractor,
            WhisperTranscriber=Transcriber, NLLBTranslator=Translator, SubtitleWriter=writer,
        )
        self.logger = logger

    def tearDown(self):
        self.temporary.cleanup()

    def prepare(self, mode="run", source=None):
        source = source or self.source
        run, _ = create_run(self.root / "state", source, mode)
        write_json(run / "request.json", {
            "schema_version": 1, "mode": mode, "source": str(source),
            "start": 0, "duration": None, "language": None, "targets": None,
        })
        return run

    def perform(self, run):
        with patch("benchmarks.baseline.probe_media", return_value={
            "error": None, "duration_seconds": 3, "streams": [],
        }):
            execute(run, self.deps)

    def test_adapter_matches_actual_worker_order_and_writer_bytes(self):
        from contextlib import ExitStack
        import gc
        import time

        queue = SimpleNamespace(complete=lambda _: None,
                                fail=lambda *args: self.fail(f"V1 failed: {args}"))
        namespace = vars(self.deps).copy()
        namespace.update(
            gc=gc, time=time, ExitStack=ExitStack, load_config=self.deps.load_config,
            logger=self.logger, SubtitleJob=object, QueueManager=object,
        )
        worker_class = existing_class("workers/worker.py", "Worker", namespace)
        worker_class(queue).process_job(SimpleNamespace(id=1, filepath=str(self.source)))
        expected_events = list(self.events)
        expected = {lang: self.source.with_suffix(f".ai.{lang}.srt").read_bytes()
                    for lang in ("en", "bg")}
        self.events.clear()
        run = self.prepare()
        self.perform(run)
        self.assertEqual(self.events, expected_events)
        for lang in ("en", "bg"):
            self.assertEqual((run / "subtitles" / f"sample.ai.{lang}.srt").read_bytes(), expected[lang])
            self.assertEqual(self.source.with_suffix(f".ai.{lang}.srt").read_bytes(), expected[lang])
        manifest = read_json(run / "manifest.json")
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(manifest["input"]["selected_stream_index"], 1)
        self.assertIn("workers/worker.py", manifest["runtime"]["source_sha256"])
        self.assertNotIn("word_timestamps", read_json(run / "transcript.json"))
        self.assertFalse((run / "scratch").exists())
        self.assertEqual(self.source.read_bytes(), b"original source")

    def test_missing_metadata_uses_existing_detection_path(self):
        self.language = None
        run = self.prepare()
        self.perform(run)
        self.assertEqual(self.events[:7], [
            "inspect", "select", "extract", "sample", "whisper_load", "detect", "transcribe:en",
        ])
        self.assertTrue(read_json(run / "manifest.json")["language_evidence"]["detection_performed"])
        self.assertFalse((run / "scratch").exists())

    def test_saved_corrected_transcript_translates_without_asr(self):
        source = self.root / "corrected.json"
        write_json(source, {
            "schema_version": 1, "kind": "transcript", "language": "en",
            "input_provenance": "manually_corrected", "segments": [
                {"start": .2, "end": 1.4, "text": "Hello world."}
            ],
        })
        run = self.prepare("translate", source)
        self.perform(run)
        self.assertEqual(self.events, ["nllb_load", "translate:bg", "nllb_unload"])
        artifact = read_json(run / "translation.bg.json")
        self.assertEqual(artifact["input_provenance"], "manually_corrected")
        self.assertEqual(len(artifact["source_transcript_sha256"]), 64)
        self.assertEqual(source.read_bytes(), (run / "source-transcript.json").read_bytes())

    def test_transcription_only_reuses_audio_without_translation(self):
        run = self.prepare("transcribe")
        self.perform(run)
        self.assertNotIn("nllb_load", self.events)
        self.assertNotIn("inspect", self.events)
        self.assertTrue((run / "transcript.json").exists())
        self.assertFalse((run / "translation.bg.json").exists())

    def test_failure_cleans_unreturned_extraction_temporary_files(self):
        class BrokenExtractor:
            def extract(self, *args):
                Path(tempfile.mkdtemp()).joinpath("leak.wav").write_bytes(b"partial")
                raise RuntimeError("Extraction failed before returning a path")

        self.deps.AudioExtractor = BrokenExtractor
        run = self.prepare()
        with self.assertRaisesRegex(RuntimeError, "before returning"):
            self.perform(run)
        self.assertFalse((run / "scratch").exists())
        self.assertEqual(read_json(run / "manifest.json")["status"], "failed")

    def test_translation_failure_preserves_successful_transcript(self):
        class BrokenTranslator:
            def __enter__(self):
                raise RuntimeError("Translation model unavailable")

        self.deps.NLLBTranslator = BrokenTranslator
        run = self.prepare()
        with self.assertRaisesRegex(RuntimeError, "Translation model unavailable"):
            self.perform(run)
        self.assertTrue((run / "transcript.json").exists())
        self.assertTrue((run / "subtitles" / "sample.ai.en.srt").exists())
        self.assertEqual(read_json(run / "manifest.json")["status"], "failed")


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class ClipIntegrationTests(unittest.TestCase):
    def test_stream_selection_native_pcm_and_exact_offset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            media, full, clip = root / "-source.mkv", root / "full.wav", root / "clip.wav"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                "sine=frequency=440:sample_rate=44100:duration=3", "-f", "lavfi", "-i",
                "sine=frequency=880:sample_rate=48000:duration=3", "-map", "0:a", "-map", "1:a",
                "-c:a", "pcm_s16le", str(media),
            ], check=True, capture_output=True, timeout=30)
            original = media.read_bytes()
            extract_clip(media, 1, full, 0, None)
            extract_clip(media, 1, clip, .543, .75)
            with wave.open(str(full), "rb") as decoded:
                decoded.setpos(round(.543 * decoded.getframerate()))
                expected = decoded.readframes(round(.75 * decoded.getframerate()))
            with wave.open(str(clip), "rb") as decoded:
                self.assertEqual(decoded.getframerate(), 48000)
                self.assertEqual(decoded.getnchannels(), 1)
                self.assertEqual(decoded.getsampwidth(), 2)
                self.assertEqual(decoded.readframes(decoded.getnframes()), expected)
            self.assertAlmostEqual(probe_media(clip)["duration_seconds"], .75, places=4)
            self.assertEqual(media.read_bytes(), original)

    def test_existing_extraction_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "same.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=0.1",
                            str(path)], check=True, capture_output=True, timeout=30)
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                extract_clip(path, 0, path, 0, None)
            self.assertEqual(path.read_bytes(), before)
