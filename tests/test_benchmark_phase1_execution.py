import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.__main__ import main
from benchmarks.artifacts import create_run, read_json, sha256_file, write_json
from benchmarks.av_backend import messages_for
from benchmarks.experiments import execute, model_identity
from benchmarks.runner import run_experiment
from benchmarks.telemetry import stop_process, supervise
from benchmarks.translation_backends import TranslationBackend, parse_context_output


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "weights.safetensors").write_bytes(b"controlled model identity")
        (self.root / "inputs").mkdir()
        self.source = self.root / "inputs" / "source.json"
        write_json(
            self.source,
            {
                "schema_version": 1,
                "kind": "transcript",
                "language": "it",
                "input_provenance": "asr_v1",
                "segments": [
                    {"start": 0, "end": 1, "text": "Antonio."},
                    {"start": 1, "end": 2, "text": "Non aspettare."},
                ],
            },
        )
        self.spec = {
            "task": "translate",
            "backend": "nllb",
            "model_path": str(self.model),
            "strategy": "sentences",
            "route": "direct",
            "targets": ["en", "bg"],
            "max_chars": 1200,
            "block_seconds": 45,
            "gap_seconds": 1.5,
            "context_units": 1,
            "max_new_tokens": 512,
            "nllb_max_length": 512,
        }

    def tearDown(self):
        self.temporary.cleanup()

    def prepare(self, source=None, spec=None):
        source = source or self.source
        spec = spec or self.spec
        run, _ = create_run(self.root / "output", source, "experiment-" + spec["task"])
        write_json(
            run / "request.json", {"schema_version": 1, "source": str(source), "experiment": spec}
        )
        return run

    def test_independent_translation_keeps_failed_raw_mapping_and_source(self):
        calls = []

        class Backend:
            def __init__(self, *args):
                pass

            def load(self):
                calls.append("load")

            def close(self):
                calls.append("close")

            def translate(self, unit, source, target):
                calls.append((unit["unit_id"], source, target))
                return {
                    "raw_output": json.dumps({"unit_id": "wrong", "source_ids": [], "text": "bad"}),
                    "generation": {"output_tokens": 8},
                }

        spec = {**self.spec, "backend": "eurollm", "strategy": "context"}
        run = self.prepare(spec=spec)
        before = self.source.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "translation units failed"):
            execute(run, translation_factory=Backend)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(calls[0], "load")
        self.assertEqual(calls[-1], "close")
        output = read_json(run / "translation.en.json")
        self.assertIn('"wrong"', output["units"][0]["raw_output"])
        self.assertIn("mapping", output["units"][0]["error"])
        self.assertNotIn("segments", output)
        self.assertFalse((run / "scratch").exists())
        self.assertEqual(read_json(run / "manifest.json")["status"], "failed")

    def test_pivot_consumes_frozen_english_and_retains_original_source_ids(self):
        calls = []

        class Backend:
            def __init__(self, *args):
                pass

            def load(self):
                pass

            def close(self):
                pass

            def translate(self, unit, source, target):
                calls.append((source, target, unit["text"]))
                return {
                    "raw_output": "English " + unit["text"] if target == "en" else "Български",
                    "generation": None,
                }

        run = self.prepare(spec={**self.spec, "route": "via-en"})
        execute(run, translation_factory=Backend)
        self.assertEqual([c[1] for c in calls], ["en", "en", "bg", "bg"])
        self.assertEqual(calls[2], ("en", "bg", "English Antonio."))
        bg = read_json(run / "translation.bg.json")
        self.assertEqual(bg["pivot_artifact_sha256"], sha256_file(run / "translation.en.json"))
        self.assertEqual(bg["units"][0]["source_ids"], ["s000001"])
        self.assertEqual(bg["units"][0]["source_text"], "Antonio.")

    def test_raw_qwen_text_reuses_recorded_chunk_coverage_without_inventing_asr_segments(self):
        write_json(self.source, {"schema_version": 1, "kind": "transcript", "language": "it",
            "input_provenance": "asr_experimental", "segments": [], "text": "Antonio.",
            "raw": {"chunks": [{"offset_seconds": 0, "duration_seconds": 30,
                                  "result": {"text": "Antonio."}}]}})
        class Backend:
            def __init__(self, *args): pass
            def load(self): pass
            def close(self): pass
            def translate(self, unit, source, target):
                return {"raw_output": "Antonio", "generation": None}
        run = self.prepare()
        execute(run, translation_factory=Backend)
        self.assertEqual(read_json(run / "source-transcript.json")["segments"], [])
        self.assertIn("chunk coverage", read_json(run / "manifest.json")["source_unit_note"])
        self.assertEqual(read_json(run / "translation.en.json")["units"][0]["source_ids"], ["s000001"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_bounded_av_preparation_on_synthetic_multistream_media(self):
        from benchmarks.inspection import probe_media
        media = self.root / "inputs" / "scene.avi"
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "lavfi", "-i",
            "color=c=black:s=640x360:r=4:d=3", "-f", "lavfi", "-i",
            "sine=frequency=440:duration=3", "-f", "lavfi", "-i",
            "sine=frequency=880:duration=3", "-map", "0:v", "-map", "1:a", "-map", "2:a",
            "-c:v", "mpeg4", "-c:a", "pcm_s16le", str(media),
        ], check=True, capture_output=True)
        original = sha256_file(media)
        observed = {}
        class Backend:
            def __init__(self, *args): pass
            def load(self): pass
            def close(self): pass
            def recognize(self, audio, video, candidate):
                with wave.open(str(audio)) as wav:
                    observed["audio_duration"] = wav.getnframes() / wav.getframerate()
                observed["video"] = probe_media(video)
                observed["candidate"] = candidate
                return {"text": "controlled candidate", "segments": []}
        spec = {"task": "av", "backend": "omni", "model_path": str(self.model),
                "av_mode": "recognize-av", "language": "it", "start": .5, "duration": 2,
                "stream_index": 2, "max_new_tokens": 64}
        run = self.prepare(media, spec)
        execute(run, av_factory=Backend)
        self.assertEqual(sha256_file(media), original)
        self.assertAlmostEqual(observed["audio_duration"], 2, places=3)
        self.assertIsNone(observed["candidate"])
        stream = observed["video"]["streams"][0]
        self.assertLessEqual(max(stream["width"], stream["height"]), 448)
        self.assertEqual(stream["avg_frame_rate"], "1/1")
        self.assertFalse((run / "scratch").exists())
        manifest = read_json(run / "manifest.json")
        self.assertEqual(manifest["input"]["selected_stream_index"], 2)
        command = manifest["audio_extraction_command"]
        self.assertEqual(command[command.index("-map") + 1], "0:2")

    def test_asr_reuses_same_audio_without_copying_and_keeps_missing_native_times(self):
        audio = self.root / "inputs" / "audio.wav"
        audio.write_bytes(b"controlled audio")
        before = audio.stat()
        spec = {
            "task": "asr",
            "backend": "qwen-asr",
            "model_path": str(self.model),
            "language": "it",
            "source_offset": 180,
            "chunk_seconds": 30,
        }
        run = self.prepare(audio, spec)
        calls = []

        class Backend:
            def __init__(self, *args):
                pass

            def load(self):
                pass

            def close(self):
                pass

            def transcribe(self, path, language, duration):
                calls.append((path, language, duration))
                return {
                    "language": "it",
                    "text": "Antonio",
                    "segments": [],
                    "native_evidence": {"word_timestamps": None, "confidence": None},
                }

        with (
            patch(
                "benchmarks.experiments.probe_media",
                return_value={
                    "error": None,
                    "duration_seconds": 60,
                    "streams": [{"codec_type": "audio"}],
                },
            ),
            patch(
                "benchmarks.experiments.shutil.copyfile",
                side_effect=AssertionError("no audio copy"),
            ),
        ):
            execute(run, asr_factory=Backend)
        self.assertEqual(calls, [(audio, "it", 60)])
        self.assertEqual(audio.stat().st_ino, before.st_ino)
        self.assertEqual(audio.stat().st_mtime_ns, before.st_mtime_ns)
        self.assertFalse((run / "audio.wav").exists())
        value = read_json(run / "transcript.json")
        self.assertEqual(value["segments"], [])
        self.assertEqual(value["source_offset_seconds"], 180)

    def test_unsupported_asr_does_not_load_model(self):
        spec = {
            "task": "asr",
            "backend": "qwen-asr",
            "model_path": str(self.model),
            "language": "bg",
        }
        run = self.prepare(spec=spec)
        factory = unittest.mock.Mock()
        with self.assertRaisesRegex(ValueError, "Unsupported documented language"):
            execute(run, asr_factory=factory)
        factory.assert_not_called()

    def test_asr_origin_checks_audio_hash_and_preserves_original_media_lineage(self):
        audio = self.root / "inputs" / "origin.wav"
        audio.write_bytes(b"saved audio fixture")
        origin = self.root / "inputs" / "origin-manifest.json"
        origin_record = {"schema_version": 1, "kind": "run", "input": {
            "sha256": "b" * 64, "selected_stream_index": 1, "clip_start_seconds": 180},
            "audio": {"sha256": sha256_file(audio), "source_offset_seconds": 180},
            "artifacts": {"transcript": "/unmounted/transcript.json"}}
        write_json(origin, origin_record)
        spec = {"task": "asr", "backend": "qwen-asr", "model_path": str(self.model),
                "language": "it", "source_offset": 180, "origin_manifest": str(origin)}
        class Backend:
            def __init__(self, *args): pass
            def load(self): pass
            def close(self): pass
            def transcribe(self, *args):
                return {"language": "it", "text": "Antonio.", "segments": []}
        probe = {"error": None, "duration_seconds": 60, "streams": [{"codec_type": "audio"}]}
        with patch("benchmarks.experiments.probe_media", return_value=probe):
            run = self.prepare(audio, spec)
            execute(run, asr_factory=Backend)
        result = read_json(run / "transcript.json")
        self.assertEqual(result["input_identity"]["sha256"], sha256_file(audio))
        self.assertEqual(result["media_identity"]["sha256"], "b" * 64)
        self.assertEqual(result["media_identity"]["clip_duration_seconds"], 60)
        self.assertEqual(result["segments"], [])
        origin_record["audio"]["sha256"] = "c" * 64
        write_json(origin, origin_record)
        factory = unittest.mock.Mock()
        with (patch("benchmarks.experiments.probe_media", return_value=probe),
              self.assertRaisesRegex(ValueError, "exact extracted audio")):
            execute(self.prepare(audio, spec), asr_factory=factory)
        factory.assert_not_called()

    def test_av_untimed_candidate_requires_exact_whole_clip_with_verified_lineage(self):
        media = self.root / "inputs" / "bounded.avi"
        media.write_bytes(b"bounded media identity")
        candidate_path = self.root / "inputs" / "candidate.json"
        write_json(candidate_path, {"schema_version": 1, "kind": "transcript", "language": "it",
            "input_provenance": "asr_experimental", "segments": [], "text": "Ciao Antonio.",
            "input_identity": {"sha256": "audio"}, "source_offset_seconds": 180,
            "media_identity": {"sha256": sha256_file(media), "selected_stream_index": 1,
                               "clip_start_seconds": 180, "clip_duration_seconds": 15}})
        spec = {"task": "av", "backend": "omni", "model_path": str(self.model), "language": "it",
                "start": 180, "duration": 15, "stream_index": 1, "av_mode": "verify-av",
                "candidate": str(candidate_path), "max_new_tokens": 64}
        observed = []
        class Backend:
            def __init__(self, *args): pass
            def load(self): pass
            def close(self): pass
            def recognize(self, audio, video, candidate):
                observed.append(candidate)
                prompt = messages_for(audio, video, candidate, "Italian")[-1]["content"][-1]["text"]
                self_outer.assertIn("Ciao Antonio.", prompt)
                return {"text": "unverified model opinion", "segments": []}
        self_outer = self
        probe = {"error": None, "duration_seconds": 600, "streams": [
            {"index": 0, "codec_type": "video"}, {"index": 1, "codec_type": "audio"}]}
        def extract(source, index, destination, start, duration):
            destination.write_bytes(b"bounded PCM fixture")
            return ["controlled extraction"]
        def render(command, **kwargs):
            Path(command[-1]).write_bytes(b"bounded video fixture")
        with (patch("benchmarks.experiments.probe_media", return_value=probe),
              patch("benchmarks.experiments.extract_clip", side_effect=extract),
              patch("subprocess.run", side_effect=render)):
            run = self.prepare(media, spec)
            execute(run, av_factory=Backend)
        self.assertEqual(observed[0]["segments"], [])
        self.assertIn("no timing inferred", read_json(run / "manifest.json")["candidate"]["boundary_note"])
        with (patch("benchmarks.experiments.probe_media", return_value=probe),
              patch("benchmarks.experiments.extract_clip") as extraction,
              self.assertRaisesRegex(ValueError, "exact whole-clip")):
            execute(self.prepare(media, {**spec, "duration": 10}), av_factory=Backend)
        extraction.assert_not_called()

    def test_reference_and_manual_candidate_are_rejected(self):
        write_json(
            self.source,
            {"schema_version": 1, "kind": "reference", "language": "it", "segments": []},
        )
        run = self.prepare()
        with self.assertRaisesRegex(ValueError, "never an evaluation reference"):
            execute(run, translation_factory=unittest.mock.Mock())
        from benchmarks.experiments import _read_source

        write_json(
            self.source,
            {
                "schema_version": 1,
                "kind": "transcript",
                "language": "it",
                "input_provenance": "manually_corrected",
                "segments": [],
            },
        )
        with self.assertRaisesRegex(ValueError, "provenance"):
            _read_source(self.source, candidate=True)

    def test_cli_rejects_reference_ingress_and_unsupported_context(self):
        for command in ("experiment-asr", "experiment-av", "experiment-translate"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main([command, "--reference", "/evaluation/secret.json"])
        with contextlib.redirect_stderr(io.StringIO()):
            result = main(
                [
                    "experiment-translate",
                    "--backend",
                    "nllb",
                    "--strategy",
                    "context",
                    "--transcript",
                    str(self.source),
                    "--model-path",
                    str(self.model),
                ]
            )
        self.assertEqual(result, 2)

    def test_imports_stay_lightweight(self):
        script = (
            "import sys; import benchmarks.__main__, benchmarks.experiments, "
            "benchmarks.av_backend, benchmarks.assets; "
            "assert not {'torch','transformers','nemo','qwen_asr','main','cli'} & sys.modules.keys()"
        )
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_model_identity_checks_prepared_files_and_revisions(self):
        from benchmarks.assets import prepare

        destination = self.root / "prepared"

        def download(*args, **kwargs):
            self.assertEqual(kwargs["revision"], "a" * 40)
            destination.mkdir()
            (destination / "model.safetensors").write_bytes(b"immutable weights")

        api = SimpleNamespace(model_info=lambda *a, **k: SimpleNamespace(sha="a" * 40))
        with patch.dict(
            sys.modules,
            {
                "huggingface_hub": SimpleNamespace(
                    HfApi=lambda: api,
                    snapshot_download=download,
                )
            },
        ):
            prepare("nllb", destination, "main")
            with self.assertRaises(FileExistsError):
                prepare("nllb", destination, "main")
        self.assertEqual(model_identity(destination, "nllb")["revision"], "a" * 40)
        (destination / "model.safetensors").write_bytes(b"changed weights")
        with self.assertRaisesRegex(ValueError, "differ"):
            model_identity(destination, "nllb")

    def test_saved_translation_json_can_share_application_storage_with_outputs(self):
        original = self.source.read_bytes()
        run, manifest = create_run(self.source.parent / "runs", self.source, "experiment-translate")
        self.assertEqual(manifest["status"], "pending")
        self.assertTrue(run.is_dir())
        self.assertEqual(self.source.read_bytes(), original)

    def test_unreadable_experiment_evaluation_returns_failure(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["experiment-evaluate", "--run", str(self.root / "absent")]), 1)

    def test_default_output_storage_is_separated_by_inference_task(self):
        run = self.prepare()
        manifest = read_json(run / "manifest.json")
        manifest["status"] = "complete"
        write_json(run / "manifest.json", manifest)
        for task, backend, arguments in [
            ("translate", "nllb", ["--transcript", str(self.source)]),
            ("asr", "qwen-asr", ["--audio", str(self.source), "--language", "it"]),
            ("av", "omni", ["--file", str(self.source), "--language", "it", "--start", "0",
                            "--duration", "2", "--stream-index", "1", "--av-mode", "recognize-av"]),
        ]:
            with (
                patch("benchmarks.experiment_cli.run_experiment", return_value=run) as launch,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(main([f"experiment-{task}", "--backend", backend,
                                       "--model-path", str(self.model), *arguments]), 0)
            self.assertEqual(launch.call_args.args[2], Path("data/benchmarks/phase1") / task)

    def test_experimental_runner_requires_network_namespace_before_loading(self):
        with (
            patch("benchmarks.runner.socket.if_nameindex", return_value=[(1, "lo"), (2, "eth0")]),
            patch("benchmarks.runner.subprocess.Popen") as launch,
        ):
            run = run_experiment(self.source, "experiment-translate", self.root / "storage",
                                 experiment=self.spec, min_available_ram_mib=0, min_free_disk_gib=0)
        launch.assert_not_called()
        manifest = read_json(run / "manifest.json")
        self.assertEqual(manifest["status"], "failed")
        self.assertIn("network namespace", manifest["error"])
        self.assertFalse(manifest["execution"]["network_sandbox"])

    def test_strict_json_and_audio_video_inputs(self):
        unit = {"unit_id": "u1", "source_ids": ["s1"]}
        for value in [
            '{"unit_id":"u1","source_ids":["s1","s1"],"text":"x"}',
            "```json\n{}\n```",
            '{"unit_id":"u1","source_ids":["s1"],"text":2}',
        ]:
            with self.assertRaises(ValueError):
                parse_context_output(value, unit)
        audio, video = Path("/readonly/audio.wav"), Path("/readonly/video.mp4")
        messages = messages_for(audio, video, None, "Italian")
        self.assertEqual(messages[1]["content"][0], {"type": "audio", "audio": str(audio)})
        self.assertEqual(messages[1]["content"][1]["fps"], 1.0)

    def test_av_verification_rejects_unrelated_stream_or_uncovered_candidate_before_extraction(
        self,
    ):
        media = self.root / "inputs" / "episode.avi"
        media.write_bytes(b"bounded video fixture identity")
        original_hash = sha256_file(media)
        probe = {
            "error": None,
            "duration_seconds": 600,
            "streams": [{"index": 0, "codec_type": "video"}, {"index": 1, "codec_type": "audio"}],
        }
        variants = (
            (
                {
                    "sha256": "unrelated",
                    "selected_stream_index": 1,
                    "clip_start_seconds": 180,
                    "clip_duration_seconds": 60,
                },
                "matching original-media",
            ),
            (
                {
                    "sha256": original_hash,
                    "selected_stream_index": 2,
                    "clip_start_seconds": 180,
                    "clip_duration_seconds": 60,
                },
                "different or unknown",
            ),
            (
                {
                    "sha256": original_hash,
                    "selected_stream_index": 1,
                    "clip_start_seconds": 200,
                    "clip_duration_seconds": 60,
                },
                "does not cover",
            ),
            (
                {
                    "sha256": original_hash,
                    "selected_stream_index": 1,
                    "clip_start_seconds": 180,
                    "clip_duration_seconds": 5,
                },
                "does not cover",
            ),
        )
        for identity, expected in variants:
            with self.subTest(expected=expected, identity=identity):
                candidate = self.root / "inputs" / "candidate.json"
                write_json(candidate, {**read_json(self.source), "input_identity": identity})
                candidate_before = candidate.read_bytes()
                spec = {
                    "task": "av",
                    "backend": "omni",
                    "model_path": str(self.model),
                    "av_mode": "verify-av",
                    "candidate": str(candidate),
                    "language": "it",
                    "start": 180,
                    "duration": 15,
                    "stream_index": 1,
                }
                run = self.prepare(media, spec)
                factory = unittest.mock.Mock()
                with (
                    patch("benchmarks.experiments.probe_media", return_value=probe),
                    patch("benchmarks.experiments.extract_clip") as extract,
                    self.assertRaisesRegex(ValueError, expected),
                ):
                    execute(run, av_factory=factory)
                extract.assert_not_called()
                factory.assert_not_called()
                self.assertEqual(read_json(run / "manifest.json")["status"], "failed")
                self.assertEqual(candidate.read_bytes(), candidate_before)
                self.assertFalse((run / "scratch").exists())

    def test_av_verification_selects_native_source_interval_and_keeps_candidate_unchanged(self):
        media = self.root / "inputs" / "episode.avi"
        media.write_bytes(b"bounded video fixture identity")
        candidate = self.root / "inputs" / "candidate.json"
        write_json(
            candidate,
            {
                **read_json(self.source),
                "input_identity": {
                    "sha256": sha256_file(media),
                    "selected_stream_index": 1,
                    "clip_start_seconds": 180,
                    "clip_duration_seconds": 60,
                },
                "segments": [
                    {"start": 0, "end": 1, "text": "Outside earlier."},
                    {"start": 9, "end": 12, "text": "Crosses left boundary."},
                    {"start": 12, "end": 18, "text": "Selected dialogue."},
                    {"start": 25, "end": 28, "text": "Outside later."},
                ],
            },
        )
        candidate_before = candidate.read_bytes()
        spec = {
            "task": "av",
            "backend": "omni",
            "model_path": str(self.model),
            "av_mode": "verify-av",
            "candidate": str(candidate),
            "language": "it",
            "start": 190,
            "duration": 10,
            "stream_index": 1,
        }
        run = self.prepare(media, spec)
        received = []

        class Backend:
            def __init__(self, *args):
                pass

            def load(self):
                pass

            def close(self):
                pass

            def recognize(self, audio, video, selected):
                received.append(selected)
                return {"text": "Unverified model assessment", "segments": []}

        def extraction(source, index, destination, start, duration):
            destination.write_bytes(b"bounded extracted audio")
            return ["controlled extraction"]

        def render_video(command, **kwargs):
            Path(command[-1]).write_bytes(b"bounded silent video")
            return SimpleNamespace(returncode=0)

        with (
            patch(
                "benchmarks.experiments.probe_media",
                return_value={
                    "error": None,
                    "duration_seconds": 600,
                    "streams": [
                        {"index": 0, "codec_type": "video"},
                        {"index": 1, "codec_type": "audio"},
                    ],
                },
            ),
            patch("benchmarks.experiments.extract_clip", side_effect=extraction),
            patch("subprocess.run", side_effect=render_video),
        ):
            execute(run, av_factory=Backend)
        self.assertEqual(
            [segment["text"] for segment in received[0]["segments"]],
            ["Crosses left boundary.", "Selected dialogue."],
        )
        self.assertEqual(candidate.read_bytes(), candidate_before)
        self.assertEqual(
            read_json(run / "manifest.json")["candidate"]["selected_source_segments"], 2
        )
        self.assertFalse((run / "scratch").exists())

    def test_vram_reserve_stops_only_benchmark_group(self):
        benchmark = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
        )
        unrelated = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
        )

        def telemetry(arguments, **kwargs):
            return {
                "returncode": 0,
                "error": None,
                "stdout": "11000, 1000\n"
                if "--query-gpu=memory.used,memory.free" in arguments
                else "",
            }

        try:
            with patch("benchmarks.telemetry.command", side_effect=telemetry):
                metrics = supervise(benchmark, self.root, 0, 0, min_free_vram_mib=2048)
            self.assertIn("GPU free memory", metrics["guard_error"])
            self.assertIsNotNone(benchmark.poll())
            self.assertIsNone(unrelated.poll())
            self.assertEqual(metrics["minimum_device_free_memory_mib"], 1000)
        finally:
            stop_process(benchmark)
            stop_process(unrelated)

    def test_vram_reserve_fails_closed_when_telemetry_is_unavailable(self):
        benchmark = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
        )
        try:
            with patch(
                "benchmarks.telemetry.command",
                return_value={
                    "returncode": 1,
                    "stdout": "",
                    "error": "NVML inaccessible",
                },
            ):
                metrics = supervise(benchmark, self.root, 0, 0, min_free_vram_mib=2048)
            self.assertIn("telemetry unavailable", metrics["guard_error"])
            self.assertIsNone(metrics["peak_process_gpu_memory_mib"])
            self.assertIsNotNone(benchmark.poll())
        finally:
            stop_process(benchmark)


class NativeFormatTests(unittest.TestCase):
    class Tokens(list):
        @property
        def shape(self):
            return (1, len(self))

    class Batch(dict):
        def to(self, device):
            return self

    def backend(self, name):
        backend = TranslationBackend(
            name, Path("/local"), {"strategy": "sentences", "max_new_tokens": 4}
        )
        backend.model = SimpleNamespace(
            device="cuda", config=SimpleNamespace(max_position_embeddings=4096)
        )
        backend.model.generate = unittest.mock.Mock(return_value=[self.Tokens([0, 1, 2, 2, 2])])
        backend.tokenizer = SimpleNamespace(
            eos_token_id=9, decode=lambda *a, **k: "raw", convert_tokens_to_ids=lambda *a: 7
        )
        return backend

    def test_nllb_native_limit_evidence_and_no_input_truncation(self):
        backend = self.backend("nllb")
        tokenizer = unittest.mock.Mock(return_value=self.Batch(input_ids=self.Tokens([8, 8])))
        tokenizer.convert_tokens_to_ids.return_value = 7
        tokenizer.decode.return_value = "Wait " * 4
        tokenizer.eos_token_id = 9
        backend.tokenizer = tokenizer
        backend.request["nllb_max_length"] = 5
        with patch.dict(
            sys.modules, {"torch": SimpleNamespace(inference_mode=contextlib.nullcontext)}
        ):
            result = backend.translate({"text": "Aspettare."}, "it", "en")
        self.assertFalse(tokenizer.call_args.kwargs["truncation"])
        self.assertEqual(backend.model.generate.call_args.kwargs["max_length"], 5)
        self.assertEqual(result["generation"]["output_sequence_tokens"], 5)
        self.assertEqual(result["generation"]["output_tokens"], 4)
        self.assertEqual(result["generation"]["input_token_limit"], 512)
        self.assertFalse(result["generation"]["input_truncation_requested"])

    def test_translategemma_uses_native_single_translation_content(self):
        backend = self.backend("translategemma")
        backend.processor = SimpleNamespace(
            apply_chat_template=unittest.mock.Mock(
                return_value=self.Batch(input_ids=self.Tokens([8, 8]))
            )
        )
        with patch.dict(
            sys.modules, {"torch": SimpleNamespace(inference_mode=contextlib.nullcontext)}
        ):
            backend.translate({"text": "Antonio."}, "it", "en")
        messages = backend.processor.apply_chat_template.call_args.args[0]
        self.assertEqual(
            messages,
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "source_lang_code": "it",
                            "target_lang_code": "en",
                            "text": "Antonio.",
                        }
                    ],
                }
            ],
        )

    def test_oversized_native_inputs_fail_before_generation_in_all_translation_backends(self):
        for name, length in (("nllb", 513), ("translategemma", 2049), ("eurollm", 4093)):
            with self.subTest(backend=name):
                backend = self.backend(name)
                batch = self.Batch(input_ids=self.Tokens([8] * length))
                if name == "nllb":
                    tokenizer = unittest.mock.Mock(return_value=batch)
                    tokenizer.convert_tokens_to_ids.return_value = 7
                    backend.tokenizer = tokenizer
                elif name == "translategemma":
                    backend.processor = SimpleNamespace(
                        apply_chat_template=unittest.mock.Mock(return_value=batch)
                    )
                else:
                    backend.tokenizer.apply_chat_template = unittest.mock.Mock(return_value=batch)
                with (
                    patch.dict(
                        sys.modules,
                        {"torch": SimpleNamespace(inference_mode=contextlib.nullcontext)},
                    ),
                    self.assertRaisesRegex(ValueError, "regroup explicitly"),
                ):
                    backend.translate(
                        {"text": "Preserve this entire source without truncating."}, "it", "en"
                    )
                backend.model.generate.assert_not_called()

    def test_each_backend_records_the_checked_native_input_budget(self):
        for name, expected in (("nllb", 512), ("translategemma", 2048), ("eurollm", 4092)):
            with self.subTest(backend=name):
                backend = self.backend(name)
                batch = self.Batch(input_ids=self.Tokens([8, 8]))
                if name == "nllb":
                    tokenizer = unittest.mock.Mock(return_value=batch)
                    tokenizer.convert_tokens_to_ids.return_value = 7
                    tokenizer.decode.return_value = "raw"
                    tokenizer.eos_token_id = 9
                    backend.tokenizer = tokenizer
                elif name == "translategemma":
                    backend.processor = SimpleNamespace(
                        apply_chat_template=unittest.mock.Mock(return_value=batch)
                    )
                else:
                    backend.tokenizer.apply_chat_template = unittest.mock.Mock(return_value=batch)
                with patch.dict(sys.modules, {"torch": SimpleNamespace(inference_mode=contextlib.nullcontext)}):
                    result = backend.translate({"text": "Hello."}, "en", "bg")
                self.assertEqual(result["generation"]["input_token_limit"], expected)
                self.assertEqual(result["generation"]["input_tokens"], 2)
                self.assertFalse(result["generation"]["input_truncation_requested"])


if __name__ == "__main__":
    unittest.main()
