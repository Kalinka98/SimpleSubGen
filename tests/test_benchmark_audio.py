"""Synthetic audio checks; no library media, inference models or GPU needed."""

import array
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
import unittest
import wave
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

from benchmarks.asr_backends import ASRBackend
from benchmarks.audio import (
    _filters,
    chunk_plan,
    iter_chunks,
    pcm_diagnostics,
    reconcile_overlap,
    validate_options,
)


class AudioPlanningTests(unittest.TestCase):
    def test_fixed_control_and_five_second_overlap_cover_all_audio(self):
        fixed = chunk_plan(61)
        self.assertEqual([c["offset_seconds"] for c in fixed], [0, 30, 60])
        self.assertEqual([c["duration_seconds"] for c in fixed], [30, 30, 1])
        overlap = chunk_plan(61, overlap=5)
        self.assertEqual([c["offset_seconds"] for c in overlap], [0, 25, 50])
        self.assertEqual([c["duration_seconds"] for c in overlap], [30, 30, 11])
        self.assertEqual([c["overlap_with_previous_seconds"] for c in overlap], [0, 5, 5])

    def test_silence_boundaries_preserve_every_interval_and_bounded_chunks(self):
        plan = chunk_plan(80, overlap=5, silence_intervals=[(24, 26), (48, 51)])
        self.assertEqual(plan[0]["duration_seconds"], 26)
        self.assertEqual(plan[0]["boundary_reason"], "signal_silence_boundary")
        self.assertEqual(plan[1]["offset_seconds"], 21)
        self.assertEqual(plan[-1]["offset_seconds"] + plan[-1]["duration_seconds"], 80)
        for a, b in pairwise(plan):
            self.assertLessEqual(a["duration_seconds"], 30)
            self.assertLessEqual(b["offset_seconds"], a["offset_seconds"] + a["duration_seconds"])
            self.assertGreater(b["offset_seconds"], a["offset_seconds"])

    def test_invalid_audio_choices_fail_before_inference(self):
        for request in (
            {"overlap_seconds": 30},
            {"overlap_seconds": -1},
            {"overlap_seconds": float("nan")},
            {"chunk_strategy": "guess"},
            {"audio_mode": "auto"},
            {"enhancement": "magic"},
            {"audio_mode": "channel"},
            {"audio_mode": "channel", "audio_channel": True},
            {"audio_channel": 1},
        ):
            with self.subTest(request=request), self.assertRaises(ValueError):
                validate_options(request)
        with self.assertRaises(ValueError):
            chunk_plan(float("inf"))
        with self.assertRaises(ValueError):
            chunk_plan(10, silence_intervals=[(2, 12)])

    def test_center_never_guesses_unlabeled_channel_and_channel_is_bounded(self):
        with self.assertRaisesRegex(ValueError, "known layout"):
            _filters(validate_options({"audio_mode": "center"}), {"channels": 6})
        filters, provenance = _filters(
            validate_options({"audio_mode": "center"}),
            {"channels": 6, "channel_layout": "5.1"},
        )
        self.assertEqual(filters, ["pan=mono|c0=FC"])
        self.assertEqual(provenance["channel_matrix"], filters[0])
        with self.assertRaisesRegex(ValueError, "channel count"):
            _filters(
                validate_options({"audio_mode": "channel", "audio_channel": 2}), {"channels": 2}
            )

    def test_overlap_duplicate_matching_retains_repetition_and_disagreements(self):
        chunks = [
            {"index": 0, "offset_seconds": 0, "duration_seconds": 30},
            {"index": 1, "offset_seconds": 25, "duration_seconds": 30},
        ]
        records = [
            {"start": 26, "end": 26.3, "text": "Go", "chunk_index": 0},
            {"start": 26.4, "end": 26.7, "text": "go", "chunk_index": 0},
            {"start": 27, "end": 27.5, "text": "Count", "chunk_index": 0},
            {"start": 26.01, "end": 26.31, "text": "go!", "chunk_index": 1},
            {"start": 26.41, "end": 26.71, "text": "go", "chunk_index": 1},
            {"start": 27.01, "end": 27.51, "text": "Court", "chunk_index": 1},
        ]
        original = json.loads(json.dumps(records))
        kept, evidence = reconcile_overlap(records, chunks)
        self.assertEqual([record["text"] for record in kept], ["Go", "go", "Count", "Court"])
        self.assertEqual(len(evidence["duplicates"]), 2)
        self.assertEqual(
            evidence["disagreements"][0]["resolution"], "both_retained_no_semantic_winner"
        )
        self.assertEqual(records, original)
        # Same text outside the actual overlap or without positive native timing survives.
        records = [
            {"start": 2, "end": 3, "text": "yes", "chunk_index": 0},
            {"start": 40, "end": 41, "text": "yes", "chunk_index": 1},
            {"start": 29, "end": 29, "text": "yes", "chunk_index": 1},
        ]
        self.assertEqual(len(reconcile_overlap(records, chunks)[0]), 3)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is unavailable")
class SyntheticAudioTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "input").mkdir()
        self.audio = self.root / "input" / "original.wav"
        self.scratch = self.root / "scratch"
        self.model = self.root / "model"
        self.model.mkdir()
        self.samples = array.array("h")
        for index in range(48000 * 3):
            left = int(6000 * math.sin(2 * math.pi * 440 * index / 48000))
            right = int(3000 * math.sin(2 * math.pi * 880 * index / 48000))
            self.samples.extend([left, right])
        with wave.open(str(self.audio), "wb") as handle:
            handle.setnchannels(2)
            handle.setsampwidth(2)
            handle.setframerate(48000)
            handle.writeframes(self.samples.tobytes())
        self.original_hash = hashlib.sha256(self.audio.read_bytes()).hexdigest()

    def tearDown(self):
        self.temporary.cleanup()

    def test_real_channel_selection_duration_provenance_and_cleanup(self):
        identities = []
        for path, identity in iter_chunks(
            self.audio,
            3,
            self.scratch,
            {
                "audio_mode": "channel",
                "audio_channel": 1,
                "chunk_seconds": 2,
                "overlap_seconds": 0.5,
            },
        ):
            identities.append(identity)
            with wave.open(str(path), "rb") as handle:
                self.assertEqual(handle.getnchannels(), 1)
                self.assertEqual(handle.getframerate(), 16000)
                self.assertAlmostEqual(handle.getnframes() / 16000, identity["duration_seconds"])
            self.assertEqual(identity["original_identity"]["sha256"], self.original_hash)
            self.assertEqual(identity["preparation"]["channel_matrix"], "pan=mono|c0=c1")
            self.assertIsNone(identity["signal_diagnostics"]["speech_preservation"])
            self.assertGreater(identity["extraction_runtime_seconds"], 0)
            self.assertGreater(identity["size_bytes"], 0)
            json.dumps(identity, allow_nan=False)
        self.assertEqual([item["offset_seconds"] for item in identities], [0, 1.5])
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.assertEqual(hashlib.sha256(self.audio.read_bytes()).hexdigest(), self.original_hash)

    def test_signal_silence_detection_does_not_discard_quiet_intervals(self):
        samples = array.array("h")
        for index in range(48000 * 3):
            value = int(5000 * math.sin(2 * math.pi * 440 * index / 48000)) if index < 70000 else 0
            samples.extend([value, value])
        with wave.open(str(self.audio), "wb") as handle:
            handle.setnchannels(2)
            handle.setsampwidth(2)
            handle.setframerate(48000)
            handle.writeframes(samples.tobytes())
        identities = []
        for path, identity in iter_chunks(
            self.audio,
            3,
            self.scratch,
            {
                "audio_mode": "mono",
                "enhancement": "highpass",
                "chunk_seconds": 2,
                "chunk_strategy": "silence",
                "overlap_seconds": 0.5,
            },
        ):
            identities.append(identity)
        final = identities[-1]
        self.assertAlmostEqual(final["offset_seconds"] + final["duration_seconds"], 3)
        self.assertTrue(final["silence_detection"]["intervals"])
        self.assertIn("quiet speech", final["silence_detection"]["note"])
        self.assertIn("highpass=f=80", " ".join(final["extraction_command"]))
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_real_labeled_center_extraction_preserves_center_speech_energy(self):
        source = self.audio.parent / "surround.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-f",
                "lavfi",
                "-i",
                "aevalsrc=0|0|0.2*sin(2*PI*440*t)|0|0|0:s=48000:d=1:c=5.1",
                "-c:a",
                "pcm_s16le",
                str(source),
            ],
            check=True,
            capture_output=True,
        )
        energy = {}
        flags = {}
        for mode, extra in (("center", {}), ("channel", {"audio_channel": 0})):
            for path, identity in iter_chunks(
                source, 1, self.scratch, {"audio_mode": mode, **extra}
            ):
                self.assertEqual(identity["source_stream"]["channel_layout"], "5.1")
                energy[mode] = identity["signal_diagnostics"]["rms_dbfs"]
                flags[mode] = identity["signal_comparison"]["flags"]
                self.assertIsNone(identity["signal_comparison"]["speech_loss"])
                self.assertGreater(identity["paired_control"]["size_bytes"], 0)
        self.assertIsNotNone(energy["center"])
        self.assertIsNone(energy["channel"])
        self.assertEqual(flags["center"], [])
        self.assertIn("potential_signal_loss_requires_audio_review", flags["channel"])
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_native_parakeet_overlap_removes_coincident_word_duplicates_only(self):
        backend = ASRBackend(
            "parakeet",
            self.model,
            {
                "scratch_dir": str(self.scratch),
                "chunk_seconds": 2,
                "overlap_seconds": 0.5,
            },
        )
        calls = []

        def transcribe(*args, **kwargs):
            index = len(calls)
            calls.append(args)
            start = 1.7 if index == 0 else 0.2
            return [
                SimpleNamespace(
                    text="Ciao.",
                    timestamp={
                        "word": [{"start": start, "end": start + 0.2, "word": "Ciao."}],
                        "segment": [{"start": start, "end": start + 0.2, "segment": "Ciao."}],
                    },
                )
            ]

        backend.model = SimpleNamespace(transcribe=transcribe)
        result = backend.transcribe(self.audio, "it", 3)
        self.assertEqual(result["text"], "Ciao.")
        self.assertEqual(len(result["raw"]["chunks"]), 2)
        evidence = result["native_evidence"]["overlap_reconciliation"]
        self.assertEqual(len(evidence["duplicates"]), 1)
        self.assertEqual(evidence["output_representation"], "native_word_intervals")
        self.assertEqual(result["segments"], [{"start": 1.7, "end": 1.9, "text": "Ciao."}])
        self.assertEqual(hashlib.sha256(self.audio.read_bytes()).hexdigest(), self.original_hash)

    def test_untimed_qwen_overlap_stays_explicitly_unreconciled_and_cleans_failure(self):
        backend = ASRBackend(
            "qwen-asr",
            self.model,
            {
                "scratch_dir": str(self.scratch),
                "chunk_seconds": 2,
                "overlap_seconds": 0.5,
            },
        )
        backend.model = SimpleNamespace(
            transcribe=lambda **kwargs: [SimpleNamespace(text="Ciao", language="Italian")]
        )
        result = backend.transcribe(self.audio, "it", 3)
        self.assertEqual(result["text"], "Ciao Ciao")
        self.assertEqual(result["segments"], [])
        self.assertIsNone(result["raw"]["chunks"][0]["signal_comparison"])
        self.assertIsNone(result["native_evidence"]["overlap_reconciliation"]["method"])
        self.assertIn(
            "no acoustic timestamps",
            result["native_evidence"]["overlap_reconciliation"]["unavailable_reason"],
        )
        backend.model.transcribe = lambda **kwargs: (_ for _ in ()).throw(RuntimeError("failed"))
        with self.assertRaisesRegex(RuntimeError, "failed"):
            backend.transcribe(self.audio, "it", 3)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_partial_native_timing_cannot_silently_drop_recognized_words(self):
        backend = ASRBackend(
            "parakeet",
            self.model,
            {
                "scratch_dir": str(self.scratch),
                "chunk_seconds": 2,
                "overlap_seconds": 0.5,
            },
        )
        backend.model = SimpleNamespace(
            transcribe=lambda *a, **kw: [
                SimpleNamespace(
                    text="Ciao Antonio",
                    timestamp={
                        "word": [{"start": 0.2, "end": 0.4, "word": "Ciao"}],
                    },
                )
            ]
        )
        result = backend.transcribe(self.audio, "it", 3)
        self.assertEqual(result["text"], "Ciao Antonio Ciao Antonio")
        evidence = result["native_evidence"]["overlap_reconciliation"]
        self.assertIsNone(evidence["method"])
        self.assertIn("do not cover all", evidence["unavailable_reason"])

    def test_scratch_cannot_be_inside_input_and_highpass_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            list(iter_chunks(self.audio, 3, self.audio.parent / "scratch", {}))
        for path, identity in iter_chunks(self.audio, 3, self.scratch, {"audio_mode": "mono"}):
            self.assertNotIn("highpass", " ".join(identity["extraction_command"]))
            self.assertIsNone(pcm_diagnostics(path)["speech_preservation"])
        self.assertEqual(hashlib.sha256(self.audio.read_bytes()).hexdigest(), self.original_hash)


if __name__ == "__main__":
    unittest.main()
