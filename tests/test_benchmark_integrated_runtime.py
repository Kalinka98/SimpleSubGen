"""Focused CPU-only lifecycle, identity and isolation checks for Phase 5 workers."""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import integrated_runtime as runtime


def lineage():
    return {"audio_sha256": runtime.AUDIO_SHA256, "media_sha256": runtime.MEDIA_SHA256,
            "audio_stream_index": 1, "source_offset_seconds": 180,
            "clip_duration_seconds": 60, "timeline": "clip_relative"}


def source():
    return {"schema_version": 1, "kind": "transcript", "contract_version": "multilingual-v2",
            "language": "it", "input_provenance": "asr_v1",
            "source_quality_tier": "media_derived_asr_unverified",
            "source_identity": {"sha256": "b" * 64}, "audio_lineage": lineage(),
            "canonical_text": "No. Adesso?", "text": "No. Adesso?",
            "segments": [{"start": 1, "end": 2, "text": "No. Adesso?"}]}


def frozen():
    return {"schema_version": 1, "kind": "frozen_translation_units", "contract_version": "multilingual-v2",
            "language": "it", "strategy": "bounded", "transcript_sha256": "c" * 64,
            "source_sha256": "b" * 64, "audio_lineage": lineage(),
            "canonical_text": "No. Adesso?", "units": [{"unit_id": "u1", "text": "No. Adesso?",
                "owned_char_span": [0, 11], "source_spans": [{"source_id": "s1"}]}]}


class RuntimeContractTests(unittest.TestCase):
    def test_accepts_only_explicit_media_derived_italian(self):
        runtime.validate_source(source(), lineage())
        for key, value in (("language", "en"), ("input_provenance", "manually_corrected"),
                           ("source_quality_tier", "verified_verbatim"), ("contract_version", "unknown")):
            with self.subTest(key=key):
                changed = source()
                changed[key] = value
                with self.assertRaises(ValueError):
                    runtime.validate_source(changed, lineage())

    def test_references_and_unknown_fields_are_rejected(self):
        for key in ("references", "review_notes", "glossary", "corrections", "unexpected"):
            value = source()
            value[key] = "not an inference input"
            with self.subTest(key=key), self.assertRaises(ValueError):
                runtime.validate_source(value, lineage())

    def test_explicit_clip_offset_not_silently_reapplied(self):
        for key, value in (("source_offset_seconds", 0), ("clip_duration_seconds", 90),
                           ("audio_stream_index", 0), ("timeline", "media_relative"),
                           ("audio_sha256", "f" * 64)):
            changed = lineage()
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                runtime.validate_lineage(changed)

    def test_exact_complete_source_ownership(self):
        units = runtime.validate_units(frozen(), source(), "c" * 64)
        self.assertEqual(units[0]["text"], source()["canonical_text"])
        for span in ([1, 11], [0, 10], [0, 12], [False, 11]):
            value = frozen()
            value["units"][0]["owned_char_span"] = span
            with self.subTest(span=span), self.assertRaises(ValueError):
                runtime.validate_units(value, source(), "c" * 64)

    def test_source_and_audio_hashes_do_not_accept_other_units(self):
        for key, value in (("transcript_sha256", "d" * 64), ("source_sha256", "e" * 64),
                           ("canonical_text", "Alterato"), ("audio_lineage", dict(lineage(), source_offset_seconds=0))):
            changed = frozen()
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                runtime.validate_units(changed, source(), "c" * 64)

    def test_duplicate_units_and_changed_text_are_rejected(self):
        changed = frozen()
        changed["units"].append(copy.deepcopy(changed["units"][0]))
        with self.assertRaises(ValueError):
            runtime.validate_units(changed, source(), "c" * 64)
        changed = frozen()
        changed["units"][0]["text"] = "No."
        with self.assertRaises(ValueError):
            runtime.validate_units(changed, source(), "c" * 64)

    def test_docker_command_has_file_only_readonly_offline_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "model.bin").write_text("weights")
            model = {"model_path": temp, "image_id": runtime.WHISPER_IMAGE,
                     "identity": {"files": {"model.bin": {}}}}
            contract = {"mode": "forced_alignment", "container_name": "test", "audio": {"path": temp + "/audio.wav"},
                        "transcript": {"path": temp + "/source.json"}, "frozen_units": None,
                        "runtime_code": [{"snapshot_path": temp + "/code.py", "destination": "/runtime/benchmarks/forced_alignment.py", "sha256": "f" * 64}]}
            command = runtime.docker_command(contract, directory, model, directory / "torch-cache")
            self.assertEqual(command[command.index("--network") + 1], "none")
            self.assertIn("--read-only", command)
            self.assertIn("--memory=16g", command)
            self.assertIn("--memory-swap=16g", command)
            self.assertIn("TARGET_LANGUAGES=en,bg", command)
            self.assertIn("PREFERRED_AUDIO_LANGUAGE=en,fr,it,es,ja,de", command)
            mounts = [command[i + 1] for i, token in enumerate(command) if token == "--mount"]
            self.assertEqual(sum("readonly" not in mount for mount in mounts), 1)
            self.assertTrue(next(mount for mount in mounts if "readonly" not in mount).endswith("dst=/output"))
            self.assertFalse(any("references" in mount or "datasets" in mount or "manual" in mount for mount in mounts))

    def test_native_mode_refuses_any_transcript_before_model_access(self):
        with patch("benchmarks.artifacts.file_identity", return_value={"path": "/tmp/audio.wav", "sha256": runtime.AUDIO_SHA256}):
            with self.assertRaisesRegex(ValueError, "audio only"):
                runtime.execute_stage("whisper_native", audio_path=Path("/tmp/audio.wav"), transcript_path=Path("/tmp/source.json"), output_root=Path("data/benchmarks/phase50-test"), lineage=lineage())

    def test_unfinished_pilot_can_have_source_file_and_sibling_stages(self):
        import os
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {}, clear=False):
            previous = Path.cwd()
            try:
                os.chdir(temp)
                destination = Path("data/benchmarks/phase50-20261130/pilot")
                destination.mkdir(parents=True)
                (destination / "source.it.json").write_text("source")
                self.assertEqual(runtime._output_root(destination / "stages"), (destination / "stages").resolve())
                (destination / "manifest.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "finalized"):
                    runtime._output_root(destination / "stages")
                with self.assertRaises(ValueError):
                    runtime._output_root(Path("data/benchmarks/runs/old/stages"))
            finally:
                os.chdir(previous)

    def test_import_is_lightweight(self):
        # Inference modules are imported inside actual worker stages only.
        self.assertNotIn("stable_whisper", sys.modules)


class TranslationLifecycleTests(unittest.TestCase):
    def fake_factory(self, *, fail=False, valid=True):
        owner = self
        class FakeBackend:
            def __init__(self, backend, model_path, request):
                owner.instance = self
                self.calls = []
                self.closed = False
                self.observed_settings = {"quantization": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4" if valid else "fp4",
                    "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": "float16"}}
            def load(self):
                self.calls.append("load")
            def translate(self, unit, language, target):
                self.calls.append((language, target, unit["text"]))
                if fail:
                    raise RuntimeError("controlled generation failure")
                return {"raw_output": "Exact raw " + target, "generation": {"ended_with_eos": True}}
            def close(self):
                self.closed = True
        return FakeBackend

    def contract(self):
        return {"transcript": {"sha256": "c" * 64}, "frozen_units": {"sha256": "d" * 64}, "audio_lineage": lineage()}

    def test_single_load_direct_both_languages_and_raw_text_preservation(self):
        with tempfile.TemporaryDirectory() as temp:
            report = {}
            units = frozen()["units"]
            runtime._translation(source(), units, self.contract(), Path(temp), report, self.fake_factory())
            self.assertEqual(self.instance.calls, ["load", ("it", "en", "No. Adesso?"), ("it", "bg", "No. Adesso?")])
            self.assertTrue(self.instance.closed)
            self.assertTrue(report["model_released"])
            for target in ("en", "bg"):
                result = json.loads((Path(temp) / f"translation.{target}.json").read_text())
                self.assertEqual(result["units"][0]["text"], "Exact raw " + target)
                self.assertEqual(result["units"][0]["text"], result["units"][0]["raw_output"])
                self.assertEqual(result["units"][0]["source_ownership"]["owned_char_span"], [0, 11])

    def test_generation_failure_closes_loaded_model(self):
        with tempfile.TemporaryDirectory() as temp:
            report = {}
            with self.assertRaisesRegex(RuntimeError, "generation failure"):
                runtime._translation(source(), frozen()["units"], self.contract(), Path(temp), report, self.fake_factory(fail=True))
            self.assertTrue(self.instance.closed)
            self.assertTrue(report["model_released"])

    def test_wrong_observed_quantization_aborts_before_generation_and_closes(self):
        with tempfile.TemporaryDirectory() as temp:
            report = {}
            with self.assertRaisesRegex(RuntimeError, "Actual loaded"):
                runtime._translation(source(), frozen()["units"], self.contract(), Path(temp), report, self.fake_factory(valid=False))
            self.assertEqual(self.instance.calls, ["load"])
            self.assertTrue(self.instance.closed)


class NativeTimingRetentionTests(unittest.TestCase):
    def modules(self):
        raw_word = {"word": " Ciao.", "start": 1.0, "end": 1.5,
                    "tokens": [10, 11], "probability": 0.75}
        segment = types.SimpleNamespace(start=1.0, end=1.5, text=" Ciao.", words=[raw_word])
        class Result:
            segments = [segment]
            def to_dict(self):
                return {"language": "it", "segments": [{"start": segment.start, "end": segment.end,
                    "text": segment.text, "words": segment.words}]}
        self.native_model = types.SimpleNamespace(model=types.SimpleNamespace(device="cuda", compute_type="float16"))
        self.native_model.transcribe = lambda path, **kwargs: Result()
        self.native_model.align = lambda path, text, **kwargs: Result()
        stable = types.ModuleType("stable_whisper")
        stable.load_faster_whisper = lambda *args, **kwargs: self.native_model
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(empty_cache=lambda: None)
        baked = types.ModuleType("transcription.model")
        baked.__file__ = runtime.__file__
        class Adjuster:
            def _adjust_timings(self, result):
                result.segments[0].end = 9
                result.segments[0].words[0]["end"] = 9
        baked.FasterWhisperModel = Adjuster
        package = types.ModuleType("transcription")
        package.model = baked
        return {"stable_whisper": stable, "torch": torch, "transcription": package, "transcription.model": baked}

    def test_native_snapshot_precedes_and_survives_adjustment(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, self.modules()):
            report = {}
            runtime._native({}, Path(temp), report)
            saved = json.loads((Path(temp) / "native-result.json").read_text())["native"]
            self.assertEqual(saved["segments"][0]["end"], 1.5)
            self.assertEqual(saved["segments"][0]["words"][0]["end"], 1.5)
            self.assertEqual(report["words"][0]["end_seconds"], 1.5)
            self.assertEqual(report["words"][0]["tokens"], [10, 11])
            self.assertEqual(report["words"][0]["canonical_char_span"], [0, 5])
            self.assertEqual(report["adjusted_segments"][0]["end"], 9)
            self.assertEqual(report["source_timing_kind"], "native_recognition_word")
            self.assertTrue(report["native_result_captured_before_reading_adjustment"])
            self.assertTrue(report["model_released"])

    def test_supplied_text_alignment_blocks_recognition(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, self.modules()):
            report = {}
            runtime._forced({"canonical_text": "Ciao."}, {}, Path(temp), report)
            self.assertTrue(report["operational_success"])
            self.assertFalse(report["transcription_or_translation"])
            self.assertEqual(report["configuration"]["language"], "it")
            self.assertEqual(report["source_timing_kind"], "forced_alignment_estimate")
            self.assertTrue(report["model_released"])
            with self.assertRaisesRegex(RuntimeError, "recognition"):
                self.native_model.transcribe("anything")


if __name__ == "__main__":
    unittest.main()
