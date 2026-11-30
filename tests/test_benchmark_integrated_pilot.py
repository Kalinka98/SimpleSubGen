"""Synthetic, CPU-only binding and timeline checks for the Italian pilot."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import integrated_pilot as pilot
from benchmarks.artifacts import file_identity, read_json, sha256_file, write_json
from benchmarks.dialogue import load_dialogue, reconstruct_dialogue
from benchmarks.frozen_translation import freeze_multilingual_units


def lineage():
    return {"audio_sha256": pilot.AUDIO_SHA256, "media_sha256": pilot.MEDIA_SHA256,
            "audio_stream_index": 1, "source_offset_seconds": 180.0,
            "clip_duration_seconds": 60.0, "timeline": "clip_relative"}


def recognition():
    return {"kind": "transcript", "language": "it", "input_provenance": "asr_v1",
            "segments": [{"start": 1.0, "end": 2.0, "text": "No."},
                         {"start": 3.0, "end": 4.0, "text": "Adesso?"}]}


def prepared_source():
    return pilot.prepare_source(recognition(), {"sha256": "b" * 64, "size_bytes": 12},
                                lineage(), provenance="asr_v1")


class SourcePreparationTests(unittest.TestCase):
    def test_canonical_source_retains_all_text_order_and_original_timing(self):
        original = recognition()
        before = copy.deepcopy(original)
        result = prepared_source()
        self.assertEqual(result["canonical_text"], "No. Adesso?")
        self.assertEqual(result["text"], result["canonical_text"])
        self.assertEqual(result["segments"], original["segments"])
        self.assertEqual(original, before)
        self.assertEqual(result["source_quality_tier"], "media_derived_asr_unverified")
        self.assertEqual(result["audio_lineage"], lineage())
        self.assertEqual(set(result["source_identity"]), {"sha256", "size_bytes"})

    def test_wrong_source_language_and_caller_provenance_rejected(self):
        for original, provenance in ((dict(recognition(), language="en"), "asr_v1"),
                                     (recognition(), "manually_corrected")):
            with self.subTest(language=original["language"], provenance=provenance), self.assertRaises(ValueError):
                pilot.prepare_source(original, {"sha256": "b" * 64, "size_bytes": 12}, lineage(), provenance=provenance)

    def test_reference_cannot_be_relabelled_as_media_recognition(self):
        for original in (dict(recognition(), kind="reference"),
                         dict(recognition(), input_provenance="manually_corrected")):
            with self.subTest(original=original), self.assertRaises(ValueError):
                pilot.prepare_source(original, {"sha256": "b" * 64, "size_bytes": 12}, lineage(), provenance="asr_v1")

    def test_canonical_text_mismatch_rejected(self):
        original = dict(recognition(), canonical_text="Corrected source")
        with self.assertRaises(ValueError):
            pilot.prepare_source(original, {"sha256": "b" * 64, "size_bytes": 12}, lineage(), provenance="asr_v1")

    def test_fresh_native_minimal_recognition_is_accepted(self):
        original = recognition()
        del original["kind"], original["input_provenance"]
        source = pilot.prepare_source(original, {"sha256": "c" * 64, "size_bytes": 14}, lineage(), provenance="asr_experimental")
        self.assertEqual(source["input_provenance"], "asr_experimental")
        self.assertEqual(source["source_identity"]["sha256"], "c" * 64)


class TimelineTests(unittest.TestCase):
    SRT = "1\n00:00:01,250 --> 00:00:03,500\nFirst line.\nSecond line.\n\n2\n00:00:58,000 --> 00:01:00,000\nFinal.\n"

    def test_adds_exactly_one_source_offset_and_preserves_text(self):
        from benchmarks.dataset import parse_srt

        before = self.SRT
        transformed = pilot.shift_srt(before, 180.0)
        original, shifted = parse_srt(before), parse_srt(transformed)
        self.assertEqual(before, self.SRT)
        for a, b in zip(original, shifted, strict=True):
            self.assertEqual(b["start"] - a["start"], 180.0)
            self.assertEqual(b["end"] - a["end"], 180.0)
            self.assertEqual(a["text"], b["text"])

    def test_other_offsets_and_already_shifted_input_rejected(self):
        for offset in (0, 60, 360):
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                pilot.shift_srt(self.SRT, offset)
        with self.assertRaises(ValueError):
            pilot.shift_srt(pilot.shift_srt(self.SRT, 180.0), 180.0)


class CorrespondenceBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source_path = self.root / "source.json"
        write_json(self.source_path, prepared_source())
        reconstruction = reconstruct_dialogue(load_dialogue(self.source_path, contract_version="multilingual-v2"), **pilot.GROUPING)
        self.units_path = self.root / "units.json"
        self.frozen = freeze_multilingual_units(reconstruction, self.source_path)
        write_json(self.units_path, self.frozen)
        self.targets = []
        pairs = []
        for language in ("en", "bg"):
            document = {"schema_version": 1, "kind": "translation", "contract_version": "multilingual-v2",
                "source_language": "it", "language": language, "method": "eurollm", "strategy": "bounded", "route": "direct",
                "source_transcript_sha256": sha256_file(self.source_path), "frozen_units_sha256": sha256_file(self.units_path),
                "source_identity": prepared_source()["source_identity"], "audio_lineage": lineage(), "units": []}
            for unit in self.frozen["units"]:
                text = "No. Now?" if language == "en" else "Не. Сега?"
                document["units"].append({"unit_id": unit["unit_id"], "source_text": unit["text"], "text": text,
                    "raw_output": text, "source_ownership": {"owned_char_span": unit["owned_char_span"], "source_spans": unit["source_spans"]}})
                pairs.append({"pair_id": "elisa--" + language + "--" + unit["unit_id"], "unit_id": unit["unit_id"],
                    "target_language": language, "source_text": unit["text"], "target_text": text})
            path = self.root / f"translation.{language}.json"
            write_json(path, document)
            self.targets.append(path)
        self.contract = {"schema_version": 1, "kind": "integrated_correspondence_inputs", "contract_version": "multilingual-v2",
            "source": file_identity(self.source_path), "units": file_identity(self.units_path),
            "targets": [file_identity(path) for path in self.targets], "pairs": pairs}

    def test_exact_owned_pairs_for_both_languages_accepted(self):
        pilot.validate_correspondence_inputs(self.contract)

    def test_changed_source_unit_and_candidate_file_bytes_rejected(self):
        for path in (self.source_path, self.units_path, self.targets[0]):
            original = path.read_bytes()
            with self.subTest(path=path.name):
                path.write_bytes(original + b" ")
                with self.assertRaises(ValueError):
                    pilot.validate_correspondence_inputs(self.contract)
                path.write_bytes(original)

    def test_pair_text_identity_order_and_target_language_tampering_rejected(self):
        for key, value in (("pair_id", "other"), ("unit_id", "wrong"), ("source_text", "Corrected"),
                           ("target_text", "Expected reference"), ("target_language", "de")):
            changed = copy.deepcopy(self.contract)
            changed["pairs"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                pilot.validate_correspondence_inputs(changed)
        changed = copy.deepcopy(self.contract)
        changed["targets"].reverse()
        with self.assertRaises(ValueError):
            pilot.validate_correspondence_inputs(changed)

    def test_frozen_identity_and_source_ownership_rejected_even_after_rehash(self):
        for key, value in (("frozen_units_sha256", "f" * 64), ("source_transcript_sha256", "e" * 64)):
            original = read_json(self.targets[0])
            changed = copy.deepcopy(original)
            changed[key] = value
            write_json(self.targets[0], changed)
            contract = copy.deepcopy(self.contract)
            contract["targets"][0] = file_identity(self.targets[0])
            with self.subTest(key=key), self.assertRaises(ValueError):
                pilot.validate_correspondence_inputs(contract)
            write_json(self.targets[0], original)
        original = read_json(self.targets[0])
        original["units"][0]["source_ownership"]["owned_char_span"][0] = 1
        write_json(self.targets[0], original)
        contract = copy.deepcopy(self.contract)
        contract["targets"][0] = file_identity(self.targets[0])
        with self.assertRaises(ValueError):
            pilot.validate_correspondence_inputs(contract)

    def test_reference_payloads_cannot_enter_correspondence_contract_or_source(self):
        changed = copy.deepcopy(self.contract)
        changed["references"] = {"bg": "Never an inference input"}
        with self.assertRaises(ValueError):
            pilot.validate_correspondence_inputs(changed)
        original = read_json(self.source_path)
        original["review_notes"] = "Never an inference input"
        write_json(self.source_path, original)
        changed = copy.deepcopy(self.contract)
        changed["source"] = file_identity(self.source_path)
        with self.assertRaises(ValueError):
            pilot.validate_correspondence_inputs(changed)


class AcousticBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source_path = self.root / "source.json"
        write_json(self.source_path, prepared_source())
        self.report_path = self.root / "timing.json"
        self.words = [{"word_id": 0, "canonical_char_span": [0, 3], "source_text": "No.",
                       "start_seconds": 1.0, "end_seconds": 2.0, "flags": ["uncertain"]}]
        self.report = {"schema_version": 1, "kind": "integrated_gpu_stage", "status": "complete", "operational_success": True,
            "canonical_text": "No. Adesso?", "source_timing_kind": "forced_alignment_estimate",
            "source_identity": file_identity(self.source_path), "audio_identity": {"sha256": pilot.AUDIO_SHA256}, "words": self.words}
        write_json(self.report_path, self.report)

    def test_forced_alignment_retains_exact_native_records_separately(self):
        result = pilot._acoustic(self.report_path, self.source_path, {"sha256": pilot.AUDIO_SHA256})
        self.assertEqual(result["words"], self.words)
        self.assertEqual(result["source_timing_kind"], "forced_alignment_estimate")
        self.assertEqual(result["source_identity"]["sha256"], sha256_file(self.source_path))

    def test_source_audio_kind_and_success_mismatch_rejected(self):
        cases = [("canonical_text", "Changed recognition"), ("source_identity", {"sha256": "d" * 64}),
                 ("audio_identity", {"sha256": "a" * 64}), ("source_timing_kind", "invented_word_times"),
                 ("status", "failed"), ("operational_success", False)]
        for key, value in cases:
            changed = dict(self.report, **{key: value})
            write_json(self.report_path, changed)
            with self.subTest(key=key), self.assertRaises(ValueError):
                pilot._acoustic(self.report_path, self.source_path, {"sha256": pilot.AUDIO_SHA256})

    def test_native_recognition_requires_authoritative_report_hash(self):
        changed = dict(self.report, source_timing_kind="native_recognition_word")
        changed.pop("source_identity")
        write_json(self.report_path, changed)
        with self.assertRaises(ValueError):
            pilot._acoustic(self.report_path, self.source_path, {"sha256": pilot.AUDIO_SHA256})
        source = read_json(self.source_path)
        source["input_provenance"] = "asr_experimental"
        source["source_identity"] = {"sha256": sha256_file(self.report_path), "size_bytes": self.report_path.stat().st_size}
        write_json(self.source_path, source)
        result = pilot._acoustic(self.report_path, self.source_path, {"sha256": pilot.AUDIO_SHA256})
        self.assertEqual(result["source_timing_kind"], "native_recognition_word")


class NativeClaimTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.storage = self.root / "phase50"
        self.storage.mkdir()
        self.patcher = patch.object(pilot, "STORAGE", self.storage)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def previous(self, **changes):
        directory = self.storage / "saved"
        directory.mkdir(exist_ok=True)
        path = directory / "report.json"
        report = {"schema_version": 1, "kind": "integrated_italian_subtitle_pilot", "status": "complete_experimental_requires_review", "recognition_condition": "saved-v1"}
        report.update(changes)
        write_json(path, report)
        pilot._manifest(directory, {})
        return path

    def test_requires_completed_bound_saved_recognition_first(self):
        with self.assertRaises(ValueError):
            pilot._claim_native_once(None, self.storage / "new")
        for changes in ({"status": "failed"}, {"recognition_condition": "fresh-whisper"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                pilot._claim_native_once(self.previous(**changes), self.storage / "new")
        self.assertFalse((self.storage / "fresh-whisper.claim.json").exists())

    def test_successful_claim_is_durable_and_exclusive(self):
        previous = self.previous()
        claim = pilot._claim_native_once(previous, self.storage / "new")
        self.assertEqual(claim["audio_sha256"], pilot.AUDIO_SHA256)
        self.assertEqual(claim["previous_pilot"]["sha256"], sha256_file(previous))
        with self.assertRaises(FileExistsError):
            pilot._claim_native_once(previous, self.storage / "second")
        saved = read_json(self.storage / "fresh-whisper.claim.json")
        self.assertEqual(saved, claim)

    def test_modified_previous_report_and_outside_storage_rejected(self):
        previous = self.previous()
        previous.write_bytes(previous.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            pilot._claim_native_once(previous, self.storage / "new")
        outside = self.root / "outside.json"
        write_json(outside, {"schema_version": 1})
        with self.assertRaises(ValueError):
            pilot._claim_native_once(outside, self.storage / "new")


class CLITests(unittest.TestCase):
    def test_explicit_integrated_command_and_bound_recognition_choices(self):
        from benchmarks.__main__ import parser

        app = parser()
        args = app.parse_args(["integrated-pilot", "--recognition", "saved-v1", "--output-root", "/tmp/output"])
        self.assertEqual(args.command, "integrated-pilot")
        self.assertEqual(args.recognition, "saved-v1")
        args = app.parse_args(["integrated-pilot", "--recognition", "fresh-whisper", "--previous-pilot", "/tmp/saved/report.json", "--output-root", "/tmp/output"])
        self.assertEqual(args.previous_pilot, Path("/tmp/saved/report.json"))


class PilotContinuationTests(unittest.TestCase):
    def test_cpu_launcher_preserves_virtual_environment_symlink(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            executable = root / 'environment' / 'bin' / 'python'
            executable.parent.mkdir(parents=True)
            executable.symlink_to('/usr/bin/python3')
            contract = root / 'inputs.json'
            write_json(contract, {})
            with (patch.object(pilot, 'ALIGNMENT_PYTHON', executable),
                  patch.object(pilot.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout='', stderr='')) as run):
                pilot._run_alignment(contract, root)
            command = run.call_args.args[0]
            self.assertEqual(command[4], str(executable.absolute()))
            self.assertNotEqual(command[4], str(executable.resolve()))

    def test_finalized_ancestors_and_outside_storage_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            storage = root / 'phase50'
            old = storage / 'old'
            old.mkdir(parents=True)
            write_json(old / 'manifest.json', {'files': {}})
            with patch.object(pilot, 'STORAGE', storage):
                pilot._new_output(storage / 'new')
                for path in (old, old / 'append', root / 'outside'):
                    with self.subTest(path=path), self.assertRaises(ValueError):
                        pilot._new_output(path)

    def test_native_timing_fallback_requires_reliable_exact_coverage(self):
        report = {'canonical_text': 'Ciao.', 'unmatched_source_text': [],
                  'words': [{'canonical_char_span': [0, 5], 'start_seconds': 1., 'end_seconds': 2., 'flags': []}]}
        self.assertTrue(pilot.native_timing_suitability(report)['suitable'])
        for word in ({'flags': ['zero_duration']}, {'end_seconds': 61}, {'canonical_char_span': [0, 2]}):
            changed = copy.deepcopy(report)
            changed['words'][0].update(word)
            with self.subTest(word=word):
                self.assertFalse(pilot.native_timing_suitability(changed)['suitable'])
        report['unmatched_source_text'] = [{'text': 'Ciao.'}]
        self.assertFalse(pilot.native_timing_suitability(report)['suitable'])

    def test_successful_stage_reuse_requires_exact_source_units_audio_and_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, units = root / 'source.json', root / 'units.json'
            write_json(source, {'text': 'Ciao.'})
            write_json(units, {'units': ['Ciao.']})
            stage = root / 'stage'
            output = stage / 'output'
            output.mkdir(parents=True)
            report = output / 'report.json'
            write_json(report, {'schema_version': 1, 'status': 'complete', 'operational_success': True, 'mode': 'translation',
                'source_identity': file_identity(source), 'audio_identity': {'sha256': pilot.AUDIO_SHA256},
                'contract': {'frozen_units': file_identity(units)}})
            pilot._manifest(stage, {})
            previous = {'stages': {'translation': {'report': file_identity(report), 'complete_stage_wall_seconds': 20.}}}
            reused = pilot._reuse_stage(previous, 'translation', source, units)
            self.assertTrue(reused['reused'])
            self.assertEqual(reused['complete_stage_wall_seconds'], 0)
            self.assertEqual(reused['originating_stage_wall_seconds'], 20)
            units.write_bytes(units.read_bytes() + b' ')
            with self.assertRaises(ValueError):
                pilot._reuse_stage(previous, 'translation', source, units)


if __name__ == "__main__":
    unittest.main()
