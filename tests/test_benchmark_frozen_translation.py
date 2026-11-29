import copy
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from benchmarks.artifacts import read_json, sha256_file, write_json
from benchmarks.experiments import _translate
from benchmarks.frozen_translation import read_frozen_units


class FrozenTranslationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "transcript.json"
        self.path = self.root / "units.json"
        self.transcript = {
            "schema_version": 1, "kind": "transcript", "language": "en",
            "input_provenance": "manually_corrected", "text": "Hello. Bye.",
            "canonical_text": "Hello. Bye.",
            "segments": [{"start": 0, "end": 2, "text": "Hello. Bye."}],
            "source_quality_tier": "human_reviewed_subtitle",
            "source_identity": {"sha256": "a" * 64},
        }
        self.units = [
            {"unit_id": "u1", "source_ids": ["r1"], "start": 0, "end": 2,
             "text": "Hello. ", "owned_char_span": [0, 7]},
            {"unit_id": "u2", "source_ids": ["r1"], "start": 0, "end": 2,
             "text": "Bye.", "owned_char_span": [7, 11]},
        ]
        self.frozen = {
            "schema_version": 1, "kind": "frozen_translation_units",
            "language": "en",
            "strategy": "sentences", "source_sha256": "a" * 64,
            "reconstruction_version": "dialogue-v1", "canonical_text": "Hello. Bye.",
            "configuration": {"max_chars": 1200, "max_seconds": 45.0,
                              "gap_seconds": 1.5, "context_units": 1},
            "units": self.units,
        }
        self.spec = {
            "backend": "eurollm", "strategy": "sentences", "route": "direct",
            "targets": ["bg"], "max_chars": 1200, "block_seconds": 45.0,
            "gap_seconds": 1.5, "context_units": 1, "model_path": "/unused/model",
            "frozen_units": str(self.path),
        }
        self.save()

    def save(self):
        write_json(self.source, self.transcript)
        self.frozen["transcript_sha256"] = sha256_file(self.source)
        write_json(self.path, self.frozen)
        self.spec["frozen_units_sha256"] = sha256_file(self.path)

    def read(self):
        return read_frozen_units(self.path, self.source, self.spec)

    def context(self):
        self.spec["strategy"] = self.frozen["strategy"] = "context"
        for index, unit in enumerate(self.units):
            previous = self.units[:index]
            following = self.units[index + 1:]
            unit.update(
                previous_text=" ".join(n["text"] for n in previous),
                next_text=" ".join(n["text"] for n in following),
                context_unit_ids={"previous": [n["unit_id"] for n in previous],
                                  "next": [n["unit_id"] for n in following]},
                context_source_ids={"previous": [i for n in previous for i in n["source_ids"]],
                                    "next": [i for n in following for i in n["source_ids"]]},
            )
        self.save()

    def test_exact_partition_and_original_text_unchanged(self):
        before = self.source.read_bytes(), self.path.read_bytes()
        self.assertEqual(self.read(), self.units)
        self.assertEqual(before, (self.source.read_bytes(), self.path.read_bytes()))

    def test_frozen_sha_and_transcript_sha_are_independent(self):
        self.spec["frozen_units_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Frozen unit SHA256"):
            self.read()
        self.save()
        self.transcript["text"] = "Changed"
        write_json(self.source, self.transcript)
        with self.assertRaisesRegex(ValueError, "different English transcript"):
            self.read()

    def test_reference_payload_is_rejected(self):
        for target, key in ((self.transcript, "bulgarian_reference"), (self.frozen, "evaluation"),
                            (self.units[0], "reference_text")):
            target[key] = "forbidden reference payload"
            self.save()
            with self.assertRaises(ValueError):
                self.read()
            target.pop(key)

    def test_source_reference_path_is_not_an_inference_input(self):
        self.transcript["source_identity"]["path"] = "/evaluation/reference.json"
        self.save()
        with self.assertRaisesRegex(ValueError, "identity only"):
            self.read()

    def test_source_hash_and_version_are_required(self):
        for key in ("source_sha256", "reconstruction_version"):
            original = self.frozen.pop(key)
            self.save()
            with self.assertRaises(ValueError):
                self.read()
            self.frozen[key] = original

    def test_configuration_strategy_and_route_must_match(self):
        for key, value in (("max_chars", 50), ("strategy", "blocks"), ("route", "via-en")):
            original = self.spec[key]
            self.spec[key] = value
            with self.assertRaises(ValueError):
                self.read()
            self.spec[key] = original

    def test_gaps_overlaps_reordering_and_rewrites_fail(self):
        for key, value in (("owned_char_span", [1, 7]), ("owned_char_span", [0, 8]),
                           ("text", "Hello! "), ("unit_id", "u2")):
            original = self.units[0][key]
            self.units[0][key] = value
            self.save()
            with self.assertRaises(ValueError):
                self.read()
            self.units[0][key] = original

    def test_missing_tail_or_units_cannot_discard_content(self):
        self.frozen["units"] = self.units[:1]
        self.save()
        with self.assertRaisesRegex(ValueError, "uncovered"):
            self.read()

    def test_split_source_segment_can_be_neighbor_context_without_duplicate_ownership(self):
        self.context()
        self.assertEqual(self.read()[0]["context_source_ids"]["next"], ["r1"])
        self.assertEqual("".join(u["text"] for u in self.read()), self.transcript["text"])

    def test_context_cannot_include_current_duplicate_or_wrong_direction(self):
        self.context()
        original = copy.deepcopy(self.units[0])
        for value in (["u1"], ["u2", "u2"], ["missing"]):
            self.units[0]["context_unit_ids"]["next"] = value
            self.save()
            with self.assertRaises(ValueError):
                self.read()
        self.units[0].update(original)
        self.units[0]["context_unit_ids"] = {"previous": ["u2"], "next": []}
        self.save()
        with self.assertRaises(ValueError):
            self.read()

    def test_context_rewrite_and_provenance_drift_fail(self):
        self.context()
        self.units[0]["next_text"] = "Invented."
        self.save()
        with self.assertRaisesRegex(ValueError, "Context text"):
            self.read()

    def test_noncontext_units_cannot_smuggle_neighbors(self):
        self.units[0]["previous_text"] = "Also translate this."
        self.save()
        with self.assertRaisesRegex(ValueError, "explicit context"):
            self.read()

    def test_future_worker_uses_frozen_units_and_plain_output_without_regrouping(self):
        self.context()
        self.spec["context_output"] = "plain"
        output = self.root / "new-run"
        output.mkdir()
        manifest = {"input": {"sha256": sha256_file(self.source)},
                    "models": {"eurollm": {}}, "artifacts": {"translations": {}}}
        calls = []

        class Backend:
            observed_settings = None

            def __init__(self, *args):
                pass

            def load(self):
                pass

            def translate(self, unit, source, target):
                calls.append((copy.deepcopy(unit), source, target))
                return {"raw_output": "Превод.", "generation": {}}

            def close(self):
                pass

        with patch("benchmarks.experiments.build_units", side_effect=AssertionError("regrouped")), \
             patch("benchmarks.experiments._measure", side_effect=lambda *a: nullcontext()), \
             patch("benchmarks.experiments.parse_context_output", side_effect=AssertionError("JSON IDs required")):
            _translate(self.source, self.spec, manifest, output, Backend)
        self.assertEqual([c[0] for c in calls], self.units)
        self.assertEqual((output / "units.json").read_bytes(), self.path.read_bytes())
        self.assertFalse(manifest["frozen_translation_units"]["regrouped"])
        generated = read_json(output / "translation.bg.json")
        self.assertEqual([u["unit_id"] for u in generated["units"]], ["u1", "u2"])
        self.assertTrue(all(u["text"] == "Превод." for u in generated["units"]))

    def test_changed_frozen_units_fail_before_backend_loading(self):
        self.spec["frozen_units_sha256"] = "0" * 64
        manifest = {"input": {"sha256": sha256_file(self.source)}}
        with self.assertRaises(ValueError), patch("benchmarks.experiments.TranslationBackend") as factory:
            _translate(self.source, self.spec, manifest, self.root, factory)
        factory.assert_not_called()
