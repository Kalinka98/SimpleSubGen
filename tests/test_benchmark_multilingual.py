import copy
import tempfile
import unittest
from pathlib import Path

from benchmarks.artifacts import file_identity, read_json, write_json
from benchmarks.dialogue import (
    BOUNDED_VERSION,
    MULTILINGUAL_BOUNDED_VERSION,
    MULTILINGUAL_VERSION,
    VERSION,
    load_dialogue,
    reconstruct_dialogue,
)
from benchmarks.frozen_translation import freeze_multilingual_units, read_frozen_units
from benchmarks.multilingual_contract import CONTRACT_VERSION, normalize_language, validate_route
from benchmarks.subtitle_reconstruction import reconstruct_translation, segment_target_phrases


class MultilingualBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source_path = self.root / "source.json"
        self.units_path = self.root / "units.json"
        text = "Il dott. Rossi arriva. L'ho visto. No, no!"
        self.source = {
            "schema_version": 1, "kind": "transcript", "contract_version": CONTRACT_VERSION,
            "language": "it", "input_provenance": "asr_v1", "text": text,
            "canonical_text": text, "segments": [{"start": 1.2, "end": 6.4, "text": text}],
            "source_quality_tier": "media_derived_asr_unverified",
            "source_identity": {"sha256": "a" * 64, "size_bytes": 1234, "sample_id": "italian-clip"},
            "audio_lineage": {
                "audio_sha256": "b" * 64, "media_sha256": "c" * 64,
                "audio_stream_index": 1, "source_offset_seconds": 180.0,
                "clip_duration_seconds": 60.0, "timeline": "clip_relative",
            },
        }
        self.parameters = {
            "max_chars": 500, "min_chars": 250, "target_chars": 375,
            "max_seconds": 30.0, "gap_seconds": 1.0, "context_units": 0,
        }
        self.prepare()

    def prepare(self):
        write_json(self.source_path, self.source)
        self.dialogue = load_dialogue(self.source_path, contract_version=CONTRACT_VERSION)
        self.reconstruction = reconstruct_dialogue(self.dialogue, "bounded", **self.parameters)
        self.frozen = freeze_multilingual_units(self.reconstruction, self.source_path)
        self.save_frozen()

    def save_frozen(self):
        write_json(self.units_path, self.frozen)
        self.spec = {
            "contract_version": CONTRACT_VERSION, "strategy": "bounded", "route": "direct",
            "targets": ["en", "bg"], "frozen_units_sha256": file_identity(self.units_path)["sha256"],
            "block_seconds": self.parameters["max_seconds"],
            **{k: v for k, v in self.parameters.items() if k != "max_seconds"},
        }

    def read(self):
        return read_frozen_units(self.units_path, self.source_path, self.spec)

    def translation_fixture(self, target="Dr. Rossi is coming. I saw him. No, no!", language="en"):
        self.assertEqual(len(self.frozen["units"]), 1)
        unit = self.frozen["units"][0]
        translated = {
            "schema_version": 1, "kind": "translation", "contract_version": CONTRACT_VERSION,
            "source_language": "it", "language": language,
            "source_transcript_sha256": self.frozen["transcript_sha256"],
            "units": [{"unit_id": unit["unit_id"], "source_text": unit["text"], "text": target,
                       "raw_output": {"text": target}, "source_ownership": {
                           "owned_char_span": copy.deepcopy(unit["owned_char_span"]),
                           "source_spans": copy.deepcopy(unit["source_spans"]),
                       }}],
        }
        return translated

    def reconstruct(self, translated=None, **kwargs):
        return reconstruct_translation(
            translated or self.translation_fixture(), self.frozen, self.source,
            translation_identity={"sha256": "d" * 64},
            audio_identity=self.source["audio_lineage"], contract_version=CONTRACT_VERSION, **kwargs,
        )

    def test_explicit_italian_source_and_aliases_are_normalized(self):
        self.assertEqual(self.dialogue["language"], "it")
        self.assertEqual(self.dialogue["representation_version"], MULTILINGUAL_VERSION)
        self.source["language"] = "ita"
        self.prepare()
        self.assertEqual(self.frozen["language"], "it")
        self.assertEqual(normalize_language("eng"), "en")
        self.assertEqual(normalize_language("bul"), "bg")

    def test_default_english_contract_does_not_implicitly_accept_opt_in_source(self):
        with self.assertRaises(ValueError):
            load_dialogue(self.source_path)
        self.source["language"] = "en"
        self.prepare()
        with self.assertRaisesRegex(ValueError, "explicit opt-in"):
            load_dialogue(self.source_path)
        self.spec.pop("contract_version")
        with self.assertRaises(ValueError):
            self.read()

    def test_unknown_contract_versions_and_language_codes_are_rejected(self):
        with self.assertRaises(ValueError):
            load_dialogue(self.source_path, contract_version="future")
        self.spec["contract_version"] = "future"
        with self.assertRaises(ValueError):
            self.read()
        for value in ("de", "Italian", None, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_language(value)

    def test_routes_are_explicit_and_same_language_is_rejected(self):
        for route in (("it", "en"), ("ita", "bul"), ("en", "bg"), ("bg", "en")):
            self.assertIn(validate_route(*route), {("it", "en"), ("it", "bg"), ("en", "bg"), ("bg", "en")})
        for route in (("it", "it"), ("en", "it"), ("it", "fr")):
            with self.subTest(route=route), self.assertRaises(ValueError):
                validate_route(*route)

    def test_reference_and_manually_corrected_inputs_cannot_enter_media_contract(self):
        for key, value in (("kind", "reference"), ("input_provenance", "manually_corrected"),
                           ("source_quality_tier", "verified_verbatim")):
            original = self.source[key]
            self.source[key] = value
            write_json(self.source_path, self.source)
            with self.subTest(key=key), self.assertRaises(ValueError):
                load_dialogue(self.source_path, contract_version=CONTRACT_VERSION)
            self.source[key] = original

    def test_reference_payloads_and_paths_are_rejected_at_nested_identity_boundary(self):
        for container, key in ((self.source, "reference_text"), (self.source["source_identity"], "path"),
                               (self.source["audio_lineage"], "review_notes")):
            container[key] = "/not-mounted/reference.json"
            write_json(self.source_path, self.source)
            with self.subTest(key=key), self.assertRaises(ValueError):
                load_dialogue(self.source_path, contract_version=CONTRACT_VERSION)
            del container[key]

    def test_italian_sentence_boundaries_preserve_abbreviations_and_contractions(self):
        result = reconstruct_dialogue(self.dialogue, "sentences")
        texts = [u["text"] for u in result["translation_units"]]
        self.assertEqual(texts, ["Il dott. Rossi arriva. ", "L'ho visto. ", "No, no!"])
        self.assertEqual("".join(texts), self.source["text"])
        self.assertEqual(result["representation_version"], MULTILINGUAL_VERSION)

    def test_language_specific_phrase_boundaries_preserve_bulgarian_abbreviations(self):
        for language, text, expected in (
            ("it", "La sig.ra Rossi viene. Aspetta!", ["La sig.ra Rossi viene. ", "Aspetta!"]),
            ("bg", "Д-р Иванов е в гр. София. Чакай!", ["Д-р Иванов е в гр. София. ", "Чакай!"]),
            ("en", "Dr. Rossi waits. Again!", ["Dr. Rossi waits. ", "Again!"]),
        ):
            with self.subTest(language=language):
                self.assertEqual([p["text"] for p in segment_target_phrases(text, language=language)], expected)

    def test_frozen_version_is_separate_from_legacy_bounded_version(self):
        self.assertEqual(self.frozen["reconstruction_version"], MULTILINGUAL_BOUNDED_VERSION)
        self.assertNotEqual(MULTILINGUAL_BOUNDED_VERSION, BOUNDED_VERSION)
        self.assertNotEqual(MULTILINGUAL_VERSION, VERSION)
        self.assertEqual(self.reconstruction["grouping_version"], MULTILINGUAL_BOUNDED_VERSION)

    def test_frozen_source_and_original_asr_are_independently_bound(self):
        self.assertEqual(self.frozen["transcript_sha256"], file_identity(self.source_path)["sha256"])
        self.assertEqual(self.frozen["source_sha256"], self.source["source_identity"]["sha256"])
        self.assertNotEqual(self.frozen["source_sha256"], self.frozen["transcript_sha256"])
        self.assertEqual(self.read(), self.frozen["units"])
        self.frozen["source_sha256"] = "f" * 64
        self.save_frozen()
        with self.assertRaisesRegex(ValueError, "different original"):
            self.read()

    def test_audio_and_media_lineage_are_exact_and_source_offset_is_not_applied_to_cues(self):
        self.assertEqual(self.frozen["audio_lineage"]["source_offset_seconds"], 180.0)
        self.assertEqual(self.frozen["units"][0]["start"], 1.2)
        self.assertEqual(self.frozen["units"][0]["end"], 6.4)
        for key, value in (("audio_sha256", "f" * 64), ("media_sha256", "f" * 64),
                           ("audio_stream_index", 2), ("source_offset_seconds", 0),
                           ("clip_duration_seconds", 61), ("timeline", "media_relative")):
            original = self.frozen["audio_lineage"][key]
            self.frozen["audio_lineage"][key] = value
            self.save_frozen()
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "audio lineage"):
                self.read()
            self.frozen["audio_lineage"][key] = original

    def test_invalid_audio_lineage_fails_closed(self):
        for key, value in (("audio_stream_index", True), ("source_offset_seconds", -1),
                           ("clip_duration_seconds", float("inf")), ("timeline", "media_relative")):
            bad = copy.deepcopy(self.source)
            bad["audio_lineage"][key] = value
            if value == float("inf"):
                from benchmarks.multilingual_contract import validate_source

                with self.subTest(key=key), self.assertRaises(ValueError):
                    validate_source(bad)
            else:
                write_json(self.source_path, bad)
                with self.subTest(key=key), self.assertRaises(ValueError):
                    load_dialogue(self.source_path, contract_version=CONTRACT_VERSION)

    def test_authoritative_whitespace_and_repetitions_are_never_normalized(self):
        self.source["text"] = self.source["canonical_text"] = "No.  No!\nL'ho visto."
        self.source["segments"] = [{"text": "No.", "start": 1, "end": 2},
                                   {"text": "No!\nL'ho visto.", "start": 3, "end": 6}]
        self.prepare()
        self.assertEqual("".join(u["text"] for u in self.read()), self.source["text"])
        self.assertNotEqual(self.source["text"], " ".join(s["text"] for s in self.source["segments"]))

    def test_frozen_unit_and_nested_provenance_payloads_are_rejected(self):
        for container, key in ((self.frozen["units"][0], "reference_text"),
                               (self.frozen["units"][0]["source_spans"][0], "review_notes"),
                               (self.frozen["units"][0]["source_spans"][0]["timing"], "reference")):
            container[key] = "forbidden"
            self.save_frozen()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.read()
            del container[key]

    def test_changed_source_bytes_and_frozen_bytes_are_rejected(self):
        self.units_path.write_text(self.units_path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "Frozen unit SHA256"):
            self.read()
        self.save_frozen()
        self.source_path.write_text(self.source_path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "different prepared ASR transcript"):
            self.read()

    def test_unowned_characters_and_changed_source_spans_are_rejected(self):
        unit = self.frozen["units"][0]
        unit["owned_char_span"][0] = 1
        self.save_frozen()
        with self.assertRaises(ValueError):
            self.read()
        unit["owned_char_span"][0] = 0
        unit["source_spans"][0]["text"] = "changed"
        self.save_frozen()
        with self.assertRaisesRegex(ValueError, "owned source text"):
            self.read()

    def test_frozen_preparation_requires_loaded_source_identity(self):
        self.reconstruction["source_artifact"]["sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "exact loaded"):
            freeze_multilingual_units(self.reconstruction, self.source_path)

    def test_freeze_and_validation_preserve_artifact_bytes(self):
        before = self.source_path.read_bytes(), self.units_path.read_bytes()
        self.read()
        freeze_multilingual_units(self.reconstruction, self.source_path)
        self.assertEqual(before, (self.source_path.read_bytes(), self.units_path.read_bytes()))
        self.assertNotIn("original_document", read_json(self.units_path))
        self.assertNotIn("native_evidence", read_json(self.source_path))

    def test_target_routes_keep_raw_outputs_and_exact_content(self):
        for language, target in (("en", "Dr. Rossi is coming. I saw him. No, no!"),
                                 ("bg", "Д-р Роси идва. Видях го. Не, не!")):
            translated = self.translation_fixture(target, language)
            before = copy.deepcopy((self.source, self.frozen, translated))
            result = self.reconstruct(translated)
            self.assertEqual(result["source_language"], "it")
            self.assertEqual(result["language"], language)
            self.assertEqual(result["contract_version"], CONTRACT_VERSION)
            self.assertEqual("".join(p["text"] for p in result["units"][0]["target_phrases"]), target)
            self.assertEqual(result["content_coverage"]["generated_target_characters"], len(target))
            self.assertTrue(result["content_coverage"]["exactly_once_in_original_order"])
            self.assertEqual(result["units"][0]["raw_output"], {"text": target})
            self.assertEqual(before, (self.source, self.frozen, translated))

    def test_reconstruction_rejects_language_and_source_hash_drift(self):
        for container, key, value in ((self.frozen, "language", "en"),
                                       (self.frozen, "source_sha256", "f" * 64),
                                       (self.frozen["audio_lineage"], "audio_sha256", "f" * 64)):
            old = container[key]
            container[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.reconstruct()
            container[key] = old
        translated = self.translation_fixture()
        translated["source_language"] = "en"
        with self.assertRaises(ValueError):
            self.reconstruct(translated)

    def test_reconstruction_requires_explicit_contract_and_target(self):
        translated = self.translation_fixture()
        with self.assertRaisesRegex(ValueError, "explicit reconstruction"):
            reconstruct_translation(translated, self.frozen, self.source,
                                    translation_identity={"sha256": "d" * 64})
        translated["language"] = "it"
        with self.assertRaisesRegex(ValueError, "route"):
            self.reconstruct(translated)

    def test_reconstruction_source_and_target_ownership_cannot_change(self):
        translated = self.translation_fixture()
        translated["units"][0]["source_ownership"]["owned_char_span"][0] = 2
        with self.assertRaisesRegex(ValueError, "source ownership"):
            self.reconstruct(translated)
        translated = self.translation_fixture()
        translated["units"].append(copy.deepcopy(translated["units"][0]))
        with self.assertRaisesRegex(ValueError, "exactly one output"):
            self.reconstruct(translated)


if __name__ == "__main__":
    unittest.main()
