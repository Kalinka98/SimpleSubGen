import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.artifacts import sha256_file, write_json
from benchmarks.dialogue import BOUNDED_VERSION, load_dialogue, reconstruct_dialogue
from benchmarks.frozen_translation import read_frozen_units


class BoundedDialogueTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def source(self, texts):
        path = self.root / "source.json"
        write_json(path, {
            "schema_version": 1, "kind": "reference", "language": "en",
            "quality_tier": "human_reviewed_subtitle",
            "segments": [
                {"start": index * 10, "end": index * 10 + 2, "text": text}
                for index, text in enumerate(texts)
            ],
        })
        document = load_dialogue(path)
        document["source_artifact"] = {
            "path": "/fixture/source.json", "sha256": "a" * 64,
            "size_bytes": 123, "mtime_ns": 0,
        }
        return document

    def assert_lossless(self, document, result):
        text = document["canonical_text"]
        self.assertEqual("".join(unit["text"] for unit in result["translation_units"]), text)
        previous = 0
        for unit in result["translation_units"]:
            start, end = unit["owned_char_span"]
            self.assertEqual(start, previous)
            self.assertEqual(unit["text"], text[start:end])
            self.assertTrue(all(token["complete_token"] for token in unit["owned_token_spans"]))
            self.assertIsNone(unit["timing"]["word_timestamps"])
            self.assertNotIn("previous_text", unit)
            self.assertNotIn("next_text", unit)
            for span in unit["source_spans"]:
                original = document["recognition_units"][span["recognition_index"]]
                self.assertEqual(span["timing"], original["timing"])
                self.assertEqual(span["text"], original["text"][slice(*span["recognition_char_span"])])
            previous = end
        self.assertEqual(previous, len(text))

    def test_versioned_defaults_and_exact_preservation(self):
        document = self.source([
            "  Wait, wait! Mr. O'Neill can't stay. ",
            "No—don't change Élodie. " * 35,
        ])
        before = copy.deepcopy(document)
        result = reconstruct_dialogue(document, "bounded")
        self.assertEqual(result["grouping_version"], BOUNDED_VERSION)
        self.assertEqual(result["configuration"], {
            "strategy": "bounded", "max_chars": 500, "min_chars": 250,
            "target_chars": 350, "max_seconds": 45.0, "gap_seconds": 1.5,
            "context_units": 1,
        })
        self.assertEqual(document, before)
        self.assert_lossless(document, result)
        self.assertTrue(all(not unit["oversize"] for unit in result["translation_units"]))
        self.assertEqual(result["source_identity"]["quality_tier"], "human_reviewed_subtitle")

    def test_fragments_and_short_question_response_stay_with_adjacent_dialogue(self):
        document = self.source([
            "Can you do it?", "No.", "Now,", "we should start.",
            "The...", "last one was missing.", "Let's try again. " * 3,
        ])
        result = reconstruct_dialogue(document, "bounded", min_chars=20, target_chars=50, max_chars=90)
        texts = [unit["text"] for unit in result["translation_units"]]
        self.assertTrue(any("Can you do it? No." in text for text in texts))
        self.assertTrue(any("Now, we should start." in text for text in texts))
        self.assertTrue(any("The... last one was missing." in text for text in texts))
        self.assertFalse(any(text.strip() in {"No.", "Now,", "The..."} for text in texts))
        self.assert_lossless(document, result)

    def test_complete_long_sentence_is_not_truncated_at_character_limit(self):
        long_sentence = "unfamiliar terminology " * 35 + "continues."
        document = self.source([long_sentence, "No.", "The next sentence follows."])
        result = reconstruct_dialogue(document, "bounded")
        self.assertEqual(result["translation_units"][0]["text"], long_sentence + " ")
        self.assertTrue(result["translation_units"][0]["oversize"])
        self.assertIn("Indivisible complete sentence", result["translation_units"][0]["screening_notes"][0])
        self.assert_lossless(document, result)

    def test_ellipsis_continuation_can_exceed_maximum_without_invented_boundary(self):
        document = self.source(["The…", "continuing clause " * 40 + "ends."])
        result = reconstruct_dialogue(document, "bounded")
        self.assertEqual(len(result["translation_units"]), 1)
        self.assertTrue(result["translation_units"][0]["oversize"])
        self.assert_lossless(document, result)

    def test_determinism_and_explicit_configuration_identity(self):
        document = self.source(["This is an entire sentence. " * 50])
        first = reconstruct_dialogue(document, "bounded")
        self.assertEqual(first, reconstruct_dialogue(document, "bounded"))
        changed = reconstruct_dialogue(document, "bounded", target_chars=400)
        self.assertNotEqual(first["reconstruction_id"], changed["reconstruction_id"])
        self.assert_lossless(document, changed)
        self.assertTrue(all(len(unit["text"]) <= 500 for unit in first["translation_units"]))

    def test_short_whole_scene_is_retained_below_target(self):
        document = self.source(["No."])
        result = reconstruct_dialogue(document, "bounded")
        self.assertEqual([unit["text"] for unit in result["translation_units"]], ["No."])
        self.assertIn("Below the flexible minimum", result["translation_units"][0]["screening_notes"][0])

    def test_native_pauses_do_not_split_incomplete_sentence_or_invent_timing(self):
        text = "If this is what you mean, then yes."
        path = self.root / "native.json"
        write_json(path, {
            "schema_version": 1, "kind": "transcript", "language": "en",
            "input_provenance": "asr_experimental", "text": text,
            "settings": {"backend": "parakeet"},
            "segments": [{"text": text, "start": 0, "end": 101}],
            "native_evidence": {"word_timestamps": [
                {"text": "If", "start": 0, "end": 0.2},
                {"text": "this", "start": 100, "end": 100.2},
            ]},
        })
        document = load_dialogue(path)
        result = reconstruct_dialogue(document, "bounded", gap_seconds=0.1, max_seconds=0.1)
        self.assertEqual(len(result["translation_units"]), 1)
        self.assertNotIn("native_word_pause", str(result["boundary_evidence"]))
        self.assertEqual(result["translation_units"][0]["timing"]["kind"], "source_bounds_only")
        self.assert_lossless(document, result)

    def test_invalid_bounds_fail(self):
        document = self.source(["Hello."])
        for kwargs in (
            {"min_chars": 0}, {"min_chars": True}, {"target_chars": 1.5},
            {"min_chars": 400, "target_chars": 350}, {"max_chars": 300},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                reconstruct_dialogue(document, "bounded", **kwargs)

    def test_legacy_four_strategy_exports_match_captured_v1_hashes(self):
        document = self.source([
            "First sentence. Second sentence! Third?",
            "The... next sentence continues. No. No. Now, continue.",
            "A longer sentence keeps all original punctuation and words exactly as supplied.",
        ])
        expected = {
            "segments": "0c4600b41ca207905a712515ccde7b00b113788ff91a1e4e724fa83a28281694",
            "sentences": "855dd1b6bcecc02fc6372e3df4f9fcde5b3790d8a9e71139f0ea2141e40c6f88",
            "blocks": "5993a513447788ddd863bb6647eead78eba358dc9f6814f11b9eefe5416eb326",
            "context": "9af3021399430b6f4b35fc409d16c3757c67b3d3196ca1f0a38c2c31f28b86b6",
        }
        for strategy, digest in expected.items():
            with self.subTest(strategy=strategy):
                result = reconstruct_dialogue(document, strategy)
                payload = json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
                self.assertEqual(hashlib.sha256(payload).hexdigest(), digest)
                self.assertEqual(result["configuration"]["max_chars"], 1200)
                self.assertNotIn("grouping_version", result)
                self.assertNotIn("min_chars", result["configuration"])

    def frozen(self):
        canonical = "Hello. No. Now, we continue. The... unfinished clause continues."
        transcript = self.root / "transcript.json"
        path = self.root / "units.json"
        write_json(transcript, {
            "schema_version": 1, "kind": "transcript", "language": "en",
            "input_provenance": "manually_corrected", "text": canonical,
            "canonical_text": canonical, "segments": [{"start": 0, "end": 5, "text": canonical}],
            "source_quality_tier": "human_reviewed_subtitle",
            "source_identity": {"sha256": "a" * 64},
        })
        frozen = {
            "schema_version": 1, "kind": "frozen_translation_units", "language": "en",
            "strategy": "bounded", "source_sha256": "a" * 64,
            "transcript_sha256": sha256_file(transcript),
            "reconstruction_version": BOUNDED_VERSION, "canonical_text": canonical,
            "configuration": {
                "min_chars": 250, "target_chars": 350, "max_chars": 500,
                "max_seconds": 45.0, "gap_seconds": 1.5, "context_units": 1,
            },
            "units": [{
                "unit_id": "u000001", "source_ids": ["r000001"], "start": 0, "end": 5,
                "text": canonical, "owned_char_span": [0, len(canonical)],
            }],
        }
        spec = {
            "strategy": "bounded", "route": "direct", "min_chars": 250,
            "target_chars": 350, "max_chars": 500, "block_seconds": 45.0,
            "gap_seconds": 1.5, "context_units": 1,
        }
        return transcript, path, frozen, spec

    def test_frozen_bounded_units_require_exact_version_parameters_and_input_bytes(self):
        transcript, path, frozen, spec = self.frozen()
        write_json(path, frozen)
        spec["frozen_units_sha256"] = sha256_file(path)
        self.assertEqual(read_frozen_units(path, transcript, spec), frozen["units"])
        for key, value in (("min_chars", 200), ("target_chars", 400), ("max_chars", 550)):
            wrong = {**spec, key: value}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "parameters differ"):
                read_frozen_units(path, transcript, wrong)
        frozen["reconstruction_version"] = "dialogue-reconstruction-v1"
        write_json(path, frozen)
        spec["frozen_units_sha256"] = sha256_file(path)
        with self.assertRaisesRegex(ValueError, "bounded grouping version"):
            read_frozen_units(path, transcript, spec)

    def test_frozen_bounded_units_reject_neighbor_context_and_reference_payload(self):
        transcript, path, frozen, spec = self.frozen()
        for key in ("previous_text", "reference_text"):
            frozen["units"][0][key] = "Do not expose or translate neighboring/reference text"
            write_json(path, frozen)
            spec["frozen_units_sha256"] = sha256_file(path)
            with self.subTest(key=key), self.assertRaises(ValueError):
                read_frozen_units(path, transcript, spec)
            frozen["units"][0].pop(key)


if __name__ == "__main__":
    unittest.main()
