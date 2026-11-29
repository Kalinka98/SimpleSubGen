import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.dialogue import VERSION, load_dialogue, reconstruct_dialogue


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "english-source.json"

    def load(self, value):
        self.path.write_text(json.dumps({"schema_version": 1, **value}), encoding="utf-8")
        return load_dialogue(self.path)

    def reference(self, texts, **extra):
        return self.load(
            {
                "kind": "reference",
                "language": "en",
                "quality_tier": "human_reviewed_subtitle",
                "segments": [
                    {"start": i * 10, "end": i * 10 + 2, "text": text}
                    for i, text in enumerate(texts)
                ],
                **extra,
            }
        )

    def transcript(
        self, text, segments=None, words=None, chunks=None, provenance="asr_experimental"
    ):
        return self.load(
            {
                "kind": "transcript",
                "language": "en",
                "input_provenance": provenance,
                "text": text,
                "segments": segments or [],
                "settings": {"backend": "parakeet" if words else "qwen-asr"},
                "native_evidence": {"word_timestamps": words},
                "raw": {"chunks": chunks or []},
                "input_identity": {"sha256": "a" * 64},
            }
        )

    def assert_coverage(self, source, result):
        units = result["translation_units"]
        self.assertEqual("".join(u["text"] for u in units), source["canonical_text"])
        cursor = 0
        for unit in units:
            self.assertEqual(unit["owned_char_span"][0], cursor)
            cursor = unit["owned_char_span"][1]
            self.assertEqual(
                unit["text"], source["canonical_text"][slice(*unit["owned_char_span"])]
            )
            for span in unit["source_spans"]:
                record = source["recognition_units"][span["recognition_index"]]
                self.assertEqual(
                    span["text"], record["text"][slice(*span["recognition_char_span"])]
                )
        self.assertEqual(cursor, len(source["canonical_text"]))
        self.assertTrue(result["ownership"]["exact_character_coverage"])

    def test_exact_reference_identity_and_original_content(self):
        source = self.reference(["  Wait, wait!\nMr. O'Neill? ", "No—don't change Élodie."])
        raw = self.path.read_bytes()
        result = reconstruct_dialogue(source)
        self.assertEqual(source["source_artifact"]["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(source["original_document"], json.loads(raw))
        self.assertEqual(
            source["canonical_text"], "  Wait, wait!\nMr. O'Neill?  No—don't change Élodie."
        )
        self.assertEqual(result["source_identity"]["quality_tier"], "human_reviewed_subtitle")
        self.assertEqual(self.path.read_bytes(), raw)
        self.assert_coverage(source, result)

    def test_sentence_boundaries_inside_original_segment(self):
        source = self.reference(["First sentence. Second sentence! Third?"])
        result = reconstruct_dialogue(source)
        self.assertEqual(
            [u["text"] for u in result["translation_units"]],
            ["First sentence. ", "Second sentence! ", "Third?"],
        )
        self.assertEqual(len(source["recognition_units"]), 1)
        self.assertEqual(
            [u["source_spans"][0]["recognition_char_span"] for u in result["translation_units"]],
            [[0, 16], [16, 33], [33, 39]],
        )
        self.assert_coverage(source, result)

    def test_abbreviations_contractions_repetitions_entities(self):
        source = self.reference(["Dr. A. Smith can't go. Go, go! It costs 1.25 dollars."])
        result = reconstruct_dialogue(source)
        self.assertEqual(
            [u["text"] for u in result["translation_units"]],
            ["Dr. A. Smith can't go. ", "Go, go! ", "It costs 1.25 dollars."],
        )
        self.assert_coverage(source, result)

    def test_adjacent_incomplete_clauses_join_despite_subtitle_gap(self):
        source = self.reference(["If this is", "what you mean,", "then yes."])
        result = reconstruct_dialogue(source, gap_seconds=0.1)
        self.assertEqual(len(result["translation_units"]), 1)
        self.assertEqual(
            result["translation_units"][0]["text"], "If this is what you mean, then yes."
        )
        self.assertNotIn("native_word_pause", str(result["boundary_evidence"]))

    def test_explicit_speaker_evidence_is_a_turn_barrier(self):
        source = self.reference(
            [],
            segments=[
                {"text": "I meant", "start": 0, "end": 1, "speaker_id": "A"},
                {"text": "something else", "start": 1, "end": 2, "speaker_id": "B"},
            ],
        )
        result = reconstruct_dialogue(source, "blocks")
        self.assertEqual(
            [u["text"] for u in result["translation_units"]], ["I meant ", "something else"]
        )
        self.assertEqual(result["translation_units"][0]["boundary_reason"], "explicit_speaker_turn")
        self.assert_coverage(source, result)

    def test_speaker_labels_are_not_inferred(self):
        source = self.reference(["ALICE: I meant", "BOB: something else"])
        result = reconstruct_dialogue(source, "blocks")
        self.assertEqual(len(result["translation_units"]), 1)
        self.assertTrue(all(r["speaker"] is None for r in source["recognition_units"]))

    def test_native_word_pause_can_split_incomplete_text(self):
        source = self.transcript(
            "I meant something else",
            words=[
                {"text": "I", "start": 0, "end": 0.2},
                {"text": "meant", "start": 0.3, "end": 0.8},
                {"text": "something", "start": 4, "end": 4.5},
                {"text": "else", "start": 4.5, "end": 5},
            ],
        )
        result = reconstruct_dialogue(source, "blocks", gap_seconds=1)
        self.assertEqual(
            [u["text"] for u in result["translation_units"]], ["I meant ", "something else"]
        )
        self.assertEqual(result["translation_units"][0]["boundary_reason"], "native_word_pause")
        self.assertIsNone(result["translation_units"][0]["timing"]["word_timestamps"])
        self.assertEqual(source["recognition_units"][0]["timing"]["word_timestamps"], [0, 0.2])
        self.assert_coverage(source, result)

    def test_whisper_adjusted_segments_never_become_word_pause_evidence(self):
        source = self.transcript(
            "I meant something else",
            segments=[
                {"text": "I meant", "start": 0, "end": 1},
                {"text": "something else", "start": 20, "end": 22},
            ],
            provenance="asr_v1",
        )
        result = reconstruct_dialogue(source, "blocks", gap_seconds=0.5, max_seconds=2)
        self.assertEqual(len(result["translation_units"]), 1)
        self.assertTrue(
            all(r["timing"]["kind"] == "adjusted_segment" for r in source["recognition_units"])
        )
        self.assertTrue(
            all(r["timing"]["word_timestamps"] is None for r in source["recognition_units"])
        )
        self.assert_coverage(source, result)

    def test_qwen_chunk_windows_remain_coarse_and_do_not_force_units(self):
        source = self.transcript(
            "I meant something else",
            chunks=[
                {
                    "index": 0,
                    "offset_seconds": 0,
                    "duration_seconds": 30,
                    "result": {"text": "I meant"},
                },
                {
                    "index": 1,
                    "offset_seconds": 40,
                    "duration_seconds": 30,
                    "result": {"text": "something else"},
                },
            ],
        )
        result = reconstruct_dialogue(source, "blocks", max_seconds=1, gap_seconds=0.1)
        self.assertEqual(len(result["translation_units"]), 1)
        self.assertEqual(
            [r["timing"]["kind"] for r in source["recognition_units"]], ["chunk_window"] * 2
        )
        self.assertEqual([r["source_chunk_index"] for r in source["recognition_units"]], [0, 1])
        self.assertEqual(result["translation_units"][0]["timing"]["source_kinds"], ["chunk_window"])
        self.assertTrue(
            all(r["timing"]["word_timestamps"] is None for r in source["recognition_units"])
        )

    def test_native_duration_bound_only_uses_native_words(self):
        source = self.transcript(
            "One two three",
            words=[
                {"text": "One", "start": 0, "end": 1},
                {"text": "two", "start": 1, "end": 2},
                {"text": "three", "start": 2, "end": 3},
            ],
        )
        result = reconstruct_dialogue(source, "blocks", max_seconds=2)
        self.assertEqual([u["text"] for u in result["translation_units"]], ["One two ", "three"])
        self.assertEqual(
            result["translation_units"][0]["boundary_reason"], "native_word_duration_bound"
        )

    def test_native_tokenization_cannot_split_a_canonical_contraction(self):
        source = self.transcript(
            "can't go",
            words=[
                {"text": "can", "start": 0, "end": 0.2},
                {"text": "'t", "start": 5, "end": 5.2},
                {"text": "go", "start": 5.3, "end": 5.5},
            ],
        )
        result = reconstruct_dialogue(source, "blocks", gap_seconds=1)
        self.assertEqual([u["text"] for u in result["translation_units"]], ["can't go"])
        self.assert_coverage(source, result)

    def test_owned_token_spans_are_exact_and_never_model_token_ids(self):
        source = self.reference(["Don't change $50 or O'Neill."])
        result = reconstruct_dialogue(source, "blocks", max_chars=10)
        for unit in result["translation_units"]:
            for token in unit["owned_token_spans"]:
                self.assertEqual(
                    token["text"], source["canonical_text"][slice(*token["char_span"])]
                )
                self.assertIn("not model tokenizer", token["provenance"])
                self.assertTrue(token["complete_token"])
        self.assert_coverage(source, result)

    def test_character_bound_keeps_oversized_indivisible_word(self):
        source = self.reference(["Small extraordinaryword next"])
        result = reconstruct_dialogue(source, "blocks", max_chars=8)
        self.assertEqual(
            [u["text"] for u in result["translation_units"]],
            ["Small ", "extraordinaryword ", "next"],
        )
        self.assertEqual([u["oversize"] for u in result["translation_units"]], [False, True, False])
        self.assert_coverage(source, result)

    def test_segments_is_explicit_baseline_not_native_words(self):
        source = self.transcript(
            "One two.",
            segments=[{"text": "One two.", "start": 0, "end": 1}],
            words=[
                {"text": "One", "start": 0, "end": 0.5},
                {"text": "two.", "start": 0.5, "end": 1},
            ],
        )
        result = reconstruct_dialogue(source, "segments", max_chars=3)
        self.assertEqual([u["text"] for u in result["translation_units"]], ["One two."])
        self.assertTrue(result["translation_units"][0]["oversize"])

    def test_context_is_disjoint_neighbor_ownership_and_not_current_text(self):
        source = self.reference(["First. Second. Third."])
        result = reconstruct_dialogue(source, "context", max_chars=100)
        middle = result["translation_units"][1]
        self.assertEqual(middle["text"], "Second. ")
        self.assertEqual(middle["previous_text"], "First. ")
        self.assertEqual(middle["next_text"], "Third.")
        self.assertNotIn(
            middle["unit_id"],
            [item for group in middle["context_unit_ids"].values() for item in group],
        )
        self.assertFalse(result["ownership"]["context_has_ownership"])
        self.assert_coverage(source, result)

    def test_context_bound_omits_complete_neighbors_without_truncation(self):
        source = self.reference(["First. Second. Third."])
        result = reconstruct_dialogue(source, "context", max_chars=9)
        middle = result["translation_units"][1]
        self.assertEqual(middle["previous_text"], "")
        self.assertEqual(middle["next_text"], "")
        self.assertEqual(len(middle["context_omissions"]), 2)
        self.assert_coverage(source, result)

    def test_unmapped_records_are_retained_without_replacing_canonical(self):
        source = self.transcript(
            "Keep exact canonical words.",
            segments=[
                {"text": "different raw words", "start": 0, "end": 1},
            ],
        )
        result = reconstruct_dialogue(source)
        self.assertEqual(result["unmapped_recognition_ids"], ["r000001"])
        self.assertEqual(
            result["recognition_units"][0]["original_record"]["text"], "different raw words"
        )
        self.assertEqual(result["translation_units"][0]["text"], "Keep exact canonical words.")
        self.assertIsNone(result["translation_units"][0]["start"])

    def test_cross_model_raw_decisions_and_identity_are_preserved(self):
        raw = {
            "unit_id": "raw1",
            "kind": "native_word",
            "text": "Hello",
            "selected": False,
            "ownership_decision": {"selected": False, "reason": "midpoint_outside"},
        }
        source = self.load(
            {
                "kind": "cross_model_hypothesis",
                "canonical_text": "Hello.",
                "original_document": {"language": "en", "input_provenance": "asr_experimental"},
                "source_identity": {"transcript_sha256": "b" * 64, "run_id": "exact-run"},
                "configuration": {"backend": "parakeet"},
                "model_identity": {"revision": "exact-revision"},
                "canonical_units": [
                    {
                        "text": "Hello.",
                        "canonical_char_span": [0, 6],
                        "json_pointer": "/native_evidence/word_timestamps/0/text",
                        "timing": {
                            "kind": "native_word",
                            "start_seconds": 0,
                            "end_seconds": 1,
                            "word_timestamps": [0, 1],
                        },
                    }
                ],
                "raw_units": [raw],
                "canonical_tokens": [
                    {
                        "token_id": "t000000",
                        "text": "Hello",
                        "char_span": [0, 5],
                        "sources": [
                            {
                                "layer": "raw_recognition",
                                "chunk_index": 2,
                                "ownership_decision": raw["ownership_decision"],
                                "json_pointer": "/raw/chunks/2/result/timestamp/word/0/word",
                            }
                        ],
                    }
                ],
            }
        )
        result = reconstruct_dialogue(source)
        self.assertEqual(result["recognition_evidence"]["raw_units"], [raw])
        self.assertEqual(result["source_identity"]["candidate_identity"]["run_id"], "exact-run")
        self.assertEqual(result["source_identity"]["model_identity"]["revision"], "exact-revision")
        record = source["recognition_units"][0]
        self.assertEqual(record["source_chunk_indices"], [2])
        self.assertEqual(record["saved_token_links"][0]["canonical_token_id"], "t000000")
        self.assertEqual(
            record["saved_token_links"][0]["saved_sources"][0]["ownership_decision"],
            raw["ownership_decision"],
        )
        self.assert_coverage(source, result)

    def test_cross_model_baseline_uses_original_segments_not_native_words(self):
        source = self.load(
            {
                "kind": "cross_model_hypothesis",
                "canonical_text": "One two.",
                "model_family": "parakeet",
                "original_document": {
                    "language": "en",
                    "input_provenance": "asr_experimental",
                    "segments": [{"text": "One two.", "start": 0, "end": 1}],
                },
                "canonical_units": [
                    {
                        "text": text,
                        "canonical_char_span": span,
                        "timing": {
                            "kind": "native_word",
                            "start_seconds": start,
                            "end_seconds": end,
                            "word_timestamps": [start, end],
                        },
                    }
                    for text, span, start, end in [
                        ("One", [0, 3], 0, 0.5),
                        ("two.", [4, 8], 0.5, 1),
                    ]
                ],
            }
        )
        result = reconstruct_dialogue(source, "segments")
        self.assertEqual([u["text"] for u in result["translation_units"]], ["One two."])
        self.assertEqual(len(source["recognition_units"]), 3)

    def test_determinism_no_input_mutation_or_final_cue_creation(self):
        source = self.reference(["One. Two."])
        before = copy.deepcopy(source)
        first, second = reconstruct_dialogue(source), reconstruct_dialogue(source)
        self.assertEqual(first, second)
        self.assertEqual(source, before)
        self.assertEqual(first["representation_version"], VERSION)
        self.assertIsNone(first["final_subtitle_cues"])

    def test_reference_isolation_rejects_invalid_asr_provenance_and_bg(self):
        with self.assertRaisesRegex(ValueError, "media-derived"):
            self.transcript("Corrected", provenance="manually_corrected")
        with self.assertRaisesRegex(ValueError, "English"):
            self.reference(["Български"], language="bg")
        with self.assertRaisesRegex(ValueError, "development"):
            self.reference(["Holdout"], provenance={"dataset_split": "holdout"})

    def test_validation_rejects_nonfinite_or_invalid_bounds(self):
        source = self.reference(["Text."])
        for options in (
            {"max_chars": 0},
            {"max_chars": True},
            {"max_seconds": float("inf")},
            {"gap_seconds": -1},
            {"context_units": -1},
            {"strategy": "winner"},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                reconstruct_dialogue(source, **options)

    def test_empty_and_whitespace_inputs_are_lossless(self):
        for texts in ([], [""], ["  \n "]):
            source = self.reference(texts)
            result = reconstruct_dialogue(source)
            self.assert_coverage(source, result)


if __name__ == "__main__":
    unittest.main()
