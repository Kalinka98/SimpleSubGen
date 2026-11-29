import copy
import json
import re
import unittest
from unittest.mock import patch

from benchmarks.cross_model_alignment import ALGORITHM_VERSION, align_pair


def hypothesis(text, identity="left", *, family="whisper", timing="unavailable", times=None):
    tokens = []
    for index, match in enumerate(re.finditer(r"[^\W_]+(?:['’][^\W_]+)*", text, re.UNICODE)):
        start, end = times[index] if times else (None, None)
        tokens.append(
            {
                "token_id": f"t{index:06d}",
                "index": index,
                "text": match.group(),
                "char_span": [match.start(), match.end()],
                "sources": [
                    {
                        "json_pointer": "/raw/chunks/0/result/text",
                        "char_span": [match.start(), match.end()],
                        "chunk_index": 0,
                        "native_record_index": index,
                        "status": "exact",
                        "ownership_decision": {"selected": True},
                    }
                ],
                "timing": {
                    "kind": timing,
                    "start_seconds": start,
                    "end_seconds": end,
                    "word_timestamps": None,
                    "uncertainty": [],
                },
            }
        )
    return {
        "schema_version": 1,
        "kind": "cross_model_hypothesis",
        "hypothesis_id": identity,
        "sample_id": "synthetic-development",
        "model_family": family,
        "input_identity": {
            "audio_sha256": "audio",
            "media_sha256": "media",
            "selected_stream_index": 1,
            "source_offset_seconds": 100.0,
        },
        "canonical_text": text,
        "canonical_tokens": tokens,
        "raw_units": [{"text": text, "untouched": {"native_extra": [1, 2]}}],
    }


class CrossModelAlignmentTests(unittest.TestCase):
    def pair(self, left, right, **kwargs):
        return align_pair(hypothesis(left), hypothesis(right, "right"), **kwargs)

    def assert_complete_coverage(self, result):
        for side, expected in (
            ("left", result["summary"]["left_token_count"]),
            ("right", result["summary"]["right_token_count"]),
        ):
            ranges = [region[side]["token_range"] for region in result["regions"]]
            indices = [index for start, end in ranges for index in range(start, end)]
            self.assertEqual(indices, list(range(expected)))

    def test_exact_agreement_preserves_original_punctuation_and_case(self):
        result = self.pair('"Hello," she said. Hello!', "hello she said hello")
        self.assertEqual(result["relation_counts"], {"exact_lexical_agreement": 4})
        self.assertEqual(result["canonical_texts"]["left"], '"Hello," she said. Hello!')
        self.assertEqual(result["regions"][0]["left"]["char_span"], [1, 6])
        self.assert_complete_coverage(result)

    def test_intentional_repetition_is_not_collapsed(self):
        result = self.pair("very very good", "very very good")
        self.assertEqual(result["summary"]["left_token_count"], 3)
        self.assertEqual(result["relation_counts"], {"exact_lexical_agreement": 3})
        self.assert_complete_coverage(result)

    def test_repeated_phrase_missing_occurrence_has_ambiguous_alignment(self):
        result = self.pair("go go now", "go now")
        self.assertEqual(result["relation_counts"]["left_only"], 1)
        self.assertGreater(result["optimal_path_count_capped"], 1)
        self.assertTrue(
            any(
                "multiple_optimal_monotonic_paths" in region["uncertainty"]
                for region in result["regions"]
            )
        )
        self.assertTrue(
            any(region["alternative_predecessor_edges"] for region in result["regions"])
        )
        self.assert_complete_coverage(result)

    def test_missing_phrase_is_explicit_relative_gap_not_omitted_speech_claim(self):
        result = self.pair("we meet in the old station tonight", "we meet tonight")
        gaps = [region for region in result["regions"] if region["relation"] == "left_only"]
        self.assertEqual(" ".join(region["left"]["text"] for region in gaps), "in the old station")
        self.assertTrue(
            all(
                region["origin_attribution"] == "unresolved_inspect_raw_and_ownership_evidence"
                for region in gaps
            )
        )
        self.assert_complete_coverage(result)

    def test_one_to_many_contraction_and_cannot_alias(self):
        for left in ("can't", "cannot"):
            with self.subTest(left=left):
                result = self.pair(left, "can not")
                self.assertEqual(result["regions"][0]["relation"], "contraction_correspondence")
                self.assertEqual(len(result["regions"][0]["right"]["token_ids"]), 2)
                self.assert_complete_coverage(result)

    def test_contractions_with_curly_apostrophe_are_correspondence(self):
        result = self.pair("I’m here", "I am here")
        self.assertIn("contraction_correspondence", result["relation_counts"])
        self.assertEqual(result["canonical_texts"]["left"], "I’m here")

    def test_apostrophe_distinguishes_contraction_from_other_lexical_word(self):
        for left, right in (
            ("we're", "were"),
            ("I'll", "ill"),
            ("he'll", "hell"),
            ("can't", "cant"),
        ):
            with self.subTest(left=left):
                result = self.pair(left, right)
                self.assertNotIn("exact_lexical_agreement", result["relation_counts"])
                self.assertNotIn("tokenization_correspondence", result["relation_counts"])
                self.assertNotIn("contraction_correspondence", result["relation_counts"])

    def test_ambiguous_apostrophe_s_and_d_are_not_expanded(self):
        for left, right in (("he's", "he is"), ("he'd", "he had")):
            with self.subTest(left=left):
                self.assertNotIn(
                    "contraction_correspondence", self.pair(left, right)["relation_counts"]
                )

    def test_lexical_alias_never_claims_semantic_equivalence(self):
        for left, right in (("therapist", "the rapist"), ("can't", "can not")):
            with self.subTest(left=left):
                result = self.pair(left, right)
                self.assertIn(
                    "lexical_alias_not_semantic_equivalence", result["regions"][0]["uncertainty"]
                )

    def test_unknown_or_boolean_schema_versions_are_rejected(self):
        for version in (None, 0, 2, True, "1"):
            with self.subTest(version=version):
                left = hypothesis("text")
                left["schema_version"] = version
                with self.assertRaisesRegex(ValueError, "schema version 1"):
                    align_pair(left, hypothesis("text", "right"))

    def test_one_many_and_many_many_tokenization(self):
        for left, right in (("notebook", "note book"), ("an other", "a nother")):
            with self.subTest(left=left):
                result = self.pair(left, right)
                self.assertEqual(result["regions"][0]["relation"], "tokenization_correspondence")
                self.assert_complete_coverage(result)

    def test_incorrect_entity_spelling_is_disagreement_not_winner(self):
        result = self.pair("Lumon", "Lumen")
        self.assertEqual(result["regions"][0]["relation"], "substitution")
        self.assertEqual(result["regions"][0]["lexical_similarity"], 0.8)
        self.assertFalse(result["policy"]["winner_selection"])
        self.assertFalse(result["policy"]["correctness_judgment"])

    def test_weak_substitution_is_explicitly_unresolved(self):
        result = self.pair("cat", "unrelated")
        self.assertEqual(result["regions"][0]["relation"], "unresolved")
        self.assertIn("weak_lexical_correspondence", result["regions"][0]["uncertainty"])

    def test_shifted_native_timestamps_remain_compatible_with_fixed_tolerance(self):
        left = hypothesis("same words", timing="native_word", times=[(0, 0.5), (1, 1.5)])
        right = hypothesis(
            "same words",
            "right",
            family="parakeet",
            timing="native_word",
            times=[(1.5, 2), (2.5, 3)],
        )
        result = align_pair(left, right)
        self.assertEqual(result["relation_counts"], {"exact_lexical_agreement": 2})
        self.assertEqual(result["regions"][0]["audio_seek_interval"]["source_start_seconds"], 100)
        self.assertEqual(result["regions"][0]["audio_seek_interval"]["source_end_seconds"], 102)

    def test_temporally_incompatible_words_are_gaps(self):
        left = hypothesis("same", timing="native_word", times=[(0, 1)])
        right = hypothesis("same", "right", timing="native_word", times=[(20, 21)])
        result = align_pair(left, right)
        self.assertEqual(result["relation_counts"], {"left_only": 1, "right_only": 1})
        self.assertEqual(result["complexity"]["temporally_pruned_phrase_pairs"], 1)
        self.assert_complete_coverage(result)

    def test_overlapping_speakers_preserve_recognition_order_and_uncertainty(self):
        left = hypothesis("later earlier", timing="native_word", times=[(2, 3), (1, 2)])
        right = hypothesis("later earlier", "right")
        result = align_pair(left, right)
        self.assertEqual(
            [region["left"]["text"] for region in result["regions"]], ["later", "earlier"]
        )
        self.assertTrue(
            all(
                "native_timing_overlap_or_nonmonotonic_order" in region["uncertainty"]
                for region in result["regions"]
            )
        )

    def test_qwen_chunk_bounds_and_whisper_adjusted_segments_stay_coarse(self):
        left = hypothesis("two words", timing="adjusted_segment", times=[(0, 2), (0, 2)])
        right = hypothesis("two words", "right", timing="chunk_window", times=[(0, 30), (0, 30)])
        result = align_pair(left, right)
        region = result["regions"][0]
        self.assertIn("coarse_or_unavailable_timing_no_word_alignment", region["uncertainty"])
        self.assertEqual(region["right"]["temporal_bounds"]["end_seconds"], 30)
        self.assertIsNone(region["right"]["evidence"][0]["timing"]["word_timestamps"])
        self.assertFalse(result["policy"]["word_timestamps_generated"])

    def test_untimed_text_has_no_fabricated_seek_interval(self):
        result = self.pair("text", "text")
        self.assertIsNone(result["regions"][0]["audio_seek_interval"])
        self.assertIsNone(result["regions"][0]["left"]["temporal_bounds"])

    def test_correlated_parakeet_conditions_never_form_independent_votes(self):
        result = align_pair(
            hypothesis("text", family="parakeet"), hypothesis("text", "right", family="parakeet")
        )
        self.assertTrue(result["correlated_hypotheses"])
        self.assertFalse(result["policy"]["voting"])

    def test_input_identity_must_match_every_component_exactly(self):
        for field, replacement in (
            ("audio_sha256", "other"),
            ("media_sha256", "other"),
            ("selected_stream_index", 2),
            ("source_offset_seconds", 101),
        ):
            with self.subTest(field=field):
                left, right = hypothesis("same"), hypothesis("same", "right")
                right["input_identity"][field] = replacement
                with self.assertRaisesRegex(ValueError, "exact sample and input identity"):
                    align_pair(left, right)
        right = hypothesis("same", "right")
        right["sample_id"] = "different"
        with self.assertRaises(ValueError):
            align_pair(hypothesis("same"), right)

    def test_inputs_raw_evidence_and_ownership_are_unchanged(self):
        left, right = hypothesis("other text"), hypothesis("different text", "right")
        original = copy.deepcopy((left, right))
        result = align_pair(left, right)
        self.assertEqual((left, right), original)
        result["regions"][0]["left"]["evidence"][0]["sources"][0]["ownership_decision"][
            "selected"
        ] = False
        self.assertEqual((left, right), original)

    def test_deterministic_output_and_version(self):
        left, right = hypothesis("go go then stop"), hypothesis("go then stop", "right")
        first = json.dumps(align_pair(left, right), sort_keys=True)
        self.assertEqual(first, json.dumps(align_pair(left, right), sort_keys=True))
        self.assertEqual(json.loads(first)["algorithm_version"], ALGORITHM_VERSION)
        self.assertEqual(json.loads(first)["methodology"], ALGORITHM_VERSION)

    def test_cell_limit_is_bounded_unresolved_and_retains_both_complete_inputs(self):
        with patch(
            "benchmarks.cross_model_alignment._distance",
            side_effect=AssertionError("Expensive comparison must not run"),
        ):
            result = self.pair(" ".join(["word"] * 600), " ".join(["term"] * 600))
        self.assertEqual(result["status"], "bounded_unresolved")
        self.assertEqual(result["relation_counts"], {"unresolved": 1})
        self.assert_complete_coverage(result)
        self.assertEqual(result["complexity"]["evaluated_phrase_pairs"], 0)

    def test_reference_and_filesystem_isolation(self):
        left, right = hypothesis("text"), hypothesis("text", "right")
        with patch("builtins.open", side_effect=AssertionError("Alignment must never read files")):
            self.assertEqual(align_pair(left, right)["status"], "complete")
        for wrong_kind in ("reference", "evaluation", "corrected_transcript"):
            left["kind"] = wrong_kind
            with self.assertRaisesRegex(ValueError, "media-derived"):
                align_pair(left, right)

    def test_invalid_config_timing_and_spans_fail_closed(self):
        for config in (
            {"max_phrase_tokens": 0},
            {"max_cells": True},
            {"time_tolerance_seconds": float("inf")},
            {"unknown": 1},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.pair("text", "text", config=config)
        left = hypothesis("one two")
        left["canonical_tokens"].pop()
        with self.assertRaisesRegex(ValueError, "every lexical character"):
            align_pair(left, hypothesis("one", "right"))
        left = hypothesis("one", timing="chunk_window", times=[(0, 10)])
        left["canonical_tokens"][0]["timing"]["word_timestamps"] = [{"start": 0, "end": 10}]
        with self.assertRaisesRegex(ValueError, "word timestamps"):
            align_pair(left, hypothesis("one", "right"))

    def test_empty_hypotheses_and_empty_side_gaps_are_explicit(self):
        empty = self.pair("", "")
        self.assertEqual(empty["regions"], [])
        self.assertEqual(empty["total_integer_cost"], 0)
        result = self.pair("", "spoken phrase")
        self.assertEqual(result["relation_counts"], {"right_only": 2})
        self.assert_complete_coverage(result)


if __name__ == "__main__":
    unittest.main()
