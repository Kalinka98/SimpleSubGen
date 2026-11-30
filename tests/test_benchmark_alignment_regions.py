import copy
import hashlib
from pathlib import Path
import unittest
from unittest.mock import patch

from benchmarks.alignment_regions import MAX_REGIONS, MAX_WORDS, propose_regions
from benchmarks.multilingual_alignment import align_similarity, words_with_offsets


def _side(text):
    words = words_with_offsets(text)
    for word in words:
        word["subword_indices"] = [word["index"]]
    return {
        "text": text, "utf8_sha256": hashlib.sha256(text.encode()).hexdigest(), "words": words,
        "token_count_with_special_tokens": len(words) + 2,
        "subwords": [{"index": word["index"], "word_index": word["index"],
                      "char_span": word["char_span"], "original_text": word["text"]} for word in words],
    }


def _pair(source=None, target=None, mutual=None, iterative=None, count=8):
    source = source if source is not None else " ".join(f"source{i}" for i in range(count))
    target = target if target is not None else " ".join(f"цел{i}" for i in range(count))
    left, right = _side(source), _side(target)
    mutual = mutual if mutual is not None else [(i, i) for i in range(min(len(left["words"]), len(right["words"])))]
    iterative = iterative if iterative is not None else mutual
    evidence = align_similarity(
        [[0.5] * len(right["words"]) for _ in left["words"]], left, right,
        upstream_links={"mutual_argmax": mutual, "itermax": iterative},
    )
    return {"pair_id": "synthetic--u000001", "source_text": source, "target_text": target, "evidence": evidence}


class AlignmentRegionProposalTests(unittest.TestCase):
    def test_complete_words_and_original_whitespace_offsets_are_preserved(self):
        pair = _pair(" \tOne,\ttwo!  three\nfour. ", "  Едно, две!\tтри\nчетири.  ")
        result = propose_regions(pair)
        self.assertEqual(len(result["proposals"]), 1)
        proposal = result["proposals"][0]
        self.assertEqual(proposal["source_text"], "One,\ttwo!  three")
        self.assertEqual(proposal["target_text"], "Едно, две!\tтри")
        for language in ("source", "target"):
            start, end = proposal[f"{language}_char_span"]
            self.assertEqual(pair[f"{language}_text"][start:end], proposal[f"{language}_text"])
            self.assertEqual(proposal[f"{language}_utf8_sha256"], hashlib.sha256(proposal[f"{language}_text"].encode()).hexdigest())
            self.assertEqual(proposal[f"{language}_word_indices"], [0, 1, 2])

    def test_fixed_budget_keeps_complete_components_and_both_methods(self):
        result = propose_regions(_pair(count=30))
        self.assertEqual(MAX_WORDS, 12)
        self.assertEqual([len(p["source_word_indices"]) for p in result["proposals"]], [12, 12, 6])
        self.assertEqual([len(p["target_word_indices"]) for p in result["proposals"]], [12, 12, 6])
        self.assertTrue(all(p["supporting_methods"] == ["mutual_argmax", "itermax"] for p in result["proposals"]))
        self.assertFalse(result["unproposed_source_global_word_indices"])

    def test_first_middle_last_cap_preserves_unproposed_words_as_gaps(self):
        result = propose_regions(_pair(count=60))
        self.assertEqual(len(result["proposals"]), MAX_REGIONS)
        self.assertEqual([p["source_word_indices"][0] for p in result["proposals"]], [0, 24, 48])
        self.assertEqual(result["unproposed_source_global_word_indices"], list(range(12, 24)) + list(range(36, 48)))
        self.assertEqual(sum(item["reason"] == "fixed_first_middle_last_cap" for item in result["rejected"]), 2)

    def test_noncontiguous_components_are_rejected_without_forcing_a_window(self):
        result = propose_regions(_pair(count=4, mutual=[(0, 0), (2, 0), (1, 1), (3, 3)]))
        self.assertTrue(any("noncontiguous_component" in item["reason"] for item in result["rejected"]))
        self.assertFalse(result["proposals"])

    def test_internally_crossing_component_is_explicit_uncertainty(self):
        result = propose_regions(_pair(count=3, mutual=[(0, 1), (1, 0), (0, 0), (2, 2)]))
        self.assertTrue(any("internally_crossing" in item["reason"] for item in result["rejected"]))
        self.assertFalse(result["proposals"])

    def test_whole_group_component_is_never_split_to_invent_a_smaller_region(self):
        result = propose_regions(_pair(count=2, mutual=[(0, 0), (0, 1), (1, 1)]))
        self.assertFalse(result["proposals"])
        self.assertTrue(any("strictly_smaller" in item["reason"] for item in result["rejected"]))

    def test_large_connected_component_is_not_arbitrarily_truncated(self):
        links = [(i, i) for i in range(14)] + [(i, i + 1) for i in range(12)]
        result = propose_regions(_pair(count=14, mutual=links))
        self.assertFalse(result["proposals"])
        self.assertTrue(any("word_budget" in item["reason"] for item in result["rejected"]))

    def test_other_method_outward_links_and_unmatched_text_remain_explicit(self):
        pair = _pair(count=6, iterative=[(0, 5), (1, 1), (2, 2), (3, 3), (4, 4), (5, 0)])
        result = propose_regions(pair)
        selected = next(p for p in result["proposals"] if p["source_word_indices"] == list(range(5)))
        self.assertEqual(selected["cross_region_links"]["itermax"], [[0, 5], [5, 0]])
        self.assertEqual(selected["unmatched_inside_by_method"]["itermax"]["source_global_word_indices"], [0])
        self.assertIn("other_method_links_cross_region_boundary_preserved", selected["uncertainty"])

    def test_repetitions_inside_and_outside_window_are_preserved_and_flagged(self):
        result = propose_regions(_pair("No No Yes No", "Не Не Да Не"))
        proposal = result["proposals"][0]
        self.assertEqual(proposal["source_text"], "No No Yes")
        source_repeat = proposal["repeated_surfaces"]["source"][0]
        self.assertEqual(source_repeat["global_word_indices"], [0, 1, 3])
        self.assertEqual(source_repeat["selected_occurrences"], [0, 1])
        self.assertIn("repeated_surface_occurrences_remain_ambiguous", proposal["uncertainty"])

    def test_sparse_punctuation_is_not_counted_as_two_lexical_words(self):
        result = propose_regions(_pair("One , .", "Едно , ."))
        self.assertFalse(result["proposals"])
        self.assertTrue(any("lexical_words" in item["reason"] for item in result["rejected"]))

    def test_exact_original_identity_is_required(self):
        for mutation in ("wrapper", "hash", "span", "pair_id", "version"):
            pair = _pair()
            if mutation == "wrapper":
                pair["source_text"] += " changed"
            elif mutation == "hash":
                pair["evidence"]["input_identity"]["target_utf8_sha256"] = "bad"
            elif mutation == "span":
                pair["evidence"]["tokenization"]["source"]["words"][0]["char_span"] = [1, 2]
            elif mutation == "pair_id":
                pair["pair_id"] = ""
            else:
                pair["evidence"]["algorithm_version"] = "other-version"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                propose_regions(pair)

    def test_components_must_reproduce_the_saved_word_links(self):
        pair = _pair()
        pair["evidence"]["methods"]["itermax"]["components"][0]["source_word_indices"] = [1]
        with self.assertRaisesRegex(ValueError, "components differ"):
            propose_regions(pair)

    def test_output_is_deterministic_and_input_is_unchanged(self):
        pair = _pair(count=24)
        before = copy.deepcopy(pair)
        first, second = propose_regions(pair), propose_regions(pair)
        self.assertEqual(first, second)
        self.assertEqual(pair, before)
        self.assertTrue(all(p["whole_group_links"]["mutual_argmax"] == [[i, i] for i in p["source_word_indices"]] for p in first["proposals"]))

    def test_no_model_reference_or_file_access_is_needed(self):
        pair = _pair()
        with patch("builtins.open", side_effect=AssertionError("No reference or model reads")), patch.object(
            Path, "read_text", side_effect=AssertionError("No reference or model reads")
        ):
            result = propose_regions(pair)
        self.assertFalse(result["model_execution_performed"])
        self.assertFalse(result["reference_or_label_inputs"])
        self.assertIn("not independent alignment accuracy", result["limitations"][0])


if __name__ == "__main__":
    unittest.main()
