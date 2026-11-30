"""Synthetic correspondence tests; no subtitle references or judgment files."""

import copy
import hashlib
import json
import re
import unittest
from unittest.mock import patch

from benchmarks.hierarchical_alignment import (
    CONFIGURATION,
    CONFIGURATION_SHA256,
    VERSION,
    propose_hierarchical,
)


def _fixture(source_parts, target_parts, mutual=(), supplementary=(), cosine=0.8):
    unit = {"unit_id": "u000001", "source_text": "".join(source_parts), "target_text": "".join(target_parts)}
    unit["owned_source_char_span"] = [100, 100 + len(unit["source_text"])]
    tokenization = {}
    for side, parts in (("source", source_parts), ("target", target_parts)):
        phrases, cursor = [], 0
        for index, part in enumerate(parts):
            phrase = {"phrase_id": f"u:{side}:{index}", "text": part, "char_span": [cursor, cursor + len(part)],
                      "boundary_reason": "synthetic_existing_phrase"}
            if side == "source":
                phrase["canonical_char_span"] = [100 + n for n in phrase["char_span"]]
            phrases.append(phrase)
            cursor += len(part)
        unit[side + "_phrases"] = phrases
        text = unit[side + "_text"]
        words = [{"index": i, "text": match.group(), "char_span": [match.start(), match.end()]}
                 for i, match in enumerate(re.finditer(r"\S+", text))]
        tokenization[side] = {"text": text, "utf8_sha256": hashlib.sha256(text.encode()).hexdigest(), "words": words}
    matrix = [[0.1] * len(tokenization["target"]["words"]) for _ in tokenization["source"]["words"]]
    values = cosine if isinstance(cosine, dict) else {}
    default = 0.8 if isinstance(cosine, dict) else cosine
    for a, b in set(mutual) | set(supplementary):
        matrix[a][b] = values.get((a, b), default)

    def links(pairs):
        return [{"source_word_index": a, "target_word_index": b,
                 "source_char_span": tokenization["source"]["words"][a]["char_span"],
                 "target_char_span": tokenization["target"]["words"][b]["char_span"],
                 "subword_evidence": [{"source_subword_index": a, "target_subword_index": b,
                                        "cosine": matrix[a][b], "scaled_cosine": (matrix[a][b] + 1) / 2}]}
                for a, b in sorted(set(pairs))]

    pair = {"unit_id": unit["unit_id"], "pair_id": "synthetic--u000001",
            "source_text": unit["source_text"], "target_text": unit["target_text"],
            "evidence": {"algorithm_version": "synthetic", "tokenization": tokenization,
                         "input_identity": {side + "_utf8_sha256": tokenization[side]["utf8_sha256"]
                                            for side in ("source", "target")},
                         "similarity": {"cosine": matrix},
                         "methods": {"mutual_argmax": {"word_links": links(mutual)},
                                     "itermax": {"word_links": links(set(mutual) | set(supplementary))}}}}
    return unit, pair


class HierarchicalCorrespondenceTests(unittest.TestCase):
    def assert_ownership(self, result, unit):
        for path in [{"regions": result["regions"]}, *result["competing_paths"]]:
            for side in ("source", "target"):
                indices = [index for region in path["regions"]
                           for index in range(*region[side + "_phrase_range"])]
                self.assertEqual(indices, list(range(len(unit[side + "_phrases"]))))
                self.assertEqual("".join(region[side + "_text"] for region in path["regions"]), unit[side + "_text"])
        self.assertTrue(result["ownership"]["disjoint_and_complete"])

    def test_configuration_version_and_fingerprint_are_explicit(self):
        expected = hashlib.sha256(json.dumps(CONFIGURATION, ensure_ascii=False, sort_keys=True,
                                             separators=(",", ":")).encode()).hexdigest()
        unit, pair = _fixture(["Hello."], ["Здравей."], [(0, 0)])
        result = propose_hierarchical(unit, pair)
        self.assertEqual(result["version"], VERSION)
        self.assertEqual(CONFIGURATION_SHA256, expected)
        self.assertEqual(result["configuration_sha256"], expected)

    def test_repeated_words_and_phrases_preserve_every_occurrence(self):
        unit, pair = _fixture(["No. ", "No. ", "No."], ["Не. ", "Не. ", "Не."], [(0, 0), (1, 1), (2, 2)])
        result = propose_hierarchical(unit, pair)
        self.assertEqual(len(result["regions"]), 3)
        self.assert_ownership(result, unit)
        self.assertEqual([r["source_phrase_range"] for r in result["regions"]], [[0, 1], [1, 2], [2, 3]])

    def test_local_word_order_changes_inside_a_phrase(self):
        unit, pair = _fixture(["red car"], ["кола червена"], [(0, 1), (1, 0)])
        result = propose_hierarchical(unit, pair)
        self.assertEqual(result["regions"][0]["kind"], "supported_correspondence")
        self.assertTrue(result["regions"][0]["internal_local_reordering"])
        self.assertFalse(result["ignored_or_downweighted_links"])

    def test_local_phrase_reordering_uses_a_bounded_many_to_many_region(self):
        unit, pair = _fixture(["red ", "car"], ["кола ", "червена"], [(0, 1), (1, 0)])
        result = propose_hierarchical(unit, pair)
        self.assertEqual(len(result["regions"]), 1)
        self.assertEqual(result["regions"][0]["source_phrase_range"], [0, 2])
        self.assertEqual(result["regions"][0]["target_phrase_range"], [0, 2])
        self.assert_ownership(result, unit)

    def test_one_to_many_phrase_counts(self):
        unit, pair = _fixture(["Stay tonight."], ["Остани. ", "Тази вечер."], [(0, 0), (1, 2)])
        result = propose_hierarchical(unit, pair)
        self.assertEqual(result["regions"][0]["source_phrase_range"], [0, 1])
        self.assertEqual(result["regions"][0]["target_phrase_range"], [0, 2])
        self.assertEqual(result["regions"][0]["unlinked_inside_target_word_indices"], [1])
        self.assert_ownership(result, unit)

    def test_many_to_one_phrase_counts(self):
        unit, pair = _fixture(["Stay. ", "Tonight."], ["Остани тази вечер."], [(0, 0), (1, 2)])
        result = propose_hierarchical(unit, pair)
        self.assertEqual(result["regions"][0]["source_phrase_range"], [0, 2])
        self.assertEqual(result["regions"][0]["target_phrase_range"], [0, 1])

    def test_omitted_source_dialogue_is_an_explicit_source_only_region(self):
        unit, pair = _fixture(["Hello. ", "Untranslated sentence. ", "Bye."], ["Здравей. ", "Чао."], [(0, 0), (3, 1)])
        result = propose_hierarchical(unit, pair)
        gaps = [r for r in result["regions"] if r["kind"] == "source_only"]
        self.assertEqual(gaps[0]["source_text"], "Untranslated sentence. ")
        self.assertEqual(gaps[0]["potentially_omitted_source_phrase_indices"], [1])
        self.assert_ownership(result, unit)

    def test_entire_unsupported_target_phrase_is_not_enclosed_for_coverage(self):
        unit, pair = _fixture(["Hello. ", "Bye."], ["Здравей. ", "Неподкрепено. ", "Чао."], [(0, 0), (1, 2)])
        result = propose_hierarchical(unit, pair)
        unsupported = [r for r in result["regions"] if r["kind"] == "target_only"]
        self.assertEqual(unsupported[0]["target_text"], "Неподкрепено. ")
        self.assertEqual(unsupported[0]["unsupported_target_phrase_indices"], [1])
        self.assert_ownership(result, unit)

    def test_unlinked_words_inside_anchored_phrase_are_retained(self):
        unit, pair = _fixture(["Please stay here."], ["Моля остани тук."], [(1, 1)])
        result = propose_hierarchical(unit, pair)
        region = result["regions"][0]
        self.assertEqual(region["kind"], "supported_correspondence")
        self.assertEqual(region["unlinked_inside_target_word_indices"], [0, 2])
        self.assertEqual(region["target_text"], unit["target_text"])

    def test_weak_link_cannot_create_supported_timing_candidate_alone(self):
        unit, pair = _fixture(["Hello."], ["Здравей."], [(0, 0)], cosine=0.35)
        result = propose_hierarchical(unit, pair)
        self.assertEqual({r["kind"] for r in result["regions"]}, {"source_only", "target_only"})
        self.assertEqual(result["ignored_or_downweighted_links"][0]["status"], "downweighted")

    def test_below_minimum_link_is_preserved_as_ignored_evidence(self):
        unit, pair = _fixture(["Hello."], ["Здравей."], [(0, 0)], cosine=0.1)
        before = copy.deepcopy(pair)
        result = propose_hierarchical(unit, pair)
        self.assertEqual(result["word_link_evidence"][0]["status"], "ignored")
        self.assertEqual(pair, before)

    def test_distant_link_does_not_merge_large_chain(self):
        source = [f"s{i}. " for i in range(12)]
        target = [f"t{i}. " for i in range(12)]
        unit, pair = _fixture(source, target, [(i, i) for i in range(12)] + [(0, 11)])
        result = propose_hierarchical(unit, pair)
        far = next(link for link in result["word_link_evidence"] if link["source_word_index"] == 0 and link["target_word_index"] == 11)
        self.assertFalse(far["qualifying_primary_anchor"])
        self.assertIn("distant_word_positions_downweighted_not_a_primary_anchor", far["reasons"])
        self.assertEqual(len(result["regions"]), 12)
        self.assertTrue(all(r["target_phrase_range"][1] - r["target_phrase_range"][0] <= 3 for r in result["regions"]))

    def test_itermax_is_correlated_supplement_not_an_independent_vote(self):
        unit, pair = _fixture(["Stay tonight."], ["Остани. ", "Тази вечер."], [(0, 0)], [(1, 2)])
        result = propose_hierarchical(unit, pair)
        region = result["regions"][0]
        self.assertEqual(region["target_phrase_range"], [0, 2])
        supplement = next(link for link in region["anchor_links"] if link["methods"] == ["itermax"])
        self.assertEqual(supplement["weight_multiplier"], 0.25)
        self.assertTrue(supplement["correlated_methods"])

    def test_itermax_only_cannot_satisfy_primary_anchor_requirement(self):
        unit, pair = _fixture(["Stay."], ["Остани."], [], [(0, 0)])
        result = propose_hierarchical(unit, pair)
        self.assertFalse(any(r["kind"] == "supported_correspondence" for r in result["regions"]))

    def test_no_links_still_yields_complete_disjoint_ownership(self):
        unit, pair = _fixture(["Hello. ", "Bye."], ["Здравей. ", "Чао."])
        result = propose_hierarchical(unit, pair)
        self.assert_ownership(result, unit)
        self.assertEqual(result["best_path_score"], -4)
        self.assertFalse(result["model_execution_performed"])
        self.assertFalse(result["reference_or_judgment_inputs"])

    def test_competing_paths_and_uncalibrated_margins_are_explicit(self):
        unit, pair = _fixture(["No. ", "No."], ["Не."], [(0, 0), (1, 0)])
        result = propose_hierarchical(unit, pair)
        self.assertTrue(result["competing_paths"])
        self.assertIn("retained_path_score_margin", result)
        self.assertTrue(all("score_delta_from_first" in path for path in result["competing_paths"]))
        self.assertTrue(all("ambiguous_in_retained_paths" in region for region in result["regions"]))
        self.assert_ownership(result, unit)

    def test_exact_offsets_and_provenance_are_preserved(self):
        unit, pair = _fixture(["Stay. ", "Please."], ["Остани. ", "Моля."], [(0, 0), (1, 1)])
        pair.update(sample_id="synthetic", run_id="run-exact", translation={"sha256": "a" * 64})
        result = propose_hierarchical(unit, pair)
        self.assertEqual(result["input_identity"]["pair_provenance"]["run_id"], "run-exact")
        self.assertEqual(result["regions"][1]["source_canonical_char_span"], [106, 113])
        self.assertTrue(all(region["timing"] is None for region in result["regions"]))

    def test_deterministic_output_and_raw_input_immutability(self):
        unit, pair = _fixture(["Wait. ", "Please stay."], ["Чакай. ", "Моля остани."], [(0, 0), (1, 1), (2, 2)])
        before = copy.deepcopy((unit, pair))
        first = propose_hierarchical(unit, pair)
        self.assertEqual(first, propose_hierarchical(unit, pair))
        self.assertEqual((unit, pair), before)

    def test_text_hash_mismatch_is_rejected(self):
        unit, pair = _fixture(["Hello."], ["Здравей."], [(0, 0)])
        pair["evidence"]["input_identity"]["target_utf8_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "identity"):
            propose_hierarchical(unit, pair)

    def test_unit_identity_mismatch_is_rejected(self):
        unit, pair = _fixture(["Hello."], ["Здравей."], [(0, 0)])
        pair["unit_id"] = "other"
        with self.assertRaisesRegex(ValueError, "identities"):
            propose_hierarchical(unit, pair)

    def test_incomplete_or_duplicated_phrase_partition_is_rejected(self):
        unit, pair = _fixture(["Hello. ", "Bye."], ["Здравей. ", "Чао."], [(0, 0), (1, 1)])
        unit["target_phrases"][1]["char_span"][0] -= 1
        with self.assertRaisesRegex(ValueError, "partition"):
            propose_hierarchical(unit, pair)

    def test_saved_similarity_matrix_identity_is_checked(self):
        unit, pair = _fixture(["Hello."], ["Здравей."], [(0, 0)])
        pair["evidence"]["similarity"]["cosine"][0][0] = 0.7
        with self.assertRaisesRegex(ValueError, "similarity matrix"):
            propose_hierarchical(unit, pair)

    def test_nonfinite_saved_similarity_is_rejected(self):
        unit, pair = _fixture(["Hello."], ["Здравей."], [(0, 0)])
        pair["evidence"]["similarity"]["cosine"][0][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "similarity matrix"):
            propose_hierarchical(unit, pair)

    def test_subword_to_original_word_ownership_is_checked(self):
        unit, pair = _fixture(["Hello."], ["Здравей."], [(0, 0)])
        pair["evidence"]["tokenization"]["source"]["words"][0]["subword_indices"] = [1]
        with self.assertRaisesRegex(ValueError, "word ownership"):
            propose_hierarchical(unit, pair)

    def test_runtime_configuration_mutation_does_not_silently_change_policy(self):
        unit, pair = _fixture(["Hello."], ["Здравей."], [(0, 0)])
        with (patch.dict(CONFIGURATION, {"retained_paths": 2}),
              self.assertRaisesRegex(ValueError, "configuration was modified")):
            propose_hierarchical(unit, pair)

    def test_pure_correspondence_does_not_open_reference_or_other_files(self):
        unit, pair = _fixture(["Hello."], ["Здравей."], [(0, 0)])
        with patch("builtins.open", side_effect=AssertionError("No file access")):
            result = propose_hierarchical(unit, pair)
        self.assertFalse(result["reference_or_judgment_inputs"])

    def test_canonical_span_mismatch_is_rejected(self):
        unit, pair = _fixture(["Hello."], ["Здравей."], [(0, 0)])
        unit["source_phrases"][0]["canonical_char_span"] = [0, 6]
        with self.assertRaisesRegex(ValueError, "canonical offsets"):
            propose_hierarchical(unit, pair)

    def test_fixed_input_bounds_are_enforced(self):
        parts = ["a. "] * 129
        unit, pair = _fixture(parts, ["а."], [])
        with self.assertRaisesRegex(ValueError, "bounded"):
            propose_hierarchical(unit, pair)


if __name__ == "__main__":
    unittest.main()
