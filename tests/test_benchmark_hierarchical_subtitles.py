"""Controlled phrase timing tests; all source and acoustic records are synthetic."""

import builtins
import copy
import hashlib
import re
import unittest
from unittest.mock import patch

from benchmarks.aligned_subtitles import export_draft_srt
from benchmarks.hierarchical_alignment import propose_hierarchical
from benchmarks.hierarchical_subtitles import reconstruct_hierarchical
from benchmarks.subtitle_formatting import restore_display
from tests.test_benchmark_aligned_subtitles import fixture as controlled_core
from tests.test_benchmark_hierarchical_alignment import _fixture as controlled_links


def fixture(source, target, links, *, records=None):
    core, _ = controlled_core(source, target, links, records=records)
    core["audio_identity"] = {"audio_sha256": "c" * 64, "clip_duration_seconds": 10.0}
    unit = core["units"][0]
    _, pair = controlled_links([phrase["text"] for phrase in unit["source_phrases"]],
                               [phrase["text"] for phrase in unit["target_phrases"]], links)
    return core, [propose_hierarchical(unit, pair)]


def native_words(core):
    text = core["source_document"]["canonical_text"]
    words = []
    for index, match in enumerate(re.finditer(r"\S+", text)):
        words.append({"word_id": index, "canonical_char_span": [match.start(), match.end()],
                      "source_text": match.group(), "text": match.group(),
                      "start_seconds": 1.0 + index, "end_seconds": 1.5 + index,
                      "probability": 0.8, "tokens": [100 + index], "flags": []})
    return {"identity": {"sha256": "d" * 64, "path": "/synthetic/native.json"},
            "canonical_text": text, "canonical_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "frozen_english_identity": {"sha256": core["frozen_units_document"]["transcript_sha256"]},
            "audio_identity": {"sha256": core["audio_identity"]["audio_sha256"]}, "words": words}


class HierarchicalSubtitleTests(unittest.TestCase):
    def draft(self, *args, **kwargs):
        return reconstruct_hierarchical(*fixture(*args, **kwargs), policy="source_display")

    def test_unaligned_words_inside_supported_phrase_receive_whole_source_bounds(self):
        result = self.draft("Please stay here.", "Моля остани тук.", [(1, 1)])
        cue = result["units"][0]["draft_cues"][0]
        self.assertEqual(cue["text"], "Моля остани тук.")
        self.assertEqual((cue["timing"]["start_seconds"], cue["timing"]["end_seconds"]), (1.0, 5.0))
        self.assertEqual(result["content_coverage"]["timed_fraction"], 1.0)
        self.assertIsNone(cue["timing"]["target_word_timestamps"])
        self.assertIsNone(cue["timing"]["source_word_timestamps"])

    def test_whole_unsupported_phrase_stays_in_mandatory_unresolved_sidecar(self):
        target = "Да. Неподкрепено. Не."
        result = self.draft("Yes. No.", target, [(0, 0), (1, 2)],
                            records=[("Yes.", 1, 2), ("No.", 3, 4)])
        exported = export_draft_srt(result)
        self.assertEqual("".join(cue["text"] for cue in result["units"][0]["draft_cues"]), target)
        self.assertEqual(exported["unresolved_content"][0]["text"], "Неподкрепено. ")
        self.assertNotIn("Неподкрепено", exported["srt"])
        self.assertFalse(exported["complete_translation_coverage"])
        self.assertFalse(exported["publication_eligible"])

    def test_shared_source_cue_merges_neighbors_without_proportional_allocation(self):
        result = self.draft("Hello. Goodbye.", "Здравей. Довиждане.", [(0, 0), (1, 1)])
        cues = result["units"][0]["draft_cues"]
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0]["text"], "Здравей. Довиждане.")
        self.assertEqual(len(cues[0]["target_phrase_ids"]), 2)
        self.assertEqual((cues[0]["timing"]["start_seconds"], cues[0]["timing"]["end_seconds"]), (1, 5))
        self.assertFalse(result["policy"]["proportional_allocation"])
        self.assertFalse(result["policy"]["retiming"])

    def test_local_reordering_keeps_exact_bulgarian_order_and_whole_display_envelope(self):
        result = self.draft("First. Second.", "Второ. Първо.", [(0, 1), (1, 0)],
                            records=[("First.", 1, 2), ("Second.", 3, 4)])
        cue = result["units"][0]["draft_cues"][0]
        self.assertEqual(cue["text"], "Второ. Първо.")
        self.assertEqual((cue["timing"]["start_seconds"], cue["timing"]["end_seconds"]), (1, 4))
        self.assertIsNone(cue["timing"]["target_word_timestamps"])

    def test_clipped_and_invalid_display_records_abstain_without_repair(self):
        for change in (lambda record: record.update(clipped_source_record=True),
                       lambda record: record["timing"].update(start_seconds=-1),
                       lambda record: record["timing"].update(end_seconds=11),
                       lambda record: record["source_provenance_validation"].update(valid=False)):
            with self.subTest(change=change):
                core, proposals = fixture("Stay.", "Остани.", [(0, 0)])
                change(core["units"][0]["source_records"][0])
                result = reconstruct_hierarchical(core, proposals, policy="source_display")
                self.assertEqual(result["content_coverage"]["timed_characters"], 0)
                self.assertEqual(result["unresolved_content"][0]["text"], "Остани.")

    def test_ambiguous_correspondence_abstains_separately_from_support(self):
        core, proposals = fixture("Stay.", "Остани.", [(0, 0)])
        proposals[0]["regions"][0]["ambiguous_in_retained_paths"] = True
        result = reconstruct_hierarchical(core, proposals, policy="source_display")
        self.assertEqual(result["content_coverage"]["timed_characters"], 0)
        self.assertIn("alternative", " ".join(result["unresolved_content"][0]["abstention_reasons"]))

    def test_display_overlap_and_nonmonotonicity_withdraw_both_cues(self):
        for records in ([("Yes.", 1, 4), ("No.", 3, 5)], [("Yes.", 3, 4), ("No.", 1, 2)]):
            with self.subTest(records=records):
                result = self.draft("Yes. No.", "Да. Не.", [(0, 0), (1, 1)], records=records)
                self.assertEqual(result["content_coverage"]["timed_characters"], 0)
                self.assertEqual(result["timing_diagnostics"]["conflicting_candidates_withdrawn"], 2)
                self.assertEqual("".join(r["text"] for r in result["unresolved_content"]), "Да. Не.")

    def test_nonmonotonic_display_records_inside_one_region_abstain(self):
        result = self.draft("First. Second.", "Второ. Първо.", [(0, 1), (1, 0)],
                            records=[("First.", 3, 4), ("Second.", 1, 2)])
        self.assertEqual(result["content_coverage"]["timed_characters"], 0)
        self.assertIsNone(result["units"][0]["draft_cues"][0]["timing"]["start_seconds"])

    def test_exact_target_whitespace_raw_text_and_reversible_formatting_survive(self):
        target = "\tЗдравей.  \nДовиждане!  "
        core, proposals = fixture("Hello. Goodbye.", target, [(0, 0), (1, 1)])
        before = copy.deepcopy((core, proposals))
        result = reconstruct_hierarchical(core, proposals, policy="source_display")
        cues = result["units"][0]["draft_cues"]
        self.assertEqual("".join(cue["text"] for cue in cues), target)
        self.assertEqual("".join(restore_display(cue["display"]) for cue in cues), target)
        self.assertEqual(result["units"][0]["raw_output"], "RAW\n" + target)
        self.assertEqual((core, proposals), before)

    def test_unsatisfiable_line_and_reading_constraints_are_reported_without_truncation(self):
        target = "ДългаДума" * 15
        result = self.draft("Word", target, [(0, 0)], records=[("Word", 1, 1.1)])
        cue = result["units"][0]["draft_cues"][0]
        self.assertIn("line_overflow", cue["display"]["diagnostics"]["flags"])
        self.assertIn("reading_speed_above_warning", cue["display"]["diagnostics"]["flags"])
        self.assertEqual(cue["text"], target)
        self.assertEqual(cue["timing"]["end_seconds"], 1.1)

    def test_acoustic_native_intervals_and_records_are_preserved_without_target_word_times(self):
        core, proposals = fixture("Please stay here.", "Моля остани тук.", [(1, 1)])
        acoustic = native_words(core)
        before = copy.deepcopy((core, proposals, acoustic))
        result = reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)
        timing = result["units"][0]["draft_cues"][0]["timing"]
        self.assertEqual((timing["start_seconds"], timing["end_seconds"]), (1.0, 3.5))
        self.assertEqual(timing["native_source_word_records"], acoustic["words"])
        self.assertEqual(timing["source_word_timestamps"], acoustic["words"])
        self.assertEqual(timing["source_timing_kind"], "forced_alignment_estimate")
        self.assertIsNone(timing["target_word_timestamps"])
        self.assertEqual((core, proposals, acoustic), before)

    def test_invalid_acoustic_boundary_abstains_but_preserves_native_record(self):
        for change in (lambda word: word.update(end_seconds=word["start_seconds"]),
                       lambda word: word.update(start_seconds=-1),
                       lambda word: word.update(end_seconds=11),
                       lambda word: word.update(flags=["long_duration"])):
            with self.subTest(change=change):
                core, proposals = fixture("Please stay here.", "Моля остани тук.", [(1, 1)])
                acoustic = native_words(core)
                change(acoustic["words"][0])
                result = reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)
                timing = result["units"][0]["draft_cues"][0]["timing"]
                self.assertEqual(timing["status"], "unresolved")
                self.assertIsNone(timing["start_seconds"])
                self.assertEqual(timing["native_source_word_records"][0], acoustic["words"][0])

    def test_unmatched_or_invalid_interior_word_uses_only_existing_outer_estimates(self):
        for unmatched in (False, True):
            with self.subTest(unmatched=unmatched):
                core, proposals = fixture("Please stay here.", "Моля остани тук.", [(1, 1)])
                acoustic = native_words(core)
                if unmatched:
                    acoustic["words"][1].update(canonical_char_span=None, source_text=None)
                else:
                    acoustic["words"][1]["end_seconds"] = acoustic["words"][1]["start_seconds"]
                result = reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)
                timing = result["units"][0]["draft_cues"][0]["timing"]
                self.assertEqual((timing["start_seconds"], timing["end_seconds"]), (1.0, 3.5))
                self.assertIn("Interior", " ".join(timing["uncertainty"]))
                self.assertIsNone(timing["target_word_timestamps"])

    def test_missing_acoustic_outer_word_cannot_be_interpolated(self):
        core, proposals = fixture("Please stay here.", "Моля остани тук.", [(1, 1)])
        acoustic = native_words(core)
        acoustic["words"][0].update(canonical_char_span=None, source_text=None)
        result = reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)
        self.assertEqual(result["content_coverage"]["timed_characters"], 0)
        self.assertIn("boundary", " ".join(result["unresolved_content"][0]["abstention_reasons"]))

    def test_disputed_wording_is_preserved_without_choosing_a_correction(self):
        core, proposals = fixture("I ate it.", "Аз го изядох.", [(1, 2)])
        acoustic = native_words(core)
        acoustic["words"][1]["flags"] = ["disputed_wording"]
        result = reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)
        timing = result["units"][0]["draft_cues"][0]["timing"]
        self.assertEqual(result["units"][0]["source_text"], "I ate it.")
        self.assertEqual(timing["native_source_word_records"][1]["source_text"], "ate")
        self.assertEqual(timing["native_source_word_records"][1]["flags"], ["disputed_wording"])
        self.assertEqual((timing["start_seconds"], timing["end_seconds"]), (1.0, 3.5))

    def test_shared_native_word_interval_merges_without_splitting_its_time(self):
        core, proposals = fixture("First. Second.", "Първо. Второ.", [(0, 0), (1, 1)])
        acoustic = native_words(core)
        acoustic["words"] = [{"word_id": 0, "canonical_char_span": [0, 14],
                               "source_text": "First. Second.", "text": "First. Second.",
                               "start_seconds": 1.0, "end_seconds": 4.0,
                               "probability": 0.8, "tokens": [100, 101], "flags": []}]
        result = reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)
        cues = result["units"][0]["draft_cues"]
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0]["text"], "Първо. Второ.")
        self.assertEqual(cues[0]["timing"]["source_word_ids"], [0])
        self.assertEqual((cues[0]["timing"]["start_seconds"], cues[0]["timing"]["end_seconds"]), (1.0, 4.0))
        self.assertIsNone(cues[0]["timing"]["target_word_timestamps"])

    def test_flagged_nonmonotonic_boundary_cannot_supply_a_valid_interval(self):
        core, proposals = fixture("Please stay here.", "Моля остани тук.", [(1, 1)])
        acoustic = native_words(core)
        acoustic["words"][0]["flags"] = ["nonmonotonic"]
        result = reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)
        timing = result["units"][0]["draft_cues"][0]["timing"]
        self.assertEqual(timing["status"], "unresolved")
        self.assertIn("nonmonotonic", " ".join(timing["uncertainty"]))

    def test_native_temporal_reversal_inside_phrase_abstains_without_relying_on_flags(self):
        core, proposals = fixture("Please stay here.", "Моля остани тук.", [(1, 1)])
        acoustic = native_words(core)
        acoustic["words"][0].update(start_seconds=3.0, end_seconds=3.5)
        acoustic["words"][2].update(start_seconds=1.0, end_seconds=1.5)
        result = reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)
        timing = result["units"][0]["draft_cues"][0]["timing"]
        self.assertEqual(timing["status"], "unresolved")
        self.assertIn("reverse", " ".join(timing["abstention_reasons"]))
        self.assertEqual(timing["native_source_word_records"], acoustic["words"])

    def test_native_duplicate_ids_source_order_and_overlapping_character_spans_are_rejected(self):
        def overlap(document):
            document["words"][1]["canonical_char_span"] = [3, 9]
            document["words"][1]["source_text"] = document["canonical_text"][3:9]

        for change in (lambda document: document["words"][1].update(word_id=0),
                       lambda document: document["words"].reverse(), overlap):
            with self.subTest(change=change):
                core, proposals = fixture("One. Two.", "Едно. Две.", [(0, 0), (1, 1)])
                acoustic = native_words(core)
                change(acoustic)
                with self.assertRaises(ValueError):
                    reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)

    def test_timing_requires_the_frozen_phrase_version_configuration_and_partition(self):
        for change in (lambda proposal: proposal.update(version="other-policy"),
                       lambda proposal: proposal["configuration"].update(retained_paths=1),
                       lambda proposal: proposal.update(configuration_sha256="0" * 64),
                       lambda proposal: proposal["input_identity"].update(existing_phrase_partition_sha256="0" * 64)):
            with self.subTest(change=change):
                core, proposals = fixture("Stay.", "Остани.", [(0, 0)])
                change(proposals[0])
                with self.assertRaisesRegex(ValueError, "frozen phrase policy"):
                    reconstruct_hierarchical(core, proposals, policy="source_display")

    def test_short_supported_native_neighbors_join_with_exact_text_and_native_records(self):
        core, proposals = fixture("One. Two.", "Едно. Две.", [(0, 0), (1, 1)])
        acoustic = native_words(core)
        acoustic["words"][0].update(start_seconds=1.0, end_seconds=1.6)
        acoustic["words"][1].update(start_seconds=1.7, end_seconds=2.3)
        before = copy.deepcopy((core, proposals, acoustic))
        result = reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)
        cues = result["units"][0]["draft_cues"]
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0]["text"], "Едно. Две.")
        self.assertEqual(cues[0]["timing"]["native_source_word_records"], acoustic["words"])
        self.assertEqual((cues[0]["timing"]["start_seconds"], cues[0]["timing"]["end_seconds"]), (1.0, 2.3))
        self.assertEqual(cues[0]["timing_joins"][0]["kind"], "bounded_readability")
        self.assertEqual(cues[0]["timing_joins"][0]["original_intervals"],
                         [{"start_seconds": 1.0, "end_seconds": 1.6}, {"start_seconds": 1.7, "end_seconds": 2.3}])
        self.assertFalse(cues[0]["timing_joins"][0]["native_intervals_modified"])
        self.assertEqual((core, proposals, acoustic), before)

    def test_readability_join_cannot_recursively_exceed_three_original_cues(self):
        core, proposals = fixture("One. Two. Three. Four.", "Едно. Две. Три. Четири.",
                                  [(0, 0), (1, 1), (2, 2), (3, 3)])
        acoustic = native_words(core)
        for index, word in enumerate(acoustic["words"]):
            word.update(start_seconds=1.0 + index * 0.5, end_seconds=1.4 + index * 0.5)
        result = reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)
        cues = result["units"][0]["draft_cues"]
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0]["text"], "Едно. Две. Три. ")
        self.assertEqual(cues[1]["text"], "Четири.")
        self.assertEqual(len(cues[0]["component_cue_ids"]), 3)
        self.assertEqual(len(cues[0]["timing_joins"][0]["input_cue_ids"]), 3)

    def test_readability_join_cannot_cross_an_unresolved_target_gap(self):
        target = "Едно. Неподкрепено. Две. Три."
        core, proposals = fixture("One. Two. Three.", target, [(0, 0), (1, 2), (2, 3)])
        acoustic = native_words(core)
        for index, word in enumerate(acoustic["words"]):
            word.update(start_seconds=1.0 + index * 0.5, end_seconds=1.4 + index * 0.5)
        result = reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)
        cues = result["units"][0]["draft_cues"]
        self.assertEqual(cues[0]["text"], "Едно. ")
        self.assertEqual(cues[1]["text"], "Неподкрепено. ")
        self.assertEqual(cues[1]["timing"]["status"], "unresolved")
        self.assertEqual("".join(cue["text"] for cue in cues), target)
        self.assertNotIn("Неподкрепено", export_draft_srt(result)["srt"])

    def test_readability_join_rejects_large_gaps_and_reversed_intervals(self):
        for intervals in (((1.0, 1.4), (1.7, 2.1)), ((1.0, 1.4), (0.9, 1.3))):
            with self.subTest(intervals=intervals):
                core, proposals = fixture("One. Two.", "Едно. Две.", [(0, 0), (1, 1)])
                acoustic = native_words(core)
                for word, (start, end) in zip(acoustic["words"], intervals, strict=True):
                    word.update(start_seconds=start, end_seconds=end)
                result = reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)
                cues = result["units"][0]["draft_cues"]
                self.assertEqual(len(cues), 2)
                self.assertTrue(all(not cue.get("timing_joins") for cue in cues))
                if intervals[1][0] < intervals[0][1]:
                    self.assertEqual(result["content_coverage"]["timed_characters"], 0)

    def test_readability_join_does_not_create_line_overflow_or_exceed_seven_seconds(self):
        cases = [("ДългаДума" * 8 + ". " + "МногоДългаДума" * 8 + ".", ((1.0, 1.5), (1.6, 2.1))),
                 ("Едно. Две.", ((1.0, 1.4), (1.5, 8.4)))]
        for target, intervals in cases:
            with self.subTest(target=target):
                core, proposals = fixture("One. Two.", target, [(0, 0), (1, 1)])
                acoustic = native_words(core)
                for word, (start, end) in zip(acoustic["words"], intervals, strict=True):
                    word.update(start_seconds=start, end_seconds=end)
                result = reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)
                cues = result["units"][0]["draft_cues"]
                self.assertEqual(len(cues), 2)
                self.assertTrue(all(not cue.get("timing_joins") for cue in cues))
                self.assertEqual("".join(cue["text"] for cue in cues), target)

    def test_satisfactory_supported_neighbors_remain_separate(self):
        core, proposals = fixture("One. Two.", "Едно. Две.", [(0, 0), (1, 1)])
        acoustic = native_words(core)
        acoustic["words"][0].update(start_seconds=1.0, end_seconds=2.5)
        acoustic["words"][1].update(start_seconds=2.7, end_seconds=4.2)
        result = reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)
        cues = result["units"][0]["draft_cues"]
        self.assertEqual(len(cues), 2)
        self.assertTrue(all(not cue.get("timing_joins") for cue in cues))

    def test_acoustic_binding_rejects_other_source_frozen_hash_or_audio(self):
        for change in (lambda document: document.update(canonical_text="Other source"),
                       lambda document: document.update(canonical_text_sha256="0" * 64),
                       lambda document: document["frozen_english_identity"].update(sha256="0" * 64),
                       lambda document: document["audio_identity"].update(sha256="0" * 64)):
            with self.subTest(change=change):
                core, proposals = fixture("Stay.", "Остани.", [(0, 0)])
                acoustic = native_words(core)
                change(acoustic)
                with self.assertRaises(ValueError):
                    reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)

    def test_acoustic_original_word_span_and_source_text_must_match(self):
        for change in (lambda word: word.update(source_text="Changed"),
                       lambda word: word.update(canonical_char_span=[1, 6]),
                       lambda word: word.update(word_id=True)):
            with self.subTest(change=change):
                core, proposals = fixture("Stay.", "Остани.", [(0, 0)])
                acoustic = native_words(core)
                change(acoustic["words"][0])
                with self.assertRaises(ValueError):
                    reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=acoustic)

    def test_clipped_source_remains_unresolved_under_acoustic_policy(self):
        core, proposals = fixture("Stay.", "Остани.", [(0, 0)])
        core["units"][0]["source_records"][0]["clipped_source_record"] = True
        result = reconstruct_hierarchical(core, proposals, policy="source_acoustic", acoustic=native_words(core))
        self.assertEqual(result["content_coverage"]["timed_characters"], 0)
        self.assertIn("Clipped", " ".join(result["unresolved_content"][0]["abstention_reasons"]))

    def test_exact_region_identity_spans_and_full_ownership_are_required(self):
        for change in (lambda proposal: proposal["input_identity"].update(target_utf8_sha256="0" * 64),
                       lambda proposal: proposal["regions"][0].update(target_char_span=[1, 7]),
                       lambda proposal: proposal["regions"][0].update(source_canonical_char_span=[1, 5]),
                       lambda proposal: proposal["regions"][0].update(target_phrase_ids=["wrong"]),
                       lambda proposal: proposal["regions"].clear()):
            with self.subTest(change=change):
                core, proposals = fixture("Stay.", "Остани.", [(0, 0)])
                change(proposals[0])
                with self.assertRaises(ValueError):
                    reconstruct_hierarchical(core, proposals, policy="source_display")

    def test_unknown_policy_and_missing_acoustic_evidence_are_rejected(self):
        core, proposals = fixture("Stay.", "Остани.", [(0, 0)])
        for policy, acoustic in (("latest", None), ("source_acoustic", None)):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                reconstruct_hierarchical(core, proposals, policy=policy, acoustic=acoustic)

    def test_generation_and_srt_export_are_pure_without_reference_or_model_access(self):
        core, proposals = fixture("Stay.", "Остани.", [(0, 0)])
        with patch.object(builtins, "open", side_effect=AssertionError("No file access")):
            result = reconstruct_hierarchical(core, proposals, policy="source_display")
            exported = export_draft_srt(result)
        self.assertIn("00:00:01,000 --> 00:00:05,000", exported["srt"])
        self.assertFalse(result["evaluation_references_or_judgments_used"])
        self.assertFalse(result["publication_eligible"])


if __name__ == "__main__":
    unittest.main()
