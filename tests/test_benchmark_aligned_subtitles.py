import builtins
import copy
import re
import unittest
from unittest.mock import patch

from benchmarks.aligned_subtitles import export_draft_srt, reconstruct_aligned_drafts
from benchmarks.subtitle_formatting import restore_display
from benchmarks.subtitle_reconstruction import reconstruct_translation


def fixture(source, target, links, *, records=None, kind="subtitle_cue"):
    original, spans, cursor = [], [], 0
    for index, (text, start, end) in enumerate(records or [(source, 1.0, 5.0)]):
        position = source.index(text, cursor)
        cursor = position + len(text)
        original.append({"text": text, "start": start, "end": end})
        spans.append({"recognition_id": f"r{index}", "json_pointer": f"/segments/{index}",
                      "canonical_char_span": [position, cursor], "recognition_char_span": [0, len(text)],
                      "text": text, "timing": {"kind": kind, "start_seconds": start, "end_seconds": end}})
    frozen = {"kind": "frozen_translation_units", "language": "en", "transcript_sha256": "a" * 64,
              "canonical_text": source, "units": [{"unit_id": "u000001", "text": source,
                                                     "owned_char_span": [0, len(source)], "source_spans": spans}]}
    document = {"kind": "translation", "language": "bg", "source_language": "en",
                "source_transcript_sha256": "a" * 64,
                "units": [{"unit_id": "u000001", "source_text": source, "text": target,
                           "raw_output": "RAW\n" + target}]}
    core = reconstruct_translation(document, frozen, {"language": "en", "canonical_text": source, "segments": original},
                                   translation_identity={"sha256": "b" * 64})

    def tokens(text):
        return [{"index": n, "text": m.group(), "char_span": [m.start(), m.end()]}
                for n, m in enumerate(re.finditer(r"\S+", text))]

    evidence = [{"unit_id": "u000001", "source_text": source, "target_text": target,
                 "source_tokens": tokens(source), "target_tokens": tokens(target),
                 "alignments": {"mutual_argmax": links, "itermax": links},
                 "similarity_evidence": {"note": "Synthetic links are not semantic verification"}}]
    return core, evidence


class AlignedSubtitleTests(unittest.TestCase):
    def draft(self, *args, **kwargs):
        return reconstruct_aligned_drafts(*fixture(*args, **kwargs))

    def test_one_to_many_uses_whole_cue_without_word_timestamps(self):
        result = self.draft("Go!", "Тръгвай сега!", [[0, 0], [0, 1]])
        cue = result["units"][0]["draft_cues"][0]
        self.assertEqual(cue["text"], "Тръгвай сега!")
        self.assertEqual(cue["timing"]["status"], "provisional_source_cue")
        self.assertEqual((cue["timing"]["start_seconds"], cue["timing"]["end_seconds"]), (1.0, 5.0))
        self.assertIsNone(cue["timing"]["target_word_timestamps"])
        self.assertIsNone(cue["timing"]["source_word_timestamps"])
        self.assertEqual(result["units"][0]["aligned_correspondences"][0]["relationship"], "one_to_many")
        self.assertFalse(result["publication_eligible"])

    def test_many_to_many_links_and_source_timing_provenance_are_retained(self):
        result = self.draft("Please go. Wait!", "Моля, тръгни и чакай!", [[0, 0], [1, 1], [2, 2], [2, 3]],
                            records=[("Please go.", 1, 3), ("Wait!", 3.1, 5)])
        relations = result["units"][0]["aligned_correspondences"]
        self.assertEqual(len(relations), 1)
        self.assertEqual(relations[0]["relationship"], "many_to_many")
        self.assertEqual(len(relations[0]["source_record_ids"]), 2)
        self.assertEqual(result["units"][0]["source_records"][0]["original_record"]["start"], 1)

    def test_adjacent_target_phrases_sharing_one_source_cue_are_combined(self):
        result = self.draft("Hello goodbye.", "Здравей. Довиждане.", [[0, 0], [1, 1]])
        cues = result["units"][0]["draft_cues"]
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0]["text"], "Здравей. Довиждане.")
        self.assertEqual(len(cues[0]["target_phrase_ids"]), 2)

    def test_local_crossing_merges_cues_in_preserved_bulgarian_order(self):
        result = self.draft("First. Second.", "Второ. Първо.", [[0, 1], [1, 0]],
                            records=[("First.", 1, 2), ("Second.", 2.1, 3)])
        unit = result["units"][0]
        self.assertEqual(len(unit["draft_cues"]), 1)
        self.assertEqual(unit["draft_cues"][0]["text"], "Второ. Първо.")
        self.assertTrue(unit["aligned_correspondences"][0]["reordered"])
        self.assertEqual(unit["draft_cues"][0]["timing"]["end_seconds"], 3)

    def test_unlinked_target_content_remains_unresolved_in_partial_srt_sidecar(self):
        result = self.draft("Yes. No.", "Да. Не.", [[0, 0]], records=[("Yes.", 1, 2), ("No.", 3, 4)])
        exported = export_draft_srt(result)
        self.assertIn("00:00:01,000 --> 00:00:02,000\nДа.", exported["srt"])
        self.assertNotIn("Не.", exported["srt"])
        self.assertEqual(exported["unresolved_content"][0]["text"], "Не.")
        self.assertFalse(exported["complete_translation_coverage"])
        self.assertEqual(exported["coverage"]["status"], "partial_inspectable_draft")
        self.assertEqual(exported["coverage"]["timed_characters"] + exported["coverage"]["unresolved_characters"], len("Да. Не."))
        self.assertEqual(result["units"][0]["unmatched_source_word_indices"], [1])

    def test_ambiguous_repeated_words_abstain_without_deleting_repetitions(self):
        result = self.draft("No no.", "Не не.", [[0, 0], [0, 1], [1, 0], [1, 1]])
        cue = result["units"][0]["draft_cues"][0]
        self.assertEqual(cue["text"], "Не не.")
        self.assertEqual(cue["timing"]["status"], "unresolved")
        self.assertIn("Repeated-word", " ".join(cue["timing"]["abstention_reasons"]))

    def test_ordered_intentional_repetition_is_preserved_with_uncertainty(self):
        result = self.draft("No. No.", "Не. Не.", [[0, 0], [1, 1]], records=[("No.", 1, 2), ("No.", 3, 4)])
        unit = result["units"][0]
        self.assertEqual("".join(c["text"] for c in unit["draft_cues"]), "Не. Не.")
        self.assertEqual(len(unit["draft_cues"]), 2)
        self.assertTrue(all(r["status"] == "ordered_repetition_evidence_only" for r in unit["repetition_diagnostics"]))

    def test_partial_source_word_links_retain_original_whole_cue_edges(self):
        result = self.draft("Please stay here.", "Остани тук.", [[1, 0], [2, 1]])
        unit = result["units"][0]
        timing = unit["draft_cues"][0]["timing"]
        self.assertEqual((timing["start_seconds"], timing["end_seconds"]), (1.0, 5.0))
        self.assertEqual(unit["aligned_correspondences"][0]["source_cue_word_coverage"][0]["unlinked_word_indices"], [0])
        self.assertIn("Partial source", " ".join(timing["uncertainty"]))

    def test_clipped_coarse_source_cue_does_not_authorize_within_cue_bounds(self):
        core, evidence = fixture("Go!", "Тръгвай!", [[0, 0]])
        core["units"][0]["source_records"][0]["clipped_source_record"] = True
        result = reconstruct_aligned_drafts(core, evidence)
        timing = result["units"][0]["draft_cues"][0]["timing"]
        self.assertIsNone(timing["start_seconds"])
        self.assertIn("Clipped", " ".join(timing["abstention_reasons"]))

    def test_non_subtitle_timing_is_not_silently_reclassified(self):
        result = self.draft("Go!", "Тръгвай!", [[0, 0]], kind="adjusted_segment")
        self.assertEqual(result["content_coverage"]["status"], "unresolved_only")
        self.assertEqual(export_draft_srt(result)["srt"], "")

    def test_nonlocal_diffuse_word_links_remain_unresolved(self):
        result = self.draft("First. Middle. Last.", "Дума.", [[0, 0], [2, 0]],
                            records=[("First.", 1, 2), ("Middle.", 3, 4), ("Last.", 5, 6)])
        reasons = result["units"][0]["draft_cues"][0]["timing"]["abstention_reasons"]
        self.assertIn("diffusely", " ".join(reasons))
        self.assertIn("noncontiguous", " ".join(reasons))

    def test_overlapping_proposed_cues_are_withdrawn_with_original_bounds(self):
        result = self.draft("Yes. No.", "Да. Не.", [[0, 0], [1, 1]], records=[("Yes.", 1, 4), ("No.", 3, 5)])
        cues = result["units"][0]["draft_cues"]
        self.assertTrue(all(c["timing"]["status"] == "unresolved" for c in cues))
        self.assertEqual(cues[0]["timing"]["proposed_source_cue_bounds"], {"start_seconds": 1, "end_seconds": 4})

    def test_nonmonotonic_source_bounds_are_not_retimed(self):
        result = self.draft("Yes. No.", "Да. Не.", [[0, 0], [1, 1]], records=[("Yes.", 3, 4), ("No.", 1, 2)])
        self.assertEqual(result["content_coverage"]["timed_characters"], 0)

    def test_all_original_whitespace_raw_outputs_and_characters_restore(self):
        target = "\tЗдравей.  \nДовиждане!  "
        core, evidence = fixture("Hello goodbye.", target, [[0, 0], [1, 1]])
        before = copy.deepcopy((core, evidence))
        result = reconstruct_aligned_drafts(core, evidence)
        unit = result["units"][0]
        self.assertEqual("".join(c["text"] for c in unit["draft_cues"]), target)
        self.assertEqual("".join(restore_display(c["display"]) for c in unit["draft_cues"]), target)
        self.assertEqual(unit["raw_output"], "RAW\n" + target)
        self.assertEqual((core, evidence), before)
        self.assertTrue(result["content_coverage"]["exactly_once_in_original_order"])

    def test_readability_diagnostics_do_not_condense_or_retime(self):
        result = self.draft("Word", "ДългаДума" * 15, [[0, 0]], records=[("Word", 1, 1.1)])
        cue = result["units"][0]["draft_cues"][0]
        self.assertIn("line_overflow", cue["display"]["diagnostics"]["flags"])
        self.assertIn("reading_speed_above_warning", cue["display"]["diagnostics"]["flags"])
        self.assertEqual(cue["timing"]["end_seconds"], 1.1)
        self.assertEqual(cue["text"], "ДългаДума" * 15)

    def test_exact_alignment_identity_and_token_spans_are_required(self):
        mutations = [
            lambda e: e[0].update(source_text="Different"),
            lambda e: e[0].update(target_text="Различно"),
            lambda e: e[0].update(unit_id="other"),
            lambda e: e[0]["source_tokens"][0].update(char_span=[1, 3]),
            lambda e: e[0]["source_tokens"][0].update(index=True),
            lambda e: e[0]["alignments"].update(mutual_argmax=[[0, 0], [0, 0]]),
            lambda e: e[0]["alignments"].update(mutual_argmax=[[9, 0]]),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                core, evidence = fixture("Go!", "Тръгвай!", [[0, 0]])
                mutate(evidence)
                with self.assertRaises(ValueError):
                    reconstruct_aligned_drafts(core, evidence)

    def test_methods_are_explicit_and_deterministic(self):
        core, evidence = fixture("Go!", "Тръгвай!", [[0, 0]])
        a = reconstruct_aligned_drafts(core, evidence, method="itermax")
        self.assertEqual(a, reconstruct_aligned_drafts(core, evidence, method="itermax"))
        self.assertEqual(a["method"], "itermax")
        with self.assertRaises(ValueError):
            reconstruct_aligned_drafts(core, evidence, method="latest")

    def test_no_files_references_or_models_are_opened(self):
        core, evidence = fixture("Go!", "Тръгвай!", [[0, 0]])
        with patch.object(builtins, "open", side_effect=AssertionError("No runtime file access")):
            result = reconstruct_aligned_drafts(core, evidence)
            exported = export_draft_srt(result)
        self.assertFalse(result["reference_inputs_used"])
        self.assertFalse(exported["publication_eligible"])

    def test_srt_does_not_round_away_a_positive_duration(self):
        result = self.draft("Go!", "Тръгвай!", [[0, 0]], records=[("Go!", 1, 1.0001)])
        with self.assertRaisesRegex(ValueError, "collapses"):
            export_draft_srt(result)

    def test_empty_word_links_are_valid_unresolved_evidence(self):
        result = self.draft("Go!", "Тръгвай!", [])
        self.assertEqual(result["units"][0]["selected_word_links"], [])
        self.assertEqual(result["content_coverage"]["timed_characters"], 0)
        self.assertEqual(result["content_coverage"]["unresolved_characters"], len("Тръгвай!"))

    def two_units(self, *, overlap=False):
        core, evidence = fixture("Yes. No.", "Да. Не.", [[0, 0], [1, 1]],
                                 records=[("Yes.", 1, 4 if overlap else 2), ("No.", 3, 5)])
        frozen = core["frozen_units_document"]
        spans = frozen["units"][0]["source_spans"]
        frozen["units"] = [
            {"unit_id": "u000001", "text": "Yes. ", "owned_char_span": [0, 5], "source_spans": [spans[0]]},
            {"unit_id": "u000002", "text": "No.", "owned_char_span": [5, 8], "source_spans": [spans[1]]},
        ]
        document = core["translation_document"]
        document["units"] = [{"unit_id": "u000001", "source_text": "Yes. ", "text": "Да. ", "raw_output": "RAW1"},
                             {"unit_id": "u000002", "source_text": "No.", "text": "Не.", "raw_output": "RAW2"}]
        core = reconstruct_translation(document, frozen, core["source_document"], translation_identity=core["translation_identity"])
        evidence = [fixture(source, target, [[0, 0]])[1][0] for source, target in [("Yes. ", "Да. "), ("No.", "Не.")]]
        evidence[1]["unit_id"] = "u000002"
        return core, evidence

    def test_source_token_offsets_map_to_nonzero_canonical_unit_offsets(self):
        result = reconstruct_aligned_drafts(*self.two_units())
        second = result["units"][1]
        self.assertEqual(second["source_records"][0]["canonical_char_span"], [5, 8])
        self.assertEqual(second["draft_cues"][0]["timing"]["source_record_ids"], ["u000002:r000001"])
        self.assertEqual(second["draft_cues"][0]["timing"]["start_seconds"], 3)
        self.assertTrue(export_draft_srt(result)["complete_translation_coverage"])

    def test_cross_unit_conflicts_are_withdrawn_without_losing_either_raw_output(self):
        result = reconstruct_aligned_drafts(*self.two_units(overlap=True))
        self.assertEqual(result["content_coverage"]["timed_characters"], 0)
        self.assertEqual([u["raw_output"] for u in result["units"]], ["RAW1", "RAW2"])
        self.assertEqual("".join(r["text"] for r in result["unresolved_content"]), "Да. Не.")

    def test_export_rejects_incorrect_partial_completeness_metadata(self):
        result = self.draft("Yes. No.", "Да. Не.", [[0, 0]], records=[("Yes.", 1, 2), ("No.", 3, 4)])
        result["content_coverage"]["status"] = "complete_timed_draft"
        with self.assertRaisesRegex(ValueError, "completeness"):
            export_draft_srt(result)


if __name__ == "__main__":
    unittest.main()
