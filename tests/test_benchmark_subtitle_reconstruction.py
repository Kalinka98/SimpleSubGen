import builtins
import copy
import hashlib
import unittest
from unittest.mock import patch

from benchmarks.subtitle_reconstruction import reconstruct_translation, segment_target_phrases


class SubtitleReconstructionTests(unittest.TestCase):
    def fixture(self, source, target, *, records=None, kind="subtitle_cue"):
        if records is None:
            records = [(source, 1.0, 5.0)]
        segments, spans, cursor = [], [], 0
        for index, (text, start, end) in enumerate(records):
            position = source.find(text, cursor)
            self.assertGreaterEqual(position, 0)
            cursor = position + len(text)
            segments.append({"text": text, "start": start, "end": end})
            if kind == "chunk_window":
                segments[-1].update(
                    offset_seconds=start,
                    duration_seconds=end - start if isinstance(start, (int, float)) and isinstance(end, (int, float)) else None,
                )
            elif kind == "future_forced_alignment":
                segments[-1].update(
                    timing={"kind": kind, "start_seconds": start, "end_seconds": end},
                    alignment_provenance={"method": "synthetic_forced_alignment", "audio_sha256": "d" * 64},
                )
            spans.append({
                "recognition_id": f"r{index + 1:06d}",
                "recognition_index": index, "json_pointer": f"/segments/{index}",
                "canonical_char_span": [position, cursor],
                "recognition_char_span": [0, len(text)], "text": text,
                "source_chunk_indices": [], "ownership_decision": None,
                "timing": {"kind": kind, "start_seconds": start, "end_seconds": end},
            })
        frozen = {
            "kind": "frozen_translation_units", "language": "en",
            "transcript_sha256": "a" * 64, "source_sha256": "b" * 64,
            "canonical_text": source,
            "units": [{
                "unit_id": "u000001", "text": source,
                "owned_char_span": [0, len(source)], "source_spans": spans,
            }],
        }
        translated = {
            "kind": "translation", "language": "bg", "source_language": "en",
            "source_transcript_sha256": "a" * 64,
            "units": [{
                "unit_id": "u000001", "source_text": source,
                "text": target, "raw_output": "RAW\n" + target + "\n",
                "source_ownership": {
                    "owned_char_span": [0, len(source)], "source_spans": copy.deepcopy(spans),
                },
                "error": None,
            }],
        }
        original = {
            "kind": "transcript", "language": "en", "text": source,
            "canonical_text": source, "source_identity": {"sha256": "b" * 64},
            "segments": segments,
        }
        identity = {"path": "/local/saved/translation.bg.json", "sha256": "c" * 64, "size_bytes": 100}
        return translated, frozen, original, identity

    def reconstruct(self, fixture, **kwargs):
        translated, frozen, original, identity = fixture
        return reconstruct_translation(
            translated, frozen, original, translation_identity=identity, **kwargs,
        )

    def unit(self, fixture):
        return self.reconstruct(fixture)["units"][0]

    def test_unicode_whitespace_and_raw_output_are_lossless_and_inputs_unchanged(self):
        fixture = self.fixture("Please wait. Wait!", "  Чакай, чакай!\n\n  Не—не…  \t")
        before = copy.deepcopy(fixture)
        result = self.reconstruct(fixture)
        unit = result["units"][0]
        self.assertEqual(fixture, before)
        self.assertEqual(unit["original_translation_unit"], fixture[0]["units"][0])
        self.assertEqual(unit["raw_output"], fixture[0]["units"][0]["raw_output"])
        self.assertEqual(result["source_document"], fixture[2])
        self.assertEqual(result["translation_identity"], fixture[3])
        self.assertEqual("".join(p["text"] for p in unit["target_phrases"]), unit["target_text"])
        self.assertEqual("".join(c["text"] for c in unit["draft_cues"]), unit["target_text"])
        cursor = 0
        for phrase in unit["target_phrases"]:
            start, end = phrase["translation_char_span"]
            self.assertEqual(start, cursor)
            self.assertEqual(unit["target_text"][start:end], phrase["text"])
            cursor = end
        self.assertEqual(cursor, len(unit["target_text"]))
        self.assertEqual(unit["content_coverage"]["recovered_text_sha256"], hashlib.sha256(unit["target_text"].encode()).hexdigest())
        self.assertTrue(result["content_coverage"]["exactly_once_in_original_order"])
        self.assertFalse(result["publication_eligible"])

    def test_phrase_boundaries_preserve_abbreviations_numbers_and_complete_long_tokens(self):
        text = "Dr. Élodie paid 12.50; then waited. " + "МногоДългоСобственоИме" * 10
        phrases = segment_target_phrases(text)
        self.assertEqual("".join(p["text"] for p in phrases), text)
        self.assertEqual(phrases[0]["text"], "Dr. Élodie paid 12.50; ")
        self.assertEqual(phrases[1]["text"], "then waited. ")
        self.assertEqual(len(phrases), 3)
        self.assertEqual(len(segment_target_phrases(text, split_clauses=False)), 2)

    def test_equal_sentence_counts_and_punctuation_do_not_force_correspondence(self):
        unit = self.unit(self.fixture("You should wait. Then leave!", "Тръгни веднага. После чакай!"))
        self.assertEqual(len(unit["source_phrases"]), len(unit["target_phrases"]))
        self.assertEqual([r["status"] for r in unit["correspondences"]], ["unresolved"])
        region = unit["correspondences"][0]
        self.assertEqual(len(region["source_phrase_ids"]), 2)
        self.assertEqual(len(region["target_phrase_ids"]), 2)
        self.assertFalse(unit["structural_evidence"]["matching_counts_establish_correspondence"])
        self.assertTrue(all(c["timing"]["start_seconds"] is None for c in unit["draft_cues"]))

    def test_different_sentence_counts_keep_unresolved_region_without_target_loss(self):
        unit = self.unit(self.fixture("Wait. Then go.", "Изчакай и после тръгни."))
        relation = unit["correspondences"][0]
        self.assertEqual(relation["status"], "unresolved")
        self.assertEqual(relation["relationship"], "many_to_one")
        self.assertTrue(unit["content_coverage"]["exactly_once_in_original_order"])

    def test_unique_number_anchors_support_source_record_draft_not_word_times(self):
        unit = self.unit(self.fixture("There are 12 cats.", "Има 12 котки."))
        self.assertEqual(unit["correspondences"][0]["status"], "anchored_candidate")
        timing = unit["draft_cues"][0]["timing"]
        self.assertEqual(timing["status"], "draft_source_anchor")
        self.assertEqual((timing["start_seconds"], timing["end_seconds"]), (1.0, 5.0))
        self.assertIsNone(timing["target_word_timestamps"])
        self.assertEqual(timing["evidence_kinds"], ["subtitle_cue"])
        self.assertIn("not acoustic", " ".join(timing["uncertainty"]))
        self.assertFalse(timing["publication_eligible"])

    def test_exact_unicode_name_anchor_is_a_candidate_without_transliteration_guessing(self):
        unit = self.unit(self.fixture("Please call Élodie.", "Моля, извикай Élodie."))
        anchored = [r for r in unit["correspondences"] if r["status"] == "anchored_candidate"]
        self.assertEqual(len(anchored), 1)
        self.assertEqual(anchored[0]["evidence"][0]["evidence"]["anchor_kind"], "exact_proper_name_like")
        unresolved = self.unit(self.fixture("Please call Élodie.", "Моля, извикай Елодѝ."))
        self.assertFalse(any(r["status"] == "anchored_candidate" for r in unresolved["correspondences"]))

    def test_one_to_many_anchors_never_allocate_proportional_target_times(self):
        unit = self.unit(self.fixture("Numbers 12 and 34.", "Число 12. Число 34."))
        relation = unit["correspondences"][0]
        self.assertEqual(relation["relationship"], "one_to_many")
        self.assertEqual(relation["status"], "anchored_candidate")
        for cue in unit["draft_cues"]:
            self.assertEqual(cue["timing"]["status"], "unresolved")
            self.assertIsNone(cue["timing"]["start_seconds"])
            self.assertIn("share source", " ".join(cue["timing"]["uncertainty"]))

    def test_many_to_many_connected_graph_is_retained(self):
        unit = self.unit(self.fixture("Take 12 and 34. Then 56.", "Вземи 12. После 34 и 56."))
        relation = unit["correspondences"][0]
        self.assertEqual(relation["relationship"], "many_to_many")
        self.assertEqual(len(relation["source_phrase_ids"]), 2)
        self.assertEqual(len(relation["target_phrase_ids"]), 2)
        self.assertEqual(len(relation["evidence"]), 3)
        self.assertTrue(all(c["timing"]["status"] == "unresolved" for c in unit["draft_cues"]))

    def test_reordered_unique_anchors_are_explicit_crossings(self):
        unit = self.unit(self.fixture("Use 12. Then 34.", "Използвай 34. После 12."))
        self.assertEqual([r["status"] for r in unit["correspondences"]], ["crossing", "crossing"])
        self.assertTrue(all(c["timing"]["start_seconds"] is None for c in unit["draft_cues"]))
        self.assertEqual("".join(c["text"] for c in unit["draft_cues"]), "Използвай 34. После 12.")

    def test_repeated_words_and_numbers_remain_ambiguous_without_count_pairing(self):
        unit = self.unit(self.fixture("Again 12. Again 12.", "Пак 12. Пак 12."))
        self.assertTrue(any(r["status"] == "ambiguous" for r in unit["correspondences"]))
        self.assertFalse(any(r["status"] == "anchored_candidate" for r in unit["correspondences"]))
        self.assertEqual("".join(p["text"] for p in unit["target_phrases"]), "Пак 12. Пак 12.")

    def test_unmatched_source_and_target_phrases_are_explicit(self):
        source_missing = self.unit(self.fixture("Use 12. Then wait.", "Използвай 12."))
        self.assertTrue(any(r["status"] == "source_unmatched" for r in source_missing["correspondences"]))
        target_extra = self.unit(self.fixture("Use 12.", "Използвай 12. После чакай."))
        self.assertTrue(any(r["status"] == "target_unmatched" for r in target_extra["correspondences"]))

    def test_missing_or_invalid_timing_keeps_null_and_navigation_explanation(self):
        for records in ([], [("Use 12.", None, None)], [("Use 12.", 4, 1)]):
            with self.subTest(records=records):
                unit = self.unit(self.fixture("Use 12.", "Използвай 12.", records=records))
                timing = unit["draft_cues"][0]["timing"]
                self.assertEqual(timing["status"], "unresolved")
                self.assertIsNone(timing["start_seconds"])
                self.assertIsNone(timing["end_seconds"])

    def test_timing_types_remain_distinct_and_chunk_window_is_navigation_only(self):
        for kind in ("native_word", "adjusted_segment", "subtitle_cue", "chunk_window", "future_forced_alignment"):
            with self.subTest(kind=kind):
                unit = self.unit(self.fixture("Use 12.", "Използвай 12.", kind=kind))
                timing = unit["draft_cues"][0]["timing"]
                self.assertEqual(timing["evidence_kinds"], [kind])
                self.assertIsNone(timing["target_word_timestamps"])
                self.assertEqual(unit["source_records"][0]["timing"]["kind"], kind)
                if kind == "chunk_window":
                    self.assertEqual(timing["status"], "unresolved")
                    self.assertEqual(timing["audio_seek_window"]["start_seconds"], 1.0)
                else:
                    self.assertEqual(timing["status"], "draft_source_anchor")

    def test_one_coarse_record_shared_by_independent_phrase_links_remains_unresolved(self):
        unit = self.unit(self.fixture("Use 12. Use 34.", "Използвай 12. Използвай 34."))
        self.assertTrue(all(c["timing"]["status"] == "unresolved" for c in unit["draft_cues"]))
        self.assertTrue(any("shared" in " ".join(c["timing"]["uncertainty"]) for c in unit["draft_cues"]))
        self.assertEqual(unit["audio_seek_window"]["start_seconds"], 1.0)

    def test_overlapping_or_nonmonotonic_records_in_one_relation_are_unresolved(self):
        for times in (((1, 4), (3, 5)), ((5, 6), (1, 2))):
            with self.subTest(times=times):
                unit = self.unit(self.fixture(
                    "Use 12 and 34.", "Използвай 12 и 34.",
                    records=[("Use 12", *times[0]), ("and 34.", *times[1])], kind="native_word",
                ))
                timing = unit["draft_cues"][0]["timing"]
                self.assertEqual(timing["status"], "unresolved")
                self.assertTrue(any("overlap" in n or "nonmonotonic" in n for n in timing["uncertainty"]))

    def test_distinct_anchor_candidates_with_unsafe_intervals_are_both_withdrawn(self):
        for times in (((1, 4), (3, 5)), ((5, 6), (1, 2))):
            with self.subTest(times=times):
                unit = self.unit(self.fixture(
                    "Use 12. Use 34.", "Използвай 12. Използвай 34.",
                    records=[("Use 12.", *times[0]), ("Use 34.", *times[1])],
                ))
                for cue in unit["draft_cues"]:
                    timing = cue["timing"]
                    self.assertEqual(timing["status"], "unresolved")
                    self.assertIsNone(timing["start_seconds"])
                    self.assertIn("proposed_source_anchor_bounds", timing)
                    self.assertTrue(any("overlap" in n or "nonmonotonic" in n for n in timing["uncertainty"]))

    def test_cross_unit_conflicts_are_withdrawn_without_retiming(self):
        fixture = self.fixture(
            "Use 12. Use 34.", "unused", records=[("Use 12.", 5, 6), ("Use 34.", 1, 2)],
        )
        translated, frozen, original, _ = fixture
        spans = frozen["units"][0]["source_spans"]
        frozen["units"] = []
        translated["units"] = []
        for index, (a, b, target) in enumerate(((0, 8, "Използвай 12. "), (8, 15, "Използвай 34."))):
            unit_id = f"u{index + 1:06d}"
            text = frozen["canonical_text"][a:b]
            frozen["units"].append({
                "unit_id": unit_id, "text": text, "owned_char_span": [a, b],
                "source_spans": [spans[index]],
            })
            translated["units"].append({"unit_id": unit_id, "source_text": text, "text": target})
        result = self.reconstruct(fixture)
        self.assertTrue(all(u["draft_cues"][0]["timing"]["status"] == "unresolved" for u in result["units"]))
        self.assertTrue(all("proposed_source_anchor_bounds" in u["draft_cues"][0]["timing"] for u in result["units"]))

    def test_boundary_crossing_record_is_never_silently_trimmed(self):
        fixture = self.fixture("Use 12.", "Използвай 12.")
        fixture[2]["segments"][0]["text"] = "Before. Use 12. After."
        fixture[1]["units"][0]["source_spans"][0]["recognition_char_span"] = [8, 15]
        fixture[0]["units"][0]["source_ownership"]["source_spans"] = copy.deepcopy(fixture[1]["units"][0]["source_spans"])
        unit = self.unit(fixture)
        self.assertEqual(unit["source_records"][0]["original_record"]["text"], "Before. Use 12. After.")
        self.assertTrue(unit["source_records"][0]["clipped_source_record"])
        self.assertEqual(unit["draft_cues"][0]["timing"]["status"], "unresolved")
        self.assertEqual(unit["source_records"][0]["timing"]["start_seconds"], 1.0)

    def test_deterministic_and_does_not_open_reference_or_other_files(self):
        fixture = self.fixture("Use 12.", "Използвай 12.")
        fixture[2]["forbidden_reference_path"] = "/must/not/be/read/bg-corrections.json"
        expected = self.reconstruct(fixture)
        with patch.object(builtins, "open", side_effect=AssertionError("No reference or model I/O")):
            self.assertEqual(self.reconstruct(fixture), expected)
        with self.assertRaisesRegex(ValueError, "English-only"):
            other = copy.deepcopy(fixture)
            other[2]["language"] = "bg"
            self.reconstruct(other)

    def test_rejects_exact_identity_and_ownership_drift(self):
        fixture = self.fixture("Use 12.", "Използвай 12.")
        alterations = [
            lambda f: f[0].update(source_transcript_sha256="d" * 64),
            lambda f: f[0]["units"][0].update(unit_id="different"),
            lambda f: f[0]["units"][0].update(source_text="Changed"),
            lambda f: f[0]["units"][0]["source_ownership"].update(owned_char_span=[1, 7]),
            lambda f: f[1].update(canonical_text="Changed"),
            lambda f: f[1]["units"][0]["source_spans"][0].update(text="Changed"),
            lambda f: f[3].update(sha256="not-a-sha256"),
        ]
        for index, alter in enumerate(alterations):
            with self.subTest(alteration=index):
                changed = copy.deepcopy(fixture)
                alter(changed)
                with self.assertRaises(ValueError):
                    self.reconstruct(changed)

    def test_negative_and_out_of_clip_bounds_are_not_used_for_cues_or_seeking(self):
        for start, end, duration in ((-2, 1, 5), (1, 6, 5)):
            with self.subTest(bounds=(start, end)):
                fixture = self.fixture("Use 12.", "Използвай 12.", records=[("Use 12.", start, end)])
                audio_identity = {"audio_sha256": "d" * 64, "clip_duration_seconds": duration}
                result = self.reconstruct(fixture, audio_identity=audio_identity)
                self.assertEqual(result["audio_identity"], audio_identity)
                unit = result["units"][0]
                record = unit["source_records"][0]
                self.assertFalse(record["valid_temporal_bounds"])
                self.assertFalse(record["navigation_eligible"])
                self.assertEqual(record["timing"]["start_seconds"], start)
                self.assertEqual(record["timing"]["end_seconds"], end)
                self.assertIsNone(unit["audio_seek_window"]["start_seconds"])
                self.assertIsNone(unit["audio_seek_window"]["end_seconds"])
                self.assertEqual(unit["draft_cues"][0]["timing"]["status"], "unresolved")
        for duration in (0, -1, True, float("nan"), float("inf"), None):
            with self.subTest(duration=duration), self.assertRaisesRegex(ValueError, "clip duration"):
                self.reconstruct(self.fixture("Use 12.", "Използвай 12."), audio_identity={"clip_duration_seconds": duration})

    def test_missing_original_pointer_and_text_or_timing_mismatch_remain_raw_unresolved(self):
        for change in ("pointer", "text", "timing", "typed_kind"):
            with self.subTest(change=change):
                fixture = self.fixture("Use 12.", "Използвай 12.")
                saved = fixture[1]["units"][0]["source_spans"][0]
                if change == "pointer":
                    saved["json_pointer"] = "/segments/999"
                elif change == "text":
                    fixture[2]["segments"][0]["text"] = "Changed."
                elif change == "timing":
                    saved["timing"].update(start_seconds=100, end_seconds=200)
                else:
                    fixture[2]["segments"][0]["timing"] = {"kind": "native_word", "start_seconds": 1, "end_seconds": 5}
                fixture[0]["units"][0]["source_ownership"]["source_spans"] = copy.deepcopy(fixture[1]["units"][0]["source_spans"])
                unit = self.unit(fixture)
                self.assertEqual(unit["source_records"][0]["saved_source_span"], saved)
                self.assertFalse(unit["source_records"][0]["source_provenance_validation"]["valid"])
                self.assertEqual(unit["draft_cues"][0]["timing"]["status"], "unresolved")
                self.assertIsNone(unit["audio_seek_window"]["start_seconds"])
                self.assertTrue(unit["audio_seek_window"]["uncertainty"])

    def test_chunk_seek_bounds_require_actual_original_offset_duration_derivation(self):
        fixture = self.fixture("Use 12.", "Използвай 12.", kind="chunk_window")
        original = fixture[2]["segments"].pop()
        fixture[2]["raw"] = {"chunks": [{
            "offset_seconds": original["offset_seconds"], "duration_seconds": original["duration_seconds"],
            "result": {"text": original["text"]},
        }]}
        fixture[1]["units"][0]["source_spans"][0]["json_pointer"] = "/raw/chunks/0/result/text"
        fixture[0]["units"][0]["source_ownership"]["source_spans"] = copy.deepcopy(fixture[1]["units"][0]["source_spans"])
        unit = self.unit(fixture)
        self.assertEqual(unit["audio_seek_window"]["start_seconds"], 1)
        self.assertEqual(unit["draft_cues"][0]["timing"]["status"], "unresolved")
        fixture[2]["raw"]["chunks"][0]["offset_seconds"] = 100
        invalid = self.unit(fixture)
        self.assertIsNone(invalid["audio_seek_window"]["start_seconds"])
        self.assertFalse(invalid["source_records"][0]["source_provenance_validation"]["valid"])

    def test_forced_estimates_require_typed_method_and_matching_audio_provenance(self):
        fixture = self.fixture("Use 12.", "Използвай 12.", kind="future_forced_alignment")
        audio = {"audio_sha256": "d" * 64, "clip_duration_seconds": 5}
        valid = self.reconstruct(fixture, audio_identity=audio)["units"][0]
        self.assertEqual(valid["draft_cues"][0]["timing"]["status"], "draft_source_anchor")
        for change in ("missing", "wrong_audio", "untyped"):
            changed = copy.deepcopy(fixture)
            if change == "missing":
                del changed[2]["segments"][0]["alignment_provenance"]
            elif change == "wrong_audio":
                changed[2]["segments"][0]["alignment_provenance"]["audio_sha256"] = "e" * 64
            else:
                del changed[2]["segments"][0]["timing"]
            unit = self.reconstruct(changed, audio_identity=audio)["units"][0]
            self.assertEqual(unit["draft_cues"][0]["timing"]["status"], "unresolved")
            self.assertIsNone(unit["audio_seek_window"]["start_seconds"])

    def test_configuration_is_explicit_and_does_not_accept_inference_side_effects(self):
        fixture = self.fixture("Use 12, then wait.", "Използвай 12, после чакай.")
        first = self.reconstruct(fixture)
        second = self.reconstruct(fixture, configuration={"split_clauses": False})
        self.assertNotEqual(first["reconstruction_id"], second["reconstruction_id"])
        self.assertEqual(len(second["units"][0]["target_phrases"]), 1)
        with self.assertRaises(ValueError):
            self.reconstruct(fixture, configuration={"model": "never-load"})


if __name__ == "__main__":
    unittest.main()
