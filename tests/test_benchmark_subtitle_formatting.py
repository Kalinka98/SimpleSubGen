"""Experimental target formatting preserves all generated content and raw text."""

import copy
import math
import unittest

from benchmarks.subtitle_formatting import (
    DEFAULT_CONFIGURATION,
    format_target_phrase,
    restore_display,
)


class SubtitleFormattingTests(unittest.TestCase):
    def test_default_profile_is_deterministic_and_does_not_mutate_configuration(self):
        configuration = {"max_line_chars": 24}
        before = copy.deepcopy(configuration)
        raw = "We need to leave, because the next train will arrive soon."
        result = format_target_phrase(raw, configuration=configuration, duration_seconds=4)
        self.assertEqual(
            result, format_target_phrase(raw, configuration=configuration, duration_seconds=4)
        )
        self.assertEqual(configuration, before)
        self.assertEqual(result["configuration"]["max_lines"], 2)
        self.assertEqual(DEFAULT_CONFIGURATION["max_line_chars"], 42)
        self.assertEqual(restore_display(result), raw)

    def test_exact_raw_whitespace_has_full_contiguous_coverage(self):
        raw = " \tFirst   phrase\r\nsecond\tphrase.  \n"
        result = format_target_phrase(raw, configuration={"max_line_chars": 15})
        self.assertEqual(result["normalized_text"], "First phrase second phrase.")
        self.assertEqual(restore_display(result), raw)
        self.assertEqual("".join(item["raw_text"] for item in result["edit_map"]), raw)
        self.assertEqual(
            "".join(item["display_text"] for item in result["edit_map"]), result["display_text"]
        )
        raw_offset = display_offset = 0
        for item in result["edit_map"]:
            self.assertEqual(item["raw_span"][0], raw_offset)
            self.assertEqual(item["display_span"][0], display_offset)
            raw_offset, display_offset = item["raw_span"][1], item["display_span"][1]
        self.assertEqual(raw_offset, len(raw))
        self.assertEqual(display_offset, len(result["display_text"]))
        self.assertTrue(result["normalization_edits"])
        self.assertTrue(result["line_break_edits"])
        for item in result["line_break_edits"]:
            start, end = item["normalized_span"]
            self.assertEqual(result["normalized_text"][start:end], " ")

    def test_empty_and_whitespace_only_inputs_remain_reversible(self):
        for raw in ("", "  ", "\t\r\n\u2003"):
            with self.subTest(raw=raw):
                result = format_target_phrase(raw)
                self.assertEqual(result["display_text"], "")
                self.assertEqual(result["lines"], [])
                self.assertEqual(result["diagnostics"]["line_lengths"], [])
                self.assertIn("empty_text", result["diagnostics"]["flags"])
                self.assertEqual(restore_display(result), raw)

    def test_long_words_are_complete_and_explicitly_overflow(self):
        word = "непротивоконституционствувателствувайте" * 2
        raw = f"{word} is unchanged."
        result = format_target_phrase(raw, configuration={"max_line_chars": 12})
        self.assertIn(word, result["lines"])
        self.assertEqual(result["display_text"].split(), raw.split())
        self.assertTrue(result["diagnostics"]["overflow_lines"])
        self.assertIn("max_line_chars", result["diagnostics"]["unsatisfied_constraints"])
        self.assertFalse(result["diagnostics"]["display_constraints_satisfied"])
        self.assertEqual(restore_display(result), raw)

    def test_adjacent_capitalized_names_stay_together_when_a_fit_exists(self):
        raw = "We saw John Smith at the station."
        result = format_target_phrase(raw, configuration={"max_line_chars": 20})
        self.assertIn("John Smith", result["display_text"])
        self.assertTrue(all(size <= 20 for size in result["diagnostics"]["line_lengths"]))

    def test_punctuation_is_a_preferred_phrase_boundary(self):
        raw = "Come here, we have to leave."
        result = format_target_phrase(raw, configuration={"max_line_chars": 18})
        self.assertEqual(result["lines"], ["Come here,", "we have to leave."])

    def test_long_text_keeps_every_repetition_in_at_most_two_lines(self):
        raw = "Stop! " * 1000 + "Never remove repetitions."
        result = format_target_phrase(raw)
        self.assertEqual(len(result["lines"]), 2)
        self.assertEqual(result["display_text"].split(), raw.split())
        self.assertEqual(result["display_text"].count("Stop!"), 1000)
        self.assertIn("line_overflow", result["diagnostics"]["flags"])
        self.assertFalse(result["diagnostics"]["too_many_lines"])
        self.assertEqual(restore_display(result), raw)

    def test_line_count_can_be_configured_without_avoidable_overflow(self):
        raw = "aaaaaa bbbbbb cccccc"
        result = format_target_phrase(raw, configuration={"max_lines": 3, "max_line_chars": 10})
        self.assertEqual(result["lines"], ["aaaaaa", "bbbbbb", "cccccc"])
        self.assertTrue(result["diagnostics"]["display_constraints_satisfied"])
        single = format_target_phrase(raw, configuration={"max_lines": 1, "max_line_chars": 10})
        self.assertEqual(single["lines"], [raw])
        self.assertIn("max_line_chars", single["diagnostics"]["unsatisfied_constraints"])

    def test_unknown_zero_and_negative_duration_never_report_cps(self):
        for duration, reason in (
            (None, "duration_not_provided"),
            (0, "duration_must_be_positive"),
            (-1, "duration_must_be_positive"),
        ):
            with self.subTest(duration=duration):
                result = format_target_phrase("Known words.", duration_seconds=duration)
                self.assertIsNone(result["diagnostics"]["cps"])
                self.assertEqual(result["diagnostics"]["cps_reason"], reason)
                self.assertEqual(result["diagnostics"]["gap_status"], "unknown")
                self.assertIn("min_gap_seconds", result["diagnostics"]["unassessed_constraints"])

    def test_cps_uses_explicit_duration_and_configurable_thresholds(self):
        raw = "one  two\nthree"
        result = format_target_phrase(
            raw,
            duration_seconds=2,
            configuration={"preferred_cps": 5, "warning_cps": 6, "min_gap_seconds": 0.2},
        )
        diagnostics = result["diagnostics"]
        self.assertEqual(diagnostics["cps"], len("one two three") / 2)
        self.assertEqual(diagnostics["cps_character_count"], len("one two three"))
        self.assertIsNone(diagnostics["cps_reason"])
        self.assertIn("reading_speed_above_preferred", diagnostics["flags"])
        self.assertIn("reading_speed_above_warning", diagnostics["flags"])
        self.assertEqual(diagnostics["duration_seconds"], 2)
        self.assertEqual(restore_display(result), raw)

    def test_threshold_boundaries_and_provisional_duration_diagnostics(self):
        exact = format_target_phrase("a" * 17, duration_seconds=1)
        self.assertNotIn("reading_speed_above_preferred", exact["diagnostics"]["flags"])
        below = format_target_phrase("a", duration_seconds=0.5)
        above = format_target_phrase("a", duration_seconds=8)
        self.assertEqual(below["diagnostics"]["duration_status"], "below_minimum")
        self.assertEqual(above["diagnostics"]["duration_status"], "above_maximum")
        self.assertEqual(below["diagnostics"]["duration_seconds"], 0.5)
        self.assertEqual(above["diagnostics"]["duration_seconds"], 8)

    def test_configuration_alias_and_invalid_bounds_are_explicit(self):
        result = format_target_phrase("word", configuration={"line_chars": 4})
        self.assertEqual(result["configuration"]["max_line_chars"], 4)
        invalid = (
            {"max_lines": 0},
            {"max_lines": True},
            {"max_lines": 1.5},
            {"max_line_chars": -1},
            {"max_line_chars": "42"},
            {"preferred_cps": 0},
            {"preferred_cps": 21, "warning_cps": 20},
            {"warning_cps": math.inf},
            {"min_duration_seconds": -1},
            {"min_duration_seconds": 7},
            {"min_gap_seconds": -0.1},
            {"min_gap_seconds": True},
            {"unknown": 1},
            {"line_chars": 12, "max_line_chars": 13},
        )
        for configuration in invalid:
            with (
                self.subTest(configuration=configuration),
                self.assertRaises((TypeError, ValueError)),
            ):
                format_target_phrase("word", configuration=configuration)
        for duration in (math.nan, math.inf, -math.inf):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                format_target_phrase("word", duration_seconds=duration)
        for duration in (True, "1"):
            with self.subTest(duration=duration), self.assertRaises(TypeError):
                format_target_phrase("word", duration_seconds=duration)
        with self.assertRaises(TypeError):
            format_target_phrase(None)
        with self.assertRaises(TypeError):
            format_target_phrase("word", configuration=[])

    def test_restore_rejects_content_edits_and_incomplete_or_disordered_ledgers(self):
        original = format_target_phrase(" A\tB  C ", configuration={"max_line_chars": 3})
        mutations = []
        missing = copy.deepcopy(original)
        missing["edit_map"].pop()
        mutations.append(missing)
        reordered = copy.deepcopy(original)
        reordered["edit_map"].reverse()
        mutations.append(reordered)
        wrong_span = copy.deepcopy(original)
        wrong_span["edit_map"][0]["raw_span"] = [1, 2]
        mutations.append(wrong_span)
        changed_word = copy.deepcopy(original)
        changed_word["edit_map"][1]["display_text"] = "Z"
        mutations.append(changed_word)
        changed_raw = copy.deepcopy(original)
        changed_raw["raw_text"] = " A\tB  D "
        mutations.append(changed_raw)
        changed_display = copy.deepcopy(original)
        changed_display["display_text"] += "!"
        mutations.append(changed_display)
        changed_normalized = copy.deepcopy(original)
        changed_normalized["normalized_text"] = "A C"
        mutations.append(changed_normalized)
        for formatting in mutations:
            with self.subTest(formatting=formatting), self.assertRaises(ValueError):
                restore_display(formatting)


if __name__ == "__main__":
    unittest.main()
