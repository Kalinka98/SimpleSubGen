import copy
import unittest

from benchmarks.screening import screen_output
from benchmarks.units import build_units, validate_strategy


def segment(text, start=0, end=1):
    return {"start": start, "end": end, "text": text}


class TranslationUnitTests(unittest.TestCase):
    def test_segments_preserve_membership_and_input(self):
        source = [segment("Antonio", 0, 0), segment("  aspetta.  ", 0, 1)]
        original = copy.deepcopy(source)
        units = build_units(source)
        self.assertEqual(source, original)
        self.assertEqual([unit["source_ids"] for unit in units], [["s000001"], ["s000002"]])
        self.assertEqual([unit["unit_id"] for unit in units], ["u000001", "u000002"])
        self.assertEqual(units[0]["end"], 0)
        self.assertTrue(units[0]["screening_notes"])

    def test_sentences_join_fragments_without_inventing_punctuation(self):
        source = [segment("Il conte", 0, 1), segment("è qui.", 1, 2), segment("Sire,", 2, 3)]
        units = build_units(source, "sentences")
        self.assertEqual([unit["text"] for unit in units], ["Il conte è qui.", "Sire,"])
        self.assertEqual(units[0]["source_indices"], [0, 1])
        self.assertEqual((units[0]["start"], units[0]["end"]), (0, 2))
        self.assertEqual(units[1]["boundary_reason"], "end_of_input")
        self.assertFalse(units[1]["sentence_boundary_heuristic"])

    def test_title_abbreviation_does_not_force_sentence_boundary(self):
        source = [segment("Dr.", 0, 1), segment("Rossi arriva.", 1, 2)]
        self.assertEqual(len(build_units(source, "sentences")), 1)

    def test_pause_and_bounds_mark_forced_sentence_boundaries(self):
        source = [segment("one", 0, 1), segment("two", 4, 5), segment("three", 5, 7)]
        units = build_units(source, "sentences", max_chars=8, gap_seconds=1)
        self.assertEqual(
            [unit["boundary_reason"] for unit in units],
            ["pause", "input_character_bound", "end_of_input"],
        )
        timed = build_units(
            [segment("one", 0, 1), segment("two", 1, 3)], "sentences", max_seconds=2
        )
        self.assertEqual(timed[0]["boundary_reason"], "input_duration_bound")

    def test_oversized_source_is_retained_intact(self):
        text = "A" * 100
        units = build_units(
            [segment(text, 0, 20), segment("B.", 20, 21)], "blocks", max_chars=20, max_seconds=10
        )
        self.assertEqual(units[0]["text"], text)
        self.assertTrue(units[0]["oversize"])
        self.assertEqual([i for unit in units for i in unit["source_indices"]], [0, 1])

    def test_conversation_blocks_join_sentences_and_keep_pause_boundary(self):
        source = [segment("Hello.", 0, 1), segment("Come in!", 1, 2), segment("Later.", 6, 7)]
        units = build_units(source, "blocks")
        self.assertEqual([unit["text"] for unit in units], ["Hello. Come in!", "Later."])
        self.assertEqual(units[0]["source_ids"], ["s000001", "s000002"])

    def test_context_is_separate_from_focus_ids_and_budget_omissions_are_explicit(self):
        source = [segment("Before.", 0, 1), segment("Now.", 1, 2), segment("After.", 2, 3)]
        units = build_units(source, "context", max_chars=14)
        focus = units[1]
        self.assertEqual(focus["text"], "Now.")
        self.assertEqual(focus["source_ids"], ["s000002"])
        self.assertEqual(focus["previous_text"], "Before.")
        self.assertEqual(focus["next_text"], "")
        self.assertEqual(
            focus["context_omissions"], [{"unit_id": "u000003", "reason": "input_character_bound"}]
        )
        self.assertLessEqual(focus["input_characters"], 14)

    def test_context_order_is_stable_and_no_source_cue_is_lost(self):
        source = [segment(f"{index}.", index, index + 1) for index in range(5)]
        units = build_units(source, "context", context_units=2)
        self.assertEqual(units[2]["previous_text"], "0. 1.")
        self.assertEqual(units[2]["next_text"], "3. 4.")
        self.assertEqual([i for unit in units for i in unit["source_indices"]], list(range(5)))

    def test_native_context_capability_and_input_validation(self):
        for backend in ("nllb", "translategemma"):
            with self.assertRaisesRegex(ValueError, "does not support"):
                validate_strategy(backend, "context")
            validate_strategy(backend, "blocks")
        validate_strategy("eurollm", "context")
        for kwargs in (
            {"max_chars": 0},
            {"max_chars": True},
            {"max_seconds": 0},
            {"max_seconds": float("inf")},
            {"gap_seconds": -1},
            {"context_units": -1},
        ):
            with self.assertRaises(ValueError):
                build_units([], **kwargs)
        self.assertEqual(build_units([], "sentences"), [])


class ScreeningTests(unittest.TestCase):
    def codes(self, result):
        return {signal["code"] for signal in result["signals"]}

    def test_episode_repetition_regressions_and_unmodified_output(self):
        output = " ".join(["Wait"] * 255)
        original = output
        result = screen_output("Aspettare, aspettare.", output, target_language="en")
        self.assertEqual(output, original)
        self.assertIn("repeated_word", self.codes(result))
        self.assertIn("length_expansion", self.codes(result))
        self.assertEqual(result["measurements"]["maximum_repeated_word_run"], 255)
        bulgarian = screen_output("mia ospite.", "Не " * 255, target_language="bg")
        self.assertIn("repeated_word", self.codes(bulgarian))

    def test_legitimate_repeated_dialogue_is_not_automatically_degeneration(self):
        result = screen_output("Aspettare, aspettare.", "Wait, wait.")
        self.assertNotIn("repeated_word", self.codes(result))
        repeated = "No " * 8
        self.assertNotIn("repeated_word", self.codes(screen_output(repeated, repeated)))

    def test_repeated_phrase_without_same_word_run(self):
        result = screen_output("Andiamo.", "we should go " * 8)
        self.assertIn("repeated_phrase", self.codes(result))
        self.assertNotIn("repeated_word", self.codes(result))

    def test_expansion_empty_and_missing_output_are_only_signals(self):
        result = screen_output("Antonio", "The Commission shall adopt implementing acts.")
        self.assertIn("length_expansion", self.codes(result))
        self.assertIn("empty_output", self.codes(screen_output("Sire,", "")))
        self.assertIn("output_for_empty_source", self.codes(screen_output("", "Invented.")))
        missing = screen_output(
            "one two three four five six seven eight nine ten eleven twelve", "one"
        )
        self.assertIn("possible_missing_dialogue", self.codes(missing))
        self.assertEqual(result["method"], "heuristic_screening_not_accuracy")
        self.assertIn("Requires independent", result["unavailable_checks"]["semantic_accuracy"])

    def test_limits_require_native_token_observations(self):
        no_counts = screen_output("Aspettare", "Wait " * 255)
        self.assertNotIn("output_token_limit", self.codes(no_counts))
        result = screen_output(
            "hello",
            "translated",
            generation={
                "input_tokens": 500,
                "output_tokens": 12,
                "max_new_tokens": 12,
                "sequence_limit": 512,
            },
        )
        self.assertIn("output_token_limit", self.codes(result))
        self.assertIn("possibly_incomplete_output", self.codes(result))
        nllb = screen_output(
            "hello", "translated", generation={"output_sequence_tokens": 512, "sequence_limit": 512}
        )
        self.assertIn("output_token_limit", self.codes(nllb))
        without_decoder_length = screen_output(
            "hello",
            "translated",
            generation={"input_tokens": 500, "output_tokens": 12, "sequence_limit": 512},
        )
        self.assertNotIn("output_token_limit", self.codes(without_decoder_length))

    def test_structured_mapping_missing_duplicate_extra_and_order(self):
        result = screen_output(
            "one",
            "uno",
            expected_ids=["s1", "s2"],
            actual_ids=["s1", "s1", "s3"],
            generation={"structured_output_valid": False},
        )
        self.assertIn("source_mapping_failure", self.codes(result))
        self.assertIn("invalid_structured_output", self.codes(result))
        self.assertIn(
            "source_mapping_failure", self.codes(screen_output("a", "b", expected_ids=["s1"]))
        )
        reordered = screen_output("a", "b", expected_ids=["s1", "s2"], actual_ids=["s2", "s1"])
        self.assertIn("source_order_changed", self.codes(reordered))
        self.assertNotIn("source_mapping_failure", self.codes(reordered))

    def test_language_script_screening_does_not_claim_latin_language_accuracy(self):
        wrong = screen_output(
            "test", "This is entirely written using Latin letters.", target_language="bg"
        )
        self.assertIn("target_script_mismatch", self.codes(wrong))
        short_name = screen_output("Antonio", "Antonio", target_language="bg")
        self.assertNotIn("target_script_mismatch", self.codes(short_name))
        latin = screen_output(
            "test", "Questa è una lunga frase italiana da controllare.", target_language="en"
        )
        self.assertNotIn("target_script_mismatch", self.codes(latin))
        self.assertTrue(latin["unavailable_checks"]["language_identity"])

    def test_names_require_explicit_permitted_variants_and_negation_is_a_hint(self):
        names = {"Antonio": ["Antonio", "Антонио"]}
        self.assertNotIn(
            "protected_term_missing",
            self.codes(screen_output("Antonio", "Антонио", protected_terms=names)),
        )
        self.assertIn(
            "protected_term_missing",
            self.codes(screen_output("Antonio", "The Commission", protected_terms=names)),
        )
        self.assertNotIn(
            "protected_term_missing", self.codes(screen_output("Antonio", "The Commission"))
        )
        loss = screen_output(
            "Non vengo.", "I am coming.", source_language="it", target_language="en"
        )
        self.assertIn("possible_negation_loss", self.codes(loss))
        preserved = screen_output(
            "Non vengo.", "I'm not coming.", source_language="it", target_language="en"
        )
        self.assertNotIn("possible_negation_loss", self.codes(preserved))


if __name__ == "__main__":
    unittest.main()
