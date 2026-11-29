"""CPU-only screening regressions; candidate fixtures are never reference text."""

import copy
import json
import unittest
from unittest.mock import patch

from benchmarks.translation_quality import SCREENING_VERSION, screen_translation


# These literals preserve model mistakes, not desired Bulgarian translations.
# Exact run/artifact identities make the saved-failure provenance inspectable.
_SAVED_FAILURES = {
    "no": {
        "run_id": "20261129T182607-bf2046863150",
        "job_id": "groundhog-day-02--eurollm-sentences",
        "translation_sha256": "0c4009151ec391713d851fd61dbb93761a51d84feebf51c16495241c28a4f38b",
        "unit_ids": ["u000032", "u000034"],
        "source": "No.\n",
        "output": "Превеждане на следния английски диалог на български. Връща се само превода. Запазват се имена, титли, смисъл, отрицание и повторения.",
    },
    "fragment": {
        "run_id": "20261129T184308-814867f90a76",
        "job_id": "the-hateful-eight-03--eurollm-sentences",
        "translation_sha256": "c5ec858adf981cba68cc5f6cf6c2ce5222504b3c5b94eddae163814be4db1f61",
        "unit_ids": ["u000013"],
        "source": "The... ",
        "output": "Превеждането на следния английски диалог на български език. Запазете само превода. Запазете имена, заглавия, смисъл, отрицание и повторения.\n„Аз съм на 25 години и съм от София. Какво е името ви?“\n„Аз съм на 25 години и съм от София. Какво е името ви?“",
    },
    "context": {
        "run_id": "20261129T185257-1a8c3cdfef87",
        "job_id": "world-war-z-03--eurollm-context",
        "translation_sha256": "d0167d6aead0b1d7e79f18c49b3e615037bb3df3847652c313df34c665c4be34",
        "unit_ids": ["u000022", "u000023"],
        "sources": ["One of the many things a virus or\nbacteria needs to thrive is a live host. ", "A functioning circulatory system. "],
        "outputs": ["Една от многото неща, от които вирус или\nбактерия се нуждае, за да процъфтява, е жив гостоприемник.", "Един от многото неща, от които вирус или бактерия се нуждае, за да процъфтява, е жив гостоприемник."],
    },
}


def artifact(pairs, identifiers=None):
    identifiers = identifiers or [f"u{index + 1}" for index in range(len(pairs))]
    rows = []
    cursor = 0
    for index, ((source, output), identifier) in enumerate(zip(pairs, identifiers, strict=True)):
        rows.append({
            "unit_id": identifier, "source_ids": [f"r{index + 1}"],
            "start": index * 3.0, "end": index * 3.0 + 2.0,
            "source_text": source, "text": output, "raw_output": output,
            "source_ownership": {"owned_char_span": [cursor, cursor + len(source)],
                                 "timing": {"word_timestamps": None}},
            "generation": {"ended_with_eos": True, "output_token_limit_reached": False},
        })
        cursor += len(source)
    return {"kind": "translation", "schema_version": 1, "source_language": "en", "language": "bg", "units": rows}


def frozen(document, context=False):
    units = []
    for index, row in enumerate(document["units"]):
        unit = {key: copy.deepcopy(row[key]) for key in ("unit_id", "source_ids", "start", "end")}
        unit.update(text=row["source_text"], owned_char_span=row["source_ownership"]["owned_char_span"])
        if context:
            previous = document["units"][max(0, index - 1):index]
            following = document["units"][index + 1:index + 2]
            unit.update(
                previous_text="".join(other["source_text"] for other in previous),
                next_text="".join(other["source_text"] for other in following),
                context_unit_ids={"previous": [other["unit_id"] for other in previous], "next": [other["unit_id"] for other in following]},
            )
        units.append(unit)
    return {"units": units}


def codes(report, index=0):
    return {signal["code"] for signal in report["units"][index]["signals"]}


class TranslationQualityTests(unittest.TestCase):
    def test_saved_no_instruction_echo_and_expansion(self):
        case = _SAVED_FAILURES["no"]
        document = artifact([(case["source"], case["output"])] * 2, case["unit_ids"])
        report = screen_translation(document, frozen(document))
        for index in (0, 1):
            self.assertIn("possible_prompt_instruction_echo", codes(report, index))
            self.assertIn("extreme_short_input_expansion", codes(report, index))
            self.assertNotIn("suspicious_cross_unit_duplicate", codes(report, index))
            self.assertEqual(report["units"][index]["raw_output"], case["output"])

    def test_saved_fragment_instruction_echo_preserves_invented_text(self):
        case = _SAVED_FAILURES["fragment"]
        report = screen_translation(artifact([(case["source"], case["output"])], case["unit_ids"]))
        self.assertIn("possible_prompt_instruction_echo", codes(report))
        self.assertIn("extreme_short_input_expansion", codes(report))
        self.assertEqual(report["units"][0]["text"], case["output"])

    def test_saved_wrong_neighbor_detected_without_translation_lexicon(self):
        case = _SAVED_FAILURES["context"]
        document = artifact(list(zip(case["sources"], case["outputs"], strict=True)), case["unit_ids"])
        report = screen_translation(document, frozen(document, context=True))
        self.assertIn("suspicious_cross_unit_duplicate", codes(report, 1))
        self.assertIn("potential_context_contamination", codes(report, 1))
        relation = next(signal for signal in report["cross_unit_signals"] if signal["code"] == "potential_context_contamination")
        self.assertEqual(relation["evidence"]["source_texts"], case["sources"])
        self.assertEqual(relation["evidence"]["output_texts"], case["outputs"])
        self.assertIn("cannot determine", relation["uncertainty"])

    def test_no_context_claim_without_explicit_context_evidence(self):
        case = _SAVED_FAILURES["context"]
        document = artifact(list(zip(case["sources"], case["outputs"], strict=True)))
        report = screen_translation(document)
        self.assertIn("suspicious_cross_unit_duplicate", codes(report))
        self.assertNotIn("potential_context_contamination", codes(report))

    def test_generic_english_instructions(self):
        output = "Translate the following dialogue. Return only the translation. Preserve meaning."
        report = screen_translation(artifact([("Perhaps.", output)]))
        self.assertIn("possible_prompt_instruction_echo", codes(report))
        self.assertIn("possible_unexpected_source_language_text", codes(report))

    def test_commentary_does_not_rewrite_output(self):
        output = "Ето превода: Добро утро."
        report = screen_translation(artifact([("Good morning.", output)]))
        self.assertIn("possible_surrounding_commentary", codes(report))
        self.assertEqual(report["units"][0]["text"], output)

    def test_raw_commentary_screened_even_if_parsed_translation_is_clean(self):
        document = artifact([("Good morning.", "Добро утро.")])
        document["units"][0]["raw_output"] = "Here is the translation: Добро утро."
        report = screen_translation(document)
        signal = next(s for s in report["units"][0]["signals"] if s["code"] == "possible_surrounding_commentary")
        self.assertEqual(signal["evidence"]["candidate_field"], "raw_output")
        self.assertEqual(report["units"][0]["raw_output"], document["units"][0]["raw_output"])
        self.assertEqual(report["units"][0]["text"], "Добро утро.")

    def test_legitimate_repetitions_are_preserved_and_not_duplicate_diagnosis(self):
        document = artifact([("Again, again!", "Отново, отново!"), ("Again, again!", "Отново, отново!")])
        report = screen_translation(document)
        self.assertFalse(report["cross_unit_signals"])
        self.assertEqual(report["units"][0]["source_text"], "Again, again!")
        self.assertEqual(report["units"][0]["text"], "Отново, отново!")

    def test_short_faithful_output_does_not_trigger_expansion(self):
        report = screen_translation(artifact([("No.", "Не."), ("The...", "Този...")]))
        self.assertNotIn("extreme_short_input_expansion", codes(report))
        self.assertNotIn("extreme_short_input_expansion", codes(report, 1))

    def test_source_language_detection_is_script_evidence_not_accuracy(self):
        report = screen_translation(artifact([("Meet me in the old house.", "Meet me in the old house.")]))
        self.assertIn("possible_unexpected_source_language_text", codes(report))
        self.assertIn("source_phrase_retained", codes(report))
        self.assertIn("names", next(s for s in report["units"][0]["signals"] if s["code"] == "possible_unexpected_source_language_text")["uncertainty"])

    def test_named_entity_alone_is_not_source_language_detection(self):
        report = screen_translation(artifact([("Ask Charlotte.", "Попитай Charlotte.")]))
        self.assertNotIn("possible_unexpected_source_language_text", codes(report))

    def test_recurring_term_variation_uses_no_expected_target_forms(self):
        document = artifact([("Your glimmer sleeps.", "Твоят glimmer спи."), ("Your glimmer works.", "Другият ти работи.")])
        report = screen_translation(document)
        self.assertIn("potential_terminology_inconsistency", codes(report))
        term = next(item for item in report["recurring_term_evidence"] if item["source_term"] == "glimmer")
        self.assertEqual(term["variation_evidence"], ["source_spelling_retained_in_some_outputs_only"])
        self.assertNotIn("expected", json.dumps(term))

    def test_recurrence_without_target_alignment_does_not_declare_error(self):
        report = screen_translation(artifact([("The glimmer sleeps.", "Първият спи."), ("The glimmer works.", "Другият работи.")]))
        evidence = next(item for item in report["recurring_term_evidence"] if item["source_term"] == "glimmer")
        self.assertEqual(evidence["variation_evidence"], [])
        self.assertNotIn("potential_terminology_inconsistency", codes(report))

    def test_different_outputs_for_identical_source_are_review_not_winner(self):
        report = screen_translation(artifact([("The glimmer sleeps.", "Първият спи."), ("The glimmer sleeps.", "Другият дреме.")]))
        self.assertIn("potential_terminology_inconsistency", codes(report))
        self.assertFalse(report["policy"]["winner_selection"])

    def test_deterministic_and_input_immutable(self):
        document = artifact([("No.", _SAVED_FAILURES["no"]["output"])])
        source_units = frozen(document)
        before = copy.deepcopy((document, source_units))
        first = screen_translation(document, source_units)
        second = screen_translation(document, source_units)
        self.assertEqual(first, second)
        self.assertEqual((document, source_units), before)
        self.assertEqual(first["screening_version"], SCREENING_VERSION)
        self.assertEqual(first["units"][0]["generation"], document["units"][0]["generation"])
        self.assertIsNone(first["units"][0]["source_ownership"]["timing"]["word_timestamps"])

    def test_reference_isolation_and_no_file_access(self):
        document = artifact([("Keep listening.", "Продължавай да слушаш.")])
        with patch("builtins.open", side_effect=AssertionError("No file inputs authorized")):
            report = screen_translation(document, frozen(document))
        self.assertFalse(report["policy"]["references_used"])
        self.assertFalse(report["policy"]["outputs_modified"])
        self.assertFalse(report["policy"]["automatic_repair"])

    def test_exact_source_unit_matching(self):
        document = artifact([("No.", "Не."), ("Fine.", "Добре.")])
        mutations = [
            lambda f: f["units"].reverse(),
            lambda f: f["units"][0].update(text="Yes."),
            lambda f: f["units"][0].update(source_ids=["foreign"]),
            lambda f: f["units"][0].update(owned_char_span=[0, 999]),
            lambda f: f["units"][0].update(start=7),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                source_units = frozen(document)
                mutate(source_units)
                with self.assertRaises(ValueError):
                    screen_translation(document, source_units)

    def test_context_identity_and_text_must_match(self):
        document = artifact([("No.", "Не."), ("Fine.", "Добре.")])
        source_units = frozen(document, context=True)
        source_units["units"][1]["previous_text"] = "Unrelated source."
        with self.assertRaisesRegex(ValueError, "context text mismatch"):
            screen_translation(document, source_units)
        source_units = frozen(document, context=True)
        source_units["units"][1]["context_unit_ids"]["previous"] = ["foreign"]
        with self.assertRaises(ValueError):
            screen_translation(document, source_units)
        source_units = frozen(document)
        source_units["units"][0]["previous_text"] = "Unidentified neighboring source."
        with self.assertRaisesRegex(ValueError, "context text mismatch"):
            screen_translation(document, source_units)

    def test_invalid_schema_rejected(self):
        cases = [{}, {"kind": "translation", "units": []}, artifact([("No.", "Не.")])]
        cases[1]["units"] = "bad"
        cases[2]["units"].append(copy.deepcopy(cases[2]["units"][0]))
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                screen_translation(case)

    def test_eos_and_no_cap_are_not_semantic_success(self):
        report = screen_translation(artifact([("No.", _SAVED_FAILURES["no"]["output"])]))
        self.assertTrue(report["units"][0]["generation"]["ended_with_eos"])
        self.assertTrue(report["units"][0]["requires_review"])
        self.assertIn("do not imply semantic correctness", report["limitations"][0])


if __name__ == "__main__":
    unittest.main()
