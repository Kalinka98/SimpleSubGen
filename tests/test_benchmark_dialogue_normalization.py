"""Auditable, conservative text rules; no models or media are loaded."""

import copy
import unittest

from benchmarks.dialogue_normalization import METHODOLOGY, normalize_dialogue
from benchmarks.evaluation import normalize, text_metrics


class DialogueNormalizationTests(unittest.TestCase):
    def test_markup_entities_and_line_wrapping_preserve_dialogue_and_raw_spans(self):
        original = "<i>I can't &amp; won't</i><br/><font color=\"red\">stop, stop!</font>"
        result = normalize_dialogue(original)
        assert result["text"] == "I can't & won't stop, stop!"
        assert result["methodology"] == METHODOLOGY == "dialogue-v1"
        assert result["ruleset_version"] == 1
        assert result["summary"]["scoring_text_source"] == "document_text"
        for item in result["transformations"]:
            start, end = item["raw_span"]
            assert original[start:end] == item["raw_text"]
        entity = next(
            item for item in result["transformations"] if item["rule"] == "formatting.html_entity"
        )
        assert entity["raw_text"] == "&amp;"
        assert entity["replacement"] == "&"

    def test_explicit_speakers_separated_with_cue_identity_and_timestamps(self):
        segments = [
            {"start": 1, "end": 2, "text": "[Mr. Milchick]\n<i>Have a seat.</i>"},
            {"start": 3, "end": 4, "text": "-GERRY: You okay?\n-KARIN: Yes, yes."},
        ]
        cues = [
            {**segments[0], "cue_id": "c17", "source_start_seconds": 31},
            {**segments[1], "cue_id": "c18"},
        ]
        before = copy.deepcopy((segments, cues))
        result = normalize_dialogue(
            " ".join(unit["text"] for unit in segments), segments=segments, cues=cues
        )
        assert result["text"] == "Have a seat. - You okay? - Yes, yes."
        assert (segments, cues) == before
        speakers = [item for item in result["transformations"] if "speaker" in item["rule"]]
        assert [item["raw_text"] for item in speakers] == ["[Mr. Milchick]", "KARIN:", "GERRY:"]
        assert speakers[0]["cue_id"] == "c17"
        assert speakers[0]["start"] == 1
        assert speakers[0]["end"] == 2
        assert speakers[0]["source_start_seconds"] == 31
        assert result["segments"][0]["start"] == 1

    def test_recognized_sdh_descriptions_are_separated_without_acoustic_claim(self):
        for description in [
            "(CLAMORING)",
            "(ALL GRUNTING)",
            "(HIGH-PITCHED WHINING)",
            "(MUFFLED GASPING)",
            "(PEOPLE SCREAMING)",
            "(SIRENS WAILING)",
            "[laughing]",
        ]:
            with self.subTest(description=description):
                result = normalize_dialogue(f"Hello. {description} Come here!")
                assert result["text"] == "Hello. Come here!"
                removed = next(
                    item
                    for item in result["transformations"]
                    if item["rule"] == "annotation.sdh_description"
                )
                assert removed["raw_text"] == description
                assert "no acoustic speech or silence is inferred" in removed["uncertainty"]
                assert result["uncertainties"][0]["rule"] == "annotation.acoustic_uncertainty"

    def test_ambiguous_annotations_and_prefixes_are_retained_and_flagged(self):
        for text in [
            "(MAYBE)",
            "[YES]",
            "(quietly)",
            "[John]",
            "[JOHN]",
            "(Run!)",
            "WARNING: fire",
        ]:
            with self.subTest(text=text):
                result = normalize_dialogue(text)
                assert result["text"] == text
                assert result["uncertainties"]
                assert not any(
                    item["rule"].startswith("annotation.") for item in result["transformations"]
                )

    def test_unknown_markup_is_not_silently_removed_or_interpreted(self):
        text = "<ruby>Hello<rt>hullo</rt></ruby> <script>spoken?</script>"
        result = normalize_dialogue(text)
        assert result["text"] == text
        assert len(result["uncertainties"]) == 6
        assert all(item["rule"] == "ambiguous.html_tag" for item in result["uncertainties"])

    def test_unknown_or_invalid_entities_do_not_trigger_partial_decoding(self):
        text = "I&#39;m &notanentity; &#0; &#xD800; &#99999999;"
        result = normalize_dialogue(text)
        assert result["text"] == "I'm &notanentity; &#0; &#xD800; &#99999999;"
        assert len(result["uncertainties"]) == 4
        assert all(item["rule"] == "ambiguous.html_entity" for item in result["uncertainties"])

    def test_arbitrary_uppercase_colon_prefixes_remain_spoken_text(self):
        for text in ("I SAID: go now.", "NEXT: turn left.", "THIS IS: real.", "JOHN: hello."):
            with self.subTest(text=text):
                result = normalize_dialogue(text)
                assert result["text"] == text
                assert any(
                    item["rule"] == "ambiguous.speaker_label" for item in result["uncertainties"]
                )
                assert not any("speaker" in item["rule"] for item in result["transformations"])

    def test_registered_name_and_role_labels_have_explicit_bounded_policy(self):
        for label in ("GERRY", "KARIN", "HELLY", "OFFICER"):
            with self.subTest(label=label):
                result = normalize_dialogue(f"{label}: Hello.")
                assert result["text"] == "Hello."
                assert label in result["policy"]["registered_speaker_labels"]
                assert any(
                    item["rule"] == "annotation.speaker_colon" for item in result["transformations"]
                )

    def test_malformed_nested_and_oversize_annotations_are_retained_completely(self):
        examples = (
            "[unclosed [LAUGHING] dialogue",
            "(the sign reads (SILENCE)",
            "[the sign reads (SILENCE)]",
            "[LAUGHING) more text]",
            "[" + " " * 241 + "LAUGHING]",
            "[unclosed <i>[LAUGHING]</i> &amp; dialogue",
        )
        for text in examples:
            with self.subTest(text=text):
                result = normalize_dialogue(text)
                assert result["text"] == text
                structural = [
                    item
                    for item in result["uncertainties"]
                    if item["rule"] == "ambiguous.annotation_structure"
                ]
                assert len(structural) == 1
                assert structural[0]["raw_text"] == text
                assert structural[0]["raw_span"] == [0, len(text)]
                assert not result["transformations"]

    def test_encoded_markup_is_decoded_once_retained_and_flagged(self):
        original = "&lt;i&gt;Hello&lt;/i&gt;"
        result = normalize_dialogue(original)
        assert result["text"] == "<i>Hello</i>"
        uncertainties = [
            item for item in result["uncertainties"] if item["rule"] == "ambiguous.decoded_markup"
        ]
        assert len(uncertainties) == 2
        assert [item["raw_text"] for item in uncertainties] == ["&lt;i&gt;", "&lt;/i&gt;"]
        assert not any(item["rule"] == "formatting.html_tag" for item in result["transformations"])
        result = normalize_dialogue('&lt;span title="[LAUGHING]"&gt;Hello&lt;/span&gt;')
        assert result["text"] == '<span title="[LAUGHING]">Hello</span>'
        assert not any(
            item["rule"] == "annotation.sdh_description" for item in result["transformations"]
        )

    def test_singing_descriptions_and_markers_do_not_delete_lyrics_or_infer_silence(self):
        text = "[DELBERT McCLINTON'S\n\"WEATHERMAN\" PLAYING]\n♪ I'm, I'm your weatherman! ♪"
        result = normalize_dialogue(text)
        assert result["text"] == "I'm, I'm your weatherman!"
        assert any(
            item["rule"] == "annotation.singing_coverage_unknown"
            for item in result["uncertainties"]
        )
        assert result["summary"]["transformations_by_rule"]["annotation.music_marker"] == 2

    def test_contractions_repetitions_and_punctuation_preserved_before_lexical_scoring(self):
        text = "I can't, can't—won't! Come on, honey. Come on."
        result = normalize_dialogue(text)
        assert result["text"] == text
        assert not result["transformations"]
        assert normalize(result["text"]) == normalize(text)
        assert text_metrics(text, result["text"])["wer"]["normalized"]["rate"] == 0

    def test_boundary_crossing_cue_is_audited_but_never_trimmed(self):
        segment = {"start": 89.932, "end": 90, "text": "<i>I am aware that this alteration</i>"}
        cue = {
            **segment,
            "cue_id": "c359",
            "source_end_seconds": 1893.185,
            "boundary_clipped": True,
        }
        result = normalize_dialogue(
            segment["text"], segments=[segment], cues=[cue], clip_duration_seconds=90
        )
        assert result["text"] == "I am aware that this alteration"
        boundary = next(
            item
            for item in result["uncertainties"]
            if item["rule"] == "timing.boundary_crossing_cue"
        )
        assert boundary["cue_id"] == "c359"
        assert boundary["raw_text"] == segment["text"]
        assert result["segments"][0]["end"] == 90
        assert result["segments"][0]["text"] == "I am aware that this alteration"

    def test_out_of_clip_timing_is_flagged_without_changing_timing_or_text(self):
        segment = {"start": -1, "end": 92, "text": "All words remain."}
        result = normalize_dialogue(segment["text"], segments=[segment], clip_duration_seconds=90)
        assert result["segments"] == [segment]
        assert result["summary"]["uncertainties_by_rule"]["timing.boundary_crossing_cue"] == 1

    def test_explicit_document_text_wins_over_incomplete_segments(self):
        result = normalize_dialogue(
            "Hello. Legitimate extra singing!", segments=[{"start": 0, "end": 1, "text": "Hello."}]
        )
        assert result["text"] == "Hello. Legitimate extra singing!"
        assert result["summary"]["scoring_text_source"] == "document_text"
        assert (
            result["summary"]["uncertainties_by_rule"]["input.document_segment_text_mismatch"] == 1
        )

    def test_empty_annotations_can_produce_empty_scoring_text_without_fabricated_units(self):
        segment = {"start": 0, "end": 1, "text": "(CLAMORING)"}
        result = normalize_dialogue(segment["text"], segments=[segment])
        assert result["text"] == ""
        assert result["segments"] == [{"start": 0, "end": 1, "text": ""}]
        assert normalize_dialogue("")["text"] == ""

    def test_annotation_removal_does_not_merge_adjacent_spoken_words(self):
        result = normalize_dialogue("Go(SCREAMING)now! Come\u266ahere.")
        assert result["text"] == "Go now! Come here."

    def test_quality_and_provenance_are_not_changed_or_promoted(self):
        segment = {
            "start": 0,
            "end": 1,
            "text": "<i>Hi!</i>",
            "quality_tier": "unverified_embedded",
        }
        result = normalize_dialogue(segment["text"], segments=[segment])
        assert result["segments"][0]["quality_tier"] == "unverified_embedded"
        assert segment["text"] == "<i>Hi!</i>"

    def test_invalid_inputs_are_not_silently_coerced(self):
        with self.assertRaisesRegex(TypeError, "requires text"):
            normalize_dialogue(None)
        with self.assertRaisesRegex(TypeError, "string text"):
            normalize_dialogue("Hi", segments=[{"start": 0, "end": 1, "text": None}])
