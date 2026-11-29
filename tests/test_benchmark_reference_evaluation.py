import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.artifacts import sha256_file, write_json
from benchmarks.evaluation import text_metrics
from benchmarks.output_quality import assess_output
from benchmarks.reference_evaluation import (
    evaluate_candidate,
    subtitle_measures,
    translation_metrics,
)


class ReferenceEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.candidate = self.root / "candidate.json"
        self.reference = self.root / "reference.json"
        self.source = self.root / "source.json"
        self.segment = {"start": 0, "end": 1, "text": "hello"}
        self.write(
            self.candidate,
            kind="transcript",
            language="en",
            segments=[self.segment],
            input_identity={"sha256": "audio"},
            input_provenance="asr_experimental",
        )
        self.write(
            self.reference,
            kind="reference",
            language="en",
            segments=[self.segment],
            input_identity={"audio_sha256": "audio"},
        )

    def tearDown(self):
        self.temp.cleanup()

    def write(self, path, **value):
        write_json(path, {"schema_version": 1, **value})

    def test_unverified_scores_are_approximate_and_verbatim_explicit(self):
        report = evaluate_candidate(self.candidate, self.reference, "asr-only")
        self.assertEqual(report["score_label"], "approximate_subtitle_wer_cer")
        self.assertEqual(report["metrics"]["wer"]["normalized"]["rate"], 0)
        self.write(
            self.reference,
            kind="reference",
            language="en",
            segments=[self.segment],
            quality_tier="verified_verbatim",
        )
        report = evaluate_candidate(self.candidate, self.reference, "asr-only")
        self.assertEqual(report["score_label"], "verbatim_wer_cer")

    def test_identity_mismatch_fails_before_scores(self):
        self.write(
            self.reference,
            kind="reference",
            language="en",
            segments=[self.segment],
            input_identity={"audio_sha256": "other"},
        )
        report = evaluate_candidate(self.candidate, self.reference, "asr-only")
        self.assertIsNone(report["metrics"])
        self.assertIn("identity mismatch", report["issues"][0])

    def test_versioned_evaluation_keeps_legacy_exact_and_inputs_immutable(self):
        reference_text = "[LAUGHING] <i>Hello, hello!</i>"
        hypothesis_text = "<b>Hello, hello!</b>"
        self.write(self.reference, kind="reference", language="en", text=reference_text)
        self.write(
            self.candidate, kind="transcript", language="en", text=hypothesis_text,
            input_provenance="asr_experimental",
        )
        before = {p: p.read_bytes() for p in (self.reference, self.candidate)}
        default = evaluate_candidate(self.candidate, self.reference, "asr-only")
        explicit = evaluate_candidate(
            self.candidate, self.reference, "asr-only", methodology="legacy-v1"
        )
        dialogue = evaluate_candidate(
            self.candidate, self.reference, "asr-only", methodology="dialogue-v1"
        )
        self.assertEqual(default["metrics"], text_metrics(reference_text, hypothesis_text))
        self.assertEqual(default, explicit)
        self.assertEqual(dialogue["metrics"]["wer"]["normalized"]["rate"], 0)
        self.assertEqual(dialogue["reference_quality"], default["reference_quality"])
        self.assertTrue(dialogue["reference_quality"]["approximate"])
        self.assertEqual(dialogue["normalization"]["reference"]["text"], "Hello, hello!")
        self.assertEqual(dialogue["normalization"]["hypothesis"]["text"], "Hello, hello!")
        self.assertTrue(dialogue["normalization"]["hypothesis"]["transformations"])
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_dialogue_scoring_retains_boundary_text_and_explicit_document_text(self):
        segment = {"start": 0, "end": 0.1, "text": "whole boundary crossing phrase"}
        self.write(
            self.reference, kind="reference", language="en", segments=[segment],
            cues=[{**segment, "cue_id": "original-7", "boundary_clipped": True,
                   "source_start": -2, "source_end": 0.1}],
            clip_duration_seconds=1,
        )
        self.write(
            self.candidate, kind="transcript", language="en",
            segments=[segment], text=segment["text"] + " extra speech",
            input_provenance="asr_experimental",
        )
        report = evaluate_candidate(
            self.candidate, self.reference, "asr-only", methodology="dialogue-v1"
        )
        self.assertFalse(report["issues"])
        self.assertEqual(report["metrics"]["wer"]["normalized"]["reference_units"], 4)
        self.assertEqual(report["metrics"]["wer"]["normalized"]["insertions"], 2)
        self.assertIn("extra speech", report["normalization"]["hypothesis"]["text"])
        self.assertTrue(report["normalization"]["reference"]["uncertainties"])

    def test_unknown_methodology_and_translation_dialogue_version_are_explicit_errors(self):
        unknown = evaluate_candidate(
            self.candidate, self.reference, "asr-only", methodology="future-v99"
        )
        self.assertIsNone(unknown["metrics"])
        self.assertIn("Unknown evaluation methodology", unknown["issues"][0])
        unsupported = evaluate_candidate(
            self.candidate, self.reference, "translation-only", methodology="dialogue-v1"
        )
        self.assertIsNone(unsupported["metrics"])
        self.assertIn("ASR-only", unsupported["issues"][0])

    def test_corrected_reference_cannot_be_presented_as_asr_output(self):
        self.write(
            self.candidate,
            kind="transcript",
            language="en",
            segments=[self.segment],
            input_provenance="manually_corrected",
        )
        report = evaluate_candidate(self.candidate, self.reference, "asr-only")
        self.assertIsNone(report["metrics"])
        self.assertIn("never a corrected reference", report["issues"][0])

    def translation(self, provenance="manually_corrected", tier="human_reviewed_subtitle"):
        self.write(
            self.source,
            kind="transcript",
            language="en",
            segments=[self.segment],
            input_provenance=provenance,
            reference_quality_tier=tier,
            input_identity={"sha256": "audio"},
        )
        self.write(
            self.candidate,
            kind="translation",
            language="bg",
            source_transcript_sha256=sha256_file(self.source),
            units=[{"text": "здравей", "start": 0, "end": 1}],
        )
        self.write(self.reference, kind="reference", language="bg", text="здравей")

    def test_translation_requires_verified_english_and_exact_frozen_source(self):
        self.translation()
        with patch(
            "benchmarks.reference_evaluation.translation_metrics", return_value={"bleu": 100}
        ):
            report = evaluate_candidate(
                self.candidate, self.reference, "translation-only", source_path=self.source
            )
        self.assertFalse(report["issues"])
        self.assertIsNone(report["subtitle"]["synchronization"])
        self.assertEqual(report["subtitle"]["cue_count"], 0)
        self.assertIsNone(report["subtitle"]["reference_cue_coverage"])
        self.assertIsNone(report["subtitle"]["readability_counts"])
        self.translation(tier="unverified_embedded")
        self.assertIn(
            "human-reviewed",
            evaluate_candidate(
                self.candidate, self.reference, "translation-only", source_path=self.source
            )["issues"][0],
        )
        self.translation(provenance="asr_experimental")
        self.assertTrue(
            evaluate_candidate(
                self.candidate, self.reference, "translation-only", source_path=self.source
            )["issues"]
        )

    def test_end_to_end_rejects_reference_source_and_accepts_asr_source(self):
        self.translation()
        report = evaluate_candidate(
            self.candidate, self.reference, "end-to-end", source_path=self.source
        )
        self.assertIn("never a corrected reference", report["issues"][0])
        self.translation(provenance="asr_experimental")
        with patch("benchmarks.reference_evaluation.translation_metrics", return_value={}):
            report = evaluate_candidate(
                self.candidate, self.reference, "end-to-end", source_path=self.source
            )
        self.assertFalse(report["issues"])

    def test_unaligned_unintelligible_intervals_remain_unscored(self):
        self.write(self.candidate, kind="transcript", language="en", text="hello", segments=[])
        self.write(
            self.reference,
            kind="reference",
            language="en",
            text="hello",
            unintelligible_intervals=[[0, 1]],
        )
        report = evaluate_candidate(self.candidate, self.reference, "asr-only")
        self.assertIsNone(report["metrics"])
        self.assertTrue(report["issues"])

    def test_duplicate_cues_do_not_double_count_reference_coverage(self):
        result = subtitle_measures({"segments": [self.segment]}, [self.segment, self.segment])
        self.assertEqual(result["reference_cue_coverage"]["covered_speech_fraction"], 1)
        self.assertEqual(result["readability_counts"]["overlap"], 1)

    def test_optional_metrics_missing_explicit_and_native_identity_when_installed(self):
        result = translation_metrics("hello world", "hello world")
        if result["reason"]:
            self.assertIsNone(result["bleu"])
            self.assertIn("unavailable", result["reason"])
        else:
            self.assertAlmostEqual(result["chrf_plus_plus"], 100)
            self.assertAlmostEqual(result["bleu"], 100)
            self.assertIn("nw:2", result["signature"]["chrf_plus_plus"])

    def test_empty_limit_repetition_and_verification_distinct_from_execution(self):
        empty = assess_output(
            {
                "units": [
                    {
                        "source_text": "hello",
                        "text": "",
                        "generation": {"output_tokens": 512, "max_new_tokens": 512},
                    }
                ]
            },
            task="translate",
        )
        self.assertTrue(empty["structurally_valid"])
        self.assertFalse(empty["functionally_usable"])
        repeated = assess_output({"text": "piace " * 50, "mode": "recognize-av"}, task="av")
        self.assertFalse(repeated["functionally_usable"])
        generic = assess_output(
            {"text": "Please provide more context", "mode": "verify-av"}, task="av"
        )
        self.assertFalse(generic["functionally_usable"])
        valid = assess_output(
            {"units": [{"source_text": "hello", "text": "здравей"}]}, task="translate"
        )
        self.assertIsNone(valid["functionally_usable"])
        self.assertIsNone(valid["semantic_accuracy"])
