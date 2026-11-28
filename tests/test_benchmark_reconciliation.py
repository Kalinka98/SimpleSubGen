import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.asr_backends import ASRBackend
from benchmarks.reconciliation import reconstruct_transcript


def chunk(index, offset, duration, words):
    return {
        "index": index,
        "offset_seconds": offset,
        "duration_seconds": duration,
        "sha256": f"chunk-{index}",
        "result": {
            "text": " ".join(word[2] for word in words),
            "timestamp": {
                "word": [
                    {"start": start, "end": end, "word": text, "native_extra": [index, position]}
                    for position, (start, end, text) in enumerate(words)
                ]
            },
            "confidence": {"word_confidence": None},
            "decoder_score": -123.5,
        },
    }


def transcript(*chunks):
    return {
        "schema_version": 1,
        "kind": "transcript",
        "input_provenance": "asr_experimental",
        "language": "en",
        "input_identity": {"sha256": "audio-identity"},
        "media_identity": {"sha256": "media-identity"},
        "source_offset_seconds": 123,
        "segments": [{"start": 0, "end": 99, "text": "previous derived text"}],
        "text": "previous derived text",
        "settings": {"precision": "torch.float32"},
        "raw": {"chunks": list(chunks)},
        "native_evidence": {
            "confidence": None,
            "notes": ["Original native evidence"],
            "overlap_reconciliation": {"method": "historical", "source_records": []},
        },
    }


class MidpointOwnershipTests(unittest.TestCase):
    def reconstruct(self, source):
        return reconstruct_transcript(source, "midpoint-ownership")

    def test_shifted_identical_words_select_owned_hypothesis(self):
        source = transcript(
            chunk(0, 0, 30, [(27.6, 28, "chocolate")]),
            chunk(1, 25, 30, [(2.65, 3.05, "chocolate")]),
        )
        result = self.reconstruct(source)
        self.assertEqual(result["text"], "chocolate")
        evidence = result["native_evidence"]["overlap_reconciliation"]
        self.assertEqual(evidence["original_record_count"], 2)
        self.assertEqual(evidence["retained_record_count"], 1)
        self.assertEqual(evidence["rejected_records"][0]["record"]["chunk_index"], 0)

    def test_conflicting_hypothesis_is_diagnostic_not_concatenated(self):
        source = transcript(
            chunk(0, 0, 30, [(26.7, 27.3, "correct")]),
            chunk(1, 25, 30, [(1.7, 2.3, "incorrect")]),
        )
        result = self.reconstruct(source)
        self.assertEqual(result["text"], "correct")
        conflicts = result["native_evidence"]["overlap_reconciliation"]["disagreements"]
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["texts"], ["correct", "incorrect"])
        self.assertEqual(conflicts[0]["selected"], [True, False])
        self.assertEqual(conflicts[0]["resolution"], "ownership_only_no_semantic_judgment")

    def test_actual_intentional_repetition_survives_in_recognition_order(self):
        source = transcript(
            chunk(0, 0, 30, [(26.9, 27.1, "very"), (26.5, 26.8, "very")]),
            chunk(1, 25, 30, [(3, 3.4, "good")]),
        )
        result = self.reconstruct(source)
        self.assertEqual(result["text"], "very very good")
        self.assertEqual([word["start"] for word in result["segments"]], [26.9, 26.5, 28.0])

    def test_crossing_words_use_midpoints_without_truncating_native_intervals(self):
        source = transcript(
            chunk(0, 0, 30, [(26.8, 27.8, "earlier")]),
            chunk(1, 25, 30, [(2, 3.2, "later")]),
        )
        result = self.reconstruct(source)
        self.assertEqual(result["text"], "earlier later")
        self.assertEqual(result["segments"][0], {"start": 26.8, "end": 27.8, "text": "earlier"})
        self.assertEqual(result["segments"][1]["start"], 27)

    def test_exact_boundary_equality_belongs_only_to_later_chunk(self):
        source = transcript(
            chunk(0, 0, 30, [(27, 28, "same")]),
            chunk(1, 25, 30, [(2, 3, "same")]),
        )
        result = self.reconstruct(source)
        decisions = result["native_evidence"]["overlap_reconciliation"]["ownership_decisions"]
        self.assertEqual([decision["selected"] for decision in decisions], [False, True])
        self.assertEqual(result["text"], "same")

    def test_zero_duration_words_first_seam_and_final_points(self):
        source = transcript(
            chunk(0, 0, 30, [(0, 0, "first"), (27.5, 27.5, "left")]),
            chunk(1, 25, 30, [(2.5, 2.5, "right"), (30, 30, "final")]),
        )
        result = self.reconstruct(source)
        self.assertEqual(result["text"], "first right final")
        self.assertEqual(
            [(word["start"], word["end"]) for word in result["segments"]],
            [(0, 0), (27.5, 27.5), (55, 55)],
        )

    def test_fixed_windows_first_and_short_final_chunk(self):
        source = transcript(
            chunk(0, 0, 30, [(0, 0.1, "first")]),
            chunk(1, 25, 30, [(3, 3.1, "second")]),
            chunk(2, 50, 30, [(3, 3.1, "third")]),
            chunk(3, 75, 15, [(14.9, 15, "last")]),
        )
        result = self.reconstruct(source)
        intervals = result["native_evidence"]["overlap_reconciliation"]["ownership_intervals"]
        self.assertEqual(
            [interval["start_seconds"] for interval in intervals], [0, 27.5, 52.5, 77.5]
        )
        self.assertEqual(
            [interval["end_seconds"] for interval in intervals], [27.5, 52.5, 77.5, 90]
        )
        self.assertEqual(
            [interval["end_inclusive"] for interval in intervals], [False, False, False, True]
        )
        self.assertEqual(result["text"], "first second third last")

    def test_variable_length_silence_aware_windows(self):
        source = transcript(
            chunk(0, 0, 29.1871, []),
            chunk(1, 24.1871, 29.4267, []),
            chunk(2, 48.6138, 28.257, []),
            chunk(3, 71.8708, 18.1292, []),
        )
        intervals = self.reconstruct(source)["native_evidence"]["overlap_reconciliation"][
            "ownership_intervals"
        ]
        for actual, expected in zip(intervals, [0, 26.6871, 51.1138, 74.3708]):
            self.assertAlmostEqual(actual["start_seconds"], expected)
        self.assertAlmostEqual(intervals[-1]["end_seconds"], 90)

    def test_single_short_chunk_includes_final_endpoint(self):
        source = transcript(chunk(0, 0, 0.2, [(0.2, 0.2, "point")]))
        self.assertEqual(self.reconstruct(source)["text"], "point")

    def test_gap_is_not_invented_into_ownership_interval(self):
        source = transcript(chunk(0, 0, 10, [(1, 2, "a")]), chunk(1, 12, 3, [(1, 2, "b")]))
        intervals = self.reconstruct(source)["native_evidence"]["overlap_reconciliation"][
            "ownership_intervals"
        ]
        self.assertEqual(intervals[0]["end_seconds"], 10)
        self.assertEqual(intervals[1]["start_seconds"], 12)

    def test_incomplete_timing_and_missing_native_words_rejected(self):
        source = transcript(chunk(0, 0, 30, [(1, 2, "only")]))
        source["raw"]["chunks"][0]["result"]["text"] = "only some words timed"
        with self.assertRaisesRegex(ValueError, "do not cover all"):
            self.reconstruct(source)
        del source["raw"]["chunks"][0]["result"]["timestamp"]
        with self.assertRaisesRegex(TypeError, "Complete native word"):
            self.reconstruct(source)

    def test_invalid_timing_and_text_rejected_without_partial_candidate(self):
        for field, value in [
            ("start", None),
            ("end", float("nan")),
            ("start", True),
            ("start", -1),
            ("end", 0),
            ("word", None),
            ("word", " "),
        ]:
            with self.subTest(field=field, value=value):
                source = transcript(chunk(0, 0, 30, [(1, 2, "word")]))
                source["raw"]["chunks"][0]["result"]["timestamp"]["word"][0][field] = value
                with self.assertRaises((ValueError, TypeError)):
                    self.reconstruct(source)

    def test_raw_evidence_identity_and_historical_diagnostics_preserved(self):
        source = transcript(
            chunk(0, 0, 30, [(28, 29, "reject")]), chunk(1, 25, 30, [(3, 4, "keep")])
        )
        original = copy.deepcopy(source)
        result = self.reconstruct(source)
        self.assertEqual(source, original)
        for key in (
            "raw",
            "input_identity",
            "media_identity",
            "source_offset_seconds",
            "input_provenance",
        ):
            self.assertEqual(result[key], source[key])
        evidence = result["native_evidence"]["overlap_reconciliation"]
        self.assertEqual(
            evidence["prior_overlap_reconciliation"],
            source["native_evidence"]["overlap_reconciliation"],
        )
        self.assertEqual(len(evidence["source_records"]), 2)
        self.assertEqual(evidence["rejected_records"][0]["record"]["text"], "reject")
        result["raw"]["chunks"][0]["result"]["decoder_score"] = 0
        self.assertEqual(source, original)

    def test_replay_is_deterministic_without_file_or_reference_access(self):
        source = transcript(chunk(0, 0, 30, [(1, 2, "native")]))
        with patch("builtins.open", side_effect=AssertionError("No reference or file access")):
            first = self.reconstruct(source)
            second = self.reconstruct(source)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        source["text"] = "a differently corrected canonical transcript"
        source["segments"] = []
        self.assertEqual(self.reconstruct(source)["text"], "native")

    def test_reference_and_corrected_transcript_inputs_rejected(self):
        source = transcript(chunk(0, 0, 30, [(1, 2, "native")]))
        for metadata in ({"kind": "reference"}, {"input_provenance": "manually_corrected"}):
            with (
                self.subTest(metadata=metadata),
                self.assertRaisesRegex(ValueError, "references|media-derived"),
            ):
                self.reconstruct({**source, **metadata})

    def test_timestamp_disagreement_can_still_duplicate_a_seam_word(self):
        source = transcript(
            chunk(0, 0, 30, [(27, 27.2, "same")]), chunk(1, 25, 30, [(2.7, 2.9, "same")])
        )
        result = self.reconstruct(source)
        self.assertEqual(result["text"], "same same")
        self.assertIn(
            "can still omit or duplicate",
            result["native_evidence"]["overlap_reconciliation"]["note"],
        )

    def test_historical_timestamp_iou_remains_available(self):
        source = transcript(
            chunk(0, 0, 30, [(27, 28, "same")]), chunk(1, 25, 30, [(2.1, 3.1, "same")])
        )
        result = reconstruct_transcript(source, "timestamp-iou")
        evidence = result["native_evidence"]["overlap_reconciliation"]
        self.assertEqual(result["text"], "same")
        self.assertEqual(
            evidence["method"], "conservative_within_model_native_timestamp_duplicate_removal"
        )
        self.assertEqual(len(evidence["duplicates"]), 1)

    def test_invalid_chunk_order_and_reconciled_records_only_rejected(self):
        source = transcript(chunk(1, 25, 30, []), chunk(0, 0, 30, []))
        with self.assertRaisesRegex(ValueError, "chronological"):
            self.reconstruct(source)
        source["raw"] = {}
        with self.assertRaisesRegex(ValueError, "Raw per-chunk"):
            self.reconstruct(source)
        with self.assertRaisesRegex(ValueError, "Unknown reconciliation"):
            reconstruct_transcript({}, "other")


class LiveExperimentalIntegrationTests(unittest.TestCase):
    def test_live_midpoint_uses_same_raw_reconstruction_function(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model, audio = root / "model", root / "audio.wav"
            model.mkdir()
            audio.write_bytes(b"controlled audio; extraction is mocked")
            backend = ASRBackend(
                "parakeet",
                model,
                {
                    "scratch_dir": str(root / "scratch"),
                    "overlap_seconds": 5,
                    "reconciliation_strategy": "midpoint-ownership",
                },
            )
            calls = []

            def recognize(*args, **kwargs):
                offset = 27.6 if not calls else 2.65
                calls.append(True)
                return [
                    SimpleNamespace(
                        text="word",
                        timestamp={
                            "word": [{"start": offset, "end": offset + 0.4, "word": "word"}]
                        },
                    )
                ]

            backend.model = SimpleNamespace(transcribe=recognize)

            def chunks(*args):
                yield audio, {"index": 0, "offset_seconds": 0, "duration_seconds": 30}
                yield audio, {"index": 1, "offset_seconds": 25, "duration_seconds": 30}

            with patch("benchmarks.asr_backends.iter_chunks", chunks):
                result = backend.transcribe(audio, "en", 55)
            self.assertEqual(result["text"], "word")
            evidence = result["native_evidence"]["overlap_reconciliation"]
            self.assertEqual(evidence["strategy"], "midpoint-ownership")
            self.assertEqual(evidence["retained_record_count"], 1)
            self.assertEqual(result["raw"]["chunks"][0]["result"]["text"], "word")

    def test_live_rejects_midpoint_for_untimed_backends_before_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            for backend in ("whisper", "qwen-asr"):
                with (
                    self.subTest(backend=backend),
                    self.assertRaisesRegex(ValueError, "native Parakeet"),
                ):
                    ASRBackend(
                        backend, Path(temporary), {"reconciliation_strategy": "midpoint-ownership"}
                    )


if __name__ == "__main__":
    unittest.main()
