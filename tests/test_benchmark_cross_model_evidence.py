"""No references, model loaders or media are needed to adapt ASR evidence."""

import copy
import json
import unittest
from unittest.mock import patch

from benchmarks.cross_model_evidence import build_hypothesis, comparison_key


def fixture(backend="parakeet", text="Go go, don't stop."):
    condition = {
        "parakeet": "parakeet-control",
        "whisper": "whisper-v1",
        "qwen-asr": "qwen-asr-control",
    }[backend]
    config = {
        "backend": backend,
        "source_offset": 300.0,
        "reconciliation_strategy": "timestamp-iou",
    }
    model = {
        "repository": "local/model",
        "revision": "revision",
        "files": {"model.bin": {"sha256": "a" * 64}},
    }
    media = {"sha256": "b" * 64, "selected_stream_index": 2, "clip_start_seconds": 300.0}
    job = {
        "job_id": "job",
        "sample_id": "development-01",
        "title": "Development",
        "split": "development",
        "condition": condition,
        "configuration": config,
        "model": {"identity": copy.deepcopy(model), "image_id": "planned-image"},
        "inference": {
            "audio_sha256": "c" * 64,
            "origin_sha256": "d" * 64,
            "source_offset_seconds": 300.0,
            "media_identity": {"sha256": "b" * 64, "selected_stream_index": 2},
        },
    }
    manifest = {
        "kind": "run",
        "mode": "experiment-asr",
        "status": "complete",
        "run_id": "run",
        "input": {"sha256": "c" * 64},
        "origin": {"media_identity": copy.deepcopy(media), "manifest_sha256": "d" * 64},
        "configuration": copy.deepcopy(config),
        "models": {backend: model},
        "runtime": {"python": "saved-runtime"},
    }
    binding = {
        "status": "complete",
        "run_id": "run",
        "manifest_sha256": "e" * 64,
        "transcript_sha256": "f" * 64,
        "actual_image_id": None,
        "actual_image_id_reason": "Historical runtime image identity unavailable",
    }
    words = [
        {"word": word, "start": index, "end": index + 0.5}
        for index, word in enumerate(text.split())
    ]
    document = {
        "kind": "transcript",
        "input_provenance": "asr_experimental",
        "text": text,
        "input_identity": {"sha256": "c" * 64},
        "media_identity": copy.deepcopy(media),
        "source_offset_seconds": 300.0,
        "segments": [],
        "native_evidence": {"word_timestamps": None, "overlap_reconciliation": {"method": None}},
        "raw": {},
    }
    if backend == "whisper":
        segments = [{"start": 0.0, "end": 90.34, "text": text}]
        document["segments"] = copy.deepcopy(segments)
        document["raw"] = {"segments": segments}
    else:
        result = {"text": text}
        if backend == "parakeet":
            result["timestamp"] = {
                "word": words,
                "segment": [{"segment": text, "start": 0.0, "end": len(words)}],
            }
            document["native_evidence"]["word_timestamps"] = [
                {"text": word["word"], "start": word["start"], "end": word["end"]} for word in words
            ]
        document["raw"] = {
            "chunks": [
                {"index": 0, "offset_seconds": 0.0, "duration_seconds": 30.0, "result": result}
            ]
        }
    return document, manifest, job, binding


class CrossModelEvidenceTests(unittest.TestCase):
    def test_native_word_timing_and_exact_source_spans(self):
        args = fixture()
        result = build_hypothesis(*args)
        token = result["canonical_tokens"][1]
        self.assertEqual(token["text"], "go")
        self.assertEqual(token["char_span"], [3, 5])
        self.assertEqual(token["timing"]["kind"], "native_word")
        self.assertEqual(token["timing"]["start_seconds"], 1.0)
        source = token["sources"][1]
        self.assertEqual(source["json_pointer"], "/raw/chunks/0/result/timestamp/word/1/word")
        self.assertEqual(source["char_span"], [0, 2])
        self.assertEqual(source["chunk_index"], 0)
        self.assertEqual(result["raw_units"][2]["chunk_text_char_span"], [3, 6])
        self.assertTrue(result["reconstruction"]["canonical_mapping_complete"])

    def test_whisper_adjusted_segments_remain_coarse_and_unclipped(self):
        result = build_hypothesis(*fixture("whisper"))
        for token in result["canonical_tokens"]:
            self.assertEqual(token["timing"]["kind"], "adjusted_segment")
            self.assertEqual(token["timing"]["start_seconds"], 0.0)
            self.assertEqual(token["timing"]["end_seconds"], 90.34)
            self.assertIsNone(token["timing"]["word_timestamps"])
        self.assertIn(
            "reading-duration-adjusted", result["canonical_tokens"][0]["timing"]["uncertainty"][0]
        )

    def test_qwen_ordered_chunk_bounds_never_become_word_times(self):
        args = fixture("qwen-asr")
        args[0]["raw"]["chunks"][0]["offset_seconds"] = 25.0
        result = build_hypothesis(*args)
        for token in result["canonical_tokens"]:
            self.assertEqual(token["timing"]["kind"], "chunk_window")
            self.assertEqual(token["timing"]["start_seconds"], 25.0)
            self.assertEqual(token["timing"]["end_seconds"], 55.0)
            self.assertIsNone(token["timing"]["word_timestamps"])

    def test_repeated_words_are_separate_positioned_records(self):
        result = build_hypothesis(*fixture(text="Go go go."))
        self.assertEqual([t["text"] for t in result["canonical_tokens"]], ["Go", "go", "go"])
        self.assertEqual(
            [t["timing"]["start_seconds"] for t in result["canonical_tokens"]], [0.0, 1.0, 2.0]
        )
        self.assertEqual(len({t["token_id"] for t in result["canonical_tokens"]}), 3)

    def test_contractions_and_punctuation_remain_original(self):
        result = build_hypothesis(*fixture(text="We're here; he'll go. Don't, don't!"))
        self.assertEqual(result["canonical_text"], "We're here; he'll go. Don't, don't!")
        self.assertEqual(
            [t["text"] for t in result["canonical_tokens"]],
            ["We're", "here", "he'll", "go", "Don't", "don't"],
        )
        self.assertNotEqual(comparison_key("we're"), comparison_key("were"))
        self.assertNotEqual(comparison_key("he'll"), comparison_key("hell"))
        self.assertEqual(comparison_key("don’t"), comparison_key("don't"))

    def test_rejected_raw_records_and_ownership_are_preserved(self):
        document, manifest, job, binding = fixture(text="Go go.")
        job["condition"] = "parakeet-silence-midpoint"
        for config in (job["configuration"], manifest["configuration"]):
            config["reconciliation_strategy"] = "midpoint-ownership"
        words = document["raw"]["chunks"][0]["result"]["timestamp"]["word"]
        words.append({"word": "alternative", "start": 29.5, "end": 30.0})
        document["raw"]["chunks"][0]["result"]["text"] += " alternative"
        decisions = [
            {
                "chunk_index": 0,
                "native_record_index": index,
                "selected": index < 2,
                "reason": "saved_decision",
                "record_index": index,
            }
            for index in range(3)
        ]
        document["native_evidence"]["overlap_reconciliation"] = {
            "strategy": "midpoint-ownership",
            "ownership_decisions": decisions,
        }
        result = build_hypothesis(document, manifest, job, binding)
        rejected = [
            u for u in result["raw_units"] if u["kind"] == "native_word" and u["selected"] is False
        ]
        self.assertEqual([u["text"] for u in rejected], ["alternative"])
        self.assertEqual(rejected[0]["ownership_decision"], decisions[-1])
        self.assertEqual(rejected[0]["canonical_token_ids"], [])
        self.assertTrue(result["reconstruction"]["canonical_mapping_complete"])
        self.assertEqual(result["reconstruction"]["rejected_native_word_count"], 1)
        self.assertEqual(
            result["canonical_tokens"][0]["sources"][1]["ownership_decision"], decisions[0]
        )
        self.assertEqual(result["model_family"], "parakeet")

    def test_authoritative_text_is_not_replaced_by_mismatched_segments(self):
        args = fixture("whisper", "Complete explicit text stays.")
        args[0]["raw"]["segments"][0]["text"] = "Different segment text."
        args[0]["segments"][0]["text"] = "Different segment text."
        result = build_hypothesis(*args)
        self.assertEqual(result["canonical_text"], "Complete explicit text stays.")
        self.assertFalse(result["reconstruction"]["canonical_mapping_complete"])
        self.assertEqual(len(result["reconstruction"]["unmapped_canonical_token_ids"]), 4)
        self.assertTrue(
            all(t["timing"]["kind"] == "unavailable" for t in result["canonical_tokens"])
        )
        self.assertEqual(result["original_document"], args[0])

    def test_untimed_hypothesis_has_explicit_gaps_in_mapping(self):
        args = fixture("qwen-asr", "An untimed hypothesis.")
        args[0]["raw"] = {}
        result = build_hypothesis(*args)
        self.assertFalse(result["reconstruction"]["canonical_mapping_complete"])
        self.assertEqual(result["raw_units"], [])
        for token in result["canonical_tokens"]:
            self.assertIsNone(token["timing"]["start_seconds"])
            self.assertIsNone(token["timing"]["end_seconds"])
            self.assertIsNone(token["timing"]["word_timestamps"])

    def test_full_raw_document_is_deep_copied_and_inputs_immutable(self):
        args = fixture()
        args[0]["raw"]["chunks"][0]["result"]["timestamp"]["char"] = [
            {"char": ["arbitrary"], "start_offset": 123}
        ]
        before = json.dumps(args, sort_keys=True)
        result = build_hypothesis(*args)
        self.assertEqual(json.dumps(args, sort_keys=True), before)
        self.assertEqual(result["original_document"], args[0])
        result["original_document"]["raw"]["chunks"][0]["result"]["timestamp"]["char"][0][
            "char"
        ].append("mutated")
        self.assertEqual(json.dumps(args, sort_keys=True), before)

    def test_deterministic_output_and_no_file_access(self):
        args = fixture()
        with patch("builtins.open", side_effect=AssertionError("Adapter must not access files")):
            first = build_hypothesis(*args)
            second = build_hypothesis(*args)
        self.assertEqual(first, second)

    def test_audio_media_stream_offset_and_origin_must_match(self):
        mutations = [
            (0, ["input_identity", "sha256"], "0" * 64),
            (1, ["input", "sha256"], "0" * 64),
            (0, ["media_identity", "sha256"], "0" * 64),
            (0, ["media_identity", "selected_stream_index"], 3),
            (1, ["origin", "media_identity", "selected_stream_index"], 3),
            (0, ["source_offset_seconds"], 0.0),
            (0, ["media_identity", "clip_start_seconds"], 0.0),
            (1, ["origin", "manifest_sha256"], "0" * 64),
            (1, ["configuration", "source_offset"], 0.0),
        ]
        for index, path, value in mutations:
            with self.subTest(index=index, path=path):
                args = fixture()
                parent = args[index]
                for name in path[:-1]:
                    parent = parent[name]
                parent[path[-1]] = value
                with self.assertRaises(ValueError):
                    build_hypothesis(*args)

    def test_binding_configuration_and_checkpoint_must_match(self):
        mutations = [
            (3, ["run_id"], "other-run"),
            (3, ["manifest_sha256"], None),
            (3, ["transcript_sha256"], "not-a-hash"),
            (3, ["status"], "pending"),
            (1, ["configuration", "reconciliation_strategy"], "other"),
            (1, ["models", "parakeet", "files", "model.bin", "sha256"], "0" * 64),
            (1, ["models", "parakeet", "revision"], "other"),
        ]
        for index, path, value in mutations:
            with self.subTest(index=index, path=path):
                args = fixture()
                parent = args[index]
                for name in path[:-1]:
                    parent = parent[name]
                parent[path[-1]] = value
                with self.assertRaises(ValueError):
                    build_hypothesis(*args)

    def test_reference_and_corrected_input_provenances_are_rejected(self):
        for key, value in (
            ("kind", "reference"),
            ("input_provenance", "human_corrected"),
            ("input_provenance", "embedded_reference"),
        ):
            with self.subTest(key=key, value=value):
                args = fixture()
                args[0][key] = value
                with self.assertRaises(ValueError):
                    build_hypothesis(*args)

    def test_holdout_and_unrequested_conditions_are_rejected(self):
        for key, value in (
            ("split", "holdout"),
            ("title", "Black Mirror"),
            ("title", "Rick and Morty"),
            ("condition", "parakeet-fixed-midpoint"),
        ):
            with self.subTest(key=key, value=value):
                args = fixture()
                args[2][key] = value
                with self.assertRaises(ValueError):
                    build_hypothesis(*args)

    def test_runtime_provenance_does_not_promote_planned_image(self):
        result = build_hypothesis(*fixture())
        self.assertIsNone(result["runtime_identity"]["actual_image_id"])
        self.assertEqual(result["runtime_identity"]["planned_image_id"], "planned-image")
        self.assertEqual(result["runtime_identity"]["observed_runtime"]["python"], "saved-runtime")

    def test_historical_default_is_explicit_not_claimed_observed(self):
        args = fixture()
        del args[1]["configuration"]["reconciliation_strategy"]
        result = build_hypothesis(*args)
        self.assertEqual(
            result["configuration_evidence"]["historical_defaults"],
            {"reconciliation_strategy": "timestamp-iou"},
        )
        self.assertNotIn("reconciliation_strategy", result["configuration_evidence"]["observed"])

    def test_different_case_has_uncertain_character_mapping_but_exact_provenance(self):
        args = fixture("qwen-asr", "Hello.")
        args[0]["raw"]["chunks"][0]["result"]["text"] = "HELLO!"
        result = build_hypothesis(*args)
        self.assertTrue(result["reconstruction"]["canonical_mapping_complete"])
        self.assertEqual(result["canonical_tokens"][0]["sources"][1]["status"], "uncertain")
        self.assertEqual(
            result["original_document"]["raw"]["chunks"][0]["result"]["text"], "HELLO!"
        )

    def test_duplicate_ownership_decisions_fail_instead_of_overwriting(self):
        args = fixture()
        decision = {"chunk_index": 0, "native_record_index": 0, "selected": True}
        args[0]["native_evidence"]["overlap_reconciliation"]["ownership_decisions"] = [
            decision,
            copy.deepcopy(decision),
        ]
        with self.assertRaises(ValueError):
            build_hypothesis(*args)


if __name__ == "__main__":
    unittest.main()
