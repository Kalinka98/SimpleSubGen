"""Fast contract tests; no model import, GPU execution or reference material."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.forced_alignment import (
    ALIGN_OPTIONS,
    bind_native_words,
    docker_command,
    execute,
    worker,
)


def native(*words):
    return {"segments": [{"words": list(words)}]}


def word(text, start=0, end=1, tokens=None):
    return {"word": text, "start": start, "end": end,
            "probability": 0.75, "tokens": tokens or [5]}


class ExactSourceMappingTests(unittest.TestCase):
    def test_whitespace_mapping_retains_original_global_offsets(self):
        result = bind_native_words("Hello,\nworld!", native(word(" Hello,"), word(" world!", 1, 2)), 90)
        self.assertEqual([w["canonical_char_span"] for w in result["words"]], [[0, 6], [7, 13]])
        self.assertEqual(result["unmatched_source_text"], [])

    def test_repetitions_are_mapped_in_order(self):
        result = bind_native_words("No. No. No.", native(word(" No."), word(" No."), word(" No.")), 90)
        self.assertEqual([w["canonical_char_span"] for w in result["words"]], [[0, 3], [4, 7], [8, 11]])

    def test_native_multiword_record_counts_only_nonwhitespace(self):
        result = bind_native_words("New York city", native(word(" New York"), word(" city")), 90)
        self.assertEqual(result["mapped_source_nonwhitespace_characters"], 11)
        self.assertEqual(result["source_nonwhitespace_characters"], 11)
        self.assertEqual(result["words"][0]["canonical_char_span"], [0, 8])

    def test_contraction_and_punctuation_are_preserved(self):
        record = word(" I'm", 1.2, 1.9, [42, 43])
        result = bind_native_words("I'm tired.", native(record, word(" tired.", 2, 3)), 90)
        self.assertEqual(result["words"][0]["native_record"], record)
        self.assertEqual(result["words"][0]["source_text"], "I'm")
        self.assertEqual(result["words"][0]["tokens"], [42, 43])

    def test_ate_hate_is_not_corrected_or_fuzzy_matched(self):
        result = bind_native_words("I ate fudge.", native(word(" I"), word(" hate"), word(" fudge.")), 90)
        self.assertEqual(result["words"][0]["canonical_char_span"], [0, 1])
        self.assertIsNone(result["words"][1]["canonical_char_span"])
        self.assertEqual([r["text"] for r in result["unmatched_source_text"]], ["ate", "fudge."])

    def test_missing_phrase_is_not_crossed_to_create_correspondence(self):
        result = bind_native_words("We must leave now.", native(word(" We"), word(" now.")), 90)
        self.assertIsNone(result["words"][1]["canonical_char_span"])
        self.assertEqual(len(result["unmatched_source_text"]), 3)

    def test_zero_duration_and_probability_are_native_evidence(self):
        record = word(" No.", 1, 1)
        result = bind_native_words("No.", native(record), 90)
        self.assertIn("zero_duration", result["words"][0]["flags"])
        self.assertEqual(result["words"][0]["probability"], 0.75)
        self.assertEqual(result["words"][0]["end_seconds"], 1)

    def test_suspicious_intervals_not_repaired(self):
        records = [word(" A", -1, 4), word(" B", 3, 2), word(" C", 89, 91)]
        result = bind_native_words("A B C", native(*records), 90)
        self.assertIn("outside_audio_window", result["words"][0]["flags"])
        self.assertIn("negative_duration", result["words"][1]["flags"])
        self.assertIn("overlap_or_nonmonotonic_native_interval", result["words"][1]["flags"])
        self.assertEqual(result["words"][2]["end"], 91)

    def test_invalid_interval_never_fabricated(self):
        result = bind_native_words("A", native(word(" A", None, None)), 90)
        self.assertEqual(result["words"][0]["flags"], ["invalid_native_interval"])
        self.assertIsNone(result["words"][0]["start"])


class InferenceIsolationTests(unittest.TestCase):
    def test_plain_fixed_configuration_has_no_silence_or_regrouping(self):
        self.assertFalse(ALIGN_OPTIONS["suppress_silence"])
        self.assertFalse(ALIGN_OPTIONS["vad"])
        self.assertFalse(ALIGN_OPTIONS["regroup"])
        self.assertFalse(ALIGN_OPTIONS["remove_instant_words"])
        self.assertIsNone(ALIGN_OPTIONS["nonspeech_skip"])

    def test_unknown_or_holdout_scene_rejected_before_io(self):
        with self.assertRaisesRegex(ValueError, "five explicitly authorized"):
            execute("black-mirror-01", Path("/tmp"))

    def test_docker_mounts_exact_files_readonly_and_immutable_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "model").mkdir()
            (root / "model/model.bin").write_bytes(b"model")
            contract = {"container_name": "test", "audio": {"path": "/exact/audio.wav"},
                        "transcript": {"path": "/exact/english.json"}}
            model = {"model_path": str(root / "model"), "image_id": "sha256:" + "1" * 64,
                     "identity": {"files": {"model.bin": {}}}}
            command = docker_command(contract, root, model, root / "torch-cache")
        mounts = [command[index + 1] for index, value in enumerate(command) if value == "--mount"]
        self.assertTrue(all("readonly" in mount for mount in mounts if "dst=/output" not in mount))
        self.assertTrue(any("src=/exact/english.json,dst=/input/transcript.json,readonly" in mount for mount in mounts))
        self.assertFalse(any("references" in mount or "datasets" in mount for mount in mounts))
        self.assertIn("--memory=16g", command)
        self.assertIn("--memory-swap=16g", command)
        self.assertIn("--cpus=4", command)
        self.assertEqual(command[command.index("--network") + 1], "none")
        self.assertIn("sha256:" + "1" * 64, command)

    def test_identity_failure_retains_failed_worker_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contract = root / "contract.json"
            contract.write_text(json.dumps({"sample_id": "groundhog-day-02", "transcript": {"sha256": "expected"}, "audio": {"sha256": "expected"}}))
            with (patch("benchmarks.forced_alignment._hash", return_value="changed"),
                  self.assertRaisesRegex(ValueError, "identity mismatch")):
                worker(contract, root)
            result = json.loads((root / "report.json").read_text())
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["operational_success"])
        self.assertFalse(result["transcription_or_translation"])


if __name__ == "__main__":
    unittest.main()
