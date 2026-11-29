"""Equivalence checks for conflict indexing; the historical oracle stays here."""

import copy
import random
import unittest
from unittest.mock import patch

from benchmarks.reconciliation import (
    _conflict_pairs,
    _conflicts,
    _normalized,
    reconstruct_transcript,
)


def historical_conflicts(records, decisions, chunks):
    """The original all-preceding-record implementation, without optimization."""
    windows = {
        chunk["index"]: (
            chunk["offset_seconds"],
            chunk["offset_seconds"] + chunk["duration_seconds"],
        )
        for chunk in chunks
    }
    conflicts = []
    for index, record in enumerate(records):
        for other_index in range(index):
            other = records[other_index]
            if record["chunk_index"] == other["chunk_index"]:
                continue
            a, b = windows[record["chunk_index"]], windows[other["chunk_index"]]
            if min(a[1], b[1]) <= max(a[0], b[0]):
                continue
            start = max(record["start"], other["start"], a[0], b[0])
            end = min(record["end"], other["end"], a[1], b[1])
            point = record["start"] == record["end"] or other["start"] == other["end"]
            if end < start or (end == start and not point):
                continue
            if _normalized(record["text"]) == _normalized(other["text"]):
                continue
            conflicts.append(
                {
                    "record_indices": [other_index, index],
                    "texts": [other["text"], record["text"]],
                    "selected": [decisions[other_index]["selected"], decisions[index]["selected"]],
                    "resolution": "ownership_only_no_semantic_judgment",
                }
            )
    return conflicts


def window(index, start, duration):
    return {"index": index, "offset_seconds": start, "duration_seconds": duration}


def record(chunk_index, start, end, text):
    return {"chunk_index": chunk_index, "start": start, "end": end, "text": text}


class ConflictIndexTests(unittest.TestCase):
    def assert_equivalent(self, records, chunks):
        decisions = [{"selected": index % 3 != 1} for index in range(len(records))]
        before = copy.deepcopy((records, decisions, chunks))
        expected = historical_conflicts(records, decisions, chunks)
        actual = _conflicts(records, decisions, chunks)
        self.assertEqual(actual, expected)
        self.assertEqual((records, decisions, chunks), before)
        self.assertEqual(actual, _conflicts(records, decisions, chunks))
        return actual

    def test_positive_native_intervals_that_only_touch_are_not_conflicts(self):
        self.assertEqual(
            self.assert_equivalent(
                [record(0, 4, 5, "one"), record(1, 5, 6, "two")],
                [window(0, 0, 10), window(1, 4, 10)],
            ),
            [],
        )

    def test_zero_duration_native_records_can_conflict_at_shared_window_edges(self):
        records = [record(0, 4, 4, "one"), record(1, 3, 4, "two")]
        self.assertEqual(len(self.assert_equivalent(records, [window(0, 0, 10), window(1, 4, 10)])), 1)
        records = [record(0, 10, 10, "one"), record(1, 10, 11, "two")]
        self.assertEqual(len(self.assert_equivalent(records, [window(0, 0, 10), window(1, 4, 10)])), 1)

    def test_chunk_windows_that_only_touch_never_conflict(self):
        self.assertEqual(
            self.assert_equivalent(
                [record(0, 10, 10, "one"), record(1, 10, 10, "two")],
                [window(0, 0, 10), window(1, 10, 10)],
            ),
            [],
        )

    def test_outside_native_timestamps_are_clipped_to_common_chunk_window(self):
        records = [record(0, 12, 20, "outside"), record(1, 13, 14, "other")]
        self.assertEqual(self.assert_equivalent(records, [window(0, 0, 10), window(1, 5, 10)]), [])
        records = [record(0, 0, 20, "broad"), record(1, 7, 8, "inside")]
        self.assertEqual(len(self.assert_equivalent(records, [window(0, 0, 10), window(1, 5, 10)])), 1)

    def test_repeated_identical_text_has_no_conflict_and_normalization_is_unchanged(self):
        records = [
            record(0, 5, 7, "Caf\u00e9!"),
            record(1, 5, 7, "CAFE\u0301"),
            record(2, 5, 7, "other"),
            record(0, 5, 7, "other"),
        ]
        result = self.assert_equivalent(records, [window(index, index, 10) for index in range(3)])
        self.assertEqual([item["record_indices"] for item in result], [[0, 2], [1, 2], [1, 3]])

    def test_later_input_then_earlier_input_order_survives_temporal_sorting(self):
        records = [record(2, 7, 9, "a"), record(0, 6, 9, "b"), record(1, 5, 8, "c")]
        result = self.assert_equivalent(records, [window(2, 2, 10), window(0, 0, 10), window(1, 1, 10)])
        self.assertEqual([item["record_indices"] for item in result], [[0, 1], [0, 2], [1, 2]])

    def test_no_conflicts_with_empty_evidence_or_one_chunk(self):
        self.assertEqual(self.assert_equivalent([], []), [])
        self.assertEqual(self.assert_equivalent([record(0, 0, 100, "x"), record(0, 1, 2, "y")], [window(0, 0, 10)]), [])

    def test_candidate_scan_excludes_distant_chunks_and_intervals(self):
        chunks = [window(index, index * 25, 30) for index in range(100)]
        records = [record(index, index * 25 + second, index * 25 + second + 0.3, str(second)) for index in range(100) for second in range(30)]
        pairs = list(_conflict_pairs(records, chunks))
        self.assertEqual(len(pairs), 99 * 5)
        self.assertLess(len(pairs), len(records))
        self.assertEqual(len(pairs), len(set(pairs)))

    def test_randomized_equivalence_with_unordered_and_outside_native_records(self):
        randomizer = random.Random(20261129)
        vocabulary = ["word", "WORD!", "Caf\u00e9", "CAFE\u0301", "can't", "can", "", "---"]
        for case in range(350):
            chunks = [window(index * 2 + 1, randomizer.randint(0, 30), randomizer.randint(1, 30)) for index in range(randomizer.randint(1, 9))]
            randomizer.shuffle(chunks)
            records = []
            for _ in range(randomizer.randint(0, 70)):
                chunk = randomizer.choice(chunks)
                start = randomizer.randint(0, 65)
                end = start + randomizer.choice([0, 0, 1, 2, 15, 40])
                records.append(record(chunk["index"], start, end, randomizer.choice(vocabulary)))
            with self.subTest(case=case):
                self.assert_equivalent(records, chunks)

    def test_entire_midpoint_reconstruction_is_unchanged(self):
        chunks = []
        for index, offset in enumerate((0, 25, 50)):
            words = [{"start": second, "end": second + 0.5, "word": f"w-{index}-{second}"} for second in (0, 5, 10, 15, 20, 25, 29)]
            chunks.append({**window(index, offset, 30), "result": {"text": " ".join(word["word"] for word in words), "timestamp": {"word": words}}})
        source = {"kind": "transcript", "input_provenance": "asr_experimental", "raw": {"chunks": chunks}, "native_evidence": {}, "settings": {}}
        expected = reconstruct_transcript(source, "midpoint-ownership")
        with patch("benchmarks.reconciliation._conflicts", historical_conflicts):
            self.assertEqual(expected, reconstruct_transcript(source, "midpoint-ownership"))


if __name__ == "__main__":
    unittest.main()
