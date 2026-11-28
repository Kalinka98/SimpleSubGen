import math
import unittest

from benchmarks.scene_selection import candidate_windows, scene_density


class SceneSelectionTests(unittest.TestCase):
    def test_union_not_double_counted_and_boundaries_preserved(self):
        cues = [
            {"start": 0, "end": 3, "text": "one two"},
            {"start": 2, "end": 6, "text": "three four five"},
            {"start": 6, "end": 8, "text": "six"},
        ]
        result = scene_density(cues, 1, 5)
        self.assertEqual(result["cue_count"], 2)
        self.assertEqual(result["subtitle_token_count"], 5)
        self.assertEqual(result["cue_span_seconds"], 5)
        self.assertEqual(result["boundary_crossing_cues"], 1)
        self.assertIsNone(result["acoustic_difficulty"])

    def test_annotation_count_has_no_verbatim_or_acoustic_claim(self):
        result = scene_density(
            [{"start": 0, "end": 2, "text": "[quiet music] <i>Don't go.</i>"}], 0, 10
        )
        self.assertEqual(result["subtitle_token_count"], 4)
        self.assertEqual(result["subtitle_tokens_per_minute"], 24)
        self.assertIn("SDH", result["measurement"])

    def test_empty_windows_and_minimum(self):
        cues = [{"start": 1, "end": 4, "text": "some words"}]
        self.assertEqual(candidate_windows(cues, 5, duration=10), [])
        result = candidate_windows(cues, 30, duration=10, step=10, minimum_tokens=1)
        self.assertEqual([w["start_seconds"] for w in result], [0])

    def test_invalid_parameters(self):
        for start, duration in [(-1, 2), (0, 0), (0, math.nan), (True, 2)]:
            with self.assertRaises(ValueError):
                scene_density([], start, duration)
        for options in [{"step": 0}, {"minimum_tokens": -1}, {"media_duration": math.inf}]:
            with self.assertRaises(ValueError):
                candidate_windows([], **{"media_duration": 30, **options})
