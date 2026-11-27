import itertools
import tempfile
import unittest
from pathlib import Path

from benchmarks.artifacts import write_json
from benchmarks.evaluation import (
    _edit_counts, compare_runs, evaluate_run, render_report, subtitle_diagnostics, text_metrics,
)


def segment(text, start=0, end=1):
    return {"start": start, "end": end, "text": text}


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def make_run(self, name="run", segments=None, **changes):
        directory = self.root / name
        directory.mkdir()
        manifest = {
            "schema_version": 1, "kind": "run", "run_id": name,
            "mode": "run", "status": "complete",
            "input": {"sha256": "same-media", "selected_stream_index": 1,
                      "clip_start_seconds": 0, "clip_duration_seconds": 10},
            "artifacts": {"transcript": "transcript.json"},
            "timings_seconds": {"total": None},
            "resources": {"peak_process_tree_rss_bytes": None}, "error": None,
        }
        manifest.update(changes)
        write_json(directory / "manifest.json", manifest)
        write_json(directory / "transcript.json", {
            "schema_version": 1, "kind": "transcript", "language": "en",
            "segments": segments if segments is not None else [segment("hello")],
        })
        return directory

    def reference(self, segments, **changes):
        path = self.root / "reference.json"
        write_json(path, {"schema_version": 1, "language": "en", "segments": segments, **changes})
        return path

    def test_known_edit_counts_and_undefined_empty_reference(self):
        counts = text_metrics("one two three", "one four three five")["wer"]["raw"]
        self.assertEqual((counts["substitutions"], counts["deletions"], counts["insertions"]), (1, 0, 1))
        self.assertAlmostEqual(counts["rate"], 2 / 3)
        empty = text_metrics("", "invented")["wer"]["normalized"]
        self.assertIsNone(empty["rate"])
        self.assertEqual(empty["insertions"], 1)
        self.assertTrue(empty["reason"])

    def test_exact_edit_distance_against_independent_small_examples(self):
        def distance(a, b):
            if not a:
                return len(b)
            if not b:
                return len(a)
            return min(distance(a[1:], b) + 1, distance(a, b[1:]) + 1,
                       distance(a[1:], b[1:]) + (a[0] != b[0]))

        samples = [list(s) for size in range(4) for s in itertools.product("ab", repeat=size)]
        for a, b in itertools.product(samples, repeat=2):
            self.assertEqual(sum(_edit_counts(a, b)), distance(a, b), (a, b))
        self.assertEqual(sum(_edit_counts(list("a" * 20), list("b" * 20))), 20)

    def test_unicode_and_punctuation_normalization(self):
        metrics = text_metrics("E\u0301cole, HALLO!", "école hallo")
        self.assertGreater(metrics["wer"]["raw"]["rate"], 0)
        self.assertEqual(metrics["wer"]["normalized"]["rate"], 0)
        self.assertEqual(metrics["cer"]["normalized"]["rate"], 0)

    def test_timing_matches_text_instead_of_unrelated_segments(self):
        run = self.make_run(segments=[segment("bye", 20, 21)])
        reference = self.reference([segment("hello", 0, 1), segment("bye", 2, 3)])
        output = evaluate_run(run, reference)["outputs"]["transcript"]
        self.assertEqual(output["timing"]["matched_segments"], 1)
        self.assertEqual(output["timing"]["onset"]["median_ms"], 18000)
        self.assertEqual(output["metrics"]["wer"]["normalized"]["deletions"], 1)

    def test_unintelligible_intervals_report_excluded_segments(self):
        run = self.make_run(segments=[segment("different", 0, 1), segment("clear", 1, 2)])
        reference = self.reference([segment("[unintelligible]", 0, 1), segment("clear", 1, 2)],
                                   unintelligible_intervals=[[0, 1]])
        output = evaluate_run(run, reference)["outputs"]["transcript"]
        self.assertEqual(output["metrics"]["wer"]["normalized"]["rate"], 0)
        self.assertEqual(output["excluded_unintelligible_segments"]["hypothesis"], 1)

    def test_coverage_and_silence_overlap_are_screening_signals(self):
        run = self.make_run(segments=[segment("hello", 0, 1), segment("possible invention", 2, 3)])
        reference = self.reference([segment("hello", 0, 2)],
                                   speech_intervals=[[0, 2]], silence_intervals=[[2, 3]])
        coverage = evaluate_run(run, reference)["outputs"]["transcript"]["coverage"]
        self.assertEqual(coverage["covered_speech_fraction"], .5)
        self.assertEqual(coverage["missed_speech_seconds"], 1)
        self.assertEqual(coverage["hypothesis_segments_overlapping_annotated_silence"], 1)
        self.assertIn("not acoustic proof", coverage["method"])

    def test_unintelligible_speech_does_not_count_as_missing_dialogue(self):
        run = self.make_run(segments=[segment("clear", 0, 1)])
        reference = self.reference([segment("clear", 0, 1)],
                                   speech_intervals=[[0, 2]], unintelligible_intervals=[[1, 2]])
        coverage = evaluate_run(run, reference)["outputs"]["transcript"]["coverage"]
        self.assertEqual(coverage["annotated_speech_seconds"], 1)
        self.assertEqual(coverage["missed_speech_seconds"], 0)

    def test_srt_diagnostics_including_nested_overlaps(self):
        path = self.root / "sample.srt"
        path.write_text(
            "1\n-00:00:00,100 --> 00:00:00,100\na\n\n"
            "2\n00:00:01,000 --> 00:00:10,000\none\n\n"
            "3\n00:00:02,000 --> 00:00:03,000\n" + "x" * 43 + "\n\n"
            "4\n00:00:04,000 --> 00:00:06,000\none\ntwo\nthree\n\n"
            "5\ninvalid --> invalid\nbroken\n", encoding="utf-8",
        )
        counts = subtitle_diagnostics(path)["counts"]
        for key in ("negative_timestamp", "long_line", "cps_warning", "too_many_lines",
                    "invalid_timestamp"):
            self.assertEqual(counts[key], 1)
        self.assertEqual(counts["overlap"], 2)
        path.write_text("")
        self.assertEqual(subtitle_diagnostics(path)["counts"]["empty_document"], 1)

    def test_artifact_escape_and_missing_reference_are_honest(self):
        run = self.make_run(artifacts={"transcript": "../reference.json"})
        self.reference([segment("secret reference")])
        report = evaluate_run(run)
        self.assertFalse(report["outputs"])
        self.assertIn("escapes", report["issues"][0])
        good = evaluate_run(self.make_run("good"))
        self.assertIsNone(good["outputs"]["transcript"]["metrics"])
        self.assertIn("unavailable", render_report(good))

    def test_comparison_preserves_failed_runs_and_null_metrics(self):
        first = self.make_run("first")
        second = self.make_run("second", status="failed", error="OOM")
        report = compare_runs([first, second])
        self.assertTrue(report["compatible"])
        failed = report["groups"][0]["runs"][1]
        self.assertEqual(failed["status"], "failed")
        self.assertIsNone(failed["timings_seconds"]["total"])
        self.assertEqual(failed["error"], "OOM")

    def test_different_clips_are_incompatible(self):
        first = self.make_run("first")
        second = self.make_run("second", input={"sha256": "same-media", "selected_stream_index": 1,
                                              "clip_start_seconds": 10, "clip_duration_seconds": 10})
        report = compare_runs([first, second])
        self.assertFalse(report["compatible"])
        self.assertEqual(len(report["groups"]), 2)

    def test_translation_comparison_requires_same_transcript_hash(self):
        runs = []
        for name, source_hash in (("first", "source-a"), ("second", "source-b")):
            run = self.make_run(name, mode="translate", artifacts={
                "translations": {"bg": "translation.bg.json"},
            })
            write_json(run / "translation.bg.json", {
                "schema_version": 1, "kind": "translation", "language": "bg",
                "source_transcript_sha256": source_hash, "segments": [segment("здравей")],
            })
            runs.append(run)
        self.assertFalse(compare_runs(runs)["compatible"])

    def test_failed_translation_without_hash_does_not_crash(self):
        run = self.make_run(mode="translate", artifacts={"translations": {}})
        report = compare_runs([run])
        self.assertFalse(report["compatible"])
        self.assertEqual(len(report["incompatible_runs"]), 1)

    def test_comparison_reuses_evaluation_context_only(self):
        run = self.make_run()
        reference = self.reference([segment("hello")])
        write_json(run / "evaluation.json", evaluate_run(run, reference))
        comparison = compare_runs([run])
        output = comparison["groups"][0]["runs"][0]["outputs"]["transcript"]
        self.assertEqual(output["metrics"]["wer"]["normalized"]["rate"], 0)
        self.assertTrue(comparison["groups"][0]["quality_comparable"])

    def test_matching_inputs_with_different_references_have_incomparable_scores(self):
        first, second = self.make_run("first"), self.make_run("second")
        reference = self.reference([segment("hello")])
        write_json(first / "evaluation.json", evaluate_run(first, reference))
        other = self.root / "other-reference.json"
        write_json(other, {"schema_version": 1, "language": "en", "segments": [segment("bye")]})
        write_json(second / "evaluation.json", evaluate_run(second, other))
        comparison = compare_runs([first, second])
        self.assertTrue(comparison["compatible"])
        self.assertFalse(comparison["groups"][0]["quality_comparable"])

    def test_wrong_language_and_invalid_reference_do_not_produce_scores(self):
        run = self.make_run()
        reference = self.reference([segment("hello")], language="de")
        self.assertIsNone(evaluate_run(run, reference)["outputs"]["transcript"]["metrics"])
        reference.write_text('{"schema_version":2}')
        report = evaluate_run(run, reference)
        self.assertIsNone(report["outputs"]["transcript"]["metrics"])
        self.assertTrue(report["issues"])
