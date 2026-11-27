import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.phase1_evaluation import evaluate_experiment

from benchmarks.artifacts import write_json


def segment(text, start=0, end=1):
    return {"start": start, "end": end, "text": text}


class Phase1EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def make_run(self, task="asr", document=None, **changes):
        directory = self.root / (task + str(len(list(self.root.iterdir()))))
        directory.mkdir()
        artifacts = {"transcript": "transcript.json"}
        if task == "translate":
            artifacts = {"translations": {"en": "translation.en.json"}}
        elif task == "av":
            artifacts = {"audiovisual": "audiovisual.json"}
        manifest = {
            "schema_version": 1,
            "kind": "run",
            "run_id": directory.name,
            "mode": f"experiment-{task}",
            "status": "complete",
            "experiment": {"task": task},
            "input": {"sha256": "input-hash"},
            "artifacts": artifacts,
        }
        manifest.update(changes)
        write_json(directory / "manifest.json", manifest)
        relative = (
            next(iter(artifacts["translations"].values()))
            if task == "translate"
            else next(iter(artifacts.values()))
        )
        document = document or {
            "kind": "transcript",
            "language": "en",
            "segments": [segment("hello")],
            "input_provenance": "asr_experimental",
        }
        write_json(directory / relative, {"schema_version": 1, **document})
        return directory

    def reference(self, **changes):
        path = self.root / "reference.json"
        value = {
            "schema_version": 1,
            "kind": "reference",
            "language": "en",
            "segments": [segment("hello")],
        }
        value.update(changes)
        write_json(path, value)
        return path

    def transcript(self, run, reference=None):
        return evaluate_experiment(run, reference)["outputs"]["transcript"]

    def test_import_remains_inference_free(self):
        process = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import benchmarks.phase1_evaluation; "
                    "assert not ({'torch','transformers','nemo','qwen_asr'} & set(sys.modules))"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(process.returncode, 0, process.stderr)

    def test_no_reference_is_qualitative_and_read_only(self):
        run = self.make_run(
            document={"kind": "transcript", "language": "it", "segments": [], "text": "Antonio"}
        )
        before = {path.name: path.read_bytes() for path in run.iterdir()}
        report = evaluate_experiment(run)
        output = report["outputs"]["transcript"]
        self.assertIsNone(output["metrics"])
        self.assertIsNone(output["timing"])
        self.assertEqual(report["reference_status"], "not_supplied")
        self.assertEqual(before, {path.name: path.read_bytes() for path in run.iterdir()})

    def test_known_native_asr_scores_and_exact_text_timing(self):
        run = self.make_run(
            document={
                "kind": "transcript",
                "language": "en",
                "segments": [segment("hello", 0.2, 1.2)],
            }
        )
        output = self.transcript(run, self.reference())
        self.assertEqual(output["metrics"]["wer"]["normalized"]["rate"], 0)
        self.assertAlmostEqual(output["timing"]["onset"]["median_ms"], 200)

    def test_raw_text_asr_can_score_without_inventing_timing(self):
        run = self.make_run(
            document={"kind": "transcript", "language": "en", "segments": [], "text": "hello again"}
        )
        output = self.transcript(run, self.reference())
        self.assertEqual(output["metrics"]["wer"]["normalized"]["insertions"], 1)
        self.assertIsNone(output["timing"])
        self.assertIn("no timing invented", output["timing_reason"])

    def test_raw_asr_with_unintelligible_intervals_has_no_error_scores(self):
        run = self.make_run(
            document={
                "kind": "transcript",
                "language": "en",
                "segments": [],
                "text": "hello unclear",
            }
        )
        output = self.transcript(run, self.reference(unintelligible_intervals=[[1, 2]]))
        self.assertIsNone(output["metrics"])
        self.assertIn("cannot be excluded", output["reason"])

    def test_native_asr_can_conservatively_exclude_annotated_intervals(self):
        run = self.make_run(
            document={
                "kind": "transcript",
                "language": "en",
                "segments": [segment("hello"), segment("wrong", 1, 2)],
            }
        )
        output = self.transcript(
            run,
            self.reference(
                segments=[segment("hello"), segment("unintelligible", 1, 2)],
                unintelligible_intervals=[[1, 2]],
            ),
        )
        self.assertEqual(output["metrics"]["wer"]["normalized"]["rate"], 0)
        self.assertEqual(output["excluded_unintelligible_segments"]["hypothesis"], 1)

    def test_partial_native_timing_cannot_exclude_unaligned_text(self):
        run = self.make_run(
            document={
                "kind": "transcript",
                "language": "en",
                "text": "hello extra words",
                "segments": [segment("hello")],
            }
        )
        output = self.transcript(run, self.reference(unintelligible_intervals=[[1, 2]]))
        self.assertIsNone(output["metrics"])
        self.assertIn("do not cover all text", output["reason"])

    def test_wrong_language_and_candidate_kind_cannot_be_references(self):
        run = self.make_run()
        wrong_language = self.transcript(run, self.reference(language="bg"))
        self.assertIsNone(wrong_language["metrics"])
        report = evaluate_experiment(
            run, self.reference(kind="transcript", input_provenance="asr_experimental")
        )
        self.assertEqual(report["reference_status"], "invalid")
        self.assertIsNone(report["outputs"]["transcript"]["metrics"])
        self.assertIn("not references", report["issues"][0])

    def test_input_identity_mismatch_and_unverifiable_identity_are_unscored(self):
        run = self.make_run()
        output = self.transcript(run, self.reference(input_identity={"audio_sha256": "different"}))
        self.assertIsNone(output["metrics"])
        self.assertIn("identity mismatch", output["reason"])
        output = self.transcript(run, self.reference(input_identity={"media_sha256": "media"}))
        self.assertIsNone(output["metrics"])
        self.assertIn("Cannot verify", output["reason"])
        matched = self.transcript(
            run, self.reference(input_identity={"audio_sha256": "input-hash"})
        )
        self.assertEqual(matched["metrics"]["wer"]["normalized"]["rate"], 0)

    def test_reference_shape_and_nonfinite_intervals_are_rejected(self):
        run = self.make_run()
        for changes in (
            {"segments": None},
            {"unintelligible_intervals": [[2, 1]]},
            {"segments": [segment("hello", -1, 1)]},
            {"translations": {"bg": {"language": "en", "text": "hello"}}},
        ):
            with self.subTest(changes=changes):
                report = evaluate_experiment(run, self.reference(**changes))
                self.assertEqual(report["reference_status"], "invalid")
                self.assertIsNone(report["outputs"]["transcript"]["metrics"])

    def test_translation_uses_matching_nested_reference_without_target_timing(self):
        run = self.make_run(
            task="translate",
            document={
                "kind": "translation",
                "language": "en",
                "source_transcript_sha256": "input-hash",
                "units": [
                    {
                        "unit_id": "u1",
                        "source_ids": ["s1", "s2"],
                        "start": 0,
                        "end": 10,
                        "text": "hello again",
                    }
                ],
            },
        )
        reference = self.reference(
            language="it",
            segments=[segment("ciao")],
            translations={"en": {"language": "en", "text": "hello again"}},
        )
        output = evaluate_experiment(run, reference)["outputs"]["translation:en"]
        self.assertEqual(output["metrics"]["wer"]["normalized"]["rate"], 0)
        self.assertIsNone(output["timing"])
        self.assertIn("not target alignment", output["timing_reason"])
        self.assertIn("does not measure faithfulness", output["score_interpretation"])

    def test_translation_exclusions_and_failed_units_cannot_create_perfect_scores(self):
        run = self.make_run(
            task="translate",
            document={
                "kind": "translation",
                "language": "en",
                "units": [{"text": "hello", "error": None}],
            },
        )
        output = evaluate_experiment(run, self.reference(unintelligible_intervals=[[1, 2]]))[
            "outputs"
        ]["translation:en"]
        self.assertIsNone(output["metrics"])
        self.assertIn("mapping", output["reason"])
        failed = self.make_run(
            task="translate",
            document={
                "kind": "translation",
                "language": "en",
                "units": [
                    {"text": "hello", "error": None},
                    {"text": None, "error": "mapping failure"},
                ],
            },
        )
        output = evaluate_experiment(failed, self.reference())["outputs"]["translation:en"]
        self.assertIsNone(output["metrics"])
        self.assertIn("Failed or incomplete", output["reason"])

    def test_av_recognition_can_score_text_but_verification_prose_is_never_asr(self):
        run = self.make_run(
            task="av",
            document={
                "kind": "audiovisual_candidate",
                "language": "en",
                "mode": "recognize-av",
                "text": "hello",
                "segments": [],
            },
        )
        output = evaluate_experiment(run, self.reference())["outputs"]["audiovisual"]
        self.assertEqual(output["metrics"]["wer"]["normalized"]["rate"], 0)
        self.assertIsNone(output["timing"])
        verified = self.make_run(
            task="av",
            document={
                "kind": "audiovisual_candidate",
                "language": "en",
                "mode": "verify-av",
                "text": "hello",
                "segments": [],
            },
        )
        output = evaluate_experiment(verified, self.reference())["outputs"]["audiovisual"]
        self.assertIsNone(output["metrics"])
        self.assertIn("not reference-scored", output["reason"])

    def test_av_mode_must_be_explicit_and_manifest_verification_cannot_be_overridden(self):
        unknown = self.make_run(
            task="av",
            document={
                "kind": "audiovisual_candidate",
                "language": "en",
                "text": "hello",
                "segments": [],
            },
        )
        output = evaluate_experiment(unknown, self.reference())["outputs"]["audiovisual"]
        self.assertIsNone(output["metrics"])
        self.assertIn("Unknown audiovisual mode", output["reason"])
        mismatched = self.make_run(
            task="av",
            configuration={"task": "av", "av_mode": "verify-av"},
            document={
                "kind": "audiovisual_candidate",
                "language": "en",
                "mode": "recognize-av",
                "text": "hello",
                "segments": [],
            },
        )
        output = evaluate_experiment(mismatched, self.reference())["outputs"]["audiovisual"]
        self.assertIsNone(output["metrics"])
        self.assertIn("not reference-scored", output["reason"])

    def test_missing_and_escaping_artifacts_are_reported_without_reading_reference_as_candidate(
        self,
    ):
        run = self.make_run()
        manifest_path = run / "manifest.json"
        from benchmarks.artifacts import read_json

        manifest = read_json(manifest_path)
        manifest["artifacts"]["transcript"] = "../reference.json"
        write_json(manifest_path, manifest)
        report = evaluate_experiment(run, self.reference())
        self.assertFalse(report["outputs"])
        self.assertIn("escapes", report["issues"][0])

    def test_invalid_run_has_no_scores_and_missing_artifacts_preserve_failure(self):
        self.assertEqual(evaluate_experiment(self.root / "missing")["status"], "unreadable")
        run = self.make_run(status="failed", error="out of memory")
        (run / "transcript.json").unlink()
        report = evaluate_experiment(run, self.reference())
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["error"], "out of memory")
        self.assertFalse(report["outputs"])
        self.assertTrue(report["issues"])


if __name__ == "__main__":
    unittest.main()
