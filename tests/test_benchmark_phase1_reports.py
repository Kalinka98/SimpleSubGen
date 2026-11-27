import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.phase1_reports import compare_experiments, render_experiment_report

from benchmarks.artifacts import read_json, sha256_file, write_json


class Phase1ReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = {
            "schema_version": 1,
            "kind": "transcript",
            "language": "it",
            "input_provenance": "asr_v1",
            "segments": [{"start": 1.0, "end": 2.0, "text": "Aspettare, aspettare."}],
        }

    def tearDown(self):
        self.temporary.cleanup()

    def run_directory(self, name, task=None, **extra):
        directory = self.root / name
        directory.mkdir()
        manifest = {
            "schema_version": 1,
            "kind": "run",
            "run_id": name,
            "mode": "run" if task is None else f"experiment-{task}",
            "status": "complete",
            "error": None,
            "configuration": {},
            "input": {"sha256": "media-hash"},
            "audio": {"sha256": "audio-hash"},
            "timings_seconds": {"wall_total": 3.0},
            "resources": {"peak_process_gpu_memory_mib": None},
            "artifacts": {"translations": {}},
        }
        if task:
            manifest["experiment"] = {"task": task, "backend": "controlled-test"}
        manifest.update(extra)
        write_json(directory / "manifest.json", manifest)
        return directory, manifest

    def add_translation(
        self, directory, manifest, *, source=None, experimental=False, output="Wait."
    ):
        source = self.source if source is None else source
        source_path = directory / ("source-transcript.json" if experimental else "transcript.json")
        write_json(source_path, source)
        source_hash = sha256_file(source_path)
        key = "translation_input" if experimental else "transcript"
        manifest["artifacts"][key] = source_path.name
        document = {
            "schema_version": 1,
            "kind": "translation",
            "language": "en",
            "source_transcript_sha256": source_hash,
            "input_provenance": source["input_provenance"],
        }
        if experimental:
            manifest["input"] = {"sha256": source_hash}
            document["units"] = [
                {
                    "unit_id": "u000001",
                    "source_ids": ["s000001"],
                    "source_text": source["segments"][0]["text"],
                    "text": output,
                    "start": 1.0,
                    "end": 2.0,
                    "generation": {"output_tokens": 2},
                    "screening": {"signals": [{"code": "controlled_review_signal"}]},
                    "status": "complete",
                    "error": None,
                }
            ]
        else:
            document["segments"] = [{"start": 1.0, "end": 2.0, "text": output}]
        write_json(directory / "translation.en.json", document)
        manifest["artifacts"]["translations"]["en"] = "translation.en.json"
        write_json(directory / "manifest.json", manifest)
        return source_hash

    def test_baseline_and_experiment_group_by_frozen_source_without_changing_baseline(self):
        baseline, baseline_manifest = self.run_directory("baseline")
        self.add_translation(baseline, baseline_manifest, output=" ".join(["Wait"] * 255))
        experiment, manifest = self.run_directory("sentence-model", "translate")
        self.add_translation(experiment, manifest, experimental=True)
        # Comparison must not load evaluation reports or follow their reference paths.
        write_json(
            baseline / "evaluation.json",
            {
                "schema_version": 1,
                "kind": "evaluation",
                "reference_path": "/evaluation/private.json",
            },
        )
        before = {p.name: sha256_file(p) for p in baseline.iterdir()}
        original_read = read_json

        def only_artifacts(path):
            self.assertNotIn(Path(path).name, {"evaluation.json", "private.json"})
            return original_read(path)

        with patch("benchmarks.phase1_reports.read_json", side_effect=only_artifacts):
            report = compare_experiments([baseline, experiment])
        self.assertTrue(report["compatible"])
        self.assertEqual(len(report["groups"]), 1)
        group = report["groups"][0]
        self.assertEqual(group["identity"]["task"], "translate")
        self.assertFalse(group["quality_comparable"])
        outputs = [run["outputs"]["en"] for run in group["runs"]]
        self.assertEqual(outputs[0]["screening_counts"]["repeated_word"], 1)
        self.assertEqual(outputs[1]["screening_counts"]["controlled_review_signal"], 1)
        self.assertEqual(len(outputs[0]["units"][0]["text"].split()), 255)
        self.assertIsNone(outputs[0]["units"][0]["generation"])
        self.assertEqual(outputs[0]["units"][0]["source_ids"], ["s000001"])
        self.assertNotIn("timing", outputs[1])
        self.assertEqual(before, {p.name: sha256_file(p) for p in baseline.iterdir()})

    def test_sentence_and_pivot_routes_share_source_identity_but_corrected_sources_do_not(self):
        paths = []
        for name, strategy, route in (
            ("sentences", "sentences", "direct"),
            ("pivot", "blocks", "pivot-en"),
        ):
            path, manifest = self.run_directory(
                name,
                "translate",
                configuration={
                    "strategy": strategy,
                    "route": route,
                },
            )
            self.add_translation(path, manifest, experimental=True)
            paths.append(path)
        report = compare_experiments(paths)
        self.assertTrue(report["compatible"])
        self.assertEqual(len(report["groups"]), 1)
        corrected, manifest = self.run_directory("corrected", "translate")
        self.add_translation(
            corrected,
            manifest,
            experimental=True,
            source={
                **self.source,
                "input_provenance": "manually_corrected",
            },
        )
        report = compare_experiments(paths + [corrected])
        self.assertFalse(report["compatible"])
        self.assertEqual(len(report["groups"]), 2)

    def test_asr_candidate_matches_v1_audio_without_fabricating_native_evidence(self):
        baseline, manifest = self.run_directory("baseline")
        write_json(baseline / "transcript.json", self.source)
        manifest["artifacts"]["transcript"] = "transcript.json"
        write_json(baseline / "manifest.json", manifest)
        candidate, manifest = self.run_directory("asr", "asr", input={"sha256": "audio-hash"})
        write_json(
            candidate / "transcript.json",
            {
                **self.source,
                "segments": [],
                "text": "Aspettare, aspettare.",
                "input_provenance": "asr_experimental",
                "native_evidence": {"confidence": None},
            },
        )
        manifest["artifacts"]["transcript"] = "transcript.json"
        write_json(candidate / "manifest.json", manifest)
        report = compare_experiments([baseline, candidate])
        self.assertTrue(report["compatible"])
        self.assertEqual(
            report["groups"][0]["identity"], {"task": "asr", "audio_sha256": "audio-hash"}
        )
        transcript = report["groups"][0]["runs"][1]["outputs"]["transcript"]
        self.assertEqual(transcript["segments"], [])
        self.assertIsNone(transcript["native_evidence"]["confidence"])
        self.assertEqual(transcript["text"], self.source["segments"][0]["text"])

    def test_failed_model_load_is_retained_without_outputs_or_measurements(self):
        baseline, manifest = self.run_directory("baseline")
        source_hash = self.add_translation(baseline, manifest)
        failed, _ = self.run_directory(
            "failed",
            "translate",
            status="failed",
            error="CUDA allocation failed",
            input={"sha256": source_hash},
            audio={},
        )
        report = compare_experiments([baseline, failed])
        self.assertTrue(report["compatible"])
        run = report["groups"][0]["runs"][1]
        self.assertEqual(run["status"], "failed")
        self.assertEqual(run["outputs"], {})
        self.assertIsNone(run["resources"]["peak_process_gpu_memory_mib"])
        self.assertIn("CUDA allocation failed", render_experiment_report(report))

    def test_invalid_or_escaping_artifacts_are_reported(self):
        path, manifest = self.run_directory("invalid", "translate", audio={})
        manifest["artifacts"]["translation_input"] = "../private.json"
        write_json(path / "manifest.json", manifest)
        report = compare_experiments([path])
        self.assertFalse(report["compatible"])
        self.assertIn("escapes", report["incompatible_runs"][0]["reason"])
        self.assertEqual(report["groups"], [])

    def test_mismatched_translation_input_identity_is_rejected(self):
        path, manifest = self.run_directory("mismatch", "translate")
        self.add_translation(path, manifest, experimental=True)
        document = read_json(path / "translation.en.json")
        document["source_transcript_sha256"] = "different-hash"
        write_json(path / "translation.en.json", document)
        report = compare_experiments([path])
        self.assertFalse(report["compatible"])
        self.assertIn("ambiguous", report["incompatible_runs"][0]["reason"])

    def test_av_recognition_and_verification_have_separate_identities(self):
        paths = []
        for name, mode, candidate in (
            ("audio", "recognize-audio", None),
            ("video", "recognize-av", None),
            ("verify-a", "verify-av", "candidate-a"),
            ("verify-b", "verify-av", "candidate-b"),
        ):
            path, _ = self.run_directory(
                name,
                "av",
                configuration={
                    "av_mode": mode,
                    "start": 180.0,
                    "duration": 10.0,
                },
                candidate={"sha256": candidate},
            )
            paths.append(path)
        report = compare_experiments(paths)
        self.assertFalse(report["compatible"])
        self.assertEqual(len(report["groups"]), 3)
        recognition = next(
            group for group in report["groups"] if group["identity"]["task"] == "av-recognition"
        )
        self.assertEqual(len(recognition["runs"]), 2)
        verification = [
            group for group in report["groups"] if group["identity"]["task"] == "av-verification"
        ]
        self.assertEqual(len(verification), 2)
        self.assertEqual(recognition["identity"]["clip_start_seconds"], 180.0)

    def test_av_outputs_are_read_and_distinct_audio_streams_do_not_group(self):
        paths = []
        for stream in (1, 2):
            path, manifest = self.run_directory(
                f"stream-{stream}",
                "av",
                configuration={
                    "av_mode": "recognize-av",
                    "start": 180.0,
                    "duration": 10.0,
                    "stream_index": stream,
                },
            )
            write_json(
                path / "audiovisual.json",
                {
                    "schema_version": 1,
                    "kind": "audiovisual_candidate",
                    "text": "Hypothesis only",
                },
            )
            manifest["artifacts"]["audiovisual"] = "audiovisual.json"
            write_json(path / "manifest.json", manifest)
            paths.append(path)
        report = compare_experiments(paths)
        self.assertFalse(report["compatible"])
        self.assertEqual(len(report["groups"]), 2)
        for group in report["groups"]:
            output = group["runs"][0]["outputs"]["audiovisual"]["document"]
            self.assertEqual(output["text"], "Hypothesis only")

    def test_markdown_escapes_tables_and_marks_excerpts_without_deleting_json_outputs(self):
        path, manifest = self.run_directory("example", "translate")
        output = "a|b\n" * 100
        self.add_translation(path, manifest, experimental=True, output=output)
        report = compare_experiments([path])
        markdown = render_experiment_report(report)
        self.assertIn(r"a\|b", markdown)
        self.assertIn("Display excerpts only", markdown)
        self.assertIn("unavailable", markdown)
        self.assertEqual(
            report["groups"][0]["runs"][0]["outputs"]["en"]["units"][0]["text"], output
        )

    def test_baseline_segment_count_mismatch_does_not_invent_source_ids(self):
        path, manifest = self.run_directory("mismatch")
        self.add_translation(path, manifest)
        source = read_json(path / "transcript.json")
        source["segments"].append({"start": 2.0, "end": 3.0, "text": "Antonio."})
        write_json(path / "transcript.json", source)
        document = read_json(path / "translation.en.json")
        document["source_transcript_sha256"] = sha256_file(path / "transcript.json")
        write_json(path / "translation.en.json", document)
        report = compare_experiments([path])
        translation = next(
            group for group in report["groups"] if group["identity"]["task"] == "translate"
        )
        unit = translation["runs"][0]["outputs"]["en"]["units"][0]
        self.assertEqual(unit["source_ids"], [])
        self.assertIsNone(unit["source_text"])
        self.assertIsNone(unit["start"])


if __name__ == "__main__":
    unittest.main()
