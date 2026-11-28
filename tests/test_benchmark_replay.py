import argparse
import copy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.artifacts import read_json, sha256_file, write_json
from benchmarks.phase1_reports import compare_experiments
from benchmarks.reference_evaluation import evaluate_candidate
from benchmarks.replay import add_commands, dispatch, replay_reconciliation


class ReconciliationReplayTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / "source-run"
        self.source.mkdir()
        self.output = self.root / "replays"
        self.transcript = {
            "schema_version": 1,
            "kind": "transcript",
            "language": "en",
            "input_provenance": "asr_experimental",
            "input_identity": {"sha256": "original-audio", "path": "/unmounted/audio.wav"},
            "media_identity": {"sha256": "media", "path": "/unmounted/title.mkv"},
            "source_offset_seconds": 100.0,
            "settings": {"chunk_seconds": 30, "observed_precision": "float32"},
            "segments": [],
            "text": "An older derived transcript.",
            "native_evidence": {"confidence": None, "notes": ["Native decoder evidence"]},
            "raw": {
                "chunks": [
                    {
                        "index": 0,
                        "offset_seconds": 0.0,
                        "duration_seconds": 30.0,
                        "sha256": "chunk-zero",
                        "result": {
                            "text": "Alpha seam",
                            "decoder_score": -2.5,
                            "timestamp": {
                                "word": [
                                    {"start": 1.0, "end": 2.0, "word": "Alpha"},
                                    {"start": 27.4, "end": 27.6, "word": "seam"},
                                ]
                            },
                        },
                    },
                    {
                        "index": 1,
                        "offset_seconds": 25.0,
                        "duration_seconds": 20.0,
                        "sha256": "chunk-one",
                        "result": {
                            "text": "seam omega",
                            "timestamp": {
                                "word": [
                                    {"start": 2.4, "end": 2.6, "word": "seam"},
                                    {"start": 4.0, "end": 5.0, "word": "omega"},
                                ]
                            },
                        },
                    },
                ]
            },
        }
        self.manifest = {
            "schema_version": 1,
            "kind": "run",
            "run_id": "original-run",
            "mode": "experiment-asr",
            "experiment": {"task": "asr", "backend": "parakeet"},
            "status": "complete",
            "input": self.transcript["input_identity"],
            "audio": {"sha256": "original-audio", "source_offset_seconds": 100.0},
            "origin": {"media_identity": self.transcript["media_identity"]},
            "configuration": {"backend": "parakeet", "overlap_seconds": 5.0, "device": "cuda"},
            "models": {
                "parakeet": {"revision": "frozen-revision", "local_path": "/unmounted/model"}
            },
            "runtime": {"packages": {"torch": "historical-version"}},
            "timings_seconds": {"model_load": 20, "transcription": 6, "wall_total": 28},
            "resources": {"peak_process_gpu_memory_mib": 3000},
            "execution": {"container_limits": {"memory.max": 16000000000}},
            "processed_media_seconds": 45.0,
            "artifacts": {"transcript": "transcript.json"},
        }
        self.save_source()

    def tearDown(self):
        self.temporary.cleanup()

    def save_source(self):
        write_json(self.source / "manifest.json", self.manifest)
        write_json(self.source / "transcript.json", self.transcript)

    def replay(self, strategy="midpoint-ownership"):
        return replay_reconciliation(self.source, strategy=strategy, output_root=self.output)

    def source_hashes(self):
        return {p.name: sha256_file(p) for p in self.source.iterdir() if p.is_file()}

    def test_replay_is_stdlib_only_and_does_not_import_inference_libraries(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import benchmarks.replay; import benchmarks.reconciliation; "
                    "assert not ({'torch','transformers','nemo','qwen_asr','numpy'} & set(sys.modules))"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_preserves_raw_evidence_original_identity_and_model_provenance(self):
        before = self.source_hashes()
        directory = self.replay()
        manifest = read_json(directory / "manifest.json")
        candidate = read_json(directory / "transcript.json")
        self.assertEqual(manifest["status"], "complete", manifest["error"])
        self.assertEqual(before, self.source_hashes())
        self.assertEqual(manifest["input"], self.manifest["input"])
        self.assertEqual(manifest["audio"], self.manifest["audio"])
        self.assertEqual(manifest["origin"], self.manifest["origin"])
        self.assertEqual(manifest["models"], self.manifest["models"])
        self.assertEqual(candidate["raw"], self.transcript["raw"])
        self.assertEqual(candidate["input_identity"], self.transcript["input_identity"])
        self.assertEqual(candidate["media_identity"], self.transcript["media_identity"])
        self.assertEqual(candidate["source_offset_seconds"], 100.0)
        self.assertEqual(manifest["replay"]["source_run_id"], "original-run")
        self.assertEqual(manifest["replay"]["source_manifest_sha256"], before["manifest.json"])
        self.assertEqual(manifest["replay"]["source_transcript_sha256"], before["transcript.json"])
        self.assertEqual(sha256_file(directory / "source-manifest.json"), before["manifest.json"])
        self.assertEqual(
            sha256_file(directory / "source-transcript.json"), before["transcript.json"]
        )
        self.assertTrue(manifest["replay"]["source_artifacts_unchanged"])

    def test_new_measurements_do_not_reuse_historical_inference_resources_or_runtime(self):
        manifest = read_json(self.replay() / "manifest.json")
        self.assertNotIn("transcription", manifest["timings_seconds"])
        self.assertNotIn("model_load", manifest["timings_seconds"])
        self.assertGreaterEqual(manifest["timings_seconds"]["reconciliation"], 0)
        self.assertGreaterEqual(manifest["timings_seconds"]["wall_total"], 0)
        self.assertIsNone(manifest["resources"]["peak_process_gpu_memory_mib"])
        self.assertTrue(manifest["resources"]["unavailable_reason"])
        self.assertEqual(manifest["historical_inference"]["resources"], self.manifest["resources"])
        self.assertEqual(manifest["historical_inference"]["runtime"], self.manifest["runtime"])
        self.assertFalse(manifest["execution"]["models_loaded"])
        self.assertFalse(manifest["execution"]["media_access"])
        self.assertFalse(manifest["execution"]["reference_access"])

    def test_deterministic_candidates_have_unique_runs_and_preserve_previous_artifacts(self):
        first = self.replay()
        before = {p.name: sha256_file(p) for p in first.iterdir()}
        second = self.replay()
        self.assertNotEqual(first, second)
        self.assertEqual(
            (first / "transcript.json").read_bytes(), (second / "transcript.json").read_bytes()
        )
        self.assertEqual(before, {p.name: sha256_file(p) for p in first.iterdir()})

    def test_both_strategies_are_compatible_with_comparison_and_official_evaluation(self):
        candidates = [self.replay(strategy) for strategy in ("timestamp-iou", "midpoint-ownership")]
        report = compare_experiments([self.source, *candidates])
        self.assertTrue(report["compatible"])
        self.assertEqual(len(report["groups"]), 1)
        reference = self.root / "evaluation-only-reference.json"
        write_json(
            reference,
            {
                "schema_version": 1,
                "kind": "reference",
                "language": "en",
                "text": "Alpha seam omega",
                "quality_tier": "verified_verbatim",
            },
        )
        for directory in candidates:
            manifest = read_json(directory / "manifest.json")
            self.assertIn(manifest["replay"]["strategy"], ("timestamp-iou", "midpoint-ownership"))
            evaluation = evaluate_candidate(
                directory / "transcript.json", reference, "asr-only", run_dir=directory
            )
            self.assertEqual(evaluation["issues"], [])
            self.assertEqual(evaluation["metrics"]["wer"]["normalized"]["rate"], 0)

    def test_replay_never_opens_evaluation_artifacts_or_media_model_paths(self):
        self.manifest["artifacts"]["evaluation"] = "private-reference.json"
        self.manifest["evaluation_reference"] = "/evaluation/never-read.json"
        self.save_source()
        (self.source / "private-reference.json").write_text("not even valid JSON")
        original_open = Path.open
        opened = []

        def guarded_open(path, *args, **kwargs):
            opened.append(str(path))
            if path.name == "private-reference.json" or str(path).startswith(
                ("/unmounted/", "/evaluation/")
            ):
                raise AssertionError("Replay attempted media, model or reference access")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", guarded_open):
            directory = self.replay()
        self.assertEqual(read_json(directory / "manifest.json")["status"], "complete")
        self.assertFalse(any("private-reference" in path for path in opened))

    def test_incomplete_native_timing_preserves_failed_run_and_source_snapshots(self):
        del self.transcript["raw"]["chunks"][1]["result"]["timestamp"]
        self.save_source()
        before = self.source_hashes()
        directory = self.replay()
        manifest = read_json(directory / "manifest.json")
        self.assertEqual(manifest["status"], "failed")
        self.assertIn("timestamps", manifest["error"]["message"])
        self.assertEqual(read_json(directory / "source-transcript.json"), self.transcript)
        self.assertNotIn("transcript", manifest["artifacts"])
        self.assertEqual(before, self.source_hashes())

    def test_rejects_reference_corrected_and_audiovisual_sources(self):
        original = copy.deepcopy(self.transcript)
        for changes in ({"kind": "reference"}, {"input_provenance": "manually_corrected"}):
            self.transcript = {**original, **changes}
            self.save_source()
            with self.assertRaises(ValueError):
                self.replay()
        self.transcript = original
        self.manifest["mode"] = "experiment-av"
        self.manifest["experiment"] = {"task": "av", "backend": "omni"}
        self.save_source()
        with self.assertRaises(ValueError):
            self.replay()
        self.assertFalse(self.output.exists())

    def test_rejects_escaped_artifact_paths_and_output_inside_original_run(self):
        self.manifest["artifacts"]["transcript"] = "../outside.json"
        self.save_source()
        with self.assertRaisesRegex(ValueError, "escapes"):
            self.replay()
        self.manifest["artifacts"]["transcript"] = "transcript.json"
        self.save_source()
        with self.assertRaises(ValueError):
            replay_reconciliation(
                self.source, strategy="midpoint-ownership", output_root=self.source / "new"
            )

    def test_command_contract_has_no_reference_audio_or_model_arguments(self):
        parser = argparse.ArgumentParser()
        add_commands(parser.add_subparsers(dest="command", required=True))
        args = parser.parse_args(
            [
                "experiment-reconcile",
                "--run",
                str(self.source),
                "--strategy",
                "midpoint-ownership",
                "--output-root",
                str(self.output),
            ]
        )
        with patch("builtins.print"):
            self.assertEqual(dispatch(args), 0)
        self.assertEqual(len(list((self.output / "runs").iterdir())), 1)
        for option in ("--reference", "--audio", "--model-path"):
            with self.subTest(option=option), patch("sys.stderr"), self.assertRaises(SystemExit):
                parser.parse_args(
                    [
                        "experiment-reconcile",
                        "--run",
                        str(self.source),
                        "--strategy",
                        "midpoint-ownership",
                        option,
                        "never",
                    ]
                )


if __name__ == "__main__":
    unittest.main()
