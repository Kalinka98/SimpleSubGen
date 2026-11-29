"""Controlled, reference-isolated CPU analysis and command contracts."""

import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.__main__ import main
from benchmarks.artifacts import read_json, sha256_file, write_json
from benchmarks.asr_batch import DEFAULTS
from benchmarks.asr_batch import _digest as batch_digest
from benchmarks.cross_model_reports import (
    CONDITIONS,
    _digest,
    _raw_phrase_matches,
    analyze_inputs,
    prepare_inputs,
)


def controlled_batch(root):
    """Four exact ASR runs; deliberately nonexistent audio and model paths."""
    sample_id, audio_sha, media_sha, origin_sha = "scene-01", "a" * 64, "b" * 64, "c" * 64
    historical = root / "historical"
    historical.mkdir()
    forbidden = root / "references" / "corrected.v99.json"
    write_json(forbidden, {"schema_version": 1, "canary": "SYNTHETIC EVALUATOR SENTINEL"})
    manual = root / "manual" / "corrections.json"
    write_json(manual, {"schema_version": 1, "canary": "SYNTHETIC MANUAL SENTINEL"})
    review = root / "reviews" / "review.json"
    write_json(review, {"schema_version": 1, "canary": "SYNTHETIC REVIEW SENTINEL"})
    plan = {
        "schema_version": 1,
        "kind": "asr_batch_plan",
        "jobs": [],
        "evaluation": {"reference_path": str(forbidden), "manual": str(manual)},
        "reserved_holdout": [],
    }
    state = {"schema_version": 1, "kind": "asr_batch_state", "jobs": {}}
    texts = {
        "whisper-v1": "We can't see Helly.",
        "parakeet-control": "We cannot see Heli.",
        "parakeet-silence-midpoint": "We cannot see Helly.",
        "qwen-asr-control": "We can not see Helly.",
    }
    for index, condition in enumerate(CONDITIONS):
        backend = (
            "whisper"
            if condition == "whisper-v1"
            else "qwen-asr"
            if condition == "qwen-asr-control"
            else "parakeet"
        )
        job_id, run_id = f"job-{index}", f"run-{index}"
        run = historical / run_id
        run.mkdir()
        configuration = {**DEFAULTS, "backend": backend, "source_offset": 100.0}
        if condition == "parakeet-silence-midpoint":
            configuration.update(
                chunk_strategy="silence",
                overlap_seconds=5.0,
                reconciliation_strategy="midpoint-ownership",
            )
        model = {
            "backend": backend,
            "repository": f"fixture/{backend}",
            "revision": "d" * 40,
            "files": {"weights.bin": {"sha256": "e" * 64, "size_bytes": 10}},
            "asset_manifest_sha256": None,
        }
        job = {
            "job_id": job_id,
            "sample_id": sample_id,
            "title": "Development Fixture",
            "split": "development",
            "condition": condition,
            "inference": {
                "audio_path": str(root / "unmounted" / "audio.wav"),
                "audio_sha256": audio_sha,
                "origin_path": str(root / "unmounted" / "audio-origin.json"),
                "origin_sha256": origin_sha,
                "source_offset_seconds": 100.0,
                "media_identity": {"sha256": media_sha, "selected_stream_index": 2},
                "reference_path": str(forbidden),
            },
            "configuration": configuration,
            "model": {
                "image": f"fixture:{backend}",
                "image_id": "sha256:" + "f" * 64,
                "model_path": str(root / "unmounted" / backend),
                "identity": model,
                "evaluation_path": str(review),
            },
            "evaluation": {"reference_path": str(forbidden)},
        }
        text = texts[condition]
        segments = [{"start": 0, "end": 4, "text": text}]
        document = {
            "schema_version": 1,
            "kind": "transcript",
            "input_provenance": "asr_v1" if backend == "whisper" else "asr_experimental",
            "language": "en",
            "input_identity": {"sha256": audio_sha},
            "media_identity": {"sha256": media_sha, "selected_stream_index": 2},
            "source_offset_seconds": 100.0,
            "text": text,
            "segments": segments,
            "native_evidence": {},
        }
        if backend == "whisper":
            document["raw"] = {"segments": copy.deepcopy(segments)}
        else:
            chunk = {
                "index": 0,
                "offset_seconds": 0,
                "duration_seconds": 30,
                "result": {"text": text},
            }
            if backend == "parakeet":
                words = [
                    {"start": float(word_index), "end": word_index + 0.5, "word": word}
                    for word_index, word in enumerate(text.split())
                ]
                chunk["result"]["timestamp"] = {"word": words}
                document["native_evidence"]["word_timestamps"] = [
                    {"start": word["start"], "end": word["end"], "text": word["word"]}
                    for word in words
                ]
                if condition == "parakeet-silence-midpoint":
                    document["native_evidence"]["overlap_reconciliation"] = {
                        "strategy": "midpoint-ownership",
                        "ownership_decisions": [
                            {
                                "chunk_index": 0,
                                "native_record_index": word_index,
                                "selected": True,
                                "reason": "midpoint_owned_by_chunk",
                            }
                            for word_index in range(len(words))
                        ],
                    }
            document["raw"] = {"chunks": [chunk]}
        manifest = {
            "schema_version": 1,
            "kind": "run",
            "run_id": run_id,
            "mode": "experiment-asr",
            "status": "complete",
            "input": {"sha256": audio_sha},
            "origin": {
                "media_identity": copy.deepcopy(job["inference"]["media_identity"]),
                "manifest_sha256": origin_sha,
            },
            "configuration": copy.deepcopy(configuration),
            "models": {backend: copy.deepcopy(model)},
            "artifacts": {"transcript": "transcript.json"},
        }
        write_json(run / "transcript.json", document)
        write_json(run / "manifest.json", manifest)
        state["jobs"][job_id] = {
            "status": "complete",
            "run_dir": str(run),
            "run_id": run_id,
            "manifest_sha256": sha256_file(run / "manifest.json"),
            "transcript_sha256": sha256_file(run / "transcript.json"),
            "actual_image_id": "sha256:" + "f" * 64,
            "actual_image_id_reason": None,
            "attempts": [{"reference_path": str(forbidden)}],
        }
        plan["jobs"].append(job)
    plan["plan_id"] = batch_digest(plan)
    plan_path = historical / "plan.json"
    write_json(plan_path, plan)
    state.update(plan_id=plan["plan_id"], plan_sha256=sha256_file(plan_path))
    state_path = historical / "state.json"
    write_json(state_path, state)
    return plan_path, state_path


@contextlib.contextmanager
def guarded_reads():
    """Record actual Path.open reads and reject evaluator-like path components."""
    original, opened = Path.open, []

    def open_guard(path, mode="r", *args, **kwargs):
        if "r" in mode or "+" in mode:
            resolved = path.resolve()
            if {"references", "reviews", "manual"}.intersection(resolved.parts):
                raise AssertionError(f"Forbidden reference read: {resolved}")
            opened.append(resolved)
        return original(path, mode, *args, **kwargs)

    with patch.object(Path, "open", open_guard):
        yield opened


class CrossModelReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.plan, self.state = controlled_batch(self.root)
        self.inputs = self.root / "analysis-inputs.json"
        self.outputs = self.root / "outputs"

    def prepare(self):
        return prepare_inputs(self.plan, self.state, self.inputs)

    def test_preparation_strips_evaluator_metadata_and_reads_exact_run_files(self):
        with guarded_reads() as reads:
            payload = self.prepare()
        expected = {self.plan, self.state}
        for record in payload["records"]:
            run = Path(record["binding"]["run_dir"])
            expected.update((run / "manifest.json", run / "transcript.json"))
            self.assertNotIn("evaluation", record["job"])
            self.assertNotIn("reference_path", record["job"]["inference"])
            self.assertNotIn("evaluation_path", record["job"]["model"])
            self.assertNotIn("attempts", record["binding"])
        self.assertEqual(set(reads), expected)
        self.assertEqual(len(payload["records"]), 4)
        self.assertEqual(
            [record["job"]["condition"] for record in payload["records"]], list(CONDITIONS)
        )
        encoded = self.inputs.read_text()
        self.assertNotIn("SENTINEL", encoded)
        self.assertNotIn("corrected.v99", encoded)
        self.assertNotIn(str(self.plan), encoded)

    def test_analysis_uses_only_slim_manifest_and_pinned_hypotheses(self):
        payload = self.prepare()
        self.plan.unlink()
        self.state.unlink()
        for directory in ("references", "reviews", "manual"):
            for path in (self.root / directory).iterdir():
                path.unlink()
            (self.root / directory).rmdir()
        with guarded_reads() as reads:
            output = analyze_inputs(self.inputs, self.outputs)
        report = read_json(output / "report.json")
        expected = {self.inputs}
        for record in payload["records"]:
            run = Path(record["binding"]["run_dir"])
            expected.update((run / "manifest.json", run / "transcript.json"))
        self.assertEqual(set(report["accessed_input_files"]), {str(path) for path in expected})
        code_paths = {
            Path(__file__).resolve().parent.parent / "benchmarks" / name
            for name in report["implementation_sha256"]
        }
        original_reads = {path for path in reads if not path.is_relative_to(output)}
        self.assertEqual(original_reads, expected | code_paths)
        self.assertEqual(report["summary"]["statuses"], {"complete": 1})
        self.assertEqual(report["summary"]["hypotheses"], 4)
        self.assertEqual(report["summary"]["pairs"], 6)
        self.assertFalse(report["reference_isolation"]["reference_files_opened"])
        scene = report["samples"][0]
        for exported in scene["hypotheses"]:
            document = read_json(output / exported["path"])
            source = next(
                record
                for record in payload["records"]
                if record["job"]["condition"] == exported["label"]
            )
            self.assertEqual(document["hypothesis_id"], source["job"]["job_id"])
            self.assertEqual(document["source_identity"]["run_id"], source["binding"]["run_id"])
            self.assertEqual(
                document["source_identity"]["manifest_sha256"], source["binding"]["manifest_sha256"]
            )
            self.assertEqual(
                document["source_identity"]["transcript_sha256"],
                source["binding"]["transcript_sha256"],
            )

    def test_outputs_are_unique_and_pair_content_is_deterministic(self):
        self.prepare()
        first, second = (
            analyze_inputs(self.inputs, self.outputs),
            analyze_inputs(self.inputs, self.outputs),
        )
        self.assertNotEqual(first, second)
        left, right = read_json(first / "report.json"), read_json(second / "report.json")
        for previous, current in zip(left["samples"][0]["pairs"], right["samples"][0]["pairs"]):
            self.assertEqual(previous["sha256"], current["sha256"])
            self.assertEqual(
                read_json(first / previous["path"]), read_json(second / current["path"])
            )
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_mutated_input_set_is_rejected_before_run_reads(self):
        payload = self.prepare()
        payload["records"][0]["job"]["sample_id"] = "different-sample"
        write_json(self.inputs, payload)
        with guarded_reads() as reads, self.assertRaisesRegex(ValueError, "identity changed"):
            analyze_inputs(self.inputs, self.outputs)
        self.assertEqual(set(reads), {self.inputs})

    def test_holdout_is_rejected_before_opening_any_run(self):
        payload = self.prepare()
        for record in payload["records"]:
            record["job"]["title"] = "Black Mirror"
            record["job"]["split"] = "holdout"
        payload["input_set_id"] = _digest(
            {key: value for key, value in payload.items() if key != "input_set_id"}
        )
        write_json(self.inputs, payload)
        with guarded_reads() as reads, self.assertRaisesRegex(ValueError, "holdout"):
            analyze_inputs(self.inputs, self.outputs)
        self.assertEqual(set(reads), {self.inputs})

    def test_changed_transcript_is_preserved_as_failed_scene_not_silently_accepted(self):
        payload = self.prepare()
        run = Path(payload["records"][0]["binding"]["run_dir"])
        document = read_json(run / "transcript.json")
        document["text"] = "Altered bytes."
        write_json(run / "transcript.json", document)
        output = analyze_inputs(self.inputs, self.outputs)
        report = read_json(output / "report.json")
        self.assertEqual(report["samples"][0]["status"], "analysis_failed")
        self.assertIn("Bound transcript changed", report["samples"][0]["issues"][0])
        self.assertEqual(report["samples"][0]["hypotheses"], [])
        self.assertEqual(read_json(output / "manifest.json")["status"], "incomplete")

    def test_bounded_pair_status_and_full_evidence_are_preserved(self):
        from benchmarks.cross_model_alignment import align_pair

        self.prepare()

        def bounded(left, right):
            return align_pair(left, right, config={"max_cells": 1})

        with patch("benchmarks.cross_model_alignment.align_pair", bounded):
            output = analyze_inputs(self.inputs, self.outputs)
        report = read_json(output / "report.json")
        self.assertEqual(report["samples"][0]["status"], "bounded_unresolved")
        self.assertEqual(read_json(output / "manifest.json")["status"], "incomplete")
        self.assertEqual(len(report["samples"][0]["pairs"]), 6)
        for exported in report["samples"][0]["pairs"]:
            self.assertEqual(exported["status"], "bounded_unresolved")
            pair = read_json(output / exported["path"])
            self.assertEqual(pair["status"], "bounded_unresolved")
            self.assertEqual(pair["regions"][0]["relation"], "unresolved")
            self.assertTrue(pair["canonical_texts"]["left"])
            self.assertTrue(pair["canonical_texts"]["right"])

    def test_input_mutation_during_analysis_raises(self):
        from benchmarks.cross_model_alignment import align_pair

        payload = self.prepare()

        def mutate(left, right):
            document = copy.deepcopy(payload)
            document["source_batch"]["job_count"] += 1
            write_json(self.inputs, document)
            return align_pair(left, right)

        with (
            patch("benchmarks.cross_model_alignment.align_pair", mutate),
            self.assertRaisesRegex(ValueError, "changed during analysis"),
        ):
            analyze_inputs(self.inputs, self.outputs)

    def test_code_identity_mutation_during_analysis_raises(self):
        self.prepare()
        with (
            patch(
                "benchmarks.cross_model_reports._code_identity",
                side_effect=[{"implementation.py": "before"}, {"implementation.py": "after"}],
            ),
            self.assertRaisesRegex(ValueError, "changed during analysis"),
        ):
            analyze_inputs(self.inputs, self.outputs)

    def test_holdout_batch_preparation_opens_no_runs_or_state(self):
        document = read_json(self.plan)
        document["jobs"][0]["title"] = "Rick and Morty"
        document["jobs"][0]["split"] = "holdout"
        document["plan_id"] = batch_digest(
            {key: value for key, value in document.items() if key != "plan_id"}
        )
        write_json(self.plan, document)
        with guarded_reads() as reads, self.assertRaisesRegex(ValueError, "holdout"):
            self.prepare()
        self.assertEqual(set(reads), {self.plan})

    def test_rebound_candidate_with_wrong_audio_identity_is_not_accepted(self):
        payload = self.prepare()
        record = payload["records"][0]
        candidate = Path(record["binding"]["run_dir"]) / "transcript.json"
        document = read_json(candidate)
        document["input_identity"]["sha256"] = "9" * 64
        write_json(candidate, document)
        record["binding"]["transcript_sha256"] = sha256_file(candidate)
        payload["input_set_id"] = _digest(
            {key: value for key, value in payload.items() if key != "input_set_id"}
        )
        write_json(self.inputs, payload)
        output = analyze_inputs(self.inputs, self.outputs)
        report = read_json(output / "report.json")
        self.assertEqual(report["samples"][0]["status"], "analysis_failed")
        self.assertIn(
            "not a generated transcript for this audio", report["samples"][0]["issues"][0]
        )


class RawReconstructionTraceTests(unittest.TestCase):
    def hypothesis(self, repetitions=1):
        text = " ".join(["extra phrase"] * repetitions)
        units = [
            {
                "kind": "chunk_text",
                "unit_id": "raw-chunk",
                "text": text,
                "chunk_index": 0,
                "json_pointer": "/raw/chunks/0/result/text",
                "timing": {
                    "kind": "chunk_window",
                    "start_seconds": 0,
                    "end_seconds": 30,
                    "word_timestamps": None,
                },
            }
        ]
        cursor = 0
        for index, word in enumerate(text.split()):
            position = text.index(word, cursor)
            cursor = position + len(word)
            units.append(
                {
                    "kind": "native_word",
                    "unit_id": f"native-{index}",
                    "text": word,
                    "chunk_index": 0,
                    "json_pointer": f"/raw/chunks/0/result/timestamp/word/{index}/word",
                    "chunk_text_char_span": [position, cursor],
                    "timing": {
                        "kind": "native_word",
                        "start_seconds": float(index),
                        "end_seconds": index + 0.5,
                        "word_timestamps": [float(index), index + 0.5],
                    },
                    "selected": False,
                    "ownership_decision": {
                        "selected": False,
                        "reason": "midpoint_outside_chunk_ownership",
                    },
                }
            )
        return {"raw_units": units}

    def test_rejected_raw_alternative_keeps_native_and_ownership_provenance(self):
        result = _raw_phrase_matches(
            self.hypothesis(), ["extra", "phrase"], {"clip_start_seconds": 1, "clip_end_seconds": 3}
        )
        match = result["exact_phrase_matches"][0]
        self.assertEqual(match["text"], "extra phrase")
        self.assertEqual(match["char_span"], [0, 12])
        self.assertEqual(match["json_pointer"], "/raw/chunks/0/result/text")
        self.assertEqual(match["ownership_observation"], "all_matching_native_records_rejected")
        self.assertEqual([item["selected"] for item in match["native_records"]], [False, False])
        self.assertEqual(
            match["native_records"][0]["ownership_decision"]["reason"],
            "midpoint_outside_chunk_ownership",
        )
        self.assertNotIn("correct", match)

    def test_missing_literal_match_and_incompatible_window_make_no_error_claim(self):
        for phrase, bounds in (
            (["missing"], None),
            (["extra", "phrase"], {"clip_start_seconds": 40, "clip_end_seconds": 42}),
        ):
            with self.subTest(phrase=phrase, bounds=bounds):
                result = _raw_phrase_matches(self.hypothesis(), phrase, bounds)
                self.assertEqual(result["total_matches"], 0)
                self.assertIn("does not prove a recognition omission", result["limitations"])

    def test_repeated_raw_phrase_locations_are_counted_and_bounded(self):
        result = _raw_phrase_matches(self.hypothesis(12), ["extra", "phrase"], None)
        self.assertEqual(result["total_matches"], 12)
        self.assertEqual(len(result["exact_phrase_matches"]), 8)
        self.assertTrue(result["truncated"])
        self.assertEqual(
            result, _raw_phrase_matches(self.hypothesis(12), ["extra", "phrase"], None)
        )

    def test_complete_native_bounds_exclude_distant_repetition_inside_same_chunk(self):
        hypothesis = self.hypothesis(2)
        for unit, start in zip(hypothesis["raw_units"][1:], (1.0, 1.5, 5.0, 5.5)):
            unit["timing"].update(
                start_seconds=start, end_seconds=start + 0.2, word_timestamps=[start, start + 0.2]
            )
        distant = _raw_phrase_matches(
            hypothesis, ["extra"], {"clip_start_seconds": 28, "clip_end_seconds": 29}
        )
        self.assertEqual(distant["total_matches"], 0)
        nearby = _raw_phrase_matches(
            hypothesis, ["extra"], {"clip_start_seconds": 1, "clip_end_seconds": 2}
        )
        self.assertEqual(nearby["total_matches"], 1)
        self.assertEqual(nearby["exact_phrase_matches"][0]["char_span"], [0, 5])

    def test_coarse_chunk_only_lookup_keeps_uncertainty_without_word_timestamps(self):
        hypothesis = self.hypothesis(2)
        hypothesis["raw_units"] = hypothesis["raw_units"][:1]
        result = _raw_phrase_matches(
            hypothesis, ["extra"], {"clip_start_seconds": 28, "clip_end_seconds": 29}
        )
        self.assertEqual(result["total_matches"], 2)
        for match in result["exact_phrase_matches"]:
            self.assertEqual(match["native_records"], [])
            self.assertEqual(match["timing"]["kind"], "chunk_window")
            self.assertEqual(match["timing"]["start_seconds"], 0)
            self.assertEqual(match["timing"]["end_seconds"], 30)
            self.assertIsNone(match["timing"]["word_timestamps"])

    def test_partial_native_phrase_coverage_does_not_constrain_untimed_remainder(self):
        hypothesis = self.hypothesis()
        hypothesis["raw_units"] = hypothesis["raw_units"][:2]
        result = _raw_phrase_matches(
            hypothesis, ["extra", "phrase"], {"clip_start_seconds": 28, "clip_end_seconds": 29}
        )
        self.assertEqual(result["total_matches"], 1)
        self.assertEqual(result["exact_phrase_matches"][0]["timing"]["kind"], "chunk_window")


class CrossModelCLITests(unittest.TestCase):
    def test_prepare_dispatch_binds_all_explicit_paths(self):
        stdout = io.StringIO()
        with (
            patch("benchmarks.cross_model_reports.prepare_inputs") as prepare,
            contextlib.redirect_stdout(stdout),
        ):
            result = main(
                [
                    "asr-alignment-prepare",
                    "--plan",
                    "/frozen/plan.json",
                    "--state",
                    "/frozen/state.json",
                    "--output",
                    "/new/inputs.json",
                ]
            )
        self.assertEqual(result, 0)
        prepare.assert_called_once_with(
            Path("/frozen/plan.json"), Path("/frozen/state.json"), Path("/new/inputs.json")
        )
        self.assertIn("Reference-free analysis inputs:", stdout.getvalue())

    def test_alignment_dispatch_propagates_sample_selection_and_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            for status, expected in (
                ("complete", 0),
                ("analysis_failed", 1),
                ("bounded_unresolved", 1),
            ):
                with self.subTest(status=status):
                    write_json(
                        output / "report.json",
                        {"schema_version": 1, "samples": [{"status": status}]},
                    )
                    with (
                        patch(
                            "benchmarks.cross_model_reports.analyze_inputs", return_value=output
                        ) as analyze,
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        result = main(
                            [
                                "asr-align",
                                "--inputs",
                                "/frozen/inputs.json",
                                "--output-root",
                                "/new/analyses",
                                "--sample-id",
                                "scene-01",
                                "--sample-id",
                                "scene-02",
                            ]
                        )
                    self.assertEqual(result, expected)
                    analyze.assert_called_once_with(
                        Path("/frozen/inputs.json"), Path("/new/analyses"), ["scene-01", "scene-02"]
                    )

    def test_cli_errors_are_nonzero_without_claiming_an_export(self):
        for command, patched, arguments in (
            (
                "asr-alignment-prepare",
                "prepare_inputs",
                [
                    "--plan",
                    "/frozen/plan.json",
                    "--state",
                    "/frozen/state.json",
                    "--output",
                    "/new/inputs.json",
                ],
            ),
            (
                "asr-align",
                "analyze_inputs",
                ["--inputs", "/frozen/inputs.json", "--output-root", "/new/analyses"],
            ),
        ):
            with self.subTest(command=command):
                stdout, stderr = io.StringIO(), io.StringIO()
                with (
                    patch(
                        f"benchmarks.cross_model_reports.{patched}",
                        side_effect=ValueError("identity mismatch"),
                    ),
                    contextlib.redirect_stdout(stdout),
                    contextlib.redirect_stderr(stderr),
                ):
                    result = main([command, *arguments])
                self.assertEqual(result, 2)
                self.assertIn("identity mismatch", stderr.getvalue())
                self.assertEqual(stdout.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
