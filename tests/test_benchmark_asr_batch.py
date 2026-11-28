import argparse
import copy
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from benchmarks.artifacts import read_json, sha256_file, write_json
from benchmarks.asr_batch import (
    CONDITIONS,
    _binding,
    _printed_run,
    add_commands,
    docker_command,
    execute_batch,
    plan_batch,
    validate_binding,
    validate_plan,
)


class ASRBatchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.sample = self.root / "samples" / "scene-01"
        self.audio = self.sample / "inference" / "asr" / "audio.wav"
        self.audio.parent.mkdir(parents=True)
        self.audio.write_bytes(b"selected original PCM")
        self.origin = self.audio.with_name("audio-origin.json")
        write_json(
            self.origin,
            {
                "schema_version": 1,
                "kind": "run",
                "input": {"sha256": "media", "selected_stream_index": 2},
                "audio": {"sha256": sha256_file(self.audio), "source_offset_seconds": 100},
            },
        )
        self.reference = self.sample / "references" / "en.v1.json"
        write_json(
            self.reference,
            {
                "schema_version": 1,
                "kind": "reference",
                "language": "en",
                "quality_tier": "unverified_embedded",
                "segments": [],
                "input_identity": {"audio_sha256": sha256_file(self.audio)},
            },
        )
        write_json(
            self.sample / "manifest.json",
            {
                "schema_version": 1,
                "kind": "dataset_sample",
                "sample_id": "scene-01",
                "split": "development",
                "status": "complete",
                "selection": {"start_seconds": 100},
                "artifacts": {
                    "audio": {"path": "inference/asr/audio.wav", "sha256": sha256_file(self.audio)},
                    "audio_origin": {
                        "path": "inference/asr/audio-origin.json",
                        "sha256": sha256_file(self.origin),
                    },
                },
            },
        )
        self.selection_path = self.root / "selection.json"
        self.selection = {
            "schema_version": 1,
            "kind": "asr_selection",
            "samples": [
                {
                    "sample_id": "scene-01",
                    "title": "Development",
                    "split": "development",
                    "sample_directory": str(self.sample),
                    "reference_path": str(self.reference),
                },
                {"sample_id": "holdout-01", "title": "Holdout", "split": "holdout"},
            ],
        }
        write_json(self.selection_path, self.selection)
        self.runs = self.root / "historical"
        (self.runs / "runs").mkdir(parents=True)
        self.cache = self.root / "torch-cache"
        self.cache.mkdir()
        (self.root / "benchmarks").mkdir()
        models = {}
        for backend in ("whisper", "parakeet", "qwen-asr"):
            directory = self.root / "models" / backend
            directory.mkdir(parents=True)
            weight = directory / "weights.bin"
            weight.write_bytes(backend.encode())
            write_json(
                directory / "benchmark-model.json",
                {
                    "schema_version": 1,
                    "repository": backend,
                    "revision": "revision-1",
                    "files": {
                        "weights.bin": {
                            "sha256": sha256_file(weight),
                            "size_bytes": weight.stat().st_size,
                        }
                    },
                },
            )
            models[backend] = {
                "image": backend,
                "image_id": "sha256:" + "f" * 64,
                "model_path": str(directory),
            }
        self.config_path = self.root / "config.json"
        self.config = {
            "schema_version": 1,
            "kind": "asr_batch_configuration",
            "models": models,
            "run_roots": [str(self.runs)],
            "output_root": str(self.root / "data" / "benchmarks" / "outputs"),
            "torch_cache": str(self.cache),
            "code_root": str(self.root),
        }
        write_json(self.config_path, self.config)
        self.plan_path = self.root / "plan.json"
        self.state_path = self.root / "state.json"

    def plan(self):
        return plan_batch(self.selection_path, self.config_path, self.plan_path)

    def make_run(self, job, directory=None, *, status="complete"):
        directory = directory or self.runs / "runs" / job["job_id"]
        directory.mkdir(parents=True)
        manifest = {
            "schema_version": 1,
            "kind": "run",
            "run_id": directory.name,
            "status": status,
            "mode": "experiment-asr",
            "input": {"sha256": job["inference"]["audio_sha256"]},
            "origin": {"media_identity": job["inference"]["media_identity"]},
            "configuration": copy.deepcopy(job["configuration"]),
            "models": {job["configuration"]["backend"]: job["model"]["identity"]},
            "artifacts": {"transcript": "transcript.json"},
        }
        write_json(directory / "manifest.json", manifest)
        write_json(
            directory / "transcript.json",
            {
                "schema_version": 1,
                "kind": "transcript",
                "language": "en",
                "input_provenance": "asr_experimental",
                "input_identity": manifest["input"],
                "segments": [],
                "text": "A generated hypothesis",
            },
        )
        return directory

    def test_plan_has_exact_conditions_and_excludes_holdout(self):
        plan = self.plan()
        self.assertEqual([j["condition"] for j in plan["jobs"]], list(CONDITIONS))
        self.assertEqual(len({j["job_id"] for j in plan["jobs"]}), 5)
        self.assertEqual(plan["reserved_holdout"][0]["sample_id"], "holdout-01")
        self.assertEqual(
            plan["evaluation"]["samples"]["scene-01"]["reference_quality_tier"],
            "unverified_embedded",
        )
        self.assertNotIn("reference", str(plan["jobs"]))
        with self.assertRaises(FileExistsError):
            self.plan()

    def test_preview_binds_exact_success_and_never_invokes_executor(self):
        initial = self.plan()
        historical = self.make_run(initial["jobs"][1])
        self.plan_path.unlink()
        plan = self.plan()
        with patch("benchmarks.asr_batch._docker_execute", side_effect=AssertionError("GPU")):
            state = execute_batch(self.plan_path, self.state_path)
        completed = [row for row in state["jobs"].values() if row["status"] == "complete"]
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]["run_dir"], str(historical))
        self.assertEqual(completed[0]["run_id"], plan["jobs"][1]["job_id"])
        self.assertIsNone(completed[0]["actual_image_id"])

    def test_sequential_execution_and_resume_skip_successes(self):
        self.plan()
        calls = []

        def execute(plan, job, attempt):
            calls.append(job["job_id"])
            return self.make_run(
                job, Path(attempt["directory"]) / "output" / "runs" / "exact-printed-id"
            )

        first = execute_batch(self.plan_path, self.state_path, execute=True, executor=execute)
        self.assertEqual(len(calls), 5)
        self.assertTrue(all(row["status"] == "complete" for row in first["jobs"].values()))
        execute_batch(
            self.plan_path,
            self.state_path,
            execute=True,
            executor=lambda *args: self.fail("must reuse successful binding"),
        )
        self.assertEqual(len(calls), 5)

    def test_new_job_limit_skips_reuses_and_resumes_without_repeating_successes(self):
        initial = self.plan()
        for index in (1, 4):
            self.make_run(initial["jobs"][index])
        self.plan_path.unlink()
        plan = self.plan()
        calls = []

        def execute(plan, job, attempt):
            calls.append(job["job_id"])
            return self.make_run(job, Path(attempt["directory"]) / "output" / "runs" / "bounded")

        for expected_calls in (1, 2, 3):
            state = execute_batch(
                self.plan_path,
                self.state_path,
                execute=True,
                max_new_jobs=1,
                executor=execute,
            )
            self.assertEqual(len(calls), expected_calls)
            self.assertEqual(len(state["jobs"]), 5)
            completed = [row for row in state["jobs"].values() if row["status"] == "complete"]
            self.assertEqual(len(completed), expected_calls + 2)
            for index in (1, 4):
                row = state["jobs"][plan["jobs"][index]["job_id"]]
                self.assertEqual(row["operation"], "reused")
                self.assertEqual(row["attempts"], [])
        self.assertEqual(len(set(calls)), 3)
        execute_batch(
            self.plan_path,
            self.state_path,
            execute=True,
            max_new_jobs=1,
            executor=lambda *args: self.fail("completed jobs must not run again"),
        )

    def test_new_job_limit_counts_cpu_replay_and_leaves_later_inference_pending(self):
        initial = self.plan()
        for index in range(3):
            self.make_run(initial["jobs"][index])
        raw = copy.deepcopy(initial["jobs"][3])
        raw["configuration"]["reconciliation_strategy"] = "timestamp-iou"
        self.make_run(raw)
        self.plan_path.unlink()
        plan = self.plan()

        def replay(source, *, strategy, output_root):
            self.assertEqual(strategy, "midpoint-ownership")
            return self.make_run(plan["jobs"][3], output_root / "runs" / "cpu-replay")

        with patch("benchmarks.replay.replay_reconciliation", side_effect=replay) as replay_mock:
            state = execute_batch(
                self.plan_path,
                self.state_path,
                execute=True,
                max_new_jobs=1,
                executor=lambda *args: self.fail("replay consumes the only new-work slot"),
            )
        replay_mock.assert_called_once()
        self.assertEqual(state["jobs"][plan["jobs"][3]["job_id"]]["operation"], "replayed")
        self.assertEqual(state["jobs"][plan["jobs"][4]["job_id"]]["status"], "pending")

    def test_invalid_new_job_limits_are_rejected_before_state_creation(self):
        self.plan()
        for value in (True, False, 0, -1, 1.5, "1"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "positive integer"):
                execute_batch(self.plan_path, self.state_path, execute=True, max_new_jobs=value)
            self.assertFalse(self.state_path.exists())

    def test_new_job_limit_cli_requires_a_positive_integer(self):
        parser = argparse.ArgumentParser()
        add_commands(parser.add_subparsers(dest="command", required=True))
        arguments = ["asr-batch-run", "--plan", "plan.json", "--state", "state.json"]
        self.assertIsNone(parser.parse_args(arguments).max_new_jobs)
        self.assertEqual(parser.parse_args([*arguments, "--max-new-jobs", "1"]).max_new_jobs, 1)
        for value in ("0", "-1", "1.5", "invalid"):
            with self.subTest(value=value), patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    parser.parse_args([*arguments, "--max-new-jobs", value])
                self.assertEqual(raised.exception.code, 2)

    def test_preview_with_limit_binds_reuses_without_starting_new_work(self):
        initial = self.plan()
        self.make_run(initial["jobs"][-1])
        self.plan_path.unlink()
        plan = self.plan()
        state = execute_batch(
            self.plan_path,
            self.state_path,
            max_new_jobs=1,
            executor=lambda *args: self.fail("preview cannot execute"),
        )
        self.assertEqual(state["jobs"][plan["jobs"][-1]["job_id"]]["status"], "complete")
        self.assertTrue(all(not row["attempts"] for row in state["jobs"].values()))

    def test_failed_bounded_attempt_stops_new_work_but_binds_later_reuse(self):
        initial = self.plan()
        self.make_run(initial["jobs"][-1])
        self.plan_path.unlink()
        plan = self.plan()
        failed = Mock(side_effect=ValueError("backend unavailable"))
        state = execute_batch(
            self.plan_path,
            self.state_path,
            execute=True,
            max_new_jobs=1,
            executor=failed,
        )
        failed.assert_called_once()
        self.assertEqual(state["jobs"][plan["jobs"][0]["job_id"]]["status"], "failed")
        self.assertEqual(state["jobs"][plan["jobs"][-1]["job_id"]]["status"], "complete")
        self.assertEqual(len(state["jobs"]), 5)

    def test_failed_attempt_preserved_and_resumed(self):
        self.plan()
        with patch(
            "benchmarks.asr_batch._docker_execute", side_effect=ValueError("backend unavailable")
        ):
            failed = execute_batch(self.plan_path, self.state_path, execute=True)
        row = next(iter(failed["jobs"].values()))
        self.assertEqual(row["status"], "failed")
        self.assertTrue(Path(row["attempts"][0]["directory"]).is_dir())

        def execute(plan, job, attempt):
            return self.make_run(job, Path(attempt["directory"]) / "output" / "runs" / "retry")

        resumed = execute_batch(self.plan_path, self.state_path, execute=True, executor=execute)
        self.assertTrue(all(row["status"] == "complete" for row in resumed["jobs"].values()))
        self.assertEqual(len(next(iter(resumed["jobs"].values()))["attempts"]), 2)

    def test_run_binding_rejects_changed_model_configuration_and_transcript(self):
        job = self.plan()["jobs"][1]
        directory = self.make_run(job)
        binding = _binding(directory, operation="reused")
        validate_binding(job, binding)
        changed_job = copy.deepcopy(job)
        changed_job["configuration"]["overlap_seconds"] = 5
        with self.assertRaises(ValueError):
            validate_binding(changed_job, binding)
        changed_job = copy.deepcopy(job)
        changed_job["model"]["identity"]["files"]["weights.bin"]["sha256"] = "other"
        with self.assertRaises(ValueError):
            validate_binding(changed_job, binding)
        (directory / "transcript.json").write_text("changed")
        with self.assertRaises(ValueError):
            validate_binding(job, binding)

    def test_historical_defaults_are_compatible_without_reconciliation_key(self):
        job = self.plan()["jobs"][1]
        directory = self.make_run(job)
        manifest = read_json(directory / "manifest.json")
        del manifest["configuration"]["reconciliation_strategy"]
        manifest["configuration"]["model_path"] = "/old/container/path"
        write_json(directory / "manifest.json", manifest)
        validate_binding(job, _binding(directory, operation="reused"))

    def test_raw_overlap_is_planned_as_cpu_replay_without_loading(self):
        initial = self.plan()
        raw = copy.deepcopy(initial["jobs"][3])
        raw["configuration"]["reconciliation_strategy"] = "timestamp-iou"
        self.make_run(raw)
        self.plan_path.unlink()
        plan = self.plan()
        self.assertEqual(plan["jobs"][3]["reuse"]["operation"], "replay_required")
        state = execute_batch(self.plan_path, self.state_path)
        self.assertEqual(state["jobs"][plan["jobs"][3]["job_id"]]["status"], "pending")

    def test_docker_command_is_offline_guarded_exact_image_and_reference_isolated(self):
        plan = self.plan()
        command = docker_command(plan, plan["jobs"][0], self.root / "output", "owned-container")
        self.assertIn("--network", command)
        self.assertEqual(command[command.index("--network") + 1], "none")
        self.assertIn("--memory=16g", command)
        self.assertIn("--memory-swap=16g", command)
        self.assertNotIn("--pid=host", command)
        self.assertFalse(
            any(argument == "--pid" or argument.startswith("--pid=") for argument in command)
        )
        self.assertIn("SIMPLESUBGEN_BENCHMARK_PRIVATE_PID=1", command)
        self.assertIn("sha256:" + "f" * 64, command)
        self.assertIn("/app/.venv/bin/python", command)
        self.assertNotIn(str(self.sample), command)
        self.assertNotIn(str(self.reference), " ".join(command))
        mounts = [command[i + 1] for i, item in enumerate(command) if item == "--mount"]
        self.assertIn(f"type=bind,src={self.audio},dst=/input/audio.wav,readonly", mounts)
        self.assertFalse(any("dst=/input," in item for item in mounts))

    def test_whisper_command_supplies_configuration_workarounds_and_readonly_torch_cache(self):
        plan = self.plan()
        command = docker_command(plan, plan["jobs"][0], self.root / "output", "whisper-control")
        environment = [command[i + 1] for i, item in enumerate(command) if item == "-e"]
        for required in (
            "TARGET_LANGUAGES=en,bg",
            "PREFERRED_AUDIO_LANGUAGE=en,fr,it,es,ja,de",
            "TORCH_HOME=/torch-cache",
            "HF_HUB_OFFLINE=1",
            "TRANSFORMERS_OFFLINE=1",
        ):
            self.assertEqual(environment.count(required), 1)
        mounts = [command[i + 1] for i, item in enumerate(command) if item == "--mount"]
        self.assertIn(f"type=bind,src={self.cache},dst=/torch-cache,readonly", mounts)

    def test_plan_and_resume_refuse_tampering_and_holdout_title_leakage(self):
        self.selection["samples"][1]["title"] = "Development"
        write_json(self.selection_path, self.selection)
        with self.assertRaises(ValueError):
            self.plan()
        self.selection["samples"][1]["title"] = "Holdout"
        write_json(self.selection_path, self.selection)
        plan = self.plan()
        plan["jobs"][0]["configuration"]["language"] = "de"
        write_json(self.plan_path, plan)
        with self.assertRaises(ValueError):
            validate_plan(self.plan_path)

    def test_references_in_asr_directory_and_changed_input_are_rejected(self):
        (self.audio.parent / "reference.json").write_text("secret")
        with self.assertRaises(ValueError):
            self.plan()
        (self.audio.parent / "reference.json").unlink()
        self.plan()
        self.audio.write_bytes(b"modified")
        with self.assertRaises(ValueError):
            execute_batch(
                self.plan_path,
                self.state_path,
                execute=True,
                executor=lambda *args: self.fail("changed input"),
            )

    def test_unresolved_running_attempt_blocks_unsafe_repeat(self):
        plan = self.plan()
        state = execute_batch(self.plan_path, self.state_path)
        state["jobs"][plan["jobs"][0]["job_id"]].update(
            status="running",
            attempts=[
                {
                    "directory": str(self.root / "interrupted"),
                    "container_name": "inspect-this-container",
                }
            ],
        )
        write_json(self.state_path, state)
        with self.assertRaisesRegex(ValueError, "inspect-this-container"):
            execute_batch(self.plan_path, self.state_path, execute=True)

    def test_printed_run_parser_never_uses_latest_directory(self):
        self.assertEqual(
            _printed_run("Run: /output/runs/exact-id\nStatus: complete\n", self.root),
            self.root / "runs" / "exact-id",
        )
        for output in (
            "",
            "Run: /output/runs/../../escape",
            "Run: /output/runs/a\nRun: /output/runs/b",
        ):
            with self.assertRaises(ValueError):
                _printed_run(output, self.root)

    def test_reference_lineage_and_quality_tier_must_match_selection(self):
        reference = read_json(self.reference)
        reference["input_identity"]["audio_sha256"] = "another sample"
        write_json(self.reference, reference)
        with self.assertRaisesRegex(ValueError, "exact sample audio"):
            self.plan()
        reference["input_identity"]["audio_sha256"] = sha256_file(self.audio)
        write_json(self.reference, reference)
        self.selection["samples"][0]["reference_quality_tier"] = "verified_verbatim"
        write_json(self.selection_path, self.selection)
        with self.assertRaisesRegex(ValueError, "tier differs"):
            self.plan()

    def test_guards_reject_nonfinite_boolean_or_weakened_values(self):
        for value in (True, -1, 4096):
            self.config["guards"] = {"min_available_ram_mib": value}
            write_json(self.config_path, self.config)
            with self.assertRaises(ValueError):
                self.plan()

    def test_shared_execution_lock_prevents_parallel_batches(self):
        import fcntl

        plan = self.plan()
        lock_path = Path(plan["code_root"]) / "data" / "benchmarks" / ".asr-batch.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(ValueError, "execution lock"):
                execute_batch(self.plan_path, self.state_path, execute=True)

    def test_snapshot_symlinks_mount_resolved_files_without_copying_weights(self):
        model = Path(self.config["models"]["whisper"]["model_path"])
        weight = model / "weights.bin"
        blob = self.root / "blob"
        weight.rename(blob)
        weight.symlink_to(blob)
        plan = self.plan()
        command = docker_command(plan, plan["jobs"][0], self.root / "output", "isolated")
        mounts = [command[i + 1] for i, item in enumerate(command) if item == "--mount"]
        self.assertIn(f"type=bind,src={blob},dst=/model/weights.bin,readonly", mounts)
        self.assertFalse(
            any(item.startswith(f"type=bind,src={model},dst=/model,") for item in mounts)
        )

    def test_model_in_host_cache_hashes_assets_and_skips_only_internal_cache(self):
        original = Path(self.config["models"]["whisper"]["model_path"])
        cached = self.root / ".cache" / "huggingface" / "snapshot"
        cached.parent.mkdir(parents=True)
        original.rename(cached)
        (cached / ".cache").mkdir()
        (cached / ".cache" / "download-lock").write_text("Auxiliary cache entry")
        self.config["models"]["whisper"]["model_path"] = str(cached)
        write_json(self.config_path, self.config)
        model = self.plan()["jobs"][0]["model"]
        self.assertEqual(set(model["identity"]["files"]), {"weights.bin"})

    def test_host_source_snapshot_is_distinct_from_runtime_provenance(self):
        source = self.root / "config" / "defaults.py"
        source.parent.mkdir()
        source.write_text("Host configuration differs from the image")
        plan = self.plan()
        self.assertEqual(plan["code_sha256"]["config/defaults.py"], sha256_file(source))
        self.assertIn("Orchestrator host source snapshot", plan["code_sha256_note"])
        self.assertNotIn("v1_runtime", plan["jobs"][0]["model"]["identity"])

    def test_documentation_files_do_not_prevent_runtime_equivalent_reuse(self):
        job = self.plan()["jobs"][0]
        directory = self.make_run(job)
        manifest = read_json(directory / "manifest.json")
        manifest["models"]["whisper"]["files"]["README.md"] = {
            "sha256": "documentation",
            "size_bytes": 10,
        }
        write_json(directory / "manifest.json", manifest)
        validate_binding(job, _binding(directory, operation="reused"))

    def test_known_holdout_titles_cannot_be_relabelled_development(self):
        for title in ("Black Mirror", "Rick and Morty"):
            self.selection["samples"][0]["title"] = title
            write_json(self.selection_path, self.selection)
            with self.assertRaisesRegex(ValueError, "holdout titles"):
                self.plan()

    def test_output_storage_cannot_escape_application_or_enter_sample(self):
        for output in (self.root / "external", self.audio.parent):
            self.config["output_root"] = str(output)
            write_json(self.config_path, self.config)
            with self.assertRaises(ValueError):
                self.plan()

    def test_model_changes_before_execution_are_rejected_without_inference(self):
        self.plan()
        model = Path(self.config["models"]["whisper"]["model_path"])
        (model / "weights.bin").write_bytes(b"replacement weights")
        with self.assertRaisesRegex(ValueError, "Model files differ"):
            execute_batch(
                self.plan_path,
                self.state_path,
                execute=True,
                executor=lambda *args: self.fail("changed model"),
            )

    def test_private_pid_gpu_telemetry_keeps_guards_and_application_ram(self):
        from benchmarks.telemetry import PRIVATE_PID_ENV, supervise

        process = Mock()
        process.poll.side_effect = [None, 0]
        device = Mock(return_value={"stdout": "3000, 9000\n", "error": None})
        with (
            patch.dict(os.environ, {PRIVATE_PID_ENV: "1"}),
            patch.multiple(
                "benchmarks.telemetry",
                process_tree=Mock(return_value={123}),
                tree_rss_bytes=Mock(return_value=123456),
                available_ram_bytes=Mock(return_value=16 * 1024**3),
                directory_bytes=Mock(return_value=0),
                command=device,
            ),
            patch("benchmarks.telemetry.shutil.disk_usage", return_value=Mock(free=100 * 1024**3)),
            patch("benchmarks.telemetry.time.sleep"),
        ):
            result = supervise(
                process, self.root, min_available_ram_mib=8192, min_free_vram_mib=2048
            )
        self.assertIsNone(result["peak_process_gpu_memory_mib"])
        self.assertIn("Private PID namespace", result["process_gpu_memory_error"])
        self.assertEqual(result["peak_device_used_memory_mib"], 3000)
        self.assertEqual(result["minimum_device_free_memory_mib"], 9000)
        self.assertEqual(result["peak_process_tree_rss_bytes"], 123456)
        self.assertEqual(result["minimum_host_available_ram_bytes"], 16 * 1024**3)
        self.assertIsNone(result["guard_error"])
        self.assertEqual(device.call_count, 1)
        self.assertIn("--query-gpu=memory.used,memory.free", device.call_args.args[0])

    def test_private_pid_gpu_reserve_still_stops_benchmark(self):
        from benchmarks.telemetry import PRIVATE_PID_ENV, supervise

        process = Mock()
        process.poll.return_value = None
        stopped = Mock()
        with (
            patch.dict(os.environ, {PRIVATE_PID_ENV: "1"}),
            patch.multiple(
                "benchmarks.telemetry",
                process_tree=Mock(return_value={123}),
                tree_rss_bytes=Mock(return_value=123456),
                available_ram_bytes=Mock(return_value=16 * 1024**3),
                directory_bytes=Mock(return_value=0),
                stop_process=stopped,
                command=Mock(return_value={"stdout": "11000, 1000\n", "error": None}),
            ),
            patch("benchmarks.telemetry.shutil.disk_usage", return_value=Mock(free=100 * 1024**3)),
        ):
            result = supervise(
                process, self.root, min_available_ram_mib=8192, min_free_vram_mib=2048
            )
        stopped.assert_called_once_with(process)
        self.assertEqual(result["guard_error"], "GPU free memory crossed the configured reserve")
        self.assertIsNone(result["peak_process_gpu_memory_mib"])
        self.assertIn("Private PID namespace", result["process_gpu_memory_error"])

    def test_lightweight_import(self):
        result = subprocess.run(
            [
                "python",
                "-c",
                (
                    "import sys; import benchmarks.asr_batch; "
                    "assert not any(k in sys.modules for k in ['torch','transformers','nemo'])"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
