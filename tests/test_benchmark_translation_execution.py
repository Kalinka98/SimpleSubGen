import copy
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.artifacts import file_identity, read_json, sha256_file, write_json
from benchmarks.translation_execution import (
    _execute,
    _prepared_job,
    _run_directory,
    _validate_receipt,
    adopt_completed_run,
    bind_run,
    initialize_execution,
    run_execution,
)
from benchmarks.translation_preparation import _command


class TranslationExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.plan_path = self.root / "prepared" / "report.json"
        self.output = self.root / "new"
        self.source = self.plan_path.parent / "inference-inputs" / "synthetic" / "transcript.json"
        self.frozen = self.source.with_name("units.sentences.json")
        canonical = "No, no. I won't leave."
        write_json(
            self.source,
            {
                "schema_version": 1,
                "kind": "transcript",
                "language": "en",
                "input_provenance": "manually_corrected",
                "sample_id": "synthetic",
                "source_quality_tier": "human_reviewed_subtitle",
                "source_identity": {
                    "sha256": "a" * 64,
                    "size_bytes": 123,
                    "sample_id": "synthetic",
                },
                "segments": [{"start": 0, "end": 2, "text": canonical}],
                "canonical_text": canonical,
                "text": canonical,
            },
        )
        units = []
        for index, (start, end) in enumerate(((0, 8), (8, len(canonical)))):
            units.append(
                {
                    "unit_id": f"sentence-{index}",
                    "source_ids": ["cue-0"],
                    "source_indices": [0],
                    "text": canonical[start:end],
                    "start": index,
                    "end": index + 1,
                    "owned_char_span": [start, end],
                    "source_spans": [],
                    "strategy": "sentences",
                }
            )
        write_json(
            self.frozen,
            {
                "schema_version": 1,
                "kind": "frozen_translation_units",
                "language": "en",
                "transcript_sha256": sha256_file(self.source),
                "source_sha256": "a" * 64,
                "strategy": "sentences",
                "reconstruction_version": "synthetic-v1",
                "configuration": {
                    "max_chars": 1200,
                    "max_seconds": 45.0,
                    "gap_seconds": 1.5,
                    "context_units": 1,
                },
                "canonical_text": canonical,
                "units": units,
            },
        )
        models = {
            backend: {
                "model_path": str(self.root / "models" / backend),
                "entrypoint": "python",
                "image_id": "sha256:" + backend,
                "note": "Synthetic model; no inference",
                "historical_model_identity": {
                    "files": {"config.json": {"sha256": "b" * 64, "size_bytes": 1}}
                },
            }
            for backend in ("nllb", "translategemma", "eurollm")
        }
        jobs = []
        for backend, model in models.items():
            output = self.plan_path.parent / "execution-output" / backend
            output.mkdir(parents=True)
            job = {
                "job_id": f"synthetic--{backend}-sentences",
                "sample_id": "synthetic",
                "condition": f"{backend}-sentences",
                "backend": backend,
                "strategy": "sentences",
                "transcript": file_identity(self.source),
                "frozen_units": file_identity(self.frozen),
                "target_language": "bg",
                "route": "direct",
                "context_output": None,
                "output_root": str(output),
            }
            job["future_command_argv"] = _command(job, model, output)
            jobs.append(job)
        self.plan = {
            "schema_version": 1,
            "kind": "translation_benchmark_preparation",
            "status": "prepared_no_inference",
            "jobs": jobs,
            "models": models,
            "scenes": [
                {
                    "sample_id": "synthetic",
                    "split": "development",
                    "english_source": {"sha256": "a" * 64},
                    "transcript": file_identity(self.source),
                    "frozen_units": {"sentences": file_identity(self.frozen)},
                }
            ],
            "inventory": {"path": str(self.root / "DO_NOT_READ_BULGARIAN.json")},
            "registration": {"path": str(self.root / "DO_NOT_READ_BULGARIAN.json")},
        }
        self.save_plan()
        self.units = units
        self.calls = []
        self.counter = 0

    def save_plan(self):
        write_json(self.plan_path, self.plan)
        write_json(
            self.plan_path.parent / "manifest.json",
            {
                "schema_version": 1,
                "kind": "translation_preparation_manifest",
                "status": "prepared_no_inference",
                "files": {"report.json": sha256_file(self.plan_path)},
            },
        )

    def state(self):
        return initialize_execution(self.plan_path, self.output)

    def make_run(self, job, *, mutation=None):
        self.counter += 1
        directory = Path(job["output_root"]) / "runs" / f"synthetic-{self.counter}"
        directory.mkdir(parents=True)
        manifest = {
            "schema_version": 1,
            "kind": "run",
            "status": "complete",
            "run_id": directory.name,
            "mode": "experiment-translate",
            "input": {"sha256": job["transcript"]["sha256"]},
            "models": {
                job["backend"]: {
                    "files": self.plan["models"][job["backend"]]["historical_model_identity"][
                        "files"
                    ],
                    "observed_settings": {
                        "model_dtype": "bfloat16"
                        if job["backend"] == "translategemma"
                        else "float16",
                        "quantization": {
                            "load_in_4bit": True,
                            "bnb_4bit_quant_type": "nf4",
                            "bnb_4bit_use_double_quant": True,
                            "bnb_4bit_compute_dtype": "float16",
                        }
                        if job["backend"] == "eurollm"
                        else None,
                    },
                }
            },
            "execution": {
                "network_sandbox": True,
                "offline_requested": True,
                "min_available_ram_mib": 8192,
                "min_free_disk_gib": 10,
                "container_limits": {
                    "memory.max": {"value": str(16 * 1024**3), "reason": None},
                    "memory.swap.max": {"value": "0", "reason": None},
                    "cpu.max": {"value": "400000 100000", "reason": None},
                },
                "network_interfaces": ["lo"],
            },
            "resources": {"guard_error": None, "peak_tree_rss_bytes": 123},
            "timings_seconds": {"model_load": 1, "translation_bg": 2},
            "runtime": {"python": "synthetic", "packages": {"torch": "mock"}},
        }
        request = {
            "schema_version": 1,
            "mode": "experiment-translate",
            "allow_download": False,
            "source": "/input/transcript.json",
            "experiment": {
                "backend": job["backend"],
                "strategy": job["strategy"],
                "route": "direct",
                "targets": ["bg"],
                "frozen_units_sha256": job["frozen_units"]["sha256"],
                "model_path": "/model",
                "frozen_units": "/input/units.json",
                "max_chars": 1200,
                "block_seconds": 45.0,
                "gap_seconds": 1.5,
                "context_units": 1,
                "max_new_tokens": 512,
                "nllb_max_length": 512,
                "repetition_penalty": 1.0,
                "min_free_vram_mib": 2048,
            },
        }
        translation = {
            "schema_version": 1,
            "kind": "translation",
            "language": "bg",
            "source_language": "en",
            "source_transcript_sha256": job["transcript"]["sha256"],
            "method": job["backend"],
            "strategy": "sentences",
            "route": "direct",
            "units": [
                {
                    "unit_id": unit["unit_id"],
                    "source_ids": unit["source_ids"],
                    "start": unit["start"],
                    "end": unit["end"],
                    "source_text": unit["text"],
                    "source_ownership": {"owned_char_span": unit["owned_char_span"]},
                    "text": "Синтетичен превод.",
                    "raw_output": "Синтетичен превод.",
                    "error": None,
                    "generation": {
                        "input_tokens": 12,
                        "input_token_limit": 512,
                        "input_truncation_requested": False,
                        "output_tokens": 8,
                        "ended_with_eos": True,
                        "output_token_limit_reached": False,
                        "sequence_limit_reached": False,
                    },
                    "screening": {"signals": [], "requires_review": False},
                }
                for unit in self.units
            ],
        }
        if mutation:
            mutation(manifest, request, translation)
        for name, value in (
            ("manifest.json", manifest),
            ("request.json", request),
            ("translation.bg.json", translation),
        ):
            write_json(directory / name, value)
        (directory / "source-transcript.json").write_bytes(self.source.read_bytes())
        (directory / "units.json").write_bytes(self.frozen.read_bytes())
        (directory / "worker.log").write_text("Synthetic backend; no model loaded.\n")
        return directory

    def executor(self, command):
        self.calls.append(command)
        backend = command[command.index("--backend") + 1]
        job = next(job for job in self.plan["jobs"] if job["backend"] == backend)
        directory = self.make_run(job)
        return subprocess.CompletedProcess(
            command, 0, f"Run: /output/runs/{directory.name}\nStatus: complete\n", ""
        )

    def invoke(self, state, **kwargs):
        return read_json(run_execution(self.plan_path, state, **kwargs) / "report.json")

    def test_initialization_is_new_and_does_not_read_or_mount_references(self):
        before = self.plan_path.read_bytes()
        first, second = self.state(), self.state()
        self.assertNotEqual(first, second)
        self.assertEqual(self.plan_path.read_bytes(), before)
        self.assertEqual(
            set(read_json(first)["jobs"]), {job["job_id"] for job in self.plan["jobs"]}
        )
        self.assertFalse((self.root / "DO_NOT_READ_BULGARIAN.json").exists())
        with patch("subprocess.Popen", side_effect=AssertionError("Preview must not execute")):
            report = self.invoke(first, max_new_jobs=1)
        self.assertEqual(
            [row["status"] for row in report["jobs"]],
            ["preview", "bounded_not_started", "bounded_not_started"],
        )
        self.assertTrue(
            all(entry["status"] == "pending" for entry in read_json(first)["jobs"].values())
        )
        self.assertNotIn("DO_NOT_READ_BULGARIAN", json.dumps(report))

    def test_one_new_job_then_reuse_does_not_consume_bound(self):
        state = self.state()
        first = self.invoke(state, max_new_jobs=1, execute=True, executor=self.executor)
        self.assertEqual(first["new_job_count"], 1)
        self.assertEqual(first["remaining_job_count"], 2)
        binding = copy.deepcopy(read_json(state)["jobs"][self.plan["jobs"][0]["job_id"]]["binding"])
        second = self.invoke(state, max_new_jobs=1, execute=True, executor=self.executor)
        self.assertEqual(
            [row["status"] for row in second["jobs"]], ["reused", "complete", "bounded_not_started"]
        )
        self.assertEqual(second["reused_job_count"], 1)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(
            read_json(state)["jobs"][self.plan["jobs"][0]["job_id"]]["binding"], binding
        )
        self.assertEqual(
            self.calls[0][self.calls[0].index("--user") + 1], f"{os.getuid()}:{os.getgid()}"
        )

    def test_exact_job_selection_and_zero_bound(self):
        state = self.state()
        job = self.plan["jobs"][2]
        report = self.invoke(
            state, job_ids=[job["job_id"]], execute=True, max_new_jobs=0, executor=self.executor
        )
        self.assertEqual(report["jobs"][0]["status"], "bounded_not_started")
        report = self.invoke(
            state, job_ids=[job["job_id"]], execute=True, max_new_jobs=1, executor=self.executor
        )
        self.assertEqual(report["jobs"][0]["binding"]["backend"], "eurollm")
        self.assertEqual(len(self.calls), 1)
        for value in (-1, 0.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.invoke(state, max_new_jobs=value)
        for selected in (["unknown"], [job["job_id"], job["job_id"]]):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                self.invoke(state, job_ids=selected)

    def test_failure_preserves_attempt_and_requires_explicit_retry(self):
        state = self.state()
        def fail(command):
            return subprocess.CompletedProcess(
                command, 1, "Docker failed\n", "Failed launch\n"
            )
        first = self.invoke(state, execute=True, max_new_jobs=3, executor=fail)
        self.assertEqual(first["status"], "failed")
        self.assertEqual(first["new_job_count"], 1)
        attempt = read_json(Path(first["jobs"][0]["attempt"]["path"]))
        attempt_before = Path(first["jobs"][0]["attempt"]["path"]).read_bytes()
        self.assertEqual(attempt["status"], "failed")
        self.assertEqual(
            (Path(first["jobs"][0]["attempt"]["path"]).parent / "stderr.txt").read_text(),
            "Failed launch\n",
        )
        blocked = self.invoke(state, execute=True, max_new_jobs=1, executor=self.executor)
        self.assertEqual(blocked["jobs"][0]["status"], "retry_required")
        self.assertEqual(len(self.calls), 0)
        retried = self.invoke(
            state, execute=True, max_new_jobs=1, retry_failed=True, executor=self.executor
        )
        self.assertEqual(retried["jobs"][0]["status"], "complete")
        self.assertEqual(Path(first["jobs"][0]["attempt"]["path"]).read_bytes(), attempt_before)

    def test_success_binding_hashes_reject_changed_artifacts_and_plan(self):
        state = self.state()
        report = self.invoke(state, execute=True, max_new_jobs=1, executor=self.executor)
        binding = report["jobs"][0]["binding"]
        output = Path(binding["artifacts"]["translation.bg.json"]["path"])
        output.write_text(output.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            self.invoke(state, execute=True, max_new_jobs=0, executor=self.executor)
        self.plan["new"] = "changed"
        self.save_plan()
        with self.assertRaisesRegex(ValueError, "different immutable"):
            self.invoke(state)

    def test_changed_english_input_and_additional_reference_mount_fail_closed(self):
        self.source.write_text(self.source.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "input changed"):
            self.state()
        self.source.write_text(self.source.read_text().rstrip() + "\n")
        job = self.plan["jobs"][0]
        job["future_command_argv"][2:2] = [
            "--mount",
            f"type=bind,src={self.root},dst=/references,readonly",
        ]
        self.save_plan()
        with self.assertRaisesRegex(ValueError, "source-only offline"):
            self.state()

    def test_stdout_run_id_is_exact_and_never_latest(self):
        job = self.plan["jobs"][0]
        older, newer = self.make_run(job), self.make_run(job)
        self.assertEqual(
            _run_directory(f"Run: /output/runs/{older.name}\nStatus: complete", job), older
        )
        for stdout in (
            "",
            f"Run: /output/runs/{older.name}\nRun: /output/runs/{newer.name}\n",
            "Run: /output/runs/../evil\n",
        ):
            with self.subTest(stdout=stdout), self.assertRaises(ValueError):
                _run_directory(stdout, job)

    def test_plain_raw_output_and_every_owned_unit_are_required(self):
        job = self.plan["jobs"][0]
        mutations = [
            lambda m, r, t: t["units"].pop(),
            lambda m, r, t: t["units"].append(copy.deepcopy(t["units"][0])),
            lambda m, r, t: t["units"][0].update(text=""),
            lambda m, r, t: t["units"][0].update(raw_output="different"),
            lambda m, r, t: t["units"][0].update(source_text="regrouped"),
            lambda m, r, t: t["units"][0]["source_ownership"].update(owned_char_span=[0, 1]),
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                bind_run(self.plan, job, self.make_run(job, mutation=mutation), self.units)

    def test_observed_precision_and_model_identity_are_required(self):
        for job in self.plan["jobs"]:
            run = self.make_run(job)
            binding = bind_run(self.plan, job, run, self.units)
            self.assertTrue(binding["assessment"]["actual_precision"]["matches_prepared_precision"])
            self.assertEqual(binding["assessment"]["semantic_quality"], "not_evaluated")

            def wrong_precision(manifest, request, translation, backend=job["backend"]):
                observed = manifest["models"][backend]["observed_settings"]
                observed.update(model_dtype="float32", quantization=None)

            with self.assertRaisesRegex(ValueError, "dtype/quantization"):
                bind_run(self.plan, job, self.make_run(job, mutation=wrong_precision), self.units)
        job = self.plan["jobs"][0]

        def wrong_files(manifest, request, translation):
            manifest["models"][job["backend"]]["files"] = {}

        with self.assertRaisesRegex(ValueError, "model file identities"):
            bind_run(self.plan, job, self.make_run(job, mutation=wrong_files), self.units)

    def test_review_signals_do_not_claim_semantic_quality_or_repair_output(self):
        job = self.plan["jobs"][0]

        def questionable(manifest, request, translation):
            row = translation["units"][0]
            row.update(text='{"text": "example"}', raw_output='{"text": "example"}')
            row["generation"].update(
                ended_with_eos=False, output_token_limit_reached=True, input_token_limit=2
            )
            row["screening"]["signals"] = [
                {"code": "repeated_phrase", "severity": "review", "detail": "synthetic"}
            ]

        binding = bind_run(self.plan, job, self.make_run(job, mutation=questionable), self.units)
        assessment = binding["assessment"]
        self.assertFalse(assessment["structurally_valid"])
        self.assertTrue(assessment["one_nonempty_output_per_owned_unit"])
        self.assertEqual(assessment["semantic_quality"], "not_evaluated")
        self.assertTrue(
            {
                "unexpected_structured_output",
                "generation_cap_reached",
                "final_eos_not_observed",
                "repeated_phrase",
                "native_input_limit_not_confirmed",
            }.issubset({row["code"] for row in assessment["review_signals"]})
        )

    def test_offline_and_resource_guard_failure_prevent_completion(self):
        job = self.plan["jobs"][0]
        for key, value in (
            ("network_sandbox", False),
            ("offline_requested", False),
            ("min_available_ram_mib", 2048),
        ):

            def wrong_execution(manifest, request, translation, key=key, value=value):
                manifest["execution"][key] = value

            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "resource guards"):
                bind_run(self.plan, job, self.make_run(job, mutation=wrong_execution), self.units)

    def receipt(self, command):
        mounts = []
        for index, part in enumerate(command):
            if part == "--mount":
                pieces = command[index + 1].split(",")
                values = dict(piece.split("=", 1) for piece in pieces if "=" in piece)
                mounts.append(
                    {
                        "Type": "bind",
                        "Source": values["src"],
                        "Destination": values["dst"],
                        "RW": "readonly" not in pieces,
                    }
                )
        return {
            "schema_version": 1,
            "status": "observed",
            "image_id": self.plan["models"]["nllb"]["image_id"],
            "host_config": {
                "Memory": 16 * 1024**3,
                "MemorySwap": 16 * 1024**3,
                "NanoCpus": 4 * 10**9,
                "NetworkMode": "none",
                "ReadonlyRootfs": True,
                "DeviceRequests": [{"Capabilities": [["gpu"]]}],
            },
            "mounts": mounts,
        }

    def test_container_receipt_rejects_unexpected_image_guards_and_reference_mounts(self):
        command, _ = _prepared_job(self.plan, self.plan["jobs"][0])
        receipt = self.receipt(command)
        image = receipt["image_id"]
        _validate_receipt(receipt, command, image)
        for key, value in (
            ("NetworkMode", "bridge"),
            ("MemorySwap", -1),
            ("ReadonlyRootfs", False),
            ("DeviceRequests", []),
        ):
            changed = copy.deepcopy(receipt)
            changed["host_config"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                _validate_receipt(changed, command, image)
        changed = copy.deepcopy(receipt)
        changed["mounts"].append(
            {"Type": "bind", "Source": "/references", "Destination": "/references", "RW": False}
        )
        with self.assertRaises(ValueError):
            _validate_receipt(changed, command, image)
        with self.assertRaises(ValueError):
            _validate_receipt(receipt, command, "sha256:wrong")

    def test_actual_receipt_is_filtered_and_cidfile_is_only_operational_addition(self):
        command, _ = _prepared_job(self.plan, self.plan["jobs"][0])
        directory = self.root / "attempt"
        directory.mkdir()
        (directory / "container.cid").write_text("synthetic-container-id")
        receipt = self.receipt(command)
        inspected = [
            {
                "Id": "synthetic-container-id",
                "Image": receipt["image_id"],
                "HostConfig": receipt["host_config"],
                "Mounts": receipt["mounts"],
                "Config": {"Env": ["SECRET_MUST_NOT_BE_SAVED=value"]},
            }
        ]
        with (
            patch("benchmarks.translation_execution.subprocess.Popen") as popen,
            patch("benchmarks.translation_execution.subprocess.run") as inspect,
        ):
            process = popen.return_value
            process.poll.return_value = None
            process.communicate.return_value = ("Run: /output/runs/test\n", "")
            process.returncode = 0
            inspect.return_value = subprocess.CompletedProcess([], 0, json.dumps(inspected), "")
            result, observed = _execute(command, directory)
        self.assertEqual(result.returncode, 0)
        actual = popen.call_args.args[0]
        self.assertEqual(actual[:2] + actual[4:], command)
        self.assertEqual(actual[2:4], ["--cidfile", str(directory / "container.cid")])
        self.assertNotIn("SECRET", json.dumps(observed))
        self.assertEqual(observed["mounts"], receipt["mounts"])
        self.assertEqual(
            read_json(directory / "container-receipt.json")["image_id"], receipt["image_id"]
        )

    def test_interruption_stops_only_the_owned_container_and_preserves_partial_logs(self):
        command, _ = _prepared_job(self.plan, self.plan["jobs"][0])
        directory = self.root / "interrupted-attempt"
        directory.mkdir()
        cid = "c" * 64
        (directory / "container.cid").write_text(cid)
        receipt = self.receipt(command)
        inspected = [
            {
                "Id": cid,
                "Image": receipt["image_id"],
                "HostConfig": receipt["host_config"],
                "Mounts": receipt["mounts"],
            }
        ]
        with (
            patch("benchmarks.translation_execution.subprocess.Popen") as popen,
            patch("benchmarks.translation_execution.subprocess.run") as docker,
        ):
            process = popen.return_value
            process.poll.return_value = None
            process.communicate.side_effect = [
                KeyboardInterrupt(),
                ("partial stdout", "partial stderr"),
            ]
            docker.side_effect = [
                subprocess.CompletedProcess([], 0, json.dumps(inspected), ""),
                subprocess.CompletedProcess([], 0, cid, ""),
            ]
            with self.assertRaises(KeyboardInterrupt):
                _execute(command, directory)
        self.assertEqual(docker.call_args_list[1].args[0], ["docker", "stop", "--time", "10", cid])
        process.terminate.assert_called_once_with()
        self.assertEqual((directory / "stdout.txt").read_text(), "partial stdout")
        self.assertEqual((directory / "stderr.txt").read_text(), "partial stderr")

    def test_receipt_retries_inspect_when_cid_precedes_container_visibility(self):
        command, _ = _prepared_job(self.plan, self.plan["jobs"][0])
        directory = self.root / "race-attempt"
        directory.mkdir()
        (directory / "container.cid").write_text("c" * 64)
        receipt = self.receipt(command)
        inspected = [
            {
                "Id": "c" * 64,
                "Image": receipt["image_id"],
                "HostConfig": receipt["host_config"],
                "Mounts": receipt["mounts"],
            }
        ]
        with (
            patch("benchmarks.translation_execution.subprocess.Popen") as popen,
            patch("benchmarks.translation_execution.subprocess.run") as docker,
            patch("benchmarks.translation_execution.time.sleep") as sleep,
        ):
            process = popen.return_value
            process.poll.return_value = None
            process.communicate.return_value = ("Run: /output/runs/test\n", "")
            process.returncode = 0
            docker.side_effect = [
                subprocess.CompletedProcess([], 1, "", "No such object"),
                subprocess.CompletedProcess([], 0, json.dumps(inspected), ""),
            ]
            _, observed = _execute(command, directory)
        self.assertEqual(docker.call_count, 2)
        sleep.assert_called_once_with(0.1)
        self.assertEqual(observed["status"], "observed")
        self.assertIsNone(observed["error"])

    def receipt_failure(self, state):
        def unavailable(command, directory):
            result = self.executor(command)
            receipt = {
                "schema_version": 1,
                "kind": "translation_container_receipt",
                "status": "unavailable",
                "error": "No such object",
                "actual_command_argv": command[:2]
                + ["--cidfile", str(directory / "container.cid")]
                + command[2:],
            }
            write_json(directory / "container-receipt.json", receipt)
            return result, receipt

        with patch("benchmarks.translation_execution._execute", side_effect=unavailable):
            report = self.invoke(state, execute=True, max_new_jobs=1)
        self.assertEqual(report["status"], "failed")
        attempt_path = Path(report["jobs"][0]["attempt"]["path"])
        return attempt_path, Path(read_json(attempt_path)["run_path"])

    def test_explicit_adoption_reuses_completed_inference_and_preserves_failed_attempt(self):
        state = self.state()
        attempt, run = self.receipt_failure(state)
        before = {
            path: path.read_bytes()
            for directory in (attempt.parent, run)
            for path in directory.iterdir()
            if path.is_file()
        }
        with patch(
            "subprocess.Popen", side_effect=AssertionError("Adoption must not run inference")
        ):
            destination = adopt_completed_run(
                self.plan_path, state, self.plan["jobs"][0]["job_id"], attempt, run
            )
        report = read_json(destination / "report.json")
        self.assertEqual(report["status"], "complete")
        self.assertFalse(report["inference_executed"])
        self.assertIn("observations are unavailable", report["runtime_observation_limitation"])
        for path, contents in before.items():
            self.assertEqual(path.read_bytes(), contents)
        self.assertEqual(
            read_json(state)["jobs"][self.plan["jobs"][0]["job_id"]]["status"], "complete"
        )
        result = self.invoke(state, execute=True, max_new_jobs=0, executor=self.executor)
        self.assertEqual(result["jobs"][0]["status"], "reused")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(result["new_job_count"], 0)

    def test_adoption_rejects_missing_worker_observations_and_different_attempt_identity(self):
        state = self.state()
        attempt, run = self.receipt_failure(state)
        job_id = self.plan["jobs"][0]["job_id"]
        with self.assertRaisesRegex(ValueError, "exact recorded"):
            adopt_completed_run(self.plan_path, state, self.plan["jobs"][1]["job_id"], attempt, run)
        manifest = read_json(run / "manifest.json")
        manifest["execution"]["container_limits"]["memory.swap.max"]["value"] = "max"
        write_json(run / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "observed worker"):
            adopt_completed_run(self.plan_path, state, job_id, attempt, run)
        self.assertEqual(read_json(state)["jobs"][job_id]["status"], "failed")

    def test_adoption_rejects_changed_receipt_and_preserves_failure_state(self):
        state = self.state()
        attempt, run = self.receipt_failure(state)
        receipt_path = attempt.parent / "container-receipt.json"
        receipt_path.write_text(receipt_path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "receipt changed"):
            adopt_completed_run(self.plan_path, state, self.plan["jobs"][0]["job_id"], attempt, run)
        self.assertEqual(
            read_json(state)["jobs"][self.plan["jobs"][0]["job_id"]]["status"], "failed"
        )


if __name__ == "__main__":
    unittest.main()
