import copy
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.artifacts import file_identity, read_json, sha256_file, write_json
from benchmarks.child_translation_evaluation import bind_child_reference_cohort
from benchmarks.dialogue import BOUNDED_VERSION, load_dialogue, reconstruct_dialogue
from benchmarks.prepared_translation_evaluation import _expected_spec
from benchmarks.translation_cohort_evaluation import evaluate_translation_cohorts
from benchmarks.translation_preparation import PARAMETERS, _UNIT_KEYS, _command
from benchmarks.translation_refinement import CONDITIONS, VERSION
from tests import test_benchmark_prepared_translation_evaluation as fixtures


class ChildTranslationEvaluationTests(unittest.TestCase):
    """Synthetic English/Bulgarian artifacts; real lineage and run validation."""

    def setUp(self):
        self.fixture = fixtures.PreparedTranslationEvaluationTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root, self.parent_path = self.fixture.root, self.fixture.plan_path
        bg_path = self.root / "references" / "synthetic.bg.json"
        bg_path.parent.mkdir()
        self.fixture.synthetic_bg.replace(bg_path)
        self.fixture.synthetic_bg = bg_path
        self.parent = read_json(self.parent_path)
        self.child_path = self.root / "child" / "report.json"
        self.sample_id = self.fixture.sample_id
        original = self.parent["scenes"][0]
        directory = self.child_path.parent / "inference-inputs" / self.sample_id
        directory.mkdir(parents=True)
        transcript = directory / "transcript.json"
        segments = directory / "units.segments.json"
        shutil.copyfile(original["transcript"]["path"], transcript)
        shutil.copyfile(original["frozen_units"]["segments"]["path"], segments)
        parameters = {**PARAMETERS, "max_chars": 500, "min_chars": 250,
                      "target_chars": 350, "context_units": 0}
        reconstruction = reconstruct_dialogue(load_dialogue(self.fixture.source), "bounded", **parameters)
        bounded = directory / "units.bounded.json"
        write_json(bounded, {
            "schema_version": 1, "kind": "frozen_translation_units", "language": "en",
            "strategy": "bounded", "transcript_sha256": sha256_file(transcript),
            "source_sha256": original["english_source"]["sha256"],
            "configuration": parameters, "reconstruction_version": BOUNDED_VERSION,
            "canonical_text": reconstruction["canonical_text"],
            "units": [{key: value for key, value in unit.items() if key in _UNIT_KEYS}
                      for unit in reconstruction["translation_units"]],
        })
        units = {"segments": file_identity(segments), "bounded": file_identity(bounded)}
        scene = {**copy.deepcopy(original), "transcript": file_identity(transcript),
                 "frozen_units": units,
                 "unit_counts": {strategy: len(read_json(identity["path"])["units"])
                                 for strategy, identity in units.items()}}
        jobs = []
        for condition, backend, strategy in CONDITIONS:
            output = self.root / "outputs" / condition
            job = {"job_id": f"{self.sample_id}--{condition}", "sample_id": self.sample_id,
                   "condition": condition, "backend": backend, "strategy": strategy,
                   "transcript": scene["transcript"], "frozen_units": units[strategy],
                   "parameters": parameters if strategy == "bounded" else PARAMETERS,
                   "target_language": "bg", "route": "direct", "context_output": None,
                   "output_root": str(output)}
            job["future_command_argv"] = _command(job, self.parent["models"][backend], output)
            jobs.append(job)
        self.child = {**copy.deepcopy(self.parent), "preparation_version": VERSION,
                      "parent_preparation": file_identity(self.parent_path), "scenes": [scene],
                      "jobs": jobs, "design": {"conditions": [
                          {"condition": c, "backend": b, "strategy": s} for c, b, s in CONDITIONS]}}
        self.seal_child()
        self.job = next(job for job in jobs if job["condition"] == "nllb-bounded")
        self.run = Path(self.job["output_root"]) / "runs" / "child-run"
        shutil.copytree(self.fixture.run, self.run)
        shutil.copyfile(transcript, self.run / "source-transcript.json")
        shutil.copyfile(bounded, self.run / "units.json")
        self.candidate = self.run / "translation.bg.json"
        translated = copy.deepcopy(self.fixture.translation)
        translated.update(strategy="bounded", units=[])
        for unit in read_json(bounded)["units"]:
            translated["units"].append({
                "unit_id": unit["unit_id"], "source_ids": unit["source_ids"],
                "start": unit["start"], "end": unit["end"], "source_text": unit["text"],
                "text": "Синтетичен превод.", "raw_output": "Синтетичен превод.", "error": None,
                "source_ownership": {key: unit[key] for key in (
                    "owned_char_span", "source_spans", "recognition_unit_ids", "timing") if key in unit},
            })
        write_json(self.candidate, translated)
        spec = _expected_spec(self.job)
        write_json(self.run / "request.json", {**self.fixture.request, "experiment": spec})
        manifest = copy.deepcopy(self.fixture.manifest)
        manifest.update(run_id=self.run.name, configuration=spec)
        manifest["frozen_translation_units"]["sha256"] = self.job["frozen_units"]["sha256"]
        write_json(self.run / "manifest.json", manifest)
        self.state_path = self.root / "state" / "state.json"
        self.seal_state()
        self.cohort_path = self.root / "cohort" / "report.json"
        self.cohort = {"schema_version": 1, "plan": file_identity(self.parent_path), "references": [{
            "sample_id": self.sample_id, "split": "development",
            "transcript": original["transcript"], "english_source": original["english_source"],
            "frozen_units": original["frozen_units"],
            "input_identity": read_json(self.fixture.synthetic_bg)["input_identity"],
            "original_reference": file_identity(self.fixture.synthetic_bg),
            "reference": file_identity(self.fixture.synthetic_bg),
        }]}
        self.save_cohort()
        write_json(self.cohort_path.parent / "manifest.json", {"schema_version": 1})
        patcher = patch("benchmarks.child_translation_evaluation.SCENES", (self.sample_id,))
        patcher.start()
        self.addCleanup(patcher.stop)

    def seal_child(self):
        write_json(self.child_path, self.child)
        write_json(self.child_path.parent / "manifest.json", {
            "schema_version": 1, "kind": "translation_preparation_manifest",
            "parent_preparation": self.child["parent_preparation"],
            "files": {str(path.relative_to(self.child_path.parent)): sha256_file(path)
                      for path in self.child_path.parent.rglob("*.json") if path.name != "manifest.json"},
        })

    def seal_state(self):
        write_json(self.state_path, {
            "schema_version": 1, "kind": "translation_execution_state", "plan": file_identity(self.child_path),
            "jobs": {job["job_id"]: {"status": "complete" if job == self.job else "pending",
                                      "binding": {"run_id": self.run.name, "run_path": str(self.run)}}
                     for job in self.child["jobs"]},
        })

    def save_cohort(self):
        write_json(self.cohort_path, self.cohort)

    def bind(self):
        with patch("subprocess.Popen", side_effect=AssertionError("No subprocess or inference")):
            return bind_child_reference_cohort(self.child_path, self.parent_path, self.cohort_path, self.cohort)

    def evaluate(self, **kwargs):
        with (
            patch("benchmarks.ai_assisted_references.read_ai_assisted_cohort", return_value=self.cohort),
            patch("benchmarks.translation_cohort_evaluation._validate_saved_binding"),
            patch("benchmarks.reference_evaluation.translation_metrics", return_value={"chrf_plus_plus": 7, "bleu": 2}),
            patch("subprocess.Popen", side_effect=AssertionError("No subprocess or inference")),
        ):
            return evaluate_translation_cohorts(
                self.child_path, self.state_path, self.cohort_path, self.root / "evaluated", **kwargs)

    def test_child_pairs_original_reference_paths_with_exact_lineage_and_no_mutations(self):
        before = {path: path.read_bytes() for path in self.root.rglob("*.json")}
        binding = self.bind()
        self.assertFalse(binding["references_copied"])
        self.assertEqual(binding["scenes"][0]["parent_transcript"]["sha256"],
                         binding["scenes"][0]["child_transcript"]["sha256"])
        self.assertNotEqual(binding["scenes"][0]["parent_transcript"]["path"],
                            binding["scenes"][0]["child_transcript"]["path"])
        result = read_json(self.evaluate(parent_plan_path=self.parent_path) / "report.json")
        self.assertEqual(result["evaluated_reference_pairs"], 2)
        self.assertEqual(result["unexecuted_job_count"], 3)
        self.assertEqual(result["reference_cohort"], file_identity(self.cohort_path))
        self.assertTrue(all(pair["reference"]["path"] == str(self.fixture.synthetic_bg)
                            for pair in result["candidates"][0]["paired_evaluations"]))
        self.assertEqual(before, {path: path.read_bytes() for path in before})

    def test_child_requires_explicit_parent_and_legacy_path_rule_remains_strict(self):
        with self.assertRaisesRegex(ValueError, "exact immutable preparation"):
            self.evaluate()

    def test_parent_path_and_hash_are_both_mandatory(self):
        for field, value in (("sha256", "f" * 64), ("path", str(self.child_path))):
            original = copy.deepcopy(self.child)
            self.child["parent_preparation"][field] = value
            self.seal_child()
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Exact parent"):
                self.bind()
            self.child = original

    def test_parent_manifest_and_cohort_identity_cannot_be_repointed(self):
        for target in ("manifest", "cohort"):
            with self.subTest(target=target):
                if target == "manifest":
                    path = self.parent_path.parent / "manifest.json"
                    before = path.read_bytes()
                    document = read_json(path)
                    document["files"]["report.json"] = "f" * 64
                    write_json(path, document)
                    with self.assertRaisesRegex(ValueError, "immutable"):
                        self.bind()
                    path.write_bytes(before)
                else:
                    self.cohort["plan"]["sha256"] = "f" * 64
                    self.save_cohort()
                    with self.assertRaisesRegex(ValueError, "cohort preparation"):
                        self.bind()

    def test_transcript_copy_changes_rejected_even_when_child_is_resealed(self):
        path = Path(self.child["scenes"][0]["transcript"]["path"])
        path.write_bytes(path.read_bytes() + b"\n")
        identity = file_identity(path)
        self.child["scenes"][0]["transcript"] = identity
        for job in self.child["jobs"]:
            job["transcript"] = identity
        self.seal_child()
        with self.assertRaisesRegex(ValueError, "transcript|SHA256"):
            self.bind()

    def test_reviewed_source_audio_and_registration_cannot_drift(self):
        for target in ("english_source", "audio", "registration", "cohort_audio"):
            child_before, cohort_before = copy.deepcopy(self.child), copy.deepcopy(self.cohort)
            if target == "english_source":
                self.child["scenes"][0]["english_source"]["sha256"] = "f" * 64
            elif target == "audio":
                self.child["scenes"][0]["audio_sha256"] = "f" * 64
            elif target == "registration":
                self.child["registration"]["sha256"] = "f" * 64
            else:
                self.cohort["references"][0]["input_identity"]["audio_sha256"] = "f" * 64
                self.save_cohort()
            self.seal_child()
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.bind()
            self.child, self.cohort = child_before, cohort_before
            self.save_cohort()

    def test_strategy_configuration_and_matrix_mismatch_cannot_be_accepted(self):
        for target in ("strategy", "condition", "generation", "model"):
            original = copy.deepcopy(self.child)
            job = self.child["jobs"][1]
            if target == "strategy":
                job["strategy"] = "context"
            elif target == "condition":
                job["condition"] = "unknown-bounded"
            elif target == "generation":
                index = job["future_command_argv"].index("--max-new-tokens") + 1
                job["future_command_argv"][index] = "17"
            else:
                self.child["models"]["nllb"]["image_id"] = "sha256:other"
                for row in self.child["jobs"]:
                    row["future_command_argv"] = _command(row, self.child["models"][row["backend"]], Path(row["output_root"]))
            self.seal_child()
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.bind()
            self.child = original

    def test_missing_ownership_and_unmanifested_child_units_fail(self):
        path = Path(self.child["scenes"][0]["frozen_units"]["bounded"]["path"])
        original_bytes = path.read_bytes()
        document = read_json(path)
        document["units"][0]["owned_char_span"][0] = 1
        write_json(path, document)
        with self.assertRaisesRegex(ValueError, "changed|SHA256"):
            self.bind()
        identity = file_identity(path)
        self.child["scenes"][0]["frozen_units"]["bounded"] = identity
        for job in self.child["jobs"]:
            if job["strategy"] == "bounded":
                job["frozen_units"] = identity
                job["future_command_argv"] = _command(job, self.child["models"][job["backend"]], Path(job["output_root"]))
        self.seal_child()
        with self.assertRaisesRegex(ValueError, "partition"):
            self.bind()
        path.write_bytes(original_bytes)

    def test_actual_run_config_and_model_remain_mandatory_after_inheritance(self):
        manifest_path = self.run / "manifest.json"
        manifest = read_json(manifest_path)
        for target in ("configuration", "model"):
            changed = copy.deepcopy(manifest)
            if target == "configuration":
                changed["configuration"]["max_new_tokens"] += 1
            else:
                changed["models"]["nllb"]["revision"] = "wrong"
            write_json(manifest_path, changed)
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "configuration|fingerprint"):
                self.evaluate(parent_plan_path=self.parent_path)
        write_json(manifest_path, manifest)

    def test_valid_child_units_still_require_the_exact_frozen_manifest_hash(self):
        manifest_path = self.child_path.parent / "manifest.json"
        manifest = read_json(manifest_path)
        units = Path(self.child["scenes"][0]["frozen_units"]["bounded"]["path"])
        manifest["files"][str(units.relative_to(self.child_path.parent))] = "f" * 64
        write_json(manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, "preparation manifest"):
            self.bind()

    def test_equal_bytes_do_not_allow_unregistered_reference_or_english_path_aliases(self):
        original = copy.deepcopy(self.cohort)
        for field in ("transcript", "english_source", "frozen_units"):
            identity = (self.cohort["references"][0][field]["segments"] if field == "frozen_units"
                        else self.cohort["references"][0][field])
            copied = self.root / f"alias-{field}.json"
            shutil.copyfile(identity["path"], copied)
            identity["path"] = str(copied)
            self.save_cohort()
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "identity mismatch"):
                self.bind()
            self.cohort = copy.deepcopy(original)
        self.save_cohort()


if __name__ == "__main__":
    unittest.main()
