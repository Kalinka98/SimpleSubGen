import copy
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.artifacts import file_identity, read_json, sha256_file, write_json
from benchmarks.prepared_translation_evaluation import (
    _expected_spec,
    bind_prepared_translation,
    evaluate_prepared_translation,
)
from benchmarks.reference_evaluation import evaluate_candidate
from benchmarks.translation_preparation import prepare_translation


class PreparedTranslationEvaluationTests(unittest.TestCase):
    """All references and translation outputs are synthetic; no local dataset reads."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        quality = getattr(self, "source_quality", "human_reviewed_subtitle")
        self.sample_id = "severance-01"
        self.history = self.root / "registration"
        self.source = self.history / "reviewed.en.json"
        self.sample_manifest = self.root / "sample" / "manifest.json"
        audio_hash, media_hash = "a" * 64, "b" * 64
        self.reference = {
            "schema_version": 1,
            "kind": "reference",
            "language": "en",
            "quality_tier": quality,
            "input_identity": {"audio_sha256": audio_hash},
            "parent_reference_sha256": "c" * 64,
            "segments": [
                {"start": 0, "end": 1, "text": "No, no. "},
                {"start": 1, "end": 2, "text": "Dr. Smith isn't leaving."},
                {"start": 2, "end": 3, "text": "Really?"},
            ],
        }
        write_json(self.source, self.reference)
        self.sample_document = {
            "schema_version": 1,
            "kind": "dataset_sample",
            "status": "complete",
            "sample_id": self.sample_id,
            "split": "development",
            "media": {"sha256": media_hash},
            "streams": {"audio": {"index": 2}},
            "selection": {"start_seconds": 50, "duration_seconds": 90},
            "artifacts": {"audio": {"sha256": audio_hash, "source_offset_seconds": 50}},
        }
        write_json(self.sample_manifest, self.sample_document)
        self.selection = {
            "schema_version": 1,
            "kind": "asr_selection",
            "samples": [
                {
                    "sample_id": self.sample_id,
                    "split": "development",
                    "audio_sha256": audio_hash,
                    "media_identity": {"sha256": media_hash},
                    "audio_stream": 2,
                    "start_seconds": 50,
                    "duration_seconds": 90,
                    "sample_manifest": str(self.sample_manifest),
                    "sample_manifest_sha256": sha256_file(self.sample_manifest),
                    "reference_path": str(self.source),
                    "reference_sha256": sha256_file(self.source),
                    "reference_quality_tier": quality,
                }
            ],
        }
        self.inventory = {
            "schema_version": 1,
            "kind": "translation_evaluation_preparation",
            "scenes": [
                {
                    "sample_id": self.sample_id,
                    "split": "development",
                    "english_source_eligible": True,
                    "scope_confirmation_required": False,
                    "english_source": {
                        **file_identity(self.source),
                        "quality_tier": quality,
                    },
                    "bulgarian_evaluation_reference": {
                        "path": str(self.root / "NEVER-OPEN.bg.json")
                    },
                }
            ],
        }
        write_json(self.history / "selection.json", self.selection)
        write_json(self.history / "inventory.json", self.inventory)
        self.registration = {
            "schema_version": 1,
            "kind": "reviewed_reference_registration",
            "status": "complete",
            "selection": file_identity(self.history / "selection.json"),
            "translation_preparation": file_identity(self.history / "inventory.json"),
            "references": [
                {
                    "sample_id": self.sample_id,
                    "reference": {
                        **file_identity(self.source),
                        "quality_tier": quality,
                    },
                    "original_reference": {"sha256": "c" * 64},
                }
            ],
        }
        write_json(self.history / "report.json", self.registration)
        models = {}
        for backend in ("nllb", "translategemma", "eurollm"):
            models[backend] = {
                "model_path": str(self.root / "models" / backend),
                "entrypoint": "python",
                "image_id": f"sha256:{backend}",
                "note": f"frozen {backend} recipe",
                "historical_model_identity": {
                    "backend": backend,
                    "repository": f"test/{backend}",
                    "revision": "frozen-revision",
                    "files": {"weights.bin": {"sha256": "d" * 64, "size_bytes": 2}},
                },
            }
        with (
            patch("benchmarks.translation_preparation.SCENES", (self.sample_id,)),
            patch("benchmarks.translation_preparation._model_evidence", return_value=models),
        ):
            self.preparation = prepare_translation(
                self.history / "inventory.json",
                self.history / "selection.json",
                self.root / "prepared",
            )
        self.plan_path = self.preparation / "report.json"
        self.plan = read_json(self.plan_path)
        self.job = next(job for job in self.plan["jobs"] if job["condition"] == "nllb-sentences")
        self.run = Path(self.job["output_root"]) / "runs" / "explicit-run"
        self.run.mkdir(parents=True)
        shutil.copyfile(self.job["transcript"]["path"], self.run / "source-transcript.json")
        shutil.copyfile(self.job["frozen_units"]["path"], self.run / "units.json")
        units = read_json(self.run / "units.json")["units"]
        outputs = []
        for unit in units:
            outputs.append(
                {
                    "unit_id": unit["unit_id"],
                    "source_ids": unit["source_ids"],
                    "start": unit["start"],
                    "end": unit["end"],
                    "source_text": unit["text"],
                    "text": "Синтетичен превод.",
                    "raw_output": "Синтетичен превод.",
                    "error": None,
                    "source_ownership": {
                        key: unit[key]
                        for key in (
                            "owned_char_span",
                            "source_spans",
                            "recognition_unit_ids",
                            "timing",
                        )
                        if key in unit
                    },
                }
            )
        self.candidate = self.run / "translation.bg.json"
        self.translation = {
            "schema_version": 1,
            "kind": "translation",
            "language": "bg",
            "source_language": "en",
            "source_transcript_sha256": self.job["transcript"]["sha256"],
            "input_provenance": "manually_corrected",
            "method": "nllb",
            "strategy": "sentences",
            "route": "direct",
            "units": outputs,
        }
        write_json(self.candidate, self.translation)
        spec = _expected_spec(self.job)
        self.request = {
            "schema_version": 1,
            "mode": "experiment-translate",
            "allow_download": False,
            "source": "/input/transcript.json",
            "experiment": spec,
        }
        self.manifest = {
            "schema_version": 1,
            "kind": "run",
            "run_id": self.run.name,
            "mode": "experiment-translate",
            "status": "complete",
            "error": None,
            "configuration": copy.deepcopy(spec),
            "input": {"path": "/input/transcript.json", "sha256": self.job["transcript"]["sha256"]},
            "models": {
                "nllb": {
                    **models["nllb"]["historical_model_identity"],
                    "local_path": "/model",
                    "precision": "torch.float16",
                    "observed_settings": {"model_dtype": "torch.float16"},
                }
            },
            "artifacts": {
                "translation_input": "source-transcript.json",
                "units": "units.json",
                "translations": {"bg": "translation.bg.json"},
            },
            "frozen_translation_units": {
                "path": "/input/units.json",
                "sha256": self.job["frozen_units"]["sha256"],
                "copied_artifact": "units.json",
                "regrouped": False,
            },
        }
        write_json(self.run / "request.json", self.request)
        write_json(self.run / "manifest.json", self.manifest)
        self.synthetic_bg = self.root / "synthetic.bg.json"
        write_json(
            self.synthetic_bg,
            {
                "schema_version": 1,
                "kind": "reference",
                "language": "bg",
                "quality_tier": "human_reviewed_subtitle",
                "text": "Синтетична справка.",
                "input_identity": {
                    "audio_sha256": audio_hash,
                    "media_sha256": media_hash,
                    "selected_stream_index": 2,
                    "clip_start_seconds": 50,
                    "clip_duration_seconds": 90,
                    "source_offset_seconds": 50,
                },
            },
        )

    def bind(self):
        return bind_prepared_translation(self.plan_path, self.job["job_id"], self.run)

    def reseal_plan(self):
        write_json(self.plan_path, self.plan)
        manifest_path = self.preparation / "manifest.json"
        manifest = read_json(manifest_path)
        manifest["files"]["report.json"] = sha256_file(self.plan_path)
        write_json(manifest_path, manifest)

    def test_explicit_binding_never_opens_bulgarian_and_preserves_all_files(self):
        before = {p: p.read_bytes() for p in self.root.rglob("*.json")}
        original_open = Path.open

        def guard(path, *args, **kwargs):
            if path == self.synthetic_bg or path.name == "NEVER-OPEN.bg.json":
                raise AssertionError("Bulgarian references must remain outside binding")
            return original_open(path, *args, **kwargs)

        with (
            patch.object(Path, "open", guard),
            patch("subprocess.Popen", side_effect=AssertionError("CPU only")),
        ):
            result = self.bind()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["unit_count"], len(self.translation["units"]))
        self.assertEqual(
            result["english_lineage"]["reference_quality_tier"], "human_reviewed_subtitle"
        )
        self.assertIsNone(result["model"]["actual_image_id"])
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_focused_adapter_scores_only_explicit_synthetic_reference(self):
        before = Path(self.job["transcript"]["path"]).read_bytes()
        with patch(
            "benchmarks.reference_evaluation.translation_metrics", return_value={"synthetic": True}
        ):
            report = evaluate_prepared_translation(
                self.plan_path, self.job["job_id"], self.run, self.synthetic_bg
            )
        self.assertEqual(report["issues"], [])
        self.assertEqual(report["metrics"], {"synthetic": True})
        self.assertEqual(report["source_reference_quality_tier"], "human_reviewed_subtitle")
        self.assertEqual(report["input_identity_status"], "matched_declared_fields")
        self.assertEqual(Path(self.job["transcript"]["path"]).read_bytes(), before)
        self.assertNotIn("reference_quality_tier", read_json(Path(self.job["transcript"]["path"])))

    def test_new_schema_cannot_bypass_adapter_via_unchecked_alias(self):
        result = evaluate_candidate(
            self.candidate,
            self.synthetic_bg,
            "translation-only",
            source_path=Path(self.job["transcript"]["path"]),
            run_dir=self.run,
        )
        self.assertIsNone(result["metrics"])
        self.assertIn("human-reviewed", " ".join(result["issues"]))

    def test_legacy_source_scoring_remains_unchanged(self):
        source_path = self.root / "legacy-source.json"
        write_json(
            source_path,
            {
                "schema_version": 1,
                "kind": "transcript",
                "language": "en",
                "input_provenance": "manually_corrected",
                "reference_quality_tier": "human_reviewed_subtitle",
                "input_identity": read_json(self.synthetic_bg)["input_identity"],
                "segments": [{"start": 0, "end": 1, "text": "Legacy."}],
            },
        )
        candidate_path = self.root / "legacy-candidate.json"
        write_json(
            candidate_path,
            {
                **self.translation,
                "source_transcript_sha256": sha256_file(source_path),
            },
        )
        with patch(
            "benchmarks.reference_evaluation.translation_metrics", return_value={"legacy": True}
        ):
            result = evaluate_candidate(
                candidate_path, self.synthetic_bg, "translation-only", source_path=source_path
            )
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["metrics"], {"legacy": True})
        self.assertNotIn("prepared_translation_binding", result)

    def test_immutable_source_or_unit_changes_are_rejected(self):
        for path in (
            Path(self.job["transcript"]["path"]),
            Path(self.job["frozen_units"]["path"]),
            self.run / "source-transcript.json",
            self.run / "units.json",
        ):
            with self.subTest(path=path.name):
                before = path.read_bytes()
                path.write_bytes(before + b"\n")
                with self.assertRaisesRegex(ValueError, "SHA256|copies differ"):
                    self.bind()
                path.write_bytes(before)

    def test_reference_identity_and_sample_audio_lineage_are_checked(self):
        for path in (
            self.source,
            self.sample_manifest,
            self.history / "inventory.json",
            self.history / "selection.json",
            self.history / "report.json",
        ):
            with self.subTest(path=path.name):
                before = path.read_bytes()
                path.write_bytes(before + b"\n")
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    self.bind()
                path.write_bytes(before)

    def test_plan_and_registration_membership_cannot_be_repointed(self):
        self.plan["selection"] = self.plan["inventory"]
        self.reseal_plan()
        with self.assertRaisesRegex(ValueError, "registration|metadata|selection"):
            self.bind()

    def test_audio_identity_mismatch_is_rejected_even_with_resealed_metadata(self):
        self.sample_document["artifacts"]["audio"]["sha256"] = "e" * 64
        write_json(self.sample_manifest, self.sample_document)
        # Repointing only the frozen plan cannot make its old registration endorse new metadata.
        self.plan["scenes"][0]["audio_sha256"] = "e" * 64
        self.reseal_plan()
        with self.assertRaisesRegex(ValueError, "SHA256|lineage"):
            self.bind()

    def test_request_model_strategy_and_generation_changes_are_rejected(self):
        mutations = [
            ("backend", "eurollm"),
            ("strategy", "segments"),
            ("max_new_tokens", 513),
            ("nllb_max_length", 300),
            ("repetition_penalty", 1.1),
            ("context_units", 2),
            ("frozen_units_sha256", "e" * 64),
            ("protected_terms", {"name": "leak"}),
        ]
        for key, value in mutations:
            with self.subTest(key=key):
                changed = copy.deepcopy(self.request)
                changed["experiment"][key] = value
                write_json(self.run / "request.json", changed)
                with self.assertRaisesRegex(ValueError, "request/configuration"):
                    self.bind()
        write_json(self.run / "request.json", self.request)
        self.manifest["models"]["nllb"]["files"]["weights.bin"]["sha256"] = "e" * 64
        write_json(self.run / "manifest.json", self.manifest)
        with self.assertRaisesRegex(ValueError, "model fingerprint"):
            self.bind()

    def test_missing_duplicate_reordered_or_empty_outputs_are_rejected(self):
        variants = []
        original = self.translation["units"]
        variants.append(original[:-1])
        variants.append([original[0], *original[:-1]])
        variants.append(list(reversed(original)))
        empty = copy.deepcopy(original)
        empty[0]["text"] = " \n "
        variants.append(empty)
        wrong_span = copy.deepcopy(original)
        wrong_span[0]["source_ownership"]["owned_char_span"][1] += 1
        variants.append(wrong_span)
        for outputs in variants:
            with self.subTest(outputs=outputs):
                write_json(self.candidate, {**self.translation, "units": outputs})
                with self.assertRaises(ValueError):
                    self.bind()

    def test_candidate_path_and_source_must_be_explicit_bound_artifacts(self):
        with patch.object(Path, "open", side_effect=AssertionError("No reference read")):
            result = evaluate_candidate(
                self.candidate, self.synthetic_bg, "asr-only", prepared_plan_path=self.plan_path
            )
        self.assertIn("translation-only", " ".join(result["issues"]))
        other = self.root / "same-bytes.json"
        shutil.copyfile(self.candidate, other)
        result = evaluate_candidate(
            other,
            self.synthetic_bg,
            "translation-only",
            source_path=Path(self.job["transcript"]["path"]),
            run_dir=self.run,
            prepared_plan_path=self.plan_path,
            prepared_job_id=self.job["job_id"],
        )
        self.assertIn("candidate differs", " ".join(result["issues"]))

    def test_legacy_candidate_reference_identity_checks_still_apply(self):
        reference = read_json(self.synthetic_bg)
        reference["input_identity"]["audio_sha256"] = "f" * 64
        write_json(self.synthetic_bg, reference)
        result = evaluate_prepared_translation(
            self.plan_path, self.job["job_id"], self.run, self.synthetic_bg
        )
        self.assertIsNone(result["metrics"])
        self.assertIn("audio_sha256", " ".join(result["issues"]))

    def test_unknown_jobs_and_changed_plan_manifest_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            bind_prepared_translation(self.plan_path, "other-job", self.run)
        self.plan_path.write_bytes(self.plan_path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "report/manifest"):
            self.bind()

    def test_preserved_verified_revision_retains_its_historical_parent(self):
        # Groundhog Day 02's existing verified revision was preserved, not newly
        # derived from itself. Its old embedded parent must remain unchanged.
        self.source_quality = "verified_verbatim"
        self.setUp()
        self.registration["references"][0]["original_reference"]["sha256"] = sha256_file(
            self.source
        )
        write_json(self.history / "report.json", self.registration)
        self.plan["registration"] = file_identity(self.history / "report.json")
        self.reseal_plan()
        result = self.bind()
        self.assertEqual(result["english_lineage"]["reference_quality_tier"], "verified_verbatim")
        self.assertEqual(read_json(self.source)["parent_reference_sha256"], "c" * 64)

    def test_saved_source_copy_can_be_projected_without_rewriting_it(self):
        source = self.run / "source-transcript.json"
        with patch(
            "benchmarks.reference_evaluation.translation_metrics", return_value={"synthetic": True}
        ):
            report = evaluate_candidate(
                self.candidate,
                self.synthetic_bg,
                "translation-only",
                source_path=source,
                run_dir=self.run,
                prepared_plan_path=self.plan_path,
                prepared_job_id=self.job["job_id"],
            )
        self.assertEqual(report["issues"], [])
        self.assertNotIn("input_identity", read_json(source))
