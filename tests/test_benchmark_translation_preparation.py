import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.artifacts import read_json, sha256_file, write_json
from benchmarks.translation_backends import context_messages
from benchmarks.translation_preparation import (
    CONDITIONS,
    SCENES,
    _model_evidence,
    _selected_sources,
    evaluation_design,
    prepare_translation,
)


class TranslationPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.history = self.root / "historical"
        self.inventory_path = self.history / "inventory.json"
        self.selection_path = self.history / "selection.json"
        scenes, samples = [], []
        for index, sample_id in enumerate(SCENES):
            path = self.history / "references" / f"{sample_id}.json"
            quality = "verified_verbatim" if index == 0 else "human_reviewed_subtitle"
            reference = {
                "schema_version": 1,
                "kind": "reference",
                "language": "en",
                "quality_tier": quality,
                "input_identity": {"audio_sha256": f"audio-{index}"},
                "segments": [
                    {"start": 0, "end": 1, "text": "  No, no."},
                    {"start": 1, "end": 2, "text": "Dr. Smith isn't leaving. "},
                    {"start": 2, "end": 3, "text": "Really? Next."},
                ],
                "bulgarian_reference": {"text": "FORBIDDEN_BULGARIAN_MARKER"},
            }
            write_json(path, reference)
            digest = sha256_file(path)
            scenes.append(
                {
                    "sample_id": sample_id,
                    "split": "development",
                    "english_source_eligible": True,
                    "scope_confirmation_required": False,
                    "english_source": {
                        "path": str(path),
                        "sha256": digest,
                        "quality_tier": quality,
                    },
                    "bulgarian_evaluation_reference": {
                        "path": str(self.root / "must-not-be-opened.bg.json"),
                        "sha256": "FORBIDDEN_BULGARIAN_MARKER",
                        "quality_tier": "unverified_embedded",
                    },
                }
            )
            samples.append(
                {
                    "sample_id": sample_id,
                    "split": "development",
                    "reference_path": str(path),
                    "reference_sha256": digest,
                    "reference_quality_tier": quality,
                    "audio_sha256": f"audio-{index}",
                }
            )
        self.inventory = {
            "schema_version": 1,
            "kind": "translation_evaluation_preparation",
            "scenes": scenes,
        }
        self.selection = {"schema_version": 1, "kind": "asr_selection", "samples": samples}
        self.save_bindings()
        self.models = {
            backend: {
                "model_path": str(self.root / "models" / backend),
                "entrypoint": "python",
                "image_id": "sha256:" + backend,
                "note": f"working {backend} recipe",
            }
            for backend in ("nllb", "translategemma", "eurollm")
        }

    def save_bindings(self):
        write_json(self.inventory_path, self.inventory)
        write_json(self.selection_path, self.selection)
        write_json(
            self.history / "report.json",
            {
                "schema_version": 1,
                "kind": "reviewed_reference_registration",
                "status": "complete",
                "translation_preparation": {
                    "path": str(self.inventory_path),
                    "sha256": sha256_file(self.inventory_path),
                },
                "selection": {
                    "path": str(self.selection_path),
                    "sha256": sha256_file(self.selection_path),
                },
            },
        )

    def prepare(self, root=None):
        with patch("benchmarks.translation_preparation._model_evidence", return_value=self.models):
            return prepare_translation(
                self.inventory_path, self.selection_path, root or self.root / "new"
            )

    def test_preparation_is_source_only_and_never_executes_or_reads_bulgarian(self):
        before = {p: p.read_bytes() for p in self.history.rglob("*.json")}
        with patch("subprocess.Popen", side_effect=AssertionError("No inference")):
            destination = self.prepare()
        report = read_json(destination / "report.json")
        self.assertEqual(report["status"], "prepared_no_inference")
        self.assertEqual(report["design"]["job_count"], 30)
        self.assertEqual(len(report["scenes"]), 5)
        self.assertTrue(all(job["status"] == "proposed_not_executed" for job in report["jobs"]))
        self.assertFalse((self.root / "must-not-be-opened.bg.json").exists())
        inputs = list((destination / "inference-inputs").rglob("*.json"))
        self.assertEqual(len(inputs), 25)
        for path in inputs:
            text = path.read_text()
            self.assertNotIn("FORBIDDEN_BULGARIAN_MARKER", text)
            self.assertNotIn("bulgarian_reference", text)
            self.assertNotIn("original_document", text)
            self.assertNotIn("must-not-be-opened", text)
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_frozen_units_keep_exact_ownership_and_shared_sentence_identity(self):
        destination = self.prepare()
        report = read_json(destination / "report.json")
        for scene in report["scenes"]:
            transcript = read_json(Path(scene["transcript"]["path"]))
            self.assertEqual(transcript["canonical_text"], transcript["text"])
            for identity in scene["frozen_units"].values():
                units = read_json(Path(identity["path"]))
                self.assertEqual(units["transcript_sha256"], scene["transcript"]["sha256"])
                self.assertEqual("".join(u["text"] for u in units["units"]), transcript["text"])
                for unit in units["units"]:
                    start, end = unit["owned_char_span"]
                    self.assertEqual(unit["text"], transcript["text"][start:end])
                    self.assertIsNone(unit["timing"]["word_timestamps"])
            jobs = [
                j
                for j in report["jobs"]
                if j["sample_id"] == scene["sample_id"] and j["strategy"] == "sentences"
            ]
            self.assertEqual(len(jobs), 3)
            self.assertEqual(len({j["frozen_units"]["sha256"] for j in jobs}), 1)
        self.assertEqual(
            [c[2] for c in CONDITIONS[:4]], ["segments", "sentences", "blocks", "context"]
        )

    def test_context_is_separate_and_commands_only_mount_two_english_files(self):
        report = read_json(self.prepare() / "report.json")
        context_job = next(j for j in report["jobs"] if j["strategy"] == "context")
        units = read_json(Path(context_job["frozen_units"]["path"]))["units"]
        self.assertTrue(any(u["previous_text"] or u["next_text"] for u in units))
        for unit in units:
            for ids in unit["context_unit_ids"].values():
                self.assertNotIn(unit["unit_id"], ids)
        for job in report["jobs"]:
            command = job["future_command_argv"]
            self.assertEqual(command[command.index("--network") + 1], "none")
            self.assertEqual(command[command.index("--pull") + 1], "never")
            self.assertIn("--memory=16g", command)
            self.assertIn("--memory-swap=16g", command)
            self.assertIn("--min-free-vram-mib", command)
            self.assertEqual(
                command[command.index("--frozen-units-sha256") + 1], job["frozen_units"]["sha256"]
            )
            mounts = [command[i + 1] for i, part in enumerate(command) if part == "--mount"]
            self.assertEqual(sum("dst=/input/" in mount for mount in mounts), 2)
            self.assertTrue(all("readonly" in m for m in mounts if "dst=/input/" in m))
            self.assertFalse(any("references" in m or "inventory" in m for m in mounts))
            if job["strategy"] == "context":
                self.assertEqual(job["backend"], "eurollm")
                self.assertEqual(command[command.index("--context-output") + 1], "plain")
            else:
                self.assertNotIn("--context-output", command)

    def test_repeated_preparations_are_new_and_hash_manifest_is_complete(self):
        first, second = self.prepare(), self.prepare()
        self.assertNotEqual(first, second)
        manifest = read_json(first / "manifest.json")
        for path, digest in manifest["files"].items():
            self.assertEqual(sha256_file(first / path), digest)
        self.assertEqual(len(manifest["files"]), 28)

    def test_identity_and_quality_mismatch_fail_before_export(self):
        changes = [
            ("reference_sha256", "changed"),
            ("reference_quality_tier", "verified_verbatim"),
            ("audio_sha256", "other-audio"),
            ("split", "holdout"),
        ]
        for key, value in changes:
            with self.subTest(key=key):
                previous = self.selection["samples"][1][key]
                self.selection["samples"][1][key] = value
                self.save_bindings()
                with self.assertRaises(ValueError):
                    self.prepare()
                self.selection["samples"][1][key] = previous
        self.assertFalse((self.root / "new").exists())

    def test_changed_source_and_scope_are_rejected(self):
        source_path = Path(self.inventory["scenes"][0]["english_source"]["path"])
        source_path.write_text(source_path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "English source changed"):
            self.prepare()
        self.inventory["scenes"][0]["scope_confirmation_required"] = True
        self.save_bindings()
        with self.assertRaisesRegex(ValueError, "source scope"):
            _selected_sources(self.inventory_path, self.selection_path)

    def test_inventory_and_selection_must_match_the_frozen_registration(self):
        for path in (self.inventory_path, self.selection_path):
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "frozen registration"):
                self.prepare()
            path.write_bytes(original)
        self.assertFalse((self.root / "new").exists())

    def test_historical_output_directories_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "historical"):
            self.prepare(self.history / "new-output")
        self.assertFalse((self.history / "new-output").exists())

    def test_model_evidence_uses_stats_and_saved_metadata_not_weight_reads(self):
        cache = self.root / "tiny-model"
        cache.mkdir()
        (cache / "weights.safetensors").write_bytes(b"not loaded")
        files = {"weights.safetensors": {"sha256": "historical-hash", "size_bytes": 10}}
        manifest = self.root / "historical-model.json"
        write_json(
            manifest,
            {
                "schema_version": 1,
                "status": "complete",
                "models": {"nllb": {"files": files, "precision": "float16"}},
            },
        )
        image = self.root / "image.txt"
        image.write_text("sha256:saved\n")
        specification = {
            "cache": str(cache),
            "historical_run": str(manifest),
            "image_id": "sha256:saved",
            "image_evidence": str(image),
            "entrypoint": "python",
            "precision": "float16",
            "note": "known recipe",
            "resolved_environment": None,
        }
        original_open = Path.open

        def restricted_open(path, *args, **kwargs):
            if path == cache / "weights.safetensors":
                raise AssertionError("Do not read model weights")
            return original_open(path, *args, **kwargs)

        with (
            patch("benchmarks.translation_preparation._MODEL_SPECS", {"nllb": specification}),
            patch.object(Path, "open", restricted_open),
        ):
            evidence = _model_evidence()["nllb"]
        self.assertEqual(evidence["current_asset_stats"]["weights.safetensors"]["size_bytes"], 10)
        self.assertIn("not rehashed", evidence["weight_integrity_status"])
        self.assertIsNone(evidence["revision"])

    def test_evaluation_rubric_covers_eight_dimensions_and_no_quality_promotion(self):
        design = evaluation_design()
        self.assertEqual(len(design["human_rubric"]["dimensions"]), 8)
        self.assertEqual(design["lexical_metrics"]["chrf_plus_plus"]["word_order"], 2)
        self.assertIn("not definitive", design["lexical_metrics"]["limitations"])
        self.assertIn("Evaluation-only", design["bulgarian_reference_policy"])
        self.assertIn("timing", " ".join(design["separate_from_translation_quality"]))


class PlainContextPromptTests(unittest.TestCase):
    def setUp(self):
        self.unit = {
            "unit_id": "u42",
            "source_ids": ["r1"],
            "text": "No, no.",
            "previous_text": "Wait.",
            "next_text": "Go.",
        }

    def test_default_json_prompt_is_byte_identical_to_historical_labeled_prompt(self):
        prompt = context_messages(self.unit, "English", "Bulgarian")[0]["content"]
        self.assertEqual(
            hashlib.sha256(prompt.encode()).hexdigest(),
            "ef89c748605c21a45c8793a0be73f8a0aef66a72aa37dcab7c482724cfc0d160",
        )

    def test_plain_context_does_not_request_generated_ids_and_retains_ownership_instruction(self):
        before = copy.deepcopy(self.unit)
        prompt = context_messages(self.unit, "English", "Bulgarian", output_format="plain")[0][
            "content"
        ]
        self.assertIn("PREVIOUS DIALOGUE:\nWait.", prompt)
        self.assertIn("CURRENT DIALOGUE:\nNo, no.", prompt)
        self.assertIn("FOLLOWING DIALOGUE:\nGo.", prompt)
        self.assertIn("Do not translate the neighboring dialogue", prompt)
        self.assertIn("as plain text", prompt)
        self.assertNotIn('"unit_id"', prompt)
        self.assertNotIn("u42", prompt)
        self.assertEqual(self.unit, before)

    def test_unrecognized_context_format_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "json or plain"):
            context_messages(self.unit, "English", "Bulgarian", output_format="yaml")


if __name__ == "__main__":
    unittest.main()
