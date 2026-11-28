import contextlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmarks.artifacts import read_json, sha256_file
from benchmarks.assets import model_specification, prepare
from benchmarks.av_backend import AVBackend
from benchmarks.model_telemetry import generation_telemetry, observe_model
from benchmarks.translation_backends import TranslationBackend, context_messages


class AssetPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.destination = self.root / "new-checkpoint"
        self.commit = "a" * 40
        self.download_calls = []

    def tearDown(self):
        self.temporary.cleanup()

    def hub(self, *, omit_required=False, resolved=None):
        def snapshot(repository, **options):
            self.download_calls.append(("snapshot", repository, options))
            self.destination.mkdir()
            (self.destination / "model.safetensors").write_bytes(b"original weights")

        def auxiliary(repository, **options):
            self.download_calls.append(("auxiliary", repository, options))
            if not omit_required:
                (self.destination / options["filename"]).write_bytes(b"required native asset")

        self.info = Mock(return_value=SimpleNamespace(sha=resolved or self.commit))
        return SimpleNamespace(
            HfApi=lambda: SimpleNamespace(model_info=self.info),
            snapshot_download=snapshot,
            hf_hub_download=auxiliary,
        )

    def test_explicit_omni_variants_retain_required_auxiliary_hash_and_commit(self):
        with patch.dict(sys.modules, {"huggingface_hub": self.hub()}):
            identity = prepare("omni", self.destination, "main", variant="3b")
        self.assertEqual(identity["repository"], "Qwen/Qwen2.5-Omni-3B")
        self.assertEqual(identity["variant"], "3b")
        self.assertEqual(identity["revision"], self.commit)
        self.assertIn("*.pt", self.download_calls[0][2]["ignore_patterns"])
        self.assertEqual(self.download_calls[1][2]["filename"], "spk_dict.pt")
        self.assertEqual(self.download_calls[1][2]["revision"], self.commit)
        self.assertEqual(
            identity["files"]["spk_dict.pt"]["sha256"],
            sha256_file(self.destination / "spk_dict.pt"),
        )
        self.assertEqual(read_json(self.destination / "benchmark-model.json"), identity)
        self.assertEqual(model_specification("omni")["variant"], "7b")

    def test_missing_required_auxiliary_fails_and_preserves_partial_download(self):
        with (
            patch.dict(sys.modules, {"huggingface_hub": self.hub(omit_required=True)}),
            self.assertRaisesRegex(FileNotFoundError, "spk_dict.pt"),
        ):
            prepare("omni", self.destination, self.commit, variant="7b")
        self.assertEqual((self.destination / "model.safetensors").read_bytes(), b"original weights")
        self.assertFalse((self.destination / "benchmark-model.json").exists())

    def test_bad_variant_and_unresolved_commit_fail_before_downloading(self):
        with patch.dict(sys.modules, {"huggingface_hub": self.hub(resolved="main")}):
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                prepare("nllb", self.destination, "main", variant="3b")
            with self.assertRaisesRegex(ValueError, "immutable"):
                prepare("omni", self.destination, "main", variant="3b")
        self.assertEqual(self.download_calls, [])
        self.assertFalse(self.destination.exists())

    def test_existing_checkpoint_is_never_repaired_or_overwritten(self):
        self.destination.mkdir()
        original = self.destination / "spk_dict.pt"
        original.write_bytes(b"existing auxiliary")
        with (
            patch.dict(sys.modules, {"huggingface_hub": self.hub()}),
            self.assertRaises(FileExistsError),
        ):
            prepare("omni", self.destination, "main", variant="3b")
        self.assertEqual(original.read_bytes(), b"existing auxiliary")
        self.info.assert_not_called()
        self.assertEqual(self.download_calls, [])


class NativeTelemetryTests(unittest.TestCase):
    def test_quantized_storage_and_computation_are_separate_observations(self):
        model = SimpleNamespace(
            dtype="torch.bfloat16",
            parameters=lambda: iter(
                [
                    SimpleNamespace(dtype="torch.uint8", numel=lambda: 12),
                    SimpleNamespace(dtype="torch.bfloat16", numel=lambda: 6),
                ]
            ),
            config=SimpleNamespace(
                quantization_config={
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_compute_dtype": "float16",
                }
            ),
        )
        observed = observe_model(model)
        self.assertEqual(observed["model_dtype"], "bfloat16")
        self.assertEqual(observed["parameter_dtype_counts"], {"bfloat16": 6, "uint8": 12})
        self.assertEqual(observed["quantization"]["bnb_4bit_compute_dtype"], "float16")
        json.dumps(observed, allow_nan=False)

    def test_missing_native_evidence_is_null_with_reasons(self):
        model = SimpleNamespace()
        observed = observe_model(model)
        self.assertIsNone(observed["model_dtype"])
        self.assertTrue(observed["model_dtype_unavailable_reason"])
        native = generation_telemetry(
            model,
            SimpleNamespace(eos_token_id=2),
            [],
            output_tokens=0,
            output_sequence_tokens=0,
        )
        self.assertIsNone(native["configured_eos_token_ids"])
        self.assertIsNone(native["ended_with_eos"])
        self.assertTrue(native["ended_with_eos_unavailable_reason"])
        self.assertEqual(native["tokenizer_eos_token_ids"], [2])
        self.assertIsNone(native["native_stop_reason"])
        self.assertTrue(native["native_stop_reason_unavailable_reason"])

    def test_generation_config_eos_takes_precedence_over_tokenizer_and_limit_can_cooccur(self):
        model = SimpleNamespace(
            dtype="torch.bfloat16",
            generation_config=SimpleNamespace(eos_token_id=[7, 8]),
        )
        native = generation_telemetry(
            model,
            SimpleNamespace(eos_token_id=2),
            [4, 5, 8],
            output_tokens=3,
            output_sequence_tokens=8,
            max_new_tokens=3,
        )
        self.assertEqual(native["configured_eos_token_ids"], [7, 8])
        self.assertEqual(native["configured_eos_source"], "model.generation_config")
        self.assertTrue(native["ended_with_eos"])
        self.assertTrue(native["output_token_limit_reached"])
        self.assertEqual(
            native["termination_evidence"],
            [
                "configured_eos_at_final_token",
                "configured_token_limit_reached",
            ],
        )
        self.assertIsNone(native["native_stop_reason"])
        self.assertEqual(native["actual_model_dtype"], "bfloat16")

    def test_per_call_eos_override_and_encoder_decoder_sequence_limit(self):
        native = generation_telemetry(
            SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=2)),
            None,
            [1, 9],
            output_tokens=1,
            output_sequence_tokens=2,
            sequence_limit=2,
            generation_options={"eos_token_id": 9},
        )
        self.assertEqual(native["configured_eos_token_ids"], [9])
        self.assertTrue(native["sequence_limit_reached"])
        self.assertIsNone(native["output_token_limit_reached"])


class ModelRegressionTests(unittest.TestCase):
    def test_successful_manual_context_prompt_keeps_labeled_input_separate_from_example(self):
        messages = context_messages(
            {
                "unit_id": "u000001",
                "source_ids": ["s000001"],
                "text": "Focus dialogue.",
                "previous_text": "Previous dialogue.",
                "next_text": "Following dialogue.",
            },
            "English",
            "Bulgarian",
        )
        prompt = messages[0]["content"]
        self.assertIn("CURRENT DIALOGUE:\nFocus dialogue.", prompt)
        self.assertIn("PREVIOUS DIALOGUE:\nPrevious dialogue.", prompt)
        self.assertIn('"text": "<translation>"', prompt)
        self.assertNotIn('"current_dialogue":', prompt)

    def test_translategemma_loads_bf16_and_records_actual_native_dtype(self):
        tokenizer = SimpleNamespace()
        model = SimpleNamespace(
            to=lambda device: model,
            eval=lambda: None,
            dtype="torch.bfloat16",
            parameters=lambda: iter([]),
            config=SimpleNamespace(),
        )
        loader = Mock(return_value=model)
        factory = SimpleNamespace(from_pretrained=loader)
        processor = SimpleNamespace(
            from_pretrained=lambda *a, **k: SimpleNamespace(
                tokenizer=tokenizer,
            )
        )
        torch = SimpleNamespace(
            float16="torch.float16",
            float32="torch.float32",
            bfloat16="torch.bfloat16",
            cuda=SimpleNamespace(is_bf16_supported=lambda: True),
        )
        transformers = SimpleNamespace(
            AutoModelForCausalLM=None,
            AutoModelForSeq2SeqLM=None,
            AutoTokenizer=None,
            AutoModelForImageTextToText=factory,
            AutoProcessor=processor,
        )
        backend = TranslationBackend("translategemma", Path("/local"), {"device": "cuda"})
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            backend.load()
        self.assertEqual(loader.call_args.kwargs["torch_dtype"], "torch.bfloat16")
        self.assertEqual(backend.observed_settings["model_dtype"], "bfloat16")

    def test_omni_telemetry_uses_text_thinker_eos_configuration(self):
        class Tokens(list):
            @property
            def shape(self):
                return (1, len(self))

        class Batch(dict):
            def to(self, *args):
                return self

        class Processor:
            tokenizer = SimpleNamespace(eos_token_id=2)

            def __call__(self, **kwargs):
                return Batch(input_ids=Tokens([4, 5]))

            def apply_chat_template(self, *args, **kwargs):
                return "bounded prompt"

            def batch_decode(self, *args, **kwargs):
                return ["original hypothesis"]

        backend = AVBackend("omni", Path("/local"), {"language": "it", "max_new_tokens": 2})
        backend.processor = Processor()
        backend.model = SimpleNamespace(
            device="cuda",
            dtype="torch.float16",
            generation_config=SimpleNamespace(eos_token_id=99),
            thinker=SimpleNamespace(
                dtype="torch.float16",
                generation_config=SimpleNamespace(eos_token_id=[8, 9]),
            ),
            generate=lambda **kwargs: [Tokens([4, 5, 7, 9])],
        )
        with patch.dict(
            sys.modules,
            {
                "torch": SimpleNamespace(inference_mode=contextlib.nullcontext),
                "qwen_omni_utils": SimpleNamespace(process_mm_info=lambda *a, **k: ([], [], [])),
            },
        ):
            result = backend.recognize(Path("/bounded.wav"), None, None)
        self.assertEqual(result["text"], "original hypothesis")
        self.assertEqual(result["generation"]["configured_eos_token_ids"], [8, 9])
        self.assertTrue(result["generation"]["ended_with_eos"])
        self.assertTrue(result["generation"]["output_token_limit_reached"])
        self.assertIsNone(result["generation"]["native_stop_reason"])


if __name__ == "__main__":
    unittest.main()
