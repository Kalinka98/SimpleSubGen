import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmarks.__main__ import main, parser


class Phase3CliTests(unittest.TestCase):
    def test_preparation_commands_use_only_explicit_frozen_inputs(self):
        for command, module, function in (
            ("bilingual-review", "bilingual_review", "create_bilingual_review"),
            ("translation-prepare", "translation_preparation", "prepare_translation"),
        ):
            with self.subTest(command=command), \
                 patch(f"benchmarks.{module}.{function}", return_value=Path("new-pack")) as prepare, \
                 patch("benchmarks.__main__.run_experiment", side_effect=AssertionError("inference")), \
                 redirect_stdout(io.StringIO()):
                result = main([command, "--inventory", "frozen-inventory.json", "--selection",
                               "reviewed-selection.json", "--output-root", "new-output"])
            self.assertEqual(result, 0)
            prepare.assert_called_once_with(Path("frozen-inventory.json"),
                                            Path("reviewed-selection.json"), Path("new-output"))

    def test_dialogue_command_passes_exact_bounds_without_inference(self):
        with patch("benchmarks.dialogue_reports.reconstruct_source", return_value=Path("new-dialogue")) as reconstruct, \
             patch("benchmarks.__main__.run_experiment", side_effect=AssertionError("inference")), \
             redirect_stdout(io.StringIO()):
            result = main(["dialogue-reconstruct", "--source", "saved.json", "--strategy", "context",
                           "--max-chars", "400", "--max-seconds", "20", "--gap-seconds", "2",
                           "--context-units", "2", "--output-root", "new-output"])
        self.assertEqual(result, 0)
        reconstruct.assert_called_once_with(
            Path("saved.json"), Path("new-output"), "context", max_chars=400,
            max_seconds=20.0, gap_seconds=2.0, context_units=2,
        )

    def test_preparation_has_no_inference_or_download_option(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser().parse_args(["translation-prepare", "--inventory", "a", "--selection", "b",
                                 "--output-root", "c", "--allow-download"])

    def test_experiment_historical_defaults_and_explicit_plain_option(self):
        required = ["experiment-translate", "--backend", "eurollm", "--model-path", "/model",
                    "--transcript", "/input/transcript.json"]
        historical = parser().parse_args(required)
        self.assertIsNone(historical.frozen_units)
        self.assertEqual(historical.context_output, "json")
        prepared = parser().parse_args(required + ["--strategy", "context", "--context-output", "plain",
                                                   "--frozen-units", "/input/units.json"])
        self.assertEqual(prepared.frozen_units, Path("/input/units.json"))
        self.assertEqual(prepared.context_output, "plain")

    def test_plain_context_rejects_unsupported_model_before_runner(self):
        with tempfile.TemporaryDirectory() as temp, \
             patch("benchmarks.experiment_cli.run_experiment", side_effect=AssertionError("inference")) as run, \
             redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            result = main(["experiment-translate", "--backend", "nllb", "--model-path", temp,
                           "--transcript", "unused.json", "--strategy", "sentences",
                           "--context-output", "plain"])
        self.assertEqual(result, 2)
        run.assert_not_called()
