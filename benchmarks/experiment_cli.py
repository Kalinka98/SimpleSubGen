"""Lightweight argument contract for isolated experiments, separate from V1 defaults."""

from __future__ import annotations

import math
from pathlib import Path

from .artifacts import read_json, sha256_file, write_json, write_text
from .runner import run_experiment


def add_commands(commands) -> None:
    for task in ("translate", "asr", "av"):
        command = commands.add_parser(f"experiment-{task}", help=f"Offline experimental {task}")
        command.add_argument(
            "--backend",
            required=True,
            choices={
                "translate": ["nllb", "translategemma", "eurollm"],
                "asr": ["whisper", "parakeet", "qwen-asr"],
                "av": ["omni"],
            }[task],
        )
        command.add_argument("--model-path", required=True, type=Path)
        command.add_argument("--device", default="cuda")
        command.add_argument(
            "--model-note", help="Additional checkpoint provenance or compatibility caveat"
        )
        command.add_argument("--output-root", type=Path, help="Defaults to data/benchmarks/phase1/TASK")
        command.add_argument("--min-available-ram-mib", type=int, default=8192)
        command.add_argument("--min-free-disk-gib", type=float, default=10.0)
        command.add_argument("--min-free-vram-mib", type=int, default=2048)
        if task == "translate":
            command.add_argument("--transcript", required=True, type=Path)
            command.add_argument("--frozen-units", type=Path,
                                 help="Explicit English-only reconstruction artifact; never regroup it")
            command.add_argument("--frozen-units-sha256",
                                 help="Expected frozen artifact hash from the reviewed preparation plan")
            command.add_argument("--context-output", choices=["json", "plain"], default="json",
                                 help="Opt-in plain current-unit output; Python retains IDs")
            command.add_argument("--targets", default="en,bg")
            command.add_argument(
                "--strategy",
                choices=["segments", "sentences", "blocks", "context", "bounded"],
                default="sentences",
            )
            command.add_argument("--route", choices=["direct", "via-en"], default="direct")
            command.add_argument("--max-chars", type=int)
            command.add_argument("--min-chars", type=int)
            command.add_argument("--target-chars", type=int)
            command.add_argument("--block-seconds", type=float, default=45.0)
            command.add_argument("--gap-seconds", type=float, default=1.5)
            command.add_argument("--context-units", type=int, default=1)
            command.add_argument("--max-new-tokens", type=int, default=512)
            command.add_argument("--nllb-max-length", type=int, default=512)
            command.add_argument("--repetition-penalty", type=float, default=1.0)
            command.add_argument(
                "--protected-terms",
                help="JSON object of source names and accepted target spellings; screening only",
            )
        elif task == "asr":
            command.add_argument("--audio", required=True, type=Path)
            command.add_argument("--language", required=True)
            command.add_argument("--source-offset", type=float, default=0.0)
            command.add_argument("--origin-manifest", type=Path,
                                 help="Optional originating run manifest; hash-checked audio/video lineage only")
            command.add_argument("--chunk-seconds", type=float, default=30.0)
            command.add_argument("--chunk-strategy", choices=["fixed", "silence"], default="fixed")
            command.add_argument("--overlap-seconds", type=float, default=0.0,
                                 help="Explicit overlap experiment; initially compare 5 seconds")
            command.add_argument("--reconciliation-strategy",
                                 choices=["timestamp-iou", "midpoint-ownership"],
                                 default="timestamp-iou",
                                 help="Experimental within-model overlap reconciliation")
            command.add_argument("--audio-mode", choices=["original", "mono", "center", "channel"],
                                 default="original")
            command.add_argument("--audio-channel", type=int)
            command.add_argument("--enhancement", choices=["none", "highpass"], default="none")
            command.add_argument("--max-new-tokens", type=int, default=512)
        else:
            command.add_argument("--file", required=True, type=Path)
            command.add_argument("--language", required=True)
            command.add_argument("--start", required=True, type=float)
            command.add_argument("--duration", required=True, type=float)
            command.add_argument("--stream-index", required=True, type=int)
            command.add_argument(
                "--av-mode", required=True, choices=["recognize-audio", "recognize-av", "verify-av"]
            )
            command.add_argument("--candidate", type=Path)
            command.add_argument("--max-new-tokens", type=int, default=512)
    comparison = commands.add_parser(
        "experiment-compare", help="Compare experiments with frozen V1 artifacts"
    )
    comparison.add_argument("runs", nargs="+", type=Path)
    comparison.add_argument("--output", type=Path)
    evaluation = commands.add_parser(
        "experiment-evaluate", help="Reference access confined to evaluation"
    )
    evaluation.add_argument("--run", required=True, type=Path)
    evaluation.add_argument("--reference", type=Path)
    evaluation.add_argument("--output", type=Path)


def dispatch(args) -> int:
    if args.command == "experiment-evaluate":
        import json

        from .__main__ import _check_export
        from .phase1_evaluation import evaluate_experiment

        if args.output:
            _check_export(args.output)
        report = evaluate_experiment(args.run, args.reference)
        if args.output:
            write_json(args.output, report)
            write_text(
                args.output.with_suffix(".md"),
                "# Phase 1 evaluation\n\n```json\n"
                + json.dumps(report, ensure_ascii=False, indent=2)
                + "\n```\n",
            )
            print(f"Report: {args.output.resolve()}")
        else:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        return int(bool(report.get("issues")) or report.get("status") == "unreadable")
    if args.command == "experiment-compare":
        from .__main__ import _check_export
        from .phase1_reports import compare_experiments, render_experiment_report

        if args.output:
            _check_export(args.output)
        report = compare_experiments(args.runs)
        if args.output:
            write_json(args.output, report)
            write_text(args.output.with_suffix(".md"), render_experiment_report(report))
            print(f"Report: {args.output.resolve()}")
        else:
            print(render_experiment_report(report))
        return 0
    task = args.command.removeprefix("experiment-")
    if task == "translate":
        if args.max_chars is None:
            args.max_chars = 500 if args.strategy == "bounded" else 1200
        if args.strategy == "bounded":
            args.min_chars = 250 if args.min_chars is None else args.min_chars
            args.target_chars = 350 if args.target_chars is None else args.target_chars
        elif args.min_chars is not None or args.target_chars is not None:
            raise ValueError("Minimum/target character sizes apply only to the bounded experiment")
    spec = {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key
        not in {
            "command",
            "output_root",
            "min_available_ram_mib",
            "min_free_disk_gib",
            "file",
            "audio",
            "transcript",
        }
    }
    spec["task"] = task
    if args.min_free_vram_mib < 0:
        raise ValueError("GPU reserve must be nonnegative")
    if not args.model_path.exists():
        raise ValueError("--model-path must be prepared locally; inference never downloads")
    if task == "translate":
        import json

        from core.languages import get_language

        from .screening import screen_output
        from .units import validate_strategy

        validate_strategy(args.backend, args.strategy)
        if args.strategy == "bounded":
            if args.frozen_units is None:
                raise ValueError("Bounded translation requires explicitly prepared frozen units")
            if not 1 <= args.min_chars <= args.target_chars <= args.max_chars:
                raise ValueError("Bounded sizes require minimum <= target <= maximum")
        else:
            spec.pop("min_chars", None)
            spec.pop("target_chars", None)
        if args.context_output == "plain" and (args.backend != "eurollm" or args.strategy != "context"):
            raise ValueError("Plain context output requires the EuroLLM context strategy")
        # Preserve historical request defaults unless these new options are explicit.
        if args.context_output == "json":
            spec.pop("context_output", None)
        if args.frozen_units is None:
            spec.pop("frozen_units", None)
            spec.pop("frozen_units_sha256", None)
            if args.frozen_units_sha256:
                raise ValueError("An expected frozen-unit hash requires --frozen-units")
        if args.protected_terms:
            spec["protected_terms"] = json.loads(args.protected_terms)
            if not isinstance(spec["protected_terms"], dict):
                raise ValueError("Protected terms must be a JSON object")
            screen_output("", "", protected_terms=spec["protected_terms"])
        spec["targets"] = [get_language(t.strip()).iso639_1 for t in args.targets.split(",")]
        if not spec["targets"] or len(set(spec["targets"])) != len(spec["targets"]):
            raise ValueError("Translation targets must be unique")
        if (
            any(
                not math.isfinite(value) or value <= 0
                for value in (
                    args.max_new_tokens,
                    args.nllb_max_length,
                    args.repetition_penalty,
                    args.max_chars,
                    args.block_seconds,
                )
            )
            or args.nllb_max_length < 2
            or not math.isfinite(args.gap_seconds)
            or args.gap_seconds < 0
            or args.context_units < 0
        ):
            raise ValueError("Invalid translation bounds or decoding settings")
        source = args.transcript
        if args.frozen_units is not None:
            from .frozen_translation import read_frozen_units

            spec["frozen_units_sha256"] = args.frozen_units_sha256 or sha256_file(args.frozen_units)
            read_frozen_units(args.frozen_units, source, spec)
    else:
        from core.languages import get_language

        spec["language"] = get_language(args.language).iso639_1
        source = args.audio if task == "asr" else args.file
        if task == "asr":
            if (
                not math.isfinite(args.source_offset)
                or args.source_offset < 0
                or not 0 < args.chunk_seconds <= 30
            ):
                raise ValueError(
                    "ASR offset must be nonnegative and chunk length at most 30 seconds"
                )
            if args.max_new_tokens <= 0:
                raise ValueError("ASR max-new-tokens must be positive")
            if not math.isfinite(args.overlap_seconds) or not 0 <= args.overlap_seconds < args.chunk_seconds:
                raise ValueError("Overlap must be finite, nonnegative and less than chunk duration")
            if (args.audio_mode == "channel") != (args.audio_channel is not None):
                raise ValueError("Only channel audio mode accepts and requires --audio-channel")
            if args.audio_channel is not None and args.audio_channel < 0:
                raise ValueError("Audio channel must be nonnegative")
            if args.reconciliation_strategy == "midpoint-ownership" and args.backend != "parakeet":
                raise ValueError("Midpoint ownership requires native word timestamps; use Parakeet")
        else:
            if not math.isfinite(args.start) or args.start < 0 or not 0 < args.duration <= 15:
                raise ValueError(
                    "AV experiments require a bounded interval no longer than 15 seconds"
                )
            if (args.av_mode == "verify-av") != bool(args.candidate):
                raise ValueError("Only verify-av accepts and requires --candidate")
            if args.max_new_tokens <= 0:
                raise ValueError("max-new-tokens must be positive")
    run = run_experiment(
        source,
        args.command,
        args.output_root or Path("data/benchmarks/phase1") / task,
        experiment=spec,
        min_available_ram_mib=args.min_available_ram_mib,
        min_free_disk_gib=args.min_free_disk_gib,
    )
    manifest = read_json(run / "manifest.json")
    print(f"Run: {run}\nStatus: {manifest['status']}")
    if manifest.get("error"):
        print(manifest["error"])
    return 0 if manifest["status"] == "complete" else 1
