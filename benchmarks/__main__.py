"""Explicit benchmark commands, independent of the production Typer application."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .artifacts import read_json, select_sample, write_json, write_text
from .evaluation import compare_runs, evaluate_run, render_report
from .inspection import doctor, inventory
from .runner import run_experiment


def parser() -> argparse.ArgumentParser:
    app = argparse.ArgumentParser(description="Local SimpleSubGen baseline and isolated model experiments")
    commands = app.add_subparsers(dest="command", required=True)
    diagnostic = commands.add_parser("doctor", help="Read-only runtime/cache diagnostics")
    diagnostic.add_argument("--gpu-smoke", action="store_true", help="Explicit tiny CUDA test")
    diagnostic.add_argument("--model-path", action="append", type=Path)
    diagnostic.add_argument("--output", type=Path)
    listing = commands.add_parser("inventory", help="Probe explicit roots; never queue inference")
    listing.add_argument("roots", nargs="+", type=Path)
    listing.add_argument("--output", type=Path)
    for mode in ("run", "transcribe", "translate"):
        sub = commands.add_parser(mode, help=f"Explicit V1 {mode} in a unique run directory")
        if mode == "run":
            source = sub.add_mutually_exclusive_group(required=True)
            source.add_argument("--file", type=Path)
            source.add_argument("--manifest", type=Path)
            sub.add_argument("--sample", help="Exactly one manifest sample; no automatic sweep")
            sub.add_argument("--start", type=float)
            sub.add_argument("--duration", type=float)
        elif mode == "transcribe":
            sub.add_argument("--audio", required=True, type=Path)
            sub.add_argument("--language", help="Optional explicit source language")
        else:
            sub.add_argument("--transcript", required=True, type=Path)
        if mode != "transcribe":
            sub.add_argument("--targets", help="Comma-separated targets; otherwise existing config")
        sub.add_argument("--output-root", type=Path, default=Path("data/benchmarks"))
        sub.add_argument("--allow-download", action="store_true",
                         help="Allow online asset setup; this also executes real inference")
        sub.add_argument("--min-available-ram-mib", type=int, default=2048)
        sub.add_argument("--min-free-disk-gib", type=float, default=2.0)
    evaluation = commands.add_parser("evaluate", help="Evaluator-only reference access")
    evaluation.add_argument("--run", required=True, type=Path)
    evaluation.add_argument("--reference", type=Path)
    evaluation.add_argument("--output", type=Path)
    comparison = commands.add_parser("compare", help="Compare identical-input groups without ranking")
    comparison.add_argument("runs", nargs="+", type=Path)
    comparison.add_argument("--output", type=Path)
    from .asr_batch import add_commands as add_batch_commands
    from .dataset_cli import add_commands as add_dataset_commands
    from .experiment_cli import add_commands
    from .reference_review import add_commands as add_review_commands
    from .replay import add_commands as add_replay_commands

    add_commands(commands)
    add_dataset_commands(commands)
    add_replay_commands(commands)
    add_review_commands(commands)
    add_batch_commands(commands)
    batch_evaluation = commands.add_parser("asr-batch-evaluate", help="Evaluate explicitly bound development results")
    batch_evaluation.add_argument("--plan", required=True, type=Path)
    batch_evaluation.add_argument("--state", required=True, type=Path)
    batch_evaluation.add_argument("--output-root", required=True, type=Path)
    methodology = commands.add_parser("asr-methodology-evaluate", help="CPU-only paired legacy/dialogue matrix evaluation")
    methodology.add_argument("--plan", required=True, type=Path)
    methodology.add_argument("--state", required=True, type=Path)
    methodology.add_argument("--legacy-report", required=True, type=Path)
    methodology.add_argument("--output-root", required=True, type=Path)
    alignment_inputs = commands.add_parser("asr-alignment-prepare", help="Freeze reference-free development ASR bindings")
    alignment_inputs.add_argument("--plan", required=True, type=Path)
    alignment_inputs.add_argument("--state", required=True, type=Path)
    alignment_inputs.add_argument("--output", required=True, type=Path)
    alignment = commands.add_parser("asr-align", help="CPU-only reference-independent hypothesis correspondence")
    alignment.add_argument("--inputs", required=True, type=Path)
    alignment.add_argument("--output-root", required=True, type=Path)
    alignment.add_argument("--sample-id", action="append", help="Explicit development sample; repeat to select several")
    reviewed_registration = commands.add_parser("asr-register-reviewed", help="Register separate human-reviewed reference revisions")
    reviewed_registration.add_argument("--plan", required=True, type=Path)
    reviewed_registration.add_argument("--selection", required=True, type=Path)
    reviewed_registration.add_argument("--corrections-root", required=True, type=Path)
    reviewed_registration.add_argument("--output-root", required=True, type=Path)
    reviewed = commands.add_parser("asr-reviewed-evaluate", help="CPU-only revised-reference evaluation and retrospective scene oracle")
    reviewed.add_argument("--plan", required=True, type=Path)
    reviewed.add_argument("--state", required=True, type=Path)
    reviewed.add_argument("--selection", required=True, type=Path)
    reviewed.add_argument("--embedded-report", required=True, type=Path)
    reviewed.add_argument("--methodology-report", required=True, type=Path)
    reviewed.add_argument("--output-root", required=True, type=Path)
    disagreements = commands.add_parser("asr-reference-disagreements", help="Evaluation-only reference annotation of frozen correspondence")
    disagreements.add_argument("--alignment-report", required=True, type=Path)
    disagreements.add_argument("--selection", required=True, type=Path)
    disagreements.add_argument("--output-root", required=True, type=Path)
    bilingual = commands.add_parser("bilingual-review", help="Prepare local English/Bulgarian reference review")
    bilingual.add_argument("--inventory", required=True, type=Path)
    bilingual.add_argument("--selection", required=True, type=Path)
    bilingual.add_argument("--output-root", required=True, type=Path)
    preparation = commands.add_parser("translation-prepare", help="Prepare frozen English-only translation experiments without inference")
    preparation.add_argument("--inventory", required=True, type=Path)
    preparation.add_argument("--selection", required=True, type=Path)
    preparation.add_argument("--output-root", required=True, type=Path)
    dialogue = commands.add_parser("dialogue-reconstruct", help="CPU-only reconstruction of one explicit source artifact")
    dialogue.add_argument("--source", required=True, type=Path)
    dialogue.add_argument("--strategy", choices=["segments", "sentences", "blocks", "context", "bounded"], default="sentences")
    dialogue.add_argument("--max-chars", type=int)
    dialogue.add_argument("--min-chars", type=int)
    dialogue.add_argument("--target-chars", type=int)
    dialogue.add_argument("--max-seconds", type=float, default=45.0)
    dialogue.add_argument("--gap-seconds", type=float, default=1.5)
    dialogue.add_argument("--context-units", type=int, default=1)
    dialogue.add_argument("--output-root", required=True, type=Path)
    execution_init = commands.add_parser("translation-execution-init", help="Create resumable state for an immutable translation preparation")
    execution_init.add_argument("--plan", required=True, type=Path)
    execution_init.add_argument("--output-root", required=True, type=Path)
    translation_batch = commands.add_parser("translation-batch", help="Preview or sequentially execute explicit prepared translation jobs")
    translation_batch.add_argument("--plan", required=True, type=Path)
    translation_batch.add_argument("--state", required=True, type=Path)
    translation_batch.add_argument("--job-id", action="append")
    translation_batch.add_argument("--max-new-jobs", type=int)
    translation_batch.add_argument("--execute", action="store_true")
    translation_batch.add_argument("--retry-failed", action="store_true")
    translation_bind = commands.add_parser("translation-bind", help="Verify prepared translation lineage without reading Bulgarian references")
    translation_bind.add_argument("--plan", required=True, type=Path)
    translation_bind.add_argument("--job-id", required=True)
    translation_bind.add_argument("--run", required=True, type=Path)
    translation_bind.add_argument("--output", required=True, type=Path)
    translation_adopt = commands.add_parser("translation-execution-adopt", help="Explicitly bind a completed run after launcher bookkeeping failure")
    translation_adopt.add_argument("--plan", required=True, type=Path)
    translation_adopt.add_argument("--state", required=True, type=Path)
    translation_adopt.add_argument("--job-id", required=True)
    translation_adopt.add_argument("--attempt", required=True, type=Path)
    translation_adopt.add_argument("--run", required=True, type=Path)
    ai_references = commands.add_parser("translation-register-ai-references", help="Register a separate unverified AI-assisted Bulgarian evaluation cohort")
    ai_references.add_argument("--plan", required=True, type=Path)
    ai_references.add_argument("--review-directory", required=True, type=Path)
    ai_references.add_argument("--output-root", required=True, type=Path)
    cohort_evaluation = commands.add_parser("translation-cohort-evaluate", help="CPU-only paired evaluation of existing translations against both reference cohorts")
    cohort_evaluation.add_argument("--plan", required=True, type=Path)
    cohort_evaluation.add_argument("--state", required=True, type=Path)
    cohort_evaluation.add_argument("--cohort", required=True, type=Path)
    cohort_evaluation.add_argument("--output-root", required=True, type=Path)
    cohort_evaluation.add_argument("--semantic-assessment", type=Path)
    cohort_evaluation.add_argument("--parent-plan", type=Path,
                                   help="Explicit original preparation for a validated refinement child")
    matrix_comparison = commands.add_parser("translation-matrix-compare", help="Compare completed parent/child translation matrices without inference")
    matrix_comparison.add_argument("--parent-report", required=True, type=Path)
    matrix_comparison.add_argument("--child-report", required=True, type=Path)
    matrix_comparison.add_argument("--output-root", required=True, type=Path)
    subtitle_pilot = commands.add_parser("subtitle-reconstruct-pilot", help="CPU-only draft cues from three explicitly bound saved EuroLLM outputs")
    subtitle_pilot.add_argument("--plan", required=True, type=Path)
    subtitle_pilot.add_argument("--state", required=True, type=Path)
    subtitle_pilot.add_argument("--output-root", required=True, type=Path)
    subtitle_pilot.add_argument("--sample-id", action="append",
                                choices=["groundhog-day-02", "severance-01", "the-hateful-eight-03"])
    subtitle_pilot.add_argument("--max-lines", type=int)
    subtitle_pilot.add_argument("--max-line-chars", type=int)
    subtitle_pilot.add_argument("--preferred-cps", type=float)
    subtitle_pilot.add_argument("--warning-cps", type=float)
    subtitle_pilot.add_argument("--min-duration-seconds", type=float)
    subtitle_pilot.add_argument("--max-duration-seconds", type=float)
    subtitle_pilot.add_argument("--min-gap-seconds", type=float)
    terminology = commands.add_parser("source-terminology-prepare", help="Source-only English occurrence ledger; no target glossary or inference")
    terminology.add_argument("--plan", required=True, type=Path)
    terminology.add_argument("--output-root", required=True, type=Path)
    multilingual = commands.add_parser("multilingual-align", help="Offline CPU mBERT/SimAlign on exact saved development translation groups")
    multilingual.add_argument("--inputs", required=True, type=Path)
    multilingual.add_argument("--model", required=True, type=Path)
    multilingual.add_argument("--environment", required=True, type=Path)
    multilingual.add_argument("--output-root", required=True, type=Path)
    aligned_drafts = commands.add_parser("aligned-subtitle-drafts", help="Local partial SRT drafts with explicit unresolved content")
    aligned_drafts.add_argument("--alignment-report", required=True, type=Path)
    aligned_drafts.add_argument("--output-root", required=True, type=Path)
    alignment_evaluation = commands.add_parser("alignment-evaluate", help="Evaluation-only frozen bilingual correspondence judgments")
    alignment_evaluation.add_argument("--alignment-report", required=True, type=Path)
    alignment_evaluation.add_argument("--judgments", required=True, type=Path)
    alignment_evaluation.add_argument("--output-root", required=True, type=Path)
    phrase_drafts = commands.add_parser("phrase-reconstruction", help="Saved-evidence hierarchical display/acoustic subtitle comparison")
    phrase_drafts.add_argument("--alignment-report", required=True, type=Path)
    phrase_drafts.add_argument("--baseline-report", required=True, type=Path)
    phrase_drafts.add_argument("--acoustic-index", required=True, type=Path)
    phrase_drafts.add_argument("--output-root", required=True, type=Path)
    phrase_evaluation = commands.add_parser("phrase-evaluate", help="Evaluation-only independent phrase correspondence scoring")
    phrase_evaluation.add_argument("--input-packet", required=True, type=Path)
    phrase_evaluation.add_argument("--judgments", required=True, type=Path)
    phrase_evaluation.add_argument("--predictions", required=True, type=Path)
    phrase_evaluation.add_argument("--output-root", required=True, type=Path)
    integrated = commands.add_parser("integrated-pilot", help="One bounded original-Italian V2 subtitle pilot")
    integrated.add_argument("--recognition", required=True, choices=("saved-v1", "fresh-whisper"))
    integrated.add_argument("--previous-pilot", type=Path)
    integrated.add_argument("--reuse-stages", type=Path)
    integrated.add_argument("--output-root", required=True, type=Path)
    ambiguity = commands.add_parser("ambiguity-reconstruction", help="CPU-only reconstruction of the exact saved Italian pilot")
    ambiguity.add_argument("--pilot", type=Path, default=Path(
        "data/benchmarks/phase50-20261130/italian-fresh-whisper-20261130T105325-d1c8eceb967e/report.json"))
    ambiguity.add_argument("--output-root", type=Path, default=Path("data/benchmarks/phase51-20261130"))
    refinement = commands.add_parser("translation-refinement-prepare", help="Prepare twenty source-only translation jobs without inference")
    refinement.add_argument("--plan", required=True, type=Path, help="Exact original thirty-job preparation")
    refinement.add_argument("--output-root", required=True, type=Path)
    refinement.add_argument("--min-chars", type=int, default=250)
    refinement.add_argument("--target-chars", type=int, default=350)
    refinement.add_argument("--max-chars", type=int, default=500)
    quality = commands.add_parser("translation-quality-report", help="CPU-only review signals on explicitly bound saved outputs")
    quality.add_argument("--plan", required=True, type=Path)
    quality.add_argument("--state", required=True, type=Path)
    quality.add_argument("--output-root", required=True, type=Path)
    reference = commands.add_parser("benchmark-evaluate", help="Evaluator-only dataset scoring")
    reference.add_argument("--mode", required=True,
                           choices=["asr-only", "translation-only", "end-to-end"])
    reference.add_argument("--candidate", required=True, type=Path)
    reference.add_argument("--reference", required=True, type=Path)
    reference.add_argument("--source", type=Path, help="Verified English translation source artifact")
    reference.add_argument("--run", type=Path, help="Optional run manifest directory for input lineage")
    reference.add_argument("--output", type=Path)
    reference.add_argument("--methodology", choices=["legacy-v1", "dialogue-v1"], default="legacy-v1")
    reference.add_argument("--prepared-plan", type=Path, help="Explicit immutable translation preparation for source-schema compatibility")
    reference.add_argument("--prepared-job-id", help="Exact prepared translation job identity")
    return app


def _check_export(output: Path) -> None:
    if output.suffix.lower() != ".json":
        raise ValueError("Report exports must use a .json path")
    for path in (output, output.with_suffix(".md")):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {path}; choose a new report path")


def _emit(report: dict, output: Path | None) -> None:
    if output:
        _check_export(output)
        write_json(output, report)
        if report["kind"] in {"evaluation", "comparison"}:
            write_text(output.with_suffix(".md"), render_report(report))
        else:
            write_text(output.with_suffix(".md"), "# Benchmark " + report["kind"] + "\n\n```json\n"
                       + json.dumps(report.get("summary", report), ensure_ascii=False, indent=2)
                       + "\n```\n")
        print(f"Report: {output.resolve()}")
    elif report["kind"] in {"evaluation", "comparison"}:
        print(render_report(report))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


def _save_evaluation(run_dir: Path, reference: Path | None = None) -> dict:
    if read_json(run_dir / "manifest.json").get("kind") != "run":
        raise ValueError("Evaluation requires an existing benchmark run")
    report = evaluate_run(run_dir, reference)
    for name in ("evaluation.json", "evaluation.md"):
        path = run_dir / name
        if path.is_symlink():
            raise ValueError("Evaluation destination must not be a symlink")
    write_json(run_dir / "evaluation.json", report)
    write_text(run_dir / "evaluation.md", render_report(report))
    return report


def main(argv: list[str] | None = None) -> int:
    app = parser()
    args = app.parse_args(argv)
    try:
        if args.command == "doctor":
            _emit(doctor(args.gpu_smoke, args.model_path), args.output)
            return 0  # Findings, including missing GPU, are in the report.
        if args.command == "inventory":
            if args.output and any(args.output.resolve().is_relative_to(root.resolve())
                                   for root in args.roots if root.is_dir()):
                raise ValueError("Inventory reports must be outside the inventoried media roots")
            if args.output:
                _check_export(args.output)
            report = inventory(args.roots)
            _emit(report, args.output)
            return int(bool(report["errors"] or report["summary"]["probe_failures"]))
        if args.command == "evaluate":
            if args.output:
                _check_export(args.output)
            report = _save_evaluation(args.run.resolve(), args.reference)
            _emit(report, args.output)
            return int(bool(report["issues"] or report["status"] == "unreadable"))
        if args.command == "compare":
            _emit(compare_runs(args.runs), args.output)
            return 0
        if args.command == "experiment-reconcile":
            from .replay import dispatch

            return dispatch(args)
        if args.command in {"asr-review", "asr-reference-bind"}:
            from .reference_review import dispatch

            return dispatch(args)
        if args.command in {"asr-batch-plan", "asr-batch-run"}:
            from .asr_batch import dispatch

            return dispatch(args)
        if args.command == "asr-batch-evaluate":
            from .asr_batch_reports import evaluate_batch

            output = evaluate_batch(args.plan, args.state, args.output_root)
            print(f"Batch evaluation: {output}")
            statuses = read_json(output / "report.json")["summary"]["statuses"]
            return int(any(statuses.get(status, 0) for status in
                           ("evaluation_failed", "failed", "running", "excluded_holdout")))
        if args.command == "asr-methodology-evaluate":
            from .methodology_reports import evaluate_methodologies

            output = evaluate_methodologies(args.plan, args.state, args.legacy_report, args.output_root)
            print(f"Methodology report: {output}")
            return int(any(cell["status"] != "complete" for cell in read_json(output / "report.json")["cells"]))
        if args.command == "asr-alignment-prepare":
            from .cross_model_reports import prepare_inputs

            prepare_inputs(args.plan, args.state, args.output)
            print(f"Reference-free analysis inputs: {args.output.resolve()}")
            return 0
        if args.command == "asr-align":
            from .cross_model_reports import analyze_inputs

            output = analyze_inputs(args.inputs, args.output_root, args.sample_id)
            print(f"Cross-model analysis: {output}")
            return int(any(scene["status"] != "complete" for scene in read_json(output / "report.json")["samples"]))
        if args.command == "asr-register-reviewed":
            from .reviewed_references import register_references

            output = register_references(args.plan, args.selection, args.corrections_root, args.output_root)
            print(f"Registered reviewed references: {output}")
            return int(read_json(output).get("status") != "complete")
        if args.command == "asr-reviewed-evaluate":
            from .reviewed_evaluation import evaluate_reviewed

            output = evaluate_reviewed(args.plan, args.state, args.selection, args.embedded_report, args.methodology_report, args.output_root)
            print(f"Reviewed-reference evaluation: {output}")
            return int(any(cell["status"] != "complete" for cell in read_json(output / "report.json")["cells"]))
        if args.command == "asr-reference-disagreements":
            from .reference_disagreements import analyze_disagreements

            output = analyze_disagreements(args.alignment_report, args.selection, args.output_root)
            print(f"Reference-backed disagreement analysis: {output}")
            return int(read_json(output / "report.json").get("status") != "complete")
        if args.command == "bilingual-review":
            from .bilingual_review import create_bilingual_review

            output = create_bilingual_review(args.inventory, args.selection, args.output_root)
            print(f"Bilingual review: {output}")
            return 0
        if args.command == "translation-prepare":
            from .translation_preparation import prepare_translation

            output = prepare_translation(args.inventory, args.selection, args.output_root)
            print(f"Translation preparation: {output}")
            return 0
        if args.command == "dialogue-reconstruct":
            from .dialogue_reports import reconstruct_source

            bounded = {}
            if args.strategy == "bounded":
                bounded = {"min_chars": 250 if args.min_chars is None else args.min_chars,
                           "target_chars": 350 if args.target_chars is None else args.target_chars}
            elif args.min_chars is not None or args.target_chars is not None:
                raise ValueError("Minimum/target sizes apply only to bounded grouping")
            output = reconstruct_source(
                args.source, args.output_root, args.strategy, max_chars=args.max_chars,
                max_seconds=args.max_seconds, gap_seconds=args.gap_seconds,
                context_units=args.context_units, **bounded,
            )
            print(f"Dialogue reconstruction: {output}")
            return 0
        if args.command == "translation-execution-init":
            from .translation_execution import initialize_execution

            output = initialize_execution(args.plan, args.output_root)
            print(f"Translation execution state: {output}")
            return 0
        if args.command == "translation-batch":
            from .translation_execution import run_execution

            output = run_execution(
                args.plan, args.state, job_ids=args.job_id, max_new_jobs=args.max_new_jobs,
                execute=args.execute, retry_failed=args.retry_failed,
            )
            print(f"Translation invocation: {output}")
            return int(read_json(output / "report.json")["status"] != "complete")
        if args.command == "translation-bind":
            from .prepared_translation_evaluation import bind_prepared_translation

            _check_export(args.output)
            report = bind_prepared_translation(args.plan, args.job_id, args.run)
            _emit(report, args.output)
            return 0
        if args.command == "translation-execution-adopt":
            from .translation_execution import adopt_completed_run

            output = adopt_completed_run(args.plan, args.state, args.job_id, args.attempt, args.run)
            print(f"Translation adoption: {output}")
            return 0
        if args.command == "translation-register-ai-references":
            from .ai_assisted_references import register_ai_assisted

            output = register_ai_assisted(args.plan, args.review_directory, args.output_root)
            print(f"AI-assisted reference cohort: {output}")
            return 0
        if args.command == "translation-cohort-evaluate":
            from .translation_cohort_evaluation import evaluate_translation_cohorts

            output = evaluate_translation_cohorts(
                args.plan, args.state, args.cohort, args.output_root,
                semantic_assessment_path=args.semantic_assessment,
                **({"parent_plan_path": args.parent_plan} if args.parent_plan is not None else {}),
            )
            print(f"Translation cohort evaluation: {output}")
            return 0
        if args.command == "translation-matrix-compare":
            from .translation_comparison import compare_translation_matrices

            output = compare_translation_matrices(args.parent_report, args.child_report, args.output_root)
            print(f"Translation matrix comparison: {output}")
            return 0
        if args.command == "subtitle-reconstruct-pilot":
            from .subtitle_pilot import create_reconstruction_pilot

            configuration = {key: getattr(args, key) for key in (
                "max_lines", "max_line_chars", "preferred_cps", "warning_cps",
                "min_duration_seconds", "max_duration_seconds", "min_gap_seconds",
            ) if getattr(args, key) is not None}
            output = create_reconstruction_pilot(
                args.plan, args.state, args.output_root, sample_ids=args.sample_id,
                formatting_configuration=configuration,
            )
            print(f"Draft subtitle reconstruction: {output}")
            return 0
        if args.command == "source-terminology-prepare":
            from .source_terminology import prepare_source_terminology

            output = prepare_source_terminology(args.plan, args.output_root)
            print(f"Source-only terminology ledger: {output}")
            return 0
        if args.command == "multilingual-align":
            from .alignment_pilot import run_alignment_pilot

            output = run_alignment_pilot(args.inputs, args.model, args.environment, args.output_root)
            print(f"Offline multilingual alignment: {output}")
            return 0
        if args.command == "aligned-subtitle-drafts":
            from .alignment_pilot import create_aligned_drafts

            output = create_aligned_drafts(args.alignment_report, args.output_root)
            print(f"Experimental subtitle drafts: {output}")
            return 0
        if args.command == "alignment-evaluate":
            from .alignment_evaluation import evaluate_alignment

            output = evaluate_alignment(args.alignment_report, args.judgments, args.output_root)
            print(f"Alignment evaluation: {output}")
            return 0
        if args.command == "phrase-reconstruction":
            from .phrase_pilot import create_phrase_pilot

            output = create_phrase_pilot(args.alignment_report, args.baseline_report, args.acoustic_index, args.output_root)
            print(f"Hierarchical subtitle comparison: {output}")
            return 0
        if args.command == "phrase-evaluate":
            from .phrase_evaluation import evaluate_phrase_policies

            output = evaluate_phrase_policies(args.input_packet, args.judgments, args.predictions, args.output_root)
            print(f"Phrase correspondence evaluation: {output}")
            return 0
        if args.command == "integrated-pilot":
            from .integrated_pilot import run_pilot

            output = run_pilot(args.recognition, args.output_root, previous_pilot=args.previous_pilot, reuse_stages=args.reuse_stages)
            print(f"Integrated Italian pilot: {output}")
            return 0
        if args.command == "ambiguity-reconstruction":
            from .ambiguity_pilot import create_ambiguity_pilot

            output = create_ambiguity_pilot(args.pilot, args.output_root)
            print(f"Saved Italian ambiguity reconstruction: {output}")
            return 0
        if args.command == "translation-refinement-prepare":
            from .translation_refinement import prepare_refinement

            output = prepare_refinement(args.plan, args.output_root, min_chars=args.min_chars,
                                        target_chars=args.target_chars, max_chars=args.max_chars)
            print(f"Translation refinement preparation: {output}")
            return 0
        if args.command == "translation-quality-report":
            from .translation_quality_reports import quality_report

            output = quality_report(args.plan, args.state, args.output_root)
            print(f"Translation quality signals: {output}")
            return 0
        if args.command.startswith("experiment-"):
            from .experiment_cli import dispatch

            return dispatch(args)
        if args.command.startswith("dataset-"):
            from .dataset_cli import dispatch

            return dispatch(args)
        if args.command == "benchmark-evaluate":
            from .reference_evaluation import evaluate_candidate

            report = evaluate_candidate(args.candidate, args.reference, args.mode,
                                        source_path=args.source, run_dir=args.run,
                                        methodology=args.methodology,
                                        **({"prepared_plan_path": args.prepared_plan,
                                            "prepared_job_id": args.prepared_job_id}
                                           if args.prepared_plan or args.prepared_job_id else {}))
            _emit(report, args.output)
            return int(bool(report["issues"]))
        options = {
            "allow_download": args.allow_download,
            "min_available_ram_mib": args.min_available_ram_mib,
            "min_free_disk_gib": args.min_free_disk_gib,
        }
        if args.command == "run":
            if args.manifest:
                if not args.sample or args.start is not None or args.duration is not None:
                    raise ValueError("Manifest execution requires --sample and uses manifest bounds")
                sample = select_sample(args.manifest, args.sample)
                source = Path(sample.pop("file"))
                options.update(sample)
            else:
                if args.sample:
                    raise ValueError("--sample requires --manifest")
                source = args.file
                options.update(start=args.start if args.start is not None else 0.0,
                               duration=args.duration)
            options["targets"] = args.targets
        elif args.command == "transcribe":
            source = args.audio
            options["language"] = args.language
        else:
            source = args.transcript
            options["targets"] = args.targets
        run_dir = run_experiment(source, args.command, args.output_root, **options)
        _save_evaluation(run_dir)
        manifest = read_json(run_dir / "manifest.json")
        print(f"Run: {run_dir}")
        print(f"Status: {manifest['status']}")
        if manifest["error"]:
            print(manifest["error"], file=sys.stderr)
        return 0 if manifest["status"] == "complete" else 1
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"benchmark error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
