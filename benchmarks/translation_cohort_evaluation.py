"""CPU-only paired evaluation of explicitly bound translations and BG cohorts.

References and optional source-based assessments stay in the evaluation process.
No inference command, model, prompt builder or subprocess is invoked here.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .artifacts import file_identity, read_json, sha256_file, utc_now, write_json, write_text
from .prepared_translation_evaluation import bind_prepared_translation
from .phase1_evaluation import _reference_text
from .reference_evaluation import _candidate_text, evaluate_candidate
from .translation_execution import _validate_saved_binding


def _matches(identity: dict, path: Path) -> bool:
    return (
        Path(identity["path"]).resolve() == path.resolve()
        and identity["sha256"] == sha256_file(path)
    )


def _corpus_metrics(pairs: list[tuple[str, str]]) -> dict:
    try:
        from sacrebleu.metrics import BLEU, CHRF
    except ImportError:
        return {"chrf_plus_plus": None, "bleu": None,
                "reason": "Use the isolated evaluation environment with sacrebleu==2.5.1"}
    references, hypotheses = zip(*pairs, strict=True)
    chrf = CHRF(char_order=6, word_order=2, beta=2)
    bleu = BLEU(tokenize="13a", effective_order=False)
    return {
        "chrf_plus_plus": chrf.corpus_score(list(hypotheses), [list(references)]).score,
        "bleu": bleu.corpus_score(list(hypotheses), [list(references)]).score,
        "signature": {"chrf_plus_plus": str(chrf.get_signature()), "bleu": str(bleu.get_signature())},
        "scene_count": len(pairs),
        "unit": "Each scene is one lexical pair; no invented cue alignment or arithmetic mean of BLEU",
        "semantic_accuracy": None,
    }


def evaluate_translation_cohorts(
    plan_path: Path, state_path: Path, cohort_path: Path, output_root: Path,
    *, semantic_assessment_path: Path | None = None, parent_plan_path: Path | None = None,
) -> Path:
    """Evaluate only successful explicit state bindings; pending jobs stay pending."""
    from .ai_assisted_references import read_ai_assisted_cohort

    plan_path, state_path, cohort_path = (
        path.resolve(strict=True) for path in (plan_path, state_path, cohort_path)
    )
    plan, state = read_json(plan_path), read_json(state_path)
    cohort = read_ai_assisted_cohort(cohort_path)
    child_binding = None
    if parent_plan_path is not None:
        from .child_translation_evaluation import bind_child_reference_cohort

        child_binding = bind_child_reference_cohort(plan_path, parent_plan_path, cohort_path, cohort)
    if (
        state.get("kind") != "translation_execution_state"
        or not _matches(state["plan"], plan_path)
        or (child_binding is None and not _matches(cohort["plan"], plan_path))
    ):
        raise ValueError("Execution state and reference cohort must bind the exact immutable preparation")
    by_id = {job["job_id"]: job for job in plan["jobs"]}
    if set(by_id) != set(state["jobs"]):
        raise ValueError("Execution state job IDs differ from the prepared matrix")
    refs = {row["sample_id"]: row for row in cohort["references"]}
    if len(refs) != len(cohort["references"]) or set(refs) != {s["sample_id"] for s in plan["scenes"]}:
        raise ValueError("Reference cohort must cover the exact prepared development scenes")
    protected = [plan_path.parent, cohort_path.parent]
    if child_binding is not None:
        protected.append(Path(child_binding["parent_preparation"]["path"]).parent)
    for row in cohort["references"]:
        protected.extend(Path(row[key]["path"]).parent for key in ("original_reference", "english_source"))
    output_root = output_root.resolve()
    if any(output_root.is_relative_to(path.resolve()) for path in protected):
        raise ValueError("Evaluation output must stay outside immutable preparation/reference directories")
    rows, groups = [], defaultdict(list)
    statuses = []
    for job in plan["jobs"]:
        entry = state["jobs"][job["job_id"]]
        statuses.append({"job_id": job["job_id"], "status": entry["status"]})
        if entry["status"] != "complete":
            continue
        binding = entry.get("binding") or {}
        _validate_saved_binding(binding, job)
        run = Path(binding["run_path"])
        prepared = bind_prepared_translation(plan_path, job["job_id"], run)
        reference_row = refs[job["sample_id"]]
        if child_binding is not None:
            inherited = next(row for row in child_binding["scenes"] if row["sample_id"] == job["sample_id"])
            if (not _matches(inherited["child_transcript"], Path(prepared["transcript"]["path"]))
                    or prepared["english_lineage"] != inherited["english_lineage"]
                    or not _matches(inherited["child_frozen_units"][job["strategy"]],
                                    Path(prepared["frozen_units"]["path"]))):
                raise ValueError("Candidate differs from the explicit child English/lineage/unit binding")
        for key in ("transcript", "english_source"):
            identity = prepared["transcript"] if key == "transcript" else prepared["english_lineage"]["reviewed_english_source"]
            if child_binding is not None and key == "transcript":
                # Exact bytes were checked against the explicit parent's distinct
                # manifest-bound path; no general same-hash path alias is accepted.
                continue
            if not _matches(reference_row[key], Path(identity["path"])) or reference_row[key]["sha256"] != identity["sha256"]:
                raise ValueError("Reference cohort identifies a different frozen English source")
        if child_binding is None and not _matches(reference_row["frozen_units"][job["strategy"]], Path(prepared["frozen_units"]["path"])):
            raise ValueError("Reference cohort identifies different frozen translation units")
        candidate_path = Path(prepared["candidate"]["path"])
        candidate_text, _ = _candidate_text(read_json(candidate_path))
        paired = []
        for name, key in (("original_embedded", "original_reference"), ("ai_assisted_text_review", "reference")):
            reference_path = Path(reference_row[key]["path"])
            result = evaluate_candidate(
                candidate_path, reference_path, "translation-only",
                source_path=Path(job["transcript"]["path"]), run_dir=run,
                prepared_plan_path=plan_path, prepared_job_id=job["job_id"],
            )
            if result["issues"]:
                raise ValueError(f"{job['job_id']} / {name}: {result['issues']}")
            reference_text, _ = _reference_text(read_json(reference_path))
            groups[(job["condition"], name, result["reference_quality"]["tier"])].append((reference_text, candidate_text))
            paired.append({"cohort": name, "reference": file_identity(reference_path), "evaluation": result})
        rows.append({"job_id": job["job_id"], "sample_id": job["sample_id"],
                     "condition": job["condition"], "run_id": binding["run_id"],
                     "prepared_plan": file_identity(plan_path),
                     "candidate": prepared["candidate"], "transcript": prepared["transcript"],
                     "frozen_units": prepared["frozen_units"], "unit_count": prepared["unit_count"],
                     "model": prepared["model"], "configuration": prepared["configuration"],
                     "paired_evaluations": paired})
    if not rows:
        raise ValueError("No completed, explicitly bound translation candidates to evaluate")
    semantic = None
    if semantic_assessment_path is not None:
        # This is a separately authored qualitative artifact, never a learned metric
        # or a reference-based lexical score. Validate its exact candidate set below.
        from .translation_semantic_assessment import validate_semantic_assessment

        semantic = validate_semantic_assessment(semantic_assessment_path, rows)
    destination = output_root / ("translation-cohort-evaluation-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12])
    destination.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1, "kind": "translation_cohort_evaluation", "status": "complete",
        "created_at": utc_now(), "plan": file_identity(plan_path), "execution_state": file_identity(state_path),
        "reference_cohort": file_identity(cohort_path), "candidates": rows, "planned_jobs": statuses,
        "evaluated_candidate_count": len(rows), "evaluated_reference_pairs": 2 * len(rows),
        "unexecuted_job_count": sum(row["status"] != "complete" for row in statuses),
        "corpus_metrics": [
            {"condition": condition, "cohort": name, "reference_quality_tier": tier,
             "metrics": _corpus_metrics(pairs)}
            for (condition, name, tier), pairs in sorted(groups.items())
        ],
        "source_semantic_assessment": semantic,
        "inference_performed": False,
        "limitations": [
            "Both cohorts remain unverified; AI text review does not verify audio or establish a unique correct Bulgarian rendering.",
            "chrF++/BLEU measure lexical overlap only. Valid faithful and natural alternatives may score lower; no winner is selected.",
            "Raw original embedded text can contain markup, condensed dialogue, on-screen text and clipped cues; cohort score changes combine those effects with semantic edits.",
            "Candidate units have source ownership spans, not target subtitle timestamps; readability and synchronization remain unavailable.",
            "Reference-specific ambiguities and clip limits remain in the separate evaluation cohort; English inputs are unchanged.",
            "Only completed exact state bindings are evaluated. Pending jobs are reported without execution, model loading or generated replacements.",
        ],
        "implementation_sha256": sha256_file(Path(__file__)),
        "reference_limitations": {row["sample_id"]: row.get("limitations", []) for row in cohort["references"]},
    }
    if child_binding is not None:
        report["child_reference_binding"] = child_binding
    write_json(destination / "report.json", report)
    write_text(destination / "report.md", render_cohort_report(report))
    write_json(destination / "manifest.json", {
        "schema_version": 1, "kind": "translation_cohort_evaluation_manifest",
        "files": {name: sha256_file(destination / name) for name in ("report.json", "report.md")},
        "inputs": {"plan": report["plan"], "state": report["execution_state"], "cohort": report["reference_cohort"]},
    })
    return destination


def render_cohort_report(report: dict) -> str:
    lines = ["# Translation reference cohort comparison", "",
             f"{report['evaluated_candidate_count']} existing candidates; {report['evaluated_reference_pairs']} paired evaluations; {report['unexecuted_job_count']} jobs unexecuted. No inference performed.", "",
             "Both reference cohorts retain unverified quality. Lexical similarity is not semantic accuracy; no condition is selected.", "",
             "| Sample | Condition | Reference cohort | chrF++ | BLEU |", "| --- | --- | --- | ---: | ---: |"]
    for row in report["candidates"]:
        for pair in row["paired_evaluations"]:
            metrics = pair["evaluation"]["metrics"]
            values = ["unavailable" if metrics[key] is None else f"{metrics[key]:.4f}" for key in ("chrf_plus_plus", "bleu")]
            lines.append(f"| {row['sample_id']} | {row['condition']} | {pair['cohort']} | {' | '.join(values)} |")
    lines += ["", "Source-based semantic assessment is recorded separately from reference overlap.", ""]
    if report["source_semantic_assessment"]:
        lines.append(f"Assessment artifact: `{report['source_semantic_assessment']['identity']['path']}`")
    else:
        lines.append("No source-based assessment artifact attached; no semantic score is inferred from lexical metrics.")
    lines += ["", "## Limitations", ""] + [f"- {item}" for item in report["limitations"]]
    return "\n".join(lines) + "\n"
