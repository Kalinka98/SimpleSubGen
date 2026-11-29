"""Small CPU-only saved-output pilot. No references are passed to reconstruction.

Identity validation reuses existing prepared/run binding; there is no new executor,
model loader, translation selection, subtitle publication or reference editor here.
"""
from __future__ import annotations

import copy
import html
import shlex
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .artifacts import artifact_path, file_identity, read_json, sha256_file, utc_now, write_json, write_text
from .prepared_translation_evaluation import bind_prepared_translation
from .translation_execution import _identity_matches, _observed_precision, _plan, _validate_saved_binding

PILOT_SCENES = ("groundhog-day-02", "severance-01", "the-hateful-eight-03")
VERSION = "saved-subtitle-reconstruction-pilot-v1"


def _bound_scenes(plan_path: Path, state_path: Path, sample_ids: list[str]) -> tuple[dict, list[dict]]:
    plan, identity = _plan(plan_path)
    state = read_json(state_path)
    if (state.get("kind") != "translation_execution_state"
            or not _identity_matches(state.get("plan", {}), plan_path)
            or set(state.get("jobs", {})) != {j["job_id"] for j in plan["jobs"]}):
        raise ValueError("Saved state must bind the exact immutable preparation and job IDs")
    result = []
    for sample_id in sample_ids:
        jobs = [job for job in plan["jobs"] if job.get("job_id") == sample_id + "--eurollm-bounded"]
        if len(jobs) != 1:
            raise ValueError("Pilot requires one explicitly prepared EuroLLM bounded job per scene")
        job = jobs[0]
        if (job.get("sample_id") != sample_id or job.get("condition") != "eurollm-bounded"
                or job.get("backend") != "eurollm" or job.get("strategy") != "bounded"
                or job.get("route") != "direct" or job.get("target_language") != "bg"):
            raise ValueError("Pilot configuration differs from the approved saved bounded condition")
        entry = state["jobs"][job["job_id"]]
        if entry.get("status") != "complete":
            raise ValueError("Pilot consumes completed saved runs only; it never retries or executes")
        saved = entry.get("binding") or {}
        _validate_saved_binding(saved, job)
        binding = bind_prepared_translation(plan_path, job["job_id"], Path(saved["run_path"]))
        precision = _observed_precision("eurollm", binding["model"])
        if not precision["matches_prepared_precision"]:
            raise ValueError("Saved primary condition does not have observed NF4/FP16 precision")
        if (binding["run_id"] != saved["run_id"]
                or not _identity_matches(binding["candidate"], Path(saved["artifacts"]["translation.bg.json"]["path"]))):
            raise ValueError("Prepared candidate differs from the completed state's explicit run binding")
        sample_identity = binding["english_lineage"]["sample_manifest"]
        if not _identity_matches(sample_identity, Path(sample_identity["path"])):
            raise ValueError("Original sample-manifest identity changed")
        sample_path = Path(sample_identity["path"])
        sample = read_json(sample_path)
        audio = sample["artifacts"]["audio"]
        if audio["sha256"] != binding["english_lineage"]["input_identity"]["audio_sha256"]:
            raise ValueError("Audio navigation identity differs from the saved English lineage")
        result.append({
            "sample_id": sample_id, "job_id": job["job_id"], "binding": binding,
            "observed_precision": precision,
            "saved_execution_provenance": {
                key: copy.deepcopy(saved.get(key))
                for key in ("run_id", "run_path", "image_id", "image_identity_note", "execution_evidence")
            },
            "audio": {**audio, "path": str(artifact_path(sample_path.parent, audio["path"]).resolve()),
                      "verification": "Immutable sample-manifest lineage; audio not reopened or modified"},
        })
    return identity, result


def _safe_output(output_root: Path, plan_path: Path, state_path: Path, scenes: list[dict]) -> Path:
    root = output_root.resolve()
    protected = {plan_path.resolve().parent, state_path.resolve().parent}
    for scene in scenes:
        binding = scene["binding"]
        protected.add(Path(binding["candidate"]["path"]).parent)
        protected.add(Path(binding["english_lineage"]["sample_manifest"]["path"]).parent)
        protected.add(Path(binding["english_lineage"]["reviewed_english_source"]["path"]).parent)
    if any(root.is_relative_to(path) for path in protected):
        raise ValueError("Draft outputs must stay outside original preparations, runs and sample/reference storage")
    return root


def create_reconstruction_pilot(
    plan_path: Path, state_path: Path, output_root: Path, *,
    sample_ids: list[str] | None = None, configuration: dict | None = None,
    formatting_configuration: dict | None = None,
) -> Path:
    """Consume exact completed state identities; create a separate immutable draft revision."""
    from .subtitle_formatting import format_target_phrase, restore_display
    from .subtitle_reconstruction import reconstruct_translation

    selected = list(PILOT_SCENES) if sample_ids is None else list(sample_ids)
    if not selected or len(selected) != len(set(selected)) or set(selected) - set(PILOT_SCENES):
        raise ValueError("Select distinct authorized development pilot scenes only")
    selected = [sample for sample in PILOT_SCENES if sample in selected]
    plan_path, state_path = plan_path.resolve(strict=True), state_path.resolve(strict=True)
    identity, scenes = _bound_scenes(plan_path, state_path, selected)
    root = _safe_output(output_root, plan_path, state_path, scenes)
    documents = []
    for scene in scenes:
        binding = scene["binding"]
        document = reconstruct_translation(
            read_json(Path(binding["candidate"]["path"])),
            read_json(Path(binding["frozen_units"]["path"])),
            read_json(Path(binding["transcript"]["path"])),
            translation_identity=binding["candidate"], configuration=configuration,
            audio_identity=binding["english_lineage"]["input_identity"],
        )
        # Formatting attaches a separate view and never mutates the lossless ledger.
        display = _format_document(document, format_target_phrase, restore_display, formatting_configuration)
        documents.append({**scene, "reconstruction": document, "display": display})
    destination = root / ("subtitle-reconstruction-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12])
    destination.mkdir(parents=True, exist_ok=False)
    summaries = []
    for scene in documents:
        name = scene["sample_id"] + ".json"
        write_json(destination / name, {"schema_version": 1, "kind": "saved_subtitle_draft_scene", **scene})
        write_text(destination / (scene["sample_id"] + ".md"), render_scene(scene))
        summaries.append({"sample_id": scene["sample_id"], "job_id": scene["job_id"],
                          "run_id": scene["binding"]["run_id"], "candidate": scene["binding"]["candidate"],
                          "artifact": file_identity(destination / name), **_summary(scene["reconstruction"], scene["display"])})
    report = {
        "schema_version": 1, "kind": "saved_subtitle_reconstruction_pilot", "version": VERSION,
        "status": "draft_requires_review", "created_at": utc_now(), "plan": identity,
        "state": file_identity(state_path), "scenes": summaries,
        "configuration": copy.deepcopy(documents[0]["reconstruction"]["configuration"]),
        "formatting_configuration": copy.deepcopy(documents[0]["display"]["configuration"]),
        "implementation_sha256": {name: sha256_file(Path(__file__).with_name(name)) for name in
                                   ("subtitle_pilot.py", "subtitle_reconstruction.py", "subtitle_formatting.py")},
        "inference_performed": False, "references_used_as_alignment_inputs": False,
        "publication_eligible": False,
        "limitations": [
            "Correspondence is a deterministic proposal, never semantic verification; anchor-poor and ambiguous relationships remain unresolved.",
            "Timing is typed source evidence, not target word alignment; navigation windows are not display times.",
            "Every generated target character remains owned exactly once in original order; display whitespace is separately reversible.",
            "Readability policies are provisional diagnostics, with no automatic retiming, condensation, corrections or SRT/media publication.",
        ],
    }
    write_json(destination / "report.json", report)
    write_text(destination / "report.md", render_pilot(report))
    files = ["report.json", "report.md", *[s["sample_id"] + ext for s in summaries for ext in (".json", ".md")]]
    write_json(destination / "manifest.json", {"schema_version": 1, "kind": "subtitle_reconstruction_pilot_manifest",
        "files": {name: sha256_file(destination / name) for name in files},
        "inputs": {"plan": identity, "state": report["state"],
                   "translations": [s["candidate"] for s in summaries]},
    })
    return destination


def _text(value) -> str:
    return html.escape(str(value)).replace("|", "&#124;").replace("\n", "<br>")


def _listen(audio: dict, intervals: list[dict]) -> str:
    commands = []
    for interval in intervals:
        start, end = interval.get("start_seconds"), interval.get("end_seconds")
        if start is not None and end is not None and end > start:
            commands.append(f"ffplay -nodisp -autoexit -ss {start:.3f} -t {end-start:.3f} {shlex.quote(audio['path'])}")
    return "\n".join(commands)


def _format_document(document: dict, formatter, restore, configuration: dict | None) -> dict:
    views, previous = [], None
    resolved_config = formatter("", configuration=configuration)["configuration"]
    for unit in document["units"]:
        for cue in unit["draft_cues"]:
            timing = cue["timing"]
            start, end = timing["start_seconds"], timing["end_seconds"]
            duration = end - start if start is not None and end is not None else None
            view = formatter(cue["text"], configuration=resolved_config, duration_seconds=duration)
            if restore(view) != cue["text"]:
                raise AssertionError("Draft display failed exact target-character restoration")
            gap = {"seconds": None, "status": "unassessed", "reason": "First cue or adjacent cue timing unresolved"}
            if previous is not None and previous["end_seconds"] is not None and start is not None:
                seconds = start - previous["end_seconds"]
                gap = {"seconds": seconds, "status": "below_provisional_minimum" if seconds < resolved_config["min_gap_seconds"] else "within_provisional_policy",
                       "reason": "Adjacent draft candidates only; no retiming or silence inference"}
            views.append({"cue_id": cue["cue_id"], "unit_id": unit["unit_id"],
                          "translation_char_span": cue["translation_char_span"],
                          "display": view, "inter_cue_gap": gap})
            previous = timing
    return {"method": "separate_reversible_display_view", "configuration": resolved_config,
            "reconstruction_id": document["reconstruction_id"], "cues": views,
            "all_original_text_recoverable": True,
            "timing_changed": False, "content_changed": False}


def _summary(document: dict, display: dict) -> dict:
    cues = [cue for unit in document["units"] for cue in unit["draft_cues"]]
    relations = [relation for unit in document["units"] for relation in unit["correspondences"]]
    return {
        "group_count": len(document["units"]), "draft_cue_count": len(cues),
        "source_phrase_count": sum(len(u["source_phrases"]) for u in document["units"]),
        "target_phrase_count": sum(len(u["target_phrases"]) for u in document["units"]),
        "anchored_correspondence_candidates": sum(r["status"] == "anchored_candidate" for r in relations),
        "unresolved_correspondence_regions": sum(r["status"] != "anchored_candidate" for r in relations),
        "draft_source_anchor_times": sum(c["timing"]["status"] == "draft_source_anchor" for c in cues),
        "unresolved_cue_times": sum(c["timing"]["status"] != "draft_source_anchor" for c in cues),
        "line_overflow_cues": sum(bool(c["display"]["diagnostics"]["overflow_lines"]) for c in display["cues"]),
        "reading_speed_assessable_cues": sum(c["display"]["diagnostics"]["cps"] is not None for c in display["cues"]),
        "content_coverage": document["content_coverage"],
        "display_reversible": display["all_original_text_recoverable"],
    }


def render_scene(scene: dict) -> str:
    reconstruction, display = scene["reconstruction"], scene["display"]
    binding = scene["binding"]
    views = {v["cue_id"]: v for v in display["cues"]}
    lines = [f"# Draft reconstruction — {scene['sample_id']}", "",
             f"Job `{scene['job_id']}`; exact saved run `{binding['run_id']}`.", "",
             f"Translation SHA256 `{binding['candidate']['sha256']}`.",
             f"Frozen English unit SHA256 `{binding['frozen_units']['sha256']}`.", "",
             "Experimental source/target correspondence and display candidates; no semantic correction or publication. Null cue times are unresolved. Audio seek windows provide navigation only.", "",
             "Readability policy (provisional): `" + str(display["configuration"]) + "`.", "",
             "Content coverage: `" + str(reconstruction["content_coverage"]) + "`. Every displayed cue can restore its exact original generated substring.", ""]
    for unit in reconstruction["units"]:
        lines += [f"## Owned group {unit['unit_id']}", "",
                  f"Original English canonical span `{unit['owned_source_char_span']}`. Target span offsets below are relative to this exact generated unit's text.", "",
                  "### Source phrases and evidence", "",
                  "| Source phrase | Canonical span | Exact English | Existing record/timing evidence |",
                  "| --- | --- | --- | --- |"]
        for phrase in unit["source_phrases"]:
            a, b = phrase["canonical_char_span"]
            records = [r for r in unit["source_records"] if r["canonical_char_span"][0] < b and r["canonical_char_span"][1] > a]
            evidence = [{"record_id": r["record_id"], "recognition_id": r["recognition_id"], "timing": r["timing"], "clipped_source_record": r["clipped_source_record"]} for r in records]
            lines.append(f"| `{phrase['phrase_id']}` | `{phrase['canonical_char_span']}` | {_text(phrase['text'])} | {_text(evidence)} |")
        lines += ["", "### Correspondence proposals", "",
                  "| ID | Source phrases | Target phrases | Relationship / status | Limitations |",
                  "| --- | --- | --- | --- | --- |"]
        for relation in unit["correspondences"]:
            lines.append(f"| `{relation['correspondence_id']}` | {_text(relation['source_phrase_ids'])} | {_text(relation['target_phrase_ids'])} | {_text(relation['relationship'])} / {_text(relation['status'])} | {_text(relation['uncertainty'])} |")
        lines += ["", "### Target draft cues and reversible display", "",
                  "| Cue / target span | Bulgarian display | Draft time / CPS | Lines / diagnostics | Timing uncertainty |",
                  "| --- | --- | --- | --- | --- |"]
        for cue in unit["draft_cues"]:
            view = views[cue["cue_id"]]
            formatting = view["display"]
            diagnostics, timing = formatting["diagnostics"], cue["timing"]
            time = f"{timing['status']}: {timing['start_seconds']}–{timing['end_seconds']}; CPS {diagnostics['cps']}"
            notes = {"line_lengths": diagnostics["line_lengths"], "flags": diagnostics["flags"],
                     "unassessed": diagnostics["unassessed_constraints"], "cps_reason": diagnostics["cps_reason"], "gap": view["inter_cue_gap"]}
            lines.append(f"| `{cue['cue_id']}` / `{cue['translation_char_span']}` | {_text(formatting['display_text'])} | {_text(time)} | {_text(notes)} | {_text(timing['uncertainty'])} |")
        seek = unit["audio_seek_window"]
        listen = _listen(scene["audio"], [seek])
        if listen:
            lines += ["", f"Audio navigation window `{seek['start_seconds']:.3f}–{seek['end_seconds']:.3f}` seconds, clip relative. This group envelope is **not a display time**:", "", "```bash", listen, "```", ""]
    lines += ["", "The JSON preserves exact original translation text/raw output, all phrase spans, source records, typed timing, anchor evidence, unresolved relationships and reversible whitespace edits. No SRT is generated.", ""]
    return "\n".join(lines)


def render_pilot(report: dict) -> str:
    lines = ["# Saved-output subtitle reconstruction pilot", "",
             "Three authorized development scenes; saved EuroLLM NF4 bounded outputs only. No inference, reference-based alignment or media publication.", "",
             "| Scene | Run | Groups | Draft cues | Anchored links | Draft times | Unresolved times | Line overflows | Coverage |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in report["scenes"]:
        lines.append(f"| [{row['sample_id']}]({row['sample_id']}.md) | `{row['run_id']}` | {row['group_count']} | {row['draft_cue_count']} | {row['anchored_correspondence_candidates']} | {row['draft_source_anchor_times']} | {row['unresolved_cue_times']} | {row['line_overflow_cues']} | {row['content_coverage']['exactly_once_in_original_order']} |")
    lines += ["", "A missing timing or lexical anchor is an unresolved relationship, not evidence that dialogue is absent. Matching punctuation/counts cannot establish semantic equivalence. Readability defaults are provisional. All target text is retained; no proportional timing, automatic correction or published subtitle cues.", ""]
    return "\n".join(lines)
