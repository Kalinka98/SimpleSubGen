"""CPU-only preparation of source-isolated translation experiments.

This module creates a proposed plan and English-only exports. It never invokes
Docker, loads a model, reads Bulgarian reference files or runs inference.
"""

from __future__ import annotations

import copy
import importlib.metadata
import shlex
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .artifacts import file_identity, read_json, sha256_file, utc_now, write_json, write_text

SCENES = (
    "groundhog-day-02",
    "severance-01",
    "severance-02",
    "the-hateful-eight-03",
    "world-war-z-03",
)
PARAMETERS = {
    "max_chars": 1200,
    "max_seconds": 45.0,
    "gap_seconds": 1.5,
    "context_units": 1,
}
CONDITIONS = (
    ("eurollm-segments", "eurollm", "segments"),
    ("eurollm-sentences", "eurollm", "sentences"),
    ("eurollm-blocks", "eurollm", "blocks"),
    ("eurollm-context", "eurollm", "context"),
    ("nllb-sentences", "nllb", "sentences"),
    ("translategemma-sentences", "translategemma", "sentences"),
)
_ROOT = Path(__file__).resolve().parent.parent
_MODEL_SPECS = {
    "nllb": {
        "cache": "data/benchmarks/models/nllb-200-distilled-600M",
        "historical_run": "data/benchmarks/phase1/runs/20261127T171804-49d8f2c8f460/manifest.json",
        "image_id": "sha256:842c2a4ea134224e4daeb7478632a2ce1295d576c8b1d8eca97f56b8404f13ed",
        "image_evidence": "data/benchmarks/datasets/expanded-asr-20261128/batch-plan.v2.json",
        "entrypoint": "/app/.venv/bin/python",
        "precision": "float16",
        "note": "Mixed tokenizer/config and SafeTensors snapshots; no single upstream revision is claimed",
        "resolved_environment": None,
    },
    "translategemma": {
        "cache": "data/benchmarks/models/translategemma-4b-authorized-v2",
        "historical_run": "data/benchmarks/phase1/translate/runs/20261128T060741-6808d7cd5752/manifest.json",
        "image_id": "sha256:42716c35ed61ed9a13ffbd3a0df93f80a4d64abfe0192b0e02ac0991997c8cdf",
        "image_evidence": "data/benchmarks/phase1/preparation/translategemma-image.txt",
        "entrypoint": "python",
        "precision": "bfloat16",
        "note": "Retain the successful CUDA BF16 loader; Phase 1 FP16 outputs were empty",
        "resolved_environment": "data/benchmarks/phase1/preparation/translategemma-freeze.txt",
    },
    "eurollm": {
        "cache": "data/benchmarks/models/eurollm-9b",
        "historical_run": "data/benchmarks/phase1/translate/runs/20261128T061542-4ad387d88a71/manifest.json",
        "image_id": "sha256:e2b3107a9e8d81540ec2dcf63d12982cd1d249dfcfa243e26fd92902409096af",
        "image_evidence": "data/benchmarks/phase1/preparation/image-eurollm.json",
        "entrypoint": "python",
        "precision": "NF4 double quantization",
        "note": "Original cached checkpoint, NF4 double quantization, float16 compute; labeled source context",
        "resolved_environment": "data/benchmarks/phase1/preparation/resolved-eurollm.freeze.txt",
    },
}
_UNIT_KEYS = {
    "unit_id",
    "source_ids",
    "source_indices",
    "start",
    "end",
    "text",
    "owned_char_span",
    "source_spans",
    "recognition_unit_ids",
    "timing",
    "timing_kind",
    "context_unit_ids",
    "context_source_ids",
    "previous_text",
    "next_text",
    "context_omissions",
    "boundary_reason",
    "oversize",
    "screening_notes",
    "input_characters",
    "strategy",
}


def _new_json(path: Path, value: dict) -> None:
    if path.exists():
        raise ValueError(f"Refusing to replace an existing preparation artifact: {path}")
    write_json(path, value)


def _model_evidence() -> dict:
    """Use saved identities and current file sizes; never fingerprint/load weights."""
    result = {}
    for backend, specification in _MODEL_SPECS.items():
        cache = (_ROOT / specification["cache"]).resolve()
        historical_path = _ROOT / specification["historical_run"]
        historical = read_json(historical_path)
        if historical.get("status") != "complete":
            raise ValueError(f"Historical {backend} feasibility run was not complete")
        identity = historical["models"][backend]
        if identity.get("precision") != specification["precision"]:
            raise ValueError(f"Historical {backend} precision differs from the working recipe")
        files = identity["files"]
        stats = {}
        for name, expected in files.items():
            path = (cache / name).resolve()
            if not path.is_relative_to(cache):
                raise ValueError("Model evidence path escapes the selected cache")
            stat = path.stat()
            if not path.is_file() or stat.st_size != expected["size_bytes"]:
                raise ValueError(f"Cached {backend} file has changed size: {name}")
            stats[name] = {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        preparation_path = cache / "benchmark-model.json"
        preparation_identity = None
        if preparation_path.is_file():
            preparation = read_json(preparation_path)
            if preparation.get("files") != files:
                raise ValueError(f"Cached {backend} preparation differs from historical evidence")
            preparation_identity = file_identity(preparation_path)
        image_path = _ROOT / specification["image_evidence"]
        # These are text metadata, not an assertion about today's Docker daemon.
        if specification["image_id"] not in image_path.read_text(encoding="utf-8"):
            raise ValueError(f"Saved {backend} image evidence does not contain the pinned image")
        environment = specification["resolved_environment"]
        result[backend] = {
            "backend": backend,
            "model_path": str(cache),
            "repository": identity.get("repository"),
            "revision": identity.get("revision"),
            "precision": specification["precision"],
            "note": specification["note"],
            "image_id": specification["image_id"],
            "image_evidence": file_identity(image_path),
            "image_availability": "Saved immutable image identity; Docker availability not checked during CPU preparation",
            "entrypoint": specification["entrypoint"],
            "historical_run": file_identity(historical_path),
            "historical_model_identity": copy.deepcopy(identity),
            "historical_resources": copy.deepcopy(historical.get("resources", {})),
            "asset_preparation": preparation_identity,
            "current_asset_stats": stats,
            "weight_integrity_status": "Sizes checked; weight SHA256 values are historical, not rehashed in this preparation. The inference runner fingerprints assets before loading",
            "resolved_environment": file_identity(_ROOT / environment) if environment else None,
        }
    return result


def _selected_sources(inventory_path: Path, selection_path: Path) -> list[dict]:
    inventory = read_json(inventory_path)
    selection = read_json(selection_path)
    if inventory.get("kind") != "translation_evaluation_preparation":
        raise ValueError("Use the explicit Phase 2.1 translation preparation inventory")
    if selection.get("kind") != "asr_selection":
        raise ValueError("Expected the reviewed selection binding")
    selected = []
    for sample_id in SCENES:
        scenes = [s for s in inventory["scenes"] if s.get("sample_id") == sample_id]
        samples = [s for s in selection["samples"] if s.get("sample_id") == sample_id]
        if len(scenes) != 1 or len(samples) != 1:
            raise ValueError(f"Expected exactly one inventory/selection entry for {sample_id}")
        scene, sample = scenes[0], samples[0]
        if scene.get("split") != "development" or sample.get("split") != "development":
            raise ValueError("Translation preparation accepts selected development scenes only")
        if not scene.get("english_source_eligible") or scene.get("scope_confirmation_required"):
            raise ValueError(f"English source scope is not ready: {sample_id}")
        source = scene["english_source"]
        source_path = Path(source["path"]).resolve(strict=True)
        if source_path != Path(sample["reference_path"]).resolve(strict=True):
            raise ValueError(f"English reference path does not match selection: {sample_id}")
        if source["sha256"] != sample["reference_sha256"]:
            raise ValueError(f"English reference identity does not match selection: {sample_id}")
        actual_identity = file_identity(source_path)
        if actual_identity["sha256"] != source["sha256"]:
            raise ValueError(f"English source changed: {sample_id}")
        reference = read_json(source_path)
        if reference.get("kind") != "reference" or reference.get("language") != "en":
            raise ValueError("Translation-only preparation requires an English reference")
        tier = reference.get("quality_tier")
        if tier not in {"human_reviewed_subtitle", "verified_verbatim"}:
            raise ValueError("English source must have an explicit reviewed quality declaration")
        if source.get("quality_tier") != tier or sample.get("reference_quality_tier") != tier:
            raise ValueError(f"English reference quality declaration differs: {sample_id}")
        if reference.get("input_identity", {}).get("audio_sha256") != sample["audio_sha256"]:
            raise ValueError(f"Reviewed English source belongs to different audio: {sample_id}")
        # Deliberately do not open, stat or hash scene['bulgarian_evaluation_reference'].
        selected.append(
            {
                "sample_id": sample_id,
                "source_path": source_path,
                "source_identity": actual_identity,
                "reference": reference,
                "quality_tier": tier,
                "audio_sha256": sample["audio_sha256"],
            }
        )
    return selected


def _registration_binding(inventory_path: Path, selection_path: Path) -> dict:
    """Bind both supplied inputs to their completed immutable registration."""
    report_path = inventory_path.resolve().parent / "report.json"
    registration = read_json(report_path)
    if (
        registration.get("kind") != "reviewed_reference_registration"
        or registration.get("status") != "complete"
    ):
        raise ValueError("Expected the completed Phase 2.1 registration beside the inventory")
    for key, supplied in (
        ("translation_preparation", inventory_path),
        ("selection", selection_path),
    ):
        expected = registration.get(key, {})
        if Path(expected.get("path", "")).resolve() != supplied.resolve() or expected.get(
            "sha256"
        ) != sha256_file(supplied):
            raise ValueError(f"The frozen registration identifies a different {key}")
    return file_identity(report_path)


def _command(job: dict, model: dict, output_path: Path) -> list[str]:
    parameters = job.get("parameters", PARAMETERS)
    command = [
        "docker",
        "run",
        "--rm",
        "--pull",
        "never",
        "--gpus",
        "all",
        "--network",
        "none",
        "--pid=host",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,exec,size=1g",
        "--memory=16g",
        "--memory-swap=16g",
        "--cpus=4",
        "--security-opt",
        "label=disable",
        "--user",
        "__CURRENT_UID_GID__",
        "-e",
        "HOME=/tmp",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
        "-e",
        "HF_HUB_DISABLE_TELEMETRY=1",
        "-e",
        "HF_HOME=/tmp/hf",
        "-e",
        "TORCH_HOME=/tmp/torch",
        "-e",
        "TARGET_LANGUAGES=en,bg",
        "-e",
        "PREFERRED_AUDIO_LANGUAGE=en,fr,it,es,ja,de",
    ]
    mounts = [
        (_ROOT / "benchmarks", "/app/benchmarks", True),
        (Path(job["transcript"]["path"]), "/input/transcript.json", True),
        (Path(job["frozen_units"]["path"]), "/input/units.json", True),
        (Path(model["model_path"]), "/model", True),
        (output_path, "/output", False),
    ]
    for source, destination, readonly in mounts:
        mount = f"type=bind,src={source},dst={destination}"
        if readonly:
            mount += ",readonly"
        command.extend(["--mount", mount])
    command.extend(
        [
            "--entrypoint",
            model["entrypoint"],
            model["image_id"],
            "-m",
            "benchmarks",
            "experiment-translate",
            "--backend",
            job["backend"],
            "--model-path",
            "/model",
            "--transcript",
            "/input/transcript.json",
            "--frozen-units",
            "/input/units.json",
            "--frozen-units-sha256",
            job["frozen_units"]["sha256"],
            "--targets",
            "bg",
            "--strategy",
            job["strategy"],
            "--route",
            "direct",
            "--max-chars",
            str(parameters["max_chars"]),
            "--block-seconds",
            str(parameters["max_seconds"]),
            "--gap-seconds",
            str(parameters["gap_seconds"]),
            "--context-units",
            str(parameters["context_units"]),
            "--max-new-tokens",
            "512",
            "--nllb-max-length",
            "512",
            "--repetition-penalty",
            "1.0",
            "--min-available-ram-mib",
            "8192",
            "--min-free-disk-gib",
            "10",
            "--min-free-vram-mib",
            "2048",
            "--output-root",
            "/output",
            "--model-note",
            model["note"],
        ]
    )
    if job["strategy"] == "context":
        command.extend(["--context-output", "plain"])
    if job["strategy"] == "bounded":
        command.extend(["--min-chars", str(parameters["min_chars"]),
                        "--target-chars", str(parameters["target_chars"])])
    return command


def _shell_command(command: list[str]) -> str:
    # Keep command JSON literal and shell expansion separate. No path is evaluated.
    return " ".join(
        '"$(id -u):$(id -g)"' if part == "__CURRENT_UID_GID__" else shlex.quote(part)
        for part in command
    )


def evaluation_design() -> dict:
    try:
        sacrebleu_version = importlib.metadata.version("sacrebleu")
    except importlib.metadata.PackageNotFoundError:
        sacrebleu_version = None
    dimensions = {
        "semantic_preservation": "Preserve statements, intentions, qualifications and causal meaning",
        "omissions": "Identify missing words, phrases or turns using current owned English text",
        "unsupported_additions": "Identify invented information, explanations and translated neighbor leakage",
        "names_and_terminology": "Check names, titles, repeated domain terms and stable reference without reference-derived glossaries",
        "negation_and_relationships": "Check polarity, who does what to whom, pronouns, formality and speaker relationships",
        "natural_bulgarian": "Judge grammatical, natural Bulgarian independently of reference wording",
        "idiomatic_language": "Judge idioms, humor and register without demanding literal reference imitation",
        "dialogue_continuity": "Judge references across turns, terminology consistency and contextual coherence",
    }
    return {
        "status": "design_only_no_translations_or_scores",
        "unit_identity_owner": "Python attaches each response to its submitted unit and owned character span",
        "bulgarian_reference_policy": "Evaluation-only; register separate reviewed revisions after bilingual review. Never mount references/reviews/inventory into inference or derive prompts, glossaries or model choice from them",
        "lexical_metrics": {
            "implementation": "sacrebleu, future CPU-only evaluation outside the inference container",
            "installed_version": sacrebleu_version,
            "chrf_plus_plus": {"char_order": 6, "word_order": 2, "beta": 2, "lowercase": False},
            "bleu": {
                "tokenize": "13a",
                "lowercase": False,
                "effective_order": False,
                "aggregation": "corpus",
            },
            "reporting": "Record package version/signature, exact candidate/source/reference identities, raw hypothesis text and tier. Report paired scenes and corpus; do not average sentence BLEU",
            "mapping": "Scene-level lexical comparison avoids false one-to-one cue pairing; temporal many-to-many mapping remains an uncertainty-bearing diagnostic",
            "limitations": "Supplementary lexical similarity, not definitive semantic accuracy. Subtitle condensation, variants, omitted speech, clipped cues and uncertain mapping can change scores",
        },
        "human_rubric": {
            "dimensions": dimensions,
            "scale": {
                "0": "no observed issue",
                "1": "minor issue, meaning retained",
                "2": "major issue affecting meaning or continuity",
                "3": "critical reversal, missing turn or unsupported claim",
            },
            "record": [
                "sample_id",
                "blinded_condition_id",
                "unit_id",
                "owned_source_span",
                "source_text",
                "candidate_text",
                "dimension",
                "severity",
                "evidence",
                "reviewer",
                "uncertainty",
            ],
            "procedure": "Review English and Bulgarian candidate with neighboring English dialogue/audio context. Use reference as one reviewed rendering, accept valid alternatives, and inspect omissions/additions against English. Record ambiguity before choosing any later experiment. Repeated dialogue is not automatically an error",
            "aggregation": "Report each dimension and critical errors separately; no unvalidated overall quality score",
        },
        "semantic_metric": "No semantic model is loaded/downloaded. Human bilingual review is the planned semantic check; future local semantic metrics need a separately documented cached checkpoint and feasibility review",
        "separate_from_translation_quality": [
            "subtitle timing",
            "characters per second",
            "line lengths",
            "line breaks",
            "final cue readability",
        ],
        "source_timing": "Translation-unit bounds are source provenance, not translated subtitle alignment. Do not publish these outputs as subtitle cues",
        "groundhog_day_02_dispute": "Retain the frozen English wording and document ate fudge vs hate fudge uncertainty; judge alternative interpretations explicitly, never silently correct it",
    }


def prepare_translation(inventory_path: Path, selection_path: Path, output_root: Path) -> Path:
    """Export five frozen English inputs and a thirty-cell proposed offline plan."""
    from .dialogue import load_dialogue, reconstruct_dialogue
    from .frozen_translation import read_frozen_units

    inventory_identity = file_identity(inventory_path)
    selection_identity = file_identity(selection_path)
    registration_identity = _registration_binding(inventory_path, selection_path)
    sources = _selected_sources(inventory_path, selection_path)
    models = _model_evidence()
    root = output_root.resolve()
    for source in sources:
        if root.is_relative_to(source["source_path"].parent):
            raise ValueError("Choose preparation storage outside original reference directories")
    if root.is_relative_to(inventory_path.resolve().parent) or root.is_relative_to(
        selection_path.resolve().parent
    ):
        raise ValueError(
            "Choose preparation storage outside historical inventory/selection directories"
        )
    identifier = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12]
    destination = root / f"translation-preparation-{identifier}"
    destination.mkdir(parents=True, exist_ok=False)
    scenes = []
    jobs = []
    for source in sources:
        sample_id = source["sample_id"]
        document = load_dialogue(source["source_path"])
        canonical = document["canonical_text"]
        transcript = {
            "schema_version": 1,
            "kind": "transcript",
            "language": "en",
            "input_provenance": "manually_corrected",
            "sample_id": sample_id,
            "source_identity": {"sha256": source["source_identity"]["sha256"]},
            "source_quality_tier": source["quality_tier"],
            "text": canonical,
            "canonical_text": canonical,
            "segments": [
                {key: copy.deepcopy(segment[key]) for key in ("start", "end", "text")}
                for segment in source["reference"]["segments"]
            ],
        }
        directory = destination / "inference-inputs" / sample_id
        transcript_path = directory / "transcript.json"
        _new_json(transcript_path, transcript)
        transcript_identity = file_identity(transcript_path)
        artifacts = {}
        counts = {}
        for strategy in ("segments", "sentences", "blocks", "context"):
            reconstructed = reconstruct_dialogue(document, strategy, **PARAMETERS)
            units = [
                {key: copy.deepcopy(value) for key, value in unit.items() if key in _UNIT_KEYS}
                for unit in reconstructed["translation_units"]
            ]
            frozen = {
                "schema_version": 1,
                "kind": "frozen_translation_units",
                "language": "en",
                "strategy": strategy,
                "transcript_sha256": transcript_identity["sha256"],
                "source_sha256": source["source_identity"]["sha256"],
                "configuration": copy.deepcopy(PARAMETERS),
                "reconstruction_version": reconstructed["representation_version"],
                "canonical_text": canonical,
                "units": units,
            }
            path = directory / f"units.{strategy}.json"
            _new_json(path, frozen)
            artifacts[strategy] = file_identity(path)
            read_frozen_units(
                path,
                transcript_path,
                {
                    "frozen_units_sha256": artifacts[strategy]["sha256"],
                    "strategy": strategy,
                    "route": "direct",
                    "max_chars": PARAMETERS["max_chars"],
                    "block_seconds": PARAMETERS["max_seconds"],
                    "gap_seconds": PARAMETERS["gap_seconds"],
                    "context_units": PARAMETERS["context_units"],
                },
            )
            counts[strategy] = len(units)
        scenes.append(
            {
                "sample_id": sample_id,
                "split": "development",
                "english_source": source["source_identity"],
                "quality_tier": source["quality_tier"],
                "audio_sha256": source["audio_sha256"],
                "transcript": transcript_identity,
                "frozen_units": artifacts,
                "unit_counts": counts,
                "uncertainties": [
                    "Documented ate fudge vs hate fudge English wording dispute retained"
                ]
                if sample_id == "groundhog-day-02"
                else [],
            }
        )
        for condition, backend, strategy in CONDITIONS:
            output_path = destination / "execution-output" / condition / sample_id
            output_path.mkdir(parents=True, exist_ok=False)
            job = {
                "job_id": f"{sample_id}--{condition}",
                "sample_id": sample_id,
                "condition": condition,
                "backend": backend,
                "strategy": strategy,
                "status": "proposed_not_executed",
                "transcript": transcript_identity,
                "frozen_units": artifacts[strategy],
                "target_language": "bg",
                "route": "direct",
                "context_output": "plain" if strategy == "context" else None,
                "output_root": str(output_path),
            }
            job["future_command_argv"] = _command(job, models[backend], output_path)
            job["future_command_shell"] = _shell_command(job["future_command_argv"])
            jobs.append(job)
    report = {
        "schema_version": 1,
        "kind": "translation_benchmark_preparation",
        "created_at": utc_now(),
        "status": "prepared_no_inference",
        "inventory": inventory_identity,
        "selection": selection_identity,
        "registration": registration_identity,
        "scenes": scenes,
        "models": models,
        "jobs": jobs,
        "design": {
            "conditions": [{"condition": c, "backend": b, "strategy": s} for c, b, s in CONDITIONS],
            "scene_count": len(scenes),
            "condition_count": len(CONDITIONS),
            "job_count": len(jobs),
            "rationale": "EuroLLM is the anchor because it supports all four strategies. Its four conditions isolate grouping/context at one model and precision. The identical frozen sentence units compare all three models. This six-condition design avoids a Cartesian product; it does not claim strategy effects generalize to NLLB or Gemma",
            "context_change": "Labeled previous/current/following source dialogue is retained. Plain response text is an explicit new opt-in experiment; Python owns unit IDs. Historical JSON default remains unchanged",
            "frozen_source_rule": "Each scene/strategy exports once; all models receive the same bytes for the shared sentence condition. No Bulgarian fields, reference paths or correction exports enter inference inputs",
            "future_execution_order": "Sequential jobs only; run and inspect one scene before approving the remaining matrix. Do not run this plan during preparation",
        },
        "guards": {
            "docker_memory_gib": 16,
            "docker_swap_growth": False,
            "cpus": 4,
            "minimum_host_available_ram_mib": 8192,
            "minimum_free_disk_gib": 10,
            "minimum_free_device_vram_mib": 2048,
            "network": "none",
            "models_read_only": True,
            "source_only_mounts": True,
        },
        "evaluation": evaluation_design(),
        "limitations": [
            "All Bulgarian references still require a separate human review revision; preparation does not promote their quality",
            "Image availability and CUDA were not probed; model files were not loaded or rehashed",
            "Unit character bounds do not establish native token feasibility. Backends must reject oversized inputs without truncation; regrouping would require a new shared export and plan",
            "Source subtitle cue gaps are not acoustic pauses; timing and final subtitle cue reconstruction remain separate",
            "No translations, winner selection, lexical metric scores or automatic reference corrections were produced",
        ],
        "implementation": {
            name: sha256_file(Path(__file__).with_name(name))
            for name in (
                "translation_preparation.py",
                "dialogue.py",
                "translation_backends.py",
                "frozen_translation.py",
                "experiments.py",
                "experiment_cli.py",
            )
        },
    }
    for identity in (
        inventory_identity,
        selection_identity,
        registration_identity,
        *(source["source_identity"] for source in sources),
    ):
        if sha256_file(identity["path"]) != identity["sha256"]:
            raise ValueError("Preparation input changed during export")
    _new_json(destination / "report.json", report)
    _new_json(
        destination / "evaluation-plan.json",
        {"schema_version": 1, "kind": "translation_evaluation_design", **report["evaluation"]},
    )
    write_text(
        destination / "future-commands.txt",
        "# FUTURE INFERENCE COMMANDS: prepared only; none executed\n# Run individually and sequentially after review.\n\n"
        + "\n\n".join(f"# {job['job_id']}\n{job['future_command_shell']}" for job in jobs)
        + "\n",
    )
    files = {
        str(path.relative_to(destination)): sha256_file(path)
        for path in sorted(destination.rglob("*"))
        if path.is_file()
    }
    _new_json(
        destination / "manifest.json",
        {
            "schema_version": 1,
            "kind": "translation_preparation_manifest",
            "status": "prepared_no_inference",
            "files": files,
            "input_identities": [
                inventory_identity,
                selection_identity,
                registration_identity,
                *(source["source_identity"] for source in sources),
            ],
        },
    )
    return destination
