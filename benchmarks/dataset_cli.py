"""Lightweight discovery/preparation commands; no inference libraries are imported."""

from __future__ import annotations

import json
from pathlib import Path

from .artifacts import read_json, write_json, write_text
from .dataset import (
    discover,
    export_translation_source,
    prepare_sample,
    render_discovery,
    review_reference,
)


def add_commands(commands) -> None:
    discovery = commands.add_parser(
        "dataset-discover",
        help="Read-only local embedded-reference discovery; never extracts samples",
    )
    discovery.add_argument("--inventory", type=Path)
    discovery.add_argument("--root", type=Path, action="append", default=[])
    discovery.add_argument("--file", type=Path, action="append", default=[])
    discovery.add_argument(
        "--known-ai",
        type=Path,
        help="JSON with known_ai list of media_path/stream_index declarations",
    )
    discovery.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New JSON report under benchmark storage; Markdown is written alongside",
    )
    prepare = commands.add_parser(
        "dataset-prepare",
        help="Extract exactly one explicitly selected scene; keep references outside inference mounts",
    )
    prepare.add_argument("--file", type=Path, required=True)
    prepare.add_argument("--audio-stream", type=int, required=True)
    prepare.add_argument("--english-stream", type=int, required=True)
    prepare.add_argument("--bulgarian-stream", type=int, required=True)
    prepare.add_argument("--start", type=float, required=True)
    prepare.add_argument("--duration", type=float, required=True)
    prepare.add_argument("--edition", required=True)
    prepare.add_argument("--tag", action="append", default=[])
    prepare.add_argument("--sample-id")
    prepare.add_argument("--split", choices=["development", "holdout"], required=True)
    prepare.add_argument(
        "--reference-cache",
        type=Path,
        help="Explicit prepared sample with matching media/streams; validate and copy full native subtitle backups",
    )
    prepare.add_argument(
        "--known-ai", type=Path, help="Same known-AI stream declarations used for discovery"
    )
    prepare.add_argument(
        "--output-root", type=Path, default=Path("data/benchmarks/datasets/samples")
    )
    review = commands.add_parser(
        "dataset-review",
        help="Create a new human-declared reference version; preserve embedded original",
    )
    review.add_argument("--reference", type=Path, required=True)
    review.add_argument(
        "--tier", choices=["human_reviewed_subtitle", "verified_verbatim"], required=True
    )
    review.add_argument("--reviewer", required=True)
    review.add_argument("--notes", required=True)
    review.add_argument(
        "--audio-checked",
        action="store_true",
        help="Every spoken word was checked against selected audio; required for verified_verbatim",
    )
    review.add_argument(
        "--corrected",
        type=Path,
        help="Separate schema_version=1 JSON with corrected segments and optional unintelligible_intervals",
    )
    review.add_argument("--output", type=Path, required=True)
    source = commands.add_parser(
        "dataset-source",
        help="Export only reviewed English source into a new isolated translation input directory",
    )
    source.add_argument("--reference", type=Path, required=True)
    source.add_argument("--output-root", type=Path, required=True)


def dispatch(args) -> int:
    if args.command == "dataset-discover":
        output = args.output.expanduser().resolve()
        if output.suffix.lower() != ".json":
            raise ValueError("Discovery report must use a .json path")
        for path in (output, output.with_suffix(".md")):
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Refusing to replace existing report: {path}")
        roots = [root.expanduser().resolve() for root in args.root]
        if args.inventory:
            data = read_json(args.inventory)
            roots.extend(Path(root).expanduser().resolve() for root in data.get("roots", []))
        if any(output.is_relative_to(root if root.is_dir() else root.parent) for root in roots):
            raise ValueError("Discovery reports must be outside inventoried media roots")
        if any(output.is_relative_to(path.expanduser().resolve().parent) for path in args.file):
            raise ValueError("Discovery reports must be outside source media directories")
        known_ai = read_json(args.known_ai).get("known_ai", []) if args.known_ai else None
        report = discover(args.inventory, args.root, args.file, known_ai)
        write_json(output, report)
        write_text(output.with_suffix(".md"), render_discovery(report))
        print(f"Discovery report: {output}")
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
        print("No samples extracted. Awaiting explicit title, stream and scene selection.")
        return int(bool(report["errors"]))
    if args.command == "dataset-prepare":
        sample = prepare_sample(
            args.file,
            args.audio_stream,
            args.english_stream,
            args.bulgarian_stream,
            args.start,
            args.duration,
            args.output_root,
            args.edition,
            tuple(args.tag),
            args.sample_id,
            read_json(args.known_ai).get("known_ai", []) if args.known_ai else None,
            args.split,
            args.reference_cache,
        )
        manifest = read_json(sample / "manifest.json")
        print(f"Sample: {sample}")
        print(f"Status: {manifest['status']}")
        if manifest["error"]:
            print(manifest["error"])
        return int(manifest["status"] != "complete")
    if args.command == "dataset-review":
        review_reference(
            args.reference,
            args.output,
            args.tier,
            args.reviewer,
            args.notes,
            args.corrected,
            args.audio_checked,
        )
        print(f"New reviewed reference: {args.output.resolve()}")
        return 0
    if args.command == "dataset-source":
        output = export_translation_source(args.reference, args.output_root)
        print(f"Translation input: {output}")
        return 0
    raise ValueError(f"Unsupported dataset command: {args.command}")
