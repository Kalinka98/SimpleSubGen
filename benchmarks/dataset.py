"""Local embedded-reference discovery and explicitly selected sample preparation.

Discovery only reads inventory/probe metadata. References are evaluator inputs,
never automatic ground truth or part of an ASR inference input directory.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from uuid import uuid4

from .artifacts import (
    file_identity,
    read_json,
    sha256_file,
    utc_now,
    validate_segments,
    write_json,
)
from .inspection import inventory, probe_media

TEXT_CODECS = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text", "ttml"}
IMAGE_CODECS = {"hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub"}
QUALITY_TIERS = {"unverified_embedded", "human_reviewed_subtitle", "verified_verbatim"}
_AI = re.compile(
    r"\b(?:ai[ ._-]*(?:generated|translated|subtitle[s]?)|generated[ ._-]*by[ ._-]*ai|"
    r"machine[ ._-]*(?:translated|translation|generated)|simplesubgen|whisper|nllb|"
    r"translategemma|eurollm|qwen(?:[ ._-]*asr)?|parakeet)\b",
    re.IGNORECASE,
)
_FORCED = re.compile(
    r"\b(?:forced|signs?|songs?|foreign[ -]parts?|foreign[ -]only)\b", re.IGNORECASE
)
_COMMENT = re.compile(r"\b(?:commentary|commentaries|director.s? comments?)\b", re.IGNORECASE)
_SDH = re.compile(r"\b(?:sdh|cc|closed[ -]captions?|hearing[ -]impaired)\b", re.IGNORECASE)


def normalize_language(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    tag = re.split(r"[-_]", value.strip().lower())[0]
    return {"eng": "en", "english": "en", "bul": "bg", "bulgarian": "bg"}.get(tag, tag) or None


def stream_identity(stream: dict, known_ai: bool = False) -> dict:
    tags = dict(stream.get("tags") or {})
    disposition = dict(stream.get("disposition") or {})
    title = str(tags.get("title", ""))
    searchable = " ".join(str(value) for value in tags.values())
    forced = bool(disposition.get("forced")) or bool(_FORCED.search(title))
    commentary = bool(disposition.get("comment")) or bool(_COMMENT.search(title))
    sdh = bool(disposition.get("hearing_impaired") or disposition.get("captions")) or bool(
        _SDH.search(title)
    )
    ai = known_ai or bool(_AI.search(searchable))
    codec = stream.get("codec_name")
    subtitle_type = (
        ("text" if codec in TEXT_CODECS else "image" if codec in IMAGE_CODECS else "unknown")
        if stream.get("codec_type") == "subtitle"
        else None
    )
    language = normalize_language(tags.get("language"))
    title_language = (
        "bg"
        if re.search(r"\bBulgarian\b|българ", title, re.IGNORECASE)
        else ("en" if re.search(r"\bEnglish\b", title, re.IGNORECASE) else None)
    )
    warnings = []
    if title_language and language and title_language != language:
        warnings.append("Language tag conflicts with track title; listen/check before selection")
    role = (
        "forced_or_partial"
        if forced
        else "commentary"
        if commentary
        else ("sdh_closed_caption_candidate" if sdh else "full_dialogue_candidate")
    )
    return {
        "index": stream.get("index"),
        "codec_type": stream.get("codec_type"),
        "codec_name": codec,
        "language_tag": tags.get("language"),
        "language": language,
        "title": tags.get("title"),
        "disposition": disposition,
        "tags": tags,
        "subtitle_type": subtitle_type,
        "role": role,
        "forced": forced,
        "commentary": commentary,
        "sdh_closed_caption": sdh,
        "known_ai_generated": ai,
        "eligible_dialogue_reference": not (forced or commentary or ai),
        "channels": stream.get("channels"),
        "channel_layout": stream.get("channel_layout"),
        "sample_rate": stream.get("sample_rate"),
        "time_base": stream.get("time_base"),
        "start_time": stream.get("start_time"),
        "warnings": warnings,
    }


def _sufficient(entry: dict) -> bool:
    streams = entry.get("streams")
    return (
        entry.get("status") == "complete"
        and isinstance(streams, list)
        and bool(streams)
        and all(
            isinstance(stream, dict)
            and {"index", "codec_type", "codec_name"} <= stream.keys()
            and (
                stream.get("codec_type") not in {"audio", "subtitle"}
                or isinstance(stream.get("disposition"), dict)
            )
            for stream in streams
        )
    )


def title_identity(path: str) -> dict:
    media = Path(path)
    episodic = bool(re.search(r"\bS\d{1,3}E\d{1,3}\b", media.stem, re.IGNORECASE))
    season = bool(re.fullmatch(r"(?:Season|Series)\s*\d+", media.parent.name, re.IGNORECASE))
    if season:
        title = media.parent.parent.name
    elif episodic:
        title = re.split(r"\bS\d{1,3}E\d{1,3}\b", media.stem, flags=re.IGNORECASE)[0].strip(" -._")
    else:
        parent = media.parent.name
        title = (
            media.stem
            if parent.casefold() in {"", "media", "movies", "films", "videos"}
            else parent
        )
    return {
        "title": title,
        "title_id": hashlib.sha256(title.casefold().encode()).hexdigest()[:12],
        "media_type": "episode" if episodic or season else "movie",
    }


def _track_score(stream: dict) -> int:
    score = 100 if stream["subtitle_type"] == "text" else 0
    score += 4 if stream["sdh_closed_caption"] else 0
    score += 2 if stream["title"] else 0
    score -= 30 * len(stream["warnings"])
    return score


def discover(
    inventory_path: Path | None = None,
    roots: list[Path] | None = None,
    files: list[Path] | None = None,
    known_ai: list[dict] | None = None,
) -> dict:
    """Rank tagged candidates without reading subtitle payloads or hashing media.

    A supplied inventory is reused. Incomplete inventory entries alone are probed.
    Explicit additional files/roots are probed by the existing inventory workflow.
    Known-AI declarations are exact media path and absolute stream index pairs.
    """
    if not inventory_path and not roots and not files:
        raise ValueError("Supply an inventory, explicit media roots, or explicit media files")
    entries, errors, excluded = {}, [], []
    source = None
    if inventory_path:
        data = read_json(inventory_path)
        if data.get("kind") != "inventory" or not isinstance(data.get("files"), list):
            raise ValueError("Expected a benchmark inventory artifact")
        source = file_identity(inventory_path)
        for entry in data["files"]:
            entries[entry["path"]] = (entry, "inventory")
        errors.extend(data.get("errors", []))
    if roots or files:
        additional = inventory([*(roots or []), *(files or [])])
        errors.extend(additional.get("errors", []))
        for entry in additional["files"]:
            entries[entry["path"]] = (entry, "ffprobe")
    known = set()
    for item in known_ai or []:
        if not isinstance(item, dict) or not isinstance(item.get("stream_index"), int):
            raise TypeError("Known-AI entries need media_path and integer stream_index")
        known.add((str(Path(item["media_path"]).expanduser().absolute()), item["stream_index"]))
    candidates, images, rejected, metadata_counts = [], [], [], Counter()
    ai_tracks, unknown_subtitle_tracks, external_ai = [], [], 0
    for path, (entry, origin) in sorted(entries.items()):
        if not _sufficient(entry):
            entry, origin = probe_media(Path(path)), "ffprobe_fallback"
        metadata_counts[origin] += 1
        if entry.get("status") != "complete":
            errors.append({"path": path, "error": entry.get("error") or "Incomplete probe"})
            continue
        tracks = [
            stream_identity(s, (str(Path(path).absolute()), s.get("index")) in known)
            for s in entry["streams"]
            if s.get("codec_type") in {"audio", "subtitle"}
        ]
        external_ai += sum(
            bool(_AI.search(item.get("filename", "")))
            for item in entry.get("external_subtitles", [])
        )
        audio = [
            s
            for s in tracks
            if s["codec_type"] == "audio"
            and s["language"] == "en"
            and not s["commentary"]
            and not s["known_ai_generated"]
        ]
        subtitles = [
            s for s in tracks if s["codec_type"] == "subtitle" and s["language"] in {"en", "bg"}
        ]
        ai_tracks.extend({"path": path, "stream": s} for s in subtitles if s["known_ai_generated"])
        unknown_subtitle_tracks.extend(
            {"path": path, "stream": s} for s in subtitles if s["subtitle_type"] == "unknown"
        )
        eligible = {
            lang: sorted(
                [
                    s
                    for s in subtitles
                    if s["language"] == lang and s["eligible_dialogue_reference"]
                ],
                key=lambda s: (-_track_score(s), s["index"]),
            )
            for lang in ("en", "bg")
        }
        if not (audio and eligible["en"] and eligible["bg"]):
            if audio and subtitles:
                rejected.append(
                    {
                        "path": path,
                        "reason": "No eligible English/Bulgarian embedded pair",
                        "subtitle_streams": subtitles,
                    }
                )
            continue
        audio.sort(
            key=lambda s: (
                len(s["warnings"]),
                -int(bool(s["disposition"].get("original"))),
                -int(bool(s["disposition"].get("default"))),
                s["index"],
            )
        )
        text_pair = all(
            any(s["subtitle_type"] == "text" for s in eligible[lang]) for lang in ("en", "bg")
        )
        selected = {lang: eligible[lang][0] for lang in ("en", "bg")}
        score = sum(_track_score(s) for s in selected.values()) - 30 * len(audio[0]["warnings"])
        candidate = {
            "candidate_id": hashlib.sha256(path.encode()).hexdigest()[:12],
            **title_identity(path),
            "path": path,
            "duration_seconds": entry.get("duration_seconds"),
            "inventory_identity": {
                "size_bytes": entry.get("size_bytes"),
                "mtime_ns": entry.get("mtime_ns"),
                "sha256": None,
                "sha256_reason": "Deferred until explicit sample preparation",
            },
            "metadata_source": origin,
            "metadata_currentness": "Inventory snapshot; selected media must be re-probed before extraction",
            "reference_quality_tier": "unverified_embedded",
            "text_pair_available": text_pair,
            "suitability_score": score,
            "audio_streams": audio,
            "subtitle_streams": subtitles,
            "recommended_streams": {
                "audio": audio[0]["index"],
                "english": selected["en"]["index"],
                "bulgarian": selected["bg"]["index"],
            },
            "warnings": [
                warning for s in [audio[0], *selected.values()] for warning in s["warnings"]
            ],
            "ranking_basis": "Text availability, SDH availability and explicit track labels; metadata only, no accuracy claim",
        }
        (candidates if text_pair else images).append(candidate)
    for group in (candidates, images):
        group.sort(
            key=lambda row: (-row["suitability_score"], row["title"].casefold(), row["path"])
        )
        for rank, row in enumerate(group, 1):
            row["rank"] = rank
    title_counts = Counter(row["title_id"] for row in candidates)
    titles = [
        {
            "title_id": key,
            "title": next(row["title"] for row in candidates if row["title_id"] == key),
            "candidate_files": count,
            "split": "unassigned",
        }
        for key, count in title_counts.items()
    ]
    return {
        "schema_version": 1,
        "kind": "dataset_discovery",
        "created_at": utc_now(),
        "inventory_source": source,
        "summary": {
            "media_files_considered": len(entries),
            "text_pair_candidates": len(candidates),
            "image_or_unknown_pair_candidates": len(images),
            "independent_text_titles": len(titles),
            "known_ai_embedded_tracks_excluded": len(ai_tracks),
            "external_ai_filenames_ignored": external_ai,
            "unknown_subtitle_codec_tracks": len(unknown_subtitle_tracks),
            "metadata_sources": dict(metadata_counts),
            "probe_failures": len(errors),
        },
        "candidates": candidates,
        "image_candidates": images,
        "titles": titles,
        "known_ai_excluded": ai_tracks,
        "unknown_subtitle_tracks": unknown_subtitle_tracks,
        "rejected_pairs": rejected,
        "errors": errors,
        "excluded": excluded,
        "selection_status": "awaiting_explicit_sample_selection",
        "dataset_target": {
            "scenes": 12,
            "duration_seconds": [60, 120],
            "minimum_titles": 4,
            "conditions": [
                "clear_speech",
                "background_noise",
                "overlapping_dialogue",
                "quiet_speech",
                "accents",
                "difficult_terminology",
            ],
            "holdout": "Assign whole independent titles to holdout before evaluating their scenes",
        },
        "limitations": [
            "Embedded references are unverified. Tags and titles can be wrong; listen and inspect before assigning quality.",
            "SDH/CC may retain more speech but may also omit speech and contain annotations.",
            "Full-dialogue labels are candidates inferred from metadata, not verified dialogue coverage.",
            "No payload extraction, media hashing, OCR, scene difficulty inference or model selection was performed.",
            "Untagged languages are not guessed. Known AI tags/declarations are excluded; undetected AI provenance remains possible.",
        ],
    }


def render_discovery(report: dict) -> str:
    summary = report["summary"]
    lines = [
        "# Local reference dataset discovery",
        "",
        f"Created: {report['created_at']}",
        "",
        f"Considered {summary['media_files_considered']} files. Found {summary['text_pair_candidates']} text-pair candidates across {summary['independent_text_titles']} titles; {summary['image_or_unknown_pair_candidates']} additional pairs need image/unknown subtitle handling.",
        "",
        "All embedded references remain **unverified**. Ranking concerns reference suitability from track metadata. Scene content and transcription accuracy have not been reviewed.",
        "",
        "Select twelve 60–120 second scenes across at least four titles. Include clear speech, noise, overlap, quiet speech, accents and terminology. Reserve separate whole titles for holdout. Supply exact file, edition, audio index, English/Bulgarian subtitle indices, start and duration before extraction.",
        "",
        "| Rank | Title / file | Audio | English reference | Bulgarian reference | Notes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["candidates"]:
        selected = row["recommended_streams"]
        streams = {s["index"]: s for s in row["subtitle_streams"]}

        def description(index, streams=streams):
            stream = streams[index]
            return f"{index}: {stream['codec_name']} / {stream['role']}" + (
                f" / {stream['title']}" if stream["title"] else ""
            )

        def clean(text):
            return str(text).replace("|", "\\|").replace("\n", " ")

        lines.append(
            "| "
            + " | ".join(
                map(
                    clean,
                    [
                        row["rank"],
                        f"{row['title']} — {Path(row['path']).name}",
                        selected["audio"],
                        description(selected["english"]),
                        description(selected["bulgarian"]),
                        "; ".join(row["warnings"]) or "Unverified",
                    ],
                )
            )
            + " |"
        )
    lines.extend(["", "## Image/unknown pairs (no OCR)", ""])
    for row in report["image_candidates"]:
        selected = row["recommended_streams"]
        lines.append(
            f"- {row['title']} — `{row['path']}`; audio {selected['audio']}, English {selected['english']}, Bulgarian {selected['bulgarian']}"
        )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            *(f"- {item}" for item in report["limitations"]),
            "",
            "Exact paths, stream tags, codecs, dispositions, excluded tracks, metadata provenance and unassigned title splits are in the accompanying JSON. No samples have been extracted.",
            "",
        ]
    )
    return "\n".join(lines)


def _run(args: list[str], timeout: int = 300) -> str:
    result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    if result.returncode:
        raise ValueError(result.stderr.strip()[-3000:] or f"Command failed: {args[0]}")
    return result.stdout


def parse_srt(text: str) -> list[dict]:
    def seconds(value):
        parts = re.fullmatch(r"(-?\d+):([0-5]\d):([0-5]\d)[,.](\d{3})", value)
        if not parts:
            raise ValueError(f"Invalid SRT timestamp: {value}")
        hours, minutes, sec, ms = map(int, parts.groups())
        total = abs(hours) * 3600 + minutes * 60 + sec + ms / 1000
        return -total if value.startswith("-") else total

    cues = []
    for block in re.split(r"\r?\n\s*\r?\n", text.strip("\ufeff\r\n")):
        if not block.strip():
            continue
        rows = block.splitlines()
        time_index = 1 if rows[0].strip().isdigit() else 0
        if len(rows) <= time_index or " --> " not in rows[time_index]:
            raise ValueError("Invalid converted SRT cue")
        left, right = rows[time_index].split(" --> ", 1)
        start, end = seconds(left.strip()), seconds(right.split()[0])
        if end <= start:
            raise ValueError("Reference cue must have positive duration")
        cues.append(
            {
                "cue_id": f"c{len(cues) + 1:06d}",
                "start": start,
                "end": end,
                "text": "\n".join(rows[time_index + 1 :]),
            }
        )
    return cues


def clip_reference(cues: list[dict], start: float, duration: float) -> list[dict]:
    clipped = []
    for cue in cues:
        if cue["end"] <= start or cue["start"] >= start + duration:
            continue
        clipped.append(
            {
                **cue,
                "start": max(0.0, cue["start"] - start),
                "end": min(duration, cue["end"] - start),
                "source_start_seconds": cue["start"],
                "source_end_seconds": cue["end"],
                "boundary_clipped": cue["start"] < start or cue["end"] > start + duration,
            }
        )
    return clipped


def _union(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def align_references(english: list[dict], bulgarian: list[dict]) -> dict:
    """Temporal bipartite graph with connected many-to-many components.

    Temporal compatibility is not semantic alignment. Unmatched cues and partial
    coverage remain visible rather than forcing one-to-one sentence matches.
    """
    edges, neighbours = [], {}
    for en in english:
        for bg in bulgarian:
            overlap = max(0.0, min(en["end"], bg["end"]) - max(en["start"], bg["start"]))
            if not overlap:
                continue
            left, right = ("en", en["cue_id"]), ("bg", bg["cue_id"])
            neighbours.setdefault(left, set()).add(right)
            neighbours.setdefault(right, set()).add(left)
            edges.append(
                {
                    "english_cue_id": left[1],
                    "bulgarian_cue_id": right[1],
                    "overlap_seconds": overlap,
                    "english_fraction": overlap / (en["end"] - en["start"]),
                    "bulgarian_fraction": overlap / (bg["end"] - bg["start"]),
                }
            )
    groups, visited = [], set()
    for node in sorted(neighbours):
        if node in visited:
            continue
        pending, component = [node], set()
        while pending:
            current = pending.pop()
            if current in component:
                continue
            component.add(current)
            pending.extend(neighbours[current] - component)
        visited.update(component)
        groups.append(
            {
                "english_cue_ids": sorted(n[1] for n in component if n[0] == "en"),
                "bulgarian_cue_ids": sorted(n[1] for n in component if n[0] == "bg"),
            }
        )
    en_spans = _union([(c["start"], c["end"]) for c in english])
    bg_spans = _union([(c["start"], c["end"]) for c in bulgarian])
    overlap = sum(max(0, min(ae, be) - max(a, b)) for a, ae in en_spans for b, be in bg_spans)

    def seconds(spans):
        return sum(end - start for start, end in spans)

    return {
        "schema_version": 1,
        "kind": "reference_alignment",
        "method": "Temporal overlap graph; no semantic equivalence claim",
        "edges": edges,
        "groups": groups,
        "unmatched_english_cue_ids": [
            c["cue_id"] for c in english if ("en", c["cue_id"]) not in neighbours
        ],
        "unmatched_bulgarian_cue_ids": [
            c["cue_id"] for c in bulgarian if ("bg", c["cue_id"]) not in neighbours
        ],
        "coverage": {
            "temporal_overlap_seconds": overlap,
            "english_cue_span_seconds": seconds(en_spans),
            "bulgarian_cue_span_seconds": seconds(bg_spans),
            "english_overlap_fraction": overlap / seconds(en_spans) if en_spans else None,
            "bulgarian_overlap_fraction": overlap / seconds(bg_spans) if bg_spans else None,
            "reason": "Subtitle cue spans, not measured acoustic speech coverage",
        },
    }


def _output_safe(output: Path, media: Path) -> None:
    if output.resolve().is_relative_to(media.resolve().parent):
        raise ValueError("Dataset storage must be outside the source media directory")


def _validated_reference_cache(
    sample: Path, media: dict, selections: dict, split: str, timeline_origin: float
) -> dict:
    """Validate native reference backups before reusing them for another interval.

    Only original full tracks are copied. Manifest-pinned original clip metadata
    binds their provenance; reviewed text is never reused. Every new clip keeps
    its own audio and reference IDs. Recorded extraction parameters must match.
    """
    sample = Path(sample).resolve(strict=True)
    manifest_path = sample / "manifest.json"
    previous = read_json(manifest_path)
    if (
        previous.get("kind") != "dataset_sample"
        or previous.get("status") != "complete"
        or not previous.get("source_unchanged_verified")
        or previous.get("split", "development") != split
        or previous.get("media", {}).get("sha256") != media["sha256"]
        or previous.get("selection", {}).get("container_start_time_seconds") != timeline_origin
    ):
        raise ValueError(
            "Reference cache requires complete preparation, same media SHA256, split and container clock"
        )
    files, originals = {}, {}
    cached_media = previous["media"]["path"]
    commands = previous.get("commands", [])
    if previous.get("streams", {}) != selections:
        raise ValueError(
            "Reference cache stream identity does not match the exact selected streams"
        )
    for language in ("en", "bg"):
        full_path = sample / "references" / f"full.{language}.reference.json"
        if full_path.is_symlink():
            raise ValueError("Reference cache metadata must be a regular local backup")
        full = read_json(full_path)
        provenance = full.get("provenance", {})
        if (
            full.get("kind") != "reference"
            or full.get("quality_tier") != "unverified_embedded"
            or full.get("timeline") != "original_media"
            or full.get("reviews")
            or provenance.get("source_media_sha256") != media["sha256"]
            or provenance.get("stream") != selections[language]
        ):
            raise ValueError(
                "Reference cache must retain unreviewed original-media subtitle provenance"
            )
        clip_path = sample / "references" / f"clip.{language}.reference.json"
        recorded_clip = previous.get("artifacts", {}).get(f"reference_{language}", {})
        clip = read_json(clip_path)
        clip_hash = sha256_file(clip_path)
        if (
            clip_path.is_symlink()
            or recorded_clip.get("path") != str(clip_path.relative_to(sample))
            or recorded_clip.get("sha256") != clip_hash
            or clip.get("quality_tier") != "unverified_embedded"
            or clip.get("provenance") != provenance
        ):
            raise ValueError(
                "Reference cache full provenance differs from the manifest-pinned original reference"
            )
        files[clip_path.name] = {"path": str(clip_path), "sha256": clip_hash}
        index = selections[language]["index"]
        names = {
            "original_track_sha256": f"full.{language}.original.mks",
            "original_packets_sha256": f"full.{language}.source-packets.json",
            "converted_srt_sha256": f"full.{language}.converted.srt",
        }
        for hash_key, name in names.items():
            path = sample / "references" / name
            if path.is_symlink() or path.resolve().parent != (sample / "references").resolve():
                raise ValueError("Reference cache payload must be a regular local backup")
            actual = sha256_file(path)
            if actual != provenance.get(hash_key):
                raise ValueError(f"Reference cache artifact SHA256 mismatch: {name}")
            files[name] = {"path": str(path), "sha256": actual}
        original = str(sample / "references" / names["original_track_sha256"])
        converted = str(sample / "references" / names["converted_srt_sha256"])
        required = [
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-copyts",
                "-i",
                cached_media,
                "-map",
                f"0:{index}",
                "-c:s",
                "copy",
                "-avoid_negative_ts",
                "disabled",
                "-f",
                "matroska",
                original,
            ],
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                str(index),
                "-show_streams",
                "-show_packets",
                "-show_data",
                "-of",
                "json",
                cached_media,
            ],
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-copyts",
                "-i",
                cached_media,
                "-map",
                f"0:{index}",
                "-c:s",
                "srt",
                "-avoid_negative_ts",
                "disabled",
                converted,
            ],
        ]
        # A reused sample preserves the original extraction commands in its cache
        # lineage; validate that source instead of inventing new extraction runs.
        historical = previous.get("reference_cache_reuse", {}).get("extraction_commands", [])
        matched = []
        for expected in required:
            match = next(
                (
                    command
                    for command in commands + historical
                    if command == expected
                    or (
                        expected[0] == "ffmpeg"
                        and command[:-1] == expected[:-1]
                        and Path(command[-1]).name == Path(expected[-1]).name
                    )
                ),
                None,
            )
            if match is None:
                raise ValueError(
                    "Reference cache extraction configuration does not match native backup parameters"
                )
            matched.append(match)
        packets = read_json(sample / "references" / names["original_packets_sha256"])
        if (
            packets.get("source_media_sha256") != media["sha256"]
            or packets.get("stream_index") != index
        ):
            raise ValueError("Reference cache original packet stream/media identity mismatch")
        files[full_path.name] = {"path": str(full_path), "sha256": sha256_file(full_path)}
        originals[language] = matched
    return {
        "source_sample": str(sample),
        "source_manifest_sha256": sha256_file(manifest_path),
        "media_sha256": media["sha256"],
        "streams": selections,
        "files": files,
        "extraction_commands": [
            command for language in ("en", "bg") for command in originals[language]
        ],
        "note": "SHA256-validated immutable copies of full native tracks, original packet dumps and conversions; fresh clip references, no review promotion",
    }


def prepare_sample(
    media_path: Path,
    audio_stream: int,
    english_stream: int,
    bulgarian_stream: int,
    start_seconds: float,
    duration_seconds: float,
    output_root: Path,
    edition: str,
    tags: tuple[str, ...] = (),
    sample_id: str | None = None,
    known_ai: list[dict] | None = None,
    split: str = "development",
    reference_cache: Path | None = None,
) -> Path:
    """Extract one explicit selection only; source media is always opened read-only.

    No reference is promoted or exported for translation automatically. The full
    selected subtitle tracks are small reference backups; only selected audio is
    decoded. Failed preparation directories and original references are retained.
    """
    media_path = Path(media_path).expanduser().resolve(strict=True)
    output_root = Path(output_root).expanduser().resolve()
    _output_safe(output_root, media_path)
    if split not in {"development", "holdout"}:
        raise ValueError("Dataset split must be development or holdout")
    title = title_identity(str(media_path))
    for existing in output_root.glob("*/manifest.json"):
        previous = read_json(existing)
        if (
            previous.get("kind") == "dataset_sample"
            and previous.get("title", {}).get("title_id") == title["title_id"]
            and previous.get("split", "development") != split
        ):
            raise ValueError(
                "Reserve whole independent titles: this title already belongs to another dataset split"
            )
    if not edition or not edition.strip():
        raise ValueError("Record an exact edition/release description")
    for value, label in ((start_seconds, "start"), (duration_seconds, "duration")):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{label} must be finite")
    if start_seconds < 0 or duration_seconds <= 0:
        raise ValueError("Start must be nonnegative and duration positive")
    if any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0
        for index in (audio_stream, english_stream, bulgarian_stream)
    ):
        raise ValueError("Select absolute nonnegative integer stream indices")
    if len({audio_stream, english_stream, bulgarian_stream}) != 3:
        raise ValueError("Select three distinct audio/English/Bulgarian stream indices")
    probe = probe_media(media_path)
    if probe.get("status") != "complete":
        raise ValueError(f"Cannot probe selected media: {probe.get('error')}")
    if (
        probe.get("duration_seconds") is None
        or start_seconds + duration_seconds > probe["duration_seconds"] + 0.01
    ):
        raise ValueError("Selected interval exceeds known media duration")
    timeline_origin = float(probe.get("format", {}).get("start_time", 0.0))
    if not math.isfinite(timeline_origin):
        raise ValueError("Selected media needs a finite container start time")
    source_pts_start = timeline_origin + start_seconds
    streams = {s["index"]: s for s in probe["streams"]}
    selections = {}
    for language, index, codec_type in (
        ("audio", audio_stream, "audio"),
        ("en", english_stream, "subtitle"),
        ("bg", bulgarian_stream, "subtitle"),
    ):
        if index not in streams or streams[index].get("codec_type") != codec_type:
            raise ValueError(f"Stream {index} is not the selected {codec_type}")
        declared_ai = any(
            str(Path(item["media_path"]).resolve()) == str(media_path)
            and item.get("stream_index") == index
            for item in known_ai or []
        )
        identity = stream_identity(streams[index], declared_ai)
        expected = "en" if language == "audio" else language
        if identity["language"] != expected:
            raise ValueError(f"Stream {index} must be tagged {expected}")
        if not identity["eligible_dialogue_reference"]:
            raise ValueError(f"Stream {index} is forced, commentary, or known AI generated")
        if codec_type == "subtitle" and identity["subtitle_type"] != "text":
            raise ValueError("Initial dataset preparation supports text subtitles only; no OCR")
        if identity["warnings"]:
            raise ValueError(
                f"Stream {index} has conflicting language metadata; resolve it before preparing"
            )
        selections[language] = identity
    identifier = sample_id or f"sample-{uuid4().hex[:12]}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", identifier):
        raise ValueError("Sample ID must be a safe single directory name")
    sample_dir = output_root / identifier
    sample_dir.mkdir(parents=True, exist_ok=False)
    references = sample_dir / "references"
    audio_dir = sample_dir / "inference" / "asr"
    references.mkdir()
    audio_dir.mkdir(parents=True)
    manifest = {
        "schema_version": 1,
        "kind": "dataset_sample",
        "sample_id": identifier,
        "created_at": utc_now(),
        "status": "pending",
        "edition": edition,
        "tags": list(tags),
        "title": title,
        "split": split,
        "media": None,
        "streams": selections,
        "selection": {
            "start_seconds": start_seconds,
            "duration_seconds": duration_seconds,
            "timeline_basis": "Playback-relative seconds from the container start",
            "container_start_time_seconds": timeline_origin,
            "source_pts_start_seconds": source_pts_start,
        },
        "commands": [],
        "artifacts": {},
        "error": None,
        "reference_quality_tier": "unverified_embedded",
        "inference_contract": {
            "asr_only_and_end_to_end_mount": "inference/asr",
            "forbidden_inference_mounts": ["references", "."],
            "translation_source": None,
            "note": "Mount only the task-specific input directory. Translation source requires a separately reviewed English reference export.",
        },
    }
    write_json(sample_dir / "manifest.json", manifest)

    def run(args):
        manifest["commands"].append(args)
        return _run(args)

    try:
        before = file_identity(media_path)
        manifest["media"] = before
        cached = (
            _validated_reference_cache(reference_cache, before, selections, split, timeline_origin)
            if reference_cache is not None
            else None
        )
        if cached:
            manifest["reference_cache_reuse"] = cached
        pcm = audio_dir / "audio.wav"
        run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-i",
                str(media_path),
                "-ss",
                str(start_seconds),
                "-t",
                str(duration_seconds),
                "-map",
                f"0:{audio_stream}",
                "-vn",
                "-sn",
                "-dn",
                "-c:a",
                "pcm_s16le",
                str(pcm),
            ]
        )
        pcm_probe = probe_media(pcm)
        pcm_duration = pcm_probe.get("duration_seconds")
        if pcm_duration is None or abs(pcm_duration - duration_seconds) > 0.02:
            raise ValueError(
                "Selected audio does not cover the requested interval; choose valid complete audio bounds"
            )
        original_audio = sample_dir / "original-audio.mka"
        run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-copyts",
                "-i",
                str(media_path),
                "-ss",
                str(source_pts_start),
                "-t",
                str(duration_seconds),
                "-map",
                f"0:{audio_stream}",
                "-vn",
                "-sn",
                "-dn",
                "-c:a",
                "copy",
                "-avoid_negative_ts",
                "disabled",
                str(original_audio),
            ]
        )
        audio_identity = file_identity(pcm)
        manifest["artifacts"]["audio"] = {
            **audio_identity,
            "path": "inference/asr/audio.wav",
            "source_offset_seconds": start_seconds,
            "derivation": "Selected native channels/rate decoded to V1-compatible PCM s16le; no downmix or enhancement",
        }
        origin = {
            "schema_version": 1,
            "kind": "run",
            "mode": "dataset_audio_origin",
            "input": {
                **before,
                "selected_stream_index": audio_stream,
                "clip_start_seconds": start_seconds,
                "clip_duration_seconds": duration_seconds,
            },
            "audio": {"sha256": audio_identity["sha256"], "source_offset_seconds": start_seconds},
            "configuration": {"start": start_seconds, "duration": duration_seconds},
        }
        write_json(audio_dir / "audio-origin.json", origin)
        manifest["artifacts"]["audio_origin"] = {
            "path": "inference/asr/audio-origin.json",
            "sha256": sha256_file(audio_dir / "audio-origin.json"),
        }
        manifest["artifacts"]["original_encoded_audio"] = {
            "path": "original-audio.mka",
            "sha256": sha256_file(original_audio),
            "packet_timing": probe_media(original_audio),
            "note": "Stream copy retains codec payload; packet-aligned boundaries may differ from the accurate PCM interval",
        }
        clipped = {}
        for language, index in (("en", english_stream), ("bg", bulgarian_stream)):
            original = references / f"full.{language}.original.mks"
            packets_path = references / f"full.{language}.source-packets.json"
            converted = references / f"full.{language}.converted.srt"
            if cached:
                for destination in (original, packets_path, converted):
                    source = cached["files"][destination.name]
                    shutil.copyfile(source["path"], destination)
                    if sha256_file(destination) != source["sha256"]:
                        raise ValueError("Reference cache copy SHA256 mismatch")
                    manifest["reference_cache_reuse"].setdefault("copies", []).append(
                        {
                            "source": source["path"],
                            "destination": str(destination),
                            "sha256": source["sha256"],
                        }
                    )
            else:
                run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-nostdin",
                        "-n",
                        "-copyts",
                        "-i",
                        str(media_path),
                        "-map",
                        f"0:{index}",
                        "-c:s",
                        "copy",
                        "-avoid_negative_ts",
                        "disabled",
                        "-f",
                        "matroska",
                        str(original),
                    ]
                )
                packet_data = json.loads(
                    run(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-select_streams",
                            str(index),
                            "-show_streams",
                            "-show_packets",
                            "-show_data",
                            "-of",
                            "json",
                            str(media_path),
                        ]
                    )
                )
                write_json(
                    packets_path,
                    {
                        "schema_version": 1,
                        "kind": "original_subtitle_packets",
                        "source_media_sha256": before["sha256"],
                        "stream_index": index,
                        "note": "Original encoded packet payload hexdumps and source PTS/DTS/duration, plus codec extradata; no text normalization",
                        **packet_data,
                    },
                )
                run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-nostdin",
                        "-n",
                        "-copyts",
                        "-i",
                        str(media_path),
                        "-map",
                        f"0:{index}",
                        "-c:s",
                        "srt",
                        "-avoid_negative_ts",
                        "disabled",
                        str(converted),
                    ]
                )
            cues = parse_srt(converted.read_text(encoding="utf-8-sig"))
            provenance = {
                "dataset_split": split,
                "title_id": title["title_id"],
                "source_media_sha256": before["sha256"],
                "stream": selections[language],
                "original_track_sha256": sha256_file(original),
                "original_packets_sha256": sha256_file(packets_path),
                "converted_srt_sha256": sha256_file(converted),
                "text_derivation": "FFmpeg SRT conversion; original codec payload, content and source timestamps retained separately",
            }
            full = {
                "schema_version": 1,
                "kind": "reference",
                "language": language,
                "quality_tier": "unverified_embedded",
                "timeline": "original_media",
                "provenance": provenance,
                "segments": [{k: c[k] for k in ("start", "end", "text")} for c in cues],
                "cues": cues,
                "reviews": [],
            }
            write_json(references / f"full.{language}.reference.json", full)
            clipped[language] = clip_reference(cues, source_pts_start, duration_seconds)
            clip = {
                **full,
                "timeline": "clip_relative",
                "source_offset_seconds": start_seconds,
                "source_pts_start_seconds": source_pts_start,
                "clip_duration_seconds": duration_seconds,
                "input_identity": {"audio_sha256": audio_identity["sha256"]},
                "segments": [
                    {k: c[k] for k in ("start", "end", "text")} for c in clipped[language]
                ],
                "cues": clipped[language],
                "boundary_cues_require_review": any(
                    c["boundary_clipped"] for c in clipped[language]
                ),
                "limitations": [
                    "Embedded subtitles are unverified and may omit/rephrase speech.",
                    "Boundary cue text is preserved in full although its time span is clipped; review against audio before lexical scoring.",
                ],
            }
            clip_path = references / f"clip.{language}.reference.json"
            write_json(clip_path, clip)
            manifest["artifacts"][f"reference_{language}"] = {
                "path": str(clip_path.relative_to(sample_dir)),
                "sha256": sha256_file(clip_path),
                "quality_tier": "unverified_embedded",
            }
        alignment = align_references(clipped["en"], clipped["bg"])
        write_json(references / "alignment.json", alignment)
        manifest["artifacts"]["alignment"] = {
            "path": "references/alignment.json",
            "sha256": sha256_file(references / "alignment.json"),
        }
        after = file_identity(media_path)
        if before != after:
            raise ValueError("Source media changed during preparation")
        manifest["source_unchanged_verified"] = True
        manifest["status"] = "complete"
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        manifest["finished_at"] = utc_now()
        write_json(sample_dir / "manifest.json", manifest)
    return sample_dir


def _new_json(path: Path, document: dict) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to replace existing reference/artifact: {path}")
    write_json(path, document)


def review_reference(
    reference_path: Path,
    output: Path,
    tier: str,
    reviewer: str,
    notes: str,
    corrected_path: Path | None = None,
    audio_checked: bool = False,
) -> dict:
    """Create a new human-declared reference version; never edit an original."""
    reference = read_json(reference_path)
    if reference.get("kind") != "reference" or reference.get("quality_tier") not in QUALITY_TIERS:
        raise ValueError("Expected a dataset reference with an explicit quality tier")
    if tier not in {"human_reviewed_subtitle", "verified_verbatim"}:
        raise ValueError("Select human_reviewed_subtitle or verified_verbatim")
    if not reviewer.strip() or not notes.strip():
        raise ValueError("Record reviewer identity and what was checked or corrected")
    if tier == "verified_verbatim" and not audio_checked:
        raise ValueError(
            "Verbatim verification requires --audio-checked after checking every spoken word against the selected audio"
        )
    result = dict(reference)
    if corrected_path:
        corrected = read_json(corrected_path)
        if "parent_reference_sha256" in corrected and corrected[
            "parent_reference_sha256"
        ] != sha256_file(reference_path):
            raise ValueError(
                "Corrections parent_reference_sha256 does not match the selected reference revision"
            )
        result["segments"] = validate_segments(corrected.get("segments"))
        if "unintelligible_intervals" in corrected:
            result["unintelligible_intervals"] = corrected["unintelligible_intervals"]
        result.pop("text", None)
        result.pop("cues", None)
    segments = validate_segments(result.get("segments"))
    duration = result.get("clip_duration_seconds")
    if any(
        c["start"] < 0
        or c["end"] <= c["start"]
        or (duration is not None and c["end"] > duration + 0.001)
        for c in segments
    ):
        raise ValueError("Reviewed segments must have positive durations within the selected clip")
    result["segments"] = segments
    result["quality_tier"] = tier
    result["parent_reference_sha256"] = sha256_file(reference_path)
    result["reviews"] = [
        *reference.get("reviews", []),
        {
            "reviewer": reviewer.strip(),
            "notes": notes.strip(),
            "reviewed_at": utc_now(),
            "declared_tier": tier,
            "audio_checked": audio_checked,
            "corrected_artifact_sha256": sha256_file(corrected_path) if corrected_path else None,
        },
    ]
    result["quality_basis"] = (
        "Explicit human declaration; tooling does not independently certify accuracy"
    )
    _new_json(output, result)
    return result


def export_translation_source(reference_path: Path, output_root: Path) -> Path:
    """Expose only reviewed English source text in a dedicated inference directory."""
    reference = read_json(reference_path)
    if (
        reference.get("kind") != "reference"
        or normalize_language(reference.get("language")) != "en"
    ):
        raise ValueError("Translation source export requires an English reference")
    if reference.get("quality_tier") not in {
        "human_reviewed_subtitle",
        "verified_verbatim",
    } or not reference.get("reviews"):
        raise ValueError("Review the English reference before exporting translation input")
    source_parent = reference_path.resolve().parent
    output_root = output_root.expanduser().resolve()
    if output_root == source_parent or output_root.is_relative_to(source_parent):
        raise ValueError("Translation source directory must be separate from evaluation references")
    if output_root.exists():
        raise FileExistsError("Use a new dedicated translation input directory")
    segments = validate_segments(reference.get("segments"))
    if not segments:
        raise ValueError("Reviewed English reference has no segments")
    output_root.mkdir(parents=True, exist_ok=False)
    output = output_root / "source-transcript.json"
    _new_json(
        output,
        {
            "schema_version": 1,
            "kind": "transcript",
            "language": "en",
            "input_provenance": "manually_corrected",
            "reference_quality_tier": reference["quality_tier"],
            "source_reference_sha256": sha256_file(reference_path),
            "dataset_split": reference.get("provenance", {}).get("dataset_split"),
            "source_title_id": reference.get("provenance", {}).get("title_id"),
            "input_identity": {
                key: value
                for key, value in reference.get("input_identity", {}).items()
                if key == "audio_sha256"
            },
            "segments": segments,
            "source_offset_seconds": reference.get("source_offset_seconds", 0.0),
            "note": "Reviewed English source only; mount this directory alone for translation-only inference",
        },
    )
    return output
