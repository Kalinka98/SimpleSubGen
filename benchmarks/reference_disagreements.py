"""Retrospective lexical review of frozen, reference-independent alignments.

This evaluator never calls the aligner, recognition, or reconstruction.  A
reviewed subtitle can describe lexical agreement, but cannot certify acoustic
correctness or supply words to a selected transcript.
"""

from __future__ import annotations

import itertools
import re
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .artifacts import artifact_path, read_json, sha256_file, utc_now, write_json, write_text
from .evaluation import normalize

VERSION = "reference-disagreement-v1"
CONDITIONS = (
    "whisper-v1", "parakeet-control", "parakeet-silence-midpoint", "qwen-asr-control"
)
FAMILIES = {
    "whisper-v1": "whisper", "parakeet-control": "parakeet",
    "parakeet-silence-midpoint": "parakeet", "qwen-asr-control": "qwen",
}
CATEGORIES = (
    "all_agree_reference_match", "all_agree_reference_difference",
    "exactly_one_family_matches", "multiple_families_match",
    "no_family_matches", "ambiguous_or_insufficient",
)
LIMITATIONS = [
    "All reference comparisons are retrospective lexical observations, not acoustic correctness judgments.",
    "Human-reviewed subtitles do not establish complete verbatim coverage without a separate declaration.",
    "Groundhog Day 01 and 03 have unresolved singing coverage; no candidate interval is excluded.",
    "Saved pairwise paths are not a common nonoverlapping four-way lattice; only directly cross-checked spans are grouped.",
    "Reference traces are separate evaluation-only minimum-edit paths; ties remain visible and never change frozen alignments.",
    "Pairwise queues overlap and are not counts of distinct acoustic errors or votes.",
    "Capitalization and repetitions are review heuristics, not automatic entity or error identification.",
    "No region oracle transcript is produced: coarse Qwen windows, unresolved paths and ungrouped gaps preclude defensible nonoverlapping selection.",
]


def lexical_trace(reference: list[str], hypothesis: list[str], max_cells: int = 1_000_000) -> dict:
    """Keep every minimum-edit local relationship, rather than resolving ties.

    Forward/backward edit costs identify all edges on any globally optimal path.
    A remote tie does not erase a uniquely mapped local span.  None denotes an
    insertion/deletion and is distinct from an unresolved multi-valued mapping.
    """
    rows, columns = len(reference) + 1, len(hypothesis) + 1
    if rows * columns > max_cells:
        return {"status": "unavailable", "reason": "evaluation_trace_cell_bound", "required_cells": rows * columns}
    forward = [list(range(columns))] + [[i] + [0] * (columns - 1) for i in range(1, rows)]
    for i in range(1, rows):
        for j in range(1, columns):
            forward[i][j] = min(
                forward[i - 1][j] + 1, forward[i][j - 1] + 1,
                forward[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
            )
    backward = [[0] * columns for _ in range(rows)]
    for i in range(rows - 1, -1, -1):
        for j in range(columns - 1, -1, -1):
            if i == rows - 1:
                backward[i][j] = columns - 1 - j
            elif j == columns - 1:
                backward[i][j] = rows - 1 - i
            else:
                backward[i][j] = min(
                    backward[i + 1][j] + 1, backward[i][j + 1] + 1,
                    backward[i + 1][j + 1] + (reference[i] != hypothesis[j]),
                )
    cost = forward[-1][-1]
    hyp_map, ref_map = [set() for _ in hypothesis], [set() for _ in reference]
    for i in range(rows):
        for j in range(columns):
            current = forward[i][j]
            if i < len(reference) and current + 1 + backward[i + 1][j] == cost:
                ref_map[i].add(None)
            if j < len(hypothesis) and current + 1 + backward[i][j + 1] == cost:
                hyp_map[j].add(None)
            if (
                i < len(reference) and j < len(hypothesis)
                and current + (reference[i] != hypothesis[j]) + backward[i + 1][j + 1] == cost
            ):
                hyp_map[j].add(i)
                ref_map[i].add(j)

    def encode(values):
        return sorted(values, key=lambda item: -1 if item is None else item)
    return {
        "status": "complete", "distance": cost,
        "hypothesis_to_reference": [encode(values) for values in hyp_map],
        "reference_to_hypothesis": [encode(values) for values in ref_map],
        "ambiguous_hypothesis_units": sum(len(values) != 1 for values in hyp_map),
        "ambiguous_reference_units": sum(len(values) != 1 for values in ref_map),
        "policy": "All optimal unit-cost lexical edit relationships; no selected path or acoustic alignment",
    }


def _lexical_units(text: str) -> tuple[list[str], list[list[int]]]:
    """Preserve legacy lexical symbols as well as word-token characters.

    The frozen word-token schema excludes currency symbols, whereas the legacy
    normalizer preserves them.  Original lexical spans therefore precede any
    mapping to canonical word tokens; '$50' must never silently become '50'.
    """
    words, spans, start = [], [], None
    for index, char in enumerate(text + " "):
        separator = char.isspace() or unicodedata.category(char).startswith("P")
        if not separator and start is None:
            start = index
        if separator and start is not None:
            units = normalize(text[start:index]).split()
            if len(units) != 1:
                raise ValueError("Lexical source span cannot be mapped without uncertainty")
            words.append(units[0])
            spans.append([start, index])
            start = None
    if words != normalize(text).split():
        raise ValueError("Lexical character spans do not reproduce the established document normalizer")
    return words, spans


def _candidate_units(evidence: dict) -> tuple[list[str], list[list[int]]]:
    words, lexical_spans = _lexical_units(evidence["canonical_text"])
    spans = []
    for token in evidence["canonical_tokens"]:
        start, end = token["char_span"]
        if evidence["canonical_text"][start:end] != token["text"]:
            raise ValueError("Canonical token source character span mismatch")
        overlapping = [index for index, (a, b) in enumerate(lexical_spans) if a < end and b > start]
        if not overlapping:
            raise ValueError("Canonical word token lacks a lexical source span")
        spans.append([overlapping[0], overlapping[-1] + 1])
    return words, spans


def _lexical_mapping_audit(evidence: dict) -> dict:
    words, lexical_spans = _lexical_units(evidence["canonical_text"])
    _, token_spans = _candidate_units(evidence)
    irregular = []
    for index, (word, (start, end)) in enumerate(zip(words, lexical_spans, strict=True)):
        tokens = [token for token, (a, b) in zip(evidence["canonical_tokens"], token_spans, strict=True) if a <= index < b]
        fully_covered = all(any(token["char_span"][0] <= position < token["char_span"][1] for token in tokens) for position in range(start, end))
        if not fully_covered:
            irregular.append({
                "unit_index": index, "normalized_text": word,
                "canonical_char_span": [start, end], "raw_text": evidence["canonical_text"][start:end],
                "overlapping_token_ids": [token["token_id"] for token in tokens],
                "status": "lexical_unit_extends_word_tokens" if tokens else "lexical_unit_without_word_token",
            })
    return {"normalized_unit_count": len(words), "irregular_units": irregular, "policy": "Full original document units retained; symbol-bearing units map by overlapping original character spans, never by dropping symbols"}


def _reference_units(reference: dict) -> tuple[list[str], list[dict]]:
    units, evidence = [], []
    cues = reference.get("cues") or []
    duration = reference.get("clip_duration_seconds")
    for index, segment in enumerate(reference["segments"]):
        matching = [cue for cue in cues if all(cue.get(key) == segment[key] for key in ("start", "end", "text"))]
        cue = matching[0] if len(matching) == 1 else {}
        words = normalize(segment["text"]).split()
        for word_index, word in enumerate(words):
            evidence.append({
                "unit_index": len(units), "text": word,
                "cue_id": cue.get("cue_id", f"revision-segment-{index:06d}"),
                "cue_id_scope": "original_cue" if cue.get("cue_id") else "this_reference_revision_segment",
                "json_pointer": f"/segments/{index}", "cue_word_index": word_index,
                "start_seconds": segment["start"], "end_seconds": segment["end"],
                "boundary_uncertainty": bool(cue.get("boundary_clipped")) or bool(
                    reference.get("boundary_cues_require_review")
                    and (segment["start"] == 0 or segment["end"] == duration)
                ),
                "annotation_scope_uncertainty": bool(re.search(r"[\[\]♪♫♬]", segment["text"])),
            })
            units.append(word)
    explicit = reference.get("text")
    if explicit is not None and normalize(explicit).split() != units:
        raise ValueError("Explicit reference text and timed segments disagree; review mapping is insufficient")
    return units, evidence


def _mapped_span(token_range: list[int], token_units: list[list[int]], trace: dict) -> dict:
    start, end = token_range
    if start == end:
        return {"status": "insufficient", "reason": "empty_pair_side_has_no_unique_reference_span"}
    if not 0 <= start < end <= len(token_units):
        raise ValueError("Frozen token range exceeds canonical evidence")
    if trace["status"] != "complete":
        return {"status": "insufficient", "reason": trace["reason"]}
    unit_start, unit_end = token_units[start][0], token_units[end - 1][1]
    if (start and token_units[start - 1][1] > unit_start) or (end < len(token_units) and token_units[end][0] < unit_end):
        return {"status": "ambiguous", "reason": "lexical_unit_crosses_frozen_word_token_boundary"}
    possibilities = trace["hypothesis_to_reference"][unit_start:unit_end]
    if not possibilities or any(len(value) != 1 for value in possibilities):
        return {"status": "ambiguous", "reason": "minimum_edit_reference_mapping_tie"}
    mapping = [value[0] for value in possibilities]
    if any(value is None for value in mapping):
        return {"status": "insufficient", "reason": "candidate_insertion_has_no_reference_unit"}
    if mapping != list(range(mapping[0], mapping[-1] + 1)):
        return {"status": "ambiguous", "reason": "reference_gap_inside_candidate_span"}
    return {"status": "mapped", "reference_unit_range": [mapping[0], mapping[-1] + 1], "hypothesis_unit_range": [unit_start, unit_end]}


def strict_groups(pairs: dict) -> tuple[list[dict], Counter]:
    """Group only exact span correspondences confirmed by all six frozen pairs."""
    first, second = CONDITIONS[:2]
    by_orientation = {}
    for label, pair in pairs.items():
        left, right = label.split("--")
        by_orientation[left, right] = pair
    missing = set(itertools.combinations(CONDITIONS, 2)) - set(by_orientation)
    if missing:
        raise ValueError(f"Six exact condition pairs are required: {sorted(missing)}")

    def safe(region):
        allowed = {"coarse_or_unavailable_timing_no_word_alignment", "lexical_alias_not_semantic_equivalence"}
        return (
            region["relation"] != "unresolved"
            and not region.get("alternative_predecessor_edges")
            and not set(region.get("uncertainty", [])) - allowed
        )

    def lookup(left, right, left_range=None, right_range=None):
        swapped = (left, right) not in by_orientation
        pair = by_orientation[(right, left) if swapped else (left, right)]
        a, b = ("right", "left") if swapped else ("left", "right")
        return [(pair, region) for region in pair["regions"] if (
            safe(region)
            and (left_range is None or region[a]["token_range"] == left_range)
            and (right_range is None or region[b]["token_range"] == right_range)
            and region[a]["token_range"][0] < region[a]["token_range"][1]
            and region[b]["token_range"][0] < region[b]["token_range"][1]
        )]

    groups, rejected = [], Counter()
    for anchor in by_orientation[first, second]["regions"]:
        ranges = {first: anchor["left"]["token_range"], second: anchor["right"]["token_range"]}
        if anchor["relation"] == "unresolved" or any(a == b for a, b in ranges.values()):
            rejected["anchor_gap_or_unresolved"] += 1
            continue
        if not safe(anchor):
            rejected["anchor_discrete_alignment_ambiguity"] += 1
            continue
        linked, reason = [], None
        for condition in CONDITIONS[2:]:
            matches = lookup(first, condition, ranges[first])
            if len(matches) != 1:
                reason = "missing_or_nonunique_anchor_correspondence"
                break
            _, region = matches[0]
            ranges[condition] = region["right"]["token_range"]
        if not reason:
            for left, right in itertools.combinations(CONDITIONS, 2):
                matches = lookup(left, right, ranges[left], ranges[right])
                if len(matches) != 1:
                    reason = "cross_pair_inconsistency_or_grouping_difference"
                    break
                pair, region = matches[0]
                linked.append({"pair": f"{left}--{right}", "region_id": region["region_id"], "saved_uncertainty": region.get("uncertainty", [])})
        if reason:
            rejected[reason] += 1
        else:
            groups.append({"group_id": f"g{len(groups):06d}", "token_ranges": ranges, "frozen_regions": linked})
    return groups, rejected


def classify_group(group: dict, evidence: dict, traces: dict, token_units: dict, reference_words: list[str], reference_evidence: list[dict]) -> dict:
    mapped = {condition: _mapped_span(group["token_ranges"][condition], token_units[condition], traces[condition]) for condition in CONDITIONS}
    result = {**group, "reference_mappings": mapped, "category": "ambiguous_or_insufficient"}
    ranges = {tuple(value["reference_unit_range"]) for value in mapped.values() if value["status"] == "mapped"}
    if len(ranges) != 1 or any(value["status"] != "mapped" for value in mapped.values()):
        result["reason"] = "reference_mapping_tie_gap_or_different_spans"
        return result
    start, end = ranges.pop()
    ref = reference_words[start:end]
    alternatives = {}
    for condition in CONDITIONS:
        a, b = mapped[condition]["hypothesis_unit_range"]
        words, _ = _candidate_units(evidence[condition])
        left, right = group["token_ranges"][condition]
        tokens = evidence[condition]["canonical_tokens"][left:right]
        char_start, char_end = tokens[0]["char_span"][0], tokens[-1]["char_span"][1]
        _, lexical_spans = _lexical_units(evidence[condition]["canonical_text"])
        alternatives[condition] = {
            "text": evidence[condition]["canonical_text"][char_start:char_end],
            "normalized_units": words[a:b], "matches_reference": words[a:b] == ref,
            "evaluation_char_span": [lexical_spans[a][0], lexical_spans[b - 1][1]],
            "evaluation_original_text": evidence[condition]["canonical_text"][lexical_spans[a][0]:lexical_spans[b - 1][1]],
        }
    families = {family: any(value["matches_reference"] for condition, value in alternatives.items() if FAMILIES[condition] == family) for family in set(FAMILIES.values())}
    all_agree = len({tuple(value["normalized_units"]) for value in alternatives.values()}) == 1
    count = sum(families.values())
    category = (
        "all_agree_reference_match" if all_agree and count == 3 else
        "all_agree_reference_difference" if all_agree else
        "exactly_one_family_matches" if count == 1 else
        "multiple_families_match" if count > 1 else "no_family_matches"
    )
    refs = reference_evidence[start:end]
    result.update(
        category=category, alternatives=alternatives, family_matches=dict(sorted(families.items())),
        reference_unit_range=[start, end], reference_text=" ".join(ref),
        reference_cue_ids=list(dict.fromkeys(unit["cue_id"] for unit in refs)),
        reference_evidence=refs,
        uncertainty=sorted({flag for unit in refs for flag in ("boundary_crossing_reference" if unit["boundary_uncertainty"] else None, "reference_annotation_scope" if unit["annotation_scope_uncertainty"] else None) if flag}),
        interpretation="Lexical relationship to this reviewed revision; not verified acoustic correctness",
    )
    if result["uncertainty"]:
        result["provisional_lexical_category"] = category
        result["category"] = "ambiguous_or_insufficient"
        result["reason"] = "reference_boundary_or_annotation_uncertainty"
    return result


def _queues(region: dict) -> list[str]:
    queues = []
    left, right = region["left"]["text"], region["right"]["text"]
    if region["relation"] in {"left_only", "right_only"}:
        queues.append("pairwise_gap")
    if region["relation"] == "unresolved":
        queues.append("unresolved_alignment")
    for text in (left, right):
        words = normalize(text).split()
        if any(words[i:i + length] == words[i + length:i + length * 2] for length in (1, 2, 3) for i in range(len(words) - length * 2 + 1)):
            queues.append("repetition_review")
    if normalize(left) != normalize(right) and left and right and (re.search(r"\b[A-Z][a-z]{2,}", left) or re.search(r"\b[A-Z][a-z]{2,}", right)):
        queues.append("capitalized_spelling_review")
    return sorted(set(queues))


def _deletion_runs(trace: dict, reference_evidence: list[dict]) -> list[dict]:
    if trace["status"] != "complete":
        return []
    runs, start = [], None
    for index, possible in enumerate([*trace["reference_to_hypothesis"], []]):
        if possible == [None] and start is None:
            start = index
        if possible != [None] and start is not None:
            units = reference_evidence[start:index]
            runs.append({
                "reference_unit_range": [start, index], "word_count": index - start,
                "reference_text": " ".join(unit["text"] for unit in units),
                "reference_cue_ids": list(dict.fromkeys(unit["cue_id"] for unit in units)),
                "reference_evidence": units,
                "interpretation": "Uniquely deleted reference units in lexical evaluation trace; missing acoustic speech is not established",
            })
            start = None
    return runs


def _repetitions(evidence: dict) -> list[dict]:
    words, spans = _candidate_units(evidence)
    _, lexical_spans = _lexical_units(evidence["canonical_text"])
    records = []
    for length in (1, 2, 3):
        for start in range(len(words) - length * 2 + 1):
            if words[start:start + length] != words[start + length:start + length * 2]:
                continue
            end = start + length * 2
            tokens = [token for token, (a, b) in zip(evidence["canonical_tokens"], spans, strict=True) if a < end and b > start]
            records.append({
                "hypothesis_unit_range": [start, end], "repeated_phrase_units": words[start:start + length],
                "token_ids": [token["token_id"] for token in tokens],
                "canonical_char_span": [lexical_spans[start][0], lexical_spans[end - 1][1]],
                "interpretation": "Adjacent lexical repetition, which may be intentional speech; inspect saved raw/timing evidence",
            })
    return records


def _phrase_gaps(pair: dict, conditions: tuple[str, str], token_units: dict, traces: dict) -> list[dict]:
    runs, current = [], []

    def finalize():
        if not current:
            return
        relation = current[0]["relation"]
        side = "left" if relation == "left_only" else "right"
        condition = conditions[0] if side == "left" else conditions[1]
        token_range = [current[0][side]["token_range"][0], current[-1][side]["token_range"][1]]
        first, last = current[0][side]["char_span"], current[-1][side]["char_span"]
        runs.append({
            "region_ids": [region["region_id"] for region in current], "relation": relation,
            "present_condition": condition, "token_range": token_range,
            "text": pair["canonical_texts"][side][first[0]:last[1]],
            "canonical_char_span": [first[0], last[1]], "canonical_token_count": token_range[1] - token_range[0],
            "reference_mapping": _mapped_span(token_range, token_units[condition], traces[condition]),
            "interpretation": "Contiguous one-sided phrase in a frozen pair; omitted acoustic speech is not established",
        })

    for region in pair["regions"]:
        if region["relation"] not in {"left_only", "right_only"}:
            finalize()
            current = []
            continue
        if current and region["relation"] != current[-1]["relation"]:
            finalize()
            current = []
        current.append(region)
    finalize()
    return runs


def _identity(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": sha256_file(path)}


def _load_pinned(root: Path, record: dict, accessed: dict) -> tuple[Path, dict]:
    path = artifact_path(root, record["path"])
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Frozen Phase 2 artifact hash mismatch: {path}")
    accessed[str(path)] = record["sha256"]
    return path, read_json(path)


def _scene(scene: dict, root: Path, selected: dict, accessed: dict) -> dict:
    sample_id = scene["sample_id"]
    if selected.get("split") != "development" or selected.get("reservation_only"):
        raise ValueError("Only completed development samples may enter reference evaluation")
    ref_path = Path(selected["reference_path"]).resolve()
    reference_sha = sha256_file(ref_path)
    if reference_sha != selected["reference_sha256"]:
        raise ValueError("Reviewed selection reference SHA256 mismatch")
    accessed[str(ref_path)] = reference_sha
    reference = read_json(ref_path)
    if reference.get("kind") != "reference" or reference.get("language") != "en" or reference.get("quality_tier") not in {"human_reviewed_subtitle", "verified_verbatim"}:
        raise ValueError("Reference analysis requires an explicitly reviewed English revision")
    if reference["quality_tier"] != selected["reference_quality_tier"]:
        raise ValueError("Selection and reference quality tiers differ")
    evidence, traces, unit_spans, bundles = {}, {}, {}, {}
    ref_words, ref_units = _reference_units(reference)
    for record in scene["hypotheses"]:
        label = record["label"]
        if label not in CONDITIONS or label in evidence:
            raise ValueError("Unexpected or duplicate frozen hypothesis")
        path, item = _load_pinned(root, record, accessed)
        if item.get("kind") != "cross_model_hypothesis" or item.get("sample_id") != sample_id or item.get("condition") != label:
            raise ValueError("Frozen hypothesis sample or condition identity mismatch")
        identity = item["input_identity"]
        expected_identity = {
            "audio_sha256": selected["audio_sha256"],
            "media_sha256": selected["media_identity"]["sha256"],
            "selected_stream_index": selected["audio_stream"],
            "source_offset_seconds": selected["start_seconds"],
        }
        if identity != expected_identity or identity["audio_sha256"] != (reference.get("input_identity") or {}).get("audio_sha256"):
            raise ValueError("Reference and frozen hypothesis must identify exactly the same selected audio, stream and timeline")
        if FAMILIES[label] != ("qwen" if item["model_family"] == "qwen-asr" else item["model_family"]):
            raise ValueError("Frozen hypothesis model family mismatch")
        evidence[label], bundles[label] = item, {"path": str(path), "sha256": record["sha256"], "hypothesis_id": item["hypothesis_id"], "source_identity": item["source_identity"]}
        words, unit_spans[label] = _candidate_units(item)
        traces[label] = lexical_trace(ref_words, words)
    if set(evidence) != set(CONDITIONS):
        raise ValueError("Four frozen development hypotheses are required")
    pairs, sources = {}, {}
    for record in scene["pairs"]:
        label = record["label"]
        path, pair = _load_pinned(root, record, accessed)
        left, right = label.split("--")
        if label in pairs or pair.get("kind") != "cross_model_alignment" or pair.get("sample_id") != sample_id:
            raise ValueError("Unexpected frozen pair identity")
        if pair.get("left_hypothesis_id") != evidence[left]["hypothesis_id"] or pair.get("right_hypothesis_id") != evidence[right]["hypothesis_id"] or pair.get("input_identity") != evidence[left]["input_identity"]:
            raise ValueError("Frozen pair hypothesis or input identity mismatch")
        pairs[label], sources[label] = pair, {"path": str(path), "sha256": record["sha256"]}
    groups, rejected = strict_groups(pairs)
    classified = [classify_group(group, evidence, traces, unit_spans, ref_words, ref_units) for group in groups]
    pair_reviews, queues = [], Counter()
    for label, pair in pairs.items():
        left, right = label.split("--")
        for index, region in enumerate(pair["regions"]):
            tags = _queues(region)
            queues.update(tags)
            pair_reviews.append({
                "pair": label, "region_id": region["region_id"],
                "frozen_region": {**sources[label], "json_pointer": f"/regions/{index}"},
                "relation": region["relation"], "correlated_hypotheses": pair["correlated_hypotheses"],
                "text": {"left": region["left"]["text"], "right": region["right"]["text"]},
                "token_ranges": {"left": region["left"]["token_range"], "right": region["right"]["token_range"]},
                "reference_mappings": {
                    "left": _mapped_span(region["left"]["token_range"], unit_spans[left], traces[left]),
                    "right": _mapped_span(region["right"]["token_range"], unit_spans[right], traces[right]),
                },
                "review_queues": tags, "audio_seek_interval": region.get("audio_seek_interval"),
                "saved_origin_attribution": region.get("origin_attribution"),
                "saved_within_model_evidence": region.get("within_model_evidence"),
                "interpretation": "A saved recognition/reconstruction difference; reference matches do not establish its acoustic cause",
            })
    coverage = {}
    for label in CONDITIONS:
        grouped = {index for group in classified for index in range(*group["token_ranges"][label])}
        resolved = {index for group in classified if group["category"] != "ambiguous_or_insufficient" for index in range(*group["token_ranges"][label])}
        coverage[label] = {"total_canonical_tokens": len(evidence[label]["canonical_tokens"]), "strict_group_tokens": len(grouped), "lexically_classified_tokens": len(resolved)}
    counts = Counter(group["category"] for group in classified)
    return {
        "schema_version": 1, "kind": "reference_disagreement_scene", "methodology": VERSION,
        "sample_id": sample_id, "reference": {"path": str(ref_path), "sha256": reference_sha, "quality_tier": reference["quality_tier"], "parent_reference_sha256": reference.get("parent_reference_sha256"), "normalized_words": len(ref_words)},
        "singing_scope_unresolved": sample_id in {"groundhog-day-01", "groundhog-day-03"},
        "reference_scope": "Human-reviewed subtitle scope; all-vocal completeness not assumed" if reference["quality_tier"] != "verified_verbatim" else "Existing operator-declared verified verbatim scope, including documented disputes",
        "hypotheses": bundles, "frozen_pairs": sources, "lexical_reference_traces": traces,
        "lexical_mapping_audit": {label: _lexical_mapping_audit(item) for label, item in evidence.items()},
        "groups": classified, "pair_reviews": pair_reviews,
        "pairwise_phrase_gap_review": {
            label: _phrase_gaps(pair, tuple(label.split("--")), unit_spans, traces)
            for label, pair in pairs.items()
        },
        "within_hypothesis_repetition_review": {label: _repetitions(item) for label, item in evidence.items()},
        "reference_deletion_review": {label: _deletion_runs(traces[label], ref_units) for label in CONDITIONS},
        "summary": {
            "frozen_pair_regions": len(pair_reviews), "strict_groups": len(classified),
            "category_counts": {key: counts[key] for key in CATEGORIES},
            "category_status": {key: "observed" if counts[key] else "not_observed_in_strict_classifiable_subset" for key in CATEGORIES},
            "rejected_anchor_regions": dict(sorted(rejected.items())), "token_coverage": coverage,
            "review_queue_counts": dict(sorted(queues.items())),
            "denominator_note": "Categories count nonoverlapping strict four-hypothesis groups. Pair queues count saved pair regions and overlap across pairs.",
        },
        "limitations": LIMITATIONS,
    }


def render_report(report: dict) -> str:
    lines = ["# Reference-backed disagreement review", "", "Retrospective lexical analysis of unchanged Phase 2 alignments. No transcript is selected or rewritten.", "", "| Sample | Pair regions | Strict groups | Reference tier |", "| --- | ---: | ---: | --- |"]
    for scene in report["samples"]:
        lines.append(f"| {scene['sample_id']} | {scene['summary']['frozen_pair_regions']} | {scene['summary']['strict_groups']} | {scene['reference']['quality_tier']} |")
    lines += ["", "## Strict-group lexical relationships", "", "| Category | Groups |", "| --- | ---: |"]
    for key, count in report["summary"]["category_counts"].items():
        lines.append(f"| {key} | {count} |")
    lines += ["", "All six saved pair correspondences must identify exactly the same four spans. A category also requires a unique, common reference span in separate minimum-edit evaluation traces. Other correspondences are retained for review rather than forced into transitive groups.", "", "Parakeet conditions share one model family. A family match means at least one existing condition matches the reference phrase; it supplies no additional vote.", "", "## Oracle level 3", "", report["region_oracle"]["reason"], "", "No region-level oracle transcript or WER is reported. Scene-level and globally fixed candidate oracle results are in the separate matrix evaluation report.", "", "## Limitations", ""]
    lines.extend(f"- {item}" for item in LIMITATIONS)
    return "\n".join(lines) + "\n"


def analyze_disagreements(alignment_report_path: Path, selection_path: Path, output_root: Path) -> Path:
    """Evaluate pinned saved correspondence artifacts with explicit reviewed refs."""
    alignment_report_path, selection_path = alignment_report_path.resolve(), selection_path.resolve()
    alignment, selection = read_json(alignment_report_path), read_json(selection_path)
    if alignment.get("kind") != "cross_model_analysis" or selection.get("kind") != "asr_selection":
        raise ValueError("An existing cross-model report and explicit reviewed selection are required")
    scenes = alignment.get("samples", [])
    if not scenes or any(scene.get("status") != "complete" for scene in scenes):
        raise ValueError("Only a completed frozen alignment report may be evaluated")
    selected = {sample["sample_id"]: sample for sample in selection.get("samples", []) if sample.get("split") == "development" and not sample.get("reservation_only")}
    if len(selected) != sum(sample.get("split") == "development" and not sample.get("reservation_only") for sample in selection.get("samples", [])):
        raise ValueError("Development sample selection IDs must be unique")
    if set(selected) != {scene["sample_id"] for scene in scenes} or len(scenes) != len(selected):
        raise ValueError("Reviewed selection must exactly match the frozen development scene cohort")
    if any("black-mirror" in key or "rick-and-morty" in key for key in selected):
        raise ValueError("Holdout samples are excluded from this development analysis")
    accessed = {str(alignment_report_path): sha256_file(alignment_report_path), str(selection_path): sha256_file(selection_path)}
    evaluated = [_scene(scene, alignment_report_path.parent, selected[scene["sample_id"]], accessed) for scene in scenes]
    out = output_root.resolve() / "disagreements" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12])
    protected_roots = [alignment_report_path.parent, *[Path(sample["reference_path"]).resolve().parent for sample in selected.values()]]
    if any(out.is_relative_to(path) for path in protected_roots):
        raise ValueError("Use separate application output storage outside input artifact directories")
    out.mkdir(parents=True, exist_ok=False)
    summaries = []
    for scene in evaluated:
        relative = f"samples/{scene['sample_id']}.json"
        write_json(out / relative, scene)
        summaries.append({key: value for key, value in scene.items() if key in {"sample_id", "reference", "summary", "singing_scope_unresolved"}} | {"path": relative, "sha256": sha256_file(out / relative)})
    categories = {key: sum(scene["summary"]["category_counts"][key] for scene in evaluated) for key in CATEGORIES}
    for path, digest in accessed.items():
        if sha256_file(path) != digest:
            raise ValueError(f"Evaluation input changed during analysis: {path}")
    report = {
        "schema_version": 1, "kind": "reference_disagreement_report", "methodology": VERSION,
        "status": "complete",
        "created_at": utc_now(), "alignment_report": _identity(alignment_report_path),
        "reviewed_selection": _identity(selection_path), "implementation": _identity(Path(__file__)),
        "lexical_normalizer": _identity(Path(__file__).with_name("evaluation.py")),
        "policy": {"evaluation_only": True, "references_used_posthoc": True, "alignment_recomputed": False, "inference_or_reconstruction": False, "hypothesis_selection": False, "voting": False},
        "samples": summaries,
        "summary": {
            "samples": len(evaluated),
            "frozen_pair_regions": sum(scene["summary"]["frozen_pair_regions"] for scene in evaluated),
            "strict_groups": sum(scene["summary"]["strict_groups"] for scene in evaluated),
            "category_counts": categories,
            "quality_tier_category_counts": {
                tier: {key: sum(scene["summary"]["category_counts"][key] for scene in evaluated if scene["reference"]["quality_tier"] == tier) for key in CATEGORIES}
                for tier in sorted({scene["reference"]["quality_tier"] for scene in evaluated})
            },
        },
        "region_oracle": {"status": "unavailable", "transcript_produced": False, "reason": "The frozen representation lacks a complete common nonoverlapping four-way lattice, including insertion slots, alternative tied paths and fine Qwen timing. The strict directly checked subset does not cover all candidate/reference material. Selecting only scored spans would drop unresolved or missing coverage and could artificially improve WER; region-level oracle evaluation is deferred."},
        "accessed_input_files": [{"path": path, "sha256": digest} for path, digest in sorted(accessed.items())],
        "inputs_unchanged_after_analysis": True, "limitations": LIMITATIONS,
    }
    write_json(out / "report.json", report)
    write_text(out / "report.md", render_report(report))
    write_json(out / "manifest.json", {
        "schema_version": 1, "kind": "reference_disagreement_export", "status": "complete",
        "created_at": utc_now(), "methodology": VERSION,
        "alignment_report": report["alignment_report"], "reviewed_selection": report["reviewed_selection"],
        "implementation": report["implementation"], "lexical_normalizer": report["lexical_normalizer"],
        "artifacts": [
            {"path": str(path.relative_to(out)), "sha256": sha256_file(path)}
            for path in sorted(out.rglob("*")) if path.is_file()
        ],
    })
    return out
