"""Evaluation-only scoring of frozen orthographic phrase correspondence judgments.

This module consumes saved phrase groups. It does not construct alignments, inspect
models, reconstruct subtitles, or infer timing quality from phrase coverage.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from benchmarks.artifacts import file_identity, read_json, utc_now, write_json, write_text


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _digest(value: object, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _indices(value: object, size: int, label: str) -> list[int]:
    if not isinstance(value, list) or any(
        type(i) is not int or i < 0 or i >= size for i in value
    ) or len(value) != len(set(value)):
        raise ValueError(f"{label} must contain unique, in-range integer phrase indices")
    return value


def _span(value: object, size: int, label: str) -> tuple[int, int]:
    if not isinstance(value, list) or len(value) != 2 or any(
        type(i) is not int for i in value
    ) or not 0 <= value[0] <= value[1] <= size:
        raise ValueError(f"Invalid {label}")
    return value[0], value[1]


def _validate_packet(packet: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if packet.get("schema_version") != 1 or packet.get("kind") != (
        "independent_phrase_judgment_inputs"
    ):
        raise ValueError("Expected a versioned independent phrase judgment input packet")
    pairs = packet.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("Input packet must contain pairs")
    result = {}
    for pair in pairs:
        if not isinstance(pair, dict):
            raise TypeError("Each input pair must be an object")
        pair_id = pair.get("pair_id")
        if not isinstance(pair_id, str) or not pair_id or pair_id in result:
            raise ValueError("Input pair IDs must be unique nonempty strings")
        for side in ("source", "target"):
            text, phrases = pair.get(f"{side}_text"), pair.get(f"{side}_phrases")
            if not isinstance(text, str) or not isinstance(phrases, list):
                raise TypeError(f"Invalid {side} text or phrase array in {pair_id}")
            cursor, identifiers = 0, set()
            for phrase in phrases:
                if not isinstance(phrase, dict):
                    raise TypeError("Each phrase must be an object")
                identifier = phrase.get("phrase_id")
                if not isinstance(identifier, str) or not identifier or identifier in identifiers:
                    raise ValueError("Phrase IDs must be unique nonempty strings within each side")
                identifiers.add(identifier)
                start, end = _span(phrase.get("char_span"), len(text), "phrase char_span")
                ca, cb = _span(
                    phrase.get("content_char_span"), len(text), "phrase content_char_span",
                )
                if start != cursor or not start <= ca <= cb <= end:
                    raise ValueError("Phrase spans must partition text and contain content spans")
                if phrase.get("text") != text[start:end]:
                    raise ValueError("Phrase text does not match its exact original char span")
                if not isinstance(phrase.get("boundary_reason"), str):
                    raise TypeError("Phrase boundary metadata is required")
                cursor = end
            if cursor != len(text):
                raise ValueError("Phrase spans must cover the complete original text")
        result[pair_id] = pair
    return result


def _case_hashes(pair: dict[str, Any]) -> dict[str, Any]:
    return {
        "pair_id": pair["pair_id"],
        "source_text_sha256": _sha(pair["source_text"].encode("utf-8")),
        "target_text_sha256": _sha(pair["target_text"].encode("utf-8")),
        "source_phrases_canonical_sha256": _sha(_canonical(pair["source_phrases"])),
        "target_phrases_canonical_sha256": _sha(_canonical(pair["target_phrases"])),
        "phrase_bytes_sha256": _sha(_canonical({
            "source_phrases": pair["source_phrases"],
            "target_phrases": pair["target_phrases"],
        })),
    }


def _validate_case_hashes(records: object, pairs: dict[str, dict[str, Any]]) -> None:
    if not isinstance(records, list):
        raise TypeError("All input case hashes are required")
    found = {}
    for record in records:
        if not isinstance(record, dict) or record.get("pair_id") not in pairs:
            raise ValueError("Unknown case hash pair ID")
        pair_id = record["pair_id"]
        if pair_id in found:
            raise ValueError("Duplicate case hash pair ID")
        expected = _case_hashes(pairs[pair_id])
        if any(record.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Exact text or phrase bytes hash mismatch for {pair_id}")
        for side in ("source", "target"):
            count_key = f"{side}_phrase_count"
            if count_key in record and record[count_key] != len(pairs[pair_id][f"{side}_phrases"]):
                raise ValueError(f"Phrase count mismatch for {pair_id}")
        found[pair_id] = record
    if set(found) != set(pairs):
        raise ValueError("Case hashes must cover every packet pair exactly once")


def _validate_judgments(
    judgments: dict[str, Any], pairs: dict[str, dict[str, Any]], packet_sha256: str,
) -> list[dict[str, Any]]:
    if judgments.get("schema_version") != 1 or judgments.get("kind") != (
        "independent_ai_phrase_judgments"
    ) or judgments.get("status") != "frozen":
        raise ValueError("Expected frozen independent AI phrase judgments")
    if judgments.get("input_packet", {}).get("sha256") != packet_sha256:
        raise ValueError("Judgment input packet SHA-256 mismatch")
    _validate_case_hashes(judgments.get("case_hashes"), pairs)
    regions = judgments.get("regions")
    if not isinstance(regions, list) or not regions:
        raise ValueError("At least one closed-world judgment region is required")
    seen_ids, seen_phrases = set(), set()
    for region in regions:
        if not isinstance(region, dict) or region.get("pair_id") not in pairs:
            raise ValueError("Unknown judgment region pair")
        region_id = region.get("region_id")
        if not isinstance(region_id, str) or not region_id or region_id in seen_ids:
            raise ValueError("Region IDs must be unique nonempty strings")
        seen_ids.add(region_id)
        if region.get("closed_world_scope") is not True:
            raise ValueError("Only explicitly closed-world regions may be scored")
        pair = pairs[region["pair_id"]]
        for side in ("source", "target"):
            selected = _indices(
                region.get(f"{side}_phrase_indices"), len(pair[f"{side}_phrases"]),
                f"{region_id} selected {side}",
            )
            originals = [dict(phrase_index=i, **pair[f"{side}_phrases"][i]) for i in selected]
            if region.get(f"{side}_phrases") != originals:
                raise ValueError(f"Original phrase IDs, spans or text differ in {region_id}")
            for index in selected:
                key = (region["pair_id"], side, index)
                if key in seen_phrases:
                    raise ValueError("Overlapping region phrase scopes would double-count labels")
                seen_phrases.add(key)
            for key in (f"{side}_only_phrase_indices", f"excluded_{side}_phrase_indices"):
                indices = _indices(region.get(key), len(pair[f"{side}_phrases"]), key)
                if not set(indices) <= set(selected):
                    raise ValueError(f"{key} lies outside the selected region")
            if set(region[f"{side}_only_phrase_indices"]) & set(
                region[f"excluded_{side}_phrase_indices"]
            ):
                raise ValueError("A phrase cannot be both null and excluded")
        links = {}
        for key in ("sure_links", "possible_links"):
            values = region.get(key)
            if not isinstance(values, list):
                raise TypeError(f"{key} must be a list")
            edges = set()
            for edge in values:
                if not isinstance(edge, list) or len(edge) != 2 or any(
                    type(i) is not int for i in edge
                ):
                    raise ValueError("Phrase links must be two integer indices")
                for side, index in zip(("source", "target"), edge):
                    if index not in region[f"{side}_phrase_indices"]:
                        raise ValueError("Judgment link lies outside selected region scope")
                    if index in region[f"{side}_only_phrase_indices"] + region[
                        f"excluded_{side}_phrase_indices"
                    ]:
                        raise ValueError("Null or excluded phrases cannot have judgment links")
                edges.add(tuple(edge))
            if len(edges) != len(values):
                raise ValueError("Duplicate judgment links")
            links[key] = edges
        if links["sure_links"] & links["possible_links"]:
            raise ValueError("possible_links must contain additional uncertain edges only")
        for side, position in (("source", 0), ("target", 1)):
            linked = {edge[position] for edge in links["sure_links"] | links["possible_links"]}
            classified = linked | set(region[f"{side}_only_phrase_indices"]) | set(
                region[f"excluded_{side}_phrase_indices"]
            )
            if classified != set(region[f"{side}_phrase_indices"]):
                raise ValueError("Every selected phrase must be linked, explicit null, or excluded")
    return regions


def _normalize_predictions(
    predictions: dict[str, Any], pairs: dict[str, dict[str, Any]], packet_sha256: str,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    if predictions.get("schema_version") != 1 or predictions.get("kind") != (
        "phrase_policy_predictions"
    ):
        raise ValueError("Expected versioned phrase_policy_predictions")
    if predictions.get("input_packet", {}).get("sha256") != packet_sha256:
        raise ValueError("Prediction input packet SHA-256 mismatch")
    if "case_hashes" in predictions:
        _validate_case_hashes(predictions["case_hashes"], pairs)
    conditions = predictions.get("conditions", predictions.get("predictions"))
    if not isinstance(conditions, dict) or not conditions:
        raise ValueError("Prediction conditions must be a nonempty object")
    for name, by_pair in conditions.items():
        if not isinstance(name, str) or not name or not isinstance(by_pair, dict):
            raise ValueError("Each named condition must map pair IDs to phrase groups")
        if not set(by_pair) <= set(pairs):
            raise ValueError("Prediction contains an unknown pair ID")
        for pair_id, groups in by_pair.items():
            if not isinstance(groups, list):
                raise TypeError("Predicted phrase groups must be a list")
            pair = pairs[pair_id]
            for group in groups:
                if not isinstance(group, dict):
                    raise TypeError("Each predicted phrase group must be an object")
                for side in ("source", "target"):
                    indices = _indices(
                        group.get(f"{side}_phrase_indices"), len(pair[f"{side}_phrases"]),
                        f"Prediction {side}",
                    )
                    if f"{side}_phrases" in group:
                        expected = [dict(phrase_index=i, **pair[f"{side}_phrases"][i])
                                    for i in indices]
                        if group[f"{side}_phrases"] != expected:
                            raise ValueError("Predicted original phrase records do not match packet")
                source, target = group["source_phrase_indices"], group["target_phrase_indices"]
                kind = group.get("kind")
                valid = (
                    kind == "supported" and bool(source) and bool(target)
                    or kind == "source_only" and bool(source) and not target
                    or kind == "target_only" and not source and bool(target)
                )
                if not valid:
                    raise ValueError("Prediction kind and populated phrase sides disagree")
                if type(group.get("ambiguous", False)) is not bool:
                    raise ValueError("Prediction ambiguous flag must be boolean")
    return conditions


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _edge_metrics(
    predicted: set[tuple[int, int]], sure: set[tuple[int, int]], possible: set[tuple[int, int]],
) -> dict[str, Any]:
    allowed = sure | possible
    precision, recall = _ratio(len(predicted & allowed), len(predicted)), _ratio(
        len(predicted & sure), len(sure),
    )
    f1 = None
    if precision is not None and recall is not None:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    denominator = len(predicted) + len(sure)
    return {
        "predicted_edge_count": len(predicted),
        "sure_edge_count": len(sure),
        "additional_possible_edge_count": len(possible),
        "matched_sure_edge_count": len(predicted & sure),
        "matched_allowable_edge_count": len(predicted & allowed),
        "false_edge_count": len(predicted - allowed),
        "missed_sure_edge_count": len(sure - predicted),
        "precision": precision, "recall": recall, "f1": f1,
        "phrase_alignment_error_rate": (
            1 - (len(predicted & sure) + len(predicted & allowed)) / denominator
            if denominator else None
        ),
    }


def _null_metrics(
    eligible: set[int], gold_null: set[int], predicted_null: set[int], linked: set[int],
) -> dict[str, Any]:
    declared = predicted_null & eligible
    supported = linked & eligible
    conflicts = declared & supported
    missing = eligible - declared - supported
    tp, fp, fn = len(declared & gold_null), len(declared - gold_null), len(gold_null - declared)
    correct_null = (declared & gold_null) - supported
    correct_linked = (supported - gold_null) - declared
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    f1 = None
    if precision is not None and recall is not None:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "eligible_phrase_count": len(eligible), "gold_null_phrase_count": len(gold_null),
        "predicted_null_phrase_count": len(declared),
        "null_true_positive_count": tp, "null_false_positive_count": fp,
        "null_false_negative_count": fn,
        "null_precision": precision, "null_recall": recall, "null_f1": f1,
        "correct_decision_count": len(correct_null) + len(correct_linked),
        "decision_accuracy": _ratio(len(correct_null) + len(correct_linked), len(eligible)),
        "missing_decision_count": len(missing), "conflicting_decision_count": len(conflicts),
        "covered_phrase_count": len(declared | supported),
        "phrase_coverage": _ratio(len(declared | supported), len(eligible)),
        "supported_phrase_count": len(supported),
        "supported_phrase_coverage": _ratio(len(supported), len(eligible)),
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = (
        "predicted_edge_count", "sure_edge_count", "additional_possible_edge_count",
        "matched_sure_edge_count", "matched_allowable_edge_count", "false_edge_count",
        "missed_sure_edge_count",
    )
    result = {key: sum(row[key] for row in rows) for key in counts}
    precision = _ratio(result["matched_allowable_edge_count"], result["predicted_edge_count"])
    recall = _ratio(result["matched_sure_edge_count"], result["sure_edge_count"])
    result.update(precision=precision, recall=recall, f1=None)
    if precision is not None and recall is not None:
        result["f1"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    denominator = result["predicted_edge_count"] + result["sure_edge_count"]
    result["phrase_alignment_error_rate"] = (
        1 - (result["matched_sure_edge_count"] + result["matched_allowable_edge_count"])
        / denominator if denominator else None
    )
    for side in ("source", "target"):
        null_rows = [row[f"{side}_null"] for row in rows]
        keys = [key for key in null_rows[0] if key.endswith("_count")]
        metrics = {key: sum(row[key] for row in null_rows) for key in keys}
        tp, fp, fn = (metrics[f"null_{name}_count"] for name in (
            "true_positive", "false_positive", "false_negative",
        ))
        np, nr = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
        metrics.update(null_precision=np, null_recall=nr, null_f1=None)
        if np is not None and nr is not None:
            metrics["null_f1"] = 2 * np * nr / (np + nr) if np + nr else 0.0
        eligible = metrics["eligible_phrase_count"]
        metrics["decision_accuracy"] = _ratio(metrics["correct_decision_count"], eligible)
        metrics["phrase_coverage"] = _ratio(metrics["covered_phrase_count"], eligible)
        metrics["supported_phrase_coverage"] = _ratio(metrics["supported_phrase_count"], eligible)
        result[f"{side}_null"] = metrics
        result[f"{side}_phrase_coverage"] = metrics["phrase_coverage"]
    return result


def _score_condition(
    groups_by_pair: dict[str, list[dict[str, Any]]], regions: list[dict[str, Any]],
    *, strict_unambiguous: bool,
) -> dict[str, Any]:
    expanded = {}
    raw_edges = group_count = ambiguous_groups = cartesian_groups = 0
    for pair_id, groups in groups_by_pair.items():
        edges, source_null, target_null, flagged_edges = set(), set(), set(), set()
        for group in groups:
            ambiguous = group.get("ambiguous", False)
            if strict_unambiguous and ambiguous:
                continue
            group_count += 1
            ambiguous_groups += int(ambiguous)
            if group["kind"] == "supported":
                contribution = set(itertools.product(
                    group["source_phrase_indices"], group["target_phrase_indices"],
                ))
                raw_edges += len(contribution)
                edges |= contribution
                if ambiguous:
                    flagged_edges |= contribution
                if len(group["source_phrase_indices"]) > 1 and len(
                    group["target_phrase_indices"]
                ) > 1:
                    cartesian_groups += 1
            elif group["kind"] == "source_only":
                source_null.update(group["source_phrase_indices"])
            else:
                target_null.update(group["target_phrase_indices"])
        expanded[pair_id] = (edges, source_null, target_null, flagged_edges)
    rows, scored_by_pair = [], {}
    all_selected = {side: {} for side in ("source", "target")}
    excluded_by_pair = {}
    for region in regions:
        pair_id = region["pair_id"]
        edges, source_null, target_null, flagged = expanded.get(pair_id, (set(),) * 4)
        selected = {}
        for side in ("source", "target"):
            all_selected[side].setdefault(pair_id, set()).update(region[f"{side}_phrase_indices"])
            selected[side] = set(region[f"{side}_phrase_indices"]) - set(
                region[f"excluded_{side}_phrase_indices"]
            )
        scope = set(itertools.product(selected["source"], selected["target"]))
        original_scope = set(itertools.product(
            region["source_phrase_indices"], region["target_phrase_indices"],
        ))
        excluded_by_pair.setdefault(pair_id, set()).update(original_scope - scope)
        predicted = edges & scope
        scored_by_pair.setdefault(pair_id, set()).update(predicted)
        sure, possible = ({tuple(edge) for edge in region[key]}
                          for key in ("sure_links", "possible_links"))
        row = {
            "region_id": region["region_id"], "pair_id": pair_id,
            "selection_tags": copy.deepcopy(region.get("selection_tags", [])),
            **_edge_metrics(predicted, sure, possible),
            "predicted_edges": [list(x) for x in sorted(predicted)],
            "false_edges": [list(x) for x in sorted(predicted - sure - possible)],
            "missed_sure_edges": [list(x) for x in sorted(sure - predicted)],
            "edges_from_ambiguous_group_count": len(predicted & flagged),
        }
        for side, position, nulls in (("source", 0, source_null), ("target", 1, target_null)):
            row[f"{side}_null"] = _null_metrics(
                selected[side], set(region[f"{side}_only_phrase_indices"]), nulls,
                {edge[position] for edge in predicted},
            )
            row[f"{side}_phrase_coverage"] = row[f"{side}_null"]["phrase_coverage"]
        rows.append(row)
    unscored = {"excluded_edge_count": 0, "cross_region_edge_count": 0,
                "outside_selected_scope_edge_count": 0,
                "source_only_phrase_count": 0, "target_only_phrase_count": 0}
    for pair_id, (edges, source_null, target_null, _) in expanded.items():
        for edge in edges - scored_by_pair.get(pair_id, set()):
            if edge in excluded_by_pair.get(pair_id, set()):
                unscored["excluded_edge_count"] += 1
            elif all(edge[position] in all_selected[side].get(pair_id, set())
                     for side, position in (("source", 0), ("target", 1))):
                unscored["cross_region_edge_count"] += 1
            else:
                unscored["outside_selected_scope_edge_count"] += 1
        for side, nulls in (("source", source_null), ("target", target_null)):
            eligible = set().union(*(set(r[f"{side}_phrase_indices"]) - set(
                r[f"excluded_{side}_phrase_indices"]
            ) for r in regions if r["pair_id"] == pair_id))
            unscored[f"{side}_only_phrase_count"] += len(nulls - eligible)
    unscored["total_edge_count"] = sum(unscored[key] for key in (
        "excluded_edge_count", "cross_region_edge_count", "outside_selected_scope_edge_count",
    ))
    return {
        "corpus": _aggregate(rows), "regions": rows, "unscored_predictions": unscored,
        "prediction_summary": {
            "group_count": group_count, "ambiguous_group_count": ambiguous_groups,
            "many_to_many_cartesian_group_count": cartesian_groups,
            "raw_expanded_edge_count": raw_edges,
            "unique_expanded_edge_count": sum(len(value[0]) for value in expanded.values()),
            "duplicate_expanded_edge_count": raw_edges - sum(
                len(value[0]) for value in expanded.values()
            ),
        },
    }


def _delta(a: Any, b: Any) -> float | None:
    return b - a if a is not None and b is not None else None


def score_phrase_predictions(
    packet: dict[str, Any], judgments: dict[str, Any], predictions: dict[str, Any],
    *, packet_sha256: str | None = None,
) -> dict[str, Any]:
    """Score saved groups against frozen scopes without modifying any input object.

    ``packet_sha256`` is the digest of the exact original file bytes; a decoded
    dictionary cannot establish that identity. The file wrapper supplies it.
    Prediction envelopes use ``conditions: {name: {pair_id: [groups]}}``. Supported
    groups expand to a Cartesian product, so broad groups can incur false edges.
    """
    digest = _digest(packet_sha256, "packet_sha256")
    pairs = _validate_packet(packet)
    regions = _validate_judgments(judgments, pairs, digest)
    conditions = _normalize_predictions(predictions, pairs, digest)
    scores = {}
    for name, groups in conditions.items():
        scores[name] = _score_condition(groups, regions, strict_unambiguous=False)
        scores[name]["strict_unambiguous"] = _score_condition(
            groups, regions, strict_unambiguous=True,
        )
        scores[name]["prediction_groups"] = copy.deepcopy(groups)
    comparisons = []
    for name_a, name_b in itertools.combinations(conditions, 2):
        a, b = scores[name_a], scores[name_b]
        deltas = []
        for row_a, row_b in zip(a["regions"], b["regions"]):
            deltas.append({
                "region_id": row_a["region_id"], "pair_id": row_a["pair_id"],
                **{key + "_delta": _delta(row_a[key], row_b[key]) for key in (
                    "precision", "recall", "f1", "false_edge_count",
                    "source_phrase_coverage", "target_phrase_coverage",
                )},
                **{side + "_null_decision_accuracy_delta": _delta(
                    row_a[f"{side}_null"]["decision_accuracy"],
                    row_b[f"{side}_null"]["decision_accuracy"],
                ) for side in ("source", "target")},
            })
        comparisons.append({
            "condition_a": name_a, "condition_b": name_b, "delta_direction": "b minus a",
            "regions": deltas,
            "corpus_deltas": {key + "_delta": _delta(a["corpus"][key], b["corpus"][key])
                              for key in ("precision", "recall", "f1", "false_edge_count",
                                          "source_phrase_coverage", "target_phrase_coverage")},
        })
    return {
        "schema_version": 1, "kind": "phrase_policy_evaluation", "status": "complete",
        "input_packet_sha256": digest,
        "case_hashes": copy.deepcopy(judgments["case_hashes"]),
        "judgment_annotation_provenance": copy.deepcopy(judgments.get("annotation_provenance")),
        "judgment_limitations": copy.deepcopy(judgments.get("limitations", [])),
        "prediction_provenance": copy.deepcopy({
            key: value for key, value in predictions.items() if key not in {"conditions", "predictions"}
        }),
        "scoring_contract": {
            "indexing": "zero-based pair-global frozen orthographic phrase indices",
            "possible_links": "additional uncertain edges; allowable = sure union possible",
            "precision": "matched allowable edges / predicted edges in the same closed-world region",
            "recall": "matched sure edges / sure edges in the same closed-world region",
            "empty_denominators": "undefined ratios and their F1 are null, not perfect scores",
            "group_expansion": "supported many-to-many groups expand to every Cartesian phrase pair",
            "nulls": "Only explicit source_only/target_only predictions declare null correspondence",
            "null_decision_accuracy": (
                "Correct explicit null or supported decision / eligible phrases; missing and "
                "contradictory null-plus-supported decisions are incorrect"
            ),
            "primary_ambiguity": "all proposed groups retained with their ambiguity flags",
            "strict_unambiguous": "additional variant discards flagged groups; not accepted truth",
            "scope": "outside, cross-region, and excluded edges are unscored and counted separately",
            "coverage": "source/target phrase footprint only; no timing or subtitle-quality claim",
        },
        "conditions": scores, "paired_region_comparisons": comparisons,
        "limitations": [
            "The judgments are independent AI text-only, not human or audio verified; same-family bias is possible.",
            "Phrase correspondence does not certify translation correctness or terminology quality.",
            "Cartesian expansion penalizes broad regions; not every pair in a legitimate broad region has equal word-level meaning.",
            "Only selected closed-world regions support negative edge judgments. Excluded and outside edges cannot be treated as errors.",
            "Primary ambiguous proposals remain proposals. The strict variant is a sensitivity view, not a replacement ground truth.",
            "Paired region deltas are descriptive; regions share scenes and are not independent statistical samples.",
            "Phrase coverage is separate from forced-alignment coverage, timing correctness, and subtitle reconstruction quality.",
        ],
    }


def _markdown(report: dict[str, Any]) -> str:
    def number(value: float | None) -> str:
        return "undefined" if value is None else f"{value:.4f}"
    lines = [
        "# Phrase policy evaluation", "",
        ("Frozen evaluation of saved phrase groups against independent AI text-only judgments. "
         "No human or audio verification; same-family reviewer bias is possible."), "",
        "| Condition | Precision | Recall | F1 | False edges | Source coverage | Target coverage |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, condition in report["conditions"].items():
        c = condition["corpus"]
        lines.append(f"| {name} | {number(c['precision'])} | {number(c['recall'])} | "
                     f"{number(c['f1'])} | {c['false_edge_count']} | "
                     f"{number(c['source_phrase_coverage'])} | "
                     f"{number(c['target_phrase_coverage'])} |")
    lines += ["", ("Supported groups expand to Cartesian phrase pairs. Unscored edges, explicit "
                   "null decisions, ambiguity flags, strict unambiguous variants, exact input identities, "
                   "and paired region deltas are retained in report.json."), ""]
    lines += ["- " + limitation for limitation in report["limitations"]]
    return "\n".join(lines) + "\n"


def evaluate_phrase_policies(
    input_packet_path: str | Path, judgment_report_path: str | Path,
    predictions_report_path: str | Path, output_root: str | Path,
) -> Path:
    """Create a unique read-only evaluation folder; never replace earlier artifacts."""
    paths = [Path(path).resolve(strict=True) for path in (
        input_packet_path, judgment_report_path, predictions_report_path,
    )]
    identities = [file_identity(path) for path in paths]
    packet, judgments, predictions = [read_json(path) for path in paths]
    verified_artifacts = []
    artifact_identities = predictions.get("artifact_identities", [])
    if not isinstance(artifact_identities, list):
        raise TypeError("artifact_identities must be a list")
    for expected in artifact_identities:
        if not isinstance(expected, dict) or not isinstance(expected.get("path"), str):
            raise TypeError("Each saved prediction artifact needs an exact path and SHA-256")
        artifact_path = Path(expected["path"])
        if not artifact_path.is_absolute():
            raise ValueError("Saved prediction artifact identity paths must be absolute")
        _digest(expected.get("sha256"), "Prediction artifact SHA-256")
        actual = file_identity(artifact_path)
        if actual["path"] != expected["path"] or actual["sha256"] != expected["sha256"]:
            raise ValueError("Saved prediction artifact path or SHA-256 mismatch")
        if "size_bytes" in expected and actual["size_bytes"] != expected["size_bytes"]:
            raise ValueError("Saved prediction artifact size mismatch")
        verified_artifacts.append(actual)
    # A frozen adjacent judgment manifest binds the annotation file, when present.
    judgment_manifest_identity = None
    judgment_manifest_path = paths[1].parent / "manifest.json"
    if judgment_manifest_path.is_file():
        judgment_manifest = read_json(judgment_manifest_path)
        if judgment_manifest.get("kind") == "frozen_independent_ai_phrase_judgment_manifest":
            if judgment_manifest.get("status") != "frozen" or judgment_manifest.get(
                "files", {}
            ).get(paths[1].name) != identities[1]["sha256"]:
                raise ValueError("Frozen judgment manifest hash mismatch")
            judgment_manifest_identity = file_identity(judgment_manifest_path)
    report = score_phrase_predictions(
        packet, judgments, predictions, packet_sha256=identities[0]["sha256"],
    )
    for path, identity in zip(paths, identities):
        if file_identity(path) != identity:
            raise ValueError("Evaluation input changed during scoring")
    for identity in verified_artifacts:
        if file_identity(identity["path"]) != identity:
            raise ValueError("Saved prediction artifact changed during scoring")
    if judgment_manifest_identity is not None and file_identity(
        judgment_manifest_identity["path"]
    ) != judgment_manifest_identity:
        raise ValueError("Frozen judgment manifest changed during scoring")
    report["input_artifacts"] = dict(zip(("packet", "judgments", "predictions"), identities))
    report["verified_prediction_artifacts"] = verified_artifacts
    report["verified_judgment_manifest"] = judgment_manifest_identity
    report["created_at"] = utc_now()
    report["status"] = "frozen"
    output = Path(output_root).resolve() / (
        "phrase-evaluation-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        + "-" + uuid4().hex[:12]
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "report.json", report)
    write_text(output / "report.md", _markdown(report))
    manifest = {
        "schema_version": 1, "kind": "frozen_phrase_policy_evaluation_manifest",
        "status": "frozen", "created_at": report["created_at"],
        "inputs": report["input_artifacts"],
        "files": {name: file_identity(output / name)["sha256"]
                  for name in ("report.json", "report.md")},
    }
    write_json(output / "manifest.json", manifest)
    for path in output.iterdir():
        path.chmod(0o444)
    output.chmod(0o555)
    return output
