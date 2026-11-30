"""Bounded correspondence proposals from saved, reference-free mBERT evidence.

The dynamic program owns every existing phrase exactly once. Its scores rank
correspondence hypotheses, never transcript correctness or acoustic confidence.
It reads no files and assigns no timestamps. Mutual and IterMax anchors share
embeddings and are explicitly correlated rather than independent votes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import defaultdict

VERSION = "hierarchical-phrase-correspondence-v1"

# Frozen before independent Phase 4.2 correspondence judgments are inspected.
# These are conservative engineering bounds, not fitted accuracy thresholds.
CONFIGURATION = {
    "maximum_phrases_per_side": 128,
    "maximum_words_per_side": 512,
    "maximum_span_phrases_per_side": 3,
    "retained_paths": 3,
    "minimum_cosine": 0.25,
    "weak_below_cosine": 0.45,
    "weak_weight_multiplier": 0.35,
    "distant_normalized_word_distance": 0.35,
    "distant_minimum_scaled_word_distance": 4.0,
    "distant_weight_multiplier": 0.25,
    "itermax_only_weight_multiplier": 0.25,
    "minimum_primary_cosine": 0.45,
    "coverage_score_weight": 2.0,
    "anchor_score_weight": 0.8,
    "anchor_mass_cap": 3.0,
    "phrase_score_weight": 0.35,
    "extra_phrase_penalty": 0.75,
    "unequal_span_penalty": 0.4,
    "outgoing_primary_penalty": 1.0,
    "source_gap_score": -1.0,
    "target_gap_score": -1.0,
    "ambiguous_path_margin": 0.75,
    "score_rounding_decimal_places": 12,
    "gap_order": "source_before_target_for_adjacent_unresolved_gaps",
    "match_requirement": "local_nonweak_mutual_anchor_and_anchor_in_every_owned_phrase",
}


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


CONFIGURATION_SHA256 = _digest(CONFIGURATION)


def _integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _span(value: object, length: int) -> bool:
    return (isinstance(value, list) and len(value) == 2
            and all(_integer(n) for n in value) and 0 <= value[0] < value[1] <= length)


def _lexical(text: str) -> bool:
    return any(character.isalnum() for character in text)


def _validate(unit: dict, pair: dict) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    if not isinstance(unit, dict) or not isinstance(pair, dict):
        raise ValueError("Exact unit and saved pair documents are required")  # noqa: TRY004
    if (not unit.get("unit_id") or unit.get("unit_id") != pair.get("unit_id")
            or not pair.get("pair_id")):
        raise ValueError("Explicit pair and unit identities must match")
    evidence = pair.get("evidence") or {}
    identity = evidence.get("input_identity") or {}
    owned = unit.get("owned_source_char_span")
    source, target = unit.get("source_text"), unit.get("target_text")
    if not isinstance(source, str) or not isinstance(target, str) or not source or not target:
        raise ValueError("Both exact nonempty original texts are required")
    if (not _span(owned, max(owned[1], 1) if isinstance(owned, list) and len(owned) == 2
                  and all(_integer(n) for n in owned) else 0)
            or owned[1] - owned[0] != len(source)):
        raise ValueError("Owned canonical source span must preserve exact source length")
    result = []
    for side, text in (("source", source), ("target", target)):
        document = (evidence.get("tokenization") or {}).get(side) or {}
        digest = hashlib.sha256(text.encode()).hexdigest()
        if (pair.get(side + "_text") != text or document.get("text") != text
                or document.get("utf8_sha256") != digest
                or identity.get(side + "_utf8_sha256") != digest):
            raise ValueError("Exact source/target text identity does not match saved evidence")
        words, phrases = document.get("words"), unit.get(side + "_phrases")
        if not isinstance(words, list) or not isinstance(phrases, list) or not phrases:
            raise ValueError("Saved words and existing phrase partitions are required")
        if (len(phrases) > CONFIGURATION["maximum_phrases_per_side"]
                or len(words) > CONFIGURATION["maximum_words_per_side"]):
            raise ValueError("Input exceeds the fixed bounded phrase/word budget")
        cursor, phrase_ids = 0, set()
        for phrase in phrases:
            span = phrase.get("char_span")
            phrase_id = phrase.get("phrase_id")
            if (not _span(span, len(text)) or span[0] != cursor
                    or phrase.get("text") != text[slice(*span)]
                    or not isinstance(phrase_id, str) or not phrase_id or phrase_id in phrase_ids):
                raise ValueError("Existing phrases must partition all exact text once in order")
            if side == "source" and phrase.get("canonical_char_span") != [owned[0] + n for n in span]:
                raise ValueError("Source phrase canonical offsets differ from owned source offsets")
            phrase_ids.add(phrase_id)
            cursor = span[1]
        if cursor != len(text):
            raise ValueError("Phrase partition leaves original text uncovered")
        cursor = 0
        for index, word in enumerate(words):
            span = word.get("char_span")
            if (not _integer(word.get("index")) or word.get("index") != index or not _span(span, len(text))
                    or span[0] < cursor or text[cursor:span[0]].strip()
                    or word.get("text") != text[slice(*span)]
                    or not any(p["char_span"][0] <= span[0] and span[1] <= p["char_span"][1]
                               for p in phrases)):
                raise ValueError("Saved words must preserve exact text and belong to one existing phrase")
            cursor = span[1]
        if text[cursor:].strip():
            raise ValueError("Saved words leave original text uncovered")
        result.extend((copy.deepcopy(words), copy.deepcopy(phrases)))
    return result[0], result[1], result[2], result[3]


def _word_phrases(words: list[dict], phrases: list[dict]) -> list[int]:
    return [next(index for index, phrase in enumerate(phrases)
                 if phrase["char_span"][0] <= word["char_span"][0]
                 and word["char_span"][1] <= phrase["char_span"][1]) for word in words]


def _links(pair: dict, source: list[dict], target: list[dict], source_phrases: list[int],
           target_phrases: list[int]) -> list[dict]:
    evidence = pair["evidence"]
    by_method = {}
    for method in ("mutual_argmax", "itermax"):
        links = (evidence.get("methods", {}).get(method) or {}).get("word_links")
        if not isinstance(links, list):
            raise ValueError("Both original correlated word-alignment methods are required")  # noqa: TRY004
        mapping = {}
        for link in links:
            a, b = link.get("source_word_index"), link.get("target_word_index")
            if (not _integer(a) or not _integer(b) or not 0 <= a < len(source)
                    or not 0 <= b < len(target) or (a, b) in mapping
                    or link.get("source_char_span") != source[a]["char_span"]
                    or link.get("target_char_span") != target[b]["char_span"]):
                raise ValueError("Word links must bind exact existing unique words and offsets")
            records = link.get("subword_evidence")
            if not isinstance(records, list) or not records:
                raise ValueError("Native saved similarity evidence is required for each word link")
            cosines = []
            for record in records:
                cosine = record.get("cosine")
                if (not isinstance(cosine, (float, int)) or isinstance(cosine, bool)
                        or not math.isfinite(cosine) or not -1.000001 <= cosine <= 1.000001):
                    raise ValueError("Native cosine values must be finite within their original range")
                # Preserve native subword values; a max permits one real subword
                # anchor without treating all constituent BPEs as independent votes.
                cosines.append(float(cosine))
                matrix = evidence.get("similarity", {}).get("cosine")
                if matrix is not None:
                    si, ti = record.get("source_subword_index"), record.get("target_subword_index")
                    if (not _integer(si) or not _integer(ti) or not 0 <= si < len(matrix)
                            or not 0 <= ti < len(matrix[si])
                            or not isinstance(matrix[si][ti], (float, int)) or isinstance(matrix[si][ti], bool)
                            or not math.isfinite(matrix[si][ti])
                            or abs(matrix[si][ti] - cosine) > 1e-7):
                        raise ValueError("Native word evidence differs from the saved similarity matrix")
                    if ("subword_indices" in source[a] and si not in source[a]["subword_indices"]
                            or "subword_indices" in target[b] and ti not in target[b]["subword_indices"]):
                        raise ValueError("Native subword indices differ from the original word ownership")
            mapping[(a, b)] = (link, max(cosines))
        by_method[method] = mapping
    output = []
    for a, b in sorted(set(by_method["mutual_argmax"]) | set(by_method["itermax"])):
        methods = [name for name in by_method if (a, b) in by_method[name]]
        primary = "mutual_argmax" in methods
        original, cosine = by_method["mutual_argmax" if primary else "itermax"][(a, b)]
        distance = abs((a + 0.5) / max(1, len(source)) - (b + 0.5) / max(1, len(target)))
        scaled_distance = distance * max(len(source), len(target))
        distant = (distance > CONFIGURATION["distant_normalized_word_distance"]
                   and scaled_distance > CONFIGURATION["distant_minimum_scaled_word_distance"])
        reasons, status, multiplier = [], "retained", 1.0
        if not _lexical(source[a]["text"]) or not _lexical(target[b]["text"]):
            reasons.append("nonlexical_word_link_does_not_anchor_spoken_content")
            status, multiplier = "ignored", 0.0
        elif cosine < CONFIGURATION["minimum_cosine"]:
            reasons.append("cosine_below_fixed_minimum")
            status, multiplier = "ignored", 0.0
        else:
            if cosine < CONFIGURATION["weak_below_cosine"]:
                reasons.append("weak_cosine_downweighted_not_a_primary_anchor")
                multiplier *= CONFIGURATION["weak_weight_multiplier"]
            if distant:
                reasons.append("distant_word_positions_downweighted_not_a_primary_anchor")
                multiplier *= CONFIGURATION["distant_weight_multiplier"]
            if not primary:
                reasons.append("itermax_only_correlated_supplementary_evidence")
                multiplier *= CONFIGURATION["itermax_only_weight_multiplier"]
            if reasons:
                status = "downweighted"
        is_anchor = (multiplier > 0 and cosine >= CONFIGURATION["minimum_primary_cosine"]
                     and not distant)
        output.append({
            "source_word_index": a, "target_word_index": b,
            "source_phrase_index": source_phrases[a], "target_phrase_index": target_phrases[b],
            "source_char_span": source[a]["char_span"], "target_char_span": target[b]["char_span"],
            "source_text": source[a]["text"], "target_text": target[b]["text"],
            "methods": methods, "correlated_methods": True, "native_max_subword_cosine": cosine,
            "normalized_position_distance": distance, "weight_multiplier": multiplier,
            "scaled_position_distance_words": scaled_distance,
            "weight": round(cosine * multiplier, 12), "status": status, "reasons": reasons,
            "qualifying_primary_anchor": primary and is_anchor,
            "qualifying_phrase_anchor": is_anchor,
            "original_subword_evidence": copy.deepcopy(original["subword_evidence"]),
        })
    return output


def _region(a: int, b: int, c: int, d: int, source: list[dict], target: list[dict],
            sp: list[dict], tp: list[dict], links: list[dict], word_sp: list[int],
            word_tp: list[int]) -> dict | None:
    internal = [link for link in links if a <= link["source_phrase_index"] < b
                and c <= link["target_phrase_index"] < d and link["weight"] > 0]
    anchors = [link for link in internal if link["qualifying_phrase_anchor"]]
    if not any(link["qualifying_primary_anchor"] for link in anchors):
        return None
    # An entirely unsupported phrase is an explicit gap, never a passenger in a
    # neighboring matched span. Unlinked words within anchored phrases survive.
    if (set(range(a, b)) - {link["source_phrase_index"] for link in anchors}
            or set(range(c, d)) - {link["target_phrase_index"] for link in anchors}):
        return None
    source_indices = [i for i, phrase in enumerate(word_sp) if a <= phrase < b and _lexical(source[i]["text"])]
    target_indices = [i for i, phrase in enumerate(word_tp) if c <= phrase < d and _lexical(target[i]["text"])]
    linked_source = {link["source_word_index"] for link in internal}
    linked_target = {link["target_word_index"] for link in internal}
    source_coverage = len(linked_source.intersection(source_indices)) / max(1, len(source_indices))
    target_coverage = len(linked_target.intersection(target_indices)) / max(1, len(target_indices))
    outgoing = [link for link in links if link["qualifying_primary_anchor"]
                and ((a <= link["source_phrase_index"] < b) != (c <= link["target_phrase_index"] < d))]
    internal_mass = sum(link["weight"] for link in internal)
    outgoing_mass = sum(link["weight"] for link in outgoing)
    nsource, ntarget = b - a, d - c
    score = (CONFIGURATION["coverage_score_weight"] * (source_coverage + target_coverage)
             + CONFIGURATION["anchor_score_weight"] * min(CONFIGURATION["anchor_mass_cap"], internal_mass)
             + CONFIGURATION["phrase_score_weight"] * (nsource + ntarget)
             - CONFIGURATION["extra_phrase_penalty"] * (nsource + ntarget - 2)
             - CONFIGURATION["unequal_span_penalty"] * abs(nsource - ntarget)
             - CONFIGURATION["outgoing_primary_penalty"] * outgoing_mass / max(1e-12, internal_mass + outgoing_mass))
    local_links = [(link["source_word_index"], link["target_word_index"]) for link in internal]
    crossing = any(x < u and y > v for x, y in local_links for u, v in local_links)
    return {
        "kind": "supported_correspondence", "source_phrase_range": [a, b], "target_phrase_range": [c, d],
        "score": round(score, CONFIGURATION["score_rounding_decimal_places"]),
        "source_lexical_link_coverage": source_coverage, "target_lexical_link_coverage": target_coverage,
        "source_word_indices": source_indices, "target_word_indices": target_indices,
        "unlinked_inside_source_word_indices": sorted(set(source_indices) - linked_source),
        "unlinked_inside_target_word_indices": sorted(set(target_indices) - linked_target),
        "anchor_links": copy.deepcopy(internal), "outward_primary_links": copy.deepcopy(outgoing),
        "internal_local_reordering": crossing,
        "unsupported_target_phrase_indices": [], "potentially_omitted_source_phrase_indices": [],
        "uncertainty": ["correspondence_not_semantic_correctness_or_acoustic_accuracy",
                        *(["unlinked_lexical_content_inside_supported_phrase"]
                          if set(source_indices) - linked_source or set(target_indices) - linked_target else []),
                        *(["local_word_order_crossing_enclosed_without_word_timestamps"] if crossing else []),
                        *(["qualifying_primary_links_extend_outside_region"] if outgoing else [])],
    }


def _gap(a: int, b: int, c: int, d: int, kind: str) -> dict:
    return {"kind": kind, "source_phrase_range": [a, b], "target_phrase_range": [c, d],
            "score": CONFIGURATION["source_gap_score" if kind == "source_only" else "target_gap_score"],
            "anchor_links": [], "outward_primary_links": [],
            "unsupported_target_phrase_indices": list(range(c, d)),
            "potentially_omitted_source_phrase_indices": list(range(a, b)),
            "uncertainty": ["unresolved_correspondence_not_proof_of_recognition_or_translation_error"]}


def _path_key(path: tuple[float, tuple]) -> tuple:
    return (-path[0], path[1])


def propose_hierarchical(core_unit: dict, whole_pair: dict) -> dict:
    """Return bounded top-three monotonic phrase paths without timing or references.

    ``core_unit`` supplies the unchanged Phase 4.0 source/target phrase partition.
    ``whole_pair`` is one exact pair wrapper from the saved mBERT pilot report.
    Regions own half-open phrase ranges and preserve both local character spans
    and canonical English offsets. Alternative paths are not automatic winners.
    """
    if _digest(CONFIGURATION) != CONFIGURATION_SHA256:
        raise ValueError("Frozen correspondence configuration was modified")
    source, sp, target, tp = _validate(core_unit, whole_pair)
    word_sp, word_tp = _word_phrases(source, sp), _word_phrases(target, tp)
    links = _links(whole_pair, source, target, word_sp, word_tp)
    nsource, ntarget = len(sp), len(tp)
    # Store region definitions once; paths contain immutable sortable keys.
    definitions = {}
    cells = defaultdict(list)
    cells[(0, 0, "start")] = [(0.0, ())]
    candidate_count = 0
    for a in range(nsource + 1):
        for c in range(ntarget + 1):
            options = []
            if a < nsource:
                options.append(_gap(a, a + 1, c, c, "source_only"))
            if c < ntarget:
                options.append(_gap(a, a, c, c + 1, "target_only"))
            for b in range(a + 1, min(nsource, a + CONFIGURATION["maximum_span_phrases_per_side"]) + 1):
                for d in range(c + 1, min(ntarget, c + CONFIGURATION["maximum_span_phrases_per_side"]) + 1):
                    proposal = _region(a, b, c, d, source, target, sp, tp, links, word_sp, word_tp)
                    if proposal is not None:
                        options.append(proposal)
                        candidate_count += 1
            for proposal in options:
                kind = proposal["kind"]
                b, d = proposal["source_phrase_range"][1], proposal["target_phrase_range"][1]
                key = (a, b, c, d, kind)
                definitions[key] = proposal
                destination = cells[(b, d, kind)]
                for previous_kind in ("start", "source_only", "target_only", "supported_correspondence"):
                    if kind == "source_only" and previous_kind == "target_only":
                        continue
                    for score, path in cells.get((a, c, previous_kind), []):
                        destination.append((round(score + proposal["score"], 12), path + (key,)))
                destination[:] = sorted(set(destination), key=_path_key)[:CONFIGURATION["retained_paths"]]
    finals = sorted({path for kind in ("source_only", "target_only", "supported_correspondence")
                     for path in cells.get((nsource, ntarget, kind), [])}, key=_path_key)[:CONFIGURATION["retained_paths"]]
    if not finals:
        raise ValueError("No complete ownership path exists")
    owned_start = core_unit["owned_source_char_span"][0]

    def materialize(key: tuple, index: int) -> dict:
        proposal = copy.deepcopy(definitions[key])
        a, b = proposal["source_phrase_range"]
        c, d = proposal["target_phrase_range"]
        source_span = [sp[a]["char_span"][0], sp[b - 1]["char_span"][1]] if b > a else None
        target_span = [tp[c]["char_span"][0], tp[d - 1]["char_span"][1]] if d > c else None
        proposal.update({
            "region_id": f"{core_unit['unit_id']}:h{index + 1:06d}",
            "source_phrase_ids": [p["phrase_id"] for p in sp[a:b]],
            "target_phrase_ids": [p["phrase_id"] for p in tp[c:d]],
            "source_char_span": source_span, "target_char_span": target_span,
            "source_canonical_char_span": [owned_start + n for n in source_span] if source_span else None,
            "source_text": core_unit["source_text"][slice(*source_span)] if source_span else "",
            "target_text": core_unit["target_text"][slice(*target_span)] if target_span else "",
            "timing": None, "timing_policy_applied": False,
        })
        return proposal

    paths = []
    for rank, (score, keys) in enumerate(finals):
        paths.append({"rank": rank + 1, "score": score,
                      "score_delta_from_first": round(finals[0][0] - score, 12),
                      "path_identity": _digest(keys),
                      "regions": [materialize(key, index) for index, key in enumerate(keys)]})
    first_keys = set(finals[0][1])
    regions = paths[0]["regions"]
    margin = round(finals[0][0] - finals[1][0], 12) if len(finals) > 1 else None
    for key, region in zip(finals[0][1], regions):
        differing = [path[0] for path in finals[1:] if key not in set(path[1])]
        local_margin = round(finals[0][0] - max(differing), 12) if differing else None
        region["retained_alternative_score_margin"] = local_margin
        region["ambiguous_in_retained_paths"] = local_margin is not None and local_margin < CONFIGURATION["ambiguous_path_margin"]
    return {
        "schema_version": 1, "kind": "hierarchical_phrase_correspondence", "version": VERSION,
        "configuration": copy.deepcopy(CONFIGURATION), "configuration_sha256": CONFIGURATION_SHA256,
        "input_identity": {"unit_id": core_unit["unit_id"], "pair_id": whole_pair["pair_id"],
                           "source_utf8_sha256": hashlib.sha256(core_unit["source_text"].encode()).hexdigest(),
                           "target_utf8_sha256": hashlib.sha256(core_unit["target_text"].encode()).hexdigest(),
                           "owned_source_char_span": copy.deepcopy(core_unit["owned_source_char_span"]),
                           "existing_phrase_partition_sha256": _digest({"source": sp, "target": tp}),
                           "saved_evidence_sha256": _digest(whole_pair["evidence"]),
                           "pair_provenance": {key: copy.deepcopy(whole_pair.get(key)) for key in
                                               ("sample_id", "job_id", "run_id", "translation", "transcript", "frozen_units")}},
        "regions": regions, "competing_paths": paths[1:], "best_path_score": finals[0][0],
        "retained_path_score_margin": margin,
        "ambiguous_in_retained_paths": margin is not None and margin < CONFIGURATION["ambiguous_path_margin"],
        "alternative_path_changed_region_count": [len(first_keys.symmetric_difference(set(path[1]))) for path in finals[1:]],
        "word_link_evidence": links,
        "ignored_or_downweighted_links": [copy.deepcopy(link) for link in links if link["status"] != "retained"],
        "ownership": {"complete_source_phrase_indices": list(range(nsource)),
                      "complete_target_phrase_indices": list(range(ntarget)),
                      "source_phrase_characters": len(core_unit["source_text"]),
                      "target_phrase_characters": len(core_unit["target_text"]),
                      "disjoint_and_complete": True},
        "performance": {"grid_cells": (nsource + 1) * (ntarget + 1),
                        "supported_transition_candidates": candidate_count,
                        "retained_paths_per_state": CONFIGURATION["retained_paths"]},
        "model_execution_performed": False, "reference_or_judgment_inputs": False,
        "limitations": ["Scores and margins are engineering correspondence evidence, not calibrated probabilities.",
                        "Only three retained paths are exposed; the margin does not bound all semantic uncertainty.",
                        "Monotonic phrase paths permit crossings inside bounded regions, not unrestricted long-distance reordering.",
                        "A primary anchor can still be wrong; support does not verify translation quality or acoustic synchronization.",
                        "Every wholly unsupported phrase remains a gap; legitimate grammatical differences may therefore remain unresolved.",
                        "Similarity is reused from original subword links and matrices; no contextual embeddings are generated here."],
    }
