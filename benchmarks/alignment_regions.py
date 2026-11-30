"""Fixed, reference-free smaller-region proposals from saved alignment evidence.

Proposals are correspondence hypotheses for a later local-context experiment.
They are neither verified phrase boundaries nor selected subtitle timing anchors.
No model, reference, label, terminology or file is read by this module.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict

from .multilingual_alignment import VERSION as ALIGNMENT_VERSION, _components, _validate_side

VERSION = "alignment-component-regions-v1"
MAX_WORDS = 12
MAX_REGIONS = 3
METHODS = ("mutual_argmax", "itermax")


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _crosses(links: list[tuple[int, int]]) -> bool:
    return any(a < c and b > d for a, b in links for c, d in links)


def _lexical(words: list[dict], indices: list[int]) -> int:
    return sum(any(char.isalnum() for char in words[index]["text"]) for index in indices)


def _bounds(component: dict) -> tuple[int, int, int, int]:
    left, right = component["source_word_indices"], component["target_word_indices"]
    return min(left), max(left) + 1, min(right), max(right) + 1


def _repeated(side: dict, indices: list[int]) -> list[dict]:
    surfaces = defaultdict(list)
    for word in side["words"]:
        surfaces[word["text"].casefold()].append(word["index"])
    selected = set(indices)
    return [{"casefolded_surface": text, "global_word_indices": positions,
             "selected_occurrences": [position for position in positions if position in selected]}
            for text, positions in sorted(surfaces.items())
            if len(positions) > 1 and selected.intersection(positions)]


def propose_regions(pair: dict) -> dict:
    """Propose at most three exact smaller windows from one frozen pair wrapper."""
    evidence = pair.get("evidence", {})
    if evidence.get("algorithm_version") != ALIGNMENT_VERSION:
        raise ValueError("Expected the frozen multilingual alignment evidence version")
    source = evidence.get("tokenization", {}).get("source", {})
    target = evidence.get("tokenization", {}).get("target", {})
    _validate_side(source)
    _validate_side(target)
    if pair.get("source_text") != source["text"] or pair.get("target_text") != target["text"]:
        raise ValueError("Pair wrapper text differs from exact original alignment text")
    if not isinstance(pair.get("pair_id"), str) or not pair["pair_id"]:
        raise ValueError("An explicit pair identity is required")
    identity = evidence.get("input_identity", {})
    if (identity.get("source_utf8_sha256") != source["utf8_sha256"]
            or identity.get("target_utf8_sha256") != target["utf8_sha256"]):
        raise ValueError("Frozen alignment input identities differ")
    if set(evidence.get("methods", {})) != set(METHODS):
        raise ValueError("Both frozen alignment methods are required")
    rejected, candidates = [], {}
    word_pairs = {}
    for method in METHODS:
        document = evidence["methods"][method]
        links = document["word_links"]
        if document.get("components") != _components(links, source, target):
            raise ValueError("Saved connected components differ from their exact word-link evidence")
        word_pairs[method] = sorted({(link["source_word_index"], link["target_word_index"]) for link in links})
        eligible = []
        for index, component in enumerate(document["components"]):
            bounds = _bounds(component)
            left, right = component["source_word_indices"], component["target_word_indices"]
            local = [(a, b) for a, b in word_pairs[method] if a in left and b in right]
            reason = None
            if not (component["contiguous_source_words"] and component["contiguous_target_words"]):
                reason = "noncontiguous_component_preserved_without_forced_window"
            elif _crosses(local):
                reason = "internally_crossing_component_retained_as_uncertain"
            elif len(left) > MAX_WORDS or len(right) > MAX_WORDS:
                reason = "complete_component_exceeds_fixed_local_word_budget"
            if reason:
                rejected.append({"method": method, "component_indices": [index], "word_bounds": list(bounds), "reason": reason})
            else:
                eligible.append((bounds, index))
        eligible.sort()
        windows = []
        for bounds, component_index in eligible:
            if windows:
                previous, indices = windows[-1]
                if (bounds[0] == previous[1] and bounds[2] == previous[3]
                        and bounds[1] - previous[0] <= min(MAX_WORDS, len(source["words"]) - 1)
                        and bounds[3] - previous[2] <= min(MAX_WORDS, len(target["words"]) - 1)):
                    windows[-1] = ((previous[0], bounds[1], previous[2], bounds[3]), indices + [component_index])
                    continue
            windows.append((bounds, [component_index]))
        for bounds, indices in windows:
            left = list(range(bounds[0], bounds[1]))
            right = list(range(bounds[2], bounds[3]))
            reason = None
            if _lexical(source["words"], left) < 2 or _lexical(target["words"], right) < 2:
                reason = "fewer_than_two_lexical_words_on_either_side"
            elif len(left) == len(source["words"]) or len(right) == len(target["words"]):
                reason = "window_is_not_strictly_smaller_on_both_sides"
            if reason:
                rejected.append({"method": method, "component_indices": indices, "word_bounds": list(bounds), "reason": reason})
                continue
            candidate = candidates.setdefault(bounds, {"supporting_methods": [], "component_indices_by_method": {}})
            candidate["supporting_methods"].append(method)
            candidate["component_indices_by_method"][method] = indices
    ordered = sorted(candidates)
    positions = sorted({0, len(ordered) // 2, len(ordered) - 1}) if ordered else []
    chosen = {ordered[index] for index in positions}
    proposals = []
    for bounds in ordered:
        if bounds not in chosen:
            rejected.append({"word_bounds": list(bounds), "supporting_methods": candidates[bounds]["supporting_methods"],
                             "reason": "fixed_first_middle_last_cap"})
            continue
        left, right = list(range(bounds[0], bounds[1])), list(range(bounds[2], bounds[3]))
        source_span = [source["words"][left[0]]["char_span"][0], source["words"][left[-1]]["char_span"][1]]
        target_span = [target["words"][right[0]]["char_span"][0], target["words"][right[-1]]["char_span"][1]]
        source_text, target_text = source["text"][slice(*source_span)], target["text"][slice(*target_span)]
        within, outward, unmatched, crossing = {}, {}, {}, {}
        for method in METHODS:
            pairs = word_pairs[method]
            within[method] = [[a, b] for a, b in pairs if a in left and b in right]
            outward[method] = [[a, b] for a, b in pairs if (a in left) != (b in right)]
            unmatched[method] = {
                "source_global_word_indices": [a for a in left if not any(x == a for x, _ in within[method])],
                "target_global_word_indices": [b for b in right if not any(y == b for _, y in within[method])],
            }
            crossing[method] = _crosses([tuple(link) for link in within[method]])
        repetitions = {"source": _repeated(source, left), "target": _repeated(target, right)}
        flags = ["correspondence_hypothesis_not_verified_phrase_boundary"]
        if any(outward.values()):
            flags.append("other_method_links_cross_region_boundary_preserved")
        if any(repetitions.values()):
            flags.append("repeated_surface_occurrences_remain_ambiguous")
        if any(crossing.values()):
            flags.append("other_method_has_internal_crossing_correspondence")
        if any(any(value.values()) for value in unmatched.values()):
            flags.append("other_method_has_unmatched_words_inside_region")
        region_identity = {"pair_id": pair["pair_id"], "source_char_span": source_span, "target_char_span": target_span,
                           "source_utf8_sha256": source["utf8_sha256"], "target_utf8_sha256": target["utf8_sha256"]}
        proposals.append({
            "region_id": "region-" + _digest(region_identity)[:20],
            "source_char_span": source_span, "target_char_span": target_span,
            "source_word_indices": left, "target_word_indices": right,
            "source_text": source_text, "target_text": target_text,
            "source_utf8_sha256": hashlib.sha256(source_text.encode()).hexdigest(),
            "target_utf8_sha256": hashlib.sha256(target_text.encode()).hexdigest(),
            **candidates[bounds], "whole_group_links": within,
            "cross_region_links": outward, "unmatched_inside_by_method": unmatched,
            "internal_crossings_by_method": crossing, "repeated_surfaces": repetitions,
            "uncertainty": flags,
        })
    for proposal in proposals:
        overlaps = []
        for other in proposals:
            if other is proposal:
                continue
            if (set(proposal["source_word_indices"]).intersection(other["source_word_indices"])
                    or set(proposal["target_word_indices"]).intersection(other["target_word_indices"])):
                overlaps.append(other["region_id"])
        proposal["overlapping_proposed_region_ids"] = overlaps
        if overlaps:
            proposal["uncertainty"].append("overlapping_windows_are_separate_context_experiments")
    proposed_source = {index for proposal in proposals for index in proposal["source_word_indices"]}
    proposed_target = {index for proposal in proposals for index in proposal["target_word_indices"]}
    return {
        "schema_version": 1, "kind": "alignment_region_proposals", "version": VERSION,
        "pair_identity": {"pair_id": pair["pair_id"], **identity, "frozen_evidence_sha256": _digest(evidence)},
        "rules": {"maximum_regions": MAX_REGIONS, "maximum_whitespace_words_per_side": MAX_WORDS,
                  "minimum_lexical_words_per_side": 2, "selection": "first_middle_last_after_source_target_bounds_sort",
                  "components": "complete_contiguous_non_crossing_components_only",
                  "combination": "adjacent_on_both_axes_in_increasing_order_within_fixed_budget",
                  "strictly_smaller_than_each_complete_group": True},
        "proposals": proposals, "rejected": rejected,
        "unproposed_source_global_word_indices": [index for index in range(len(source["words"])) if index not in proposed_source],
        "unproposed_target_global_word_indices": [index for index in range(len(target["words"])) if index not in proposed_target],
        "model_execution_performed": False, "reference_or_label_inputs": False,
        "limitations": ["Selection uses existing alignment hypotheses and is not independent alignment accuracy evidence.",
                        "Different methods support correlated proposals; method agreement does not select a correct alignment.",
                        "Unproposed text, outward links, repetitions and gaps remain present in the complete owned group."],
    }
