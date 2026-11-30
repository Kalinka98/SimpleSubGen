"""Pure, lossless experimental subtitle drafts from saved bilingual links.

The model proposes word correspondence. Original English subtitle cue edges
provide provisional display bounds, never acoustic word timing or correctness.
Unresolved target content remains in the ledger even when a partial SRT omits it.
No file, reference, model, media or production interface is accessed here.
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections import Counter, defaultdict

from .subtitle_formatting import format_target_phrase, restore_display
from .subtitle_reconstruction import _digest

VERSION = "aligned-subtitle-drafts-v1"
METHODS = {"mutual_argmax", "itermax"}


def _lexical(text: str) -> bool:
    return any(character.isalnum() for character in text)


def _key(text: str) -> str:
    return "".join(character.casefold() for character in text if character.isalnum())


def _tokens(tokens: object, text: str) -> list[dict]:
    if not isinstance(tokens, list):
        raise ValueError("Alignment must supply explicit exact source and target token lists")
    cursor = 0
    for index, token in enumerate(tokens):
        span = token.get("char_span") if isinstance(token, dict) else None
        if (not isinstance(span, list) or len(span) != 2
                or any(not isinstance(n, int) or isinstance(n, bool) for n in span)
                or not cursor <= span[0] < span[1] <= len(text)
                or not isinstance(token.get("index"), int) or isinstance(token.get("index"), bool)
                or token.get("index") != index or token.get("text") != text[slice(*span)]
                or text[cursor:span[0]].strip()):
            raise ValueError("Alignment token indices and spans must preserve exact complete text")
        cursor = span[1]
    if text[cursor:].strip():
        raise ValueError("Alignment tokens leave source or target content uncovered")
    return copy.deepcopy(tokens)


def _links(evidence: dict, method: str, source: list[dict], target: list[dict]) -> list[list[int]]:
    methods = evidence.get("alignments")
    if not isinstance(methods, dict) or method not in methods or not isinstance(methods[method], list):
        raise ValueError("Requested alignment method must be explicitly present")
    links = methods[method]
    for pair in links:
        if (not isinstance(pair, list) or len(pair) != 2
                or any(not isinstance(n, int) or isinstance(n, bool) for n in pair)
                or not 0 <= pair[0] < len(source) or not 0 <= pair[1] < len(target)):
            raise ValueError("Word links must name valid exact token indices")
    if len({tuple(pair) for pair in links}) != len(links):
        raise ValueError("Duplicate word links are not accepted")
    return sorted(copy.deepcopy(links))


def _overlaps(left: list[int], right: list[int]) -> bool:
    return left[0] < right[1] and right[0] < left[1]


def _components(phrases: list[dict], supports: list[set[int]]) -> list[list[int]]:
    """Merge shared cue support and local source-order crossings in target order.

    A merged component owns every intervening target phrase, including unmatched
    content. No token is dropped to turn an unsafe component into a timed one.
    """
    barriers = set(range(1, len(phrases)))
    for left in range(len(phrases)):
        if not supports[left]:
            continue
        for right in range(left + 1, len(phrases)):
            if supports[right] and max(supports[left]) >= min(supports[right]):
                barriers.difference_update(range(left + 1, right + 1))
    result, cursor = [], 0
    for end in [*sorted(barriers), len(phrases)]:
        result.append(list(range(cursor, end)))
        cursor = end
    return result


def _repetitions(source: list[dict], target: list[dict], links: list[list[int]]) -> list[dict]:
    source_counts, target_counts = Counter(_key(t["text"]) for t in source), Counter(_key(t["text"]) for t in target)
    by_target, by_source = defaultdict(list), defaultdict(list)
    for left, right in links:
        by_target[right].append(left)
        by_source[left].append(right)
    evidence = []
    for right, token in enumerate(target):
        key = _key(token["text"])
        if not key or target_counts[key] < 2:
            continue
        counterparts = by_target[right]
        repeated_sources = [left for left in counterparts if source_counts[_key(source[left]["text"])] > 1]
        ambiguous = (
            len(repeated_sources) > 1
            or any(sum(_key(target[n]["text"]) == key for n in by_source[left]) > 1 for left in counterparts)
        )
        evidence.append({
            "target_word_index": right, "source_word_indices": counterparts,
            "status": "ambiguous_repeated_word" if ambiguous else "ordered_repetition_evidence_only",
            "uncertainty": "Repeated strings and algorithmic order do not verify semantic correspondence",
        })
    return evidence


def _timing(records: list[dict], all_records: list[dict], reasons: list[str]) -> dict:
    positions = [all_records.index(record) for record in records]
    if not records:
        reasons.append("No linked original source cue provides display bounds")
    elif positions != list(range(min(positions), max(positions) + 1)):
        reasons.append("Linked source cues are noncontiguous; intervening content is unresolved")
    for record in records:
        if (record.get("timing_kind") != "subtitle_cue"
                or not record.get("navigation_eligible")
                or not record.get("valid_temporal_bounds")
                or not (record.get("source_provenance_validation") or {}).get("valid")):
            reasons.append("Source timing is not provenance-consistent original subtitle cue evidence")
        if record.get("clipped_source_record"):
            reasons.append("Clipped source cue retains unsplit display bounds; no within-cue timing is inferred")
    bounds = []
    for record in records:
        timing = record.get("timing") or {}
        start, end = timing.get("start_seconds"), timing.get("end_seconds")
        if not (isinstance(start, (float, int)) and not isinstance(start, bool)
                and isinstance(end, (float, int)) and not isinstance(end, bool)
                and math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            reasons.append("Original source cue bounds are unavailable or invalid")
        else:
            bounds.append([start, end])
    if any(right[0] < left[0] for left, right in zip(bounds, bounds[1:])):
        reasons.append("Original source cue starts are nonmonotonic")
    reasons = list(dict.fromkeys(reasons))
    proposed = {"start_seconds": min((b[0] for b in bounds), default=None),
                "end_seconds": max((b[1] for b in bounds), default=None)}
    available = bool(records) and not reasons
    return {
        "status": "provisional_source_cue" if available else "unresolved",
        "start_seconds": proposed["start_seconds"] if available else None,
        "end_seconds": proposed["end_seconds"] if available else None,
        "proposed_source_cue_bounds": proposed,
        "target_word_timestamps": None, "source_word_timestamps": None,
        "source_record_ids": [record["record_id"] for record in records],
        "source_timing_kind": "subtitle_cue", "acoustic_alignment": False,
        "publication_eligible": False,
        "abstention_reasons": reasons,
        "uncertainty": [
            "Bilingual word links propose correspondence, not translation correctness",
            "Times use whole original English subtitle display cues, not acoustic words or target word times",
            "Partial source word alignment does not establish complete spoken or translated coverage",
            *reasons,
        ],
    }


def _withdraw_conflicts(units: list[dict]) -> None:
    candidates = [cue for unit in units for cue in unit["draft_cues"] if cue["timing"]["status"] == "provisional_source_cue"]
    withdrawn = set()
    for left in range(len(candidates)):
        a = candidates[left]["timing"]
        for right in range(left + 1, len(candidates)):
            b = candidates[right]["timing"]
            if b["start_seconds"] < a["end_seconds"]:
                withdrawn.update((left, right))
    for index in sorted(withdrawn):
        timing = candidates[index]["timing"]
        reason = "Cross-component source bounds overlap or reverse preserved target order; bounds withdrawn without retiming"
        timing.update(status="unresolved", start_seconds=None, end_seconds=None)
        timing["abstention_reasons"].append(reason)
        timing["uncertainty"].append(reason)


def reconstruct_aligned_drafts(
    core: dict, alignment_units: list[dict], *, method: str = "mutual_argmax",
    formatting_configuration: dict | None = None,
) -> dict:
    """Add inspectable timing candidates to an already identity-bound core ledger.

    Alignment words have exact local ``char_span`` offsets and contiguous indices;
    ``alignments[method]`` contains source/target index pairs. The caller verifies
    on-disk identities before supplying these in-memory documents.
    """
    if method not in METHODS:
        raise ValueError("Select mutual_argmax or itermax explicitly")
    if (core.get("kind") != "subtitle_reconstruction" or not core.get("reconstruction_id")
            or core.get("source_language") != "en" or core.get("language") != "bg"):
        raise ValueError("An explicitly bound subtitle reconstruction core is required")
    if (not isinstance(alignment_units, list)
            or [a.get("unit_id") for a in alignment_units] != [u["unit_id"] for u in core["units"]]):
        raise ValueError("Alignment must bind every exact owned unit once in source order")
    units = []
    for original, alignment in zip(core["units"], alignment_units):
        if alignment.get("source_text") != original["source_text"] or alignment.get("target_text") != original["target_text"]:
            raise ValueError("Alignment text differs from original frozen English or saved target bytes")
        source = _tokens(alignment.get("source_tokens"), original["source_text"])
        target = _tokens(alignment.get("target_tokens"), original["target_text"])
        links = _links(alignment, method, source, target)
        offset = original["owned_source_char_span"][0]
        records = original["source_records"]
        source_records = {
            token["index"]: {index for index, record in enumerate(records)
                             if _overlaps([n + offset for n in token["char_span"]], record["canonical_char_span"])}
            for token in source
        }
        by_target, by_source = defaultdict(list), defaultdict(list)
        for left, right in links:
            by_target[right].append(left)
            by_source[left].append(right)
        phrases = original["target_phrases"]
        phrase_tokens = [{t["index"] for t in target if _overlaps(t["char_span"], p["translation_char_span"])} for p in phrases]
        supports = [set().union(*(source_records[left] for right in indices for left in by_target[right])) if indices else set()
                    for indices in phrase_tokens]
        repetition = _repetitions(source, target, links)
        cues, correspondences = [], []
        for number, indices in enumerate(_components(phrases, supports), 1):
            start, end = phrases[indices[0]]["translation_char_span"][0], phrases[indices[-1]]["translation_char_span"][1]
            target_indices = sorted(set().union(*(phrase_tokens[n] for n in indices)))
            selected_links = [pair for pair in links if pair[1] in target_indices]
            selected_source = sorted({pair[0] for pair in selected_links})
            record_indices = sorted(set().union(*(supports[n] for n in indices)))
            selected_records = [records[n] for n in record_indices]
            unlinked_target = [n for n in target_indices if _lexical(target[n]["text"]) and not by_target[n]]
            reasons = []
            if unlinked_target:
                reasons.append("Unlinked target lexical content has no correspondence-supported timing")
            if any(not source_records[n] for n in selected_source):
                reasons.append("Linked source words lack original cue provenance")
            if any(r["status"] == "ambiguous_repeated_word" and r["target_word_index"] in target_indices for r in repetition):
                reasons.append("Repeated-word correspondence is ambiguous")
            for right in target_indices:
                linked_records = sorted(set().union(*(source_records[n] for n in by_target[right])))
                if len(linked_records) > 2 or (linked_records and linked_records[-1] - linked_records[0] > 1):
                    reasons.append("A target word links diffusely across nonlocal source cues")
            if len(record_indices) > 4:
                reasons.append("Correspondence component spans more than four source cues; diffuse scope requires review")
            text = original["target_text"][start:end]
            relation = {
                "correspondence_id": f"{original['unit_id']}:aligned{number:06d}",
                "source_word_indices": selected_source, "target_word_indices": target_indices,
                "source_phrase_ids": [p["phrase_id"] for p in original["source_phrases"] if any(_overlaps(
                    p["canonical_char_span"], [n + offset for n in source[i]["char_span"]]) for i in selected_source)],
                "target_phrase_ids": [phrases[n]["phrase_id"] for n in indices],
                "word_links": selected_links,
                "relationship": "many_to_many" if len(selected_source) > 1 and len(target_indices) > 1 else
                                "one_to_many" if len(target_indices) > 1 and selected_source else
                                "many_to_one" if len(selected_source) > 1 else
                                "one_to_one" if selected_source and target_indices else "unresolved",
                "reordered": any(a[0] > b[0] and a[1] < b[1] for a in selected_links for b in selected_links),
                "source_record_ids": [r["record_id"] for r in selected_records],
                "unlinked_target_word_indices": unlinked_target,
                "source_cue_word_coverage": [
                    {"record_id": records[n]["record_id"],
                     "linked_word_indices": [i for i in selected_source if n in source_records[i]],
                     "unlinked_word_indices": [t["index"] for t in source if n in source_records[t["index"]] and t["index"] not in selected_source],
                     "interpretation": "Written source token linkage only; unmatched text may be omitted, mistranslated or unaligned"}
                    for n in record_indices
                ],
                "method": method, "correctness_verified": False,
            }
            correspondences.append(relation)
            cues.append({
                "cue_id": f"{original['unit_id']}:aligned-draft{number:06d}", "unit_id": original["unit_id"],
                "translation_char_span": [start, end], "text": text,
                "target_phrase_ids": relation["target_phrase_ids"],
                "correspondence_ids": [relation["correspondence_id"]],
                "timing": _timing(selected_records, records, reasons),
                "status": "experimental_draft_requires_review", "publication_eligible": False,
            })
        units.append({**copy.deepcopy(original), "draft_cues": cues, "aligned_correspondences": correspondences,
                      "alignment_evidence": copy.deepcopy(alignment), "selected_word_links": links,
                      "repetition_diagnostics": repetition,
                      "unmatched_source_word_indices": [t["index"] for t in source if _lexical(t["text"]) and not by_source[t["index"]]],
                      "unmatched_target_word_indices": [t["index"] for t in target if _lexical(t["text"]) and not by_target[t["index"]]]})
    _withdraw_conflicts(units)
    unresolved, counts, total, timed = [], Counter(), 0, 0
    previous = None
    configuration = format_target_phrase("", configuration=formatting_configuration)["configuration"]
    for unit in units:
        cursor = 0
        for cue in unit["draft_cues"]:
            a, b = cue["translation_char_span"]
            if a != cursor or cue["text"] != unit["target_text"][a:b]:
                raise AssertionError("Aligned draft lost exact target character ownership")
            cursor = b
            timing = cue["timing"]
            duration = timing["end_seconds"] - timing["start_seconds"] if timing["status"] == "provisional_source_cue" else None
            cue["display"] = format_target_phrase(cue["text"], configuration=configuration, duration_seconds=duration)
            if restore_display(cue["display"]) != cue["text"]:
                raise AssertionError("Aligned formatting must restore exact original target text")
            counts.update(cue["display"]["diagnostics"]["flags"])
            counts["timed_cues" if duration is not None else "unresolved_cues"] += 1
            gap = None
            if previous and previous["status"] == "provisional_source_cue" and duration is not None:
                gap = timing["start_seconds"] - previous["end_seconds"]
            cue["inter_cue_gap"] = {"seconds": gap, "below_provisional_minimum": gap < configuration["min_gap_seconds"] if gap is not None else None}
            previous = timing
            total += len(cue["text"])
            if duration is not None:
                timed += len(cue["text"])
            else:
                unresolved.append({"unit_id": unit["unit_id"], "cue_id": cue["cue_id"],
                                   "translation_char_span": [a, b], "text": cue["text"],
                                   "abstention_reasons": copy.deepcopy(timing["abstention_reasons"])})
        if cursor != len(unit["target_text"]):
            raise AssertionError("Aligned draft leaves target text unaccounted")
    result = {
        "schema_version": 1, "kind": "aligned_subtitle_reconstruction", "version": VERSION,
        "core_reconstruction_id": core["reconstruction_id"], "translation_identity": copy.deepcopy(core["translation_identity"]),
        "audio_identity": copy.deepcopy(core.get("audio_identity")), "method": method, "units": units,
        "formatting_configuration": configuration, "diagnostics": dict(sorted(counts.items())),
        "unresolved_content": unresolved,
        "content_coverage": {"target_characters": total, "timed_characters": timed, "unresolved_characters": total - timed,
                             "exactly_once_in_original_order": True, "missing_characters": 0, "duplicated_characters": 0,
                             "timed_fraction": timed / total if total else None,
                             "status": "complete_timed_draft" if total and timed == total else "partial_inspectable_draft" if timed else "unresolved_only"},
        "publication_eligible": False, "reference_inputs_used": False, "target_word_timestamps": None,
        "policy": {"max_source_cues_per_component": 4,
                   "purpose": "Fixed conservative diffuse-scope guard, not tuned to evaluation judgments",
                   "target_link_requirement": "All lexical target words in a component must have supplied links",
                   "source_link_requirement": "Partial source coverage retained explicitly; no bijective or correctness claim",
                   "timing_basis": "Whole provenance-validated original English subtitle cue display edges only"},
    }
    result["reconstruction_id"] = _digest(result)
    return result


def _timestamp(seconds: float) -> str:
    milliseconds = int(round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3600000)
    minutes, remainder = divmod(remainder, 60000)
    second, millisecond = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{second:02d},{millisecond:03d}"


def export_draft_srt(result: dict) -> dict:
    """Return partial/complete draft text together with mandatory coverage metadata.

    SRT lacks a standardized completeness field: callers must save the returned
    coverage and unresolved ledger alongside it, never export ``srt`` alone as a
    complete translation. This does not confer production publication eligibility.
    """
    if result.get("kind") != "aligned_subtitle_reconstruction" or result.get("publication_eligible") is not False:
        raise ValueError("Only explicitly experimental aligned subtitle drafts may be exported")
    blocks, exported, unresolved = [], [], []
    total, timed, previous_end = 0, 0, None
    for unit in result["units"]:
        cursor = 0
        for cue in unit["draft_cues"]:
            a, b = cue["translation_char_span"]
            if a != cursor or cue["text"] != unit["target_text"][a:b]:
                raise ValueError("Export must retain a disjoint complete target ownership ledger")
            cursor = b
            total += len(cue["text"])
            timing = cue["timing"]
            if timing["status"] != "provisional_source_cue":
                unresolved.append({"unit_id": unit["unit_id"], "cue_id": cue["cue_id"],
                                   "translation_char_span": [a, b], "text": cue["text"],
                                   "abstention_reasons": copy.deepcopy(timing["abstention_reasons"])})
                continue
            start, end = timing["start_seconds"], timing["end_seconds"]
            if (not isinstance(start, (int, float)) or isinstance(start, bool)
                    or not isinstance(end, (int, float)) or isinstance(end, bool)
                    or not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end
                    or previous_end is not None and start < previous_end):
                raise ValueError("SRT requires finite monotonic nonoverlapping provisional cue bounds")
            previous_end = end
            if _timestamp(start) == _timestamp(end):
                raise ValueError("SRT millisecond serialization collapses a source cue duration")
            display = cue["display"]
            if restore_display(display) != cue["text"]:
                raise ValueError("Draft display is not a reversible view of the saved target")
            blocks.append(f"{len(blocks) + 1}\n{_timestamp(start)} --> {_timestamp(end)}\n{display['display_text']}\n")
            exported.append({"cue_id": cue["cue_id"], "unit_id": unit["unit_id"],
                             "translation_char_span": copy.deepcopy(cue["translation_char_span"]),
                             "original_text_sha256": hashlib.sha256(cue["text"].encode()).hexdigest(),
                             "display": copy.deepcopy(display)})
            timed += len(cue["text"])
        if cursor != len(unit["target_text"]):
            raise ValueError("Export ledger leaves target content uncovered")
    coverage = result["content_coverage"]
    expected_status = "complete_timed_draft" if total and timed == total else "partial_inspectable_draft" if timed else "unresolved_only"
    if (coverage.get("target_characters") != total or coverage.get("timed_characters") != timed
            or coverage.get("unresolved_characters") != total - timed or coverage.get("status") != expected_status
            or result["unresolved_content"] != unresolved):
        raise ValueError("Export completeness metadata does not match exact retained content")
    return {"srt": "\n".join(blocks), "coverage": copy.deepcopy(result["content_coverage"]),
            "exported_cues": exported, "unresolved_content": copy.deepcopy(result["unresolved_content"]),
            "publication_eligible": False, "timing_basis": "provisional_source_subtitle_display_cues",
            "complete_translation_coverage": result["content_coverage"]["status"] == "complete_timed_draft",
            "required_sidecar": "Coverage, unresolved content, reversible display map and provenance must accompany this experimental SRT"}
