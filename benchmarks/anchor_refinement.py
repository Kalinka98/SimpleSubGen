"""Local CPU refinement of saved phrase envelopes using existing lexical anchors.

No model is loaded. A cut must separate *all* retained primary word links, not
just a convenient subset. Native word envelopes supply times; target words never
receive timestamps. Correspondence gaps are evidence, not proof of additions.
"""
from __future__ import annotations

import copy
import re
from collections import Counter

from .hierarchical_alignment import _digest
from .hierarchical_subtitles import _acoustic_timing
from .subtitle_formatting import format_target_phrase

VERSION = 'saved-anchor-refinement-v1'
# Engineering bounds frozen before loading independent correspondence judgments.
CONFIGURATION = {
    'maximum_target_characters': 84,
    'maximum_native_envelope_seconds': 7.0,
    'maximum_internal_native_gap_seconds': 1.0,
    'anchors': 'unchanged_qualifying_primary_anchor_from_saved_policy',
    'cuts': 'uncrossed_primary_anchors_at_original_target_phrase_or_source_record_boundaries',
    'outward_primary_links': 'retain_and_reject_candidate_leaving_common_source_enclosure',
    'source_only_gap': 'reject_enclosure',
    'target_support': 'primary_anchor_in_each_intersected_original_phrase',
    'selection': 'maximum_supported_characters_then_fewer_cues_then_earlier_cuts',
    'readability': 'reject_new_cues_failing_actual_bounded_display_constraints',
}
CONFIGURATION_SHA256 = _digest(CONFIGURATION)


def _common_blocks(proposal: dict) -> list[dict]:
    paths = [proposal['regions'], *[p['regions'] for p in proposal['competing_paths']]]
    nodes = []
    for path in paths:
        nodes.append({(0, 0), *[(r['source_phrase_range'][1], r['target_phrase_range'][1]) for r in path]})
    shared = sorted(set.intersection(*nodes))
    blocks = []
    for left, right in zip(shared, shared[1:]):
        members = [[r for r in path if left[0] <= r['source_phrase_range'][0]
                    and r['source_phrase_range'][1] <= right[0]
                    and left[1] <= r['target_phrase_range'][0]
                    and r['target_phrase_range'][1] <= right[1]] for path in paths]
        blocks.append({'source_phrase_range': [left[0], right[0]],
                       'target_phrase_range': [left[1], right[1]], 'paths': members})
    return blocks


def _span(phrases: list[dict], bounds: list[int]) -> list[int] | None:
    first, last = bounds
    return [phrases[first]['char_span'][0], phrases[last - 1]['char_span'][1]] if first < last else None


def _candidate(unit: dict, span: list[int], links: list[dict], acoustic: dict,
               duration: float, configuration: dict, identifier: str,
               source_limit: list[int] | None = None) -> tuple[dict | None, list[str]]:
    a, b = span
    text = unit['target_text'][a:b]
    selected = [link for link in links if a <= link['target_char_span'][0] and link['target_char_span'][1] <= b]
    reasons = []
    intersected = [p for p in unit['target_phrases'] if p['char_span'][0] < b and a < p['char_span'][1]]
    if not selected or any(not any(p['char_span'][0] <= link['target_char_span'][0]
                                   and link['target_char_span'][1] <= p['char_span'][1] for link in selected)
                           for p in intersected):
        return None, ['No saved primary anchor supports every intersected target phrase']
    source_span = [min(link['source_char_span'][0] for link in selected),
                   max(link['source_char_span'][1] for link in selected)]
    if source_limit is not None and not source_limit[0] <= source_span[0] < source_span[1] <= source_limit[1]:
        return None, ['Saved primary anchor leaves the agreed source enclosure; no convenient link pruning']
    offset = unit['owned_source_char_span'][0]
    region = {'source_canonical_char_span': [n + offset for n in source_span]}
    timing = _acoustic_timing(unit, region, duration, acoustic,
        source_timing_kind=acoustic.get('source_timing_kind', 'forced_alignment_estimate'),
        allow_asr_ownership_fragments=acoustic.get('source_language') is not None)
    if timing['status'] != 'provisional_source_phrase':
        return None, timing['abstention_reasons']
    native = timing['native_source_word_records']
    if any(flag != 'disputed_wording' for word in native for flag in word.get('flags', [])):
        reasons.append('Suspicious native evidence inside a new local cue remains unresolved')
    if any(right['start_seconds'] - left['end_seconds'] > CONFIGURATION['maximum_internal_native_gap_seconds']
           for left, right in zip(native, native[1:])):
        reasons.append('Local native envelope crosses a gap above the frozen bound; no inferred silence')
    seconds = timing['end_seconds'] - timing['start_seconds']
    if seconds > CONFIGURATION['maximum_native_envelope_seconds']:
        reasons.append('Local native envelope exceeds the frozen cue duration bound')
    display = format_target_phrase(text, configuration=configuration, duration_seconds=seconds)
    if display['diagnostics']['overflow_lines']:
        reasons.append('Local target text cannot fit the frozen line profile')
    # This is only an upper-bound feasibility check. The real neighbor-limited
    # display optimizer runs afterwards and any unsatisfied new cue is withdrawn.
    if display['diagnostics']['cps_character_count'] / (seconds + 0.75) > configuration['warning_cps']:
        reasons.append('Even maximum bounded display extension cannot make this cue readable')
    if reasons:
        return None, reasons
    timing['status'] = 'provisional_source_cue'
    timing['uncertainty'].extend([
        'Local lexical correspondence refines a common retained-path enclosure; internal phrase paths remain disputed',
        'Anchor envelopes may exclude unlinked source edge words; they are not forced target-word alignment',
        'Saved embedding agreement does not establish translation semantics or measured acoustic accuracy'])
    cue = {'cue_id': identifier, 'unit_id': unit['unit_id'], 'translation_char_span': [a, b],
        'text': text, 'target_phrase_ids': [p['phrase_id'] for p in intersected],
        'correspondence_ids': [identifier], 'timing': timing, 'display': display,
        'publication_eligible': False,
        'saved_anchor_refinement': {'version': VERSION, 'source_char_span': source_span,
            'source_text': unit['source_text'][slice(*source_span)], 'target_char_span': [a, b],
            'exact_primary_links': copy.deepcopy(selected), 'target_word_timestamps': None,
            'source_edge_coverage': 'anchor_envelope_not_complete_spoken_dialogue',
            'semantic_status': 'unverified', 'synchronization_status': 'provisional_native_source_estimate'}}
    return cue, []


def _partition(unit: dict, block: dict, acoustic: dict, duration: float, configuration: dict) -> tuple[list[dict], dict]:
    target_span = _span(unit['target_phrases'], block['target_phrase_range'])
    source_span = _span(unit['source_phrases'], block['source_phrase_range'])
    diagnosis = {'source_phrase_range': block['source_phrase_range'], 'target_phrase_range': block['target_phrase_range'],
        'source_char_span': source_span, 'target_char_span': target_span,
        'retained_paths': copy.deepcopy(block['paths']), 'rejection_counts': {}, 'new_timed_characters': 0}
    if not target_span or not source_span or any(r['kind'] == 'source_only' for path in block['paths'] for r in path):
        diagnosis['rejection_counts'] = {'Source-only gap or empty side prevents local reconstruction': 1}
        return [], diagnosis
    links = [link for link in unit['hierarchical_correspondence']['word_link_evidence']
             if link.get('qualifying_primary_anchor')
             and target_span[0] <= link['target_char_span'][0] and link['target_char_span'][1] <= target_span[1]]
    a, b = target_span
    # A compatible cut leaves a range of possible source character boundaries.
    # No coordinate within that range is fabricated: each cue uses its own
    # actual anchor/native envelope, with the gap retained as uncertainty.
    cuts = [a]
    cut_evidence = []
    phrase_edges = {p['char_span'][1] for p in unit['target_phrases']}
    offset = unit['owned_source_char_span'][0]
    record_edges = {r['canonical_char_span'][1] - offset for r in unit['source_records']}
    for match in re.finditer(r'\S+\s*', unit['target_text'][a:b]):
        cut = a + match.end()
        if cut == b:
            continue
        left = [x for x in links if x['target_char_span'][1] <= cut]
        right = [x for x in links if x['target_char_span'][0] >= cut]
        if not left or not right:
            continue
        low = max(x['source_char_span'][1] for x in left)
        high = min(x['source_char_span'][0] for x in right)
        edges = sorted(edge for edge in record_edges if low <= edge <= high)
        if low <= high and (cut in phrase_edges or edges):
            cuts.append(cut)
            cut_evidence.append({'target_char_boundary': cut, 'uncertain_source_char_bounds': [low, high],
                                 'crossing_primary_links': 0, 'original_target_phrase_edge': cut in phrase_edges,
                                 'original_source_record_edges': edges})
    cuts.append(b)
    # Bounded segmentation selects display correspondence, never a transcript or
    # translation winner. Unresolved transitions preserve complete exact text.
    states = {0: (0, 0, [], [])}
    rejected = Counter()
    for j in range(1, len(cuts)):
        previous = states[j - 1]
        best = (previous[0], previous[1], previous[2] + [None], previous[3] + [[cuts[j-1], cuts[j]]])
        for i in range(j - 1, -1, -1):
            if cuts[j] - cuts[i] > CONFIGURATION['maximum_target_characters']:
                rejected['Local target span exceeds the frozen character bound'] += 1
                break
            cue, reasons = _candidate(unit, [cuts[i], cuts[j]], links, acoustic, duration, configuration,
                                       f"{unit['unit_id']}:local:{cuts[i]}-{cuts[j]}", source_limit=source_span)
            rejected.update(reasons)
            if cue is None:
                continue
            prior = states[i]
            candidate = (prior[0] + cuts[j] - cuts[i], prior[1] - 1,
                         prior[2] + [cue], prior[3] + [[cuts[i], cuts[j]]])
            if candidate[:2] > best[:2]:
                best = candidate
        states[j] = best
    selected = [cue for cue in states[len(cuts)-1][2] if cue]
    diagnosis.update(cut_evidence=cut_evidence, rejection_counts=dict(rejected),
                     new_timed_characters=sum(len(c['text']) for c in selected))
    return selected, diagnosis


def _account(result: dict) -> None:
    counts, unresolved = Counter(), []
    total = timed = 0
    previous_end = None
    for unit in result['units']:
        cursor = 0
        for cue in unit['draft_cues']:
            a, b = cue['translation_char_span']
            if a != cursor or cue['text'] != unit['target_text'][a:b]:
                raise ValueError('Refinement must preserve every target character exactly once')
            cursor = b
            timing = cue['timing']
            available = timing['status'] == 'provisional_source_cue'
            seconds = timing['end_seconds'] - timing['start_seconds'] if available else None
            cue['display'] = format_target_phrase(cue['text'], configuration=result['formatting_configuration'], duration_seconds=seconds)
            counts.update(cue['display']['diagnostics']['flags'])
            counts['timed_cues' if available else 'unresolved_cues'] += 1
            gap = timing['start_seconds'] - previous_end if available and previous_end is not None else None
            cue['inter_cue_gap'] = {'seconds': gap, 'interpretation': 'Not measured silence',
                'below_provisional_minimum': gap < result['formatting_configuration']['min_gap_seconds'] if gap is not None else None}
            previous_end = timing['end_seconds'] if available else None
            total += len(cue['text'])
            if available:
                timed += len(cue['text'])
            else:
                unresolved.append({'unit_id': unit['unit_id'], 'cue_id': cue['cue_id'],
                    'translation_char_span': [a, b], 'text': cue['text'],
                    'abstention_reasons': copy.deepcopy(timing['abstention_reasons'])})
        if cursor != len(unit['target_text']):
            raise ValueError('Refinement left target text unowned')
    result['diagnostics'] = dict(sorted(counts.items()))
    result['unresolved_content'] = unresolved
    result['content_coverage'] = {'target_characters': total, 'timed_characters': timed,
        'unresolved_characters': total - timed, 'exactly_once_in_original_order': True,
        'missing_characters': 0, 'duplicated_characters': 0, 'timed_fraction': timed / total if total else None,
        'status': 'complete_timed_draft' if timed == total else 'partial_inspectable_draft' if timed else 'unresolved_only'}
    result.pop('reconstruction_id', None)
    result['reconstruction_id'] = _digest(result)


def refine_saved_anchors(strict: dict, acoustic: dict) -> dict:
    """Keep readable controls and recover only independently bounded local cues."""
    from .aligned_subtitles import export_draft_srt
    from .ambiguity_timing import reconstruct_ambiguity_aware, _display_bridge

    result = reconstruct_ambiguity_aware(strict, acoustic)
    result['version'] = VERSION
    result['method'] = 'saved_anchor_refinement_source_acoustic'
    result['anchor_refinement'] = {'version': VERSION, 'configuration': copy.deepcopy(CONFIGURATION),
        'configuration_sha256': CONFIGURATION_SHA256, 'strict_reconstruction_id': strict['reconstruction_id'],
        'reference_or_judgment_inputs': False, 'model_execution_performed': False, 'units': []}
    duration = result['audio_identity']['clip_duration_seconds']
    for unit in result['units']:
        old = copy.deepcopy(unit['draft_cues'])
        replacements, diagnostics = [], []
        for block in _common_blocks(unit['hierarchical_correspondence']):
            span = _span(unit['target_phrases'], block['target_phrase_range'])
            if span is None:
                continue
            owned = [c for c in old if c['translation_char_span'][0] < span[1] and span[0] < c['translation_char_span'][1]]
            # Never split a historical cue crossing a common enclosure or replace
            # a readable timed control merely to obtain more convenient anchors.
            if any(c['translation_char_span'][0] < span[0] or c['translation_char_span'][1] > span[1] for c in owned):
                continue
            if all(c['timing']['status'] == 'provisional_source_cue' for c in owned):
                continue
            new, diagnostic = _partition(unit, block, acoustic, duration, result['formatting_configuration'])
            diagnostics.append(diagnostic)
            for cue in new:
                cue['saved_anchor_refinement']['common_enclosure'] = copy.deepcopy(diagnostic)
                # Existing timed ownership is immutable for this recovery stage.
                if any(c['timing']['status'] == 'provisional_source_cue'
                       and c['translation_char_span'][0] < cue['translation_char_span'][1]
                       and cue['translation_char_span'][0] < c['translation_char_span'][1] for c in old):
                    continue
                replacements.append(cue)
        cues, cursor = [], 0
        ordered = sorted(replacements, key=lambda c: c['translation_char_span'])
        by_start = {c['translation_char_span'][0]: c for c in ordered}
        while cursor < len(unit['target_text']):
            if cursor in by_start:
                replacement = by_start[cursor]
                cues.append(replacement)
                cursor = replacement['translation_char_span'][1]
                continue
            original = next(c for c in old if c['translation_char_span'][0] <= cursor < c['translation_char_span'][1])
            end = min([original['translation_char_span'][1],
                       *[c['translation_char_span'][0] for c in ordered if c['translation_char_span'][0] > cursor]])
            gap = copy.deepcopy(original)
            if [cursor, end] != original['translation_char_span']:
                gap.update(cue_id=f"{original['cue_id']}:remaining:{cursor}-{end}",
                           translation_char_span=[cursor, end], text=unit['target_text'][cursor:end])
            cues.append(gap)
            cursor = end
        unit['draft_cues'] = cues
        result['anchor_refinement']['units'].append({'unit_id': unit['unit_id'], 'enclosures': diagnostics})
    # A saved link can be locally misleading. Withdraw every new cue involved in
    # a chronological conflict; keep all control cues and all rejected text.
    timed = [c for u in result['units'] for c in u['draft_cues'] if c['timing']['status'] == 'provisional_source_cue']
    conflicts = set()
    for i, left in enumerate(timed):
        for j, right in enumerate(timed[i + 1:], i + 1):
            if right['timing']['start_seconds'] < left['timing']['end_seconds']:
                conflicts.update(k for k in (i, j) if 'saved_anchor_refinement' in timed[k])
    for index in sorted(conflicts):
        cue = timed[index]
        cue['timing'].update(status='unresolved', start_seconds=None, end_seconds=None)
        cue['timing']['abstention_reasons'].append('Local saved-anchor interval conflicts with target chronology')
    _account(result)
    export_draft_srt(result)
    # The numerical extension implementation is unchanged; this internal bridge
    # records its adapter instead of presenting the result as a historical run.
    result = _display_bridge(result, acoustic)
    result['anchor_refinement']['attempted_display_adjustment'] = copy.deepcopy(result['display_adjustment'])
    unreadable = []
    for unit in result['units']:
        for cue in unit['draft_cues']:
            if 'saved_anchor_refinement' not in cue or cue['timing']['status'] != 'provisional_source_cue':
                continue
            diagnostics = cue['display']['diagnostics']
            if (diagnostics['overflow_lines'] or diagnostics['duration_status'] != 'within_provisional_range'
                    or 'reading_speed_above_warning' in diagnostics['flags']):
                cue['timing'].update(status='unresolved', start_seconds=None, end_seconds=None)
                cue['timing']['abstention_reasons'].append('New local cue fails actual bounded-display readability; content retained unresolved')
                unreadable.append(cue['cue_id'])
    _account(result)
    result['version'] = VERSION
    result['method'] = 'saved_anchor_refinement_bounded_display'
    result['policy'].update(local_refinement_version=VERSION, local_refinement_configuration_sha256=CONFIGURATION_SHA256)
    result['anchor_refinement'].update(chronology_withdrawn_cue_ids=[timed[i]['cue_id'] for i in sorted(conflicts)],
        readability_withdrawn_cue_ids=unreadable,
        active_extended_cue_count=sum(c['timing']['status'] == 'provisional_source_cue'
            and c.get('display_adjustment', {}).get('status') == 'extended' for u in result['units'] for c in u['draft_cues']))
    result['display_adjustment']['interpretation'] = 'Attempted extensions before local readability withdrawal; active count recorded separately in anchor_refinement'
    result.pop('reconstruction_id', None)
    result['reconstruction_id'] = _digest(result)
    export_draft_srt(result)
    return result
