"""Conservative common-envelope timing from immutable retained phrase paths.

This pure CPU policy establishes provisional enclosing correspondence, never a
winning translation.  It does not read files, create embeddings, change phrase
scores or invent target-word timestamps.  A gap in an alternative is an
algorithmic support gap, not proof of a semantic addition.
"""
from __future__ import annotations

import copy
import hashlib
import math
from collections import Counter

from .aligned_subtitles import export_draft_srt
from .display_timing import VERSION as DISPLAY_VERSION, optimize_display_intervals
from .hierarchical_alignment import _digest as _phrase_digest
from .hierarchical_subtitles import (
    MULTILINGUAL_CONTRACT, _acoustic_timing, _valid_bounds, _validate_acoustic, _validate_ownership,
)
from .subtitle_formatting import format_target_phrase, restore_display
from .subtitle_reconstruction import _digest

VERSION = 'ambiguity-aware-subtitle-timing-v1'
METHOD = 'ambiguity_aware_source_acoustic'
# Frozen before evaluation judgments are inspected. These limits are engineering
# safeguards, not parameters fitted to any reference or correspondence labels.
CONFIGURATION = {
    'maximum_enclosing_source_phrases': 3,
    'maximum_enclosing_target_phrases': 3,
    'maximum_enclosing_seconds': 7.0,
    'maximum_native_interval_gap_seconds': 1.0,
    'retained_paths': 'all_saved_paths',
    'gap_policy': 'reject_if_any_retained_path_contains_source_or_target_gap',
    'new_cue_readability': 'must_pass_existing_bounded_display_policy',
    'preserve_existing_timed_cues': True,
    'retiming_native_records': False,
    'proportional_target_timing': False,
}
CONFIGURATION_SHA256 = _phrase_digest(CONFIGURATION)


def _path_key(region: dict) -> tuple:
    a, b = region['source_phrase_range']
    c, d = region['target_phrase_range']
    return a, b, c, d, region['kind']


def _paths(unit: dict, proposal: dict) -> list[dict]:
    """Validate complete ordered ownership for the primary AND alternatives."""
    _validate_ownership(unit, proposal)
    alternatives = proposal.get('competing_paths')
    if not isinstance(alternatives, list) or len(alternatives) > 2:
        raise ValueError('Exact bounded retained-path evidence is required')
    result = [{'rank': 1, 'score': proposal['best_path_score'],
               'regions': proposal['regions']}, *copy.deepcopy(alternatives)]
    for rank, path in enumerate(result, 1):
        if path.get('rank') != rank or not isinstance(path.get('regions'), list):
            raise ValueError('Retained path ranks and explicit regions must be preserved')
        candidate = {**proposal, 'regions': path['regions']}
        _validate_ownership(unit, candidate)
        position = (0, 0)
        for region in path['regions']:
            a, b, c, d, kind = _path_key(region)
            if (a, c) != position:
                raise ValueError('Retained paths must advance monotonically without ownership gaps')
            if ((kind == 'supported_correspondence' and (b <= a or d <= c))
                    or (kind == 'source_only' and (b <= a or d != c))
                    or (kind == 'target_only' and (b != a or d <= c))
                    or kind not in {'supported_correspondence', 'source_only', 'target_only'}):
                raise ValueError('Retained transition kind differs from its owned phrase ranges')
            if b - a > 3 or d - c > 3:
                raise ValueError('Retained transition exceeds the unchanged original phrase-path bound')
            position = b, d
            if kind == 'supported_correspondence':
                links = region.get('anchor_links')
                if (not isinstance(links, list) or not links
                        or any(link not in proposal['word_link_evidence'] for link in links)
                        or not any(link.get('qualifying_primary_anchor') for link in links)):
                    raise ValueError('Supported alternatives require their unchanged saved primary anchors')
                qualified = [link for link in links if link.get('qualifying_phrase_anchor')]
                if (set(range(a, b)) - {link['source_phrase_index'] for link in qualified}
                        or set(range(c, d)) - {link['target_phrase_index'] for link in qualified}):
                    raise ValueError('An enclosing supported path cannot absorb an unanchored whole phrase')
        keys = tuple(_path_key(region) for region in path['regions'])
        identity = _phrase_digest(keys)
        if rank > 1 and path.get('path_identity') != identity:
            raise ValueError('Retained path identity differs from exact original transitions')
        path['path_identity'] = identity
    return result


def common_envelopes(unit: dict, proposal: dict) -> list[dict]:
    """Return minimal regions between grid cuts shared by every saved path.

    The returned per-path transitions include explicit source/target gaps.  They
    remain evidence even when their common enclosing region is rejected.
    """
    paths = _paths(unit, proposal)
    cut_sets = []
    for path in paths:
        cuts = {(0, 0)}
        cuts.update((r['source_phrase_range'][1], r['target_phrase_range'][1])
                    for r in path['regions'])
        cut_sets.append(cuts)
    cuts = sorted(set.intersection(*cut_sets))
    result = []
    for index, (start, end) in enumerate(zip(cuts, cuts[1:]), 1):
        components = []
        for path in paths:
            selected = [copy.deepcopy(r) for r in path['regions']
                        if (r['source_phrase_range'][0] >= start[0]
                            and r['target_phrase_range'][0] >= start[1]
                            and r['source_phrase_range'][1] <= end[0]
                            and r['target_phrase_range'][1] <= end[1])]
            components.append({'rank': path['rank'], 'path_identity': path['path_identity'],
                               'regions': selected,
                               'gap_regions': [copy.deepcopy(r) for r in selected
                                               if r['kind'] != 'supported_correspondence']})
        signatures = [tuple(_path_key(r) for r in path['regions']) for path in components]
        source = unit['source_phrases'][start[0]:end[0]]
        target = unit['target_phrases'][start[1]:end[1]]
        span = [source[0]['char_span'][0], source[-1]['char_span'][1]] if source else None
        result.append({
            'envelope_id': f"{unit['unit_id']}:common:{index:06d}",
            'unit_id': unit['unit_id'], 'start_grid': list(start), 'end_grid': list(end),
            'source_phrase_range': [start[0], end[0]],
            'target_phrase_range': [start[1], end[1]],
            'source_phrase_ids': [p['phrase_id'] for p in source],
            'target_phrase_ids': [p['phrase_id'] for p in target],
            'source_char_span': span,
            'source_canonical_char_span': [n + unit['owned_source_char_span'][0] for n in span]
                if span else None,
            'target_char_span': [target[0]['char_span'][0], target[-1]['char_span'][1]] if target else None,
            'source_text': ''.join(p['text'] for p in source),
            'target_text': ''.join(p['text'] for p in target),
            'internally_different': any(value != signatures[0] for value in signatures[1:]),
            'all_paths_supported': all(not path['gap_regions'] for path in components),
            'paths': components,
            'gap_interpretation': 'An alignment support gap does not establish a semantic addition or omission',
        })
    return result


def _validate(strict: dict, acoustic: dict) -> None:
    if (strict.get('kind') != 'aligned_subtitle_reconstruction'
            or strict.get('method') != 'hierarchical_source_acoustic'
            or strict.get('policy', {}).get('timing_condition') != 'source_acoustic'
            or strict.get('policy', {}).get('ambiguous_retained_paths') != 'abstain'
            or 'display_adjustment' in strict):
        raise ValueError('Ambiguity analysis requires the unchanged strict acoustic control')
    original = {key: value for key, value in strict.items() if key != 'reconstruction_id'}
    if strict.get('reconstruction_id') != _digest(original):
        raise ValueError('Strict input reconstruction identity changed')
    export_draft_srt(strict)
    canonical = acoustic.get('canonical_text')
    if not isinstance(canonical, str):
        raise ValueError('Exact canonical acoustic source is required')
    for unit in strict['units']:
        span = unit['owned_source_char_span']
        if canonical[slice(*span)] != unit['source_text']:
            raise ValueError('Acoustic canonical source differs from exact owned source text')
    multilingual = strict.get('contract_version') == MULTILINGUAL_CONTRACT
    identity = strict.get('source_identity') if multilingual else acoustic.get('frozen_english_identity')
    if (not identity or not isinstance(identity.get('sha256'), str)
            or len(identity['sha256']) != 64):
        raise ValueError('An explicit frozen source identity is required')
    core = {'source_document': {'canonical_text': canonical},
            'frozen_units_document': {'transcript_sha256': identity['sha256']},
            'audio_identity': strict['audio_identity']}
    if multilingual:
        core.update(contract_version=MULTILINGUAL_CONTRACT, source_language=strict['source_language'])
        if strict.get('canonical_source_sha256') != hashlib.sha256(canonical.encode()).hexdigest():
            raise ValueError('Strict canonical source identity changed')
    _validate_acoustic(core, acoustic)
    words = {word['word_id']: word for word in acoustic['words']}
    for unit in strict['units']:
        _paths(unit, unit['hierarchical_correspondence'])
        for cue in unit['draft_cues']:
            timing = cue['timing']
            if timing['status'] != 'provisional_source_cue':
                continue
            saved = timing.get('native_source_word_records')
            if (not isinstance(saved, list) or not saved
                    or saved != timing.get('source_word_timestamps')
                    or [word['word_id'] for word in saved] != timing.get('source_word_ids')
                    or any(words.get(word['word_id']) != word for word in saved)
                    or timing.get('acoustic_artifact_identity') != acoustic.get('identity')):
                raise ValueError('Existing strict timing must retain exact native evidence')
            usable = [word for word in saved
                      if _valid_bounds(word.get('start_seconds'), word.get('end_seconds'),
                                       strict['audio_identity']['clip_duration_seconds'])
                      and not [flag for flag in word.get('flags', []) if flag != 'disputed_wording']]
            expected = {'start_seconds': min((word['start_seconds'] for word in usable), default=None),
                        'end_seconds': max((word['end_seconds'] for word in usable), default=None)}
            if (timing.get('proposed_source_bounds') != expected
                    or any(timing.get(key) != value for key, value in expected.items())
                    or timing.get('target_word_timestamps') is not None
                    or timing.get('source_timing_kind') != acoustic.get('source_timing_kind', 'forced_alignment_estimate')):
                raise ValueError('Existing strict bounds must equal their unchanged valid native envelope')


def _display_bridge(draft: dict, acoustic: dict) -> dict:
    """Use the frozen display extension on an explicitly recorded internal copy."""
    internal, native = copy.deepcopy(draft), copy.deepcopy(acoustic)
    legacy = internal.get('contract_version') != MULTILINGUAL_CONTRACT
    internal['method'] = 'hierarchical_source_acoustic'
    if legacy:
        # The numerical extension code requires the multilingual identity fields.
        # This bridge does not change the caller's historical language contract.
        internal.update(contract_version=MULTILINGUAL_CONTRACT, source_language='en', language='bg',
                        source_identity=copy.deepcopy(native['frozen_english_identity']),
                        canonical_source_sha256=native['canonical_text_sha256'])
        native.update(source_identity=copy.deepcopy(native['frozen_english_identity']),
                      source_language='en', source_timing_kind='forced_alignment_estimate')
    result = optimize_display_intervals(internal, native)
    if legacy:
        for key in ('contract_version', 'source_language', 'language', 'source_identity', 'canonical_source_sha256'):
            result.pop(key, None)
    result['method'] = METHOD + '_bounded_display'
    result['version'] = VERSION
    result['display_policy_adapter'] = {
        'version': VERSION, 'display_policy_version': DISPLAY_VERSION,
        'internal_method_bridge': 'hierarchical_source_acoustic',
        'legacy_english_identity_bridge': legacy,
        'input_reconstruction_id': draft.get('reconstruction_id'),
        'native_evidence_modified': False,
        'interpretation': 'New policy output; the internal method bridge is not a historical control run',
    }
    result['reconstruction_id'] = _digest({k: v for k, v in result.items() if k != 'reconstruction_id'})
    return result


def optimize_ambiguity_display(draft: dict, acoustic: dict) -> dict:
    """Bounded display extensions without changing the historical optimizer."""
    if (draft.get('method') != METHOD or draft.get('version') != VERSION
            or draft.get('ambiguity_policy', {}).get('configuration_sha256') != CONFIGURATION_SHA256
            or 'display_adjustment' in draft):
        raise ValueError('Select an unextended versioned ambiguity-aware result explicitly')
    if draft.get('reconstruction_id') != _digest({k: v for k, v in draft.items() if k != 'reconstruction_id'}):
        raise ValueError('Ambiguity result identity changed before display extension')
    return _display_bridge(draft, acoustic)


def _finalize(result: dict) -> None:
    total = timed = 0
    counts, unresolved = Counter(), []
    previous_end = None
    for unit in result['units']:
        cursor = 0
        for cue in unit['draft_cues']:
            a, b = cue['translation_char_span']
            if a != cursor or cue['text'] != unit['target_text'][a:b]:
                raise ValueError('Every original target character must remain owned once in order')
            cursor = b
            timing = cue['timing']
            available = timing['status'] == 'provisional_source_cue'
            duration = timing['end_seconds'] - timing['start_seconds'] if available else None
            cue['display'] = format_target_phrase(cue['text'], configuration=result['formatting_configuration'],
                                                 duration_seconds=duration)
            if restore_display(cue['display']) != cue['text']:
                raise AssertionError('Ambiguity formatting lost exact target content')
            counts.update(cue['display']['diagnostics']['flags'])
            counts['timed_cues' if available else 'unresolved_cues'] += 1
            gap = timing['start_seconds'] - previous_end if available and previous_end is not None else None
            cue['inter_cue_gap'] = {'seconds': gap, 'interpretation': 'Display gap, never inferred acoustic silence',
                                   'below_provisional_minimum': gap < result['formatting_configuration']['min_gap_seconds']
                                   if gap is not None else None}
            previous_end = timing['end_seconds'] if available else None
            total += len(cue['text'])
            if available:
                timed += len(cue['text'])
            else:
                unresolved.append({'unit_id': unit['unit_id'], 'cue_id': cue['cue_id'],
                                   'translation_char_span': [a, b], 'text': cue['text'],
                                   'abstention_reasons': copy.deepcopy(timing['abstention_reasons'])})
        if cursor != len(unit['target_text']):
            raise ValueError('Ambiguity timing left target text unowned')
    result['diagnostics'] = dict(sorted(counts.items()))
    result['unresolved_content'] = unresolved
    result['content_coverage'] = {'target_characters': total, 'timed_characters': timed,
        'unresolved_characters': total - timed, 'exactly_once_in_original_order': True,
        'missing_characters': 0, 'duplicated_characters': 0, 'timed_fraction': timed / total if total else None,
        'status': 'complete_timed_draft' if total and total == timed else 'partial_inspectable_draft' if timed else 'unresolved_only'}
    result['reconstruction_id'] = _digest({k: v for k, v in result.items() if k != 'reconstruction_id'})


def reconstruct_ambiguity_aware(strict: dict, acoustic: dict) -> dict:
    """Recover only bounded all-path-supported common enclosing regions.

    Strict timed cues are preserved.  A new cue must have an exact common cut at
    both ends, valid native bounds and readable display after the existing fixed
    extension policy.  Unsupported alternatives remain unresolved; their gap is
    correspondence uncertainty, not automatically a semantic translation error.
    """
    if _phrase_digest(CONFIGURATION) != CONFIGURATION_SHA256:
        raise ValueError('Frozen ambiguity timing configuration changed')
    _validate(strict, acoustic)
    result = copy.deepcopy(strict)
    result.update(version=VERSION, method=METHOD)
    result['ambiguity_policy'] = {
        'version': VERSION, 'configuration': copy.deepcopy(CONFIGURATION),
        'configuration_sha256': CONFIGURATION_SHA256,
        'strict_input_reconstruction_id': strict['reconstruction_id'],
        'acoustic_artifact_identity': copy.deepcopy(acoustic['identity']),
        'saved_retained_alternatives_unchanged': True, 'inference_performed': False,
        'references_or_judgments_used': False,
        'semantic_correctness': 'not_established', 'audio_synchronization': 'source_estimates_only',
    }
    duration = strict['audio_identity']['clip_duration_seconds']
    native_kind = acoustic.get('source_timing_kind', 'forced_alignment_estimate')
    accepted, decisions, original_cues = [], [], {}
    for unit_index, unit in enumerate(result['units']):
        envelopes = common_envelopes(unit, unit['hierarchical_correspondence'])
        unit['ambiguity_diagnosis'] = envelopes
        for envelope in envelopes:
            if not envelope['internally_different'] or not envelope['target_char_span']:
                continue
            reasons = []
            if not envelope['all_paths_supported']:
                reasons.append('A retained path contains an unresolved support gap inside the common enclosure')
            source_count = len(envelope['source_phrase_ids'])
            target_count = len(envelope['target_phrase_ids'])
            if (source_count > CONFIGURATION['maximum_enclosing_source_phrases']
                    or target_count > CONFIGURATION['maximum_enclosing_target_phrases']):
                reasons.append('Common enclosure exceeds the frozen phrase-count bounds')
            a, b = envelope['target_char_span']
            cues = [cue for cue in unit['draft_cues']
                    if a <= cue['translation_char_span'][0] < b]
            if (not cues or cues[0]['translation_char_span'][0] != a
                    or cues[-1]['translation_char_span'][1] != b
                    or any(cue['timing']['status'] == 'provisional_source_cue' for cue in cues)):
                reasons.append('Common enclosure would alter or bridge existing strict cue ownership')
            timing = _acoustic_timing(unit, envelope, duration, acoustic,
                                     source_timing_kind=native_kind,
                                     allow_asr_ownership_fragments=strict.get('contract_version') == MULTILINGUAL_CONTRACT)
            if timing['status'] != 'provisional_source_phrase':
                reasons.extend(timing['abstention_reasons'])
            native = timing.get('native_source_word_records', [])
            if any(flag != 'disputed_wording' for word in native for flag in word.get('flags', [])):
                reasons.append('Suspicious native interval inside the new enclosing cue remains unresolved')
            intervals = [(word.get('start_seconds'), word.get('end_seconds')) for word in native]
            if any(isinstance(left[1], (int, float)) and isinstance(right[0], (int, float))
                   and math.isfinite(left[1]) and math.isfinite(right[0])
                   and right[0] - left[1] > CONFIGURATION['maximum_native_interval_gap_seconds']
                   for left, right in zip(intervals, intervals[1:])):
                reasons.append('Common enclosure crosses a long uncovered source-estimate interval')
            seconds = timing['end_seconds'] - timing['start_seconds'] if timing['start_seconds'] is not None else None
            if seconds is not None and seconds > CONFIGURATION['maximum_enclosing_seconds']:
                reasons.append('Common enclosure exceeds the frozen acoustic duration bound')
            formatted = format_target_phrase(envelope['target_text'], configuration=result['formatting_configuration'],
                                             duration_seconds=seconds)
            if formatted['diagnostics']['overflow_lines']:
                reasons.append('Common enclosure cannot fit the existing two-line readability profile')
            # Temporal conflicts reject new evidence rather than withdrawing a
            # historical supported cue or arbitrarily trimming an interval.
            if timing['start_seconds'] is not None:
                for other_index, other_unit in enumerate(result['units']):
                    for old in other_unit['draft_cues']:
                        old_time = old['timing']
                        if old_time['status'] != 'provisional_source_cue':
                            continue
                        if (old_time['start_seconds'] < timing['end_seconds']
                                and timing['start_seconds'] < old_time['end_seconds']):
                            reasons.append('New enclosure overlaps an existing supported cue')
                        elif (((other_index < unit_index or
                                (other_index == unit_index and old['translation_char_span'][1] <= a))
                               and old_time['end_seconds'] > timing['start_seconds'])
                              or ((other_index > unit_index or
                                   (other_index == unit_index and old['translation_char_span'][0] >= b))
                                  and old_time['start_seconds'] < timing['end_seconds'])):
                            reasons.append('New enclosure reverses existing target timing order')
            decision = {'envelope_id': envelope['envelope_id'], 'unit_id': unit['unit_id'],
                        'target_char_span': [a, b], 'target_characters': b - a,
                        'status': 'rejected' if reasons else 'pending_display_validation',
                        'reasons': list(dict.fromkeys(reasons)), 'proposed_timing': copy.deepcopy(timing),
                        'target_word_timestamps': None}
            decisions.append(decision)
            if reasons:
                continue
            timing['status'] = 'provisional_source_cue'
            timing['uncertainty'].append('Retained paths agree only on this common enclosing correspondence; internal boundaries remain unresolved')
            cue = {'cue_id': envelope['envelope_id'] + ':draft', 'unit_id': unit['unit_id'],
                   'translation_char_span': [a, b], 'text': envelope['target_text'],
                   'target_phrase_ids': copy.deepcopy(envelope['target_phrase_ids']),
                   'correspondence_ids': [envelope['envelope_id']], 'timing': timing,
                   'display': formatted, 'publication_eligible': False,
                   'common_enclosing_correspondence': copy.deepcopy(envelope),
                   'internal_boundary_uncertainty': True}
            original_cues[cue['cue_id']] = copy.deepcopy(cues)
            left = unit['draft_cues'].index(cues[0])
            unit['draft_cues'][left:left + len(cues)] = [cue]
            accepted.append((unit, cue, decision))
    _finalize(result)
    # Validate all new cues together: a neighboring recovered cue may constrain
    # extension. Reject unreadable additions without altering generated text.
    while accepted:
        display = _display_bridge(result, acoustic)
        by_id = {cue['cue_id']: cue for unit in display['units'] for cue in unit['draft_cues']}
        failed = []
        for unit, cue, decision in accepted:
            checked = by_id[cue['cue_id']]
            diagnostics = checked['display']['diagnostics']
            if (diagnostics['overflow_lines'] or diagnostics['duration_status'] != 'within_provisional_range'
                    or 'reading_speed_above_warning' in diagnostics['flags']):
                failed.append((unit, cue, decision))
                decision.update(status='rejected', reasons=['Common enclosure remains unreadable after bounded evidence-based display extension'])
            else:
                decision.update(status='accepted_common_enclosure', bounded_display_check={
                    'start_seconds': checked['timing']['start_seconds'],
                    'end_seconds': checked['timing']['end_seconds'],
                    'diagnostics': copy.deepcopy(diagnostics)})
        if not failed:
            break
        for unit, cue, decision in failed:
            index = unit['draft_cues'].index(cue)
            unit['draft_cues'][index:index + 1] = original_cues[cue['cue_id']]
            accepted.remove((unit, cue, decision))
        _finalize(result)
    result['ambiguity_policy']['decisions'] = decisions
    result['ambiguity_policy']['accepted_enclosures'] = len(accepted)
    result['ambiguity_policy']['recovered_target_characters'] = sum(len(cue['text']) for _, cue, _ in accepted)
    result['ambiguity_policy']['rejected_enclosures'] = sum(d['status'] == 'rejected' for d in decisions)
    result['policy']['ambiguity_extension'] = VERSION
    result['policy']['version'] = VERSION
    result['policy']['ambiguous_retained_paths'] = 'bounded_common_enclosure_only_otherwise_abstain'
    _finalize(result)
    export_draft_srt(result)
    return result
