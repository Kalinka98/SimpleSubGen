"""Pure bounded display extensions, separate from immutable source estimates.

The gaps between estimated source words are not evidence of acoustic silence.
This experimental policy extends only an already supported timed target cue.
It never creates a correspondence, adds target coverage, repairs source words,
or assigns target-word timestamps.
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections import Counter

from .aligned_subtitles import export_draft_srt
from .hierarchical_subtitles import MULTILINGUAL_CONTRACT
from .subtitle_formatting import format_target_phrase, restore_display
from .subtitle_reconstruction import _digest

VERSION = 'bounded-evidence-display-v1'
DEFAULT_CONFIGURATION = {'max_pre_extension_seconds': 0.25, 'max_post_extension_seconds': 0.5}


def _configuration(configuration: dict | None) -> dict:
    if configuration is not None and not isinstance(configuration, dict):
        raise TypeError('Display adjustment configuration must be a dictionary or None')
    supplied = dict(configuration or {})
    if supplied.keys() - DEFAULT_CONFIGURATION.keys():
        raise ValueError('Unknown display extension setting')
    result = {**DEFAULT_CONFIGURATION, **supplied}
    for key, value in result.items():
        if (not isinstance(value, (float, int)) or isinstance(value, bool)
                or not math.isfinite(value) or not 0 <= value <= 1.0):
            raise ValueError(f'{key} must be finite and between zero and one second')
        result[key] = float(value)
    return result


def _bounds(record: dict, duration: float) -> bool:
    a, b = record.get('start_seconds'), record.get('end_seconds')
    return (all(isinstance(n, (int, float)) and not isinstance(n, bool) and math.isfinite(n) for n in (a, b))
            and 0 <= a < b <= duration)


def _validate_evidence(strict: dict, acoustic: dict) -> tuple[list[dict], float]:
    if (strict.get('contract_version') != MULTILINGUAL_CONTRACT
            or strict.get('kind') != 'aligned_subtitle_reconstruction'
            or strict.get('method') != 'hierarchical_source_acoustic'
            or strict.get('policy', {}).get('timing_condition') != 'source_acoustic'
            or 'display_adjustment' in strict):
        raise ValueError('Display extensions require the explicit multilingual strict acoustic condition')
    # The existing pure exporter checks complete target ownership, unresolved
    # content, reversible formatting, and chronological nonoverlapping cues.
    export_draft_srt(strict)
    duration = (strict.get('audio_identity') or {}).get('clip_duration_seconds')
    if (not isinstance(duration, (int, float)) or isinstance(duration, bool)
            or not math.isfinite(duration) or duration <= 0):
        raise ValueError('Exact positive clip duration is required for display bounds')
    canonical = acoustic.get('canonical_text')
    if (not isinstance(canonical, str)
            or hashlib.sha256(canonical.encode()).hexdigest() != acoustic.get('canonical_text_sha256')
            or acoustic.get('canonical_text_sha256') != strict.get('canonical_source_sha256')
            or acoustic.get('source_identity', {}).get('sha256') != strict.get('source_identity', {}).get('sha256')
            or not strict.get('source_identity', {}).get('sha256')
            or acoustic.get('source_language') != strict.get('source_language')
            or acoustic.get('audio_identity', {}).get('sha256') != strict['audio_identity'].get('audio_sha256')
            or not strict['audio_identity'].get('audio_sha256')
            or not acoustic.get('identity', {}).get('sha256')
            or acoustic.get('source_timing_kind') not in {'native_recognition_word', 'forced_alignment_estimate'}):
        raise ValueError('Display adjustment evidence must bind the exact source, audio, language and timing artifact')
    words = acoustic.get('words')
    if not isinstance(words, list):
        raise ValueError('Explicit native source word records are required')
    identities, previous_end = {}, 0
    for word in words:
        if not isinstance(word, dict):
            raise ValueError('Native source word evidence must contain explicit records')
        word_id = word.get('word_id')
        if (not isinstance(word_id, int) or isinstance(word_id, bool) or word_id in identities
                or not isinstance(word.get('flags', []), list)
                or any(not isinstance(flag, str) for flag in word.get('flags', []))):
            raise ValueError('Source word identities and flags must be explicit and unique')
        identities[word_id] = word
        span = word.get('canonical_char_span')
        if span is not None:
            if (not isinstance(span, list) or len(span) != 2
                    or any(not isinstance(n, int) or isinstance(n, bool) for n in span)
                    or not previous_end <= span[0] < span[1] <= len(canonical)
                    or word.get('source_text') != canonical[slice(*span)]):
                raise ValueError('Native source word text or original character ownership changed')
            previous_end = span[1]
    for unit in strict['units']:
        for cue in unit['draft_cues']:
            timing = cue['timing']
            if timing['status'] != 'provisional_source_cue':
                continue
            if (timing.get('source_timing_kind') != acoustic['source_timing_kind']
                    or timing.get('acoustic_artifact_identity', {}).get('sha256') != acoustic['identity']['sha256']
                    or timing.get('proposed_source_bounds') != {
                        key: timing[key] for key in ('start_seconds', 'end_seconds')}
                    or not _bounds(timing, duration)):
                raise ValueError('Strict cue must retain the exact original acoustic interval and artifact identity')
            saved = timing.get('native_source_word_records')
            if (not isinstance(saved, list) or not saved
                    or [w.get('word_id') for w in saved] != timing.get('source_word_ids')
                    or any(identities.get(w.get('word_id')) != w for w in saved)
                    or timing.get('source_word_timestamps') != saved):
                raise ValueError('Strict cue native evidence differs from the supplied immutable word records')
    return words, float(duration)


def _neighbor_limits(timing: dict, words: list[dict], duration: float) -> dict:
    """Even flagged finite estimates constrain extension; they do not prove quiet."""
    start, end = timing['start_seconds'], timing['end_seconds']
    owned = set(timing['source_word_ids'])
    outside = [w for w in words if w['word_id'] not in owned and _bounds(w, duration)]
    previous = [w for w in outside if w['end_seconds'] <= start]
    following = [w for w in outside if w['start_seconds'] >= end]
    overlaps = [w for w in outside if w['start_seconds'] < end and start < w['end_seconds']]
    left = max(previous, key=lambda w: (w['end_seconds'], w['word_id']), default=None)
    right = min(following, key=lambda w: (w['start_seconds'], w['word_id']), default=None)

    def evidence(word: dict | None, edge: str) -> dict:
        if word is None:
            return {'kind': 'known_clip_boundary', 'seconds': 0.0 if edge == 'left' else duration}
        return {'kind': 'neighbor_source_word_estimate', 'word_id': word['word_id'],
                'seconds': word['end_seconds'] if edge == 'left' else word['start_seconds'],
                'reliable_for_policy': bool(word.get('canonical_char_span'))
                    and not [f for f in word.get('flags', []) if f != 'disputed_wording'],
                'native_flags': copy.deepcopy(word.get('flags', []))}

    return {'left': evidence(left, 'left'), 'right': evidence(right, 'right'),
            'existing_unowned_overlap_word_ids': [w['word_id'] for w in overlaps],
            'unusable_native_bound_word_ids': [w['word_id'] for w in words if not _bounds(w, duration)]}


def optimize_display_intervals(strict: dict, acoustic: dict, *, configuration: dict | None = None) -> dict:
    """Copy a strict multilingual acoustic draft and add bounded display intervals.

    Desired duration uses the saved formatting profile. Post-extension is used
    first, then pre-extension. Each original display gap is shared at its fixed
    midpoint with a half minimum-gap reserve, so choices cannot depend on loop
    order. A foreign native estimate bounds extension even when it is flagged.
    All extension remains uncertain: no unaligned audio is classified as silence.
    """
    config = _configuration(configuration)
    words, duration = _validate_evidence(strict, acoustic)
    result = copy.deepcopy(strict)
    formatting = copy.deepcopy(strict['formatting_configuration'])
    original = [cue for unit in strict['units'] for cue in unit['draft_cues']
                if cue['timing']['status'] == 'provisional_source_cue']
    copied = [cue for unit in result['units'] for cue in unit['draft_cues']
              if cue['timing']['status'] == 'provisional_source_cue']
    adjustments = []
    for index, (old, cue) in enumerate(zip(original, copied, strict=True)):
        timing, native = cue['timing'], old['timing']
        start, end = native['start_seconds'], native['end_seconds']
        before = old['display']['diagnostics']
        desired = max(formatting['min_duration_seconds'], before['cps_character_count'] / formatting['preferred_cps'])
        desired = min(formatting['max_duration_seconds'], desired)
        need = max(0.0, desired - (end - start))
        evidence = _neighbor_limits(native, words, duration)
        left = max(0.0, evidence['left']['seconds'], start - config['max_pre_extension_seconds'])
        right = min(duration, evidence['right']['seconds'], end + config['max_post_extension_seconds'])
        previous_cue = original[index - 1] if index else None
        following_cue = original[index + 1] if index + 1 < len(original) else None
        neighbor_display = {}
        if previous_cue:
            previous_end = previous_cue['timing']['end_seconds']
            available_gap = max(0.0, start - previous_end - formatting['min_gap_seconds'])
            left = max(left, start - available_gap / 2.0)
            neighbor_display['previous'] = {'cue_id': previous_cue['cue_id'], 'original_end_seconds': previous_end,
                                            'extension_limit_seconds': start - available_gap / 2.0}
        if following_cue:
            next_start = following_cue['timing']['start_seconds']
            available_gap = max(0.0, next_start - end - formatting['min_gap_seconds'])
            right = min(right, end + available_gap / 2.0)
            neighbor_display['next'] = {'cue_id': following_cue['cue_id'], 'original_start_seconds': next_start,
                                        'extension_limit_seconds': end + available_gap / 2.0}
        if evidence['existing_unowned_overlap_word_ids']:
            left, right = start, end
        post = min(need, max(0.0, right - end))
        pre = min(max(0.0, need - post), max(0.0, start - left))
        timing['immutable_acoustic_bounds'] = {key: native[key] for key in ('start_seconds', 'end_seconds')}
        timing['start_seconds'], timing['end_seconds'] = start - pre, end + post
        timing['display_bounds'] = {key: timing[key] for key in ('start_seconds', 'end_seconds')}
        cue['display'] = format_target_phrase(cue['text'], configuration=formatting,
                                             duration_seconds=timing['end_seconds'] - timing['start_seconds'])
        if restore_display(cue['display']) != cue['text']:
            raise AssertionError('Display extension must preserve every original target character')
        adjustment = {'cue_id': cue['cue_id'], 'unit_id': cue['unit_id'],
            'status': 'extended' if pre or post else 'unchanged',
            'original_acoustic_bounds': copy.deepcopy(timing['immutable_acoustic_bounds']),
            'draft_display_bounds': copy.deepcopy(timing['display_bounds']),
            'pre_extension_seconds': pre, 'post_extension_seconds': post,
            'desired_duration_seconds': desired, 'source_timing_kind': native['source_timing_kind'],
            'source_artifact_identity': copy.deepcopy(acoustic['identity']),
            'neighbor_source_evidence': evidence, 'neighbor_display_constraints': neighbor_display,
            'native_records_modified': False, 'target_content_modified': False,
            'remaining_unsatisfied_constraints': copy.deepcopy(cue['display']['diagnostics']['unsatisfied_constraints']),
            'before_diagnostics': copy.deepcopy(before), 'after_diagnostics': copy.deepcopy(cue['display']['diagnostics']),
            'uncertainty': ['A gap between native estimates does not establish silence or absence of other speech',
                            'Display extension does not improve or verify acoustic alignment or translation accuracy']}
        cue['display_adjustment'] = adjustment
        if pre or post:
            timing['uncertainty'].extend(adjustment['uncertainty'])
        adjustments.append(copy.deepcopy(adjustment))
    counts, previous_end = Counter(), None
    for unit in result['units']:
        for cue in unit['draft_cues']:
            timed = cue['timing']['status'] == 'provisional_source_cue'
            counts.update(cue['display']['diagnostics']['flags'])
            counts['timed_cues' if timed else 'unresolved_cues'] += 1
            gap = cue['timing']['start_seconds'] - previous_end if timed and previous_end is not None else None
            cue['inter_cue_gap'] = {'seconds': gap, 'interpretation': 'Display interval gap, never inferred acoustic silence',
                                  'below_provisional_minimum': gap < formatting['min_gap_seconds'] if gap is not None else None}
            if timed:
                previous_end = cue['timing']['end_seconds']
    result['diagnostics'] = dict(sorted(counts.items()))
    result['version'] = VERSION
    result['method'] = 'hierarchical_source_acoustic_bounded_display'
    result['policy'] = {**copy.deepcopy(strict['policy']), 'display_version': VERSION,
                        'display_retiming': True, 'native_acoustic_retiming': False,
                        'source_gaps_are_silence': False, 'proportional_allocation': False}
    result['display_adjustment'] = {'version': VERSION, 'configuration': config,
        'strict_reconstruction_id': strict['reconstruction_id'],
        'acoustic_identity': copy.deepcopy(acoustic['identity']),
        'adjusted_cue_count': sum(row['status'] == 'extended' for row in adjustments),
        'total_pre_extension_seconds': sum(row['pre_extension_seconds'] for row in adjustments),
        'total_post_extension_seconds': sum(row['post_extension_seconds'] for row in adjustments),
        'coverage_changed': False, 'adjustments': adjustments}
    result.pop('reconstruction_id', None)
    result['reconstruction_id'] = _digest(result)
    # Final serialization validation independently enforces exact coverage and
    # chronological nonoverlapping intervals after all simultaneous decisions.
    export_draft_srt(result)
    return result
