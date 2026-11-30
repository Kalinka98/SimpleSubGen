"""Separate experimental phrase timing policies; no inference or reference lookup.

Source subtitle display edges and supplied-text forced acoustic alignment remain
distinct conditions. Exact target ownership and all unresolved text survive.
"""
from __future__ import annotations

import copy
import hashlib
import math
from collections import Counter

from .subtitle_formatting import format_target_phrase, restore_display
from .subtitle_reconstruction import _digest
from .hierarchical_alignment import CONFIGURATION, CONFIGURATION_SHA256, VERSION as PHRASE_VERSION, _digest as _phrase_digest

VERSION = 'hierarchical-subtitle-timing-v2'
MULTILINGUAL_VERSION = 'hierarchical-subtitle-timing-multilingual-v1'
MULTILINGUAL_CONTRACT = 'multilingual-v2'
MULTILINGUAL_ROUTES = {('it', 'en'), ('it', 'bg'), ('en', 'bg'), ('bg', 'en')}
READABILITY_JOIN = {'max_adjacent_timing_cues': 3, 'max_source_interval_gap_seconds': 0.25,
                    'selection': 'strictly_reduce_readability_violations_then_fewer_joins'}
POLICIES = ('source_display', 'source_acoustic')


def _overlap(a: list[int], b: list[int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _valid_bounds(start, end, duration: float | None) -> bool:
    return (all(isinstance(n, (int, float)) and not isinstance(n, bool) and math.isfinite(n)
                for n in (start, end)) and 0 <= start < end
            and (duration is None or end <= duration))


def _display_timing(unit: dict, region: dict, duration: float | None) -> dict:
    span = region['source_canonical_char_span']
    records = [r for r in unit['source_records'] if _overlap(span, r['canonical_char_span'])]
    reasons = []
    if not records:
        reasons.append('No original source display cue covers the supported phrase')
    for record in records:
        timing = record.get('timing') or {}
        if (record.get('timing_kind') != 'subtitle_cue' or not record.get('navigation_eligible')
                or not record.get('valid_temporal_bounds')
                or not (record.get('source_provenance_validation') or {}).get('valid')):
            reasons.append('Original source display timing is not provenance-consistent')
        if record.get('clipped_source_record'):
            reasons.append('Clipped original source cue cannot supply a complete phrase display interval')
        if not _valid_bounds(timing.get('start_seconds'), timing.get('end_seconds'), duration):
            reasons.append('Source display bounds are invalid or outside the original clip')
    offset = unit['owned_source_char_span'][0]
    if any(char.isalnum() and span[0] <= i + offset < span[1]
           and not any(r['canonical_char_span'][0] <= i + offset < r['canonical_char_span'][1] for r in records)
           for i, char in enumerate(unit['source_text'])):
        reasons.append('Lexical source text lacks original display-cue provenance')
    bounds = [(r['timing'].get('start_seconds'), r['timing'].get('end_seconds')) for r in records]
    valid = [(a, b) for a, b in bounds if _valid_bounds(a, b, duration)]
    if any(b[0] < a[0] or b[1] < a[1] for a, b in zip(valid, valid[1:])):
        reasons.append('Original source display cue bounds are nonmonotonic inside the phrase')
    return _timing(valid, reasons, 'subtitle_cue', [r['record_id'] for r in records], [],
                   ['Whole original English subtitle display edges, not measured acoustic boundaries'],
                   source_span=span)


def _asr_group_fragment(record: dict, unit: dict) -> bool:
    """Recognize only a proven partition of a saved ASR segment at group edges."""
    original = record.get('original_record')
    saved = record.get('saved_source_span') or {}
    part = saved.get('recognition_char_span')
    span, owned = record.get('canonical_char_span'), unit['owned_source_char_span']
    if (not isinstance(original, dict) or not isinstance(original.get('text'), str)
            or not (record.get('source_provenance_validation') or {}).get('valid')
            or not isinstance(part, list) or len(part) != 2
            or any(not isinstance(n, int) or isinstance(n, bool) for n in part)
            or not 0 <= part[0] < part[1] <= len(original['text'])
            or not isinstance(span, list) or len(span) != 2
            or record.get('text') != original['text'][slice(*part)]):
        return False
    return (part != [0, len(original['text'])]
            and (part[0] == 0 or span[0] == owned[0])
            and (part[1] == len(original['text']) or span[1] == owned[1]))


def _acoustic_timing(unit: dict, region: dict, duration: float | None, acoustic: dict, *,
                     source_timing_kind: str = 'forced_alignment_estimate',
                     allow_asr_ownership_fragments: bool = False) -> dict:
    span = region['source_canonical_char_span']
    words = [w for w in acoustic['words'] if w.get('canonical_char_span')
             and _overlap(span, w['canonical_char_span'])]
    reasons, warnings, valid, fragments = [], [], [], []
    for record in unit['source_records']:
        if _overlap(span, record['canonical_char_span']) and record.get('clipped_source_record'):
            if allow_asr_ownership_fragments and _asr_group_fragment(record, unit):
                fragments.append(record['record_id'])
                warnings.append('ASR segment is partitioned at an exact owned group boundary; native word bounds supply timing, not unsplit segment edges')
            else:
                reasons.append('Clipped source wording remains unresolved despite a forced-alignment estimate')
    text = unit['source_text']
    offset = unit['owned_source_char_span'][0]
    # Validate lexical boundaries explicitly. Interior unmatched/zero words remain
    # uncertainty inside an enclosing phrase rather than acquiring invented times.
    lexical = [i + offset for i, c in enumerate(text) if c.isalnum() and span[0] <= i + offset < span[1]]
    for word in words:
        a, b = word['canonical_char_span']
        if a < span[0] or b > span[1]:
            warnings.append('A native aligned word crosses an orthographic phrase boundary; its whole interval is retained')
        blocked_flags = [flag for flag in word.get('flags', []) if flag != 'disputed_wording']
        if _valid_bounds(word.get('start_seconds'), word.get('end_seconds'), duration) and not blocked_flags:
            valid.append(word)
        else:
            warnings.append('Zero-duration, suspicious or invalid native word interval retained without repair')
            warnings.extend('Native interval warning: ' + flag for flag in blocked_flags)
    for boundary in ([lexical[0], lexical[-1]] if lexical else []):
        if not any(w['canonical_char_span'][0] <= boundary < w['canonical_char_span'][1] for w in valid):
            reasons.append('A lexical source phrase boundary has no valid native acoustic estimate')
    covered = {p for w in valid for p in range(max(span[0], w['canonical_char_span'][0]),
                                             min(span[1], w['canonical_char_span'][1]))}
    if any(p not in covered for p in lexical):
        warnings.append('Interior source characters lack valid acoustic word coverage; enclosing bounds are provisional')
    if not words or not lexical:
        reasons.append('No mapped lexical source words support this phrase')
    bounds = [(w['start_seconds'], w['end_seconds']) for w in valid]
    if any(b[0] < a[0] or b[1] < a[1] for a, b in zip(bounds, bounds[1:])):
        reasons.append('Native source word bounds reverse temporal order inside the phrase')
    result = _timing(bounds, reasons, source_timing_kind, [],
                     [w['word_id'] for w in words], warnings, source_span=span)
    result['native_source_word_records'] = copy.deepcopy(words)
    result['source_word_timestamps'] = copy.deepcopy(words)
    result['acoustic_artifact_identity'] = copy.deepcopy(acoustic['identity'])
    if allow_asr_ownership_fragments:
        result['asr_group_fragment_source_record_ids'] = fragments
    return result


def _timing(bounds: list, reasons: list[str], kind: str, record_ids: list,
            word_ids: list, warnings: list, *, source_span: list) -> dict:
    reasons = list(dict.fromkeys(reasons))
    if not bounds:
        reasons.append('No valid source interval available')
    start = min((b[0] for b in bounds), default=None)
    end = max((b[1] for b in bounds), default=None)
    return {'status': 'provisional_source_phrase' if not reasons else 'unresolved',
            'start_seconds': start if not reasons else None, 'end_seconds': end if not reasons else None,
            'proposed_source_bounds': {'start_seconds': start, 'end_seconds': end},
            'source_timing_kind': kind, 'source_record_ids': record_ids, 'source_word_ids': word_ids,
            'source_canonical_char_spans': [copy.deepcopy(source_span)],
            'target_word_timestamps': None, 'source_word_timestamps': None,
            'publication_eligible': False, 'abstention_reasons': reasons,
            'uncertainty': list(dict.fromkeys(['Correspondence and estimated source bounds do not verify translation or synchronization', *warnings]))}


def _validate_ownership(unit: dict, proposal: dict) -> None:
    if (proposal.get('version') != PHRASE_VERSION or proposal.get('configuration') != CONFIGURATION
            or proposal.get('configuration_sha256') != CONFIGURATION_SHA256
            or proposal['input_identity'].get('existing_phrase_partition_sha256') != _phrase_digest(
                {'source': unit['source_phrases'], 'target': unit['target_phrases']})):
        raise ValueError('Timing requires the exact frozen phrase policy and original phrase partition')
    if (proposal['input_identity']['unit_id'] != unit['unit_id']
            or proposal['input_identity']['owned_source_char_span'] != unit['owned_source_char_span']):
        raise ValueError('Hierarchical unit identity differs from original source ownership')
    for side in ('source', 'target'):
        digest = hashlib.sha256(unit[side + '_text'].encode()).hexdigest()
        if proposal['input_identity'].get(side + '_utf8_sha256') != digest:
            raise ValueError('Hierarchical text hash differs from the frozen source or saved translation')
        owned = []
        for region in proposal['regions']:
            a, b = region[side + '_phrase_range']
            if not (isinstance(a, int) and not isinstance(a, bool) and isinstance(b, int)
                    and not isinstance(b, bool) and 0 <= a <= b <= len(unit[side + '_phrases'])):
                raise ValueError('Invalid hierarchical phrase ownership range')
            owned.extend(range(a, b))
            expected = ''.join(p['text'] for p in unit[side + '_phrases'][a:b])
            if region[side + '_text'] != expected:
                raise ValueError('Hierarchical region text differs from exact original phrases')
            phrases = unit[side + '_phrases'][a:b]
            expected_span = [phrases[0]['char_span'][0], phrases[-1]['char_span'][1]] if phrases else None
            if (region[side + '_char_span'] != expected_span
                    or region[side + '_phrase_ids'] != [p['phrase_id'] for p in phrases]):
                raise ValueError('Hierarchical phrase IDs or character spans differ from frozen ownership')
            if side == 'source':
                expected_canonical = [unit['owned_source_char_span'][0] + n for n in expected_span] if expected_span else None
                if region['source_canonical_char_span'] != expected_canonical:
                    raise ValueError('Hierarchical canonical source offsets changed')
        if owned != list(range(len(unit[side + '_phrases']))):
            raise ValueError('Hierarchical path must own all original phrases once in order')


def _validate_acoustic(core: dict, acoustic: dict) -> None:
    canonical = core['source_document'].get('canonical_text', core['source_document'].get('text'))
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    multilingual = core.get('contract_version') == MULTILINGUAL_CONTRACT
    source_identity = acoustic.get('source_identity' if multilingual else 'frozen_english_identity', {})
    if multilingual and (acoustic.get('source_language') != core['source_language']
            or acoustic.get('source_timing_kind') not in {'native_recognition_word', 'forced_alignment_estimate'}):
        raise ValueError('Multilingual acoustic evidence requires explicit source language and native timing provenance')
    if (acoustic.get('canonical_text') != canonical or acoustic.get('canonical_text_sha256') != digest
            or source_identity.get('sha256') != core['frozen_units_document']['transcript_sha256']
            or acoustic.get('audio_identity', {}).get('sha256') != (core.get('audio_identity') or {}).get('audio_sha256')
            or not (core.get('audio_identity') or {}).get('audio_sha256') or not acoustic.get('identity', {}).get('sha256')):
        wording = 'source' if multilingual else 'English'
        raise ValueError(f'Acoustic estimates must bind the exact frozen {wording} bytes, canonical text and audio')
    seen, previous_end = set(), 0
    for word in acoustic['words']:
        if (not isinstance(word.get('word_id'), int) or isinstance(word['word_id'], bool)
                or word['word_id'] in seen or not isinstance(word.get('flags', []), list)
                or any(not isinstance(flag, str) for flag in word.get('flags', []))):
            raise ValueError('Native acoustic word identities and flags must remain explicit and unique')
        seen.add(word['word_id'])
        span = word.get('canonical_char_span')
        if span is not None:
            if (not isinstance(span, list) or len(span) != 2
                    or any(not isinstance(n, int) or isinstance(n, bool) for n in span)
                    or not previous_end <= span[0] < span[1] <= len(canonical)
                    or word.get('source_text') != canonical[slice(*span)]):
                raise ValueError('Native word text and original canonical character spans differ')
            previous_end = span[1]


def _join_cues(cues: list[dict], *, kind: str, reason: str) -> dict:
    """Enclose already supported neighbors; preserve every native interval."""
    joined = copy.deepcopy(cues[0])
    joined['text'] = ''.join(cue['text'] for cue in cues)
    joined['translation_char_span'][1] = cues[-1]['translation_char_span'][1]
    for key in ('correspondence_ids', 'target_phrase_ids'):
        joined[key] = [value for cue in cues for value in cue[key]]
    timing = joined['timing']
    for key in ('source_record_ids', 'source_word_ids', 'source_canonical_char_spans', 'uncertainty'):
        timing[key] = []
        for cue in cues:
            for value in cue['timing'][key]:
                if value not in timing[key]:
                    timing[key].append(copy.deepcopy(value))
    timing['start_seconds'] = min(cue['timing']['start_seconds'] for cue in cues)
    timing['end_seconds'] = max(cue['timing']['end_seconds'] for cue in cues)
    timing['proposed_source_bounds'] = {k: timing[k] for k in ('start_seconds', 'end_seconds')}
    timing['uncertainty'].append(reason)
    if 'native_source_word_records' in timing:
        native, seen = [], set()
        for cue in cues:
            for word in cue['timing'].get('native_source_word_records', []):
                if word['word_id'] not in seen:
                    native.append(copy.deepcopy(word))
                    seen.add(word['word_id'])
        timing['native_source_word_records'] = native
        timing['source_word_timestamps'] = copy.deepcopy(native)
    if any('asr_group_fragment_source_record_ids' in cue['timing'] for cue in cues):
        timing['asr_group_fragment_source_record_ids'] = list(dict.fromkeys(
            value for cue in cues for value in cue['timing'].get('asr_group_fragment_source_record_ids', [])))
    joined['component_cue_ids'] = [value for cue in cues for value in cue.get('component_cue_ids', [cue['cue_id']])]
    joined['timing_joins'] = [copy.deepcopy(row) for cue in cues for row in cue.get('timing_joins', [])]
    joined['timing_joins'].append({'kind': kind, 'reason': reason,
        'input_cue_ids': [cue['cue_id'] for cue in cues],
        'original_intervals': [{k: cue['timing'][k] for k in ('start_seconds', 'end_seconds')} for cue in cues],
        'enclosing_interval': copy.deepcopy(timing['proposed_source_bounds']),
        'native_intervals_modified': False})
    return joined


def _merge_shared_evidence(cues: list[dict]) -> list[dict]:
    result = []
    for cue in cues:
        current = cue['timing']
        if result:
            previous = result[-1]['timing']
            shared = (set(current['source_record_ids']) & set(previous['source_record_ids'])
                      or set(current['source_word_ids']) & set(previous['source_word_ids']))
            if (current['status'] == previous['status'] == 'provisional_source_phrase' and shared
                    and result[-1]['translation_char_span'][1] == cue['translation_char_span'][0]):
                result[-1] = _join_cues([result[-1], cue], kind='shared_exact_source_evidence',
                    reason='Neighboring target phrases share exact source timing evidence and are displayed together')
                continue
        result.append(copy.deepcopy(cue))
    return result


def _readability_penalty(cue: dict, configuration: dict) -> tuple[int, int, int, int]:
    duration = cue['timing']['end_seconds'] - cue['timing']['start_seconds']
    d = format_target_phrase(cue['text'], configuration=configuration, duration_seconds=duration)['diagnostics']
    # Orthographic evidence only, never an inferred speaker or acoustic boundary.
    fragment = cue['text'].rstrip().endswith((',', ':', ';', '...', '…', '—', '–'))
    return (int(bool(d['overflow_lines'])), int('reading_speed_above_warning' in d['flags']),
            int(d['duration_status'] != 'within_provisional_range'), int(fragment))


def _merge_readability(cues: list[dict], configuration: dict) -> list[dict]:
    """Bounded joins only; never split or stretch uncertain timing evidence.

    A fixed left-to-right pass considers at most three original timing cues.
    It cannot cross unresolved text, ownership gaps, unit boundaries, reversed
    intervals or a source-interval gap above 250 ms. Existing long/fast cues
    remain explicit violations if no defensible join improves their profile.
    """
    result, index = [], 0
    while index < len(cues):
        first = cues[index]
        if first['timing']['status'] != 'provisional_source_phrase':
            result.append(copy.deepcopy(first))
            index += 1
            continue
        candidates = []
        for size in range(2, READABILITY_JOIN['max_adjacent_timing_cues'] + 1):
            group = cues[index:index + size]
            if len(group) != size or any(c['timing']['status'] != 'provisional_source_phrase' for c in group):
                break
            if any(a['translation_char_span'][1] != b['translation_char_span'][0]
                   or not 0 <= b['timing']['start_seconds'] - a['timing']['end_seconds']
                            <= READABILITY_JOIN['max_source_interval_gap_seconds']
                   for a, b in zip(group, group[1:])):
                break
            duration = group[-1]['timing']['end_seconds'] - first['timing']['start_seconds']
            if duration > configuration['max_duration_seconds']:
                break
            joined = _join_cues(group, kind='bounded_readability',
                reason='Adjacent supported phrases use an enclosing source interval to reduce readability violations; no native interval was changed')
            before = tuple(sum(values) for values in zip(*(_readability_penalty(c, configuration) for c in group)))
            after = _readability_penalty(joined, configuration)
            # Do not trade an extra overflow, high-speed or duration violation
            # for another improvement, or join already satisfactory neighbors.
            improvement = sum(before) - sum(after)
            if after[0] == 0 and all(b <= a for a, b in zip(before, after)) and improvement > 0:
                candidates.append((-improvement, size, joined))
        if candidates:
            _, size, chosen = min(candidates, key=lambda row: row[:2])
            result.append(chosen)
            index += size
        else:
            result.append(copy.deepcopy(first))
            index += 1
    return result


def reconstruct_hierarchical(core: dict, proposals: list[dict], *, policy: str,
                             acoustic: dict | None = None, formatting_configuration: dict | None = None) -> dict:
    if policy not in POLICIES:
        raise ValueError('Select the separately versioned display or acoustic policy explicitly')
    contract = core.get('contract_version')
    multilingual = contract == MULTILINGUAL_CONTRACT
    if contract is not None and not multilingual:
        raise ValueError('Unknown subtitle reconstruction language contract')
    if (core.get('kind') != 'subtitle_reconstruction'
            or (multilingual and (core.get('source_language'), core.get('language')) not in MULTILINGUAL_ROUTES)
            or (not multilingual and (core.get('source_language'), core.get('language')) != ('en', 'bg'))):
        wording = 'supported multilingual' if multilingual else 'English-to-Bulgarian'
        raise ValueError(f'An explicitly bound {wording} reconstruction core is required')
    if multilingual:
        from .multilingual_contract import validate_source
        if validate_source(core['source_document']) != core['source_language']:
            raise ValueError('Multilingual timing requires the unchanged media-derived ASR source document')
    if [p['input_identity']['unit_id'] for p in proposals] != [u['unit_id'] for u in core['units']]:
        raise ValueError('Every exact source unit must have one hierarchical proposal')
    if policy == 'source_acoustic' and (not acoustic or not isinstance(acoustic.get('words'), list)):
        raise ValueError('Acoustic policy requires an explicitly identity-bound native word artifact')
    if policy == 'source_acoustic':
        _validate_acoustic(core, acoustic)
    duration = (core.get('audio_identity') or {}).get('clip_duration_seconds')
    configuration = format_target_phrase('', configuration=formatting_configuration)['configuration']
    units = []
    for unit, proposal in zip(core['units'], proposals, strict=True):
        _validate_ownership(unit, proposal)
        cues = []
        for region in proposal['regions']:
            if not region['target_phrase_ids']:
                continue
            reasons = []
            if region['kind'] != 'supported_correspondence':
                reasons.append('Entire unsupported target phrase remains a target-only correspondence gap')
            if region.get('ambiguous_in_retained_paths'):
                reasons.append('A retained low-margin alternative changes this phrase correspondence')
            if reasons:
                timing = _timing([], reasons, 'unresolved', [], [], [],
                                 source_span=region['source_canonical_char_span'] or [])
            else:
                timing = (_display_timing(unit, region, duration) if policy == 'source_display'
                          else _acoustic_timing(unit, region, duration, acoustic,
                              source_timing_kind=acoustic['source_timing_kind'] if multilingual else 'forced_alignment_estimate',
                              allow_asr_ownership_fragments=multilingual))
            cues.append({'cue_id': region['region_id'] + ':draft', 'unit_id': unit['unit_id'],
                         'translation_char_span': copy.deepcopy(region['target_char_span']),
                         'text': region['target_text'], 'target_phrase_ids': region['target_phrase_ids'],
                         'correspondence_ids': [region['region_id']], 'timing': timing,
                         'publication_eligible': False})
        units.append({**copy.deepcopy(unit), 'hierarchical_correspondence': copy.deepcopy(proposal),
                      'draft_cues': _merge_readability(_merge_shared_evidence(cues), configuration)})
    timed_candidates = [c for u in units for c in u['draft_cues'] if c['timing']['status'] == 'provisional_source_phrase']
    conflicts = set()
    for i, left in enumerate(timed_candidates):
        for j in range(i + 1, len(timed_candidates)):
            if timed_candidates[j]['timing']['start_seconds'] < left['timing']['end_seconds']:
                conflicts.update((i, j))
    for i in sorted(conflicts):
        timing = timed_candidates[i]['timing']
        timing.update(status='unresolved', start_seconds=None, end_seconds=None)
        timing['abstention_reasons'].append('Distinct phrase timing intervals overlap or reverse target order; no arbitrary retiming')
    counts, unresolved = Counter(), []
    total = timed = 0
    previous_end = None
    for unit in units:
        cursor = 0
        for cue in unit['draft_cues']:
            a, b = cue['translation_char_span']
            if a != cursor or cue['text'] != unit['target_text'][a:b]:
                raise ValueError('New timing policy must retain every exact target character once in order')
            cursor = b
            timing = cue['timing']
            available = timing['status'] == 'provisional_source_phrase'
            # Reuse the existing checked SRT serializer without changing Phase 4.1.
            if available:
                timing['status'] = 'provisional_source_cue'
            seconds = timing['end_seconds'] - timing['start_seconds'] if available else None
            cue['display'] = format_target_phrase(cue['text'], configuration=configuration, duration_seconds=seconds)
            if restore_display(cue['display']) != cue['text']:
                raise AssertionError('Display formatting lost original translation content')
            counts.update(cue['display']['diagnostics']['flags'])
            counts['timed_cues' if available else 'unresolved_cues'] += 1
            gap = timing['start_seconds'] - previous_end if available and previous_end is not None else None
            cue['inter_cue_gap'] = {'seconds': gap, 'interpretation': 'Display interval gap, never inferred acoustic silence',
                                    'below_provisional_minimum': gap < configuration['min_gap_seconds'] if gap is not None else None}
            previous_end = timing['end_seconds'] if available else None
            total += len(cue['text'])
            if available:
                timed += len(cue['text'])
            else:
                unresolved.append({'unit_id': unit['unit_id'], 'cue_id': cue['cue_id'],
                                   'translation_char_span': [a, b], 'text': cue['text'],
                                   'abstention_reasons': timing['abstention_reasons']})
        if cursor != len(unit['target_text']):
            raise ValueError('Target text remains unowned')
    result = {'schema_version': 1, 'kind': 'aligned_subtitle_reconstruction', 'version': VERSION,
              'method': 'hierarchical_' + policy, 'core_reconstruction_id': core['reconstruction_id'],
              'translation_identity': copy.deepcopy(core['translation_identity']),
              'audio_identity': copy.deepcopy(core.get('audio_identity')), 'units': units,
              'formatting_configuration': configuration, 'diagnostics': dict(sorted(counts.items())),
              'unresolved_content': unresolved,
              'content_coverage': {'target_characters': total, 'timed_characters': timed,
                   'unresolved_characters': total - timed, 'exactly_once_in_original_order': True,
                   'missing_characters': 0, 'duplicated_characters': 0,
                   'timed_fraction': timed / total if total else None,
                   'status': 'complete_timed_draft' if total and total == timed else 'partial_inspectable_draft' if timed else 'unresolved_only'},
              'timing_diagnostics': {'conflicting_candidates_withdrawn': len(conflicts), 'exported_overlap_count': 0,
                                     'exported_nonmonotonic_count': 0},
              'publication_eligible': False, 'evaluation_references_or_judgments_used': False,
              'target_word_timestamps': None,
              'policy': {'version': VERSION, 'timing_condition': policy,
                         'whole_phrase_support_suffices_without_all_target_word_links': True,
                         'ambiguous_retained_paths': 'abstain', 'unlinked_whole_target_phrases': 'abstain',
                         'combination': 'shared exact source evidence followed by bounded readability joins of adjacent supported phrases',
                         'readability_joins': copy.deepcopy(READABILITY_JOIN),
                         'retiming': False, 'proportional_allocation': False}}
    if multilingual:
        result.update(contract_version=MULTILINGUAL_CONTRACT, version=MULTILINGUAL_VERSION,
                      source_language=core['source_language'], language=core['language'],
                      source_identity={'sha256': core['frozen_units_document']['transcript_sha256']},
                      canonical_source_sha256=hashlib.sha256(core['source_document']['canonical_text'].encode()).hexdigest())
        result['policy']['version'] = MULTILINGUAL_VERSION
    result['reconstruction_id'] = _digest(result)
    return result
