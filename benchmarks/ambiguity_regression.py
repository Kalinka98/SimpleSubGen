"""CPU-only regression of a separately versioned ambiguity timing policy.

Reconstruction accepts saved recognition/translation/timing evidence only. The
optional phrase-prediction export is evaluation preparation; judgments never
enter the reconstruction function or its input contract.
"""

from __future__ import annotations

import copy
import argparse
import resource
import time
from pathlib import Path

from .alignment_pilot import SCENES, _directory, _manifest, _read_report
from .artifacts import file_identity, read_json, sha256_file, utc_now, write_json, write_text
from .phrase_pilot import _acoustic_inputs, _phrase_inputs, _summary, _verified

STRICT_CONDITION = 'hierarchical_source_acoustic'
NEW_CONDITION = 'ambiguity_aware_source_acoustic'
REFINEMENT_CONDITION = 'saved_anchor_refinement_source_acoustic'


def _output_root(output_root: Path, inputs: list[Path]) -> Path:
    root = output_root.resolve()
    allowed = Path('data/benchmarks/phase51-20261130').resolve()
    if not root.is_relative_to(allowed) or any(root.is_relative_to(p.parent) for p in inputs):
        raise ValueError('Choose fresh Phase 5.1 storage outside all immutable input directories')
    return root


def _saved_scenes(report_path: Path, acoustic_index_path: Path) -> tuple[dict, dict, list[dict]]:
    from .subtitle_reconstruction import reconstruct_translation

    report = _read_report(report_path, 'hierarchical_subtitle_pilot')
    if report.get('acoustic_index', {}).get('sha256') != sha256_file(acoustic_index_path):
        raise ValueError('Regression must use the strict control\'s exact acoustic index')
    _verified(acoustic_index_path, report['acoustic_index'])
    _, acoustics = _acoustic_inputs(acoustic_index_path)
    rows = [r for r in report['scenes'] if r.get('condition') == STRICT_CONDITION]
    if len(rows) != len(SCENES) or {r['sample_id'] for r in rows} != set(SCENES):
        raise ValueError('Exactly one saved strict acoustic condition per approved development scene is required')
    scenes = []
    for sample in SCENES:
        row = next(r for r in rows if r['sample_id'] == sample)
        _verified(Path(row['evidence']['path']), row['evidence'])
        scene = read_json(row['evidence']['path'])
        if scene.get('sample_id') != sample or scene.get('condition') != STRICT_CONDITION:
            raise ValueError('Saved strict scene identity differs from the explicitly bound scene')
        binding = scene['binding']
        for key in ('candidate', 'transcript', 'frozen_units'):
            _verified(Path(binding[key]['path']), binding[key])
        core = reconstruct_translation(
            read_json(binding['candidate']['path']), read_json(binding['frozen_units']['path']),
            read_json(binding['transcript']['path']), translation_identity=binding['candidate'],
            audio_identity=binding['english_lineage']['input_identity'])
        strict = scene['reconstruction']
        if (strict.get('translation_identity') != core['translation_identity']
                or strict.get('audio_identity') != core['audio_identity']
                or strict.get('core_reconstruction_id') != core['reconstruction_id']
                or len(strict['units']) != len(core['units'])):
            raise ValueError('Saved strict control differs from its exact source/candidate/audio binding')
        for saved, original in zip(strict['units'], core['units'], strict=True):
            for key in ('unit_id', 'source_text', 'target_text', 'owned_source_char_span',
                        'source_phrases', 'target_phrases', 'raw_output'):
                if saved.get(key) != original.get(key):
                    raise ValueError('Saved strict unit text, ownership, phrases or raw evidence changed')
        if scene.get('acoustic_artifact') != acoustics[sample]['identity']:
            raise ValueError('Saved strict scene must bind the exact acoustic artifact')
        scenes.append({'sample_id': sample, 'row': row, 'scene': scene})
    return report, acoustics, scenes


def _timing_order(draft: dict) -> dict:
    cues = [c for u in draft['units'] for c in u['draft_cues']
            if c['timing']['status'] == 'provisional_source_cue']
    previous_start = previous_end = None
    overlaps = reversals = 0
    for cue in cues:
        timing = cue['timing']
        if previous_end is not None:
            overlaps += timing['start_seconds'] < previous_end
            reversals += timing['start_seconds'] < previous_start
        previous_start, previous_end = timing['start_seconds'], timing['end_seconds']
    return {'overlapping_adjacent_timed_cues': overlaps, 'nonmonotonic_timed_cues': reversals,
            'target_word_timestamps': draft.get('target_word_timestamps'),
            'native_source_timing_changed': False}


def _validate_preservation(strict: dict, candidate: dict, acoustic: dict) -> None:
    """Independently check that timing proposals did not alter their evidence."""
    for key in ('translation_identity', 'audio_identity', 'core_reconstruction_id'):
        if candidate.get(key) != strict.get(key):
            raise ValueError('Timing refinement changed an exact immutable input identity')
    if len(strict['units']) != len(candidate['units']):
        raise ValueError('Timing refinement changed source ownership')
    native = {word['word_id']: word for word in acoustic['words']}
    for original, unit in zip(strict['units'], candidate['units'], strict=True):
        for key in ('unit_id', 'owned_source_char_span', 'source_text', 'target_text', 'raw_output',
                    'source_phrases', 'target_phrases', 'original_translation_unit',
                    'original_frozen_unit', 'source_records', 'hierarchical_correspondence'):
            if unit.get(key) != original.get(key):
                raise ValueError('Timing refinement changed original text, phrase paths or raw provenance')
        for cue in unit['draft_cues']:
            timing = cue['timing']
            if timing.get('target_word_timestamps') is not None:
                raise ValueError('Target word timestamps cannot be fabricated by timing refinement')
            records = timing.get('native_source_word_records')
            if (timing['status'] == 'provisional_source_cue'
                    and (not isinstance(records, list) or not records
                         or timing.get('acoustic_artifact_identity') != acoustic['identity'])):
                raise ValueError('Each new timed cue requires its exact native acoustic evidence')
            if records is None:
                continue
            if (any(record != native.get(record.get('word_id')) for record in records)
                    or timing.get('source_word_timestamps') != records
                    or [record['word_id'] for record in records] != timing.get('source_word_ids')):
                raise ValueError('Timing refinement changed native source timing evidence')


def _corpus(summaries: list[dict]) -> dict:
    result = {}
    for condition in (STRICT_CONDITION, NEW_CONDITION, REFINEMENT_CONDITION):
        rows = [r for r in summaries if r['condition'] == condition]
        total = sum(r['coverage']['target_characters'] for r in rows)
        timed = sum(r['coverage']['timed_characters'] for r in rows)
        result[condition] = {'target_characters': total, 'timed_characters': timed,
            'unresolved_characters': total - timed, 'timed_fraction': timed / total if total else None,
            **{key: sum(r[key] for r in rows) for key in ('timed_cues', 'unresolved_cues',
                'timed_line_overflows', 'timed_reading_speed_above_warning', 'timed_duration_violations')},
            'overlapping_adjacent_timed_cues': sum(r['order']['overlapping_adjacent_timed_cues'] for r in rows),
            'nonmonotonic_timed_cues': sum(r['order']['nonmonotonic_timed_cues'] for r in rows)}
    for condition in (NEW_CONDITION, REFINEMENT_CONDITION):
        result[condition]['timed_character_delta'] = (
            result[condition]['timed_characters'] - result[STRICT_CONDITION]['timed_characters'])
    return result


def create_ambiguity_regression(strict_report: Path, acoustic_index: Path, output_root: Path) -> Path:
    """Reuse all five frozen English scenes without model execution or judgments."""
    from .aligned_subtitles import export_draft_srt
    from .ambiguity_timing import reconstruct_ambiguity_aware
    from .anchor_refinement import refine_saved_anchors

    started = time.perf_counter()
    strict_report, acoustic_index = (p.resolve(strict=True) for p in (strict_report, acoustic_index))
    root = _output_root(output_root, [strict_report, acoustic_index])
    _, acoustics, scenes = _saved_scenes(strict_report, acoustic_index)
    destination = _directory(root, 'ambiguity-english-regression-')
    summaries, paired = [], []
    for saved in scenes:
        sample, scene = saved['sample_id'], saved['scene']
        strict = scene['reconstruction']
        before = _summary(strict)
        summaries.append({'sample_id': sample, 'condition': STRICT_CONDITION, **before,
            'order': _timing_order(strict), 'evidence': saved['row']['evidence'],
            'reconstruction_cpu_wall_seconds': None})
        for condition, reconstruct in ((NEW_CONDITION, reconstruct_ambiguity_aware),
                                       (REFINEMENT_CONDITION, refine_saved_anchors)):
            tick = time.perf_counter()
            candidate = reconstruct(strict, acoustics[sample])
            seconds = time.perf_counter() - tick
            _validate_preservation(strict, candidate, acoustics[sample])
            exported = export_draft_srt(candidate)
            # The unchanged exporter has a historical display-cue label. Keep
            # its value for audit and replace the experimental adapter's label.
            exported = {**exported, 'legacy_exporter_timing_basis': exported['timing_basis'],
                'timing_basis': ('saved_source_acoustic_estimates_with_bounded_display_extensions'
                    if condition == REFINEMENT_CONDITION else 'saved_source_acoustic_estimates'),
                'source_timing_kind': 'forced_alignment_estimate', 'target_word_timestamps': None}
            stem = sample + '.' + condition
            evidence_path = destination / (stem + '.json')
            srt_path, coverage_path = (destination / (stem + suffix) for suffix in ('.experimental.srt', '.coverage.json'))
            write_json(evidence_path, {'schema_version': 1, 'kind': 'ambiguity_regression_scene',
                'sample_id': sample, 'condition': condition, 'binding': scene['binding'],
                'strict_control': saved['row']['evidence'], 'acoustic_artifact': acoustics[sample]['identity'],
                'reconstruction': candidate, 'export': exported,
                'reconstruction_cpu_wall_seconds': seconds, 'new_model_execution': False})
            write_text(srt_path, exported['srt'])
            write_json(coverage_path, {'schema_version': 1, 'kind': 'ambiguity_regression_coverage',
                'sample_id': sample, 'condition': condition,
                **{k: copy.deepcopy(v) for k, v in exported.items() if k != 'srt'},
                'source_timing_basis': 'saved supplied-text forced-alignment estimates; not target word timings',
                'original_exporter_timing_basis_is_overridden': True,
                'acoustic_artifact': acoustics[sample]['identity'], 'evidence': file_identity(evidence_path),
                'srt': file_identity(srt_path)})
            after = _summary(candidate)
            summaries.append({'sample_id': sample, 'condition': condition, **after,
                'order': _timing_order(candidate), 'evidence': file_identity(evidence_path),
                'reconstruction_cpu_wall_seconds': seconds})
            paired.append({'sample_id': sample, 'condition': condition,
                'timed_character_delta': after['coverage']['timed_characters'] - before['coverage']['timed_characters'],
                'timed_cue_delta': after['timed_cues'] - before['timed_cues'],
                'line_overflow_delta': after['timed_line_overflows'] - before['timed_line_overflows'],
                'reading_speed_warning_delta': after['timed_reading_speed_above_warning'] - before['timed_reading_speed_above_warning'],
                'duration_violation_delta': after['timed_duration_violations'] - before['timed_duration_violations']})
    report = {'schema_version': 1, 'kind': 'ambiguity_english_regression', 'created_at': utc_now(),
        'strict_control_report': file_identity(strict_report), 'acoustic_index': file_identity(acoustic_index),
        'scenes': summaries, 'paired_changes': paired, 'corpus': _corpus(summaries),
        'new_model_execution': False, 'evaluation_judgments_used_in_reconstruction': False,
        'cpu_wall_seconds_before_finalization': time.perf_counter() - started,
        'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'peak_process_rss_scope': 'Linux process high-water RSS; excludes all historical model execution',
        'implementation': {name: file_identity(Path(__file__).with_name(name)) for name in
            ('ambiguity_regression.py', 'ambiguity_timing.py', 'anchor_refinement.py',
             'hierarchical_subtitles.py', 'aligned_subtitles.py')},
        'publication_eligible': False,
        'limitations': ['Character coverage does not establish semantic or synchronization accuracy.',
            'English controls use supplied-text acoustic estimates and retain their suspicious native intervals.',
            'The common-envelope condition keeps source acoustic bounds; the separate saved-anchor condition includes bounded display screening.',
            'Fine-grained correspondence judgments are a separate evaluation-only command, never reconstruction inputs.']}
    write_json(destination / 'report.json', report)
    lines = ['# English ambiguity-policy regression', '',
        'Saved English development evidence only; no models, references or phrase judgments in reconstruction.', '',
        '| Scene | Condition | Timed / total chars | Cues | >20 CPS | Duration violations |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for row in summaries:
        c = row['coverage']
        lines.append(f"| {row['sample_id']} | {row['condition']} | {c['timed_characters']} / {c['target_characters']} | "
                     f"{row['timed_cues']} | {row['timed_reading_speed_above_warning']} | {row['timed_duration_violations']} |")
    lines += ['', *['- ' + x for x in report['limitations']], '']
    write_text(destination / 'report.md', '\n'.join(lines))
    source_dir = destination / 'runtime-sources'
    source_dir.mkdir()
    for name, identity in report['implementation'].items():
        (source_dir / name).write_bytes(Path(identity['path']).read_bytes())
    _manifest(destination, {'strict_control': report['strict_control_report'], 'acoustic_index': report['acoustic_index']})
    for path in destination.rglob('*'):
        if path.is_file():
            path.chmod(0o444)
    for path in sorted(destination.rglob('*'), reverse=True):
        if path.is_dir():
            path.chmod(0o555)
    destination.chmod(0o555)
    return destination


def _accepted_predictions(unit: dict) -> tuple[list[dict], list[str]]:
    """Export coarse cue membership, without claiming all Cartesian edges true."""
    rows, partial_cues = [], []
    for cue in unit['draft_cues']:
        if cue['timing']['status'] != 'provisional_source_cue':
            continue
        source_spans = cue['timing'].get('source_canonical_char_spans', [])
        source = [i for i, phrase in enumerate(unit['source_phrases'])
                  if any(span[0] <= phrase['canonical_char_span'][0]
                         and phrase['canonical_char_span'][1] <= span[1] for span in source_spans)]
        a, b = cue['translation_char_span']
        target = [i for i, phrase in enumerate(unit['target_phrases'])
                  if a <= phrase['char_span'][0] and phrase['char_span'][1] <= b]
        if not source or not target:
            partial_cues.append(cue['cue_id'])
            continue
        if (any(p['canonical_char_span'][0] < span[1] and span[0] < p['canonical_char_span'][1]
                and i not in source for i, p in enumerate(unit['source_phrases']) for span in source_spans)
                or any(p['char_span'][0] < b and a < p['char_span'][1] and i not in target
                       for i, p in enumerate(unit['target_phrases']))):
            partial_cues.append(cue['cue_id'])
        rows.append({'source_phrase_indices': source, 'target_phrase_indices': target,
            'kind': 'supported', 'ambiguous': bool(cue.get('common_enclosing_correspondence')
                                                  or cue.get('saved_anchor_refinement'))})
    return rows, partial_cues


def create_regression_phrase_predictions(regression_report: Path, packet_path: Path, output_root: Path) -> Path:
    """Bind reconstruction outputs to an unchanged evaluation packet, no labels."""
    regression_report, packet_path = (p.resolve(strict=True) for p in (regression_report, packet_path))
    root = _output_root(output_root, [regression_report, packet_path])
    report = _read_report(regression_report, 'ambiguity_english_regression')
    packet = read_json(packet_path)
    manifest = read_json(packet_path.parent / 'input-manifest.json')
    if manifest.get('files', {}).get(packet_path.name) != sha256_file(packet_path):
        raise ValueError('Frozen phrase packet manifest mismatch')
    expected = {pair['pair_id']: pair for pair in packet['pairs']}
    if len(expected) != len(packet['pairs']):
        raise ValueError('Duplicate evaluation packet pair identity')
    predictions = {'saved_primary_path': {}, 'strict_timed_regions': {}, 'ambiguity_timed_regions': {},
                   'saved_anchor_timed_regions': {}}
    artifacts, observed, partial_cues = [], set(), []
    for row in report['scenes']:
        _verified(Path(row['evidence']['path']), row['evidence'])
        artifacts.append(row['evidence'])
        scene = read_json(row['evidence']['path'])
        for unit in scene['reconstruction']['units']:
            pair = _phrase_inputs(unit, row['sample_id'])
            pair_id = pair['pair_id']
            if pair != expected.get(pair_id):
                raise ValueError('Evaluation packet differs from exact saved source/target text and phrase ownership')
            observed.add(pair_id)
            condition = {STRICT_CONDITION: 'strict_timed_regions', NEW_CONDITION: 'ambiguity_timed_regions',
                         REFINEMENT_CONDITION: 'saved_anchor_timed_regions'}[row['condition']]
            if pair_id in predictions[condition]:
                raise ValueError('Each condition requires exactly one explicitly bound result per frozen pair')
            predictions[condition][pair_id], unscorable = _accepted_predictions(unit)
            partial_cues += [{'pair_id': pair_id, 'condition': condition, 'cue_id': cue,
                'reason': 'Subphrase source or target ownership cannot be expressed by frozen whole-phrase judgments'}
                for cue in unscorable]
            primary = [{'source_phrase_indices': list(range(*region['source_phrase_range'])),
                'target_phrase_indices': list(range(*region['target_phrase_range'])),
                'kind': 'supported' if region['kind'] == 'supported_correspondence' else region['kind'],
                'ambiguous': region.get('ambiguous_in_retained_paths', False)}
                for region in unit['hierarchical_correspondence']['regions']]
            if pair_id in predictions['saved_primary_path'] and predictions['saved_primary_path'][pair_id] != primary:
                raise ValueError('New timing policy must preserve the original correspondence path')
            predictions['saved_primary_path'][pair_id] = primary
    if observed != set(expected) or any(set(rows) != set(expected) for rows in predictions.values()):
        raise ValueError('Evaluation requires the exact complete frozen development pair set')
    destination = _directory(root, 'ambiguity-phrase-predictions-')
    write_json(destination / 'predictions.json', {'schema_version': 1, 'kind': 'phrase_policy_predictions',
        'input_packet': file_identity(packet_path), 'conditions': predictions,
        'artifact_identities': artifacts, 'regression_report': file_identity(regression_report),
        'evaluation_labels_used': False,
        'unscorable_partial_phrase_cues': partial_cues,
        'interpretation': 'Timed regions are coarse enclosing membership, not claims that every Cartesian phrase edge is true. '
            'The unchanged primary path provides the like-for-like fine correspondence control. '
            'An enclosing region may correctly contain several fine correspondences while yielding extra Cartesian edges.'})
    _manifest(destination, {'regression': file_identity(regression_report), 'packet': file_identity(packet_path)})
    for path in destination.iterdir():
        path.chmod(0o444)
    destination.chmod(0o555)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    reconstruct = commands.add_parser('reconstruct', help='CPU-only five-scene saved-evidence regression')
    reconstruct.add_argument('--strict-report', required=True, type=Path)
    reconstruct.add_argument('--acoustic-index', required=True, type=Path)
    reconstruct.add_argument('--output-root', required=True, type=Path)
    predictions = commands.add_parser('phrase-predictions', help='Prepare separate evaluation-only predictions, without labels')
    predictions.add_argument('--regression-report', required=True, type=Path)
    predictions.add_argument('--packet', required=True, type=Path)
    predictions.add_argument('--output-root', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == 'reconstruct':
        destination = create_ambiguity_regression(args.strict_report, args.acoustic_index, args.output_root)
    else:
        destination = create_regression_phrase_predictions(args.regression_report, args.packet, args.output_root)
    print(destination)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
