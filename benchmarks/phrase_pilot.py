"""Specific saved-evidence Phase 4.2 comparison; no model or reference inputs."""
from __future__ import annotations

import copy
import resource
import shlex
import statistics
import time
from pathlib import Path

from .alignment_pilot import SCENES, _bound_inputs, _directory, _inspection_graph, _manifest, _read_report
from .artifacts import file_identity, read_json, sha256_file, utc_now, write_json, write_text
from .subtitle_pilot import _safe_output


def _verified(path: Path, identity: dict) -> None:
    if path.resolve() != Path(identity['path']).resolve() or sha256_file(path) != identity['sha256']:
        raise ValueError('Exact saved artifact path/hash identity changed')


def _acoustic_inputs(index_path: Path) -> tuple[dict, dict]:
    index = _read_report(index_path, 'forced_alignment_source_span_audit')
    if index.get('status') != 'complete' or {r['sample_id'] for r in index['runs']} != set(SCENES):
        raise ValueError('Acoustic index must explicitly bind all five approved bounded runs')
    output = {}
    for row in index['runs']:
        if row['sample_id'] in output:
            raise ValueError('Duplicate acoustic sample identity')
        for key in ('report', 'manifest', 'execution', 'native_result', 'actual_worker_snapshot', 'frozen_english', 'audio'):
            _verified(Path(row[key]['path']), row[key])
        path = Path(row['report']['path'])
        run = path.parent.parent
        manifest = read_json(run / 'manifest.json')
        for name, digest in manifest['files'].items():
            artifact = (run / name).resolve(strict=True)
            if not artifact.is_relative_to(run.resolve()) or sha256_file(artifact) != digest:
                raise ValueError('Acoustic run manifest identity mismatch')
        report, execution = read_json(path), read_json(Path(row['execution']['path']))
        if (not report.get('operational_success') or report.get('transcription_or_translation') is not False
                or execution.get('status') != 'complete' or execution.get('resources', {}).get('guard_error') is not None
                or report['sample_id'] != row['sample_id']):
            raise ValueError('Only successful supplied-text runs with passing resource guards may be consumed')
        output[row['sample_id']] = {'identity': row['report'], 'canonical_text': report['canonical_text'],
            'canonical_text_sha256': report['canonical_text_sha256'],
            'frozen_english_identity': report['frozen_english_identity'],
            'audio_identity': report['contract']['audio'], 'words': report['words'],
            'source_hazards': report['source_hazards'], 'report': report, 'execution': execution,
            'native_result_identity': row['native_result'], 'actual_worker_snapshot': row['actual_worker_snapshot']}
    configs = {str(sorted(r['report']['configuration'].items())) for r in output.values()}
    workers = {r['actual_worker_snapshot']['sha256'] for r in output.values()}
    if len(configs) != 1 or len(workers) != 1:
        raise ValueError('Acoustic conditions must share one explicitly frozen configuration and worker')
    return index, output


def _summary(draft: dict) -> dict:
    cues = [c for u in draft['units'] for c in u['draft_cues']]
    timed = [c for c in cues if c['timing']['status'] == 'provisional_source_cue']
    cps = [c['display']['diagnostics']['cps'] for c in timed]
    return {'coverage': copy.deepcopy(draft['content_coverage']), 'cue_count': len(cues),
            'timed_cues': len(timed), 'unresolved_cues': len(cues) - len(timed),
            'diagnostics': copy.deepcopy(draft['diagnostics']),
            'timed_line_overflows': sum(bool(c['display']['diagnostics']['overflow_lines']) for c in timed),
            'timed_reading_speed_above_warning': sum('reading_speed_above_warning' in c['display']['diagnostics']['flags'] for c in timed),
            'timed_duration_violations': sum(any(f.startswith('duration_') for f in c['display']['diagnostics']['flags']) for c in timed),
            'timed_cps': {'min': min(cps, default=None), 'median': statistics.median(cps) if cps else None, 'max': max(cps, default=None)},
            'timed_cue_measurements': [{'cue_id': c['cue_id'], 'cps': c['display']['diagnostics']['cps'],
                 'line_lengths': c['display']['diagnostics']['line_lengths'],
                 'duration_seconds': c['timing']['end_seconds'] - c['timing']['start_seconds'],
                 'display_flags': c['display']['diagnostics']['flags']} for c in timed],
            'timing_diagnostics': copy.deepcopy(draft.get('timing_diagnostics', {})),
            'unresolved_reasons': sorted({reason for row in draft['unresolved_content'] for reason in row['abstention_reasons']}),
            'publication_eligible': False}


def _corpus_summaries(summaries: list[dict]) -> dict:
    output = {}
    for condition in dict.fromkeys(row['condition'] for row in summaries):
        rows = [row for row in summaries if row['condition'] == condition]
        total = sum(row['coverage']['target_characters'] for row in rows)
        timed = sum(row['coverage']['timed_characters'] for row in rows)
        output[condition] = {'target_characters': total, 'timed_characters': timed,
            'timed_fraction': timed / total if total else None, 'unresolved_characters': total - timed,
            **{key: sum(row[key] for row in rows) for key in ('timed_cues', 'unresolved_cues',
               'timed_line_overflows', 'timed_reading_speed_above_warning', 'timed_duration_violations')}}
    for row in output.values():
        row['absolute_coverage_change_percentage_points'] = {baseline: 100 * (row['timed_fraction'] - output[baseline]['timed_fraction'])
            for baseline in ('mutual_argmax', 'itermax')}
    return output


def _phrase_inputs(unit: dict, sample: str) -> dict:
    return {'pair_id': sample + '--' + unit['unit_id'], 'sample_id': sample, 'unit_id': unit['unit_id'],
            'source_text': unit['source_text'], 'target_text': unit['target_text'],
            **{side + '_phrases': [{k: v for k, v in p.items() if k in
                  ('phrase_id', 'text', 'char_span', 'content_char_span', 'boundary_reason')}
                 for p in unit[side + '_phrases']] for side in ('source', 'target')}}


def _baseline_predictions(unit: dict) -> list[dict]:
    indices = {side: {p['phrase_id']: i for i, p in enumerate(unit[side + '_phrases'])} for side in ('source', 'target')}
    rows = []
    for relation in unit['aligned_correspondences']:
        source = [indices['source'][p] for p in relation['source_phrase_ids']]
        target = [indices['target'][p] for p in relation['target_phrase_ids']]
        rows.append({'source_phrase_indices': source, 'target_phrase_indices': target,
                     'kind': 'supported' if source and target else 'source_only' if source else 'target_only',
                     'ambiguous': False})
    used = {i for row in rows for i in row['source_phrase_indices']}
    rows += [{'source_phrase_indices': [i], 'target_phrase_indices': [], 'kind': 'source_only', 'ambiguous': False}
             for i in range(len(unit['source_phrases'])) if i not in used]
    return rows


def create_phrase_pilot(alignment_report: Path, baseline_report: Path, acoustic_index: Path, output_root: Path) -> Path:
    from .aligned_subtitles import export_draft_srt
    from .hierarchical_alignment import CONFIGURATION_SHA256, propose_hierarchical
    from .hierarchical_subtitles import reconstruct_hierarchical
    from .subtitle_reconstruction import reconstruct_translation

    started = time.perf_counter()
    alignment_report, baseline_report, acoustic_index = (p.resolve(strict=True) for p in (alignment_report, baseline_report, acoustic_index))
    saved = _read_report(alignment_report, 'multilingual_alignment_pilot')
    baseline = _read_report(baseline_report, 'aligned_subtitle_draft_pilot')
    if baseline['alignment']['sha256'] != sha256_file(alignment_report):
        raise ValueError('Baselines and new policy must use the exact same saved alignment evidence')
    packet_path = Path(saved['inputs']['path'])
    _verified(packet_path, saved['inputs'])
    packet, scenes = _bound_inputs(packet_path)
    if [{k: p[k] for k in packet['pairs'][0]} for p in saved['pairs']] != packet['pairs']:
        raise ValueError('Saved alignment pair content differs from frozen source and candidate identities')
    _, acoustics = _acoustic_inputs(acoustic_index)
    root = _safe_output(output_root, Path(packet['plan']['path']), Path(packet['state']['path']), scenes)
    if (not root.is_relative_to(Path('data/benchmarks/phase42-20261130').resolve())
            or any(root.is_relative_to(p.parent) for p in (alignment_report, baseline_report, acoustic_index))
            or any(root.is_relative_to(Path(a['identity']['path']).parent.parent) for a in acoustics.values())):
        raise ValueError('Choose fresh Phase 4.2 storage outside all immutable inputs')
    destination = _directory(root, 'hierarchical-subtitle-pilot-')
    summaries, unit_inputs = [], []
    predictions = {condition: {} for condition in ('mutual_argmax', 'itermax', 'hierarchical')}
    for scene in scenes:
        sample, binding = scene['sample_id'], scene['binding']
        core = reconstruct_translation(read_json(Path(binding['candidate']['path'])),
                   read_json(Path(binding['frozen_units']['path'])), read_json(Path(binding['transcript']['path'])),
                   translation_identity=binding['candidate'], audio_identity=binding['english_lineage']['input_identity'])
        pair_docs = {p['unit_id']: p for p in saved['pairs'] if p['sample_id'] == sample}
        proposals, unit_runtime = [], []
        for unit in core['units']:
            tick = time.perf_counter()
            proposal = propose_hierarchical(unit, pair_docs[unit['unit_id']])
            proposals.append(proposal)
            unit_runtime.append({'unit_id': unit['unit_id'], 'cpu_wall_seconds': time.perf_counter() - tick})
            unit_inputs.append(_phrase_inputs(unit, sample))
            predictions['hierarchical'][sample + '--' + unit['unit_id']] = [
                {'source_phrase_indices': list(range(*r['source_phrase_range'])),
                 'target_phrase_indices': list(range(*r['target_phrase_range'])),
                 'kind': 'supported' if r['kind'] == 'supported_correspondence' else r['kind'],
                 'ambiguous': r.get('ambiguous_in_retained_paths', False)} for r in proposal['regions']]
        for condition in ('mutual_argmax', 'itermax'):
            rows = [s for s in baseline['scenes'] if s['sample_id'] == sample and s['method'] == condition]
            if len(rows) != 1:
                raise ValueError('Every exact sample requires both original baseline conditions')
            row = rows[0]
            _verified(Path(row['evidence']['path']), row['evidence'])
            old = read_json(Path(row['evidence']['path']))
            if old['binding']['candidate']['sha256'] != binding['candidate']['sha256']:
                raise ValueError('Baseline candidate differs from exact saved translation')
            for unit in old['reconstruction']['units']:
                predictions[condition][sample + '--' + unit['unit_id']] = _baseline_predictions(unit)
            summaries.append({'sample_id': sample, 'condition': condition, 'historical_evidence': row['evidence'],
                              'historical_srt': row['srt'], 'historical_coverage': row['coverage_sidecar'],
                              **_summary(old['reconstruction']),
                              'shared_model_execution': file_identity(alignment_report),
                              'new_inference': False, 'inspection_argv': row['inspection_argv']})
        for policy in ('source_display', 'source_acoustic'):
            tick = time.perf_counter()
            draft = reconstruct_hierarchical(core, proposals, policy=policy, acoustic=acoustics[sample] if policy == 'source_acoustic' else None)
            policy_seconds = time.perf_counter() - tick
            export = export_draft_srt(draft)
            condition = 'hierarchical_' + policy
            stem = sample + '.' + condition
            write_json(destination / (stem + '.json'), {'schema_version': 1, 'kind': 'hierarchical_saved_subtitle_scene',
                'sample_id': sample, 'condition': condition, 'binding': binding, 'audio': scene['audio'],
                'reconstruction': draft, 'export': export,
                'acoustic_artifact': acoustics[sample]['identity'] if policy == 'source_acoustic' else None,
                'correspondence_runtime': unit_runtime, 'timing_policy_cpu_wall_seconds': policy_seconds})
            write_text(destination / (stem + '.experimental.srt'), export['srt'])
            write_json(destination / (stem + '.coverage.json'), {'schema_version': 1, 'kind': 'experimental_phrase_subtitle_coverage',
                'sample_id': sample, 'condition': condition, **{k: v for k, v in export.items() if k != 'srt'},
                'source_timing_provenance': policy, 'evidence': file_identity(destination / (stem + '.json')),
                'acoustic_artifact': acoustics[sample]['identity'] if policy == 'source_acoustic' else None,
                'srt': file_identity(destination / (stem + '.experimental.srt'))})
            argv = []
            if export['exported_cues']:
                graph = _inspection_graph(Path(scene['audio']['path']), destination / (stem + '.experimental.srt'),
                          binding['english_lineage']['input_identity']['clip_duration_seconds'], export['coverage'])
                argv = ['ffplay', '-autoexit', '-f', 'lavfi', graph]
                write_text(destination / (stem + '.inspect.sh'), '#!/bin/sh\n# Experimental subtitles: inspect coverage/provenance sidecar.\nexec ' + shlex.join(argv) + '\n')
            summaries.append({'sample_id': sample, 'condition': condition, **_summary(draft),
                'evidence': file_identity(destination / (stem + '.json')),
                'srt': file_identity(destination / (stem + '.experimental.srt')),
                'coverage_sidecar': file_identity(destination / (stem + '.coverage.json')),
                'correspondence_cpu_wall_seconds': sum(r['cpu_wall_seconds'] for r in unit_runtime),
                'timing_policy_cpu_wall_seconds': policy_seconds, 'inspection_argv': argv,
                'new_multilingual_inference': False,
                'source_acoustic_report': acoustics[sample]['identity'] if policy == 'source_acoustic' else None,
                'source_acoustic_runtime': {k: acoustics[sample]['report'][k] for k in
                       ('loading_seconds', 'alignment_seconds', 'wall_seconds', 'peak_process_rss_bytes')} if policy == 'source_acoustic' else None,
                'source_acoustic_resource_observations': acoustics[sample]['execution']['resources'] if policy == 'source_acoustic' else None})
    write_json(destination / 'phrase-correspondences.json', {'schema_version': 1, 'kind': 'phrase_policy_correspondences',
        'conditions': predictions, 'unit_inputs': unit_inputs, 'alignment': file_identity(alignment_report),
        'baseline_report': file_identity(baseline_report), 'configuration_sha256': CONFIGURATION_SHA256,
        'evaluation_inputs_used': False})
    report = {'schema_version': 1, 'kind': 'hierarchical_subtitle_pilot', 'created_at': utc_now(),
        'status': 'experimental_requires_review', 'alignment': file_identity(alignment_report),
        'baselines': file_identity(baseline_report), 'acoustic_index': file_identity(acoustic_index),
        'phrase_predictions': file_identity(destination / 'phrase-correspondences.json'),
        'configuration_sha256': CONFIGURATION_SHA256, 'scenes': summaries,
        'corpus': _corpus_summaries(summaries),
        'timing_policy_versions': sorted({read_json(Path(row['evidence']['path']))['reconstruction']['version'] for row in summaries if row['condition'].startswith('hierarchical_')}),
        'cpu_process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'cpu_process_peak_rss_scope': 'Linux process high-water RSS; excludes saved model runs and Docker workers',
        'new_gpu_execution_in_this_cpu_command': False,
        'cpu_wall_seconds_before_finalization': time.perf_counter() - started,
        'correspondence_uses_evaluation_inputs': False, 'publication_eligible': False,
        'implementation_sha256': {name: sha256_file(Path(__file__).with_name(name)) for name in
            ('phrase_pilot.py', 'hierarchical_alignment.py', 'hierarchical_subtitles.py', 'aligned_subtitles.py', 'subtitle_formatting.py')},
        'limitations': ['Timed character coverage is accounting, never synchronization accuracy.',
            'Original display intervals and supplied-text acoustic estimates are separate conditions.',
            'Source hazards, native suspicious intervals and every unresolved target substring remain available.',
            'Readability violations are reported without trimming, retiming, condensation or correction.',
            'Baselines reuse their exact historical evidence and CPU model execution; do not double-count shared loading.',
            'No new translation, transcription, multilingual model inference, evaluation judgments or Bulgarian reference inputs.']}
    write_json(destination / 'report.json', report)
    lines = ['# Paired phrase reconstruction and timing comparison', '',
             'All outputs are experimental. Coverage does not measure synchronization accuracy. '
             'Every target character remains in the complete ledger, including unresolved content.', '',
             '| Scene | Condition | Timed / total chars | Timed cues | Overflows | >20 CPS | Duration violations |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for s in summaries:
        c = s['coverage']
        lines.append(f"| {s['sample_id']} | {s['condition']} | {c['timed_characters']} / {c['target_characters']} | "
                     f"{s['timed_cues']} | {s['timed_line_overflows']} | {s['timed_reading_speed_above_warning']} | {s['timed_duration_violations']} |")
    lines += ['', 'Playback commands (existing clip audio; no media output is written):', '', '```sh']
    for s in summaries:
        if s['condition'].startswith('hierarchical_') and s['inspection_argv']:
            lines.append('sh ' + shlex.quote(str(destination / (s['sample_id'] + '.' + s['condition'] + '.inspect.sh'))))
    lines += ['```', '', 'Read the mandatory coverage sidecar and complete scene JSON before treating any partial SRT as complete.']
    write_text(destination / 'report.md', '\n'.join(lines) + '\n')
    source_dir = destination / 'runtime-sources'
    source_dir.mkdir()
    for name in report['implementation_sha256']:
        (source_dir / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    _manifest(destination, {'alignment': report['alignment'], 'baselines': report['baselines'], 'acoustic_index': report['acoustic_index']})
    return destination
