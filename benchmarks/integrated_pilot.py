"""Thin, explicitly bounded Italian development pilot; no production startup.

GPU stages use existing isolated workers; CPU correspondence reuses the pinned
alignment environment. Each invocation creates a new provenance-bearing revision.
"""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import os
import resource
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .alignment_pilot import _directory, _manifest, offline_text_runtime
from .artifacts import file_identity, read_json, sha256_file, utc_now, write_json, write_text

VERSION = 'italian-integrated-pilot-v1'
STORAGE = Path('data/benchmarks/phase50-20261130')
HISTORICAL = Path('data/benchmarks/runs/20261127T160358-6ae632aa56a9')
MEDIA = Path('/srv/media/tvshows/TV Shows/Elisa di Rivombrosa/Season 2/Elisa di Rivombrosa - S02E01.avi')
MEDIA_SHA256 = '705a585bfef2c021233692ea58b3a2adb5fad3221d6a15cd76f32cfd16bd9724'
AUDIO_SHA256 = '2e2080a0a84da20ab4aeb170cd82335ee4adb4ff585729f1762ba6e78f4e794a'
MODEL = Path('data/benchmarks/models/bert-base-multilingual-cased-phase41-3f076fdb')
ENVIRONMENT = Path('data/benchmarks/phase41-20261129/runtime/environment-v2.json')
ALIGNMENT_PYTHON = Path('data/benchmarks/phase41-20261129/alignment-env/bin/python')
GROUPING = {'strategy': 'bounded', 'min_chars': 250, 'target_chars': 375, 'max_chars': 500,
            'max_seconds': 30.0, 'gap_seconds': 1.0, 'context_units': 0}


def verify_original() -> dict:
    """Bind the named run to real media and the exact reused PCM artifact."""
    started = time.perf_counter()
    manifest = read_json(HISTORICAL / 'manifest.json')
    if (manifest.get('run_id') != HISTORICAL.name or manifest.get('status') != 'complete'
            or manifest['input']['sha256'] != MEDIA_SHA256
            or manifest['input']['selected_stream_index'] != 1
            or manifest['input']['clip_start_seconds'] != 180.0
            or manifest['input']['clip_duration_seconds'] != 60.0
            or manifest['audio']['source_offset_seconds'] != 180.0
            or manifest['audio']['sha256'] != AUDIO_SHA256):
        raise ValueError('The exact historical Italian run/stream/clip identity is required')
    media, audio = file_identity(MEDIA), file_identity(HISTORICAL / 'audio.wav')
    if media['sha256'] != MEDIA_SHA256 or audio['sha256'] != AUDIO_SHA256:
        raise ValueError('Original media or selected extracted audio bytes differ')
    probe_command = ['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(MEDIA)]
    observed = subprocess.run(probe_command, check=True, capture_output=True, text=True)
    import json
    probe = json.loads(observed.stdout)
    stream = next((s for s in probe['streams'] if s['index'] == 1), {})
    if stream.get('codec_type') != 'audio' or stream.get('codec_name') != 'mp3' or stream.get('channels') != 2:
        raise ValueError('The original selected audio stream metadata differs')
    source = read_json(HISTORICAL / 'transcript.json')
    if (source.get('language') != 'it' or source.get('input_provenance') != 'asr_v1'
            or source.get('input_identity') != manifest['input']):
        raise ValueError('Saved recognition differs from exact original media lineage')
    return {'media': media, 'audio': audio, 'historical_manifest': file_identity(HISTORICAL / 'manifest.json'),
            'historical_transcript': file_identity(HISTORICAL / 'transcript.json'),
            'probe': probe, 'probe_argv': probe_command,
            'hashing_and_input_validation_seconds': time.perf_counter() - started,
            'audio_lineage': {'audio_sha256': AUDIO_SHA256, 'media_sha256': MEDIA_SHA256,
                'audio_stream_index': 1, 'source_offset_seconds': 180.0,
                'clip_duration_seconds': 60.0, 'timeline': 'clip_relative'}}


def prepare_source(original: dict, identity: dict, lineage: dict, *, provenance: str) -> dict:
    """Freeze unchanged ASR segment text with explicit one-space separators."""
    from .multilingual_contract import validate_source

    if (original.get('language') != 'it' or provenance not in {'asr_v1', 'asr_experimental'}
            or original.get('kind', 'transcript') != 'transcript'
            or original.get('input_provenance', provenance) != provenance):
        raise ValueError('The pilot requires explicit original-language Italian recognition')
    segments = [{k: s[k] for k in ('start', 'end', 'text')} for s in original['segments']]
    canonical = ' '.join(s['text'] for s in segments)
    if original.get('canonical_text', canonical) != canonical:
        raise ValueError('Canonical recognition text must match its exact owned segment derivation')
    source = {'schema_version': 1, 'contract_version': 'multilingual-v2', 'kind': 'transcript',
        'language': 'it', 'input_provenance': provenance, 'segments': segments,
        'text': canonical, 'canonical_text': canonical, 'source_quality_tier': 'media_derived_asr_unverified',
        'source_identity': {k: identity[k] for k in ('sha256', 'size_bytes')},
        'sample_id': 'elisa-s02e01-0180-0060', 'audio_lineage': copy.deepcopy(lineage)}
    validate_source(source)
    return source


def shift_srt(text: str, offset: float) -> str:
    """A separate media-relative view; never mutate clip-relative output."""
    from .aligned_subtitles import _timestamp
    from .dataset import parse_srt

    if offset != 180.0:
        raise ValueError('This bounded pilot has one exact 180-second source offset')
    cues = parse_srt(text)
    if any(not 0 <= cue['start'] < 60 or cue['end'] > 66 for cue in cues):
        raise ValueError('Offset conversion requires original clip-relative cues, not already shifted subtitles')
    return '\n'.join(f"{i}\n{_timestamp(c['start'] + offset)} --> {_timestamp(c['end'] + offset)}\n{c['text']}\n"
                     for i, c in enumerate(cues, 1))


def _run_alignment(contract_path: Path, destination: Path) -> Path:
    output = destination / 'cpu-correspondence'
    output.mkdir()
    command = ['prlimit', '--as=8589934592', '--cpu=600', '--', str(ALIGNMENT_PYTHON.absolute()),
               '-m', 'benchmarks.integrated_pilot', '--alignment-worker', str(contract_path.resolve()),
               '--output-root', str(output.resolve())]
    started = time.perf_counter()
    result = subprocess.run(command, capture_output=True, text=True, timeout=650)
    write_text(output / 'stdout.log', result.stdout)
    write_text(output / 'stderr.log', result.stderr)
    write_json(output / 'execution.json', {'argv': command, 'returncode': result.returncode,
        'complete_process_wall_seconds': time.perf_counter() - started})
    if result.returncode:
        raise RuntimeError('CPU alignment failed; inspect preserved stderr.log')
    _manifest(output, {'contract': file_identity(contract_path)})
    return output / 'report.json'


def validate_correspondence_inputs(contract: dict) -> None:
    """Re-derive every model pair from exact owned generated artifacts."""
    from .frozen_translation import read_frozen_units
    from .subtitle_reconstruction import reconstruct_translation

    if (contract.get('kind') != 'integrated_correspondence_inputs'
            or contract.get('contract_version') != 'multilingual-v2'
            or set(contract) != {'schema_version', 'kind', 'contract_version', 'source', 'units', 'targets', 'pairs'}):
        raise ValueError('Explicit versioned integrated inference inputs are required')
    for identity in [contract['source'], contract['units'], *contract['targets']]:
        path = Path(identity['path'])
        if not path.is_absolute() or file_identity(path)['sha256'] != identity['sha256']:
            raise ValueError('Exact generated correspondence input identity changed')
    source_path, units_path = Path(contract['source']['path']), Path(contract['units']['path'])
    source, frozen = read_json(source_path), read_json(units_path)
    configuration = frozen['configuration']
    read_frozen_units(units_path, source_path, {'contract_version': 'multilingual-v2',
        'frozen_units_sha256': contract['units']['sha256'], 'strategy': 'bounded', 'route': 'direct', 'targets': ['en', 'bg'],
        'max_chars': configuration['max_chars'], 'min_chars': configuration['min_chars'], 'target_chars': configuration['target_chars'],
        'block_seconds': configuration['max_seconds'], 'gap_seconds': configuration['gap_seconds'], 'context_units': configuration['context_units']})
    expected, languages = [], []
    for identity in contract['targets']:
        document = read_json(Path(identity['path']))
        languages.append(document['language'])
        if document.get('frozen_units_sha256') != contract['units']['sha256']:
            raise ValueError('Candidate identifies different frozen units')
        core = reconstruct_translation(document, frozen, source, translation_identity=identity,
            contract_version='multilingual-v2', audio_identity=source['audio_lineage'])
        for unit in core['units']:
            expected.append({'pair_id': 'elisa--' + document['language'] + '--' + unit['unit_id'],
                'unit_id': unit['unit_id'], 'target_language': document['language'],
                'source_text': unit['source_text'], 'target_text': unit['target_text']})
    if languages != ['en', 'bg'] or contract['pairs'] != expected:
        raise ValueError('Correspondence text/ownership differs from both exact generated targets')


def alignment_worker(contract_path: Path, output: Path) -> None:
    """Same pinned CPU model/runtime, supplied generated text only."""
    from .multilingual_alignment import MODEL_REVISION, OfflineMultilingualAligner

    started = time.perf_counter()
    _new_output(output)
    if (output / 'report.json').exists():
        raise ValueError('CPU worker never overwrites an existing result')
    contract = read_json(contract_path)
    validate_correspondence_inputs(contract)
    acquisition = read_json(MODEL / 'acquisition.json')
    if acquisition['revision'] != MODEL_REVISION or acquisition['repository'] != 'google-bert/bert-base-multilingual-cased':
        raise ValueError('Use only the existing pinned mBERT checkpoint')
    tick = time.perf_counter()
    for row in acquisition['files']:
        if sha256_file(MODEL / row['name']) != row['sha256']:
            raise ValueError('Pinned local CPU model asset changed')
    hashing = time.perf_counter() - tick
    environment = read_json(ENVIRONMENT)
    for distribution in environment['distributions']:
        if importlib.metadata.version(distribution['name']) != distribution['version']:
            raise ValueError('Use the exact existing isolated alignment environment')
    for name, value in {'CUDA_VISIBLE_DEVICES': '', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                        'HF_DATASETS_OFFLINE': '1', 'HF_HOME': str(output / 'hf-state'),
                        'OPENBLAS_NUM_THREADS': '4', 'OMP_NUM_THREADS': '4'}.items():
        os.environ[name] = value
    observations = []
    # Parents/references are absent from the model-work allowlist.
    with offline_text_runtime([contract_path, MODEL, ALIGNMENT_PYTHON.parent.parent, output]):
        aligner = OfflineMultilingualAligner(MODEL, model_revision=MODEL_REVISION, threads=4)
        aligner.load()
        for pair in contract['pairs']:
            if (set(pair) != {'pair_id', 'unit_id', 'target_language', 'source_text', 'target_text'}
                    or pair['target_language'] not in {'en', 'bg'}):
                raise ValueError('Only Italian/generated English or Bulgarian text pairs are allowed')
            observations.append({**pair, 'evidence': aligner.align_pair(pair['source_text'], pair['target_text'])})
    write_json(output / 'report.json', {'schema_version': 1, 'kind': 'integrated_multilingual_correspondence',
        'inputs': file_identity(contract_path), 'pairs': observations, 'loading': aligner.load_telemetry,
        'asset_hashing_seconds': hashing, 'function_wall_seconds': time.perf_counter() - started,
        'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'model': file_identity(MODEL / 'acquisition.json'), 'environment': file_identity(ENVIRONMENT),
        'evaluation_or_reference_inputs': False, 'device': 'cpu',
        'implementation_sha256': {name: sha256_file(Path(__file__).with_name(name)) for name in ('integrated_pilot.py', 'multilingual_alignment.py')}})


def _acoustic(report_path: Path, source_path: Path, audio: dict) -> dict:
    report = read_json(report_path)
    source = read_json(source_path)
    if report['canonical_text'] != source['canonical_text']:
        raise ValueError('Native timing estimates differ from exact frozen ASR text')
    if (report.get('audio_identity', {}).get('sha256') != audio['sha256']
            or report.get('status') != 'complete' or not report.get('operational_success')):
        raise ValueError('Native evidence needs successful exact-audio execution')
    if report.get('source_timing_kind') == 'forced_alignment_estimate':
        if report.get('source_identity', {}).get('sha256') != sha256_file(source_path):
            raise ValueError('Supplied-text alignment identifies another frozen source')
    elif report.get('source_timing_kind') == 'native_recognition_word':
        if source['source_identity']['sha256'] != sha256_file(report_path):
            raise ValueError('Native recognition must be the exact authoritative ASR source')
    else:
        raise ValueError('Native recognition and supplied-text estimates need distinct provenance')
    import hashlib
    return {'identity': file_identity(report_path), 'canonical_text': report['canonical_text'],
        'canonical_text_sha256': hashlib.sha256(report['canonical_text'].encode()).hexdigest(),
        'source_identity': file_identity(source_path), 'source_language': 'it',
        'audio_identity': audio, 'words': copy.deepcopy(report['words']),
        'source_timing_kind': report['source_timing_kind'],
        'source_hazards': copy.deepcopy(report.get('source_hazards', []))}


def native_timing_suitability(report: dict) -> dict:
    import math

    canonical, covered = report.get('canonical_text', ''), set()
    required = {i for i, char in enumerate(canonical) if not char.isspace()}
    for word in report.get('words') or []:
        a, b = word.get('start_seconds'), word.get('end_seconds')
        span = word.get('canonical_char_span')
        if (isinstance(span, list) and len(span) == 2 and not word.get('flags')
                and all(isinstance(n, (int, float)) and not isinstance(n, bool) and math.isfinite(n) for n in (a, b))
                and 0 <= a < b <= 60):
            covered.update(range(*span))
    fraction = len(covered & required) / len(required) if required else 0.0
    return {'version': 'native-source-timing-suitability-v1',
        'minimum_reliable_nonwhitespace_character_fraction': 0.95,
        'observed_reliable_character_fraction': fraction,
        'unmatched_text_present': bool(report.get('unmatched_source_text')),
        'suitable': bool(required) and fraction >= 0.95 and not report.get('unmatched_source_text'),
        'interpretation': 'Fixed operational fallback rule, not calibrated acoustic accuracy; individual suspicious records still abstain'}


def _export(destination: Path, stem: str, draft: dict) -> dict:
    from .aligned_subtitles import export_draft_srt
    from .phrase_pilot import _summary

    exported = export_draft_srt(draft)
    # Correct provenance in this new adapter; the historical serializer stays intact.
    exported['timing_basis'] = {'condition': draft['method'],
        'source': next((c['timing']['source_timing_kind'] for u in draft['units'] for c in u['draft_cues']
                        if c['timing']['status'] == 'provisional_source_cue'), 'unresolved'),
        'display': 'bounded_evidence_extensions' if 'display_adjustment' in draft else 'strict_source_phrase_intervals'}
    srt = destination / (stem + '.clip-relative.srt')
    write_text(srt, exported['srt'])
    media_srt = destination / (stem + '.media-relative.srt')
    write_text(media_srt, shift_srt(exported['srt'], 180.0))
    evidence = destination / (stem + '.json')
    write_json(evidence, {'schema_version': 1, 'kind': 'integrated_subtitle_draft', 'reconstruction': draft})
    sidecar = destination / (stem + '.coverage.json')
    write_json(sidecar, {'schema_version': 1, 'kind': 'integrated_subtitle_coverage',
        **{k: v for k, v in exported.items() if k != 'srt'}, 'evidence': file_identity(evidence),
        'clip_relative': file_identity(srt), 'original_media_relative': file_identity(media_srt),
        'timeline': {'clip_start_seconds': 0.0, 'source_offset_seconds': 180.0, 'duration_seconds': 60.0,
                     'offset_application': 'Added once only in the separate media-relative SRT; clip playback uses clip-relative SRT'}})
    return {'condition': stem, 'srt': file_identity(srt), 'media_srt': file_identity(media_srt),
            'sidecar': file_identity(sidecar), 'evidence': file_identity(evidence), **_summary(draft)}


def _playback(destination: Path, binding: dict, exports: list[dict]) -> dict:
    playback = destination / 'playback'
    playback.mkdir()
    clip = playback / 'original-0180-0240.mkv'
    # Original decoded video at the exact requested seek; matching saved PCM stays
    # unchanged and is copied into a local playback container, never inference.
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-n', '-ss', '180', '-i', binding['media']['path'],
        '-i', binding['audio']['path'], '-t', '60', '-map', '0:v:0', '-map', '1:a:0',
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-c:a', 'copy', str(clip)]
    started = time.perf_counter()
    p = subprocess.run(command, capture_output=True, text=True, timeout=180)
    write_text(playback / 'ffmpeg.stderr', p.stderr)
    if p.returncode:
        raise RuntimeError('Local playback clip preparation failed')
    rows = []
    for row in exports:
        # Generated coverage banners are burned into the preview only, never SRT.
        coverage = row.get('coverage')
        banner = ('V1 SAVED COMPARISON' if coverage is None else
                  f"EXPERIMENTAL {'PARTIAL' if coverage['unresolved_characters'] else 'DRAFT'} {coverage['timed_characters']}/{coverage['target_characters']} chars timed")
        escaped = row['srt']['path'].replace('\\', '\\\\').replace(':', '\\:').replace("'", "'\\''")
        filters = f"subtitles=filename='{escaped}',drawtext=text='{banner}':x=10:y=10:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.8"
        argv = ['ffplay', '-autoexit', '-vf', filters, str(clip)]
        script = playback / (row['condition'] + '.sh')
        write_text(script, '#!/bin/sh\n# Uses clip-relative SRT; source offset was applied once while decoding video.\nexec ' + shlex.join(argv) + '\n')
        rows.append({'condition': row['condition'], 'script': file_identity(script), 'argv': argv})
    return {'clip': file_identity(clip), 'command': command, 'preparation_wall_seconds': time.perf_counter() - started,
            'original_audio': binding['audio'], 'audio_handling': 'Existing exact PCM copied without re-encoding; playback only', 'commands': rows}


def _claim_native_once(previous_pilot: Path | None, destination: Path) -> dict:
    from .alignment_pilot import _read_report

    if previous_pilot is None:
        raise ValueError('Fresh recognition requires an explicit successful saved-V1 integrated report first')
    previous = previous_pilot.resolve(strict=True)
    if not previous.is_relative_to(STORAGE.resolve()):
        raise ValueError('The prerequisite must be the explicitly bound Phase 5 saved pilot')
    report = _read_report(previous, 'integrated_italian_subtitle_pilot')
    if (report.get('status') != 'complete_experimental_requires_review'
            or report.get('recognition_condition') != 'saved-v1'):
        raise ValueError('Complete the saved-recognition downstream pilot before fresh ASR')
    claim = {'schema_version': 1, 'kind': 'single_fresh_whisper_claim',
        'audio_sha256': AUDIO_SHA256, 'pilot_directory': str(destination.resolve()),
        'previous_pilot': file_identity(previous), 'created_at': utc_now(),
        'reason': 'Historical V1 lacks native recognition words; one bounded run captures evidence before reading adjustments'}
    # Exclusive creation intentionally survives failure; this is an execution
    # bound, not a latest-run pointer or a general checkpoint framework.
    import json
    with (STORAGE / 'fresh-whisper.claim.json').open('x') as stream:
        json.dump(claim, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    return claim


def _new_output(root: Path) -> None:
    root = root.resolve()
    if not root.is_relative_to(STORAGE.resolve()):
        raise ValueError('All pilot output must stay in new Phase 5.0 benchmark storage')
    for parent in (root, *root.parents):
        if parent == STORAGE.resolve().parent:
            break
        if (parent / 'manifest.json').exists():
            raise ValueError('Never append output inside a finalized benchmark artifact')


def _reuse_stage(previous: dict | None, key: str, source: Path, units: Path | None = None) -> dict | None:
    if previous is None:
        return None

    stage = previous['stages'][key]
    identity = stage['report' if key == 'translation' else 'artifact']
    path = Path(identity['path'])
    if sha256_file(path) != identity['sha256']:
        raise ValueError('Explicit reusable GPU artifact changed')
    directory = path.parent.parent
    # Stage manifests bind all files, including the actual worker snapshots.
    manifest = read_json(directory / 'manifest.json')
    for name, digest in manifest['files'].items():
        item = (directory / name).resolve(strict=True)
        if not item.is_relative_to(directory.resolve()) or sha256_file(item) != digest:
            raise ValueError('Reusable stage manifest differs')
    result = read_json(path)
    if (result.get('status') != 'complete' or not result.get('operational_success')
            or result.get('mode') != key or result['source_identity']['sha256'] != sha256_file(source)
            or result['audio_identity']['sha256'] != AUDIO_SHA256
            or units is not None and result['contract']['frozen_units']['sha256'] != sha256_file(units)):
        raise ValueError('Reusable GPU stage is incompatible with exact current inputs')
    return {**stage, 'reused': True, 'complete_stage_wall_seconds': 0.0,
            'originating_stage_wall_seconds': stage['complete_stage_wall_seconds']}


def run_pilot(recognition: str, output_root: Path, *, previous_pilot: Path | None = None,
              reuse_stages: Path | None = None) -> Path:
    """One explicit 60-second invocation. No scanner, database or latest-run lookup."""
    from .dialogue import load_dialogue, reconstruct_dialogue
    from .frozen_translation import freeze_multilingual_units
    from .hierarchical_alignment import propose_hierarchical
    from .hierarchical_subtitles import reconstruct_hierarchical
    from .integrated_runtime import execute_stage
    from .subtitle_reconstruction import reconstruct_translation
    from .display_timing import optimize_display_intervals

    if recognition not in {'saved-v1', 'fresh-whisper'}:
        raise ValueError('Select the saved recognition pilot or the single authorized fresh Whisper explicitly')
    root = output_root.resolve()
    _new_output(root)
    reuse = None
    if reuse_stages is not None:
        from .alignment_pilot import _read_report
        reuse = _read_report(reuse_stages.resolve(strict=True), 'integrated_italian_subtitle_pilot')
        if recognition != 'saved-v1' or reuse.get('recognition_condition') != recognition:
            raise ValueError('Focused continuation only reuses completed saved-V1 GPU stages')
    started = time.perf_counter()
    destination = _directory(root, 'italian-' + recognition + '-')
    report = {'schema_version': 1, 'kind': 'integrated_italian_subtitle_pilot', 'version': VERSION,
              'recognition_condition': recognition, 'status': 'running', 'created_at': utc_now(), 'stages': {}}
    if reuse_stages is not None:
        report['explicit_reused_execution'] = file_identity(reuse_stages)
    try:
        binding = verify_original()
        write_json(destination / 'input-binding.json', binding)
        report['input_binding'] = file_identity(destination / 'input-binding.json')
        if recognition == 'saved-v1':
            original = read_json(HISTORICAL / 'transcript.json')
            recognition_identity = binding['historical_transcript']
            report['stages']['recognition'] = {'reused': True, 'artifact': recognition_identity,
                'native_word_evidence': 'unavailable in historical V1; supplied-text alignment is separate'}
        else:
            report['fresh_recognition_claim'] = _claim_native_once(previous_pilot, destination)
            tick = time.perf_counter()
            native_stage = execute_stage('whisper_native', audio_path=Path(binding['audio']['path']),
                transcript_path=None, output_root=destination / 'stages', lineage=binding['audio_lineage'])
            native_report = native_stage / 'output' / 'report.json'
            original = read_json(native_report)['transcript']
            recognition_identity = file_identity(native_report)
            report['stages']['recognition'] = {'reused': False, 'artifact': recognition_identity,
                'complete_stage_wall_seconds': time.perf_counter() - tick}
        source_path = destination / 'source.it.json'
        write_json(source_path, prepare_source(original, recognition_identity, binding['audio_lineage'],
                   provenance='asr_v1' if recognition == 'saved-v1' else 'asr_experimental'))
        need_forced = recognition == 'saved-v1'
        if recognition == 'fresh-whisper':
            report['native_timing_suitability'] = native_timing_suitability(read_json(native_report))
            need_forced = not report['native_timing_suitability']['suitable']
        if need_forced:
            tick = time.perf_counter()
            reused = _reuse_stage(reuse, 'forced_alignment', source_path)
            if reused:
                report['stages']['forced_alignment'] = reused
                native_report = Path(reused['artifact']['path'])
            else:
                acoustic_stage = execute_stage('forced_alignment', audio_path=Path(binding['audio']['path']),
                    transcript_path=source_path, output_root=destination / 'stages', lineage=binding['audio_lineage'])
                native_report = acoustic_stage / 'output' / 'report.json'
                report['stages']['forced_alignment'] = {'artifact': file_identity(native_report),
                    'complete_stage_wall_seconds': time.perf_counter() - tick}
        acoustic = _acoustic(native_report, source_path, binding['audio'])
        write_json(destination / 'source-timing.json', acoustic)
        tick = time.perf_counter()
        reconstruction = reconstruct_dialogue(load_dialogue(source_path, contract_version='multilingual-v2'), **GROUPING)
        write_json(destination / 'dialogue.it.json', reconstruction)
        units_path = destination / 'frozen-units.it.json'
        write_json(units_path, freeze_multilingual_units(reconstruction, source_path))
        report['stages']['grouping'] = {'wall_seconds': time.perf_counter() - tick,
            'units': file_identity(units_path), 'unit_count': len(reconstruction['translation_units']), 'configuration': GROUPING}
        tick = time.perf_counter()
        reused = _reuse_stage(reuse, 'translation', source_path, units_path)
        if reused:
            report['stages']['translation'] = reused
            translation_stage = Path(reused['report']['path']).parent.parent
        else:
            translation_stage = execute_stage('translation', audio_path=Path(binding['audio']['path']),
                transcript_path=source_path, frozen_units_path=units_path, output_root=destination / 'stages', lineage=binding['audio_lineage'])
            report['stages']['translation'] = {'report': file_identity(translation_stage / 'output' / 'report.json'),
                'complete_stage_wall_seconds': time.perf_counter() - tick}
        targets, pairs = [], []
        for language in ('en', 'bg'):
            path = translation_stage / 'output' / ('translation.' + language + '.json')
            document = read_json(path)
            targets.append(file_identity(path))
            for unit in document['units']:
                pairs.append({'pair_id': 'elisa--' + language + '--' + unit['unit_id'], 'unit_id': unit['unit_id'],
                    'target_language': language, 'source_text': unit['source_text'], 'target_text': unit['text']})
        contract_path = destination / 'correspondence-inputs.json'
        write_json(contract_path, {'schema_version': 1, 'kind': 'integrated_correspondence_inputs',
            'contract_version': 'multilingual-v2', 'source': file_identity(source_path), 'units': file_identity(units_path),
            'targets': targets, 'pairs': pairs})
        tick = time.perf_counter()
        alignment_path = _run_alignment(contract_path, destination)
        report['stages']['correspondence'] = {'report': file_identity(alignment_path),
            'complete_stage_wall_seconds': time.perf_counter() - tick}
        alignments = read_json(alignment_path)['pairs']
        exports = []
        for language in ('en', 'bg'):
            v1 = HISTORICAL / 'subtitles' / ('sample.ai.' + language + '.srt')
            copied = destination / ('v1.' + language + '.clip-relative.srt')
            shutil.copyfile(v1, copied)
            write_text(destination / ('v1.' + language + '.media-relative.srt'), shift_srt(v1.read_text(), 180.0))
            exports.append({'condition': 'v1.' + language, 'srt': file_identity(copied), 'original': file_identity(v1)})
            target_path = translation_stage / 'output' / ('translation.' + language + '.json')
            core = reconstruct_translation(read_json(target_path), read_json(units_path), read_json(source_path),
                translation_identity=file_identity(target_path), contract_version='multilingual-v2',
                audio_identity={**binding['audio_lineage'], 'clip_start_seconds': 180.0})
            proposals = [propose_hierarchical(unit, next(pair for pair in alignments
                if pair['unit_id'] == unit['unit_id'] and pair['target_language'] == language)) for unit in core['units']]
            strict = reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)
            optimized = optimize_display_intervals(strict, acoustic)
            exports.append(_export(destination, 'v2.' + language + '.strict', strict))
            exports.append(_export(destination, 'v2.' + language + '.display', optimized))
        report['exports'] = exports
        report['pipeline_wall_seconds_before_playback'] = time.perf_counter() - started
        report['playback'] = _playback(destination, binding, exports)
        report['status'] = 'complete_experimental_requires_review'
        report['complete_pipeline_wall_seconds_before_finalization'] = time.perf_counter() - started
        report['source'] = file_identity(source_path)
        report['acoustic'] = file_identity(destination / 'source-timing.json')
        report['publication_eligible'] = False
        report['evaluation_references_or_automatic_corrections'] = False
    except Exception as error:
        report.update(status='failed', error={'type': type(error).__name__, 'message': str(error)},
                      complete_wall_seconds_before_failure=time.perf_counter() - started)
        raise
    finally:
        write_json(destination / 'report.json', report)
        sources = destination / 'runtime-sources'
        sources.mkdir(exist_ok=True)
        for name in ('integrated_pilot.py', 'integrated_runtime.py', 'dialogue.py', 'multilingual_contract.py',
                     'frozen_translation.py', 'subtitle_reconstruction.py', 'hierarchical_alignment.py',
                     'hierarchical_subtitles.py', 'display_timing.py'):
            path = Path(__file__).with_name(name)
            if path.exists():
                (sources / name).write_bytes(path.read_bytes())
        _manifest(destination, {'historical_manifest': file_identity(HISTORICAL / 'manifest.json')})
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recognition', choices=('saved-v1', 'fresh-whisper'))
    parser.add_argument('--alignment-worker', type=Path)
    parser.add_argument('--previous-pilot', type=Path, help='Exact completed saved-V1 pilot report required before the one fresh recognition')
    parser.add_argument('--reuse-stages', type=Path, help='Exact saved-V1 execution whose successful GPU stages are reusable')
    parser.add_argument('--output-root', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.alignment_worker:
        if args.recognition:
            parser.error('Select one worker or pilot mode')
        alignment_worker(args.alignment_worker, args.output_root)
    elif args.recognition:
        print(run_pilot(args.recognition, args.output_root, previous_pilot=args.previous_pilot, reuse_stages=args.reuse_stages))
    else:
        parser.error('An explicit bounded recognition condition is required')
    return 0


if __name__ == '__main__':
    sys.exit(main())
