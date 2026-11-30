"""Explicit saved-text CPU alignment and local draft reports, separate from production."""
from __future__ import annotations

import builtins
from contextlib import contextmanager
from datetime import UTC, datetime
import io
import os
from pathlib import Path
import resource
import shlex
import socket
import time
from uuid import uuid4

from .artifacts import file_identity, read_json, sha256_file, utc_now, write_json, write_text
from .subtitle_pilot import _bound_scenes, _safe_output

SCENES = ('groundhog-day-02', 'severance-01', 'severance-02', 'the-hateful-eight-03', 'world-war-z-03')
METHODS = ('mutual_argmax', 'itermax')
REVISION = '3f076fdb1ab68d5b2880cb87a0886f315b8146f8'


def _directory(root: Path, prefix: str) -> Path:
    path = root.resolve() / (prefix + datetime.now(UTC).strftime('%Y%m%dT%H%M%S') + '-' + uuid4().hex[:12])
    path.mkdir(parents=True, exist_ok=False)
    return path


def _manifest(directory: Path, inputs: dict) -> None:
    write_json(directory / 'manifest.json', {'schema_version': 1, 'kind': 'alignment_experiment_manifest',
        'files': {str(p.relative_to(directory)): sha256_file(p) for p in sorted(directory.rglob('*'))
                  if p.is_file() and p.name != 'manifest.json'}, 'inputs': inputs})


def _read_report(path: Path, kind: str) -> dict:
    report = read_json(path)
    manifest = read_json(path.parent / 'manifest.json')
    if report.get('kind') != kind or manifest['files'].get(path.name) != sha256_file(path):
        raise ValueError('Exact alignment report identity/manifest mismatch')
    for name, digest in manifest['files'].items():
        file = (path.parent / name).resolve(strict=True)
        if not file.is_relative_to(path.parent.resolve()) or sha256_file(file) != digest:
            raise ValueError('Alignment report artifact changed')
    return report


def _bound_inputs(path: Path) -> tuple[dict, list[dict]]:
    packet = read_json(path)
    manifest = read_json(path.parent / 'input-manifest.json')
    if (packet.get('kind') != 'multilingual_alignment_inputs'
            or manifest['files'].get(path.name) != sha256_file(path)):
        raise ValueError('Expected explicitly frozen English/generated-Bulgarian inputs')
    plan, state = Path(packet['plan']['path']), Path(packet['state']['path'])
    if sha256_file(plan) != packet['plan']['sha256'] or sha256_file(state) != packet['state']['sha256']:
        raise ValueError('Saved plan/state identity changed')
    _, scenes = _bound_scenes(plan, state, list(SCENES))
    expected = []
    for scene in scenes:
        binding = scene['binding']
        units = read_json(Path(binding['frozen_units']['path']))['units']
        outputs = read_json(Path(binding['candidate']['path']))['units']
        for index, (source, target) in enumerate(zip(units, outputs, strict=True)):
            expected.append({'pair_id': scene['sample_id'] + '--' + source['unit_id'],
                'sample_id': scene['sample_id'], 'unit_id': source['unit_id'],
                'source_text': source['text'], 'target_text': target['text'],
                'translation': binding['candidate'], 'translation_json_pointer': f'/units/{index}/text',
                'transcript': binding['transcript'], 'frozen_units': binding['frozen_units'],
                'job_id': scene['job_id'], 'run_id': binding['run_id']})
    if packet.get('pairs') != expected or len(expected) != 11:
        raise ValueError('Alignment inputs differ from exact eleven owned saved translation groups')
    return packet, scenes


@contextmanager
def offline_text_runtime(allowed_paths: list[Path]):
    """Block Python networking and unrelated benchmark artifacts during model work.

    Local-files-only loaders and the execution sandbox are additional controls.
    This guard is not a claim of kernel-enforced isolation of arbitrary native code.
    """
    roots = [p.resolve() for p in allowed_paths]
    benchmark_root = Path('data/benchmarks').resolve()
    originals = (builtins.open, io.open, os.open, socket.socket.connect,
                 socket.socket.connect_ex, socket.create_connection, socket.socket.sendto)

    def checked(path):
        if isinstance(path, (str, bytes, os.PathLike)):
            resolved = Path(os.fsdecode(path)).resolve()
            if resolved.is_relative_to(benchmark_root) and not any(
                    resolved == root or resolved.is_relative_to(root) for root in roots):
                raise PermissionError('Evaluation/reference/unrelated benchmark artifacts are outside alignment runtime inputs')

    def guarded_open(path, *args, **kwargs):
        checked(path)
        return originals[0](path, *args, **kwargs)

    def guarded_io(path, *args, **kwargs):
        checked(path)
        return originals[1](path, *args, **kwargs)

    def guarded_os(path, *args, **kwargs):
        if kwargs.get('dir_fd') is not None:
            raise PermissionError('Directory-relative native opens are outside the checked alignment input contract')
        checked(path)
        return originals[2](path, *args, **kwargs)

    def denied(*args, **kwargs):
        raise PermissionError('Alignment model execution is offline')

    builtins.open, io.open, os.open = guarded_open, guarded_io, guarded_os
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = denied
    socket.socket.sendto = denied
    try:
        yield
    finally:
        (builtins.open, io.open, os.open, socket.socket.connect,
         socket.socket.connect_ex, socket.create_connection, socket.socket.sendto) = originals


def run_alignment_pilot(inputs_path: Path, model_path: Path, environment_path: Path, output_root: Path) -> Path:
    from .multilingual_alignment import OfflineMultilingualAligner

    started = time.perf_counter()
    inputs_path, model_path, environment_path = (p.resolve(strict=True) for p in (inputs_path, model_path, environment_path))
    packet, scenes = _bound_inputs(inputs_path)
    _safe_output(output_root, Path(packet['plan']['path']), Path(packet['state']['path']), scenes)
    acquisition = read_json(model_path / 'acquisition.json')
    if acquisition['repository'] != 'google-bert/bert-base-multilingual-cased' or acquisition['revision'] != REVISION:
        raise ValueError('Only the explicitly authorized checkpoint/revision is supported')
    for row in acquisition['files']:
        if sha256_file(model_path / row['name']) != row['sha256']:
            raise ValueError('Pinned checkpoint file hash changed')
    environment = read_json(environment_path)
    expected = {d['name'].lower().replace('_', '-'): d['version'] for d in environment['distributions']}
    import importlib.metadata
    for name, version in expected.items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f'Execute inside the pinned isolated CPU environment: {name}')
    destination = _directory(output_root, 'multilingual-alignment-')
    for name, value in {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
                        'CUDA_VISIBLE_DEVICES': '', 'TOKENIZERS_PARALLELISM': 'false',
                        'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
                        'HF_HOME': str(destination / 'hf-state')}.items():
        os.environ[name] = value
    os.environ['TRANSFORMERS_CACHE'] = str(destination / 'hf-state' / 'transformers')
    observations = []
    with offline_text_runtime([inputs_path, model_path, environment_path.parent.parent / 'alignment-env', destination]):
        aligner = OfflineMultilingualAligner(model_path, model_revision=REVISION, threads=4)
        aligner.load()
        for pair in packet['pairs']:
            evidence = aligner.align_pair(pair['source_text'], pair['target_text'])
            observations.append({**pair, 'evidence': evidence})
    report = {'schema_version': 1, 'kind': 'multilingual_alignment_pilot', 'status': 'complete',
        'created_at': utc_now(), 'inputs': file_identity(inputs_path), 'model_acquisition': file_identity(model_path / 'acquisition.json'),
        'environment': file_identity(environment_path), 'pairs': observations,
        'loading': aligner.load_telemetry, 'wall_seconds': time.perf_counter() - started,
        'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'limits': {'address_space_bytes': resource.getrlimit(resource.RLIMIT_AS), 'cpu_seconds': resource.getrlimit(resource.RLIMIT_CPU)},
        'implementation_sha256': {name: sha256_file(Path(__file__).with_name(name)) for name in ('alignment_pilot.py', 'multilingual_alignment.py')},
        'offline_guards': ['local_files_only', 'HF offline environment', 'Python socket blocked', 'unrelated benchmark artifact opens blocked', 'non-escalated execution sandbox'],
        'reference_or_judgment_inputs': False, 'asr_or_translation_inference': False,
        'limitations': ['Similarities and agreement are correspondence evidence, not semantic correctness.',
                        'RSS is sampled process high-water memory, including imports, loading and model work; no GPU execution.',
                        'Independent evaluation judgments are not opened by this command.']}
    write_json(destination / 'report.json', report)
    lines = ['# Five-scene offline multilingual alignment', '',
             '| Pair | Source/target tokens | Mutual links | IterMax links | CPU seconds |',
             '| --- | --- | ---: | ---: | ---: |']
    for pair in observations:
        e = pair['evidence']
        lines.append(f"| {pair['pair_id']} | {e['tokenization']['source']['token_count_with_special_tokens']} / {e['tokenization']['target']['token_count_with_special_tokens']} | {len(e['methods']['mutual_argmax']['word_links'])} | {len(e['methods']['itermax']['word_links'])} | {e['telemetry']['pair_seconds']:.4f} |")
    write_text(destination / 'report.md', '\n'.join(lines) + '\n')
    _manifest(destination, {'inputs': report['inputs'], 'model': report['model_acquisition'], 'environment': report['environment']})
    return destination


def _alignment_units(pairs: list[dict]) -> list[dict]:
    """Adapt explicit word indices; retain the complete original similarity evidence."""
    return [{
        'unit_id': pair['unit_id'], 'source_text': pair['source_text'], 'target_text': pair['target_text'],
        'source_tokens': pair['evidence']['tokenization']['source']['words'],
        'target_tokens': pair['evidence']['tokenization']['target']['words'],
        'alignments': {method: [[link['source_word_index'], link['target_word_index']]
                               for link in pair['evidence']['methods'][method]['word_links']]
                       for method in METHODS},
        'original_evidence': pair['evidence'], 'pair_id': pair['pair_id'],
    } for pair in pairs]


def _inspection_graph(audio_path: Path, srt_path: Path, duration: float, coverage: dict) -> str:
    # These quoted filter option values undergo both graph and option parsing.
    # Reject metacharacters instead of emitting an incorrectly escaped inspection command.
    for path in (audio_path, srt_path):
        if any(c in str(path) for c in "'\\:[],;\n\r"):
            raise ValueError('Inspection path contains unsupported FFmpeg filter metacharacters')
    label = ('EXPERIMENTAL ' + ('COMPLETE' if coverage['status'] == 'complete_timed_draft' else 'PARTIAL')
             + f" - {coverage['timed_characters']}/{coverage['target_characters']} characters timed - see coverage JSON")
    return (f"color=c=black:s=1280x720:r=10:d={duration:.6f},"
            f"drawtext=text='{label}':x=20:y=20:fontsize=24:fontcolor=white,"
            f"subtitles=filename='{srt_path}'[out0];amovie=filename='{audio_path}'[out1]")


def create_aligned_drafts(alignment_report: Path, output_root: Path) -> Path:
    """Produce local, explicitly partial SRTs plus complete immutable ownership ledgers."""
    from .aligned_subtitles import export_draft_srt, reconstruct_aligned_drafts
    from .subtitle_reconstruction import reconstruct_translation

    started = time.perf_counter()
    alignment_report = alignment_report.resolve(strict=True)
    saved = _read_report(alignment_report, 'multilingual_alignment_pilot')
    inputs = Path(saved['inputs']['path'])
    if sha256_file(inputs) != saved['inputs']['sha256']:
        raise ValueError('Original frozen alignment packet changed')
    packet, scenes = _bound_inputs(inputs)
    if [{k: p[k] for k in packet['pairs'][0]} for p in saved['pairs']] != packet['pairs']:
        raise ValueError('Alignment evidence differs from exact saved pair identities')
    root = _safe_output(output_root, Path(packet['plan']['path']), Path(packet['state']['path']), scenes)
    if root.is_relative_to(alignment_report.parent):
        raise ValueError('Drafts must not be placed within the historical alignment run')
    destination = _directory(root, 'aligned-subtitle-drafts-')
    summaries = []
    for scene in scenes:
        binding = scene['binding']
        core = reconstruct_translation(
            read_json(Path(binding['candidate']['path'])),
            read_json(Path(binding['frozen_units']['path'])),
            read_json(Path(binding['transcript']['path'])),
            translation_identity=binding['candidate'], audio_identity=binding['english_lineage']['input_identity'])
        evidence = _alignment_units([pair for pair in saved['pairs'] if pair['sample_id'] == scene['sample_id']])
        for method in METHODS:
            draft = reconstruct_aligned_drafts(core, evidence, method=method)
            export = export_draft_srt(draft)
            stem = scene['sample_id'] + '.' + method
            write_json(destination / (stem + '.json'), {
                'schema_version': 1, 'kind': 'saved_aligned_subtitle_scene',
                'sample_id': scene['sample_id'], 'job_id': scene['job_id'], 'run_id': binding['run_id'],
                'binding': binding, 'audio': scene['audio'], 'alignment_report': file_identity(alignment_report),
                'reconstruction': draft, 'export': export,
            })
            # Coverage metadata must accompany even a zero-cue or partial SRT.
            write_text(destination / (stem + '.experimental.srt'), export['srt'])
            write_json(destination / (stem + '.coverage.json'), {
                'schema_version': 1, 'kind': 'experimental_subtitle_coverage',
                'sample_id': scene['sample_id'], 'method': method,
                **{k: v for k, v in export.items() if k != 'srt'},
                'evidence': file_identity(destination / (stem + '.json')),
                'srt': file_identity(destination / (stem + '.experimental.srt')),
            })
            commands = []
            if export['exported_cues']:
                # Only existing clip audio is opened, read-only by ffplay. No output media is created.
                audio_path = Path(scene['audio']['path']).resolve(strict=True)
                duration = binding['english_lineage']['input_identity']['clip_duration_seconds']
                graph = _inspection_graph(audio_path, destination / (stem + '.experimental.srt'), duration, export['coverage'])
                commands = ['ffplay', '-autoexit', '-f', 'lavfi', graph]
                write_text(destination / (stem + '.inspect.sh'),
                           '#!/bin/sh\n# EXPERIMENTAL PARTIAL DRAFT: read the adjacent coverage JSON before inspection.\n'
                           + 'exec ' + shlex.join(commands) + '\n')
            summaries.append({
                'sample_id': scene['sample_id'], 'method': method, 'job_id': scene['job_id'],
                'run_id': binding['run_id'], 'translation': binding['candidate'],
                'evidence': file_identity(destination / (stem + '.json')),
                'srt': file_identity(destination / (stem + '.experimental.srt')),
                'coverage_sidecar': file_identity(destination / (stem + '.coverage.json')),
                'coverage': export['coverage'], 'diagnostics': draft['diagnostics'],
                'timed_cues': len(export['exported_cues']), 'unresolved_cues': len(export['unresolved_content']),
                'inspection_argv': commands, 'publication_eligible': False,
            })
    report = {'schema_version': 1, 'kind': 'aligned_subtitle_draft_pilot', 'created_at': utc_now(),
              'status': 'experimental_requires_review', 'alignment': file_identity(alignment_report),
              'inputs': file_identity(inputs), 'scenes': summaries,
              'wall_seconds': time.perf_counter() - started,
              'model_execution': False, 'evaluation_judgments_used': False,
              'publication_eligible': False,
              'implementation_sha256': {name: sha256_file(Path(__file__).with_name(name)) for name in
                                       ('alignment_pilot.py', 'aligned_subtitles.py', 'subtitle_reconstruction.py', 'subtitle_formatting.py')},
              'limitations': [
                  'Correspondence is not semantic verification; fully linked incorrect expressions can still receive provisional display bounds.',
                  'Timing uses original reviewed English subtitle cue display intervals, never acoustic word timing.',
                  'Unmatched, diffuse, repeated-ambiguous, clipped or conflicting components abstain without deletion or retiming.',
                  'SRT includes supported timed subsets only; coverage sidecars and scene JSON account for all unresolved content.',
                  'Readability and synchronization diagnostics are evidence, not automatic repairs or publication approval.',
              ]}
    write_json(destination / 'report.json', report)
    lines = ['# Experimental aligned subtitle drafts', '',
             'Every SRT is experimental. Read its coverage sidecar: partial drafts omit unresolved text from display only; '
             'the complete unchanged translation remains in the scene JSON. Timing is source subtitle display evidence.', '',
             '| Scene | Method | Timed / total characters | Timed / unresolved cues | Status |',
             '| --- | --- | ---: | ---: | --- |']
    for scene in summaries:
        cov = scene['coverage']
        lines.append(f"| {scene['sample_id']} | {scene['method']} | {cov['timed_characters']} / {cov['target_characters']} | "
                     f"{scene['timed_cues']} / {scene['unresolved_cues']} | {cov['status']} |")
    lines += ['', 'Inspect existing audio with a temporary black subtitle display (no media file is created):', '', '```sh']
    lines += ['sh ' + shlex.quote(str(destination / (s['sample_id'] + '.' + s['method'] + '.inspect.sh')))
              for s in summaries if s['inspection_argv']]
    lines += ['```', '', 'Readability counts, exact cue bounds, reversible display maps, source records, original raw '
              'translation outputs and unresolved text are retained in the adjacent JSON files.']
    write_text(destination / 'report.md', '\n'.join(lines) + '\n')
    _manifest(destination, {'alignment': report['alignment'], 'inputs': report['inputs']})
    return destination
