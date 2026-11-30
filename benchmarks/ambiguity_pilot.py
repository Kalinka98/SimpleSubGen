"""Specific saved Italian pilot reconstruction; CPU only and no model loaders."""
from __future__ import annotations

import argparse
import copy
import json
import resource
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from .alignment_pilot import _directory, _manifest, _read_report
from .artifacts import file_identity, read_json, utc_now, write_json, write_text

PILOT = Path('data/benchmarks/phase50-20261130/italian-fresh-whisper-20261130T105325-d1c8eceb967e/report.json')
STORAGE = Path('data/benchmarks/phase51-20261130')
VERSION = 'ambiguity-pilot-v1'


def _verified(identity: dict) -> Path:
    path = Path(identity['path']).resolve(strict=True)
    if file_identity(path)['sha256'] != identity['sha256']:
        raise ValueError('Exact saved pilot artifact hash changed')
    return path


def load_saved_pilot(path: Path) -> tuple[dict, dict, dict]:
    """Rebuild both strict controls from exact frozen inputs and saved matrices."""
    from .hierarchical_alignment import propose_hierarchical
    from .hierarchical_subtitles import reconstruct_hierarchical
    from .integrated_pilot import validate_correspondence_inputs
    from .subtitle_reconstruction import reconstruct_translation

    path = path.resolve(strict=True)
    if path != PILOT.resolve(strict=True):
        raise ValueError('This iteration accepts only the exact approved fresh Italian pilot')
    report = _read_report(path, 'integrated_italian_subtitle_pilot')
    if report.get('recognition_condition') != 'fresh-whisper' or report.get('status') != 'complete_experimental_requires_review':
        raise ValueError('The approved completed fresh recognition pilot is required')
    contract_path = path.parent / 'correspondence-inputs.json'
    contract = read_json(contract_path)
    validate_correspondence_inputs(contract)
    source = read_json(_verified(contract['source']))
    units = read_json(_verified(contract['units']))
    saved = _read_report(path.parent / 'cpu-correspondence/report.json', 'integrated_multilingual_correspondence')
    if _verified(saved['inputs']) != contract_path.resolve():
        raise ValueError('Saved embeddings identify another exact input contract')
    acoustic = json.loads((path.parent / 'source-timing.json').read_text(encoding='utf-8'))
    _verified(acoustic['identity'])
    _verified(acoustic['audio_identity'])
    _verified(report['input_binding'])
    expected_pairs = [{k: p[k] for k in ('pair_id', 'unit_id', 'target_language', 'source_text', 'target_text')}
                      for p in saved['pairs']]
    if expected_pairs != contract['pairs']:
        raise ValueError('Saved matrix ownership differs from the exact generated targets')
    controls = {}
    for target_identity in contract['targets']:
        target = read_json(_verified(target_identity))
        language = target['language']
        core = reconstruct_translation(target, units, source, translation_identity=target_identity,
            audio_identity={**source['audio_lineage'], 'clip_start_seconds': 180.0}, contract_version='multilingual-v2')
        pairs = {pair['unit_id']: pair for pair in saved['pairs'] if pair['target_language'] == language}
        proposals = [propose_hierarchical(unit, pairs[unit['unit_id']]) for unit in core['units']]
        strict = read_json(path.parent / f'v2.{language}.strict.json')['reconstruction']
        rebuilt = reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)
        # DP wall measurements differ; identity-bearing hypotheses and outputs do not.
        for original, candidate in zip(strict['units'], rebuilt['units'], strict=True):
            saved_proposal = original['hierarchical_correspondence']
            new_proposal = candidate['hierarchical_correspondence']
            if {k: v for k, v in saved_proposal.items() if k != 'performance'} != {
                    k: v for k, v in new_proposal.items() if k != 'performance'}:
                raise ValueError('Retained paths cannot be reproduced from exact saved lexical evidence')
            if original['draft_cues'] != candidate['draft_cues']:
                raise ValueError('Saved strict cue ownership or timing differs from the exact native inputs')
        if (strict['translation_identity'] != target_identity
                or strict['content_coverage'] != rebuilt['content_coverage']
                or strict['core_reconstruction_id'] != core['reconstruction_id']):
            raise ValueError('Strict control differs from the exact frozen source/candidate/core')
        controls[language] = strict
    if set(controls) != {'en', 'bg'}:
        raise ValueError('Both exact approved target languages are required')
    return report, acoustic, controls


def _playback(destination: Path, old: Path, rows: list[dict], clip: Path) -> list[dict]:
    """Reuse existing media bytes; create commands, never another video clip."""
    output = destination / 'playback'
    output.mkdir()
    items = []
    for row in rows:
        stem, subtitle = row['condition'], Path(row['srt']['path'])
        coverage = row['coverage']
        banner = f"EXPERIMENTAL PARTIAL {coverage['timed_characters']}/{coverage['target_characters']} chars timed"
        escaped = str(subtitle).replace('\\', '\\\\').replace(':', '\\:').replace("'", "'\\''")
        filters = f"subtitles=filename='{escaped}',drawtext=text='{banner}':x=10:y=10:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.8"
        argv = ['ffplay', '-autoexit', '-vf', filters, str(clip)]
        script = output / (stem + '.sh')
        write_text(script, '#!/bin/sh\nexec ' + shlex.join(argv) + '\n')
        script.chmod(0o755)
        probe = ['ffprobe', '-v', 'error', '-count_packets', '-show_entries', 'stream=nb_read_packets', '-of', 'json', str(subtitle)]
        counted = subprocess.run(probe, check=True, capture_output=True, text=True, timeout=30)
        count = int(json.loads(counted.stdout)['streams'][0]['nb_read_packets'])
        if count != row['timed_cues']:
            raise ValueError('Serialized SRT cue count differs from exact coverage')
        check = ['ffmpeg', '-nostdin', '-v', 'error', '-i', str(clip), '-vf', filters, '-t', '0.2', '-an', '-f', 'null', '-']
        validation = subprocess.run(check, capture_output=True, text=True, timeout=60)
        write_text(output / (stem + '.stderr'), validation.stderr)
        if validation.returncode:
            raise ValueError('Saved-clip experimental subtitle playback graph failed')
        items.append({'condition': stem, 'argv': argv, 'script': file_identity(script),
            'ffprobe_cue_count': count, 'ffmpeg_returncode': validation.returncode,
            'v1_command': ['sh', str(old / 'playback' / f"v1.{stem.split('.')[1]}.sh")],
            'clip': file_identity(clip), 'new_clip_created': False})
    return items


def create_ambiguity_pilot(pilot: Path, output_root: Path) -> Path:
    from .ambiguity_timing import CONFIGURATION_SHA256 as COMMON_SHA, reconstruct_ambiguity_aware, optimize_ambiguity_display
    from .anchor_refinement import CONFIGURATION_SHA256 as LOCAL_SHA, refine_saved_anchors
    from .integrated_pilot import _export
    from .phrase_pilot import _summary

    started = time.perf_counter()
    output_root = output_root.resolve()
    if not output_root.is_relative_to(STORAGE.resolve()):
        raise ValueError('Use fresh Phase 5.1 application storage')
    before = time.perf_counter()
    original, acoustic, controls = load_saved_pilot(pilot)
    verification_seconds = time.perf_counter() - before
    destination = _directory(output_root, 'italian-ambiguity-')
    sources = destination / 'executed-sources'
    sources.mkdir()
    for name in ('ambiguity_pilot.py', 'ambiguity_timing.py', 'anchor_refinement.py',
                 'hierarchical_subtitles.py', 'display_timing.py', 'aligned_subtitles.py'):
        shutil.copyfile(Path(__file__).with_name(name), sources / name)
    exports, comparisons, runtime = [], [], []
    for language, strict in controls.items():
        for condition in ('strict', 'display'):
            path = pilot.parent / f'v2.{language}.{condition}.json'
            comparison = read_json(path)['reconstruction']
            comparisons.append({'language': language, 'condition': 'phase50_' + condition,
                                'evidence': file_identity(path), **_summary(comparison)})
        tick = time.perf_counter()
        common = reconstruct_ambiguity_aware(strict, acoustic)
        common_display = optimize_ambiguity_display(common, acoustic)
        runtime.append({'language': language, 'condition': 'common_envelope', 'cpu_wall_seconds': time.perf_counter() - tick})
        tick = time.perf_counter()
        local = refine_saved_anchors(strict, acoustic)
        runtime.append({'language': language, 'condition': 'saved_anchor_refinement', 'cpu_wall_seconds': time.perf_counter() - tick})
        for name, draft in [('common', common_display), ('anchors', local)]:
            if (draft['content_coverage']['target_characters'] != strict['content_coverage']['target_characters']
                    or [u['raw_output'] for u in draft['units']] != [u['raw_output'] for u in strict['units']]
                    or [u['hierarchical_correspondence'] for u in draft['units']] != [u['hierarchical_correspondence'] for u in strict['units']]):
                raise ValueError('Experimental policy changed raw target text or retained correspondence evidence')
            row = _export(destination, f'v2.{language}.{name}', draft)
            exports.append(row)
            comparisons.append({'language': language, **row})
    # Complete diagnosis was produced from saved source/generated text only.
    # It is optional review material, never read by reconstruction functions.
    diagnosis = Path('/tmp/phase51-correspondence-diagnosis.json')
    if diagnosis.is_file():
        shutil.copyfile(diagnosis, destination / 'original-unresolved-diagnosis.json')
    clip = pilot.parent / 'playback/original-0180-0240.mkv'
    playback = _playback(destination, pilot.parent, exports, clip.resolve(strict=True))
    report = {'schema_version': 1, 'kind': 'ambiguity_italian_pilot', 'version': VERSION,
        'created_at': utc_now(), 'input_pilot': file_identity(pilot),
        'source': copy.deepcopy(original['source']), 'acoustic': file_identity(pilot.parent / 'source-timing.json'),
        'saved_correspondence': file_identity(pilot.parent / 'cpu-correspondence/report.json'),
        'policy_configuration_sha256': {'common_envelope': COMMON_SHA, 'saved_anchor_refinement': LOCAL_SHA},
        'comparisons': comparisons, 'exports': exports, 'playback': playback,
        'runtime': {'identity_and_control_replay_seconds': verification_seconds, 'conditions': runtime,
            'function_wall_seconds_before_report_finalization': time.perf_counter() - started,
            'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'rss_scope': 'Whole current CPU process high water, including saved JSON parsing/copying; not per-stage allocation',
            'gpu_execution': False, 'model_loading_seconds': 0.0},
        'model_execution_performed': False, 'references_or_judgments_used': False,
        'new_media_extraction': False, 'publication_eligible': False,
        'limitations': ['Neither 95 percent coverage nor complete production acceptance is claimed',
            'All source timing remains estimated; no new acoustic or semantic verification',
            'Unresolved text survives in mandatory sidecars; partial SRT omits it for playback only']}
    write_json(destination / 'report.json', report)
    _manifest(destination, {'pilot': file_identity(pilot), 'clip': file_identity(clip)})
    for path in destination.rglob('*'):
        if path.is_file():
            path.chmod(0o555 if path.suffix == '.sh' else 0o444)
    for path in sorted(destination.rglob('*'), reverse=True):
        if path.is_dir():
            path.chmod(0o555)
    destination.chmod(0o555)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=PILOT)
    parser.add_argument('--output-root', type=Path, default=STORAGE)
    args = parser.parse_args(argv)
    print(create_ambiguity_pilot(args.pilot, args.output_root))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
