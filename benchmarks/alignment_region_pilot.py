"""Bounded offline comparison of unchanged full-group and local-region embeddings.

No labels, reference Bulgarian, timing selection, corrections or winner selection.
Run explicitly with the same isolated CPU interpreter as multilingual-align.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import os
from pathlib import Path
import resource
import time

from .alignment_pilot import METHODS, REVISION, _bound_inputs, _directory, _manifest, _read_report, offline_text_runtime
from .artifacts import file_identity, read_json, sha256_file, utc_now, write_json, write_text


def run_region_comparison(alignment_report: Path, output_root: Path) -> Path:
    from .alignment_regions import propose_regions
    from .multilingual_alignment import OfflineMultilingualAligner

    started = time.perf_counter()
    alignment_report = alignment_report.resolve(strict=True)
    full = _read_report(alignment_report, 'multilingual_alignment_pilot')
    packet_path = Path(full['inputs']['path'])
    if sha256_file(packet_path) != full['inputs']['sha256']:
        raise ValueError('Frozen full-group input packet changed')
    packet, scenes = _bound_inputs(packet_path)
    if [{k: p[k] for k in packet['pairs'][0]} for p in full['pairs']] != packet['pairs']:
        raise ValueError('Whole-group evidence differs from original frozen pairs')
    from .subtitle_pilot import _safe_output

    root = _safe_output(output_root, Path(packet['plan']['path']), Path(packet['state']['path']), scenes)
    if root.is_relative_to(alignment_report.parent):
        raise ValueError('Regional outputs must not change the whole-group run')
    acquisition_path = Path(full['model_acquisition']['path'])
    environment_path = Path(full['environment']['path'])
    if (sha256_file(acquisition_path) != full['model_acquisition']['sha256']
            or sha256_file(environment_path) != full['environment']['sha256']):
        raise ValueError('Original checkpoint/environment identity changed')
    acquisition, environment = read_json(acquisition_path), read_json(environment_path)
    if (acquisition['repository'] != 'google-bert/bert-base-multilingual-cased'
            or acquisition['revision'] != REVISION):
        raise ValueError('Only the explicitly authorized checkpoint/revision is supported')
    for row in acquisition['files']:
        if sha256_file(acquisition_path.parent / row['name']) != row['sha256']:
            raise ValueError('Original pinned checkpoint file changed')
    for row in environment['distributions']:
        if importlib.metadata.version(row['name']) != row['version']:
            raise ValueError('Execute inside the unchanged pinned CPU environment')
    proposals = [propose_regions(pair) for pair in full['pairs']]
    destination = _directory(root, 'alignment-region-comparison-')
    write_json(destination / 'inputs.json', {'schema_version': 1, 'kind': 'frozen_alignment_region_proposals',
               'whole_group_report': file_identity(alignment_report), 'pairs': proposals,
               'selection_uses_evaluation_judgments': False})
    for name, value in {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                        'HF_DATASETS_OFFLINE': '1', 'CUDA_VISIBLE_DEVICES': '',
                        'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4',
                        'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
                        'HF_HOME': str(destination / 'hf-state'),
                        'TRANSFORMERS_CACHE': str(destination / 'hf-state' / 'transformers')}.items():
        os.environ[name] = value
    observations = []
    # Every candidate region was already frozen without labels before importing/loading the model.
    with offline_text_runtime([acquisition_path.parent, environment_path.parent.parent / 'alignment-env', destination]):
        aligner = OfflineMultilingualAligner(acquisition_path.parent, model_revision=acquisition['revision'], threads=4)
        aligner.load()
        for pair in proposals:
            for region in pair['proposals']:
                evidence = aligner.align_pair(region['source_text'], region['target_text'])
                original = next(p for p in full['pairs'] if p['pair_id'] == pair['pair_identity']['pair_id'])
                for side in ('source', 'target'):
                    indices = region[side + '_word_indices']
                    tokens = evidence['tokenization'][side]['words']
                    if len(indices) != len(tokens):
                        raise ValueError('Regional word indices differ from original words')
                    offset = region[side + '_char_span'][0]
                    for token, index in zip(tokens, indices, strict=True):
                        word = original['evidence']['tokenization'][side]['words'][index]
                        if (token['text'] != word['text']
                                or [n + offset for n in token['char_span']] != word['char_span']):
                            raise ValueError('Regional tokenizer offsets do not map to exact original words')
                comparisons = {}
                for method in METHODS:
                    local = {(region['source_word_indices'][link['source_word_index']],
                              region['target_word_indices'][link['target_word_index']])
                             for link in evidence['methods'][method]['word_links']}
                    whole = {tuple(link) for link in region['whole_group_links'][method]}
                    comparisons[method] = {'whole_group_links': sorted(map(list, whole)),
                        'regional_links_in_original_word_indices': sorted(map(list, local)),
                        'retained_links': len(local & whole), 'removed_links': len(whole - local),
                        'added_links': len(local - whole), 'identical_link_sets': local == whole,
                        'correctness_assessed': False}
                observations.append({'pair_id': pair['pair_identity']['pair_id'], 'region': region,
                                     'regional_evidence': evidence, 'comparisons': comparisons})
    report = {'schema_version': 1, 'kind': 'alignment_region_comparison', 'status': 'complete',
        'created_at': utc_now(), 'whole_group_report': file_identity(alignment_report),
        'frozen_proposals': file_identity(destination / 'inputs.json'), 'regions': observations,
        'loading': aligner.load_telemetry, 'recorded_wall_seconds': time.perf_counter() - started,
        'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'limits': {'address_space_bytes': resource.getrlimit(resource.RLIMIT_AS),
                   'cpu_seconds': resource.getrlimit(resource.RLIMIT_CPU)},
        'implementation_sha256': {name: sha256_file(Path(__file__).with_name(name)) for name in
            ('alignment_region_pilot.py', 'alignment_regions.py', 'alignment_pilot.py', 'multilingual_alignment.py')},
        'evaluation_or_reference_inputs': False, 'subtitle_drafts_changed': False,
        'limitations': ['Regions are proposed from correlated existing word links, not independent verified correspondences.',
                       'Substrings preserve exact character offsets; link indices map back to original whole-group words.',
                       'Boundary exclusions and repetitions remain uncertain; changed links do not indicate improvement.',
                       'This sensitivity comparison neither chooses regions/algorithms for timing nor changes translations.',
                       'No ASR, translation, GPU, additional checkpoint or acoustic model is used.']}
    write_json(destination / 'report.json', report)
    lines = ['# Whole-group versus local-region CPU alignment', '',
             'Selection rules were fixed without evaluation labels. Both methods use the same original checkpoint. '
             'Link changes are context sensitivity, not evidence of correctness or an automatically selected improvement.', '',
             '| Pair | Region | Method | Original / local links | Retained / removed / added |',
             '| --- | --- | --- | ---: | ---: |']
    for item in observations:
        for method, c in item['comparisons'].items():
            lines.append(f"| {item['pair_id']} | {item['region']['region_id']} | {method} | "
                         f"{len(c['whole_group_links'])} / {len(c['regional_links_in_original_word_indices'])} | "
                         f"{c['retained_links']} / {c['removed_links']} / {c['added_links']} |")
    write_text(destination / 'report.md', '\n'.join(lines) + '\n')
    source_dir = destination / 'runtime-sources'
    source_dir.mkdir()
    for name, digest in report['implementation_sha256'].items():
        source = Path(__file__).with_name(name)
        if sha256_file(source) != digest:
            raise ValueError('Runtime implementation changed before finalization')
        (source_dir / name).write_bytes(source.read_bytes())
    _manifest(destination, {'whole_group_report': report['whole_group_report']})
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--alignment-report', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    args = parser.parse_args()
    print(run_region_comparison(args.alignment_report, args.output_root))


if __name__ == '__main__':
    main()
