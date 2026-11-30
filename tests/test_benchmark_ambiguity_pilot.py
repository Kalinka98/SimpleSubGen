"""CPU pilot orchestration contracts; all artifacts and process results synthetic."""

import contextlib
import copy
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import ambiguity_pilot as app
from benchmarks.artifacts import file_identity


@contextlib.contextmanager
def saved_tree():
    """Small saved-pilot contract with every inference function replaced."""
    with tempfile.TemporaryDirectory() as temporary, contextlib.ExitStack() as stack:
        root = Path(temporary)
        pilot = root / 'report.json'
        pilot.write_text('{}')
        contract_path = root / 'correspondence-inputs.json'
        contract_path.write_text('{}')

        def identity(name):
            return {'path': str(root / name), 'sha256': 'a' * 64}

        source_id, units_id = identity('source.json'), identity('units.json')
        targets = [identity('translation.en.json'), identity('translation.bg.json')]
        source = {'audio_lineage': {'audio_sha256': 'b' * 64,
                                   'clip_duration_seconds': 60.0,
                                   'source_offset_seconds': 180.0}}
        units = {'owned_source': 'frozen exact source bytes'}
        pairs = [{'pair_id': language + ':u000001', 'unit_id': 'u000001',
                  'target_language': language, 'source_text': 'Uno.',
                  'target_text': text}
                 for language, text in [('en', 'One.'), ('bg', 'Едно.')]]
        contract = {'source': source_id, 'units': units_id, 'targets': targets,
                    'pairs': copy.deepcopy(pairs)}
        saved = {'inputs': identity('correspondence-inputs.json'), 'pairs': copy.deepcopy(pairs)}
        acoustic = {'identity': identity('native.json'), 'audio_identity': identity('audio.wav')}
        (root / 'source-timing.json').write_text(json.dumps(acoustic))
        report = {'recognition_condition': 'fresh-whisper',
                  'status': 'complete_experimental_requires_review',
                  'input_binding': identity('binding.json')}
        proposal = {'regions': [{'kind': 'synthetic'}], 'performance': {'seconds': 0.1}}
        controls = {}
        documents = {str(contract_path): contract,
                     source_id['path']: source, units_id['path']: units}
        for target_id, language in zip(targets, ('en', 'bg'), strict=True):
            documents[target_id['path']] = {'language': language}
            controls[language] = {
                'translation_identity': target_id, 'core_reconstruction_id': 'core-' + language,
                'content_coverage': {'target_characters': 4},
                'units': [{'hierarchical_correspondence': copy.deepcopy(proposal), 'draft_cues': []}],
            }
            documents[str(root / f'v2.{language}.strict.json')] = {'reconstruction': controls[language]}

        def read_report(path, kind):
            return report if Path(path) == pilot else saved

        def rebuild_core(target, frozen, transcript, **kwargs):
            return {'reconstruction_id': 'core-' + target['language'],
                    'units': [{'unit_id': 'u000001'}]}

        def rebuild_strict(core, proposals, **kwargs):
            return {'content_coverage': {'target_characters': 4},
                    'units': [{'hierarchical_correspondence': copy.deepcopy(proposals[0]), 'draft_cues': []}]}

        stack.enter_context(patch.object(app, 'PILOT', pilot))
        stack.enter_context(patch.object(app, '_read_report', side_effect=read_report))
        read_json = stack.enter_context(patch.object(app, 'read_json', side_effect=lambda p: documents[str(p)]))
        verified = stack.enter_context(patch.object(app, '_verified', side_effect=lambda i: Path(i['path'])))
        validate = stack.enter_context(patch('benchmarks.integrated_pilot.validate_correspondence_inputs'))
        core = stack.enter_context(patch('benchmarks.subtitle_reconstruction.reconstruct_translation', side_effect=rebuild_core))
        stack.enter_context(patch('benchmarks.hierarchical_alignment.propose_hierarchical', return_value=proposal))
        stack.enter_context(patch('benchmarks.hierarchical_subtitles.reconstruct_hierarchical', side_effect=rebuild_strict))
        yield {'pilot': pilot, 'contract': contract, 'saved': saved, 'source': source,
               'source_id': source_id, 'units': units, 'units_id': units_id,
               'targets': targets, 'controls': controls, 'core': core,
               'read_json': read_json, 'verified': verified, 'validate': validate}


class AmbiguityPilotContractTests(unittest.TestCase):
    def test_saved_hash_is_checked_against_actual_file_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'synthetic.json'
            path.write_text('{"original":true}')
            identity = file_identity(path)
            self.assertEqual(app._verified(identity), path.resolve())
            path.write_text('{"original":false}')
            with self.assertRaisesRegex(ValueError, 'hash changed'):
                app._verified(identity)

    def test_only_exact_approved_pilot_path_is_allowed_before_reading_report(self):
        with saved_tree() as fixture, patch.object(app, '_read_report') as reader:
            alternative = fixture['pilot'].parent / 'other-report.json'
            alternative.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'exact approved fresh Italian pilot'):
                app.load_saved_pilot(alternative)
            reader.assert_not_called()

    def test_exact_frozen_source_units_and_candidate_identities_reach_core_replay(self):
        with saved_tree() as fixture:
            _, _, controls = app.load_saved_pilot(fixture['pilot'])
            self.assertEqual(set(controls), {'en', 'bg'})
            fixture['validate'].assert_called_once_with(fixture['contract'])
            self.assertEqual(fixture['core'].call_count, 2)
            for call, target in zip(fixture['core'].call_args_list, fixture['targets'], strict=True):
                self.assertIs(call.args[1], fixture['units'])
                self.assertIs(call.args[2], fixture['source'])
                self.assertEqual(call.kwargs['translation_identity'], target)
                self.assertEqual(call.kwargs['contract_version'], 'multilingual-v2')
            verified = [call.args[0] for call in fixture['verified'].call_args_list]
            self.assertIn(fixture['source_id'], verified)
            self.assertIn(fixture['units_id'], verified)
            self.assertTrue(all(target in verified for target in fixture['targets']))

    def test_changed_saved_core_or_retained_evidence_is_rejected(self):
        for field in ('core', 'path', 'cue'):
            with self.subTest(field=field), saved_tree() as fixture:
                control = fixture['controls']['en']
                if field == 'core':
                    control['core_reconstruction_id'] = 'different-core'
                elif field == 'path':
                    control['units'][0]['hierarchical_correspondence']['regions'][0]['kind'] = 'changed'
                else:
                    control['units'][0]['draft_cues'] = [{'text': 'changed'}]
                with self.assertRaisesRegex(ValueError, 'differs|cannot be reproduced'):
                    app.load_saved_pilot(fixture['pilot'])

    def test_matrix_contract_or_owned_target_mismatch_fails_before_core_replay(self):
        for field in ('contract', 'target'):
            with self.subTest(field=field), saved_tree() as fixture:
                if field == 'contract':
                    fixture['saved']['inputs']['path'] = str(fixture['pilot'].parent / 'another-contract.json')
                else:
                    fixture['saved']['pairs'][0]['target_text'] = 'Different target.'
                with self.assertRaisesRegex(ValueError, 'another exact input contract|ownership differs'):
                    app.load_saved_pilot(fixture['pilot'])
                fixture['core'].assert_not_called()

    def test_output_root_guard_runs_before_loading_saved_assets(self):
        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(app, 'load_saved_pilot') as loader:
            with self.assertRaisesRegex(ValueError, 'Phase 5.1 application storage'):
                app.create_ambiguity_pilot(Path('/synthetic/pilot.json'), Path(temporary))
            loader.assert_not_called()

    def test_playback_reuses_clip_and_rejects_serialized_cue_count_mismatch(self):
        for native_count in (1, 2):
            with self.subTest(native_count=native_count), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                destination = root / 'new-report'
                destination.mkdir()
                clip = root / 'existing-clip.mkv'
                clip.write_bytes(b'existing media sentinel')
                before = file_identity(clip)
                subtitle = destination / 'v2.en.anchors.srt'
                subtitle.write_text('1\n00:00:01,000 --> 00:00:02,000\nOne.\n')
                row = {'condition': 'v2.en.anchors', 'srt': file_identity(subtitle),
                       'coverage': {'timed_characters': 4, 'target_characters': 10}, 'timed_cues': 1}
                probe = subprocess.CompletedProcess([], 0,
                    stdout=json.dumps({'streams': [{'nb_read_packets': str(native_count)}]}), stderr='')
                decode = subprocess.CompletedProcess([], 0, stdout='', stderr='')
                with patch.object(app.subprocess, 'run', side_effect=[probe, decode]) as runner:
                    if native_count != 1:
                        with self.assertRaisesRegex(ValueError, 'cue count differs'):
                            app._playback(destination, root / 'old', [row], clip)
                        self.assertEqual(runner.call_count, 1)
                    else:
                        result = app._playback(destination, root / 'old', [row], clip)
                        self.assertFalse(result[0]['new_clip_created'])
                        self.assertEqual(result[0]['clip']['sha256'], before['sha256'])
                        self.assertEqual(result[0]['argv'][-1], str(clip))
                        self.assertIn(str(clip), Path(result[0]['script']['path']).read_text())
                        commands = [call.args[0] for call in runner.call_args_list]
                        self.assertEqual([command[0] for command in commands], ['ffprobe', 'ffmpeg'])
                        self.assertEqual(commands[1][-3:], ['-f', 'null', '-'])
                        self.assertEqual(commands[1][commands[1].index('-i') + 1], str(clip))
                self.assertEqual(file_identity(clip), before)
                self.assertEqual(list(destination.rglob('*.mkv')), [])

    def test_cli_calls_only_cpu_pilot_function_with_explicit_paths(self):
        with patch.object(app, 'create_ambiguity_pilot', return_value=Path('/synthetic/new-report')) as create, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            result = app.main(['--pilot', '/synthetic/pilot.json', '--output-root', '/synthetic/phase51'])
        self.assertEqual(result, 0)
        create.assert_called_once_with(Path('/synthetic/pilot.json'), Path('/synthetic/phase51'))
        self.assertEqual(output.getvalue().strip(), '/synthetic/new-report')

    def test_integrated_benchmark_cli_exposes_saved_cpu_command(self):
        from benchmarks.__main__ import main

        with patch.object(app, 'create_ambiguity_pilot', return_value=Path('/synthetic/new-report')) as create, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            result = main(['ambiguity-reconstruction'])
        self.assertEqual(result, 0)
        create.assert_called_once_with(app.PILOT, app.STORAGE)
        self.assertIn('/synthetic/new-report', output.getvalue())


if __name__ == '__main__':
    unittest.main()
