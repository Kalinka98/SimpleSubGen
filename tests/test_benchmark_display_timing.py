"""Synthetic multilingual timing and bounded-display checks, without inference."""

import builtins
import copy
import unittest
from unittest.mock import patch

from benchmarks.aligned_subtitles import export_draft_srt
from benchmarks.display_timing import optimize_display_intervals
from benchmarks.hierarchical_subtitles import reconstruct_hierarchical
from tests.test_benchmark_hierarchical_subtitles import fixture, native_words


def multilingual(source='Resta.', target='Stay.', links=((0, 0),), *, language='en', records=None):
    core, proposals = fixture(source, target, list(links), records=records)
    core.update(contract_version='multilingual-v2', source_language='it', language=language)
    document = core['source_document']
    document.update(schema_version=1, kind='transcript', language='it', contract_version='multilingual-v2',
                    input_provenance='asr_v1', source_quality_tier='media_derived_asr_unverified',
                    source_identity={'sha256': 'e' * 64}, text=source,
                    audio_lineage={'audio_sha256': 'c' * 64, 'media_sha256': 'f' * 64,
                                   'audio_stream_index': 1, 'source_offset_seconds': 180.0,
                                   'clip_duration_seconds': 10.0, 'timeline': 'clip_relative'})
    acoustic = native_words(core)
    acoustic['source_identity'] = acoustic.pop('frozen_english_identity')
    acoustic.update(source_language='it', source_timing_kind='native_recognition_word')
    return core, proposals, acoustic


def strict(*args, intervals=None, **kwargs):
    core, proposals, acoustic = multilingual(*args, **kwargs)
    if intervals:
        for word, (start, end) in zip(acoustic['words'], intervals, strict=True):
            word.update(start_seconds=start, end_seconds=end)
    return reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic), acoustic


class MultilingualHierarchicalTimingTests(unittest.TestCase):
    def test_historical_default_display_and_acoustic_artifact_identity_stays_exact(self):
        # Captured from the committed Phase 4.2 implementation, before the
        # opt-in multilingual contract was introduced.
        expected = {'source_display': 'b0f1bd772c32220e55aa316e249e430a2e6d2618511393babf7a3b0102052f18',
                    'source_acoustic': '150fab84ef42921ba6109a7a4b7f865899a488f97ca7cef396ebc4bc095d9904'}
        core, proposals = fixture('Please stay here.', 'Моля остани тук.', [(1, 1)])
        for policy, identity in expected.items():
            with self.subTest(policy=policy):
                result = reconstruct_hierarchical(core, proposals, policy=policy,
                    acoustic=native_words(core) if policy == 'source_acoustic' else None)
                self.assertEqual(result['reconstruction_id'], identity)

    def test_italian_both_targets_preserve_native_provenance(self):
        for language, target in [('en', 'Stay.'), ('bg', 'Остани.')]:
            with self.subTest(language=language):
                result, acoustic = strict(target=target, language=language)
                self.assertEqual(result['contract_version'], 'multilingual-v2')
                self.assertEqual(result['source_language'], 'it')
                self.assertEqual(result['language'], language)
                cue = result['units'][0]['draft_cues'][0]
                self.assertEqual(cue['timing']['source_timing_kind'], 'native_recognition_word')
                self.assertEqual(cue['timing']['native_source_word_records'], acoustic['words'])
                self.assertIsNone(cue['timing']['target_word_timestamps'])
                self.assertEqual(export_draft_srt(result)['coverage']['timed_fraction'], 1.0)

    def test_forced_estimates_remain_distinct_from_recognition(self):
        core, proposals, acoustic = multilingual()
        acoustic['source_timing_kind'] = 'forced_alignment_estimate'
        result = reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)
        self.assertEqual(result['units'][0]['draft_cues'][0]['timing']['source_timing_kind'], 'forced_alignment_estimate')

    def test_legacy_contract_cannot_implicitly_admit_other_languages(self):
        core, proposals, acoustic = multilingual()
        core.pop('contract_version')
        with self.assertRaises(ValueError):
            reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)

    def test_unknown_contract_and_unsupported_routes_fail(self):
        for change in (lambda c: c.update(contract_version='future'),
                       lambda c: c.update(language='it'), lambda c: c.update(source_language='de'),
                       lambda c: c.update(language='fra')):
            core, proposals, acoustic = multilingual()
            change(core)
            with self.subTest(change=change), self.assertRaises(ValueError):
                reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)

    def test_source_requires_media_asr_provenance(self):
        for change in (lambda d: d.update(input_provenance='human_reviewed'),
                       lambda d: d.update(source_quality_tier='manually_verified_verbatim'),
                       lambda d: d.update(reference_text='forbidden')):
            core, proposals, acoustic = multilingual()
            change(core['source_document'])
            with self.subTest(change=change), self.assertRaises(ValueError):
                reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)

    def test_exact_new_source_language_hash_audio_and_provenance_required(self):
        for change in (lambda a: a.update(source_language='en'),
                       lambda a: a['source_identity'].update(sha256='0' * 64),
                       lambda a: a['audio_identity'].update(sha256='0' * 64),
                       lambda a: a.update(source_timing_kind='segment')):
            core, proposals, acoustic = multilingual()
            change(acoustic)
            with self.subTest(change=change), self.assertRaises(ValueError):
                reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)

    def test_proven_group_boundary_fragment_can_use_native_words(self):
        core, proposals, acoustic = multilingual()
        record = core['units'][0]['source_records'][0]
        record.update(clipped_source_record=True, original_record={'text': 'Prima. Resta.', 'start': 1.0, 'end': 5.0})
        record['saved_source_span']['recognition_char_span'] = [7, 13]
        result = reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)
        timing = result['units'][0]['draft_cues'][0]['timing']
        self.assertEqual(result['content_coverage']['timed_fraction'], 1.0)
        self.assertEqual(timing['asr_group_fragment_source_record_ids'], [record['record_id']])
        self.assertTrue(result['units'][0]['source_records'][0]['clipped_source_record'])
        self.assertIn('partitioned', ' '.join(timing['uncertainty']))

    def test_clipping_without_exact_group_partition_still_abstains(self):
        for change in (lambda r: r['saved_source_span'].update(recognition_char_span=[0, 6]),
                       lambda r: r['source_provenance_validation'].update(valid=False)):
            core, proposals, acoustic = multilingual()
            record = core['units'][0]['source_records'][0]
            record.update(clipped_source_record=True, original_record={'text': 'Prima. Resta.'})
            record['saved_source_span']['recognition_char_span'] = [7, 13]
            change(record)
            result = reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)
            self.assertEqual(result['content_coverage']['timed_characters'], 0)

    def test_group_fragment_does_not_override_invalid_native_boundary(self):
        core, proposals, acoustic = multilingual()
        record = core['units'][0]['source_records'][0]
        record.update(clipped_source_record=True, original_record={'text': 'Prima. Resta.'})
        record['saved_source_span']['recognition_char_span'] = [7, 13]
        acoustic['words'][0]['flags'] = ['zero_duration']
        result = reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)
        self.assertEqual(result['content_coverage']['timed_characters'], 0)


class BoundedDisplayTests(unittest.TestCase):
    def test_short_supported_cue_extends_with_complete_audit_and_immutable_inputs(self):
        result, acoustic = strict(target='Stay here.', intervals=[(1.0, 1.2)])
        before = copy.deepcopy((result, acoustic))
        optimized = optimize_display_intervals(result, acoustic)
        cue = optimized['units'][0]['draft_cues'][0]
        self.assertEqual(cue['timing']['immutable_acoustic_bounds'], {'start_seconds': 1.0, 'end_seconds': 1.2})
        self.assertEqual(cue['timing']['end_seconds'], 1.7)
        self.assertEqual(cue['timing']['start_seconds'], 0.75)
        self.assertEqual(cue['timing']['native_source_word_records'], acoustic['words'])
        self.assertEqual(cue['timing']['source_word_timestamps'], acoustic['words'])
        self.assertIsNone(cue['timing']['target_word_timestamps'])
        self.assertEqual(optimized['content_coverage'], result['content_coverage'])
        self.assertEqual(cue['display_adjustment']['status'], 'extended')
        self.assertIn('min_duration_seconds', cue['display_adjustment']['remaining_unsatisfied_constraints'])
        self.assertEqual((result, acoustic), before)

    def test_satisfactory_cue_is_not_stretched(self):
        result, acoustic = strict(intervals=[(1.0, 3.0)])
        optimized = optimize_display_intervals(result, acoustic)
        self.assertEqual(optimized['display_adjustment']['adjusted_cue_count'], 0)
        self.assertEqual(optimized['units'][0]['draft_cues'][0]['timing']['start_seconds'], 1.0)
        self.assertEqual(optimized['units'][0]['draft_cues'][0]['timing']['end_seconds'], 3.0)

    def test_clip_bounds_cap_extension(self):
        for start, end in [(0.0, 0.1), (9.9, 10.0)]:
            with self.subTest(interval=(start, end)):
                result, acoustic = strict(intervals=[(start, end)])
                optimized = optimize_display_intervals(result, acoustic)
                timing = optimized['units'][0]['draft_cues'][0]['timing']
                self.assertGreaterEqual(timing['start_seconds'], 0.0)
                self.assertLessEqual(timing['end_seconds'], 10.0)

    def test_neighbor_native_word_estimate_bounds_extension_even_when_flagged(self):
        result, acoustic = strict('Resta. Vai.', 'Stay. Go.', [(0, 0), (1, 1)],
                                  intervals=[(1.0, 1.2), (2.0, 2.2)])
        # A saved unmatched record is still an estimate of possible speech.
        other = {'word_id': 10, 'canonical_char_span': None, 'source_text': None,
                 'start_seconds': 1.35, 'end_seconds': 1.55, 'flags': ['unmatched_native_text']}
        acoustic['words'].append(other)
        optimized = optimize_display_intervals(result, acoustic)
        cue = optimized['units'][0]['draft_cues'][0]
        self.assertLessEqual(cue['timing']['end_seconds'], 1.35)
        self.assertFalse(cue['display_adjustment']['neighbor_source_evidence']['right']['reliable_for_policy'])

    def test_extensions_share_existing_display_gap_without_overlap(self):
        result, acoustic = strict('Resta. Vai.', 'Stay. Go.', [(0, 0), (1, 1)],
                                  intervals=[(1.0, 1.2), (1.6, 1.8)])
        optimized = optimize_display_intervals(result, acoustic)
        cues = optimized['units'][0]['draft_cues']
        self.assertEqual(len(cues), 2)
        self.assertGreaterEqual(cues[1]['timing']['start_seconds'] - cues[0]['timing']['end_seconds'], 0.08 - 1e-12)
        self.assertEqual(export_draft_srt(optimized)['coverage'], export_draft_srt(result)['coverage'])

    def test_unresolved_target_phrase_never_receives_invented_timing(self):
        result, acoustic = strict('Resta. Vai.', 'Stay. Unsupported. Go.', [(0, 0), (1, 2)],
                                  intervals=[(1.0, 1.2), (2.0, 2.2)])
        optimized = optimize_display_intervals(result, acoustic)
        self.assertEqual(optimized['content_coverage'], result['content_coverage'])
        self.assertEqual(optimized['unresolved_content'], result['unresolved_content'])
        self.assertNotIn('Unsupported', export_draft_srt(optimized)['srt'])
        for cue in optimized['units'][0]['draft_cues']:
            if cue['timing']['status'] == 'unresolved':
                self.assertNotIn('display_adjustment', cue)

    def test_configurable_caps_and_disabled_extensions(self):
        result, acoustic = strict(intervals=[(1.0, 1.1)])
        optimized = optimize_display_intervals(result, acoustic,
            configuration={'max_pre_extension_seconds': 0.0, 'max_post_extension_seconds': 0.1})
        timing = optimized['units'][0]['draft_cues'][0]['timing']
        self.assertEqual(timing['start_seconds'], 1.0)
        self.assertAlmostEqual(timing['end_seconds'], 1.2)
        disabled = optimize_display_intervals(result, acoustic,
            configuration={'max_pre_extension_seconds': 0.0, 'max_post_extension_seconds': 0.0})
        self.assertEqual(disabled['display_adjustment']['adjusted_cue_count'], 0)

    def test_invalid_configs_identity_mismatches_and_reapplication_fail(self):
        result, acoustic = strict()
        for config in ({'other': 1}, {'max_pre_extension_seconds': -1},
                       {'max_post_extension_seconds': float('nan')}, {'max_pre_extension_seconds': True}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                optimize_display_intervals(result, acoustic, configuration=config)
        for change in (lambda a: a['identity'].update(sha256='0' * 64),
                       lambda a: a['source_identity'].update(sha256='0' * 64),
                       lambda a: a['audio_identity'].update(sha256='0' * 64),
                       lambda a: a['words'][0].update(end_seconds=8.0)):
            changed = copy.deepcopy(acoustic)
            change(changed)
            with self.subTest(change=change), self.assertRaises(ValueError):
                optimize_display_intervals(result, changed)
        optimized = optimize_display_intervals(result, acoustic)
        with self.assertRaises(ValueError):
            optimize_display_intervals(optimized, acoustic)

    def test_unowned_estimate_inside_strict_cue_blocks_extension(self):
        result, acoustic = strict(intervals=[(1.0, 1.2)])
        acoustic['words'].append({'word_id': 10, 'canonical_char_span': None, 'source_text': None,
                                 'start_seconds': 1.1, 'end_seconds': 1.15, 'flags': ['unmatched_native_text']})
        optimized = optimize_display_intervals(result, acoustic)
        self.assertEqual(optimized['display_adjustment']['adjusted_cue_count'], 0)
        row = optimized['display_adjustment']['adjustments'][0]
        self.assertEqual(row['neighbor_source_evidence']['existing_unowned_overlap_word_ids'], [10])

    def test_short_existing_gap_is_preserved_without_shrinking_acoustic_intervals(self):
        # The strict readability join can combine adjacent short cues; force
        # the unsupported intervening target phrase to preserve two candidates.
        result, acoustic = strict('Resta. Vai.', 'Stay. Unsupported. Go.', [(0, 0), (1, 2)],
                                  intervals=[(1.0, 1.2), (1.25, 1.45)])
        optimized = optimize_display_intervals(result, acoustic)
        timed = [c for c in optimized['units'][0]['draft_cues'] if c['timing']['status'] == 'provisional_source_cue']
        self.assertEqual(timed[0]['timing']['end_seconds'], 1.2)
        self.assertEqual(timed[1]['timing']['start_seconds'], 1.25)
        self.assertTrue(timed[1]['inter_cue_gap']['below_provisional_minimum'])

    def test_deterministic_pure_operation_never_reads_references_or_models(self):
        result, acoustic = strict(intervals=[(1.0, 1.2)])
        with patch.object(builtins, 'open', side_effect=AssertionError('No external inputs')):
            first = optimize_display_intervals(result, acoustic)
            second = optimize_display_intervals(result, acoustic)
        self.assertEqual(first, second)
        self.assertFalse(first['evaluation_references_or_judgments_used'])
        self.assertFalse(first['policy']['source_gaps_are_silence'])


if __name__ == '__main__':
    unittest.main()
