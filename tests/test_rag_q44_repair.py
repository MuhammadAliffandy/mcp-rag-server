import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PineBioML.report.clinical_report import QUESTIONS
import repair_q44_rag as repair


class Q44RagRepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.passages = repair.retrieve_q44()
        cls.catalogue = repair.evidence_catalogue(cls.passages)

    def fixture_response(self):
        choices = repair.question_format(self.passages, self.catalogue)['json_schema']['schema']['properties']['evidence']['properties']
        return dict(screening='The software fixture mentions HIV testing before treatment.',
                    vaccination='The software fixture mentions influenza vaccination at the next visit.',
                    rationale='This is synthetic text for verifying output structure.',
                    evidence={key: dict(quote_id=slot['properties']['quote_id']['enum'][0]) for key, slot in choices.items()})

    def test_retrieval_uses_reviewed_adult_sources_and_blocks_original_failures(self):
        self.assertEqual({repair.reviewed_reference(p)['authority'] for p in self.passages}, {'AGA', 'BSG', 'ECCO'})
        self.assertEqual(len(repair.TARGETS), 42)
        fixture = self.fixture_response()
        self.assertEqual(len(repair.validate_response(fixture, self.passages, self.catalogue)['evidence']), 3)
        for field, value in [('screening', 'Testing and vaccination are recommended, with timing.'),
                             ('vaccination', 'The patient should receive influenza vaccination before'),
                             ('rationale', 'a' * 319 + '.')]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                repair.validate_response(dict(fixture, **{field: value}), self.passages, self.catalogue)
        bad = copy.deepcopy(fixture)
        bad['evidence']['S1']['quote_id'] = bad['evidence']['S2']['quote_id']
        with self.assertRaisesRegex(ValueError, 'different or unknown source'):
            repair.validate_response(bad, self.passages, self.catalogue)

    def test_retry_rejects_token_limit_even_when_json_parses(self):
        output = self.fixture_response()
        model = SimpleNamespace()
        calls = []

        def invoke(messages):
            calls.append(messages)
            reason = 'length' if len(calls) == 1 else 'stop'
            return SimpleNamespace(content=json.dumps(output), response_metadata=dict(done_reason=reason))

        model.bind = lambda **kwargs: SimpleNamespace(invoke=invoke)
        result = repair.generate_q44(model, {}, self.passages, self.catalogue, lambda _: None)
        self.assertEqual(result, output)
        self.assertEqual(len(calls), 2)
        self.assertIn('Model did not report a normal stop', calls[1][0][1])

    def test_targeted_recovery_rewrites_only_the_invalid_field(self):
        output = self.fixture_response()
        fields = []

        def bind(response_format, **kwargs):
            keys = response_format['json_schema']['schema']['required']
            fields.append(keys)
            if keys == list(repair.FIELDS):
                response = dict(output, rationale='')
            else:
                self.assertEqual(keys, ['rationale'])
                response = {'rationale': output['rationale']}
            return SimpleNamespace(invoke=lambda _: SimpleNamespace(content=json.dumps(response),
                                   response_metadata=dict(done_reason='stop')))

        result = repair.generate_q44(SimpleNamespace(bind=bind), {}, self.passages, self.catalogue, lambda _: None)
        self.assertEqual(result, output)
        self.assertEqual(fields, [list(repair.FIELDS), ['rationale']])

    def test_previous_version_checkpoints_reuse_37_and_generate_only_five(self):
        original = {}
        for pid in sorted(repair.PATIENT_IDS):
            original[pid] = dict(blocks={qid: dict(answer=f'Saved {pid} {qid}', patient_data_used=['existing'])
                                         for qid in QUESTIONS})
        summary = dict(age=40, sex='female', smoking='never smoker', current_medications=[], past_medications=[],
                       extent='left-sided colitis', total_mayo=None)
        summaries = {pid: summary for pid in original}
        model = SimpleNamespace(runtime_profile=lambda: dict(model='test'))
        seen = []

        def export(output, reports, progress):
            self.assertEqual(len(reports), 62)
            for pid, report in reports.items():
                before, after = original[pid]['blocks'], report['blocks']
                for key in before.keys() - {'Q2.3', repair.QUESTION}:
                    self.assertEqual(after[key], before[key])
                self.assertIn(f'Q2.2 answer: {before["Q2.2"]["answer"]}', after['Q2.3']['patient_data_used'])
                self.assertIn(f'Q2.3 answer: {before["Q2.3"]["answer"]}', after[repair.QUESTION]['patient_data_used'])
                self.assertEqual(after[repair.QUESTION]['answer'] != before[repair.QUESTION]['answer'], pid in repair.TARGETS)
            seen.append(output)
            return dict(status='COMPLETE')

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(repair, 'ClinicalDataset'), \
             patch.object(repair, 'prepare_reports', side_effect=lambda *a: (copy.deepcopy(original), summaries)), \
             patch.object(repair, 'retrieve_q44', return_value=self.passages), \
             patch.object(repair, 'generate_q44', return_value=self.fixture_response()) as generate, \
             patch.object(repair, 'export_review_archive', side_effect=export):
            with patch.object(repair, 'sha', return_value=repair.PREVIOUS_REPAIR_CODE):
                self.assertEqual(repair.run_repair(directory, model, lambda _: None)['status'], 'COMPLETE')
            self.assertEqual(generate.call_count, 42)
            cache = Path(directory) / 'rag_q44_repair/q44_checkpoints'
            missing = [8, 15, 32, 48, 62]
            for pid in missing:
                (cache / f'Patient_{pid}.json').unlink()
            self.assertEqual(len(list(cache.glob('*.json'))), 37)
            generate.reset_mock()
            self.assertEqual(repair.run_repair(directory, model, lambda _: None)['status'], 'COMPLETE')
            self.assertEqual(generate.call_count, 5)
            self.assertEqual([call.args[1]['previous_answers']['Q2.2'] for call in generate.call_args_list],
                             [f'Saved {pid} Q2.2' for pid in missing])
            self.assertEqual(len(seen), 2)


if __name__ == '__main__':
    unittest.main()
