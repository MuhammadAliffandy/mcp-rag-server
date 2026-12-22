from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PineBioML.clinical import ClinicalDataset
from PineBioML.report.clinical_report import ModelOutputError
import repair_clinical_acceptance as repair


class ClinicalAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = ClinicalDataset()
        cls.summary = cls.dataset.summary(1, '2026-02-11')
        cls.blocks = {
            'Q2.2': {'answer': 'No.'},
            'Q2.3': {'answer': 'Not applicable: no adjustment is indicated (Q2.2).'},
            'Q6.2': {'answer': 'Synthetic maternal answer.'},
        }

    def check_output(self, question, answer, summary=None, blocks=None, patient=1, evidence=()):
        repair.validate_repair(dict(answer=answer, rationale='Synthetic rationale.', evidence=list(evidence)),
                               summary or self.summary, blocks or self.blocks, question, patient)

    def test_regressions_are_rejected_with_patient_context(self):
        samples = (
            ('Q4.2', 'Yes, with target drug level value and unit. Or: No current evidence supports TDM.'),
            ('Q4.2', 'Yes, proactive TDM for infliximab is appropriate.'),
            ('Q5.3', 'The patient should quit smoking and enhance physical activity.'),
            ('Q6.3', 'Synthetic maternal answer.'),
        )
        for question, answer in samples:
            with self.subTest(question=question, answer=answer), self.assertRaises(ValueError):
                self.check_output(question, answer)
        self.check_output('Q4.2', 'No. The supplied excerpt does not address TDM for the documented medication.')
        self.check_output('Q5.3', 'The patient can review suitable activity with the care team.')
        worked_example = self.dataset.summary(4, '2025-09-18')
        with self.assertRaisesRegex(ValueError, 'clinician-confirmed'):
            self.check_output('Q2.3', 'The recommended next option is to optimize current medication.',
                              summary=worked_example, patient=4)
        earlier_visit = self.dataset.summary(4, '2024-06-28')
        self.check_output('Q2.3', 'The recommended next option is to optimize current medication.',
                          summary=earlier_visit, patient=4)

    def test_tdm_requires_exact_amount_range_and_unit_in_quote(self):
        summary = deepcopy(self.summary)
        summary['current_medications'] = [{'name': 'infliximab'}]
        evidence = [{'quote': 'Synthetic fixture range 5–15 µg/mL.'}]
        self.check_output('Q4.2', 'Yes. The fixture range is 5-15 ug/mL.', summary=summary, evidence=evidence)
        for measured in ('5–15 mg/mL', '6–15 µg/mL'):
            with self.subTest(measured=measured), self.assertRaisesRegex(ValueError, 'selected source quotation'):
                self.check_output('Q4.2', f'Yes. The fixture range is {measured}.', summary=summary, evidence=evidence)

    def test_rag_screening_guard_separately_checks_timing_and_context(self):
        summary = deepcopy(self.summary)
        summary['current_medications'] = [{'name': 'Synthetic therapy', 'drug_class': 'biologic'}]
        vaccination = 'The synthetic fixture mentions influenza vaccination annually.'
        with self.assertRaisesRegex(ValueError, 'Address TB'):
            self.check_output('Q4.4', 'The synthetic fixture mentions hepatitis B testing at baseline.\n'
                              + vaccination, summary=summary)
        self.check_output('Q4.4', 'The synthetic fixture mentions an IGRA at baseline.\n' + vaccination,
                          summary=summary)

    def test_checkpoint_reuses_success_and_preserves_other_questions(self):
        report = {'blocks': {**deepcopy(self.blocks), 'Q5.3': {'answer': 'Original'}, 'Q5.1': {'answer': 'Old'}}}
        replacement = dict(answer='The patient can review suitable activity with the care team.', rationale='', evidence=[])
        original = deepcopy(report)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'checkpoint.json'
            selected = {'Q5.1': [], 'Q5.3': []}
            with patch.object(repair, 'regenerate', side_effect=[replacement, ModelOutputError('fixture')]):
                with self.assertRaises(ModelOutputError):
                    repair.repair_patient(1, ('Q5.1', 'Q5.3'), deepcopy(report), self.summary, selected,
                                          None, checkpoint, 'fixture', lambda _: None)
            with patch.object(repair, 'regenerate', return_value=replacement) as generate:
                repair.repair_patient(1, ('Q5.1', 'Q5.3'), report, self.summary, selected,
                                      None, checkpoint, 'fixture', lambda _: None)
                self.assertEqual([call.args[1] for call in generate.call_args_list], ['Q5.3'])
            for key in self.blocks:
                self.assertEqual(report['blocks'][key], original['blocks'][key])
            self.assertTrue(checkpoint.is_file())

    def test_builds_and_saves_plan_from_audited_server_reports(self):
        blocks = {key: {'answer': 'Synthetic fixture.', 'rationale': 'Synthetic fixture.'}
                  for key in repair.clinical.QUESTIONS}
        blocks['Q4.2']['answer'] = 'Yes, with target drug level value and unit.'
        blocks['Q4.4']['answer'] = 'Concrete screening at baseline.\nVaccination annually.'
        blocks['Q5.3']['answer'] = 'The patient should quit smoking and enhance activity.'
        for question in ('Q6.2', 'Q6.3'):
            blocks[question]['answer'] = 'Not applicable: synthetic fixture.'
        reports = {1: {'blocks': blocks}}
        summaries = {1: self.summary}
        model = SimpleNamespace(runtime_profile=lambda: {'model': 'fixture'})
        checksum = 'a' * 64
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'rag_q44_repair'
            source.mkdir()
            audit = dict(archive_sha256=checksum, status='PASS', manifest_checked=True,
                         verified_reports=62, matched_word_hashes=62)
            (source / 'archive_audit.json').write_text(json.dumps(audit))
            with patch.object(repair, 'load_verified_reports', return_value=(reports, summaries)) as load, \
                 patch.object(repair, 'select_passages', return_value={}), \
                 patch.object(repair, 'repair_patient') as regenerate, \
                 patch.object(repair, 'publish', return_value={'status': 'COMPLETE'}):
                self.assertEqual(repair.run_acceptance(directory, model, progress=lambda _: None)['status'], 'COMPLETE')
            self.assertEqual(load.call_args.args[2], checksum)
            self.assertEqual(regenerate.call_args.args[1], ('Q4.2', 'Q5.3'))
            plan = json.loads((Path(directory) / 'clinical_acceptance/acceptance_plan.json').read_text())
            self.assertEqual(plan['archive_sha256'], checksum)
            self.assertEqual(plan['patients'], {'1': ['Q4.2', 'Q5.3']})
            audit['matched_word_hashes'] = 61
            (source / 'archive_audit.json').write_text(json.dumps(audit))
            with self.assertRaisesRegex(ValueError, '62 verified'):
                repair.audited_archive_sha(directory)

    def test_q44_uses_separate_fields_and_retries_only_the_invalid_field(self):
        passages = repair.retrieve_q44()
        catalogue = repair.q44.evidence_catalogue(passages)
        evidence_properties = repair.q44.question_format(passages, catalogue)['json_schema']['schema']['properties']['evidence']['properties']
        choices = {key: {'quote_id': slot['properties']['quote_id']['enum'][0]}
                   for key, slot in evidence_properties.items()}
        draft = dict(screening='The test fixture mentions hepatitis B screening for this patient.',
                     vaccination='The test fixture mentions influenza vaccination annually.',
                     rationale='The test fixture checks whether independent prose survives a retry.', evidence=choices)
        summary = deepcopy(self.summary)
        summary['current_medications'] = [{'name': 'Synthetic therapy', 'drug_class': 'biologic',
                                           'dose': 1, 'frequency': 'once daily', 'route': 'oral',
                                           'start_date': '2025/01/01', 'years': 1.0}]
        blocks = {**deepcopy(self.blocks), 'Q4.4': {'heading': 'Q4.4 Fixture', 'flags': []}}
        requested = []

        def bind(response_format, **kwargs):
            required = response_format['json_schema']['schema']['required']
            requested.append(required)
            content = {**draft, 'rationale': response_format['json_schema']['schema']['properties']['rationale']['enum'][0]} if 'vaccination' in required else {
                'screening': dict(recommendation='The fixture mentions an IGRA', timing='at baseline')}
            return SimpleNamespace(invoke=lambda _: SimpleNamespace(content=json.dumps(content), response_metadata={'done_reason': 'stop'}))

        model = SimpleNamespace(bind=bind, runtime_profile=lambda: {'model': 'fixture'})
        with patch.object(repair.clinical, 'request_model_output') as generic:
            result = repair.regenerate(model, 'Q4.4', summary, blocks, passages, 1, lambda _: None)
        generic.assert_not_called()
        self.assertEqual(requested, [['screening', 'vaccination', 'rationale', 'evidence'], ['screening']])
        self.assertEqual(result['answer'].splitlines(), ['The fixture mentions an IGRA at baseline.', draft['vaccination']])
        self.assertEqual(len(result['evidence']), 3)
        self.assertNotIn('tb_screening_sources', result)

    def test_verified_tb_guidance_completes_a_missing_screening_topic_without_regenerating(self):
        passages = repair.retrieve_q44(additional_anchors=repair.Q44_ADULT_VACCINATION_ANCHORS)
        summary = deepcopy(self.summary)
        summary['current_medications'] = [{'name': 'Synthetic therapy', 'drug_class': 'biologic',
                                           'dose': 1, 'frequency': 'once daily', 'route': 'oral',
                                           'start_date': '2025/01/01', 'years': 1.0}]
        blocks = {**deepcopy(self.blocks), 'Q4.4': {'heading': 'Q4.4 Fixture', 'flags': []}}
        calls = []

        def bind(response_format, max_tokens):
            schema = response_format['json_schema']['schema']
            calls.append(schema['required'])
            properties = schema['properties']
            response = dict(screening='The fixture mentions hepatitis B screening at baseline.',
                            vaccination='The fixture mentions influenza vaccination annually.',
                            rationale=properties['rationale']['enum'][0],
                            evidence={key: {'quote_id': slot['properties']['quote_id']['enum'][0]}
                                      for key, slot in properties['evidence']['properties'].items()})
            return SimpleNamespace(invoke=lambda _: SimpleNamespace(content=json.dumps(response), response_metadata={'done_reason': 'stop'}))

        result = repair.regenerate(SimpleNamespace(bind=bind), 'Q4.4', summary, blocks, passages, 1, lambda _: None)
        screening, vaccination = result['answer'].splitlines()
        evidence = result['tb_screening_sources']['method']
        source = next(p for p in passages if p['source_id'] == evidence['source_id'])
        self.assertEqual(calls, [['screening', 'vaccination', 'rationale', 'evidence']])
        self.assertIn(evidence['quote'], source['text'])
        self.assertIn(evidence['quote'].rstrip('.'), screening)
        self.assertIn('during current therapy', screening)
        self.assertEqual(vaccination, 'The fixture mentions influenza vaccination annually.')
        repair.validate_repair(result, summary, blocks, 'Q4.4', 1)

    def test_tb_guidance_for_proposed_therapy_keeps_source_timing(self):
        passages = repair.retrieve_q44(additional_anchors=repair.Q44_ADULT_VACCINATION_ANCHORS)
        blocks = {**self.blocks, 'Q2.3': {'answer': 'The recommended next option is to escalate to advanced therapy.'}}
        catalogue = repair.q44.evidence_catalogue(passages)
        guidance = repair.q44_tb_review(catalogue, self.summary, blocks)
        self.assertIn('before starting immunosuppressive therapy', guidance['timing']['quote'])
        self.assertIn('For proposed therapy', guidance['text'])
        self.assertIsNone(repair.q44_tb_review(catalogue, self.summary, self.blocks))

    def test_revise_draft_repairs_only_follow_up_findings_from_the_verified_draft(self):
        reports = {
            1: {'blocks': {'Q4.2': {'answer': 'No.'},
                           'Q5.1': {'answer': 'Use the documented diet.', 'rationale': 'Crohn’s disease context.'}}},
            2: {'blocks': {'Q4.2': {'answer': 'Yes, check infliximab levels.'},
                           'Q5.1': {'answer': 'Use the documented diet.', 'rationale': 'UC context.'}}},
            3: {'blocks': {'Q4.2': {'answer': 'No.'},
                           'Q5.1': {'answer': 'Use the documented diet.', 'rationale': 'UC context.'}}},
        }
        summaries = {pid: self.summary for pid in reports}
        model = SimpleNamespace(runtime_profile=lambda: {'model': 'fixture'})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'clinical_acceptance'
            root.mkdir()
            (root / 'latest_batch.json').write_text('{"path": "batch-945vet4l"}')
            with patch.object(repair, 'audited_archive_sha', return_value='a' * 64), \
                 patch.object(repair, 'load_verified_reports', return_value=(reports, summaries)) as load, \
                 patch.object(repair, 'select_passages', return_value={}), \
                 patch.object(repair, 'repair_patient') as regenerate, \
                 patch.object(repair, 'publish', return_value={'status': 'COMPLETE'}) as publish:
                result = repair.run_acceptance(directory, model, revise_draft=True, progress=lambda _: None)
        self.assertEqual(result['status'], 'COMPLETE')
        self.assertEqual(load.call_args.kwargs['source'].name, 'batch-945vet4l')
        self.assertEqual([call.args[:2] for call in regenerate.call_args_list], [(1, ('Q5.1',)), (2, ('Q4.2',))])
        self.assertEqual(set(publish.call_args.args[1]), {1, 2, 3})

    def test_uc_diet_requires_applicable_rationale(self):
        with self.assertRaisesRegex(ValueError, 'applicable to ulcerative colitis'):
            repair.validate_repair(dict(answer='Use the documented diet.', rationale='See Crohn’s disease.', evidence=[]),
                                   self.summary, self.blocks, 'Q5.1', 1)

    def test_migrates_verified_previous_pilot_checkpoint(self):
        report = {'blocks': {'Q4.2': {'answer': 'Original'}, 'Q4.4': {'answer': 'Original'}}}
        questions = ('Q4.2', 'Q4.4')
        earlier = {'Q4.2': dict(answer='No. Synthetic fixture.', rationale='Fixture.', evidence=[])}
        fingerprint = repair.digest(dict(run='previous', patient=1, summary=self.summary, report=report, questions=questions))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            repair.save_checkpoint(path / 'previous-1.json', fingerprint, earlier)
            with patch.object(repair, 'regenerate', return_value={'answer': 'Synthetic Q4.4 draft.'}) as generate:
                repair.repair_patient(1, questions, report, self.summary, {'Q4.2': [], 'Q4.4': []}, None,
                                      path / 'current-1.json', 'current', lambda _: None,
                                      previous_run_digests=('unavailable', 'previous'))
            self.assertEqual([call.args[1] for call in generate.call_args_list], ['Q4.4'])
            self.assertEqual(report['blocks']['Q4.2'], earlier['Q4.2'])
            self.assertTrue((path / 'previous-1.json').is_file())
            self.assertTrue((path / 'current-1.json').is_file())

    def test_vaccination_recovery_uses_short_components_after_a_capped_draft(self):
        passages = repair.retrieve_q44(additional_anchors=repair.Q44_ADULT_VACCINATION_ANCHORS)
        catalogue = repair.q44.evidence_catalogue(passages)
        self.assertTrue(any('annual inactivated' in choice['quote'].casefold() for choice in catalogue.values()))
        choices = {key: {'quote_id': slot['properties']['quote_id']['enum'][0]}
                   for key, slot in repair.q44.question_format(passages, catalogue)['json_schema']['schema']
                   ['properties']['evidence']['properties'].items()}
        draft = dict(screening='The synthetic fixture mentions hepatitis B screening at baseline.',
                     vaccination='x' * repair.q44.PROSE_LIMITS['vaccination'],
                     rationale='The fixture tests recovery from a capped model field.', evidence=choices)
        schemas = []

        def bind(response_format, max_tokens):
            schema = response_format['json_schema']['schema']
            schemas.append(schema)
            response = {**draft, 'rationale': schema['properties']['rationale']['enum'][0]} if 'screening' in schema['required'] else {
                'vaccination': {'recommendation': 'Review eligibility for an inactivated influenza vaccine', 'timing': 'each year'}}
            return SimpleNamespace(invoke=lambda _: SimpleNamespace(content=json.dumps(response), response_metadata={'done_reason': 'stop'}))

        model = SimpleNamespace(bind=bind, runtime_profile=lambda: {'model': 'fixture'})
        blocks = {**deepcopy(self.blocks), 'Q4.4': {'heading': 'Q4.4 Fixture', 'flags': []}}
        result = repair.regenerate(model, 'Q4.4', self.summary, blocks, passages, 1, lambda _: None)
        self.assertEqual(schemas[1]['properties']['vaccination']['required'], ['recommendation', 'timing'])
        self.assertEqual(len(schemas), 2)
        self.assertEqual(result['answer'].splitlines(), [draft['screening'],
                         'Review eligibility for an inactivated influenza vaccine each year.'])
        self.assertEqual([entry['quote'] for entry in result['evidence']],
                         [catalogue[choice['quote_id']]['quote'] for choice in choices.values()])

    def test_capped_q44_rationale_recovers_by_selecting_verified_evidence(self):
        passages = repair.retrieve_q44(additional_anchors=repair.Q44_ADULT_VACCINATION_ANCHORS)
        catalogue = repair.q44.evidence_catalogue(passages)
        evidence_slots = repair.q44.question_format(passages, catalogue)['json_schema']['schema']['properties']['evidence']
        draft = dict(screening='The fixture mentions hepatitis B screening at baseline.',
                     vaccination='The fixture mentions an influenza vaccine annually.', rationale='x' * 320,
                     evidence={key: {'quote_id': value['properties']['quote_id']['enum'][0]}
                               for key, value in evidence_slots['properties'].items()})
        requested = []

        def bind(response_format, max_tokens):
            schema = response_format['json_schema']['schema']
            required = schema['required']
            requested.append((required, max_tokens))
            choices = schema['properties']['rationale']['enum']
            self.assertTrue(all(quote_id in catalogue for quote_id in choices))
            response = draft if 'screening' in required else {'rationale': choices[0]}
            return SimpleNamespace(invoke=lambda _: SimpleNamespace(content=json.dumps(response), response_metadata={'done_reason': 'stop'}))

        model = SimpleNamespace(bind=bind, runtime_profile=lambda: {'model': 'fixture'})
        blocks = {**deepcopy(self.blocks), 'Q4.4': {'heading': 'Q4.4 Fixture', 'flags': []}}
        result = repair.regenerate(model, 'Q4.4', self.summary, blocks, passages, 1, lambda _: None)
        self.assertEqual(requested, [(['screening', 'vaccination', 'rationale', 'evidence'], 2500), (['rationale'], 64)])
        self.assertIn(result['rationale_source']['quote'], result['rationale'])
        self.assertEqual(result['answer'].splitlines(), [draft['screening'], draft['vaccination']])
        self.assertLess(len(result['rationale']), 320)

    def test_web_alignment_keeps_the_completed_dgx_pilot_checkpoint(self):
        checksum = 'a' * 64
        targets = {1: ('Q4.2',)}
        report = {'blocks': {'Q4.2': {'answer': 'Original'}}}
        block = {'answer': 'No. Synthetic accepted pilot answer.', 'rationale': 'Fixture.', 'evidence': []}
        model = SimpleNamespace(runtime_profile=lambda: {'model': 'fixture'})
        sources = {'Q4.2': []}
        report_code = Path(repair.clinical.__file__)
        old_code = [repair.PRE_WEB_POLICY_ACCEPTANCE_CODE, repair.PRE_WEB_POLICY_REPORT_CODE,
                    repair.sha(report_code.with_name('questions_20261215.json')),
                    repair.sha(report_code.with_name('reviewed_references.json')), repair.q44.PRE_WEB_POLICY_REPAIR_CODE]
        previous = repair.digest(dict(archive=checksum, model=model.runtime_profile(), sources=sources, code=old_code))
        fingerprint = repair.digest(dict(run=previous, patient=1, summary=self.summary, report=report, questions=targets[1]))
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / 'clinical_acceptance/checkpoints'
            repair.save_checkpoint(cache / f'{previous}-1.json', fingerprint, {'Q4.2': block})
            with patch.object(repair, 'read_plan', return_value=(checksum, targets)), \
                 patch.object(repair, 'load_verified_reports', return_value=({1: report}, {1: self.summary})), \
                 patch.object(repair, 'select_passages', return_value=sources), \
                 patch.object(repair, 'regenerate') as regenerate, \
                 patch.object(repair, 'publish', return_value={'status': 'COMPLETE'}):
                self.assertEqual(repair.run_acceptance(directory, model, 'fixture', progress=lambda _: None)['status'], 'COMPLETE')
            regenerate.assert_not_called()
            self.assertEqual(report['blocks']['Q4.2'], block)


if __name__ == '__main__':
    unittest.main()
