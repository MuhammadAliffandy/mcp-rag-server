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
        with self.assertRaisesRegex(ValueError, 'clinician-confirmed'):
            self.check_output('Q2.3', 'The recommended next option is to optimize current medication.', patient=4)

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


if __name__ == '__main__':
    unittest.main()
