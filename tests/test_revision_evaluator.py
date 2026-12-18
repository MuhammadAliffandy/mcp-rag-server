import copy
import unittest

from evaluate_revision import check_report
from PineBioML.clinical import ClinicalDataset
from PineBioML.report.clinical_report import generate_report


class EvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = ClinicalDataset()
        cls.report = generate_report(1, '2025-07-24', llm=object(), dataset=cls.dataset, retriever=lambda _: [])

    def failures(self, report):
        return [c['check'] for c in check_report(report, dataset=self.dataset) if c['status'] == 'FAIL']

    def test_valid_report_data_and_structure(self):
        self.assertEqual(self.failures(self.report), [])

    def test_altered_patient_value_detected(self):
        report = copy.deepcopy(self.report)
        report['blocks']['Q1.1']['patient_data_used'][0] = 'Partial Mayo 12'
        self.assertIn('Q1.1:patient_data', self.failures(report))

    def test_altered_computed_answer_detected(self):
        report = copy.deepcopy(self.report)
        report['blocks']['Q2.2']['answer'] = 'Yes, adjustment indicated.'
        self.assertIn('Q2.2:computed_decision', self.failures(report))

    def test_missing_question_detected(self):
        report = copy.deepcopy(self.report)
        report['blocks'].pop('Q4.4')
        self.assertIn('18_questions_in_order', self.failures(report))

    def test_missing_stale_flag_detected(self):
        report = copy.deepcopy(self.report)
        report['blocks']['Q1.1']['flags'] = []
        self.assertIn('Q1.1:stale_value_flag:Partial Mayo', self.failures(report))

    def test_invalid_field_types_fail_without_crashing(self):
        report = copy.deepcopy(self.report)
        report['blocks']['Q2.2']['answer'] = 123
        report['blocks']['Q1.1']['flags'] = None
        failures = self.failures(report)
        self.assertIn('Q2.2:field_types', failures)
        self.assertIn('Q1.1:field_types', failures)

    def test_wrong_header_index_detected(self):
        report = copy.deepcopy(self.report)
        report['header']['index_date'] = '2024/04/25'
        self.assertIn('deterministic_header', self.failures(report))


if __name__ == '__main__':
    unittest.main()
