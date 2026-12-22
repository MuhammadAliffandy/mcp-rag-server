from io import BytesIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from docx import Document

from PineBioML.clinical import ClinicalDataset
from PineBioML.report import aligned, clinical_report
from evaluate_revision import check_report
from repair_q44_rag import retrieve_q44


class AlignedClinicalReportTests(unittest.TestCase):
    def test_new_report_uses_the_dgx_q44_contract_without_a_batch(self):
        calls = []

        def bind(response_format, max_tokens):
            schema = response_format['json_schema']['schema']
            calls.append(schema['required'])
            properties = schema['properties']
            evidence = {key: {'quote_id': slot['properties']['quote_id']['enum'][0]}
                        for key, slot in properties['evidence']['properties'].items()}
            result = dict(screening='The fixture mentions an infection test for hepatitis B at baseline.',
                          vaccination='The fixture names review of influenza vaccination annually.',
                          rationale=properties['rationale']['enum'][0], evidence=evidence)
            return SimpleNamespace(invoke=lambda _: SimpleNamespace(
                content=json.dumps(result), response_metadata={'finish_reason': 'stop'}))

        model = SimpleNamespace(bind=bind)
        with patch.object(aligned, 'select_passages', return_value={'Q4.4': retrieve_q44()}), \
             patch.object(clinical_report, 'retrieve', return_value=[]):
            report = aligned.generate_aligned_report(1, '2024-04-25', dataset=ClinicalDataset(), llm=model)
        self.assertEqual(calls, [['screening', 'vaccination', 'rationale', 'evidence']])
        blocks = report['blocks']
        self.assertEqual(list(blocks), list(clinical_report.QUESTIONS))
        self.assertEqual(report['clinical_review'], 'PENDING')
        self.assertEqual(blocks['Q2.3']['patient_data_used'][0], 'Q2.2 answer: No.')
        self.assertEqual(blocks['Q4.4']['patient_data_used'][:2], [
            'Q2.2 answer: No.', 'Q2.3 answer: Not applicable: no adjustment is indicated (Q2.2).'])
        self.assertEqual(len(blocks['Q4.4']['evidence']), 3)
        self.assertIn(blocks['Q4.4']['rationale_source']['quote'], blocks['Q4.4']['rationale'])
        checks = check_report(report)
        self.assertEqual([check for check in checks if check['status'] != 'PASS'], [])
        exported = BytesIO()
        clinical_report.export_docx(report, exported)
        exported.seek(0)
        self.assertEqual(sum(p.style.style_id == 'Heading2' for p in Document(exported).paragraphs), 18)


if __name__ == '__main__':
    unittest.main()
