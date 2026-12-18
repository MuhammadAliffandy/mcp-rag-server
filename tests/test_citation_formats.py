"""Citation-format regressions, including actual multi-society and author typography."""
import copy
import unittest

from PineBioML.report.clinical_report import format_source_citation, validate_model_output


class CitationFormatTests(unittest.TestCase):
    @staticmethod
    def source():
        return dict(source_id='ecco:p1', source='Tier 1_GM_ECCO_ECCO-ESGAR-ESP-IBUS.pdf',
                    bibliography="Journal of Crohn's and Colitis, 2025. ECCO-ESGAR-ESP-IBUS Guideline. Henit Y anai1,2. European Crohn's and Colitis Organisation.",
                    text='A sufficiently long supporting quotation for a citation-format test.')

    def test_single_authority_year_rendered_from_verified_field(self):
        self.assertEqual(format_source_citation('ECCO', 2025, self.source()), 'ECCO, 2025')

    def test_joint_organisation_slashes_are_not_cross_source_citations(self):
        source = self.source()
        for text in ['ECCO/ESGAR/ESP/IBUS, 2025', '[ECCO / ESGAR / ESP / IBUS (2025)]']:
            self.assertEqual(format_source_citation(text, 2025, source), 'ECCO-ESGAR-ESP-IBUS, 2025')

    def test_brackets_parentheses_and_optional_descriptor(self):
        for text in ['[ECCO, 2025]', 'ECCO (2025)', 'ECCO Guidelines, 2025']:
            self.assertEqual(format_source_citation(text, 2025, self.source()), 'ECCO, 2025')

    def test_pdf_letter_spacing_in_author(self):
        self.assertEqual(format_source_citation('Yanai et al. (2025)', 2025, self.source()), 'Yanai, 2025')

    def test_author_typography_and_trial(self):
        source = dict(source='Mirikizumab.pdf', bibliography='Geert D’Haens. LUCENT-1 and LUCENT-2. N Engl J Med 2023.', text='Supporting source text.')
        self.assertEqual(format_source_citation("D'Haens et al., LUCENT-1 and LUCENT-2 (2023)", 2023, source), "D'Haens, LUCENT-1 and LUCENT-2, 2023")

    def test_different_year_is_never_silently_replaced(self):
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            format_source_citation('ECCO, 2024', 2025, self.source())

    def test_absent_year_is_not_invented(self):
        with self.assertRaisesRegex(ValueError, 'Unverified citation year'):
            format_source_citation('ECCO', 2024, self.source())

    def test_unrelated_societies_cannot_be_combined(self):
        source = self.source()
        source['text'] += ' The ACG is mentioned separately, followed by discussion of the ECCO.'
        with self.assertRaises(ValueError):
            format_source_citation('ACG / ECCO, 2025', 2025, source)

    def test_unknown_author_and_trial_rejected(self):
        for citation in ['Invented Author, 2025', 'ECCO, Invented Trial, 2025']:
            with self.assertRaises(ValueError):
                format_source_citation(citation, 2025, self.source())

    def test_placeholder_rejected(self):
        with self.assertRaisesRegex(ValueError, 'placeholder'):
            format_source_citation('[Society, Year]', 2025, self.source())

    def test_canonical_validator_formats_a_copy(self):
        source = self.source()
        output = dict(answer='Answer.', rationale='Explanation.', flags=[], evidence=[dict(
            source_id=source['source_id'], quote=source['text'], statement='Source formatting test.', citation='ECCO', year=2025)])
        original = copy.deepcopy(output)
        checked = validate_model_output(output, [source])
        self.assertEqual(checked['evidence'][0]['citation'], 'ECCO, 2025')
        self.assertEqual(output, original)


if __name__ == '__main__':
    unittest.main()


class RealSourceDiagnosticTests(unittest.TestCase):
    def test_real_source_diagnostic_formats_joint_citation_without_patient_data(self):
        import json
        from types import SimpleNamespace
        from check_report_model import diagnose_source_corpus
        source = dict(CitationFormatTests.source(), tier=1, page=1)
        class FakeModel:
            def invoke(self, messages):
                self.payload = json.loads(messages[-1][1])
                result = dict(answer=self.payload['computed_answer'], rationale='Source provenance test.', flags=[],
                              evidence=[dict(quote_id='S1Q1', statement='A source-formatting test.',
                                             citation='ECCO/ESGAR/ESP/IBUS', year=2025)])
                return SimpleNamespace(content=json.dumps(result))
        model = FakeModel()
        result = diagnose_source_corpus(model, retriever=lambda category: [source])
        self.assertEqual(result['evidence'][0]['citation'], 'ECCO-ESGAR-ESP-IBUS, 2025')
        self.assertNotIn('patient_summary', model.payload)
