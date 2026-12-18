"""Regressions for the journal citations visible in the DGX diagnostic screenshot."""
import json
from types import SimpleNamespace
import unittest

from PineBioML.report.source_references import REFERENCES, reviewed_reference, preflight_references
from PineBioML.report.clinical_report import (
    format_source_citation, source_years, report_response_format, request_model_output,
    quote_catalogue, resolve_evidence_selections, validate_model_output, ModelOutputError,
    generate_report,
)


def sample_source(prefix):
    name = next(name for name in REFERENCES if name.startswith(prefix))
    if prefix == 'Tier 4_UC_14_':
        bibliography = 'N Engl J Med 2023;388:2444-55. Geert D’Haens. LUCENT-1 and LUCENT-2.'
    else:
        bibliography = "Journal of Crohn's and Colitis, 2024, 18, 1976–1986. Johan F. K. F. Ilvemark."
    return dict(source=name, source_id=name+':p1', page=1, tier=4, bibliography=bibliography,
                text='A sufficiently long supporting quotation for this software regression test. Downloaded January 8, 2026.')


class ReviewedReferenceTests(unittest.TestCase):
    def test_actual_nejm_journal_citation_renders_author_and_trial(self):
        p = sample_source('Tier 4_UC_14_')
        self.assertEqual(format_source_citation('N Engl J Med 2023;388:2444–55.', 2023, p),
                         "D'Haens, LUCENT-1 and LUCENT-2, 2023")

    def test_actual_jcc_page_range_is_not_a_year_conflict(self):
        p = sample_source('Tier 4_ASUC_4_')
        self.assertEqual(format_source_citation("Journal of Crohn's and Colitis, 2024, 18, 1976–1986.", 2024, p),
                         'Ilvemark, 2024')

    def test_watermark_and_page_numbers_not_publication_year_candidates(self):
        self.assertEqual(source_years(sample_source('Tier 4_UC_14_')), [2023])
        self.assertEqual(source_years(sample_source('Tier 4_ASUC_4_')), [2024])

    def test_wrong_year_is_rejected_even_if_present_in_download_stamp(self):
        p = sample_source('Tier 4_UC_14_')
        with self.assertRaisesRegex(ValueError, 'Unverified citation year'):
            format_source_citation('N Engl J Med 2026;388:2444–55.', 2026, p)

    def test_pdf_mismatch_cannot_silently_downgrade_to_model_metadata(self):
        p = sample_source('Tier 4_UC_14_')
        p['bibliography'] = p['bibliography'].replace('2023', '2022')
        with self.assertRaisesRegex(ValueError, 'does not match'):
            reviewed_reference(p)

    def test_observational_source_never_gets_an_invented_trial(self):
        reference = reviewed_reference(sample_source('Tier 4_ASUC_4_'))
        self.assertIsNone(reference['trial'])
        self.assertEqual(reference['citation'], 'Ilvemark, 2024')
        self.assertIn('classification requires review', reference['warning'])

    def test_model_schema_does_not_request_bibliographic_fields(self):
        p = sample_source('Tier 4_UC_14_')
        item = report_response_format([p])['json_schema']['schema']['properties']['evidence']['properties']['S1']
        self.assertEqual(item['required'], ['quote_id', 'statement'])
        self.assertEqual(set(item['properties']), {'quote_id', 'statement'})

    def test_code_supplies_exact_reference_for_selected_quote(self):
        p = sample_source('Tier 4_UC_14_')
        class FakeModel:
            def bind(self, **kwargs): return self
            def invoke(self, messages):
                self.inputs = json.loads(messages[-1][1])
                return SimpleNamespace(content=json.dumps(dict(answer='No.', rationale='Contract test.', flags=[], evidence=[
                    dict(quote_id='S1Q1', statement='Source formatting test.')])) )
        model = FakeModel()
        output = request_model_output(model, 'Contract test.', {}, [p], 'Q1.1')
        self.assertEqual(output['evidence'][0]['year'], 2023)
        self.assertEqual(output['evidence'][0]['citation'], "D'Haens, LUCENT-1 and LUCENT-2, 2023")
        self.assertEqual(model.inputs['retrieved_passages'][0]['required_evidence_fields'], ['quote_id', 'statement'])

    def test_legacy_response_with_wrong_year_is_checked_not_overwritten(self):
        p = sample_source('Tier 4_UC_14_')
        raw = dict(answer='No.', rationale='', flags=[], evidence=[dict(quote_id='S1Q1', statement='Test.',
                    citation="D'Haens, 2026", year=2026)])
        resolved = resolve_evidence_selections(raw, quote_catalogue([p], 'Q1.1'))
        with self.assertRaisesRegex(ValueError, 'Unverified citation year'):
            validate_model_output(resolved, [p])

    def test_preflight_lists_all_missing_sources_at_once(self):
        p = dict(source='unknown-a.pdf', source_id='a', bibliography='Source 2025', text='Source text')
        q = dict(p, source='unknown-b.pdf', source_id='b')
        issues = preflight_references({'Q1.1':[p], 'Q2.1':[p,q]})
        self.assertEqual({i['source'] for i in issues}, {'unknown-a.pdf', 'unknown-b.pdf'})

    def test_default_report_preflight_fails_before_model_call(self):
        class ForbiddenModel:
            def invoke(self, messages): raise AssertionError('Model must not be called before reference preflight')
        p = dict(source='unknown.pdf', source_id='a', bibliography='Source 2025', text='Source text')
        with self.assertRaisesRegex(ModelOutputError, 'preflight failed'):
            generate_report(1, '2024-04-25', llm=ForbiddenModel(), retriever=lambda _: [p])

    def test_full_report_contract_with_reviewed_source_and_two_field_model_output(self):
        from io import BytesIO
        from docx import Document
        from PineBioML.report.clinical_report import export_docx
        p = sample_source('Tier 4_UC_14_')
        class FakeModel:
            def bind(self, **kwargs): return self
            def invoke(self, messages):
                payload = json.loads(messages[-1][1])
                return SimpleNamespace(content=json.dumps(dict(answer=payload.get('computed_answer') or 'Guideline-dependent test answer.',
                    rationale='Contract test only.', flags=[], evidence=[dict(quote_id='S1Q1', statement='Source provenance test.')])) )
        report = generate_report(1, '2024-04-25', llm=FakeModel(), retriever=lambda _: [p])
        self.assertEqual(len(report['blocks']), 18)
        stream=BytesIO(); export_docx(report,stream); stream.seek(0)
        self.assertEqual(sum(p.style.name=='Heading 2' for p in Document(stream).paragraphs),18)


    def test_live_model_cannot_override_reviewed_metadata(self):
        p = sample_source('Tier 4_UC_14_')
        class FakeModel:
            calls = 0
            def invoke(self, messages):
                self.calls += 1
                entry = dict(quote_id='S1Q1', statement='Software test.')
                if self.calls == 1:
                    entry.update(citation='An invented citation, 2026', year=2026)
                return SimpleNamespace(content=json.dumps(dict(answer='No.', rationale='', flags=[], evidence=[entry])))
        model = FakeModel(); logs=[]
        result = request_model_output(model, 'Contract test.', {}, [p], 'Q1.1', logs.append)
        self.assertEqual(model.calls, 2)
        self.assertEqual(result['evidence'][0]['year'], 2023)
        self.assertTrue(any('supplied by code' in line for line in logs))


    def test_reviewed_two_field_response_through_real_client_serialization(self):
        try:
            import httpx
            from langchain_openai import ChatOpenAI
        except ImportError:
            self.skipTest('Optional LangChain transport dependencies are not installed')
        captured=[]
        def handler(request):
            captured.append(json.loads(request.content))
            response=dict(answer='No.', rationale='Contract test.', flags=[], evidence=[dict(quote_id='S1Q1',statement='Source provenance test.')])
            return httpx.Response(200,json={'id':'mock','object':'chat.completion','created':0,'model':'mock-model',
                'choices':[{'index':0,'message':{'role':'assistant','content':json.dumps(response)},'finish_reason':'stop'}]})
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            model=ChatOpenAI(model='mock-model',api_key='test-placeholder',base_url='http://mock.invalid/v1',http_client=client,max_retries=0)
            result=request_model_output(model,'Contract test.',{},[sample_source('Tier 4_UC_14_')],'Q1.1')
        item=captured[0]['response_format']['json_schema']['schema']['properties']['evidence']['properties']['S1']
        self.assertEqual(item['required'],['quote_id','statement'])
        self.assertEqual(result['evidence'][0]['year'],2023)


class OfflineReplaySelectionTests(unittest.TestCase):
    def test_latest_replay_uses_captured_response_and_skips_audit_only_files(self):
        from pathlib import Path
        import tempfile
        from diagnose_report_sources import latest_model_trace
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'citations_20261218T100000Z.json').write_text(json.dumps({'attempts':[{'content':'{}'}]}))
            (root/'citations_20261218T110000Z.json').write_text(json.dumps({'attempts':[]}))
            (root/'citations_20261218T120000Z_replayed.json').write_text(json.dumps({'attempts':[{'content':'{}'}]}))
            self.assertEqual(latest_model_trace(root).name, 'citations_20261218T100000Z.json')


if __name__ == '__main__': unittest.main()
