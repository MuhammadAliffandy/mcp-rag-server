"""Every retrieved source owns one required, source-specific model output slot."""
import json
from types import SimpleNamespace
import unittest

from PineBioML.report.source_references import REFERENCES
from PineBioML.report.clinical_report import (
    report_response_format, quote_catalogue, resolve_evidence_selections,
    parse_model_json, request_model_output, validate_model_output,
)


def four_sources():
    result=[]
    for index,(name,reference) in enumerate(list(REFERENCES.items())[:4],1):
        bibliography=' '.join([reference['publication_proof'],reference['authority_proof'],reference['trial'] or ''])
        result.append(dict(source=name,source_id=f'paper-{index}:p1',tier=4 if index in (1,4) else 1,page=1,
                           bibliography=bibliography,text=f'An exact supporting quotation belonging to source number {index}, used only for this software contract test.'))
    return result


def response(slots):
    return dict(answer='Contract test.',rationale='Software test.',evidence=slots,flags=[])


def complete_slots():
    return {f'S{i}':dict(quote_id=f'S{i}Q1',statement='Source contract test.') for i in range(1,5)}


class EvidenceSourceSlotTests(unittest.TestCase):
    def test_schema_requires_each_source_separately(self):
        schema=report_response_format(four_sources())['json_schema']['schema']['properties']['evidence']
        self.assertEqual(schema['type'],'object')
        self.assertEqual(schema['required'],['S1','S2','S3','S4'])
        self.assertFalse(schema['additionalProperties'])
        for i in range(1,5):
            slot=schema['properties'][f'S{i}']
            self.assertEqual(slot['properties']['quote_id']['enum'],[f'S{i}Q1'])
            self.assertEqual(slot['required'],['quote_id','statement'])

    def test_keyed_evidence_resolves_to_all_four_canonical_sources(self):
        sources=four_sources(); catalogue=quote_catalogue(sources,'Q1.2')
        output=validate_model_output(resolve_evidence_selections(response(complete_slots()),catalogue),sources)
        self.assertEqual([e['source_id'] for e in output['evidence']],[p['source_id'] for p in sources])

    def test_missing_source_is_not_filled_or_ignored(self):
        slots=complete_slots();slots.pop('S2')
        with self.assertRaisesRegex(ValueError,'missing slots: S2'):
            resolve_evidence_selections(response(slots),quote_catalogue(four_sources(),'Q1.2'))

    def test_quote_from_other_source_rejected_even_with_all_slot_keys(self):
        slots=complete_slots();slots['S2']['quote_id']='S1Q1'
        with self.assertRaisesRegex(ValueError,'slot S2 uses a quote from a different'):
            resolve_evidence_selections(response(slots),quote_catalogue(four_sources(),'Q1.2'))

    def test_extra_source_slot_rejected(self):
        slots=complete_slots();slots['S5']=dict(quote_id='S1Q1',statement='Test.')
        with self.assertRaisesRegex(ValueError,'extra slots are forbidden'):
            resolve_evidence_selections(response(slots),quote_catalogue(four_sources(),'Q1.2'))

    def test_duplicate_json_source_key_rejected_before_parsing_loses_it(self):
        with self.assertRaisesRegex(ValueError,'duplicate object keys'):
            parse_model_json('{"answer":"a","rationale":"","flags":[],"evidence":{"S1":{},"S1":{}}}')

    def test_retry_reports_missing_owners_and_recovers_with_source_slots(self):
        class FakeModel:
            calls=0
            def bind(self,**kwargs):
                self.schema=kwargs['response_format'];return self
            def invoke(self,messages):
                self.calls+=1
                self.payload=json.loads(messages[-1][1])
                evidence=[dict(quote_id='S1Q1',statement='Source contract test.')]*4 if self.calls==1 else complete_slots()
                return SimpleNamespace(content=json.dumps(response(evidence)))
        model=FakeModel();logs=[]
        result=request_model_output(model,'Contract test.',{},four_sources(),'Q1.2',logs.append)
        self.assertEqual(model.calls,2)
        self.assertTrue(any('missing slots: S2, S3, S4' in line and 'repeated slots: S1' in line for line in logs))
        self.assertEqual(len({e['source_id'] for e in result['evidence']}),4)
        self.assertEqual([p['evidence_slot'] for p in model.payload['retrieved_passages']],['S1','S2','S3','S4'])

    def test_four_source_slots_through_real_langchain_serialization(self):
        try:
            import httpx
            from langchain_openai import ChatOpenAI
        except ImportError:
            self.skipTest('Optional transport dependencies are not installed')
        captured=[]
        def handler(request):
            captured.append(json.loads(request.content))
            return httpx.Response(200,json={'id':'mock','object':'chat.completion','created':0,'model':'mock-model',
                'choices':[{'index':0,'message':{'role':'assistant','content':json.dumps(response(complete_slots()))},'finish_reason':'stop'}]})
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            model=ChatOpenAI(model='mock-model',api_key='test-placeholder',base_url='http://mock.invalid/v1',http_client=client,max_retries=0)
            result=request_model_output(model,'Contract test.',{},four_sources(),'Q1.2')
        self.assertEqual(captured[0]['response_format']['json_schema']['schema']['properties']['evidence']['required'],['S1','S2','S3','S4'])
        self.assertEqual(len(result['evidence']),4)


class DiagnosticSlotTests(unittest.TestCase):
    def test_diagnostic_analyser_checks_keyed_evidence(self):
        from diagnose_report_sources import analyse_attempts
        dossier=dict(category='Q1.2',passages=four_sources(),attempts=[dict(content=json.dumps(response(complete_slots())))])
        result=analyse_attempts(dossier)[0]
        self.assertEqual(result['status'],'CONTRACT_PASS_CLINICAL_UNVALIDATED')
        self.assertEqual(len(result['evidence']),4)
        self.assertTrue(all(e['status']=='PASS' for e in result['evidence']))
        self.assertEqual(result['evidence'][1]['source_slot'],'S2')

    def test_missing_slot_is_visible_in_diagnostic_even_when_other_entries_pass(self):
        from diagnose_report_sources import analyse_attempts
        slots=complete_slots();slots.pop('S2')
        result=analyse_attempts(dict(category='Q1.2',passages=four_sources(),attempts=[dict(content=json.dumps(response(slots)))]))[0]
        self.assertEqual(result['status'],'VALIDATION_FAILED')
        self.assertIn('missing slots: S2',result['error'])


if __name__=='__main__':unittest.main()
