"""Q4.4 capacity regression, rejection of truncation, and preserving native progress."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
from langchain_openai import ChatOpenAI
from PineBioML.clinical import ROOT, ClinicalDataset
from PineBioML.model.ollama_report import NativeOllamaReportModel
from PineBioML.model.ollama_identity import bind_verified_endpoint
from PineBioML.report import clinical_report as reports
from PineBioML.report.checkpoints import digest, save_checkpoint
from tests.test_evidence_source_slots import four_sources, complete_slots


class OutputBudgetTests(unittest.TestCase):
    def setUp(self):
        base=ChatOpenAI(model='llama3.1',api_key='ollama',base_url='http://mock.invalid/v1',
                       temperature=0,max_tokens=2500,max_retries=0,timeout=300)
        self.model=NativeOllamaReportModel(base)
        self.client_type=httpx.Client;self.requests=[]

    def verified_private(self):
        metadata = dict(modelfile='FROM /blobs/sha256-' + 'a' * 64)
        model = bind_verified_endpoint(self.model, 'http://127.0.0.1:11435/v1', metadata, metadata, '0.40.25')
        model.fixed_context = 32768
        return model

    def test_private_q44_keeps_generation_bounds_after_truncation(self):
        def handler(request):
            body = json.loads(request.content)
            self.requests.append(body)
            return self.response(body, truncated=len(self.requests) == 1)

        def client(*args, **kwargs):
            return self.client_type(transport=httpx.MockTransport(handler))

        payload = dict(previous_answers={'Q2.2': 'fixture one', 'Q2.3': 'fixture two', 'Q4.3': 'unrelated'})
        with patch('PineBioML.model.ollama_report.httpx.Client', side_effect=client), \
             patch.object(reports, 'save_truncated_output', return_value=Path('private_fixture.json')):
            result = reports.request_model_output(self.verified_private(), 'Software test.', payload, four_sources(), 'Q4.4')
        self.assertEqual(len(result['evidence']), 4)
        self.assertEqual(len(self.requests), 2)
        first, retry = self.requests
        first_fields = first['format']['properties']
        retry_fields = retry['format']['properties']
        self.assertLess(retry_fields['rationale']['maxLength'], first_fields['rationale']['maxLength'])
        self.assertLess(retry_fields['evidence']['properties']['S1']['properties']['statement']['maxLength'],
                        first_fields['evidence']['properties']['S1']['properties']['statement']['maxLength'])
        for request in self.requests:
            fields = request['format']['properties']
            self.assertEqual(fields['answer']['maxLength'], 1600)
            self.assertEqual(fields['evidence']['required'], ['S1', 'S2', 'S3', 'S4'])
            self.assertEqual(fields['flags']['maxItems'], 8)
            self.assertEqual(fields['flags']['items']['maxLength'], 120)
            self.assertEqual(request['options']['num_ctx'], 32768)
            self.assertEqual(request['options']['num_predict'], 4096)
            self.assertEqual(set(json.loads(request['messages'][1]['content'])['previous_answers']), {'Q2.2', 'Q2.3'})

    def test_private_q44_rejects_out_of_bounds_or_wrong_source_even_after_retry(self):
        cases = [
            ('answer', 'answer or rationale'),
            ('rationale', 'answer or rationale'),
            ('flag length', 'flags exceed'),
            ('flag count', 'flags exceed'),
            ('statement', 'exceeds 220'),
            ('wrong source', 'different or unknown source'),
        ]
        for error, message in cases:
            with self.subTest(error=error):
                value = dict(answer='Software test.', rationale='', evidence=complete_slots(), flags=[])
                if error == 'answer':
                    value['answer'] = 'a' * 1601
                elif error == 'rationale':
                    value['rationale'] = 'a' * 401
                elif error == 'flag length':
                    value['flags'] = ['a' * 121]
                elif error == 'flag count':
                    value['flags'] = ['Software test.'] * 9
                elif error == 'statement':
                    value['evidence']['S2']['statement'] = 'a' * 321
                else:
                    value['evidence']['S2']['quote_id'] = 'S1Q1'

                def handler(request):
                    self.requests.append(json.loads(request.content))
                    return httpx.Response(200, json=dict(message=dict(content=json.dumps(value)), done_reason='stop'))

                self.requests.clear()
                with patch('PineBioML.model.ollama_report.httpx.Client', side_effect=lambda **kw:
                           self.client_type(transport=httpx.MockTransport(handler))), \
                     self.assertRaisesRegex(reports.ModelOutputError, message):
                    reports.request_model_output(self.verified_private(), 'Software test.', {}, four_sources(), 'Q4.4')
                self.assertEqual(len(self.requests), 2)

    def response(self,body,truncated=False):
        schema=body['format'];shape=schema['properties']['evidence']
        evidence={slot:dict(quote_id=v['properties']['quote_id']['enum'][0],statement='Software test.')
                  for slot,v in shape.get('properties',{}).items()} if shape['type']=='object' else []
        value=dict(answer=schema['properties']['answer'].get('enum',['Software contract test.'])[0],
                   rationale='',evidence=evidence,flags=[])
        return httpx.Response(200,json=dict(message=dict(content=json.dumps(value)),done=True,
                    done_reason='length' if truncated else 'stop',eval_count=body['options']['num_predict'] if truncated else 100))

    def test_observed_2500_capacity_failure_is_avoided_for_q44_without_mutating_model(self):
        def handler(request):
            body=json.loads(request.content);self.requests.append(body)
            return self.response(body,truncated=body['options']['num_predict']<4096)
        def client(*args,**kwargs):return self.client_type(transport=httpx.MockTransport(handler))
        sources=four_sources()
        with patch('PineBioML.model.ollama_report.httpx.Client',side_effect=client):
            control=self.model.bind(response_format=reports.report_response_format(sources,category='Q4.4')).invoke([('human','Software test.')])
            self.assertEqual(control.response_metadata['done_reason'],'length')
            result=reports.request_model_output(self.model,'Software test.',{},sources,'Q4.4')
        self.assertEqual([r['options']['num_predict'] for r in self.requests],[2500,4096])
        self.assertEqual(len(result['evidence']),4)
        self.assertEqual(self.model.max_tokens,2500)
        self.assertEqual(self.model.runtime_profile()['output_tokens'],2500)

    def test_truncation_is_still_rejected_and_preserved_privately_at_4096(self):
        class Model:
            max_tokens=2500
            def bind(self,**kwargs):self.bound=kwargs;return self
            def invoke(self,messages):
                return SimpleNamespace(content=json.dumps(dict(answer='PRIVATE_CLINICAL_TEXT',rationale='',evidence=[],flags=[])),
                                       response_metadata=dict(done_reason='length',eval_count=4096))
        original=reports.save_truncated_output;logs=[];model=Model()
        with tempfile.TemporaryDirectory() as directory:
            def save(*args):return original(*args,directory=directory)
            with patch.object(reports,'save_truncated_output',side_effect=save):
                with self.assertRaisesRegex(reports.ModelOutputError,'token limit.*budget=4096.*generated=4096'):
                    reports.request_model_output(model,'Software test.',{},[],'Q4.4',logs.append)
            records=list(Path(directory).glob('output_truncated_*.json'))
            self.assertEqual(len(records),2)
            self.assertEqual(records[0].stat().st_mode&0o777,0o600)
            self.assertIn('PRIVATE_CLINICAL_TEXT',json.loads(records[0].read_text())['rejected_partial_response'])
        self.assertNotIn('PRIVATE_CLINICAL_TEXT',''.join(logs))
        self.assertEqual(model.bound['max_tokens'],4096)

    def test_openai_compatible_client_sends_only_one_output_limit(self):
        requests=[]
        def handler(request):
            requests.append(json.loads(request.content))
            value=dict(answer='Software test.',rationale='',evidence=complete_slots(),flags=[])
            return httpx.Response(200,json=dict(id='test',object='chat.completion',created=0,model='mock',
                choices=[dict(index=0,message=dict(role='assistant',content=json.dumps(value)),finish_reason='stop')]))
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            model=ChatOpenAI(model='mock',api_key='test',base_url='http://mock.invalid/v1',http_client=client,
                            max_tokens=2500,max_retries=0)
            reports.request_model_output(model,'Software test.',{},four_sources(),'Q4.4')
        self.assertEqual(requests[0]['max_completion_tokens'],4096)
        self.assertNotIn('max_tokens',requests[0])

    def test_truncation_retry_rewrites_complete_json_with_concise_instructions(self):
        class Model:
            calls=[]
            def bind(self,**kwargs):return self
            def invoke(self,messages):
                self.calls.append(messages)
                return SimpleNamespace(content=json.dumps(dict(answer='Software test.',rationale='',evidence=complete_slots(),flags=[])),
                                       response_metadata=dict(done_reason='length' if len(self.calls)==1 else 'stop'))
        model=Model();model.calls=[]
        with patch.object(reports,'save_truncated_output',return_value=Path('private_fixture.json')):
            result=reports.request_model_output(model,'Software test.',{},four_sources(),'Q4.4')
        self.assertEqual(len(model.calls),2)
        self.assertIn('Rewrite the whole JSON more concisely',model.calls[1][0][1])
        self.assertIn('Do not continue the partial JSON',model.calls[1][0][1])
        self.assertEqual(len(result['evidence']),4)

    def test_old_native_checkpoint_resumes_q44_and_keeps_prior_eleven_blocks(self):
        sources=four_sources();dataset=ClinicalDataset()
        def handler(request):
            body=json.loads(request.content);self.requests.append(body);return self.response(body)
        def client(*args,**kwargs):return self.client_type(transport=httpx.MockTransport(handler))
        paths=['PineBioML/report/clinical_report.py','PineBioML/report/source_references.py',
               'PineBioML/report/checkpoints.py','PineBioML/report/questions_20261215.json',
               'PineBioML/report/reviewed_references.json','PineBioML/clinical.py','PineBioML/model/llm_factory.py',
               'PineBioML/model/ollama_report.py']
        code={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}
        code['PineBioML/report/clinical_report.py']='97e11b1443cc2433f0f356f722b36436ad9d79c2dda1b6b139784e7029bb8d82'
        code['PineBioML/model/ollama_report.py']='3caf2be6d81ed691c99f3023088b03bae16469f3eed5e8d9645a734407b6e8c2'
        config={k:str(getattr(self.model,k,None)) for k in ['model_name','openai_api_base','temperature','max_tokens']}
        config['client_type']=type(self.model).__module__+'.'+type(self.model).__qualname__
        config['runtime_profile']=self.model.runtime_profile()
        old=digest(dict(summary=dataset.summary(2,'2026-02-11'),sources={cat:sources for cat in reports.QUESTIONS},model=config,code=code))
        with tempfile.TemporaryDirectory() as directory,patch('PineBioML.model.ollama_report.httpx.Client',side_effect=client):
            path=Path(directory)/'checkpoint.json'
            result=reports.generate_report(2,'2026-02-11',llm=self.model,dataset=dataset,retriever=lambda _:sources,checkpoint_path=path)
            prefix={cat:result['blocks'][cat] for cat in list(reports.QUESTIONS)[:11]}
            save_checkpoint(path,old,prefix);before=path.read_bytes();self.requests=[]
            result=reports.generate_report(2,'2026-02-11',llm=self.model,dataset=dataset,retriever=lambda _:sources,checkpoint_path=path,resume=True)
            self.assertEqual({cat:result['blocks'][cat] for cat in prefix},prefix)
            first=self.requests[0]
            self.assertEqual(json.loads(first['messages'][1]['content'])['question']['question'],reports.QUESTIONS['Q4.4']['question'])
            self.assertEqual(first['options']['num_predict'],4096)
            changed=copy.deepcopy(sources);changed[0]['text']+=' Changed source.'
            path.write_bytes(before);self.requests=[]
            with self.assertRaisesRegex(reports.ModelOutputError,'does not match'):
                reports.generate_report(2,'2026-02-11',llm=self.model,dataset=dataset,retriever=lambda _:changed,checkpoint_path=path,resume=True)
            self.assertEqual(self.requests,[])


if __name__=='__main__':unittest.main()
