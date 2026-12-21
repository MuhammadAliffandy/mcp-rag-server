"""Native Ollama wire protocol, bounded options, and same-model checkpoint migration."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from langchain_openai import ChatOpenAI
from PineBioML.clinical import ClinicalDataset, ROOT
from PineBioML.model.ollama_report import NativeOllamaReportModel, native_report_model
from PineBioML.model.ollama_identity import bind_verified_endpoint
from PineBioML.report import clinical_report as reports
from PineBioML.report.checkpoints import digest, save_checkpoint
from check_report_service import check_service
from tests.test_evidence_source_slots import four_sources


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.base=ChatOpenAI(model='llama3.1',api_key='ollama',base_url='http://mock.invalid/v1',
                            temperature=0,max_tokens=2500,max_retries=0,timeout=300)
        self.model=NativeOllamaReportModel(self.base)
        self.requests=[]
        self.client_type=httpx.Client

    def handler(self,request):
        body=json.loads(request.content);self.requests.append((request,body))
        schema=body.get('format',{})
        enum=schema.get('properties',{}).get('answer',{}).get('enum')
        evidence_schema=schema.get('properties',{}).get('evidence',{})
        evidence=[]
        if evidence_schema.get('type')=='object':
            evidence={slot:dict(quote_id=entry['properties']['quote_id']['enum'][0],statement='Software service check.')
                      for slot,entry in evidence_schema['properties'].items()}
        value=dict(answer=enum[0] if enum else 'Software contract test.',rationale='',evidence=evidence,flags=[])
        return httpx.Response(200,json=dict(message=dict(role='assistant',content=json.dumps(value)),
                                          done=True,done_reason='stop',prompt_eval_count=100,eval_count=50))

    def factory(self,*args,**kwargs):
        return self.client_type(transport=httpx.MockTransport(self.handler),timeout=kwargs.get('timeout',300))

    def test_native_schema_preserves_messages_and_sets_resource_options(self):
        sources=four_sources();catalogue=reports.quote_catalogue(sources,'Q4.2')
        payload=dict(computed_answer='Contract test.',patient_summary={'software_fixture':True})
        snapshot=copy.deepcopy(payload)
        with patch('PineBioML.model.ollama_report.httpx.Client',side_effect=self.factory):
            result=reports.request_model_output(self.model,'Software test.',payload,sources,'Q4.2')
        request,body=self.requests[0]
        self.assertEqual(str(request.url),'http://mock.invalid/api/chat')
        self.assertEqual(body['model'],'llama3.1');self.assertFalse(body['stream'])
        self.assertEqual(body['options'],dict(num_ctx=32768,num_batch=128,num_predict=2500,temperature=0))
        self.assertEqual(body['format'],reports.report_response_format(sources,'Contract test.','Q4.2')['json_schema']['schema'])
        sent=json.loads(body['messages'][1]['content'])
        self.assertEqual(sent['patient_summary'],payload['patient_summary'])
        self.assertEqual(sent['retrieved_passages'],reports.model_source_context(sources,catalogue))
        self.assertEqual(payload,snapshot);self.assertEqual(len(result['evidence']),4)

    def test_context_grows_conservatively_without_dropping_input(self):
        content='a'*31000
        with patch('PineBioML.model.ollama_report.httpx.Client',side_effect=self.factory):
            self.model.invoke([('human',content)])
        body=self.requests[0][1]
        self.assertGreaterEqual(body['options']['num_ctx'],len(content)+2500+512)
        self.assertLessEqual(body['options']['num_ctx'],65536)
        self.assertEqual(body['messages'],[dict(role='user',content=content)])

    def test_over_budget_is_refused_without_request(self):
        with patch('PineBioML.model.ollama_report.httpx.Client') as client:
            with self.assertRaisesRegex(reports.ModelOutputError,'exceeds'):
                self.model.invoke([('human','a'*65536)])
        client.assert_not_called()

    def test_all_three_service_probes_use_native_profile(self):
        with patch('PineBioML.model.ollama_report.httpx.Client',side_effect=self.factory):
            result=check_service(self.model,progress=lambda _:None)
        self.assertEqual(result['status'],'PASS');self.assertEqual(len(self.requests),3)
        for request,body in self.requests:
            self.assertTrue(str(request.url).endswith('/api/chat'))
            self.assertEqual(body['options']['num_batch'],128)
            self.assertGreaterEqual(body['options']['num_ctx'],32768)

    def test_fixed_context_stays_constant_across_probes_and_output_budget_changes(self):
        metadata = dict(modelfile='FROM /blobs/sha256-' + 'a' * 64)
        isolated = bind_verified_endpoint(self.model, 'http://127.0.0.1:11435/v1', metadata, metadata, '0.40.25')
        isolated.fixed_context = 32768
        long_prompt = 'a' * 40000
        with patch('PineBioML.model.ollama_report.httpx.Client',side_effect=self.factory):
            result = check_service(isolated, progress=lambda _: None)
            isolated.bind(max_tokens=4096).invoke([('human', long_prompt)])
        self.assertEqual(result['status'],'PASS');self.assertEqual(len(self.requests),4)
        for _, body in self.requests:
            self.assertEqual(body['options']['num_ctx'], 32768)
            self.assertIs(body['truncate'], False)
            self.assertIs(body['shift'], False)
        self.assertEqual(self.requests[-1][1]['options']['num_predict'],4096)
        self.assertEqual(self.requests[-1][1]['messages'][0]['content'], long_prompt)
        self.assertEqual(isolated.runtime_profile()['prompt_overflow'], 'backend_no_truncate_no_shift')
        self.assertEqual(isolated.checkpoint_reference_profile()['context_min'], 32768)

    def test_fixed_context_rejects_oversized_input_without_sending_or_truncating(self):
        self.model.fixed_context=32768
        with patch('PineBioML.model.ollama_report.httpx.Client') as client:
            with self.assertRaisesRegex(reports.ModelOutputError,'exceeds'):
                self.model.invoke([('human','a'*31000)])
        client.assert_not_called()

    def test_http500_still_stops_and_does_not_leak_backend_body(self):
        def failed(*args,**kwargs):
            return self.client_type(transport=httpx.MockTransport(lambda req:httpx.Response(500,json={'error':'unexpected EOF PRIVATE'})))
        logs=[]
        with patch('PineBioML.model.ollama_report.httpx.Client',side_effect=failed):
            with self.assertRaises(reports.ModelServiceError) as caught:
                reports.request_model_output(self.model,'Test.',{},[],'Q4.2',logs.append)
        self.assertEqual(caught.exception.reason,'backend_connection_lost')
        self.assertNotIn('PRIVATE',''.join(logs)+str(caught.exception))

    def test_626_checkpoint_reuses_nine_questions_with_same_model_on_native_api(self):
        sources=four_sources();dataset=ClinicalDataset()
        paths=['PineBioML/report/clinical_report.py','PineBioML/report/source_references.py',
               'PineBioML/report/checkpoints.py','PineBioML/report/questions_20261215.json',
               'PineBioML/report/reviewed_references.json','PineBioML/clinical.py','PineBioML/model/llm_factory.py']
        code={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}
        code['PineBioML/report/clinical_report.py']='2db8514cef381a8fcebba9a25480fa9e307615045ce49a90f4085630989e7e24'
        config={key:str(getattr(self.base,key,None)) for key in ['model_name','openai_api_base','temperature','max_tokens']}
        config['client_type']=type(self.base).__module__+'.'+type(self.base).__qualname__
        old_fingerprint=digest(dict(summary=dataset.summary(2,'2026-02-11'),
                                    sources={cat:sources for cat in reports.QUESTIONS},model=config,code=code))
        with tempfile.TemporaryDirectory() as directory,patch('PineBioML.model.ollama_report.httpx.Client',side_effect=self.factory):
            path=Path(directory)/'checkpoint.json'
            report=reports.generate_report(2,'2026-02-11',dataset=dataset,llm=self.model,retriever=lambda _:sources,checkpoint_path=path)
            prefix={cat:report['blocks'][cat] for cat in list(reports.QUESTIONS)[:9]}
            save_checkpoint(path,old_fingerprint,prefix);old=path.read_bytes();self.requests=[]
            logs=[]
            result=reports.generate_report(2,'2026-02-11',dataset=dataset,llm=self.model,retriever=lambda _:sources,
                                            checkpoint_path=path,resume=True,progress=logs.append)
            self.assertIn('Q4.1: resumed from validated checkpoint',logs)
            self.assertEqual({cat:result['blocks'][cat] for cat in prefix},prefix)
            self.assertEqual(result['generation_runtime']['model'],'llama3.1')
            first_input=json.loads(self.requests[0][1]['messages'][1]['content'])
            self.assertEqual(first_input['question']['question'],reports.QUESTIONS['Q4.2']['question'])
            # Different model names or changed source snapshots cannot claim old identity.
            changed=copy.deepcopy(sources);changed[0]['text']+=' Changed source.'
            path.write_bytes(old);self.requests=[]
            with self.assertRaisesRegex(reports.ModelOutputError,'does not match'):
                reports.generate_report(2,'2026-02-11',dataset=dataset,llm=self.model,retriever=lambda _:changed,
                                        checkpoint_path=path,resume=True)
            self.assertEqual(self.requests,[])
            changed_model=NativeOllamaReportModel(self.base.model_copy(update={'model_name':'different-model'}))
            with self.assertRaisesRegex(reports.ModelOutputError,'does not match'):
                reports.generate_report(2,'2026-02-11',dataset=dataset,llm=changed_model,retriever=lambda _:sources,
                                        checkpoint_path=path,resume=True)
            self.assertEqual(self.requests,[])

    def test_native_flag_requires_ollama_provider(self):
        with patch.dict('os.environ',{'LLM_PROVIDER':'openai'}):
            with self.assertRaises(ValueError):native_report_model(self.base)


if __name__=='__main__':unittest.main()
