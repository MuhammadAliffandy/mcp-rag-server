"""HTTP 500 classification, bounded service recovery and preserving current checkpoints."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
from langchain_openai import ChatOpenAI
from PineBioML.clinical import ROOT, ClinicalDataset
from PineBioML.report import clinical_report as reports
from PineBioML.report.checkpoints import digest, save_checkpoint
from batch_clinical_reports import run_batch
from check_report_service import check_service, reload_local_ollama
from tests.test_batch_reports import FakeDataset
from tests.test_evidence_source_slots import four_sources


class ServiceRecoveryTests(unittest.TestCase):
    def test_real_sdk_http500_is_classified_without_leaking_body_or_retrying(self):
        requests=[]
        def handler(request):
            requests.append(request)
            return httpx.Response(500,json={'error':'llama runner process has terminated: PRIVATE_PATIENT_TEXT'})
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            model=ChatOpenAI(model='mock',api_key='test',base_url='http://mock.invalid/v1',http_client=client,max_retries=0)
            logs=[]
            with self.assertRaises(reports.ModelServiceError) as caught:
                reports.request_model_output(model,'Test.',{},[],'Q3.2',logs.append)
        self.assertEqual(caught.exception.status_code,500)
        self.assertEqual(caught.exception.reason,'runner_failed')
        self.assertEqual(len(requests),1)
        self.assertNotIn('PRIVATE_PATIENT_TEXT',str(caught.exception)+''.join(logs))

    def test_oom_http400_and_auth_have_specific_safe_categories(self):
        for status,body,reason in [(500,'CUDA out of memory PRIVATE','out_of_memory'),
                                   (400,'Invalid JSON schema PRIVATE','schema_rejected'),
                                   (401,'PRIVATE','authentication')]:
            with self.subTest(status=status):
                def handler(request):return httpx.Response(status,json={'error':body})
                with httpx.Client(transport=httpx.MockTransport(handler)) as client:
                    model=ChatOpenAI(model='mock',api_key='test',base_url='http://mock.invalid/v1',http_client=client,max_retries=0)
                    with self.assertRaises(reports.ModelServiceError) as caught:
                        reports.request_model_output(model,'Test.',{},[],'Q3.2')
                self.assertEqual(caught.exception.reason,reason)
                self.assertNotIn('PRIVATE',str(caught.exception))

    def test_batch_pauses_after_first_server_error_and_preserves_checkpoint(self):
        calls=[]
        def fail(pid,*args,**kwargs):
            calls.append(pid)
            save_checkpoint(kwargs['checkpoint_path'],'test',{'Q1.1':{'answer':'Saved contract test.'}})
            raise reports.ModelServiceError('Q3.2: model service HTTP 500; reason=runner_failed')
        with tempfile.TemporaryDirectory() as directory:
            result=run_batch('2026-02-11',output_dir=directory,dataset=FakeDataset(),retriever=lambda _:[],
                             model_factory=object,generator=fail,progress=lambda _:None)
            self.assertEqual(calls,[1])
            self.assertEqual(result['status'],'PAUSED_MODEL_SERVICE')
            self.assertEqual(result['counts'],dict(requested=3,succeeded=0,failed=1,pending=2))
            self.assertEqual(result['patients'][0]['status'],'FAILED_REQUEST')
            self.assertEqual(json.loads((Path(directory)/result['patients'][0]['checkpoint']).read_text())['blocks'],
                             {'Q1.1':{'answer':'Saved contract test.'}})

    def test_probe_reloads_once_then_checks_short_and_long_synthetic_requests(self):
        records=[];reloads=[]
        class Model:
            model_name='test'
        def synthetic(model,errors,progress):
            records.append(model)
            if len(records)==1:
                error=reports.ModelServiceError('HTTP 500')
                error.status_code=500;error.reason='runner_failed'
                raise error
        with patch('check_report_service.probe',side_effect=synthetic):
            result=check_service(Model(),recover=True,progress=lambda _:None,reloader=reloads.append)
        self.assertEqual(result['status'],'PASS');self.assertEqual(len(records),2);self.assertEqual(len(reloads),1)
        self.assertFalse(result['contains_patient_data'])

    def test_persistent_500_stops_after_one_reload(self):
        error=reports.ModelServiceError('HTTP 500');error.status_code=500;error.reason='runner_failed'
        reloads=[]
        with patch('check_report_service.probe',side_effect=error) as probe:
            result=check_service(object(),recover=True,progress=lambda _:None,reloader=reloads.append)
        self.assertEqual(result['status'],'BLOCKED');self.assertEqual(probe.call_count,2);self.assertEqual(len(reloads),1)

    def test_schema_and_auth_failures_do_not_reload(self):
        for status,reason in [(400,'schema_rejected'),(500,'schema_rejected'),(500,'context_limit'),(401,'authentication')]:
            error=reports.ModelServiceError('Failure');error.status_code=status;error.reason=reason
            def forbidden(model):raise AssertionError('Must not reload for this failure')
            with self.subTest(reason=reason),patch('check_report_service.probe',side_effect=error) as probe:
                result=check_service(object(),recover=True,progress=lambda _:None,reloader=forbidden)
            self.assertEqual(result['status'],'BLOCKED');self.assertEqual(probe.call_count,1)

    def test_local_reload_uses_only_configured_model_without_service_restart(self):
        requests=[]
        def handler(request):
            requests.append(request)
            return httpx.Response(200,json={'done':True,'done_reason':'unload'})
        real_client=httpx.Client
        client=real_client(transport=httpx.MockTransport(handler))
        with patch.dict(os.environ,{'LLM_PROVIDER':'ollama'}),patch('httpx.Client',return_value=client):
            reload_local_ollama(SimpleNamespace(model_name='llama3.1',openai_api_base='http://127.0.0.1:11434/v1'))
        self.assertEqual(str(requests[0].url),'http://127.0.0.1:11434/api/generate')
        self.assertEqual(json.loads(requests[0].content),dict(model='llama3.1',keep_alive=0,stream=False))
        with patch.dict(os.environ,{'LLM_PROVIDER':'ollama'}):
            with self.assertRaises(ValueError):
                reload_local_ollama(SimpleNamespace(model_name='llama3.1',openai_api_base='http://remote.invalid/v1'))

    def test_actual_probe_sdk_path_checks_both_context_sizes(self):
        requests=[]
        def handler(request):
            requests.append(json.loads(request.content))
            evidence=[]
            if requests[-1]['response_format']['json_schema']['schema']['properties']['evidence']['type']=='object':
                evidence={f'S{i}':dict(quote_id=f'S{i}Q1',statement='Software service check.') for i in range(1,5)}
            value=dict(answer='SERVICE_CHECK_OK',rationale='',evidence=evidence,flags=[])
            return httpx.Response(200,json=dict(id='test',object='chat.completion',created=0,model='mock',
                choices=[dict(index=0,message=dict(role='assistant',content=json.dumps(value)),finish_reason='stop')]))
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            model=ChatOpenAI(model='mock',api_key='test',base_url='http://mock.invalid/v1',http_client=client,max_retries=0)
            result=check_service(model,progress=lambda _:None)
        self.assertEqual(result['status'],'PASS')
        payloads=[json.loads(r['messages'][-1]['content']) for r in requests]
        self.assertEqual([len(p['synthetic_context']) for p in payloads],[0,24000,28000])
        self.assertFalse(any('patient_summary' in p for p in payloads))
        evidence_schema=requests[-1]['response_format']['json_schema']['schema']['properties']['evidence']
        self.assertEqual(evidence_schema['required'],['S1','S2','S3','S4'])
        self.assertEqual(len(evidence_schema['properties']['S4']['properties']['quote_id']['enum']),6)

    def test_simple_probes_pass_but_production_schema_http500_blocks_service(self):
        requests=[]
        def handler(request):
            data=json.loads(request.content);requests.append(data)
            if data['response_format']['json_schema']['schema']['properties']['evidence']['type']=='object':
                return httpx.Response(500,json={'error':'unexpected EOF'})
            value=dict(answer='SERVICE_CHECK_OK',rationale='',evidence=[],flags=[])
            return httpx.Response(200,json=dict(id='test',object='chat.completion',created=0,model='mock',
                choices=[dict(index=0,message=dict(role='assistant',content=json.dumps(value)),finish_reason='stop')]))
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            model=ChatOpenAI(model='mock',api_key='test',base_url='http://mock.invalid/v1',http_client=client,max_retries=0)
            result=check_service(model,progress=lambda _:None)
        self.assertEqual(result['status'],'BLOCKED')
        self.assertEqual(result['attempts'][0]['errors'][0]['reason'],'backend_connection_lost')
        self.assertEqual(len(requests),3)

    def test_error_body_fallback_reads_http_response_when_sdk_body_is_missing(self):
        request=httpx.Request('POST','http://mock.invalid/v1')
        response=httpx.Response(500,request=request,json={'error':'llama runner has unexpectedly stopped'})
        error=httpx.HTTPStatusError('Not printed',request=request,response=response)
        self.assertEqual(reports.service_error_details(error),dict(status_code=500,reason='runner_failed'))

    def test_private_backend_diagnostic_omits_request_and_redacts_key(self):
        from pydantic import SecretStr
        error=SimpleNamespace(status_code=500,body={'error':'unknown backend failure test-SECRET'})
        model=SimpleNamespace(model_name='mock',openai_api_key=SecretStr('test-SECRET'))
        with tempfile.TemporaryDirectory() as directory:
            path=reports.save_service_error(error,'Q4.2',model,28000,directory=directory)
            record=json.loads(path.read_text())
            self.assertEqual(path.stat().st_mode&0o777,0o600)
            self.assertFalse(record['request_messages_copied'])
            self.assertNotIn('test-SECRET',path.read_text())
            self.assertNotIn('patient_summary',record)
            self.assertNotIn('messages',record)
            self.assertIn('unknown backend failure',record['backend_error_body'])

    def test_synthetic_probe_records_server_reason_and_redacts_api_key(self):
        def handler(request):return httpx.Response(500,json={'error':'llama runner terminated: test-SECRET'})
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            model=ChatOpenAI(model='mock',api_key='test-SECRET',base_url='http://mock.invalid/v1',http_client=client,max_retries=0)
            logs=[];result=check_service(model,progress=logs.append)
        self.assertEqual(result['status'],'BLOCKED')
        self.assertEqual(result['attempts'][0]['errors'][0]['reason'],'runner_failed')
        self.assertNotIn('test-SECRET',json.dumps(result)+''.join(logs))
        self.assertIn('[REDACTED]',json.dumps(result))

    def test_e74e14c_checkpoint_can_recover_after_q41_without_repeating_it(self):
        class Model:
            model_name='service-contract-test'
            calls=[]
            def bind(self,**kwargs):return self
            def invoke(self,messages):
                payload=json.loads(messages[-1][1]);self.calls.append(payload['question']['question'])
                entries={p['evidence_slot']:dict(quote_id=p['quote_candidates'][0]['quote_id'],statement='Software contract test.')
                         for p in payload['retrieved_passages']}
                return SimpleNamespace(content=json.dumps(dict(answer=payload['computed_answer'] or 'Software test.',
                                                               rationale='',evidence=entries,flags=[])))
        model=Model();model.calls=[];dataset=ClinicalDataset();sources=four_sources()
        paths=['PineBioML/report/clinical_report.py','PineBioML/report/source_references.py',
               'PineBioML/report/checkpoints.py','PineBioML/report/questions_20261215.json',
               'PineBioML/report/reviewed_references.json','PineBioML/clinical.py','PineBioML/model/llm_factory.py']
        code={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}
        code['PineBioML/report/clinical_report.py']='c64f88d8804517a976d39f1608e1cc78bf02cca6e12aab6870fb361fc627b187'
        code['PineBioML/report/checkpoints.py']='aa04b3770e789ac0e019d14bb523935dabc7775217a3440c8adf17e2a12854da'
        config={key:str(getattr(model,key,None)) for key in ['model_name','openai_api_base','temperature','max_tokens']}
        config['client_type']=type(model).__module__+'.'+type(model).__qualname__
        fingerprint=digest(dict(summary=dataset.summary(58,'2026-02-11'),
                                sources={cat:sources for cat in reports.QUESTIONS},model=config,code=code))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint.json'
            report=reports.generate_report(58,'2026-02-11',dataset=dataset,llm=model,retriever=lambda _:sources,checkpoint_path=path)
            saved={cat:report['blocks'][cat] for cat in list(reports.QUESTIONS)[:9]}
            save_checkpoint(path,fingerprint,saved);model.calls=[]
            result=reports.generate_report(58,'2026-02-11',dataset=dataset,llm=model,retriever=lambda _:sources,checkpoint_path=path,resume=True)
            self.assertEqual(len(result['blocks']),18)
            self.assertNotIn(reports.QUESTIONS['Q3.1']['question'],model.calls)
            self.assertNotIn(reports.QUESTIONS['Q4.1']['question'],model.calls)
            self.assertEqual(model.calls[0],reports.QUESTIONS['Q4.2']['question'])


if __name__=='__main__':unittest.main()
