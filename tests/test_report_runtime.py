"""Transport, compact context and resumable validated-block regression tests."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PineBioML.report.clinical_report import (
    QUESTIONS, ModelOutputError, generate_report, request_model_output,
    model_source_context, quote_catalogue,
)
from PineBioML.report.checkpoints import load_checkpoint, save_checkpoint, CheckpointError
from tests.test_evidence_source_slots import four_sources, complete_slots, response


class RuntimeTests(unittest.TestCase):
    def test_reviewed_context_excludes_bibliography_but_preserves_all_quotes(self):
        sources=four_sources();catalogue=quote_catalogue(sources,'Q1.2')
        for p in sources:p['bibliography']+=' IRRELEVANT FRONT MATTER '*1000
        compact=model_source_context(sources,catalogue)
        for original,wire in zip(sources,compact):
            self.assertNotIn('bibliography',wire)
            self.assertNotIn('publication_proof',wire['publication_reference'])
            expected=[dict(quote_id=k,text=v['quote']) for k,v in catalogue.items() if v['source_id']==original['source_id']]
            self.assertEqual(wire['quote_candidates'],expected)
        self.assertLess(len(json.dumps(compact)),len(json.dumps(sources))*.3)

    def test_timeout_stops_after_one_invoke_and_hides_exception_body(self):
        class FakeModel:
            calls=0
            def bind(self,**kwargs):return self
            def invoke(self,messages):
                self.calls+=1;raise TimeoutError('PRIVATE_REQUEST_OR_CONNECTION_TEXT')
        model=FakeModel();logs=[]
        with self.assertRaises(ModelOutputError) as caught:
            request_model_output(model,'Contract test.',{},four_sources(),'Q1.2',logs.append)
        self.assertEqual(model.calls,1)
        self.assertIn('Q1.2: model timeout failure',str(caught.exception))
        self.assertNotIn('PRIVATE_REQUEST_OR_CONNECTION_TEXT',str(caught.exception)+''.join(logs))

    def test_programming_error_is_not_misreported_as_timeout(self):
        class FakeModel:
            def invoke(self,messages):raise AssertionError('programming failure')
        with self.assertRaises(AssertionError):
            request_model_output(FakeModel(),'Contract test.',{},[],'Q1.2')

    def test_real_openai_timeout_is_classified_and_not_retried(self):
        try:
            import httpx
            from langchain_openai import ChatOpenAI
        except ImportError:self.skipTest('Optional transport dependencies are not installed')
        calls=[]
        def handler(request):
            calls.append(request)
            raise httpx.ReadTimeout('private transport details',request=request)
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            model=ChatOpenAI(model='mock-model',api_key='test-placeholder',base_url='http://mock.invalid/v1',
                            http_client=client,max_retries=0)
            with self.assertRaisesRegex(ModelOutputError,'model timeout failure'):
                request_model_output(model,'Contract test.',{},four_sources(),'Q1.2')
        self.assertEqual(len(calls),1)


    def test_waiting_heartbeat_is_visible_and_worker_stops(self):
        import threading
        observed=threading.Event();logs=[]
        class FakeModel:
            def invoke(self,messages):
                if not observed.wait(1):raise AssertionError('Heartbeat was not emitted')
                return SimpleNamespace(content=json.dumps(dict(answer='No.',rationale='',evidence=[],flags=[])))
        def progress(message):
            logs.append(message)
            if 'waiting for model' in message:observed.set()
        with patch('PineBioML.report.clinical_report._MODEL_HEARTBEAT_SECONDS',0.005):
            request_model_output(FakeModel(),'Contract test.',{},[],'HEARTBEAT-TEST',progress)
        self.assertTrue(observed.is_set())
        self.assertFalse(any(t.name=='colonosense-heartbeat-HEARTBEAT-TEST' and t.is_alive() for t in threading.enumerate()))


class CheckpointTests(unittest.TestCase):
    def test_atomic_roundtrip_and_tampering_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint.json'
            save_checkpoint(path,'job-fingerprint',{'Q1.1':{'answer':'test'}})
            self.assertEqual(load_checkpoint(path,'job-fingerprint',['Q1.1','Q1.2']),{'Q1.1':{'answer':'test'}})
            content=json.loads(path.read_text());content['blocks']['Q1.1']['answer']='tampered'
            path.write_text(json.dumps(content))
            with self.assertRaises(CheckpointError):load_checkpoint(path,'job-fingerprint',['Q1.1'])
            self.assertFalse(list(Path(directory).glob('*.tmp')))

    def test_changed_job_and_nonprefix_blocks_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint.json'
            save_checkpoint(path,'old-job',{'Q1.1':{'answer':'test'}})
            with self.assertRaises(CheckpointError):load_checkpoint(path,'new-job',['Q1.1'])
            save_checkpoint(path,'job',{'Q1.2':{'answer':'test'}})
            with self.assertRaises(CheckpointError):load_checkpoint(path,'job',['Q1.1','Q1.2'])

    def test_completed_questions_survive_timeout_and_resume_does_not_repeat_them(self):
        class FakeModel:
            model_name='runtime-test-model'
            fail=True
            def bind(self,**kwargs):return self
            def invoke(self,messages):
                payload=json.loads(messages[-1][1]);question=payload['question']['question']
                self.calls.append(question)
                if self.fail and question==QUESTIONS['Q1.2']['question']:raise TimeoutError('test timeout')
                evidence={p['evidence_slot']:dict(quote_id=p['quote_candidates'][0]['quote_id'],statement='Software contract test.')
                          for p in payload['retrieved_passages']}
                return SimpleNamespace(content=json.dumps(dict(answer=payload['computed_answer'] or 'Guideline-dependent contract test.',
                    rationale='Software contract test.',evidence=evidence,flags=[])))
        model=FakeModel();model.calls=[];sources=four_sources()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint.json'
            with self.assertRaisesRegex(ModelOutputError,'Q1.2: model timeout failure'):
                generate_report(1,'2024-04-25',llm=model,retriever=lambda _:sources,checkpoint_path=path)
            self.assertEqual(list(json.loads(path.read_text())['blocks']),['Q1.1'])
            model.fail=False;model.calls=[];model.request_timeout=600;logs=[]
            report=generate_report(1,'2024-04-25',llm=model,retriever=lambda _:sources,checkpoint_path=path,resume=True,progress=logs.append)
            self.assertNotIn(QUESTIONS['Q1.1']['question'],model.calls)
            self.assertIn('Q1.1: resumed from validated checkpoint',logs)
            self.assertEqual(len(report['blocks']),18)
            self.assertEqual(len(json.loads(path.read_text())['blocks']),18)
            model.calls=[]
            report=generate_report(1,'2024-04-25',llm=model,retriever=lambda _:sources,checkpoint_path=path,resume=True)
            self.assertEqual(model.calls,[])
            changed=copy.deepcopy(sources);changed[0]['text']+=' Changed source snapshot.'
            with self.assertRaisesRegex(ModelOutputError,'does not match'):
                generate_report(1,'2024-04-25',llm=model,retriever=lambda _:changed,checkpoint_path=path,resume=True)
            self.assertEqual(model.calls,[])


class FactoryTests(unittest.TestCase):
    def test_report_timeout_and_retries_are_explicit_without_changing_legacy_defaults(self):
        try:
            from PineBioML.model import llm_factory
        except ImportError:self.skipTest('Optional model dependencies are not installed')
        with patch.object(llm_factory,'load_dotenv'),patch.dict('os.environ',{'LLM_PROVIDER':'ollama','OLLAMA_MODEL':'test-model'}),patch.object(llm_factory,'ChatOpenAI') as constructor:
            llm_factory.get_llm(timeout_seconds=300,max_retries=0)
            self.assertEqual(constructor.call_args.kwargs['timeout'].read,300)
            self.assertEqual(constructor.call_args.kwargs['timeout'].connect,10)
            self.assertEqual(constructor.call_args.kwargs['max_retries'],0)
            llm_factory.get_llm()
            self.assertEqual(constructor.call_args.kwargs['timeout'],180)
            self.assertEqual(constructor.call_args.kwargs['max_retries'],2)
            for seconds in [0,-1,float('nan'),float('inf')]:
                with self.assertRaises(ValueError):llm_factory.get_llm(timeout_seconds=seconds)


if __name__=='__main__':unittest.main()
