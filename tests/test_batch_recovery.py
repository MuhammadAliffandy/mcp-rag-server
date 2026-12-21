"""Recovery regressions: presentation, exact legacy inputs, and batch visibility."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from PineBioML.clinical import ClinicalDataset, ROOT
from PineBioML.report import clinical_report as reports
from PineBioML.report.checkpoints import digest, save_checkpoint
from batch_clinical_reports import run_batch, batch_lock, BatchAlreadyRunningError
from inspect_report_batch import inspect_batch
from tests.test_batch_reports import FakeDataset, report
from tests.test_evidence_source_slots import four_sources


class PresentationTests(unittest.TestCase):
    def test_bold_and_heading_are_plain_text_without_mutating_original(self):
        original=dict(answer='### **High risk**',rationale='Use **surveillance**.',
                      flags=['Confirm **details**.'],evidence=[])
        snapshot=copy.deepcopy(original)
        result=reports.validate_model_output(original,[])
        self.assertEqual(result,dict(answer='High risk',rationale='Use surveillance.',
                                     flags=['Confirm details.'],evidence=[]))
        self.assertEqual(original,snapshot)

    def test_real_placeholders_and_internal_codes_still_fail_with_field_reason(self):
        for value,reason in [('**[X]**','placeholder'),('[exam]','placeholder'),
                             ('extent=PRIVATE_VALUE','internal column code'),
                             ('REQUIRED OUTPUT PRIVATE_VALUE','prompt or working-step text'),
                             ('**Unclosed PRIVATE_VALUE','unsupported markdown')]:
            with self.subTest(reason=reason):
                invalid=dict(answer='Yes.',rationale=value,evidence=[],flags=[])
                with self.assertRaises(ValueError) as caught:reports.validate_model_output(invalid,[])
                self.assertIn(reason+' in rationale',str(caught.exception))
                self.assertNotIn('PRIVATE_VALUE',str(caught.exception))

    def test_presentation_is_fixed_on_first_response_not_regenerated(self):
        class Model:
            calls=0
            def invoke(self,messages):
                self.calls+=1
                return SimpleNamespace(content=json.dumps(dict(
                    answer='**High risk**',rationale='### Explanation\nAssess **risk**.',evidence=[],flags=[])))
        model=Model()
        result=reports.request_model_output(model,'Contract test.',{},[],'Q3.1')
        self.assertEqual(result['answer'],'High risk')
        self.assertEqual(model.calls,1)

    def test_normalization_does_not_modify_source_quote_or_citation(self):
        sources=four_sources()
        catalogue=reports.quote_catalogue(sources,'Q3.1')
        selected={slot:dict(quote_id=next(k for k,v in catalogue.items() if v['source_id']==source_id),
                            statement='**Guideline** statement.')
                  for slot,source_id in reports.evidence_source_slots(catalogue).items()}
        value=reports.flatten_evidence_slots(dict(answer='Risk.',rationale='',evidence=selected,flags=[]),catalogue)
        value=reports.resolve_evidence_selections(value,catalogue)
        before=copy.deepcopy(value)
        result=reports.validate_model_output(value,sources)
        for old,new in zip(before['evidence'],result['evidence']):
            self.assertEqual(old['quote'],new['quote'])
            self.assertEqual(old['citation'],new['citation'])
            self.assertEqual(new['statement'],'Guideline statement.')
        invalid=copy.deepcopy(before);invalid['evidence'][0]['quote']='A completely fabricated quotation.'
        with self.assertRaisesRegex(ValueError,'not in the retrieved passage'):
            reports.validate_model_output(invalid,sources)


class RecoveryTests(unittest.TestCase):
    def test_exact_legacy_checkpoint_resumes_without_model_calls_but_changed_inputs_fail(self):
        class Model:
            model_name='recovery-test'
            calls=0
            fail=False
            def bind(self,**kwargs):return self
            def invoke(self,messages):
                self.calls+=1
                payload=json.loads(messages[-1][1])
                self.questions.append(payload['question']['question'])
                if self.fail:raise AssertionError('A saved question was unnecessarily regenerated')
                return SimpleNamespace(content=json.dumps(dict(
                    answer=payload['computed_answer'] or '**Software contract test.**',rationale='',flags=[],
                    evidence={p['evidence_slot']:dict(quote_id=p['quote_candidates'][0]['quote_id'],statement='Software contract test.')
                              for p in payload['retrieved_passages']})))
        model=Model();model.questions=[];sources=four_sources();dataset=ClinicalDataset()
        # Build the old fingerprint from actual old code hashes and identical semantic inputs.
        code_paths=['PineBioML/report/clinical_report.py','PineBioML/report/source_references.py',
                    'PineBioML/report/checkpoints.py','PineBioML/report/questions_20261215.json',
                    'PineBioML/report/reviewed_references.json','PineBioML/clinical.py','PineBioML/model/llm_factory.py']
        code={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in code_paths}
        code.update({'PineBioML/report/clinical_report.py':'473b41c0950a12f57a43aee72e1b274939d3c0802df8c0ac103d812b3766ae35',
                     'PineBioML/report/checkpoints.py':'9c476f0d69787611ec63568384b12e00fb29469c0f2a8314fd61113694d3eeec'})
        config={k:str(getattr(model,k,None)) for k in ['model_name','openai_api_base','temperature','max_tokens']}
        config['client_type']=type(model).__module__+'.'+type(model).__qualname__
        legacy=digest(dict(summary=dataset.summary(1,'2024-04-25'),
                           sources={category:sources for category in reports.QUESTIONS},model=config,code=code))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint.json'
            result=reports.generate_report(1,'2024-04-25',llm=model,dataset=dataset,
                                            retriever=lambda _:sources,checkpoint_path=path)
            save_checkpoint(path,legacy,result['blocks'])
            legacy_bytes=path.read_bytes();model.fail=True;model.calls=0
            recovered=reports.generate_report(1,'2024-04-25',llm=model,dataset=dataset,
                                               retriever=lambda _:sources,checkpoint_path=path,resume=True)
            self.assertEqual(recovered['blocks'],result['blocks'])
            self.assertEqual(model.calls,0)
            self.assertNotEqual(json.loads(path.read_text())['fingerprint'],legacy)
            # Reproduce the screenshot's Q3.1 boundary with six previously saved questions.
            first_six=list(reports.QUESTIONS)[:6]
            save_checkpoint(path,legacy,{cat:result['blocks'][cat] for cat in first_six})
            model.fail=False;model.calls=0;model.questions=[];logs=[]
            recovered=reports.generate_report(1,'2024-04-25',llm=model,dataset=dataset,
                                               retriever=lambda _:sources,checkpoint_path=path,resume=True,progress=logs.append)
            self.assertEqual(len(recovered['blocks']),18)
            self.assertFalse(set(model.questions)&{reports.QUESTIONS[cat]['question'] for cat in first_six})
            self.assertEqual(model.questions.count(reports.QUESTIONS['Q3.1']['question']),1)
            self.assertIn('Q3.1: presentation wrappers normalized; source quotations unchanged',logs)
            # The same old checkpoint must fail for different sources/model/patient inputs.
            model.fail=True;model.calls=0
            changed=copy.deepcopy(sources);changed[0]['text']+=' Changed source.'
            for pid,model_name,selected in [(1,'recovery-test',changed),(1,'changed-model',sources),(2,'recovery-test',sources)]:
                path.write_bytes(legacy_bytes);model.model_name=model_name
                with self.assertRaisesRegex(reports.ModelOutputError,'does not match'):
                    reports.generate_report(pid,'2024-04-25',llm=model,dataset=dataset,
                                            retriever=lambda _:selected,checkpoint_path=path,resume=True)
                self.assertEqual(path.read_bytes(),legacy_bytes)
                self.assertEqual(model.calls,0)

    def test_three_identical_validation_failures_pause_and_keep_pending_patients(self):
        dataset=FakeDataset();dataset.patient_count=5;calls=[]
        def fail(pid,*args,**kwargs):
            calls.append(pid);raise reports.ModelOutputError('Q3.1: placeholder in answer')
        with tempfile.TemporaryDirectory() as directory:
            result=run_batch('2026-02-11',output_dir=directory,dataset=dataset,retriever=lambda _:[],
                             model_factory=object,generator=fail,progress=lambda _:None)
            self.assertEqual(result['status'],'PAUSED_REPEATED_VALIDATION')
            self.assertEqual(calls,[1,2,3])
            self.assertEqual(result['counts']['pending'],2)

    def test_q44_output_limits_keep_those_reports_failed_and_batch_continues(self):
        dataset = FakeDataset()
        dataset.patient_count = 5
        calls = []

        def generate(pid, *args, **kwargs):
            calls.append(pid)
            if pid <= 3:
                raise reports.Q44OutputLimitError('Q4.4: hit output limit twice')
            return report(pid, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            result = run_batch('2026-02-11', output_dir=directory, dataset=dataset, retriever=lambda _: [],
                               model_factory=object, generator=generate, progress=lambda _: None)
            self.assertEqual(calls, [1, 2, 3, 4, 5])
            self.assertEqual(result['status'], 'COMPLETE_WITH_FAILURES')
            self.assertEqual(result['counts'], dict(requested=5, succeeded=2, failed=3, pending=0))

    def test_manifest_history_and_status_inspection_do_not_call_models(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            result=run_batch('2026-02-11',output_dir=output,dataset=FakeDataset(),retriever=lambda _:[],
                             model_factory=object,generator=report,progress=lambda _:None)
            previous=(output/'batch_manifest.json').read_bytes()
            path=output/'Patient_1_entered_2026-02-11_checkpoint.json'
            save_checkpoint(path,'test',{'Q1.1':{'answer':'test'}})
            with batch_lock(output):
                state=inspect_batch(output)
                self.assertEqual(state['process'],'LOCK_HELD')
                self.assertEqual(state['counts'],{'SUCCESS':3})
                self.assertEqual(state['patients'][0]['checkpoint']['completed'],1)
                with self.assertRaises(BatchAlreadyRunningError):
                    with batch_lock(output):self.fail('Duplicate lock acquired')
            self.assertEqual(inspect_batch(output)['process'],'NO_LOCK_HOLDER')
            data=json.loads(path.read_text());data['blocks']['Q1.1']['answer']='tampered'
            path.write_text(json.dumps(data))
            self.assertEqual(inspect_batch(output)['patients'][0]['checkpoint']['state'],'UNREADABLE_OR_INVALID')
            def forbidden():raise AssertionError('Preflight must not create a model')
            run_batch('2026-02-11',output_dir=output,dataset=FakeDataset(),retriever=lambda _:[],
                      model_factory=forbidden,preflight_only=True,progress=lambda _:None)
            history=list((output/'history').glob('*.json'))
            self.assertEqual(len(history),1)
            self.assertEqual(history[0].read_bytes(),previous)


if __name__=='__main__':unittest.main()
