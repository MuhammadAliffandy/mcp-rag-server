"""Progress-checked service recovery preserves reports and has finite stop rules."""
import json
from pathlib import Path
import tempfile
import unittest

from PineBioML.report.clinical_report import QUESTIONS, ModelOutputError, ModelServiceError
from PineBioML.report.checkpoints import save_checkpoint
from batch_clinical_reports import run_batch
from resume_failed_reports import supervise, checkpoint_progress
from tests.test_batch_reports import FakeDataset, report
from tests.test_batch_retry import fake_word


class SupervisorTests(unittest.TestCase):
    def prepare(self,directory):
        output=Path(directory)
        def initial(pid,entered_date,**kwargs):
            if pid==2:
                save_checkpoint(kwargs['checkpoint_path'],'test',self.blocks(10))
                raise ModelServiceError('Q4.3: model service HTTP 500; reason=backend_connection_lost; after 8.5s')
            return report(pid,entered_date)
        # Initial fixture reaches a model-service pause before Patient 3.
        run_batch('2026-02-11',output_dir=output,dataset=FakeDataset(),retriever=lambda _:[],
                  model_factory=object,generator=initial,exporter=fake_word,progress=lambda _:None)
        path=output/'batch_manifest.json';manifest=json.loads(path.read_text())
        manifest['patients'][2]['status']='FAILED_RUNTIME'
        manifest['patients'][2]['error']='Previous service failure'
        path.write_text(json.dumps(manifest))
        return output

    def blocks(self,n):
        return {cat:dict(answer='Software checkpoint test.') for cat in list(QUESTIONS)[:n]}

    def run_supervisor(self,output,generator,**options):
        self.reloads=[];self.calls=[];self.retrievals=[]
        def runner(*args,**kwargs):
            self.calls.append(kwargs['retry_failed'])
            return run_batch(*args,**kwargs,generator=generator,exporter=fake_word)
        def retriever(cat):self.retrievals.append(cat);return []
        reloader=options.pop('reloader',self.reloads.append)
        return supervise(output_dir=output,dataset=FakeDataset(),model=object(),
                         retriever=retriever,batch_runner=runner,reloader=reloader,
                         backoff_seconds=0,progress=lambda _:None,**options)

    def test_backend_resets_continue_from_progress_and_eventually_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            output=self.prepare(directory);attempts=[]
            saved=json.loads((output/'batch_manifest.json').read_text())['patients'][0]
            original={output/saved[field]:(output/saved[field]).read_bytes() for field in ['report_docx','report_json']}
            def generate(pid,entered_date,**kwargs):
                self.assertTrue(kwargs['resume'])
                if pid==2:
                    attempts.append(pid)
                    if len(attempts)<=2:
                        save_checkpoint(kwargs['checkpoint_path'],'test',self.blocks(10+len(attempts)))
                        raise ModelServiceError('Q4.4: model service HTTP 500; reason=backend_connection_lost; after 8.5s')
                result=report(pid,entered_date)
                save_checkpoint(kwargs['checkpoint_path'],'test',result['blocks'])
                return result
            result=self.run_supervisor(output,generate)
            self.assertEqual(result['status'],'COMPLETE')
            self.assertEqual(result['recoveries'],2)
            self.assertEqual(len(self.calls),3);self.assertEqual(len(self.reloads),2)
            self.assertEqual(self.retrievals,list(QUESTIONS))
            self.assertEqual(result['counts'],dict(requested=3,succeeded=3,failed=0,pending=0))
            self.assertEqual([e['new_validated_questions'] for e in result['events'][:2]],[1,1])
            for path,content in original.items():self.assertEqual(path.read_bytes(),content)
            self.assertTrue((output/result['archive']).exists())

    def test_no_progress_stops_after_one_reset_instead_of_looping(self):
        with tempfile.TemporaryDirectory() as directory:
            output=self.prepare(directory)
            def fail(*args,**kwargs):raise ModelServiceError('Q4.3: model service HTTP 500; reason=backend_connection_lost; after 8.5s')
            result=self.run_supervisor(output,fail)
            self.assertEqual(result['status'],'STOPPED_NO_PROGRESS')
            self.assertEqual(result['cycles'],2);self.assertEqual(result['recoveries'],1)
            self.assertEqual(len(self.reloads),1)
            self.assertEqual(checkpoint_progress(output,'2026-02-11',3),10)

    def test_recovery_budget_remains_finite_even_with_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            output=self.prepare(directory);attempts=[]
            def fail(pid,*args,**kwargs):
                attempts.append(pid)
                save_checkpoint(kwargs['checkpoint_path'],'test',self.blocks(10+len(attempts)))
                raise ModelServiceError('Q4.3: model service HTTP 500; reason=backend_connection_lost; after 8.5s')
            result=self.run_supervisor(output,fail,max_recoveries=1)
            self.assertEqual(result['status'],'STOPPED_RECOVERY_BUDGET')
            self.assertEqual(result['cycles'],2);self.assertEqual(result['recoveries'],1)
            self.assertEqual(checkpoint_progress(output,'2026-02-11',3),12)

    def test_clinical_validation_failures_are_not_automatically_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            output=self.prepare(directory)
            def invalid(*args,**kwargs):raise ModelOutputError('Evidence quote is not in the retrieved passage')
            result=self.run_supervisor(output,invalid)
            self.assertEqual(result['status'],'STOPPED_NEEDS_REVIEW')
            self.assertEqual(result['cycles'],1);self.assertEqual(self.reloads,[])

    def test_authentication_errors_are_not_automatically_reloaded(self):
        with tempfile.TemporaryDirectory() as directory:
            output=self.prepare(directory)
            def auth(*args,**kwargs):raise ModelServiceError('Q4.3: model service HTTP 401; reason=authentication; after 0.1s')
            result=self.run_supervisor(output,auth)
            self.assertEqual(result['status'],'STOPPED_NEEDS_REVIEW')
            self.assertEqual(self.reloads,[])

    def test_invalid_checkpoint_stops_before_attempting_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            output=self.prepare(directory)
            path=output/'Patient_2_entered_2026-02-11_checkpoint.json'
            value=json.loads(path.read_text());value['blocks']['Q1.1']['answer']='Altered'
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'integrity'):
                self.run_supervisor(output,lambda *args,**kwargs:self.fail('Must not generate'))
            self.assertEqual(self.calls,[]);self.assertEqual(self.reloads,[])

    def test_cannot_start_a_new_job_when_manifest_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                supervise(output_dir=directory,dataset=FakeDataset(),model=object())

    def test_failed_model_reload_stops_without_extra_batch_cycles(self):
        with tempfile.TemporaryDirectory() as directory:
            output=self.prepare(directory)
            def fail(*args,**kwargs):raise ModelServiceError('Q4.3: model service HTTP 500; reason=backend_connection_lost; after 8.5s')
            def failed_reload(model):raise RuntimeError('Private backend details')
            result=self.run_supervisor(output,fail,reloader=failed_reload)
            self.assertEqual(result['status'],'STOPPED_RECOVERY_FAILED')
            self.assertEqual(result['cycles'],1)
            self.assertEqual(result['recovery_error_type'],'RuntimeError')
            self.assertNotIn('Private backend details',json.dumps(result))

    def test_time_budget_stops_before_another_patient_request(self):
        with tempfile.TemporaryDirectory() as directory:
            output=self.prepare(directory);times=iter([0,2])
            result=self.run_supervisor(output,lambda *args,**kwargs:self.fail('No attempt after deadline'),
                                       max_runtime_seconds=1,clock=lambda:next(times))
            self.assertEqual(result['status'],'STOPPED_TIME_BUDGET')
            self.assertEqual(self.calls,[]);self.assertEqual(self.reloads,[])


if __name__=='__main__':unittest.main()
