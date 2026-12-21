"""Selective retries preserve successes, original manifests and checkpoint identity."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from batch_clinical_reports import run_batch, RetrySetupError
from PineBioML.report.clinical_report import ModelOutputError
from PineBioML.report.checkpoints import save_checkpoint
from tests.test_batch_reports import FakeDataset, report


def fake_word(value,path):
    Path(path).write_bytes(b'Software export fixture '+str(value['header']['patient_id']).encode())


class BatchRetryTests(unittest.TestCase):
    def initial(self,directory,patient_count=3):
        dataset=FakeDataset();dataset.patient_count=patient_count
        options=dict(output_dir=directory,dataset=dataset,retriever=lambda _:[],model_factory=object,
                     exporter=fake_word,progress=lambda _:None)
        def fail_even(pid,entered_date,**kwargs):
            if pid%2==0 and pid<=60:raise ModelOutputError(f'Q3.1: software fixture failure {pid%3}')
            return report(pid,entered_date)
        manifest=run_batch('2026-02-11',generator=fail_even,**options)
        return manifest,options

    def test_actual_32_success_30_failed_shape_only_retries_30_then_archives_all_62(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory);old,options=self.initial(directory,62)
            self.assertEqual(old['counts'],dict(requested=62,succeeded=32,failed=30,pending=0))
            originals={}
            for row in old['patients']:
                if row['status']=='SUCCESS':
                    for field in ['report_docx','report_json']:
                        path=output/row[field];originals[path]=(path.read_bytes(),path.stat().st_mtime_ns)
            calls=[]
            def resume(pid,entered_date,**kwargs):
                calls.append(pid)
                self.assertTrue(kwargs['resume'])
                self.assertEqual(kwargs['checkpoint_path'],output/f'Patient_{pid}_entered_2026-02-11_checkpoint.json')
                return report(pid,entered_date)
            logs=[];options['progress']=logs.append
            result=run_batch('2026-02-11',retry_failed=True,generator=resume,**options)
            self.assertEqual(calls,list(range(2,61,2)))
            self.assertEqual(result['counts'],dict(requested=62,succeeded=62,failed=0,pending=0))
            self.assertEqual(result['status'],'COMPLETE')
            self.assertTrue(any('30 failed patient(s); 32 recorded successes' in line for line in logs))
            for path,(content,modified) in originals.items():
                self.assertEqual(path.read_bytes(),content)
                self.assertEqual(path.stat().st_mtime_ns,modified)
            for row in result['patients']:
                self.assertNotIn('error',row)
            with zipfile.ZipFile(output/result['archive']) as bundle:
                self.assertEqual(len(bundle.namelist()),62)
            history=list((output/'history').glob('*.json'))
            self.assertEqual(len(history),1)
            self.assertEqual(json.loads(history[0].read_text()),old)

    def test_retry_preflight_preserves_real_manifest_and_failed_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            old,options=self.initial(directory)
            path=Path(directory)/'batch_manifest.json';before=path.read_bytes()
            def forbidden(*args,**kwargs):raise AssertionError('No model or generation in preflight')
            options['model_factory']=forbidden
            result=run_batch('2026-02-11',retry_failed=True,preflight_only=True,generator=forbidden,**options)
            self.assertEqual(result['status'],'PREFLIGHT_READY')
            self.assertEqual(result['retry_patient_ids'],[2])
            self.assertEqual(path.read_bytes(),before)
            self.assertTrue((Path(directory)/'retry_plan.json').exists())
            self.assertFalse((Path(directory)/'history').exists())

    def test_changed_success_artifact_blocks_retry_before_model_and_keeps_manifest(self):
        for field in ['report_docx','report_json']:
            with self.subTest(field=field),tempfile.TemporaryDirectory() as directory:
                old,options=self.initial(directory)
                manifest=Path(directory)/'batch_manifest.json';before=manifest.read_bytes()
                path=Path(directory)/old['patients'][0][field]
                if field=='report_json':
                    value=json.loads(path.read_text());value['blocks']['Q1.1']['answer']='Altered'
                    path.write_text(json.dumps(value))
                else:path.unlink()
                def forbidden():raise AssertionError('No model for invalid retained artifacts')
                options['model_factory']=forbidden
                with self.assertRaisesRegex(RetrySetupError,'retained success failed verification'):
                    run_batch('2026-02-11',retry_failed=True,**options)
                self.assertEqual(manifest.read_bytes(),before)

    def test_legacy_success_json_is_checked_against_its_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            old,options=self.initial(directory);output=Path(directory)
            for row in old['patients']:
                if row['status']!='SUCCESS':continue
                row.pop('report_json_sha256')
                value=json.loads((output/row['report_json']).read_text())
                save_checkpoint(output/row['checkpoint'],'test',value['blocks'])
            (output/'batch_manifest.json').write_text(json.dumps(old))
            calls=[]
            def resume(pid,entered_date,**kwargs):calls.append(pid);return report(pid,entered_date)
            result=run_batch('2026-02-11',retry_failed=True,generator=resume,**options)
            self.assertEqual(calls,[2]);self.assertEqual(result['status'],'COMPLETE')

    def test_legacy_success_json_with_modified_checkpoint_is_not_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            old,options=self.initial(directory);output=Path(directory)
            row=old['patients'][0];row.pop('report_json_sha256')
            value=json.loads((output/row['report_json']).read_text())
            save_checkpoint(output/row['checkpoint'],'test',value['blocks'])
            checkpoint=json.loads((output/row['checkpoint']).read_text())
            checkpoint['block_hashes']['Q1.1']='invalid'
            (output/row['checkpoint']).write_text(json.dumps(checkpoint))
            (output/'batch_manifest.json').write_text(json.dumps(old))
            with self.assertRaises(RetrySetupError):run_batch('2026-02-11',retry_failed=True,**options)

    def test_bad_job_or_running_state_is_refused_before_manifest_overwrite(self):
        for change in ['date','range','dataset','running','duplicate']:
            with self.subTest(change=change),tempfile.TemporaryDirectory() as directory:
                old,options=self.initial(directory);output=Path(directory)
                current=copy.deepcopy(old);entered_date='2026-02-11'
                if change=='date':entered_date='2026-02-12'
                if change=='range':options['end_patient']=2
                if change=='dataset':current['dataset_sha256']='changed'
                if change=='running':current['patients'][1]['status']='RUNNING'
                if change=='duplicate':current['patients'][1]['patient_id']=1
                manifest=output/'batch_manifest.json';manifest.write_text(json.dumps(current));before=manifest.read_bytes()
                with self.assertRaises(RetrySetupError):run_batch(entered_date,retry_failed=True,**options)
                self.assertEqual(manifest.read_bytes(),before)

    def test_preflight_failure_can_be_retried_after_data_is_corrected(self):
        with tempfile.TemporaryDirectory() as directory:
            old,options=self.initial(directory);output=Path(directory)
            old['patients'][1]['status']='PREFLIGHT_FAILED'
            (output/'batch_manifest.json').write_text(json.dumps(old))
            calls=[]
            def resume(pid,entered_date,**kwargs):calls.append(pid);return report(pid,entered_date)
            result=run_batch('2026-02-11',retry_failed=True,generator=resume,**options)
            self.assertEqual(calls,[2]);self.assertEqual(result['status'],'COMPLETE')

    def test_failed_retry_retains_earlier_successes_and_remains_selectable(self):
        with tempfile.TemporaryDirectory() as directory:
            old,options=self.initial(directory)
            def fail(*args,**kwargs):raise ModelOutputError('Q3.1: still invalid')
            result=run_batch('2026-02-11',retry_failed=True,generator=fail,**options)
            self.assertEqual(result['counts'],old['counts'])
            self.assertIsNone(result['archive'])
            calls=[]
            def resume(pid,entered_date,**kwargs):calls.append(pid);return report(pid,entered_date)
            result=run_batch('2026-02-11',retry_failed=True,generator=resume,**options)
            self.assertEqual(calls,[2]);self.assertEqual(result['status'],'COMPLETE')

    def test_no_failures_does_not_construct_model_or_rewrite_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            old,options=self.initial(directory,1)
            path=Path(directory)/'batch_manifest.json';before=path.read_bytes()
            def forbidden():raise AssertionError('No model without retry candidates')
            options['model_factory']=forbidden
            result=run_batch('2026-02-11',retry_failed=True,**options)
            self.assertEqual(result['status'],'COMPLETE');self.assertEqual(path.read_bytes(),before)

    def test_model_setup_failure_does_not_erase_failed_patient_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            old,options=self.initial(directory)
            def unavailable():raise TimeoutError('Private transport details')
            options['model_factory']=unavailable
            result=run_batch('2026-02-11',retry_failed=True,**options)
            self.assertEqual(result['status'],'BLOCKED_MODEL_SETUP')
            self.assertEqual(result['patients'][1]['status'],'FAILED_VALIDATION')
            options['model_factory']=object;calls=[]
            def resume(pid,entered_date,**kwargs):calls.append(pid);return report(pid,entered_date)
            result=run_batch('2026-02-11',retry_failed=True,generator=resume,**options)
            self.assertEqual(calls,[2]);self.assertEqual(result['status'],'COMPLETE')

    def test_paused_retry_keeps_unattempted_failures_selectable(self):
        with tempfile.TemporaryDirectory() as directory:
            old,options=self.initial(directory,10);calls=[]
            def fail(pid,*args,**kwargs):calls.append(pid);raise ModelOutputError('Q3.1: identical failure')
            result=run_batch('2026-02-11',retry_failed=True,generator=fail,**options)
            self.assertEqual(calls,[2,4,6])
            self.assertEqual(result['status'],'PAUSED_REPEATED_VALIDATION')
            self.assertEqual(result['counts']['failed'],5)
            calls=[]
            def resume(pid,entered_date,**kwargs):calls.append(pid);return report(pid,entered_date)
            result=run_batch('2026-02-11',retry_failed=True,generator=resume,**options)
            self.assertEqual(calls,[2,4,6,8,10]);self.assertEqual(result['status'],'COMPLETE')

    def test_pending_rows_are_not_included_in_failed_only_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            old,options=self.initial(directory);path=Path(directory)/'batch_manifest.json'
            old['patients'][2].update(status='PENDING',report_docx=None,report_json=None)
            path.write_text(json.dumps(old));calls=[]
            def resume(pid,entered_date,**kwargs):calls.append(pid);return report(pid,entered_date)
            result=run_batch('2026-02-11',retry_failed=True,generator=resume,**options)
            self.assertEqual(calls,[2]);self.assertEqual(result['patients'][2]['status'],'PENDING')
            self.assertIsNone(result['archive'])

    def test_missing_manifest_does_not_start_a_fresh_run(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RetrySetupError):
                run_batch('2026-02-11',retry_failed=True,output_dir=directory,dataset=FakeDataset())
            self.assertFalse((Path(directory)/'batch_manifest.json').exists())

    def test_fresh_retry_is_refused(self):
        with self.assertRaises(RetrySetupError):run_batch('2026-02-11',retry_failed=True,resume=False)


if __name__=='__main__':unittest.main()
