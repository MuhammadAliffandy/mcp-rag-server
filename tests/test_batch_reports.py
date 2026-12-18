"""Batch orchestration tests use synthetic reports; no real model calls."""
from pathlib import Path
import tempfile
import unittest
import zipfile

from batch_clinical_reports import run_batch
from PineBioML.clinical import ClinicalDataError
from PineBioML.report.clinical_report import QUESTIONS, ModelOutputError, ModelRequestError, export_docx


class FakeDataset:
    patient_count=3
    def summary(self,pid,entered_date):
        return dict(patient_id=pid,entered_date=entered_date.replace('-','/'),index_date='2025/01/01')


def report(pid,entered_date,**kwargs):
    return dict(schema_version='2026-12-15',generated_date='2026/12/18',header=dict(
        patient_id=pid,entered_date=entered_date.replace('-','/'),index_date='2025/01/01',gap_days=406,
        age=40,sex='female',disease_duration_years=5.0,extent='pancolitis'),
        blocks={cat:dict(heading=cat+' '+spec['question'],answer='Synthetic software test only.',
                        patient_data_used=['Synthetic data.'],rationale='Software contract test.',evidence=[],flags=[],sources={})
                for cat,spec in QUESTIONS.items()})


class BatchTests(unittest.TestCase):
    def test_success_creates_one_word_and_json_per_patient_and_word_only_zip(self):
        from docx import Document
        from io import BytesIO
        with tempfile.TemporaryDirectory() as directory:
            result=run_batch('2026-02-11',output_dir=directory,dataset=FakeDataset(),retriever=lambda _:[],
                             model_factory=object,generator=report,progress=lambda _:None)
            self.assertEqual(result['status'],'COMPLETE')
            self.assertEqual(result['counts'],dict(requested=3,succeeded=3,failed=0,pending=0))
            self.assertEqual(result['clinical_review'],'PENDING')
            self.assertEqual(len(list(Path(directory).glob('Patient_*.docx'))),3)
            self.assertEqual(len(list(Path(directory).glob('Patient_*.json'))),3)
            with zipfile.ZipFile(Path(directory)/result['archive']) as archive:
                self.assertEqual(len(archive.namelist()),3)
                self.assertTrue(all(name.endswith('.docx') for name in archive.namelist()))
                document=Document(BytesIO(archive.read(archive.namelist()[0])))
                self.assertEqual(sum(p.style.name=='Heading 2' for p in document.paragraphs),18)

    def test_validation_failure_is_recorded_and_later_patients_continue(self):
        calls=[]
        def generator(pid,entered_date,**kwargs):
            calls.append(pid)
            if pid==2:raise ModelOutputError('Q1.2: software validation failure')
            return report(pid,entered_date)
        with tempfile.TemporaryDirectory() as directory:
            # Existing files cannot make a failed patient count as successful.
            (Path(directory)/'Patient_2_2025-01-01.docx').write_text('old output')
            result=run_batch('2026-02-11',output_dir=directory,dataset=FakeDataset(),retriever=lambda _:[],
                             model_factory=object,generator=generator,progress=lambda _:None)
            self.assertEqual(calls,[1,2,3])
            self.assertEqual(result['counts']['succeeded'],2)
            self.assertEqual(result['patients'][1]['status'],'FAILED_VALIDATION')
            self.assertIsNone(result['patients'][1]['report_docx'])
            self.assertIsNone(result['archive'])

    def test_preflight_only_never_constructs_a_model_or_generates_reports(self):
        def forbidden(*args,**kwargs):raise AssertionError('No model/generation during preflight')
        with tempfile.TemporaryDirectory() as directory:
            result=run_batch('2026-02-11',output_dir=directory,dataset=FakeDataset(),retriever=lambda _:[],
                             preflight_only=True,model_factory=forbidden,generator=forbidden,progress=lambda _:None)
            self.assertEqual(result['status'],'PREFLIGHT_READY')
            self.assertFalse(list(Path(directory).glob('*.docx')))

    def test_source_metadata_failure_is_global_and_happens_before_model_setup(self):
        def forbidden():raise AssertionError('Model should not be initialized')
        source=dict(source='unreviewed.pdf',source_id='unknown',bibliography='Not reviewed',text='Source text')
        with tempfile.TemporaryDirectory() as directory:
            result=run_batch('2026-02-11',output_dir=directory,dataset=FakeDataset(),retriever=lambda _:[source],
                             model_factory=forbidden,progress=lambda _:None)
            self.assertEqual(result['status'],'BLOCKED_SOURCE_METADATA')
            self.assertTrue(result['source_issues'])

    def test_three_consecutive_transport_failures_pause_remaining_patients(self):
        dataset=FakeDataset();dataset.patient_count=5
        calls=[]
        def timeout(pid,*args,**kwargs):calls.append(pid);raise ModelRequestError('Q1.1: request timeout')
        with tempfile.TemporaryDirectory() as directory:
            result=run_batch('2026-02-11',output_dir=directory,dataset=dataset,retriever=lambda _:[],
                             model_factory=object,generator=timeout,progress=lambda _:None)
            self.assertEqual(calls,[1,2,3])
            self.assertEqual(result['status'],'PAUSED_MODEL_SERVICE')
            self.assertEqual(result['counts']['pending'],2)
            self.assertIsNone(result['archive'])

    def test_resume_option_and_unique_checkpoint_path_are_forwarded(self):
        checkpoints=[]
        def generator(pid,entered_date,**kwargs):
            self.assertTrue(kwargs['resume'])
            self.assertEqual(kwargs['model_timeout_seconds'],300)
            checkpoints.append(kwargs['checkpoint_path'])
            return report(pid,entered_date)
        with tempfile.TemporaryDirectory() as directory:
            run_batch('2026-02-11',output_dir=directory,dataset=FakeDataset(),retriever=lambda _:[],
                      model_factory=object,generator=generator,progress=lambda _:None)
            self.assertEqual(len(set(checkpoints)),3)
            self.assertTrue(all('entered_2026-02-11' in str(p) for p in checkpoints))

    def test_patient_preflight_failure_does_not_block_other_patients(self):
        class Dataset(FakeDataset):
            def summary(self,pid,entered_date):
                if pid==2:raise ClinicalDataError('Synthetic invalid patient row')
                return super().summary(pid,entered_date)
        calls=[]
        def generator(pid,entered_date,**kwargs):calls.append(pid);return report(pid,entered_date)
        with tempfile.TemporaryDirectory() as directory:
            result=run_batch('2026-02-11',output_dir=directory,dataset=Dataset(),retriever=lambda _:[],
                             model_factory=object,generator=generator,progress=lambda _:None)
            self.assertEqual(calls,[1,3])
            self.assertEqual(result['patients'][1]['status'],'PREFLIGHT_FAILED')

    def test_wrong_patient_report_is_not_exported_as_success(self):
        def wrong(pid,entered_date,**kwargs):return report(99,entered_date)
        with tempfile.TemporaryDirectory() as directory:
            result=run_batch('2026-02-11',1,1,directory,dataset=FakeDataset(),retriever=lambda _:[],
                             model_factory=object,generator=wrong,progress=lambda _:None)
            self.assertEqual(result['patients'][0]['status'],'FAILED_RUNTIME')
            self.assertFalse(list(Path(directory).glob('*.docx')))

    def test_invalid_range_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                run_batch('2026-02-11',1,4,directory,dataset=FakeDataset(),preflight_only=True)


if __name__=='__main__':unittest.main()
