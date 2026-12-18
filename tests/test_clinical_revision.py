import copy
import json
import unittest
from PineBioML.clinical import ClinicalDataset, ClinicalDataError, compute_results
from PineBioML.report.clinical_report import QUESTIONS, fixed_answer, generate_report, validate_model_output

class RevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.data=ClinicalDataset()
    def test_client_three_summaries(self):
        expected=[(1,'2024-04-25',49,7.4,0,'remission','yes','yes','yes','yes',3,0,'no adjustment'),(1,'2025-07-24',50,8.7,None,'not assessed','not assessed','not assessed','yes','no',3,0,'no adjustment'),(4,'2025-09-18',30,19.7,8,'moderate','no','yes','no','not assessed',9,10,'adjust')]
        for pid,dt,age,dur,total,severity,clinical,bio,endo,hist,past,events,adjust in expected:
            with self.subTest(patient=pid,date=dt):
                s=self.data.summary(pid,dt)
                self.assertEqual((s['age'],s['disease_duration_years'],s['total_mayo'],s['severity']),(age,dur,total,severity))
                self.assertEqual(list(s['remission'].values()),[clinical,bio,endo,hist])
                self.assertEqual((len(s['past_medications']),len(s['events']),s['adjustment']['result']),(past,events,adjust))
    def test_additional_client_cases(self):
        s=self.data.summary(41,'2024-11-04');self.assertTrue(s['discordance']);self.assertEqual(s['adjustment']['result'],'the model judges')
        s=self.data.summary(36,'2024-07-19');self.assertEqual((s['adjustment']['result'],s['adjustment']['stage']),('adjust','endoscopic'))
        s=self.data.summary(22,'2024-03-28');self.assertEqual(s['remission']['biochemical'],'yes (FC only)')
        s=self.data.summary(4,'2025-09-18');self.assertTrue(s['poor_prognostic_factors']['Steroid use'])
    def test_window_and_no_biopsy(self):
        s=self.data.summary(1,'2025-07-24')
        self.assertEqual((s['partial_mayo']['gap_days'],s['labs']['fc']['gap_days']),(-455,-164))
        self.assertFalse(s['partial_mayo']['usable']);self.assertTrue(s['adjustment']['unmet_adjunctive_target'])
        self.assertIsNone(self.data.summary(4,'2025-09-18')['nancy']['value'])
    def test_age_limit(self):
        for cat in ['Q6.1','Q6.2','Q6.3']:
            self.assertIsNone(fixed_answer(self.data.summary(1,'2024-04-25'),cat,{}))
            self.assertTrue(fixed_answer(self.data.summary(1,'2025-07-24'),cat,{}).startswith('Not applicable:'))
    def test_before_first_colonoscopy(self):
        with self.assertRaises(ClinicalDataError):self.data.summary(1,'1900-01-01')
    def test_no_identifiers_or_future_medication(self):
        import pandas as pd
        from PineBioML.clinical import DATASET
        raw=pd.read_excel(DATASET,'UC_baseline',header=1)
        text=json.dumps(self.data.summary(4,'2025-09-18'),ensure_ascii=False)
        for name in raw['name'].dropna():self.assertNotIn(str(name),text)
        for hospital_id in raw['id'].dropna():self.assertNotIn(str(hospital_id),text)
        self.assertEqual(self.data.patient_count,62)
    def test_all_colonoscopies_validate(self):
        for _,r in self.data.tables['UC_cpy'].iterrows():
            s=self.data.summary(r.id,r.date_cpy)
            self.assertEqual(s['index_date'],r.date_cpy.strftime('%Y/%m/%d'))
    def test_interim_and_window_boundary(self):
        s=self.data.summary(1,'2024-04-25');s['mes']['value']=1;compute_results(s)
        self.assertEqual(s['remission']['endoscopic'],'interim')
        s['partial_mayo']['value']=5;s['partial_mayo']['subscores']['rectal bleeding']=2
        s['current_medications'][0]['elapsed_weeks']=8;compute_results(s)
        self.assertEqual(s['adjustment']['result'],'adjust')
        s['current_medications'][0]['elapsed_weeks']=2;compute_results(s)
        self.assertEqual(s['adjustment']['reassess_weeks'],[2,6])
    def test_missing_guidelines_fixed_report(self):
        report=generate_report(1,'2025-07-24',llm=object(),dataset=self.data,retriever=lambda _:[])
        self.assertEqual(len(report['blocks']),18)
        self.assertEqual(list(report['blocks']),list(QUESTIONS))
        self.assertEqual(report['blocks']['Q2.3']['evidence'],[])
        self.assertTrue(report['blocks']['Q6.1']['answer'].startswith('Not applicable:'))
    def test_structured_model_and_docx_contract(self):
        from types import SimpleNamespace
        from io import BytesIO
        from docx import Document
        from PineBioML.report.clinical_report import export_docx
        passage=dict(source_id='fixture:p1',tier=1,source='Tier 1_Test_2026.pdf',page=1,bibliography='Test Society 2026',text='This is a synthetic supporting guideline statement for a contract test.')
        class FakeModel:
            def invoke(self,messages):
                payload=json.loads(messages[-1][1])
                return SimpleNamespace(content=json.dumps(dict(answer=payload['computed_answer'] or 'Guideline-dependent answer.',rationale='A supported explanation.',flags=[],evidence=[dict(source_id=passage['source_id'],quote=passage['text'],statement='Synthetic statement.',citation='Test Society, 2026',year=2026)])))
        report=generate_report(1,'2024-04-25',llm=FakeModel(),dataset=self.data,retriever=lambda _:[passage],require_reviewed=False)
        self.assertEqual(report['blocks']['Q2.2']['answer'],'No.')
        buffer=BytesIO();export_docx(report,buffer);buffer.seek(0)
        paragraphs=[p.text for p in Document(buffer).paragraphs]
        for slot in ['Answer:', 'Patient data used:', 'Rationale:', 'Evidence:', 'Flags:']:
            self.assertEqual(sum(p.startswith(slot) for p in paragraphs),18)
        self.assertIn('[Tier 1]',paragraphs)

    def test_fabricated_evidence_rejected(self):
        with self.assertRaises(ValueError):validate_model_output(dict(answer='x',rationale='x',flags=[],evidence=[dict(source_id='fake',quote='invented',statement='x',citation='x',year=2026)]),[])

if __name__=='__main__':unittest.main()
