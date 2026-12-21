"""Q3.1 regression: PDF footnote asterisks are not model Markdown."""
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
from tests.test_evidence_source_slots import four_sources, complete_slots


class SourceFootnoteTests(unittest.TestCase):
    def test_actual_ecco_pdf_footnote_reproduces_original_rejection(self):
        from pypdf import PdfReader
        path=ROOT/'internal_docs/Guidelines as RAG/Tier 1_IM_ECCO_1_Guidelines on Inflammatory Bowel Disease and Malignancies.pdf'
        text=PdfReader(path).pages[3].extract_text()
        self.assertIn('HD-WLE****',text)
        self.assertIn('years***',text)
        statement='DCE, VCE, or HD-WLE**** should be performed, with targeted biopsies.'
        # The original checker still rejects these stars when no source proves them.
        with self.assertRaisesRegex(ValueError,'unsupported markdown'):
            reports.plain_report_text(statement,'evidence[3].statement')
        self.assertEqual(reports.plain_report_text(statement,'evidence[3].statement',text),
                         'DCE, VCE, or HD-WLE should be performed, with targeted biopsies.')

    def test_q31_fourth_source_footnotes_cleaned_with_quotes_and_citations_intact(self):
        sources=four_sources()
        sources[3]['text']+=' DCE, VCE, or HD-WLE**** should be performed. Dysplasia in past 5 years***. ***In patients who have not undergone surgery.'
        catalogue=reports.quote_catalogue(sources,'Q3.1');slots=complete_slots()
        slots['S4']['statement']='DCE, VCE, or HD-WLE**** should be performed. Dysplasia in past 5 years***. ***In patients who have not undergone surgery.'
        value=reports.resolve_evidence_selections(dict(answer='Contract test.',rationale='',evidence=slots,flags=[]),catalogue)
        original=copy.deepcopy(value)
        result=reports.validate_model_output(value,sources)
        statement=result['evidence'][3]['statement']
        self.assertNotIn('*',statement)
        self.assertIn('In patients who have not undergone surgery.',statement)
        for before,after in zip(original['evidence'],result['evidence']):
            for field in ['source_id','quote','citation','year']:self.assertEqual(before[field],after[field])
        self.assertEqual(value,original)

    def test_source_ownership_and_exact_annotation_are_required(self):
        source='DCE or HD-WLE**** should be performed. Dysplasia in past 5 years***.'
        for value in ['HD-WLE*** should be performed.','Other-WLE**** should be performed.',
                      'AHD-WLE**** should be performed.','Unclosed **recommendation.']:
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,'unsupported markdown'):
                reports.plain_report_text(value,'evidence[3].statement',source)

    def test_source_footnotes_do_not_allow_placeholders_or_internal_codes(self):
        source='HD-WLE**** should be performed.'
        for invalid in ['HD-WLE**** [X]','HD-WLE**** extent=PRIVATE', 'HD-WLE**** REQUIRED OUTPUT']:
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                reports.plain_report_text(invalid,'evidence[3].statement',source)

    def test_markers_from_a_different_source_are_not_allowed(self):
        sources=four_sources();sources[0]['text']+=' HD-WLE**** should be performed.'
        slots=complete_slots();slots['S4']['statement']='HD-WLE**** should be performed.'
        catalogue=reports.quote_catalogue(sources,'Q3.1')
        value=reports.resolve_evidence_selections(dict(answer='Contract test.',rationale='',evidence=slots,flags=[]),catalogue)
        with self.assertRaisesRegex(ValueError,'unsupported markdown in evidence\[3\].statement'):
            reports.validate_model_output(value,sources)

    def test_efa_checkpoint_continues_at_q31_with_source_annotations(self):
        class Model:
            model_name='footnote-contract-test'
            calls=[]
            def bind(self,**kwargs):return self
            def invoke(self,messages):
                payload=json.loads(messages[-1][1]);self.calls.append(payload['question']['question'])
                evidence={p['evidence_slot']:dict(quote_id=p['quote_candidates'][0]['quote_id'],statement='Software test.')
                          for p in payload['retrieved_passages']}
                if payload['question']['question']==reports.QUESTIONS['Q3.1']['question']:
                    evidence['S4']['statement']='DCE, VCE, or HD-WLE**** should be performed.'
                return SimpleNamespace(content=json.dumps(dict(answer=payload['computed_answer'] or 'Software contract test.',
                                                               rationale='',evidence=evidence,flags=[])))
        model=Model();model.calls=[];dataset=ClinicalDataset();sources=four_sources()
        sources[3]['text']+=' DCE, VCE, or HD-WLE**** should be performed.'
        paths=['PineBioML/report/clinical_report.py','PineBioML/report/source_references.py',
               'PineBioML/report/checkpoints.py','PineBioML/report/questions_20261215.json',
               'PineBioML/report/reviewed_references.json','PineBioML/clinical.py','PineBioML/model/llm_factory.py']
        code={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}
        code.update({'PineBioML/report/clinical_report.py':'8675cee932bf2aa034026fb2f11ffe8031401709352f9110487da5b8f75302b1',
                     'PineBioML/report/checkpoints.py':'aa04b3770e789ac0e019d14bb523935dabc7775217a3440c8adf17e2a12854da'})
        config={key:str(getattr(model,key,None)) for key in ['model_name','openai_api_base','temperature','max_tokens']}
        config['client_type']=type(model).__module__+'.'+type(model).__qualname__
        fingerprint=digest(dict(summary=dataset.summary(29,'2026-02-11'),
                                sources={cat:sources for cat in reports.QUESTIONS},model=config,code=code))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint.json'
            result=reports.generate_report(29,'2026-02-11',dataset=dataset,llm=model,retriever=lambda _:sources,
                                            checkpoint_path=path)
            first_six=list(reports.QUESTIONS)[:6]
            save_checkpoint(path,fingerprint,{cat:result['blocks'][cat] for cat in first_six})
            model.calls=[]
            resumed=reports.generate_report(29,'2026-02-11',dataset=dataset,llm=model,retriever=lambda _:sources,
                                             checkpoint_path=path,resume=True)
            self.assertEqual(len(resumed['blocks']),18)
            self.assertFalse(set(model.calls)&{reports.QUESTIONS[cat]['question'] for cat in first_six})
            self.assertEqual(model.calls.count(reports.QUESTIONS['Q3.1']['question']),1)
            self.assertIn('HD-WLE should',resumed['blocks']['Q3.1']['evidence'][3]['statement'])
            # A changed source snapshot is still rejected even for the released code pair.
            save_checkpoint(path,fingerprint,{cat:result['blocks'][cat] for cat in first_six})
            changed=copy.deepcopy(sources);changed[0]['text']+=' A changed input.'
            with self.assertRaisesRegex(reports.ModelOutputError,'does not match'):
                reports.generate_report(29,'2026-02-11',dataset=dataset,llm=model,retriever=lambda _:changed,
                                        checkpoint_path=path,resume=True)


if __name__=='__main__':unittest.main()
