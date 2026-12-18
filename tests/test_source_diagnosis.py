"""Forensic diagnostics must capture causes without changing production validation."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from diagnose_report_sources import TraceModel, analyse_attempts, persist, safe_endpoint, source_audit
from check_report_model import diagnose_source_corpus
from PineBioML.report.clinical_report import ModelOutputError


def source():
    return dict(source_id='paper:p1', source='Mirikizumab.pdf', tier=4, page=1,
                bibliography='Geert D’Haens. LUCENT-1 and LUCENT-2. N Engl J Med 2023. Reference from 2022.',
                text='A sufficiently long original quotation for the source provenance diagnostic.')


def evidence(citation, year=2023):
    return dict(answer='This is a source-provenance software check only.', rationale='Diagnostic only.', flags=[], evidence=[
        dict(quote_id='S1Q1', statement='Source provenance test.', citation=citation, year=year)])


class DiagnosticTests(unittest.TestCase):
    def test_per_entry_trace_distinguishes_trial_and_year_conflict(self):
        dossier = dict(category='Q1.1', passages=[source()], attempts=[
            dict(content=json.dumps(evidence("D'Haens, LUCENT-1/2, 2023"))),
            dict(content=json.dumps(evidence("D'Haens, LUCENT-1 and LUCENT-2, 2022")))])
        results = analyse_attempts(dossier)
        self.assertIn('trial/detail', results[0]['evidence'][0]['error'])
        self.assertIn('conflicts', results[1]['evidence'][0]['error'])
        self.assertEqual(results[0]['evidence'][0]['source'], 'Mirikizumab.pdf')
        self.assertEqual(results[1]['evidence'][0]['year'], 2023)
        self.assertEqual(results[1]['evidence'][0]['citation'], "D'Haens, LUCENT-1 and LUCENT-2, 2022")

    def test_trace_survives_failure_and_offline_replay_is_identical(self):
        class FakeModel:
            calls = 0
            def bind(self, **kwargs): return self
            def invoke(self, messages):
                self.calls += 1
                citation = "D'Haens, LUCENT-1/2, 2023" if self.calls == 1 else "D'Haens, LUCENT-1 and LUCENT-2, 2022"
                return SimpleNamespace(content=json.dumps(evidence(citation)), response_metadata={'finish_reason': 'stop', 'Authorization': 'must-not-be-saved'})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trace.json'
            dossier = dict(category='Q1.1', passages=[source()], attempts=[])
            model = FakeModel()
            with self.assertRaises(ModelOutputError):
                diagnose_source_corpus(TraceModel(model, dossier, path), retriever=lambda _: [source()])
            captured = json.loads(path.read_text())
            self.assertEqual(model.calls, 2)
            self.assertEqual(len(captured['attempts']), 2)
            self.assertIn('request_schema', captured)
            self.assertEqual(analyse_attempts(captured), captured['analysis'])
            self.assertNotIn('must-not-be-saved', path.read_text())
            self.assertNotIn('patient_summary', path.read_text())

    def test_patient_payload_is_refused_before_any_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trace.json'
            model = TraceModel(object(), dict(category='Q1.1', passages=[], attempts=[]), path)
            with self.assertRaisesRegex(ValueError, 'Patient-bearing'):
                model.invoke([('human', json.dumps(dict(patient_summary={'name': 'PRIVATE'})))])
            self.assertFalse(path.exists())

    def test_endpoint_credentials_and_query_are_removed(self):
        self.assertEqual(safe_endpoint('https://user:password@example.com:443/v1?token=private#secret'), 'https://example.com:443/v1')

    def test_transport_exception_message_is_not_saved(self):
        class FakeModel:
            def invoke(self, messages): raise RuntimeError('PRIVATE_CONNECTION_SECRET')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trace.json'
            dossier = dict(category='Q1.1', passages=[], attempts=[])
            with self.assertRaises(RuntimeError):
                TraceModel(FakeModel(), dossier, path).invoke([('human', '{}')])
            captured = json.loads(path.read_text())
            self.assertEqual(captured['analysis'][0]['status'], 'TRANSPORT_ERROR')
            self.assertNotIn('PRIVATE_CONNECTION_SECRET', path.read_text())

    def test_invalid_json_is_reported_without_losing_raw_response(self):
        dossier = dict(category='Q1.1', passages=[source()], attempts=[dict(content='not JSON')])
        results = analyse_attempts(dossier)
        self.assertEqual(results[0]['status'], 'INVALID_JSON')
        self.assertEqual(dossier['attempts'][0]['content'], 'not JSON')

    def test_audit_flags_unverified_metadata_and_multiple_years(self):
        result = source_audit([source()])[0]
        self.assertEqual(result['candidate_years'], [2022, 2023])
        self.assertEqual(len(result['findings']), 3)

    def test_pending_attempt_is_not_mislabelled_as_transport_failure(self):
        result = analyse_attempts(dict(category='Q1.1', passages=[], attempts=[dict(messages=[])]))
        self.assertEqual(result[0]['status'], 'PENDING')

    def test_watermark_and_page_range_candidates_are_identified(self):
        passage = source()
        passage['bibliography'] = "Journal of Crohn's and Colitis, 2024, 18, 1976–1986."
        passage['text'] = 'Downloaded from journal.example on January 8, 2026.'
        result = source_audit([passage])[0]
        self.assertEqual(result['download_stamp_years'], [2026])
        self.assertEqual(result['four_digit_ranges'], [(1976, 1986)])
        self.assertIn(1976, result['candidate_years'])
        self.assertIn(2026, result['candidate_years'])


if __name__ == '__main__': unittest.main()


class CapturedCandidateReplayTests(unittest.TestCase):
    def test_replay_uses_original_wire_candidate_not_reranked_quote(self):
        from diagnose_report_sources import catalogue_for_attempt
        original = source()
        exact_quote = 'This is the exact quote sent to the model, chosen from a later part of the page.'
        original['text'] = 'Earlier unrelated text. '*120 + exact_quote
        wire = dict(retrieved_passages=[dict(source_id=original['source_id'], quote_candidates=[dict(quote_id='S1Q1',text=exact_quote)])])
        dossier = dict(category='Q1.1',passages=[original])
        catalogue, origin = catalogue_for_attempt(dossier,dict(messages=[('human',json.dumps(wire))]))
        self.assertEqual(origin, 'captured_request')
        self.assertEqual(catalogue['S1Q1']['quote'], exact_quote)

    def test_replay_rejects_fabricated_captured_quote(self):
        from diagnose_report_sources import catalogue_for_attempt
        original=source()
        wire=dict(retrieved_passages=[dict(source_id=original['source_id'],quote_candidates=[dict(quote_id='S1Q1',text='This fabricated quote never occurred in the saved PDF page.')])])
        with self.assertRaisesRegex(ValueError,'not in the saved source'):
            catalogue_for_attempt(dict(category='Q1.1',passages=[original]),dict(messages=[('human',json.dumps(wire))]))
