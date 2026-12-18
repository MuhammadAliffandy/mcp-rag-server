import json
from types import SimpleNamespace
import unittest

from PineBioML.report.clinical_report import parse_model_json, request_model_output, ModelOutputError


VALID = dict(answer='No.', rationale='A supported explanation.', evidence=[], flags=[])


class ResponseTests(unittest.TestCase):
    def test_plain_json(self):
        self.assertEqual(parse_model_json(json.dumps(VALID)), VALID)

    def test_exact_markdown_fence(self):
        self.assertEqual(parse_model_json('```json\n' + json.dumps(VALID) + '\n```'), VALID)

    def test_text_blocks(self):
        self.assertEqual(parse_model_json([dict(type='text', text=json.dumps(VALID))]), VALID)

    def test_no_brace_salvage_from_explanatory_prose(self):
        with self.assertRaises(ValueError):
            parse_model_json('Here is your answer: ' + json.dumps(VALID))

    def test_invalid_json_variants_rejected(self):
        for content in ['', ' ', None, '{"answer":', '<think>reasoning</think>{}', [{'type': 'image'}]]:
            with self.subTest(content_type=type(content).__name__):
                with self.assertRaises(ValueError):
                    parse_model_json(content)

    def test_one_retry_can_recover(self):
        class FakeModel:
            calls = 0
            def invoke(self, messages):
                self.calls += 1
                return SimpleNamespace(content='' if self.calls == 1 else json.dumps(VALID))
        model = FakeModel()
        messages = []
        output = request_model_output(model, 'JSON only', {}, [], 'Q1.1', messages.append)
        self.assertEqual(output, VALID)
        self.assertEqual(model.calls, 2)
        self.assertTrue(any('rejected' in message for message in messages))

    def test_exhausted_retry_reports_category_without_raw_text(self):
        secret_text = 'SENSITIVE_RAW_MODEL_RESPONSE'
        class FakeModel:
            def invoke(self, messages):
                return SimpleNamespace(content=secret_text)
        logs = []
        with self.assertRaises(ModelOutputError) as caught:
            request_model_output(FakeModel(), 'JSON only', {}, [], 'Q2.2', logs.append)
        self.assertIn('Q2.2', str(caught.exception))
        self.assertNotIn(secret_text, str(caught.exception) + ''.join(logs))

    def test_token_truncation_is_not_accepted(self):
        class FakeModel:
            def invoke(self, messages):
                return SimpleNamespace(content=json.dumps(VALID), response_metadata={'finish_reason': 'length'})
        with self.assertRaisesRegex(ModelOutputError, 'token limit'):
            request_model_output(FakeModel(), 'JSON only', {}, [], 'Q1.1')

    def test_json_mode_does_not_bypass_evidence_validation(self):
        class FakeModel:
            def invoke(self, messages):
                invalid = dict(VALID, evidence=[dict(source_id='fabricated', quote='invented supporting statement', statement='x', citation='x', year=2026)])
                return SimpleNamespace(content=json.dumps(invalid))
        with self.assertRaisesRegex(ModelOutputError, 'not in the retrieved passage'):
            request_model_output(FakeModel(), 'JSON only', {}, [], 'Q1.1')
