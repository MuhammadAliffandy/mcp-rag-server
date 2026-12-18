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


class SchemaTests(unittest.TestCase):
    def test_schema_requires_nested_evidence_fields_and_disallows_extras(self):
        from PineBioML.report.clinical_report import report_response_format
        fmt = report_response_format([{'source_id': 'source:p2'}], 'No.')
        self.assertEqual(fmt['type'], 'json_schema')
        self.assertTrue(fmt['json_schema']['strict'])
        schema = fmt['json_schema']['schema']
        self.assertEqual(schema['required'], ['answer', 'rationale', 'evidence', 'flags'])
        self.assertFalse(schema['additionalProperties'])
        self.assertEqual(schema['properties']['answer']['enum'], ['No.'])
        evidence = schema['properties']['evidence']
        self.assertEqual((evidence['minItems'], evidence['maxItems']), (1, 1))
        self.assertEqual(evidence['items']['required'], ['source_id', 'quote', 'statement', 'citation', 'year'])
        self.assertFalse(evidence['items']['additionalProperties'])
        self.assertEqual(evidence['items']['properties']['source_id']['enum'], ['source:p2'])

    def test_schema_bound_to_model_and_present_in_prompt(self):
        class FakeModel:
            bindings = None
            def bind(self, **kwargs):
                self.bindings = kwargs
                return self
            def invoke(self, messages):
                self.messages = messages
                return SimpleNamespace(content=json.dumps(VALID))
        model = FakeModel()
        self.assertEqual(request_model_output(model, 'JSON only', {}, [], 'Q1.1'), VALID)
        self.assertEqual(model.bindings['response_format']['type'], 'json_schema')
        self.assertIn('additionalProperties', model.messages[0][1])

    def test_retry_has_explicit_evidence_structure(self):
        class FakeModel:
            calls = 0
            def invoke(self, messages):
                self.calls += 1
                if self.calls == 1:
                    return SimpleNamespace(content=json.dumps(dict(VALID, other_field='extra')))
                self.retry_prompt = messages[0][1]
                return SimpleNamespace(content=json.dumps(VALID))
        model = FakeModel()
        self.assertEqual(request_model_output(model, 'JSON only', {}, [], 'Q1.1'), VALID)
        self.assertIn('source_id, quote, statement, citation, year', model.retry_prompt)
        self.assertIn('"answer": ""', model.retry_prompt)

    def test_expected_schema_does_not_accept_incomplete_evidence(self):
        class FakeModel:
            def invoke(self, messages):
                return SimpleNamespace(content=json.dumps(dict(VALID, evidence=[dict(source_id='known', statement='unsupported')])) )
        with self.assertRaisesRegex(ModelOutputError, 'required: source_id, quote, statement, citation, year'):
            request_model_output(FakeModel(), 'JSON only', {}, [], 'Q1.1')
