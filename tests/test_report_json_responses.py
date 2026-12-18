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
        fmt = report_response_format([{'source_id': 'source:p2', 'text': 'A sufficient verbatim supporting quotation.'}], 'No.')
        self.assertEqual(fmt['type'], 'json_schema')
        self.assertTrue(fmt['json_schema']['strict'])
        schema = fmt['json_schema']['schema']
        self.assertEqual(schema['required'], ['answer', 'rationale', 'evidence', 'flags'])
        self.assertFalse(schema['additionalProperties'])
        self.assertEqual(schema['properties']['answer']['enum'], ['No.'])
        evidence = schema['properties']['evidence']
        self.assertEqual((evidence['minItems'], evidence['maxItems']), (1, 1))
        self.assertEqual(evidence['items']['required'], ['quote_id', 'statement', 'citation', 'year'])
        self.assertFalse(evidence['items']['additionalProperties'])
        self.assertEqual(evidence['items']['properties']['quote_id']['enum'], ['S1Q1'])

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
        self.assertIn('quote_id, statement, citation, year', model.retry_prompt)
        self.assertIn('required schema', model.retry_prompt)

    def test_expected_schema_does_not_accept_incomplete_evidence(self):
        class FakeModel:
            def invoke(self, messages):
                return SimpleNamespace(content=json.dumps(dict(VALID, evidence=[dict(source_id='known', statement='unsupported')])) )
        with self.assertRaisesRegex(ModelOutputError, 'required: source_id, quote, statement, citation, year'):
            request_model_output(FakeModel(), 'JSON only', {}, [], 'Q1.1')


class QuoteSelectionTests(unittest.TestCase):
    @staticmethod
    def passage():
        return dict(source_id='known:p1', source='Tier 1_Test_2026.pdf', tier=1, page=1,
                    bibliography='Test Society 2026',
                    text='A verbatim guideline statement with punctuation, CRP <0.5 mg/dL and a unicode µ symbol.')

    def test_selected_id_restores_exact_source_and_quote(self):
        from PineBioML.report.clinical_report import quote_catalogue, resolve_evidence_selections
        passage = self.passage()
        catalogue = quote_catalogue([passage], 'Q1.2')
        raw = dict(VALID, evidence=[dict(quote_id='S1Q1', statement='Supported statement.', citation='Test Society, 2026', year=2026)])
        result = resolve_evidence_selections(raw, catalogue)
        self.assertEqual(result['evidence'][0]['quote'], passage['text'])
        self.assertEqual(result['evidence'][0]['source_id'], 'known:p1')

    def test_unknown_id_is_rejected_without_quote_fabrication(self):
        from PineBioML.report.clinical_report import resolve_evidence_selections
        with self.assertRaisesRegex(ValueError, 'not in the supplied quote catalogue'):
            resolve_evidence_selections(dict(VALID, evidence=[dict(quote_id='invented', statement='x', citation='x', year=2026)]), {})

    def test_catalogue_spans_are_all_real_source_substrings(self):
        from PineBioML.report.clinical_report import quote_catalogue
        passage = self.passage()
        passage['text'] = '\n'.join(f'Word{i} remission' for i in range(900))
        catalogue = quote_catalogue([passage], 'Q1.2')
        self.assertLessEqual(len(catalogue), 6)
        for choice in catalogue.values():
            self.assertIn(choice['quote'], ' '.join(passage['text'].split()))

    def test_model_selects_instead_of_retyping_evidence(self):
        class FakeModel:
            def bind(self, **kwargs):
                self.schema = kwargs['response_format']
                return self
            def invoke(self, messages):
                self.payload = json.loads(messages[-1][1])
                return SimpleNamespace(content=json.dumps(dict(VALID, evidence=[dict(quote_id='S1Q1', statement='A supported recommendation.', citation='Test Society, 2026', year=2026)])))
        model = FakeModel()
        output = request_model_output(model, 'Original instructions.', {}, [self.passage()], 'Q1.2')
        self.assertNotIn('quote_id', output['evidence'][0])
        self.assertEqual(output['evidence'][0]['quote'], self.passage()['text'])
        self.assertNotIn('text', model.payload['retrieved_passages'][0])
        self.assertEqual(model.payload['retrieved_passages'][0]['quote_candidates'][0]['quote_id'], 'S1Q1')
        props = model.schema['json_schema']['schema']['properties']['evidence']['items']['properties']
        self.assertEqual(props['statement']['minLength'], 1)
        self.assertEqual(props['citation']['minLength'], 1)
        self.assertEqual(props['year']['enum'], [2026])

    def test_repeated_source_selection_cannot_omit_another_source(self):
        class FakeModel:
            def invoke(self, messages):
                entry = dict(quote_id='S1Q1', statement='A supported recommendation.', citation='Test Society, 2026', year=2026)
                return SimpleNamespace(content=json.dumps(dict(VALID, evidence=[entry, entry])))
        first = self.passage()
        second = dict(first, source_id='other:p1')
        with self.assertRaisesRegex(ModelOutputError, 'Every retrieved source'):
            request_model_output(FakeModel(), 'Original instructions.', {}, [first, second], 'Q1.2')

    def test_empty_statement_still_rejected_with_valid_quote_id(self):
        class FakeModel:
            def invoke(self, messages):
                entry = dict(quote_id='S1Q1', statement='', citation='Test Society, 2026', year=2026)
                return SimpleNamespace(content=json.dumps(dict(VALID, evidence=[entry])))
        with self.assertRaisesRegex(ModelOutputError, 'nonempty strings'):
            request_model_output(FakeModel(), 'Original instructions.', {}, [self.passage()], 'Q1.2')


class LangChainTransportTest(unittest.TestCase):
    def test_schema_and_catalogue_survive_actual_client_serialization(self):
        try:
            import httpx
            from langchain_openai import ChatOpenAI
        except ImportError:
            self.skipTest('Optional LangChain transport dependencies are not installed')
        captured = []
        def handler(request):
            payload = json.loads(request.content)
            captured.append(payload)
            content = dict(VALID, evidence=[dict(quote_id='S1Q1', statement='A supported recommendation.', citation='Test Society, 2026', year=2026)])
            return httpx.Response(200, json={
                'id': 'mock-response', 'object': 'chat.completion', 'created': 0,
                'model': 'local-test-model',
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': json.dumps(content)}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}})
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            model = ChatOpenAI(model='local-test-model', api_key='test-placeholder',
                               base_url='http://mock.invalid/v1', http_client=client, max_retries=0)
            result = request_model_output(model, 'JSON only.', {}, [QuoteSelectionTests.passage()], 'Q1.2')
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]['response_format']['type'], 'json_schema')
        props = captured[0]['response_format']['json_schema']['schema']['properties']['evidence']['items']['properties']
        self.assertEqual(props['quote_id']['enum'], ['S1Q1'])
        self.assertEqual(result['evidence'][0]['quote'], QuoteSelectionTests.passage()['text'])


class SourceYearCorrelationTests(unittest.TestCase):
    def test_multiple_sources_have_separate_quote_and_year_branches(self):
        from PineBioML.report.clinical_report import report_response_format
        one = dict(source_id='one', text='First sufficient supporting quotation.', bibliography='Society One 2020')
        two = dict(source_id='two', text='Second sufficient supporting quotation.', bibliography='Society Two 2026')
        items = report_response_format([one, two])['json_schema']['schema']['properties']['evidence']['items']
        branches = items['anyOf']
        self.assertEqual(branches[0]['properties']['quote_id']['enum'], ['S1Q1'])
        self.assertEqual(branches[0]['properties']['year']['enum'], [2020])
        self.assertEqual(branches[1]['properties']['quote_id']['enum'], ['S2Q1'])
        self.assertEqual(branches[1]['properties']['year']['enum'], [2026])

    def test_year_from_other_source_rejected_and_retry_can_correct(self):
        one = dict(source_id='one', text='First sufficient supporting quotation.', bibliography='Society One 2020', source='one.pdf')
        two = dict(source_id='two', text='Second sufficient supporting quotation.', bibliography='Society Two 2026', source='two.pdf')
        class FakeModel:
            calls = 0
            def invoke(self, messages):
                self.calls += 1
                self.last_input = json.loads(messages[-1][1])
                first_year = 2026 if self.calls == 1 else 2020
                first_cite = 'Society One, ' + str(first_year)
                evidence = [dict(quote_id='S1Q1', statement='Supported statement.', citation=first_cite, year=first_year),
                            dict(quote_id='S2Q1', statement='Supported statement.', citation='Society Two, 2026', year=2026)]
                return SimpleNamespace(content=json.dumps(dict(VALID, evidence=evidence)))
        model = FakeModel(); logs = []
        output = request_model_output(model, 'JSON only.', {}, [one, two], 'Q1.1', logs.append)
        self.assertEqual(model.calls, 2)
        self.assertEqual(output['evidence'][0]['year'], 2020)
        self.assertTrue(any('source 1; allowed source years: 2020' in line for line in logs))
        self.assertEqual(model.last_input['retrieved_passages'][0]['source_year_candidates'], [2020])

    def test_year_boolean_and_partial_year_rejected(self):
        from PineBioML.report.clinical_report import validate_model_output
        source = dict(source_id='known', text='A sufficiently long supporting quotation.', bibliography='Society 2026', source='test.pdf')
        for year in [True, 20, 202, 2025]:
            with self.subTest(year=year):
                evidence = dict(source_id='known', quote=source['text'], statement='Supported statement.', citation=f'Society, {year}', year=year)
                with self.assertRaisesRegex(ValueError, 'Unverified citation year'):
                    validate_model_output(dict(VALID, evidence=[evidence]), [source])


class ModelDiagnosticTests(unittest.TestCase):
    def test_diagnostic_uses_synthetic_sources_and_checks_both_years(self):
        from check_report_model import diagnose_report_model
        class FakeModel:
            def invoke(self, messages):
                self.payload = json.loads(messages[-1][1])
                result = dict(answer=self.payload['computed_answer'], rationale='Software test.', flags=[], evidence=[
                    dict(quote_id='S1Q1', statement='Synthetic test data.', citation='Synthetic Society A, 2020', year=2020),
                    dict(quote_id='S2Q1', statement='Synthetic test data.', citation='Synthetic Society B, 2026', year=2026)])
                return SimpleNamespace(content=json.dumps(result))
        model = FakeModel()
        result = diagnose_report_model(model)
        self.assertEqual([e['year'] for e in result['evidence']], [2020, 2026])
        self.assertNotIn('patient_summary', model.payload)

    def test_two_source_schema_is_forwarded_by_real_client(self):
        try:
            import httpx
            from langchain_openai import ChatOpenAI
        except ImportError:
            self.skipTest('Optional LangChain transport dependencies are not installed')
        from check_report_model import diagnose_report_model
        captured = []
        def handler(request):
            payload = json.loads(request.content); captured.append(payload)
            inputs = json.loads(payload['messages'][-1]['content'])
            result = dict(answer=inputs['computed_answer'], rationale='Synthetic software check.', flags=[], evidence=[
                dict(quote_id='S1Q1', statement='Synthetic test data.', citation='Synthetic Society A, 2020', year=2020),
                dict(quote_id='S2Q1', statement='Synthetic test data.', citation='Synthetic Society B, 2026', year=2026)])
            return httpx.Response(200, json={'id': 'mock', 'object': 'chat.completion', 'created': 0,
                'model': 'mock-model', 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': json.dumps(result)}, 'finish_reason': 'stop'}]})
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            model = ChatOpenAI(model='mock-model', api_key='test-placeholder', base_url='http://mock.invalid/v1', http_client=client, max_retries=0)
            diagnose_report_model(model)
        schema = captured[0]['response_format']['json_schema']['schema']
        branches = schema['properties']['evidence']['items']['anyOf']
        self.assertEqual(branches[0]['properties']['year']['enum'], [2020])
        self.assertEqual(branches[1]['properties']['year']['enum'], [2026])
