"""Local specification checks; never presents mock-model tests as clinical validation."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import unittest

from PineBioML.clinical import DATASET, ROOT, ClinicalDataset
from PineBioML.report.clinical_report import QUESTIONS, fixed_answer, patient_data, validate_model_output
from repair_clinical_acceptance import REPORT_POLICY, data_lines

TEST_MODULES = [
    'tests.test_clinical_revision',
    'tests.test_clinical_spec_edges',
    'tests.test_revision_evaluator',
    'tests.test_report_json_responses',
    'tests.test_citation_formats',
    'tests.test_source_diagnosis',
    'tests.test_reviewed_source_references',
    'tests.test_evidence_source_slots',
    'tests.test_report_runtime',
    'tests.test_batch_reports',
    'tests.test_batch_recovery',
    'tests.test_batch_retry',
    'tests.test_source_footnotes',
    'tests.test_service_recovery',
    'tests.test_native_ollama_report',
    'tests.test_supervised_recovery',
    'tests.test_report_output_budget',
    'tests.test_private_ollama',
    'tests.test_rag_q44_repair',
]


def check_report(report, dataset=None, verify_evidence=True):
    """Compare a saved report with deterministic values, not with an LLM judge.

    A PASS establishes structural/data consistency only. Clinical entailment,
    recommendation appropriateness and publication metadata need separate review.
    """
    checks = []

    def record(name, passed):
        checks.append({'check': name, 'status': 'PASS' if passed else 'FAIL'})

    if not isinstance(report, dict) or not isinstance(report.get('header'), dict):
        record('report_header', False)
        return checks
    record('schema_version', report.get('schema_version') == '2026-12-15')
    header = report['header']
    try:
        summary = (dataset or ClinicalDataset()).summary(header['patient_id'], header['entered_date'])
    except (ValueError, KeyError, TypeError):
        record('patient_and_entered_date', False)
        return checks
    record('deterministic_header', header == {k: summary[k] for k in ['patient_id', 'entered_date', 'index_date', 'gap_days', 'age', 'sex', 'disease_duration_years', 'extent']})
    blocks = report.get('blocks')
    if not isinstance(blocks, dict):
        record('18_questions_in_order', False)
        return checks
    record('18_questions_in_order', list(blocks) == list(QUESTIONS))
    previous = {}
    pdf_cache = {}
    for category, spec in QUESTIONS.items():
        block = blocks.get(category)
        if not isinstance(block, dict):
            record(category + ':block_present', False)
            continue
        fields = ['answer', 'rationale', 'evidence', 'flags', 'patient_data_used', 'heading', 'sources']
        valid = all(k in block for k in fields)
        record(category + ':required_fields', valid)
        if not valid:
            continue
        types_valid = (isinstance(block['answer'], str) and isinstance(block['rationale'], str)
                       and isinstance(block['flags'], list) and all(isinstance(f, str) for f in block['flags'])
                       and isinstance(block['evidence'], list) and isinstance(block['sources'], dict)
                       and isinstance(block['patient_data_used'], list)
                       and all(isinstance(line, str) for line in block['patient_data_used']))
        record(category + ':field_types', types_valid)
        if not types_valid:
            continue
        record(category + ':heading', block['heading'] == f'{category} {spec["question"]}')
        expected_data = patient_data(summary, category)
        if report.get('report_policy') == REPORT_POLICY and category in {'Q2.3', 'Q4.4'}:
            dependencies = ('Q2.2', 'Q2.3') if category == 'Q4.4' else ('Q2.2',)
            expected_data = (data_lines(summary, previous, category, block['answer'])
                             if types_valid and all(key in previous for key in dependencies) else None)
        record(category + ':patient_data', block['patient_data_used'] == expected_data)
        expected = fixed_answer(summary, category, previous)
        record(category + ':answer_present', isinstance(block['answer'], str) and bool(block['answer'].strip()))
        if expected is not None:
            record(category + ':computed_decision', block['answer'] == expected)
        record(category + ':flags_type', isinstance(block['flags'], list) and all(isinstance(f, str) for f in block['flags']))
        lines = ' '.join(block['patient_data_used']) if isinstance(block['patient_data_used'], list) and all(isinstance(x, str) for x in block['patient_data_used']) else ''
        for flag in summary['flags']:
            if ' was measured ' in flag and flag.split(' was measured ')[0].lower() in lines.lower():
                record(category + ':stale_value_flag:' + flag.split(' was measured ')[0], flag in block['flags'])
        if block['answer'] and isinstance(block['answer'], str) and block['answer'].startswith(('Cannot be determined', 'Not applicable:')):
            record(category + ':inapplicable_evidence_empty', block['evidence'] == [])
        if verify_evidence:
            try:
                passages = []
                guideline_dir = (ROOT / 'internal_docs/Guidelines as RAG').resolve()
                for source_id, meta in block['sources'].items():
                    path = (guideline_dir / meta['source']).resolve()
                    if path.parent != guideline_dir:
                        raise ValueError('Invalid source path')
                    if path not in pdf_cache:
                        from pypdf import PdfReader
                        pdf_cache[path] = PdfReader(path)
                    reader = pdf_cache[path]
                    page_number = meta['page']
                    pages = meta.get('pages', [page_number])
                    if (not isinstance(pages, list) or not pages or not all(
                            type(page) is int and 1 <= page <= len(reader.pages) for page in pages)
                            or page_number not in pages):
                        raise ValueError('Invalid source page')
                    passages.append(dict(source_id=source_id, source=path.name,
                                         text='\n'.join(reader.pages[page - 1].extract_text() or '' for page in pages),
                                         bibliography='\n'.join(p.extract_text() or '' for p in reader.pages[:2])))
                # No evidence is appropriate for questions that do not apply.
                selected = [] if isinstance(block['answer'], str) and block['answer'].startswith(('Cannot be determined', 'Not applicable:')) else passages
                validate_model_output({k: block[k] for k in ['answer', 'rationale', 'evidence', 'flags']}, selected)
                record(category + ':evidence_provenance_and_contract', True)
            except (ValueError, KeyError, TypeError, OSError, IndexError):
                record(category + ':evidence_provenance_and_contract', False)
        previous[category] = block
    return checks


class RecordedResult(unittest.TestResult):
    """Persist test names and status, without tracebacks or patient values."""
    def __init__(self):
        super().__init__()
        self.records = {}

    def startTest(self, test):
        super().startTest(test)
        self.records[test.id()] = 'RUNNING'

    def addSuccess(self, test):
        super().addSuccess(test)
        if self.records[test.id()] == 'RUNNING':
            self.records[test.id()] = 'PASS'

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.records[test.id()] = 'FAIL'

    def addError(self, test, err):
        super().addError(test, err)
        self.records[test.id()] = 'ERROR'

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            self.records[test.id()] = 'FAIL'

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.records[test.id()] = 'SKIP'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, help='Optionally check a saved revised report JSON, including PDF provenance')
    parser.add_argument('--output', type=Path, default=Path('eval_results/revision_local/latest.json'))
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromNames(TEST_MODULES)
    result = RecordedResult()
    suite.run(result)
    tests = [{'test': name, 'status': status} for name, status in result.records.items()]
    report_checks = []
    if args.report:
        try:
            report_checks = check_report(json.loads(args.report.read_text()))
        except (OSError, ValueError):
            report_checks = [{'check': 'saved_report_readable_json', 'status': 'FAIL'}]
    success = result.wasSuccessful() and all(c['status'] == 'PASS' for c in report_checks)
    output = dict(
        generated_at=datetime.now(timezone.utc).isoformat(),
        specification_version='2026-12-15', dataset_sha256=hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        status='PASS' if success else 'FAIL', tests_run=result.testsRun,
        tests=tests, report_checks=report_checks,
        scope='Local deterministic rules, negative cases and report structure; model-contract tests use a fake model.',
        not_validated=['Live Ollama output', 'Clinical appropriateness of recommendations', 'Evidence entailment and retrieval recall', 'DGX deployment'],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(f'{output["status"]}: {result.testsRun} local tests; {len(report_checks)} saved-report checks. Results: {args.output}')
    for test in tests:
        if test['status'] != 'PASS':
            print(f'{test["status"]}: {test["test"]}')
    raise SystemExit(0 if success else 1)


if __name__ == '__main__':
    main()
