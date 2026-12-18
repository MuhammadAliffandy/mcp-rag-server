"""Check citation generation with synthetic or real PDF sources, without patient data."""
import argparse
from PineBioML.report.clinical_report import request_model_output, ModelOutputError, retrieve


def diagnose_report_model(llm, progress=None):
    passages = [
        dict(source_id='synthetic-a:p1', source='synthetic-a.pdf', tier=1, page=1,
             bibliography='Synthetic Society A, 2020',
             text='This is synthetic source A for a software compatibility check, not medical guidance.'),
        dict(source_id='synthetic-b:p1', source='synthetic-b.pdf', tier=1, page=1,
             bibliography='Synthetic Society B, 2026',
             text='This is synthetic source B for a software compatibility check, not medical guidance.'),
    ]
    answer = 'This is a software compatibility check only.'
    result = request_model_output(
        llm,
        'Return the four JSON fields. Copy computed_answer. Use one quote from each source. '
        'Both statements must say the source is synthetic software test data, not medical guidance. '
        'Use citation Synthetic Society A, 2020 for source A and Synthetic Society B, 2026 for source B. '
        'Keep rationale short and flags empty. Do not exchange the two source years.',
        dict(computed_answer=answer), passages, 'MODEL-CHECK', progress=progress)
    by_source = {e['source_id']: e for e in result['evidence']}
    if (result['answer'] != answer or by_source['synthetic-a:p1']['year'] != 2020
            or by_source['synthetic-b:p1']['year'] != 2026):
        raise ModelOutputError('Model compatibility check returned inconsistent values')
    return result


def diagnose_source_corpus(llm, progress=None, retriever=retrieve):
    emit = progress or (lambda message: None)
    emit('Retrieving Q1.1 source PDFs; no patient workbook is loaded')
    passages = retriever('Q1.1')
    if not passages:
        raise ModelOutputError('No guideline passages found for the real-source diagnostic')
    emit(f'{len(passages)} source PDF passages selected')
    return request_model_output(
        llm,
        'This is a citation-provenance software test, not a clinical assessment. '
        'Copy computed_answer. Select one quote_id per source and briefly describe what its quote says. '
        'Use its society for tier 1/2 or its first author for tier 3/4; include trial name for tier 4. '
        'Separate author and trial by commas. A joint guideline may name its actual joint organisations. '
        'Return the source publication year in year; Python adds it to citation if omitted. '
        'Do not combine different sources and do not give patient-specific recommendations. '
        'Keep rationale short and flags empty.',
        dict(computed_answer='This is a source-provenance software check only.'),
        passages, 'SOURCE-CHECK', progress=emit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-sources', action='store_true',
                        help='Test the actual Q1.1 guideline PDFs, without loading patient records')
    args = parser.parse_args()
    from PineBioML.model.llm_factory import get_llm
    print('Checking configured model; no patient records are loaded.', flush=True)
    try:
        if args.real_sources:
            diagnose_source_corpus(get_llm(temperature=0, max_tokens=2500),
                                   progress=lambda message: print(message, flush=True))
        else:
            diagnose_report_model(get_llm(temperature=0, max_tokens=900),
                                  progress=lambda message: print(message, flush=True))
    except ModelOutputError as error:
        raise SystemExit(str(error))
    print('PASS: model returned valid source-specific citations. This does not validate clinical recommendations.')


if __name__ == '__main__':
    main()
