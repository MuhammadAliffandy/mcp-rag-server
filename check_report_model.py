"""Check the configured model's citation schema with synthetic sources, no patient data."""
from PineBioML.report.clinical_report import request_model_output, ModelOutputError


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


def main():
    from PineBioML.model.llm_factory import get_llm
    print('Checking configured model with synthetic sources; no patient records are loaded.', flush=True)
    try:
        diagnose_report_model(get_llm(temperature=0, max_tokens=900),
                              progress=lambda message: print(message, flush=True))
    except ModelOutputError as error:
        raise SystemExit(str(error))
    print('PASS: model returned valid source-specific citations. This does not validate clinical recommendations.')


if __name__ == '__main__':
    main()
