"""Generate live ColonoSense reports with the DGX clinical acceptance policy."""
import os

from PineBioML.report import clinical_report as clinical
from repair_clinical_acceptance import (
    GUIDANCE,
    REPORT_POLICY,
    data_lines,
    regenerate,
    select_passages,
    with_current_q44_sources,
)


def build_aligned_question(model, question, summary, blocks, passages, fixed, progress):
    if question not in GUIDANCE:
        return None
    if fixed is not None:
        if question != 'Q2.3':
            return None
        return dict(heading=f'{question} {clinical.QUESTIONS[question]["question"]}', answer=fixed,
                    patient_data_used=data_lines(summary, blocks, question, fixed), rationale='', evidence=[],
                    flags=[], sources={})
    if not passages:
        return None
    return regenerate(model, question, summary, blocks, passages, summary['patient_id'], progress)


def generate_aligned_report(patient_id, entered_date, *, llm=None, dataset=None, progress=None):
    """Use one question policy for web and MCP without reading any repair batch."""
    if llm is None:
        from PineBioML.model.llm_factory import get_llm

        llm = get_llm(temperature=0, max_tokens=2500, timeout_seconds=300, max_retries=0)
        if os.getenv('LLM_PROVIDER', 'openai').strip().lower() == 'ollama':
            from PineBioML.model.ollama_report import native_report_model

            llm = native_report_model(llm)

    reviewed = with_current_q44_sources(select_passages(GUIDANCE))

    def retriever(question):
        return reviewed[question] if question in reviewed else clinical.retrieve(question)

    report = clinical.generate_report(patient_id, entered_date, llm=llm, dataset=dataset, retriever=retriever,
                                      question_builder=build_aligned_question, progress=progress)
    report['report_policy'] = REPORT_POLICY
    report['clinical_review'] = 'PENDING'
    return report
