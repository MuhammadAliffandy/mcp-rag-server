"""Repair the audited Q4.4 subset with retrieved guidelines and the DGX model."""

import hashlib
import json
from pathlib import Path
import re
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from pypdf import PdfReader

from audit_report_archive import ENTERED_DATE, PATIENT_IDS, audit_archive
from batch_clinical_reports import atomic_json, export_pair, load_retry_manifest, verify_retained_success
from PineBioML.clinical import ClinicalDataset, ROOT
from PineBioML.report.checkpoints import digest
from PineBioML.report.clinical_report import (
    ModelOutputError, ModelRequestError, QUESTIONS, export_docx, flatten_evidence_slots,
    fmt, model_source_context, parse_model_json, patient_data, plain_report_text,
    report_response_format, request_failure_kind, resolve_evidence_selections, validate_model_output,
)
from PineBioML.report.source_references import REFERENCES, reviewed_reference


QUESTION = 'Q4.4'
SOURCE_ZIP_SHA = '33a855371e410751fe366cf564a6c3ab38951097dac1e426def4ad2d7cb2c4b9'
TARGETS = frozenset({1, 3, 6, 8, 9, 10, 12, 14, 15, 18, 19, 20, 21, 22, 23, 24, 26, 27,
                     29, 32, 33, 34, 37, 38, 39, 40, 41, 42, 43, 44, 46, 48, 49, 50, 51, 52,
                     53, 54, 56, 60, 61, 62})
ARCHIVE_NAME = 'ColonoSense_2026-02-11_62_reports_RAG_revised_for_clinical_review.zip'
MISSING_DATA_FLAG = 'Vaccination history and serology results are not recorded.'
PREVIOUS_REPAIR_CODE = 'a34a2abce61f75a302bf76b0ec39a42adcce7f43743c74a706d27f27ae6cc543'
PRE_ACCEPTANCE_REPAIR_CODE = 'e75ee6d43e2eec6b719488de5cac55f9534cfe969c9029b4ea297f61399b4995'
PRE_TIMING_REPAIR_CODE = 'bc47c7cc81d98a10769e1f525917ab9ec304508c1a7243330605f7b9258dbbe4'
PRE_RATIONALE_CHOICE_REPAIR_CODE = '8ddbb4b96e3df62b9ebec876204cc03e94c2bc661362a6e6bca63af6541b87b9'
PRE_WEB_POLICY_REPAIR_CODE = 'ebd53e67c7f6141416b93b04f1d18fb30497586a3a541619d1ef6b42f90b5ee8'
PROSE_LIMITS = {'screening': 620, 'vaccination': 620, 'rationale': 320}
FIELDS = (*PROSE_LIMITS, 'evidence')
TIMING = re.compile(r'\b(?:before|during|after|baseline|annual\w*|at diagnosis|now|at the next|prior to|when|yearly|'
                    r'each (?:autumn|fall|year)|every|at (?:routine|regular|scheduled) (?:clinic )?visits?)\b', re.I)
FIELD_INSTRUCTIONS = {
    'screening': 'In one or two complete sentences, name the relevant infection screening tests and when to consider them. Use the patient context and the cited guidelines.',
    'vaccination': 'In one or two complete sentences, name individual vaccine types supported by the excerpts and when to review or give them. Keep eligibility conditional when history is unavailable.',
    'rationale': 'Write exactly one complete sentence of 45 to 160 characters explaining why the screening or vaccine timing applies to this treatment context. Avoid a list or unsupported claims.',
    'evidence': 'Select one permitted quote_id per retrieved source. Choose excerpts relevant to the answer and recorded treatment.',
}

# Retrieve the adult screening and immunisation sections, rather than ranking
# pregnancy or neonatal papers on the presence of the single word "vaccine".
# Page numbers are for the verified PDFs already used by the DGX corpus.
SOURCE_ANCHORS = {
    'Tier 1_IM_ECCO_2_': [(4, 'serological screening for hepatitis'),
                          (13, 'tb evaluation is based on')],
    'Tier 1_IM_AGA_1_': [(2, 'best practice advice 5:'),
                         (5, 'we suggest that patients receive appropriate boosters'),
                         (2, 'all adult patients 19 years')],
    'Tier 1_GM_BSG_1_': [(1, 'an interferon'),
                         (21, 'all patients should be screened for hepatitis b and c'),
                         (1, 'vaccination history should be obtained')],
}

INSTRUCTIONS = '''Write an English draft for clinical review using the provided adult IBD guideline excerpts as evidence.
Write concrete recommendations for the recorded treatment and any proposed option, with named infection tests, named vaccines and when to review or give them. Separate screening from vaccination. Use the current medication names or classes and distinguish them from the proposed option in Q2.3. Describe proposed treatment as conditional. Vaccination history and serology results are unavailable; do not assume either. Refer any conflicting schedules to the local protocol and treating clinician. Never use infant guidance for this adult report. Use one or two short, complete sentences per prose field. Keep each screening and vaccination field under 380 characters. End prose with a period. In each evidence slot select only one quote_id from that slot. Do not rewrite the excerpt. Do not copy the generic question template or produce a list that stops mid-item. Return only the requested JSON.'''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def retrieve_q44(directory=ROOT / 'internal_docs/Guidelines as RAG', *, additional_anchors=None):
    passages = []
    for prefix, anchors in SOURCE_ANCHORS.items():
        anchors = [*anchors, *(additional_anchors or {}).get(prefix, ())]
        filename, = [name for name in REFERENCES if name.startswith(prefix)]
        reader = PdfReader(Path(directory) / filename)
        pages = [reader.pages[page - 1].extract_text() or '' for page, _ in anchors]
        excerpts = []
        for (page, anchor), raw in zip(anchors, pages):
            text = ' '.join(raw.split())
            offset = text.casefold().find(anchor)
            if offset < 0:
                raise ValueError(f'Q4.4 source anchor not found in {filename}, page {page}')
            window = text[offset:offset + 900]
            stop = window.rfind('. ')
            excerpts.append(window[:stop + 1] if stop >= 200 else window)
        page_numbers = sorted({page for page, _ in anchors})
        passage = dict(source=filename, source_id=f'{Path(filename).stem}:p{page_numbers[0]}', tier=1,
                       page=page_numbers[0], pages=page_numbers, text='\n'.join(excerpts),
                       bibliography='\n'.join(p.extract_text() or '' for p in reader.pages[:2]))
        if reviewed_reference(passage) is None:
            raise ValueError(f'Unreviewed Q4.4 source: {filename}')
        passages.append(passage)
    return passages


def evidence_catalogue(passages):
    catalogue = {}
    terms = re.compile(r'\b(?:screen\w*|vaccin\w*|serolog\w*|tuberculos\w*|tb|immunis\w*|immuniz\w*)\b', re.I)
    for source_index, passage in enumerate(passages, 1):
        ref = reviewed_reference(passage)
        groups = []
        for excerpt in passage['text'].splitlines():
            sentences = re.findall(r'[^.!?]+[.!?](?=\s|$)', excerpt)
            groups.append([s.strip() for s in sentences if 45 <= len(s.strip()) <= 460 and terms.search(s)])
        # Give each guideline section a chance to contribute before filling the six slots.
        candidates = list(dict.fromkeys(group[i] for i in range(max(map(len, groups), default=0))
                                         for group in groups if i < len(group)))[:6]
        if not candidates:
            raise ValueError(f'No complete evidence sentence for source {source_index}')
        for index, sentence in enumerate(candidates, 1):
            catalogue[f'S{source_index}Q{index}'] = dict(source_id=passage['source_id'], quote=sentence,
                                                        citation=ref['citation'], year=ref['year'])
    return catalogue


def question_format(passages, catalogue, rationale_choices=None):
    response = report_response_format(passages, category=QUESTION)
    schema = response['json_schema']['schema']
    props = schema['properties']
    props.pop('answer')
    props.pop('flags')
    for key, maximum in PROSE_LIMITS.items():
        props[key] = dict(type='string', minLength=12, maxLength=maximum)
    if rationale_choices is not None:
        props['rationale'] = dict(type='string', enum=list(rationale_choices))
    for index, passage in enumerate(passages, 1):
        slot = props['evidence']['properties'][f'S{index}']
        slot['properties'] = {'quote_id': dict(type='string', enum=[key for key, value in catalogue.items()
                                                                   if value['source_id'] == passage['source_id']])}
        slot['required'] = ['quote_id']
    schema['properties'] = {key: props[key] for key in FIELDS}
    schema['required'] = list(schema['properties'])
    return response


def build_payload(summary, blocks, passages, catalogue):
    sources = model_source_context(passages, catalogue)
    for source in sources:
        source['required_evidence_fields'] = ['quote_id']
    return dict(question=QUESTIONS[QUESTION]['question'], index_date=summary.get('index_date'),
                age=summary['age'], sex=summary['sex'],
                smoking=summary['smoking'], current_medications=summary['current_medications'],
                past_medications=summary['past_medications'],
                previous_answers={qid: blocks[qid]['answer'] for qid in ('Q2.2', 'Q2.3')},
                missing_information=MISSING_DATA_FLAG,
                retrieved_passages=sources)


def complete_prose(value, label, maximum):
    if not isinstance(value, str):
        raise ValueError(f'{label} is not text')
    length = len(value.strip())
    if length < 12:
        raise ValueError(f'{label} is too short ({length} characters)')
    if length >= maximum - 3:
        raise ValueError(f'{label} is too close to its generation limit ({length}/{maximum} characters)')
    value = plain_report_text(value.strip(), label)
    if not re.search(r'[.!?][\u201d"\)]?$', value) or value.endswith('...'):
        raise ValueError(f'{label} must end with a complete sentence')
    return value


def validate_prose_field(field, value, check=None):
    value = complete_prose(value, field.capitalize(), PROSE_LIMITS[field])
    if field == 'screening' and not re.search(
            r'\b(?:hepatitis [abc]|hb[vs]|anti-h\w+|hiv|igra|tuberculin|chest x[ \-–‐‑]?ray|latent tb)\b', value, re.I):
        raise ValueError('Name an infection screening test supported by the excerpts')
    if field == 'vaccination' and not re.search(
            r'\b(?:influenza|pneumococc\w+|pcv\d+|ppsv\d+|hepatitis [ab]|hep[ab]|zoster|shingrix|varicella|mmr|covid|sars[- ]cov[- ]2|hpv|rsv|tdap)\b', value, re.I):
        raise ValueError('Name an eligible vaccine supported by the excerpts')
    if check is not None:
        check(field, value)
    return value


def evidence_selections(value, catalogue):
    if not isinstance(value, dict):
        raise ValueError('Use one evidence object per retrieved source')
    decoded = flatten_evidence_slots({'evidence': value}, catalogue)
    selections = []
    for entry in decoded['evidence']:
        if set(entry) != {'quote_id'}:
            raise ValueError('Evidence accepts only the selected quote ID')
        selections.append(dict(quote_id=entry['quote_id'], statement=catalogue[entry['quote_id']]['quote']))
    return selections


def check_evidence(value, passages, catalogue):
    selections = evidence_selections(value, catalogue)
    fixture = dict(answer='Evidence verification.', rationale='', evidence=selections, flags=[])
    validate_model_output(resolve_evidence_selections(fixture, catalogue), passages)


def resolve_prose_field(field, value, check, rationale_choices):
    if field == 'rationale' and rationale_choices is not None:
        if not isinstance(value, str) or value not in rationale_choices:
            raise ValueError('Select one permitted quote ID for the rationale')
        value = rationale_choices[value]
    return validate_prose_field(field, value, check)


def validate_response(response_data, passages, catalogue, check=None, rationale_choices=None):
    if not isinstance(response_data, dict) or set(response_data) != set(FIELDS):
        raise ValueError('Expected four required Q4.4 fields')
    screening, vaccination, rationale = [resolve_prose_field(key, response_data[key], check, rationale_choices)
                                         for key in PROSE_LIMITS]
    answer = screening + '\n' + vaccination
    if not TIMING.search(answer):
        raise ValueError('Include when to screen or vaccinate')
    selections = evidence_selections(response_data['evidence'], catalogue)
    canonical = dict(answer=answer, rationale=rationale, evidence=selections, flags=[MISSING_DATA_FLAG])
    return validate_model_output(resolve_evidence_selections(canonical, catalogue), passages)


def call_model(model, prompt, payload):
    try:
        response = model.invoke([('system', prompt), ('human', json.dumps(payload, ensure_ascii=False))])
    except Exception as error:
        if request_failure_kind(error) is None:
            raise
        raise ModelRequestError(f'Q4.4 model request failed: {type(error).__name__}') from None
    metadata = getattr(response, 'response_metadata', {}) or {}
    if metadata.get('done_reason', metadata.get('finish_reason')) != 'stop':
        raise ValueError('Model did not report a normal stop')
    parsed = parse_model_json(response.content)
    if not isinstance(parsed, dict):
        raise ValueError('Expected a JSON object for Q4.4')
    return parsed


def render_timed_recommendation(value):
    if not isinstance(value, dict) or set(value) != {'recommendation', 'timing'}:
        raise ValueError('Return both recommendation and timing')
    parts = []
    for key, limit in (('recommendation', 220), ('timing', 130)):
        part = value[key]
        if not isinstance(part, str) or not 6 <= len(part.strip()) <= limit or '\n' in part or '\r' in part:
            raise ValueError(f'Write a short, complete {key} clause')
        part = plain_report_text(part.strip(), key)
        if (part.endswith('...') or (len(part) == limit and not part.endswith(('.', '!', '?')))
                or re.search(r'\b(?:and|or|the|to|for|with|as|before|during|after|of|in|at)[.!?]?$', part, re.I)):
            raise ValueError(f'Complete the {key} clause')
        parts.append(part.rstrip('.!?'))
    recommendation, timing = parts
    if not TIMING.search(timing):
        raise ValueError('Give an explicit time or interval in timing')
    if re.match(r'^(?:before|during|after|at|when|annually|yearly|each|every|prior to)\b', timing, re.I) and ',' not in timing:
        return f'{recommendation} {timing[:1].lower()}{timing[1:]}.'
    return f'{recommendation}. {timing[:1].upper()}{timing[1:]}.'


def repair_fields(model, payload, draft, passages, catalogue, progress, *, guidance='', check=None,
                  timed_recovery=False, rationale_choices=None):
    # Preserve safe fields from the completed object. A one-field grammar gives
    # Ollama a separate output slot and explicit instruction for each failure.
    accepted = {}
    failures = {}
    for field in FIELDS:
        try:
            if field == 'evidence':
                check_evidence(draft.get(field), passages, catalogue)
            else:
                resolve_prose_field(field, draft.get(field), check, rationale_choices)
            accepted[field] = draft[field]
        except ValueError as error:
            failures[field] = str(error)
    if {'screening', 'vaccination'} <= set(accepted) and not TIMING.search(accepted['screening'] + ' ' + accepted['vaccination']):
        failures['screening'] = 'Include when to review or perform screening'
        accepted.pop('screening')

    for field, reason in failures.items():
        schema = question_format(passages, catalogue, rationale_choices)
        definition = schema['json_schema']['schema']
        definition['properties'] = {field: definition['properties'][field]}
        definition['required'] = [field]
        timed = timed_recovery and field in {'screening', 'vaccination'}
        evidence_rationale = rationale_choices is not None and field == 'rationale'
        if timed:
            definition['properties'][field] = dict(
                type='object', additionalProperties=False, required=['recommendation', 'timing'],
                properties={'recommendation': dict(type='string', minLength=12, maxLength=220),
                            'timing': dict(type='string', minLength=6, maxLength=130)})
        limit = 64 if evidence_rationale else 256 if timed else 512
        bound = model.bind(response_format=schema, max_tokens=limit)
        require_timing = (field in {'screening', 'vaccination'}
                          and not any(TIMING.search(accepted.get(key, '')) for key in ('screening', 'vaccination')))
        progress(f'Q4.4 targeted retry for {field}: {reason}')
        for attempt in range(1, 4):
            try:
                if timed:
                    instruction = ('Use only the patient context and adult guideline excerpts. Return the requested JSON object. '
                                   'In recommendation, state one short actionable recommendation with a named test or vaccine, '
                                   'keeping eligibility conditional when appropriate. Write under 150 characters. In timing, '
                                   'write its specific timing or interval in under 80 characters. Do not repeat the recommendation '
                                   'or combine timing for unrelated recommendations. End punctuation is optional. '
                                   'Correct this issue: ' + reason + '.')
                elif evidence_rationale:
                    instruction = ('For rationale, return exactly one allowed quote ID. Pick the guideline excerpt that best '
                                   'supports the accepted recommendation in this recorded treatment context. Return only JSON.')
                else:
                    instruction = ('Use only the patient context and adult guideline excerpts. Return only the requested JSON field. '
                                   + FIELD_INSTRUCTIONS[field] + ' Correct this issue: ' + reason + '. ' + guidance)
                context = {**payload, 'accepted_prose_for_consistency': {k: v for k, v in accepted.items() if k in PROSE_LIMITS}}
                parsed = call_model(bound, instruction, context)
                if set(parsed) != {field}:
                    raise ValueError(f'Return only the {field} field')
                value = render_timed_recommendation(parsed[field]) if timed else parsed[field]
                if field == 'evidence':
                    check_evidence(value, passages, catalogue)
                else:
                    resolve_prose_field(field, value, check, rationale_choices)
                    if require_timing and not TIMING.search(value):
                        raise ValueError(f'Include when to review or perform {field}')
                accepted[field] = value
                break
            except ModelRequestError:
                raise
            except ValueError as error:
                reason = str(error)
                progress(f'Q4.4 {field} attempt {attempt}/3 rejected: {reason}')
        else:
            raise ModelOutputError(f'Q4.4 {field} failed three targeted attempts')
    validate_response(accepted, passages, catalogue, check, rationale_choices)
    return accepted


def generate_q44(model, payload, passages, catalogue, progress, *, guidance='', check=None, timed_recovery=False,
                 rationale_choices=None):
    bound = model.bind(response_format=question_format(passages, catalogue, rationale_choices), max_tokens=2500)
    instructions = INSTRUCTIONS + ('\n' + guidance if guidance else '')
    if rationale_choices is not None:
        instructions += '\nFor the rationale field, select one eligible quote ID that supports your answer. Do not write free text in that field.'
    correction = ''
    for attempt in range(1, 3):
        try:
            parsed = call_model(bound, instructions + correction, payload)
        except ModelRequestError:
            raise
        except ValueError as error:
            progress(f'Q4.4 full attempt {attempt}/2 rejected: {error}')
            correction = '\nCorrection: ' + str(error) + '. Rewrite briefly from the same source excerpts.'
            continue
        try:
            validate_response(parsed, passages, catalogue, check, rationale_choices)
            return parsed
        except ValueError as error:
            progress(f'Q4.4 full response needs field repair: {error}')
            break
    else:
        parsed = {}
    try:
        return repair_fields(model, payload, parsed, passages, catalogue, progress, guidance=guidance, check=check,
                             timed_recovery=timed_recovery, rationale_choices=rationale_choices)
    except ModelOutputError:
        raise
    except ValueError as error:
        raise ModelOutputError(f'Q4.4 repaired response did not pass validation: {error}') from None


def amend_patient_data(report, summary):
    blocks = report['blocks']
    prior22 = blocks['Q2.2']['answer']
    prior23 = blocks['Q2.3']['answer']
    lines23 = [f'Q2.2 answer: {prior22}']
    if not prior23.startswith(('Not applicable', 'Cannot be determined')):
        lines23.extend([f'Disease extent: {summary["extent"]}', f'Total Mayo score: {fmt(summary["total_mayo"])}'])
    blocks['Q2.3']['patient_data_used'] = lines23 + blocks['Q2.3']['patient_data_used']
    blocks[QUESTION]['patient_data_used'] = [f'Q2.2 answer: {prior22}', f'Q2.3 answer: {prior23}'] + blocks[QUESTION]['patient_data_used']


def prepare_reports(output, dataset, model):
    manifest = load_retry_manifest(output / 'batch_manifest.json', ENTERED_DATE, sorted(PATIENT_IDS), sha(dataset.path))
    if (manifest['status'] != 'COMPLETE' or manifest.get('model_name') != model.model_name
            or any(row['status'] != 'SUCCESS' for row in manifest['patients'])):
        raise ValueError('Q4.4 repair requires the completed baseline batch and model')
    name = manifest.get('archive', '')
    if not name or Path(name).name != name or sha(output / name) != SOURCE_ZIP_SHA:
        raise ValueError('The baseline ZIP does not match the audited DGX archive')
    reports, summaries = {}, {}
    for row in manifest['patients']:
        pid = row['patient_id']
        summary = dataset.summary(pid, ENTERED_DATE)
        verify_retained_success(row, output, summary)
        report = json.loads((output / row['report_json']).read_text())
        if report['blocks'][QUESTION]['patient_data_used'] != patient_data(summary, QUESTION):
            raise ValueError(f'Patient {pid}: original Q4.4 data does not match the workbook')
        reports[pid], summaries[pid] = report, summary
    return reports, summaries


def run_repair(output_dir, model, progress=print):
    original_dir = Path(output_dir)
    output = original_dir / 'rag_q44_repair'
    output.mkdir(mode=0o700, exist_ok=True)
    reports, summaries = prepare_reports(original_dir, ClinicalDataset(), model)
    passages = retrieve_q44()
    catalogue = evidence_catalogue(passages)
    fingerprint = dict(code=sha(Path(__file__)), model=model.runtime_profile(), source=SOURCE_ZIP_SHA)
    progress(f'Q4.4 RAG repair: {len(TARGETS)} patients, {len(passages)} adult guidelines')
    failed = []
    for pid in sorted(TARGETS):
        blocks = reports[pid]['blocks']
        payload = build_payload(summaries[pid], blocks, passages, catalogue)
        identity = digest(dict(fingerprint=fingerprint, payload=payload))
        compatible = {digest(dict(fingerprint={**fingerprint, 'code': code}, payload=payload))
                      for code in (PREVIOUS_REPAIR_CODE, PRE_ACCEPTANCE_REPAIR_CODE, PRE_TIMING_REPAIR_CODE,
                                   PRE_RATIONALE_CHOICE_REPAIR_CODE, PRE_WEB_POLICY_REPAIR_CODE)}
        cache = output / 'q44_checkpoints' / f'Patient_{pid}.json'
        progress(f'Patient {pid}: Q4.4 retrieval and generation')
        try:
            if cache.is_file():
                saved = json.loads(cache.read_text())
                if saved.get('fingerprint') not in compatible | {identity} or saved.get('hash') != digest(saved.get('response')):
                    raise ValueError(f'Patient {pid}: repair checkpoint input or hash mismatch')
                raw = saved['response']
                progress(f'Patient {pid}: Q4.4 reused from repair checkpoint')
            else:
                raw = generate_q44(model, payload, passages, catalogue, progress)
                atomic_json(cache, dict(fingerprint=identity, hash=digest(raw), response=raw))
            blocks[QUESTION].update(validate_response(raw, passages, catalogue))
            blocks[QUESTION]['sources'] = {p['source_id']: {k: p[k] for k in ('tier', 'source', 'page', 'pages')}
                                           for p in passages}
            blocks[QUESTION]['generation_runtime'] = model.runtime_profile()
        except ModelRequestError:
            raise
        except ModelOutputError as error:
            progress(f'Patient {pid}: {error}')
            failed.append(pid)
    if failed:
        progress(f'Q4.4 repair incomplete. Retry these anonymous IDs: {failed}. No new ZIP was exported.')
        return {'status': 'COMPLETE_WITH_FAILURES', 'failed': failed}
    for pid, report in reports.items():
        amend_patient_data(report, summaries[pid])
    return export_review_archive(output, reports, progress)


def export_review_archive(output, reports, progress):
    rows = []
    with tempfile.TemporaryDirectory(prefix='.export-', dir=output) as directory:
        staged = Path(directory)
        archive = staged / ARCHIVE_NAME
        with ZipFile(archive, 'w', ZIP_DEFLATED) as bundle:
            for pid, report in reports.items():
                index = report['header']['index_date']
                stem = f'Patient_{pid}_{index.replace("/", "-")}'
                word, structured = export_pair(report, staged, stem, export_docx)
                bundle.write(word, word.name)
                rows.append(dict(patient_id=pid, status='SUCCESS', index_date=index, report_docx=word.name,
                                 report_sha256=sha(word), report_json=structured.name, report_json_sha256=sha(structured)))
        manifest = dict(entered_date=ENTERED_DATE, status='COMPLETE', archive=ARCHIVE_NAME,
                        clinical_review='PENDING', patients=rows, q44_revised_patient_ids=sorted(TARGETS),
                        original_archive_sha256=SOURCE_ZIP_SHA)
        audit = audit_archive(archive, manifest)
        if audit['status'] != 'PASS':
            raise RuntimeError('Revised archive failed its structural audit')
        audit.update(q44_rag_revised=len(TARGETS), q44_other_answers_preserved=len(reports) - len(TARGETS),
                     cross_references_updated=len(reports), clinical_review='PENDING')
        for row in rows:
            for key in ('report_docx', 'report_json'):
                (staged / row[key]).replace(output / row[key])
        archive.replace(output / archive.name)
        atomic_json(output / 'batch_manifest.json', manifest)
        atomic_json(output / 'archive_audit.json', audit)
    progress('Q4.4 RAG repair COMPLETE: ' + str(output / ARCHIVE_NAME))
    progress('Archive audit: ' + str(output / 'archive_audit.json') + '. Clinical review pending.')
    return {'status': 'COMPLETE'}
