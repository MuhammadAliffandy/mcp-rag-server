"""Reviewed bibliographic fields, checked against source front matter before use.

The catalogue follows the year in the journal citation (print/issue year), except
online-only publications. Download stamps, copyright dates, DOI years and page
numbers are not publication-year authorities.
"""
import json
from pathlib import Path
import re
import unicodedata

REFERENCES = json.loads(Path(__file__).with_name('reviewed_references.json').read_text())


def identity_key(text):
    return ''.join(c for c in unicodedata.normalize('NFKD', text).casefold() if c.isalnum())


def reviewed_reference(passage):
    record = REFERENCES.get(passage.get('source'))
    if record is None:
        return None
    bibliography = passage.get('bibliography', '')
    proof_text = identity_key(bibliography)
    proofs = [record['publication_proof'], record['authority_proof']]
    if record['trial']:
        proofs.append(record['trial'])
    if any(identity_key(proof) not in proof_text for proof in proofs):
        raise ValueError('Reviewed reference metadata does not match the PDF front matter')
    year_tokens = re.findall(r'(?<!\d)(?:18|19|20)\d{2}(?!\d)', record['publication_proof'])
    if not year_tokens or int(year_tokens[0]) != record['year']:
        raise ValueError('Reviewed publication year is inconsistent with its journal citation proof')
    parts = [record['authority']]
    if record['trial']:
        parts.append(record['trial'])
    parts.append(str(record['year']))
    result = {**record, 'citation': ', '.join(parts)}
    if record['study_kind'] == 'observational_cohort' and passage.get('tier') == 4:
        result['warning'] = ('A source labelled Tier 4 is observational and has no named trial; '
                             'its tier classification requires review. No trial name was inferred.')
    return result


def preflight_references(passages_by_question):
    issues = []
    checked = {}
    for question, passages in passages_by_question.items():
        for passage in passages:
            name = passage['source']
            if name not in checked:
                try:
                    checked[name] = reviewed_reference(passage)
                except ValueError as error:
                    issues.append(dict(source=name, question=question, error=str(error)))
                    checked[name] = None
                if checked[name] is None and not any(i['source'] == name for i in issues):
                    issues.append(dict(source=name, question=question, error='Source has no reviewed bibliographic reference'))
    return issues
