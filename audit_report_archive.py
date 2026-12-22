"""Audit the 62-report handoff archive without printing clinical text."""
import argparse
from collections import Counter
from datetime import date
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile


PATIENT_IDS = set(range(1, 63))
ENTERED_DATE = '2026-02-11'
REPORT_NAME = re.compile(r'Patient_([1-9]\d*)_(\d{4}-\d{2}-\d{2})\.docx')
HEADER = re.compile(r'Patient ID: (\d+); Entered date: (\d{4}/\d{2}/\d{2}); '
                    r'Index date: (\d{4}/\d{2}/\d{2}); Report generated: (\d{4}/\d{2}/\d{2})')
SLOTS = ('Answer:', 'Patient data used:', 'Rationale:', 'Evidence:', 'Flags:')
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'


def check_word(data, patient_id, index_date, headings):
    with ZipFile(BytesIO(data)) as word:
        if word.testzip() is not None:
            raise ValueError('Word package CRC failed')
        document = ElementTree.fromstring(word.read('word/document.xml'))
    nodes = document.findall(f'{W}body/{W}p')
    paragraphs = [''.join(text.text or '' for text in p.iter(W + 't')) for p in nodes]
    header = HEADER.fullmatch(paragraphs[1]) if len(paragraphs) >= 2 else None
    if (header is None or int(header[1]) != patient_id or header[2].replace('/', '-') != ENTERED_DATE
            or header[3].replace('/', '-') != index_date):
        raise ValueError('Word header does not match patient or dates in archive')
    date.fromisoformat(header[4].replace('/', '-'))
    section_starts = []
    for i, p in enumerate(nodes):
        style = p.find(f'{W}pPr/{W}pStyle')
        if style is not None and style.get(W + 'val') == 'Heading2':
            section_starts.append(i)
    if [paragraphs[i] for i in section_starts] != headings:
        raise ValueError('Expected 18 questions in specification order')
    for start, end in zip(section_starts, section_starts[1:] + [len(paragraphs)]):
        slots = [slot for line in paragraphs[start+1:end] for slot in SLOTS if line.startswith(slot)]
        if tuple(slots) != SLOTS:
            raise ValueError(f'{paragraphs[start].split()[0]}: expected five labelled slots in order')
    return len(section_starts)


def audit_archive(archive, manifest):
    questions_path = Path(__file__).parent / 'PineBioML/report/questions_20261215.json'
    questions = json.loads(questions_path.read_text())
    headings = [f'{category} {item["question"]}' for category, item in questions.items()]
    result = dict(archive=archive.name, archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  status='FAIL', expected_reports=len(PATIENT_IDS),
                  verified_reports=0, verified_question_blocks=0, manifest_checked=manifest is not None,
                  matched_word_hashes=0, clinical_review='separate from archive audit', issues=[])
    issues = result['issues']
    rows = {}
    if manifest is not None:
        rows = {row['patient_id']: row for row in manifest['patients']}
        if (manifest.get('status') != 'COMPLETE' or manifest.get('entered_date') != ENTERED_DATE
                or manifest.get('archive') != archive.name or len(manifest['patients']) != len(PATIENT_IDS)
                or set(rows) != PATIENT_IDS or any(row.get('status') != 'SUCCESS' for row in rows.values())):
            issues.append('Manifest does not describe this complete 62-patient archive')
        result['manifest_clinical_review'] = manifest.get('clinical_review')

    found = Counter()
    with ZipFile(archive) as bundle:
        entries = bundle.infolist()
        result['archive_entries'] = len(entries)
        for entry in entries:
            match = REPORT_NAME.fullmatch(entry.filename)
            if not match or entry.is_dir() or int(match[1]) not in PATIENT_IDS:
                issues.append('Unexpected archive entry type or name')
                continue
            patient_id, index_date = int(match[1]), match[2]
            found[patient_id] += 1
            if found[patient_id] > 1:
                issues.append(f'Patient {patient_id}: multiple archive entries')
                continue
            try:
                if date.fromisoformat(index_date) > date.fromisoformat(ENTERED_DATE):
                    raise ValueError('Index date is later than entered date')
                data = bundle.read(entry)
                if manifest is not None:
                    row = rows.get(patient_id, {})
                    if (row.get('report_docx') != entry.filename
                            or row.get('index_date', '').replace('/', '-') != index_date
                            or row.get('report_sha256') != hashlib.sha256(data).hexdigest()):
                        raise ValueError('Word filename, index date or SHA-256 differs from manifest')
                    result['matched_word_hashes'] += 1
                result['verified_question_blocks'] += check_word(data, patient_id, index_date, headings)
            except ValueError as error:
                issues.append(f'Patient {patient_id}: {error}')
            except (BadZipFile, ElementTree.ParseError, KeyError, OSError, RuntimeError):
                issues.append(f'Patient {patient_id}: unreadable archive or Word package')
            else:
                result['verified_reports'] += 1

    missing = sorted(PATIENT_IDS - set(found))
    if missing:
        issues.append(f'Missing patient IDs: {missing}')
    if not issues and result['verified_reports'] == len(PATIENT_IDS):
        result['status'] = 'PASS'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('clinical_reports'))
    parser.add_argument('--archive', type=Path, help='Path to a locally copied ZIP')
    parser.add_argument('--manifest', type=Path, help='Optional manifest for a locally copied ZIP')
    args = parser.parse_args()
    try:
        manifest_path = args.manifest or (args.output_dir / 'batch_manifest.json' if args.archive is None else None)
        manifest = json.loads(manifest_path.read_text()) if manifest_path is not None else None
        archive = args.archive
        if archive is None:
            archive_name = manifest.get('archive')
            if not archive_name or Path(archive_name).name != archive_name or not archive_name.endswith('.zip'):
                raise ValueError('Invalid archive name in manifest')
            archive = args.output_dir / archive_name
        result = audit_archive(archive, manifest)
    except (OSError, BadZipFile, KeyError, TypeError, ValueError):
        parser.exit(2, 'Could not audit the ZIP. Check the archive and manifest paths and formats.\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
