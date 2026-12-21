"""Read batch state and checkpoint integrity without loading patients or a model."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path


def checkpoint_state(path, categories):
    if not path.exists():
        return dict(state='MISSING', completed=0)
    try:
        data=json.loads(path.read_text());blocks=data['blocks']
        if data['version']!=1 or not isinstance(blocks,dict) or list(blocks)!=categories[:len(blocks)]:
            raise ValueError('Invalid order')
        if set(blocks)!=set(data['block_hashes']):raise ValueError('Invalid hashes')
        for category,block in blocks.items():
            encoded=json.dumps(block,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
            if hashlib.sha256(encoded).hexdigest()!=data['block_hashes'][category]:
                raise ValueError('Invalid hash')
        return dict(state='INTEGRITY_OK',completed=len(blocks))
    except (OSError,ValueError,KeyError,TypeError):
        return dict(state='UNREADABLE_OR_INVALID',completed=0)


def inspect_batch(output):
    output=Path(output)
    categories=list(json.loads((Path(__file__).parent/'PineBioML/report/questions_20261215.json').read_text()))
    path=output/'batch_manifest.json'
    manifest=json.loads(path.read_text()) if path.exists() else None
    lock=output/'batch.lock';process='UNKNOWN_NO_LOCK'
    if lock.exists():
        with lock.open('r') as stream:
            try:
                fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                process='LOCK_HELD'
            else:
                process='NO_LOCK_HOLDER'
                fcntl.flock(stream,fcntl.LOCK_UN)
    patients=[]
    for row in manifest['patients'] if manifest else []:
        # Only allow the runner's fixed basename; never follow arbitrary manifest paths.
        pid=int(row['patient_id'])
        checkpoint=output/f'Patient_{pid}_entered_{manifest["entered_date"]}_checkpoint.json'
        patients.append(dict(patient_id=pid,status=row['status'],
                             checkpoint=checkpoint_state(checkpoint,categories)))
    checkpoints=[dict(file=p.name,**checkpoint_state(p,categories))
                 for p in sorted(output.glob('Patient_*_checkpoint.json'))]
    return dict(manifest_found=manifest is not None,status=manifest['status'] if manifest else 'NO_MANIFEST',
                updated_at=manifest.get('updated_at') if manifest else None,
                inspected_at=datetime.now(timezone.utc).isoformat(),process=process,
                counts=dict(Counter(row['status'] for row in patients)),patients=patients,
                checkpoints=checkpoints,word_files=len(list(output.glob('Patient_*.docx'))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('clinical_reports/batch_2026-02-11'))
    parser.add_argument('--json',action='store_true')
    args=parser.parse_args()
    try:
        result=inspect_batch(args.output_dir)
    except (OSError,ValueError,KeyError,TypeError):
        parser.exit(2,'Cannot read batch state. Check the output directory and manifest integrity.\n')
    if args.json:
        print(json.dumps(result,indent=2))
    else:
        print(f'Output: {args.output_dir}\nBatch: {result["status"]}; updated: {result["updated_at"]}')
        print(f'Process lock: {result["process"]}; verify older processes with pgrep before starting another batch.')
        print('Patient states: '+json.dumps(result['counts'],sort_keys=True))
        print(f'Word files: {result["word_files"]} (file count alone does not establish success).')
        for row in result['patients']:
            state=row['checkpoint']
            print(f'Patient {row["patient_id"]}: {row["status"]}; checkpoint {state["completed"]}/18 {state["state"]}')
        if not result['manifest_found']:
            for state in result['checkpoints']:
                print(f'{state["file"]}: {state["completed"]}/18 {state["state"]}')
        print('Integrity checks do not validate input compatibility or clinical recommendations; resume revalidates blocks.')
    if not result['manifest_found']:raise SystemExit(2)
    if result['status']!='COMPLETE':raise SystemExit(1)


if __name__=='__main__':main()
