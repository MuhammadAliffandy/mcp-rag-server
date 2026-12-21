"""Sequential, resumable per-patient report batch for the current UC workbook."""
import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, timezone
import hashlib
import fcntl
import json
import math
import os
from pathlib import Path
import tempfile
import zipfile

from PineBioML.clinical import ClinicalDataset, ClinicalDataError
from PineBioML.report.clinical_report import (
    QUESTIONS, ModelOutputError, ModelRequestError, ModelServiceError, Q44OutputLimitError,
    generate_report, export_docx, retrieve,
)
from PineBioML.report.source_references import preflight_references
from PineBioML.report.checkpoints import digest


FAILURES = {'PREFLIGHT_FAILED', 'FAILED_REQUEST', 'FAILED_VALIDATION', 'FAILED_RUNTIME'}


class BatchAlreadyRunningError(ValueError):
    pass


class RetrySetupError(ValueError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=path.parent,suffix='.tmp',delete=False) as stream:
            temporary=Path(stream.name)
            json.dump(value,stream,ensure_ascii=False,indent=2)
            stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        if temporary is not None and temporary.exists():temporary.unlink()


def counts(manifest):
    rows=manifest['patients']
    return dict(requested=len(rows),succeeded=sum(r['status']=='SUCCESS' for r in rows),
                failed=sum(r['status'] in FAILURES for r in rows),
                pending=sum(r['status'] in {'PENDING','RUNNING'} for r in rows))


def persist(manifest,path):
    manifest['counts']=counts(manifest);manifest['updated_at']=now()
    atomic_json(path,manifest)


@contextmanager
def batch_lock(output):
    """Hold a process lock for CLI runs sharing one output directory."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    with (output/'batch.lock').open('a+') as stream:
        try:
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise BatchAlreadyRunningError('Another batch is using this output directory') from None
        stream.seek(0);stream.truncate();stream.write(str(os.getpid())+'\n');stream.flush()
        try:
            yield
        finally:
            fcntl.flock(stream,fcntl.LOCK_UN)


def export_pair(report,output,stem,exporter):
    paths=[]
    try:
        for suffix in ['.docx','.json']:
            with tempfile.NamedTemporaryFile(dir=output,suffix=suffix,delete=False) as stream:paths.append(Path(stream.name))
        exporter(report,paths[0])
        paths[1].write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        if not paths[0].is_file() or paths[0].stat().st_size==0:raise ValueError('Word export is empty')
        destinations=[output/(stem+'.docx'),output/(stem+'.json')]
        for temporary,destination in zip(paths,destinations):os.replace(temporary,destination)
        return destinations
    finally:
        for path in paths:
            if path.exists():path.unlink()


def load_retry_manifest(path,entered_date,patient_ids,dataset_sha256):
    try:
        previous=json.loads(path.read_text())
        rows=previous['patients']
        if (previous['schema_version']!='2026-12-15' or previous['entered_date']!=entered_date
                or previous['dataset_sha256']!=dataset_sha256
                or [row['patient_id'] for row in rows]!=list(patient_ids)
                or any(row['status'] not in FAILURES|{'SUCCESS','PENDING','RUNNING'} for row in rows)):
            raise ValueError('Mismatch')
        if any(row['status']=='RUNNING' for row in rows):
            raise ValueError('Running or interrupted job; inspect its process before resuming')
        return previous
    except (OSError,ValueError,KeyError,TypeError):
        raise RetrySetupError('Retry requires a readable matching manifest, date, dataset and patient range, with no RUNNING rows') from None


def verify_retained_success(row,output,summary):
    """Retain a recorded success only when its saved artifacts still match."""
    try:
        stem=f'Patient_{row["patient_id"]}_{summary["index_date"].replace("/","-")}'
        if row['report_docx']!=stem+'.docx' or row['report_json']!=stem+'.json':raise ValueError('Wrong paths')
        word=output/row['report_docx'];structured=output/row['report_json']
        if hashlib.sha256(word.read_bytes()).hexdigest()!=row['report_sha256']:raise ValueError('Word hash mismatch')
        raw=structured.read_bytes();report=json.loads(raw)
        if (report['header']['patient_id']!=row['patient_id']
                or report['header']['entered_date']!=summary['entered_date']
                or report['header']['index_date']!=summary['index_date']
                or list(report['blocks'])!=list(QUESTIONS)):
            raise ValueError('Report identity mismatch')
        if row.get('report_json_sha256'):
            if hashlib.sha256(raw).hexdigest()!=row['report_json_sha256']:raise ValueError('JSON hash mismatch')
        else:
            # Prior releases recorded a Word hash only. Cross-check their JSON against
            # the complete validated checkpoint instead of trusting file existence.
            checkpoint_name=f'Patient_{row["patient_id"]}_entered_{summary["entered_date"].replace("/","-")}_checkpoint.json'
            checkpoint=json.loads((output/checkpoint_name).read_text())
            blocks=checkpoint['blocks']
            if (checkpoint['version']!=1 or blocks!=report['blocks']
                    or set(checkpoint['block_hashes'])!=set(blocks)
                    or any(digest(block)!=checkpoint['block_hashes'][cat] for cat,block in blocks.items())):
                raise ValueError('Checkpoint mismatch')
    except (OSError,ValueError,KeyError,TypeError):
        raise RetrySetupError(f'Patient {row["patient_id"]}: saved SUCCESS artifacts are missing or inconsistent; original manifest was preserved') from None


def run_batch(entered_date,start_patient=1,end_patient=None,output_dir=None,timeout_seconds=300,
              resume=True,preflight_only=False,dataset=None,retriever=retrieve,
              model_factory=None,generator=generate_report,exporter=export_docx,progress=print,retry_failed=False):
    entered_date=date.fromisoformat(entered_date).isoformat()
    if retry_failed and not resume:raise RetrySetupError('--retry-failed cannot be combined with --fresh')
    if not math.isfinite(timeout_seconds) or timeout_seconds<=0:raise ValueError('Timeout must be positive and finite')
    dataset=dataset or ClinicalDataset()
    end_patient=dataset.patient_count if end_patient is None else end_patient
    if not 1<=start_patient<=end_patient<=dataset.patient_count:raise ValueError('Patient range must fit the anonymous patient count')
    output=Path(output_dir or Path('clinical_reports')/('batch_'+entered_date))
    output.mkdir(parents=True,exist_ok=True);(output/'logs').mkdir(exist_ok=True)
    manifest_path=output/'batch_manifest.json'
    dataset_sha256=hashlib.sha256(Path(dataset.path).read_bytes()).hexdigest() if hasattr(dataset,'path') else None
    previous_manifest=load_retry_manifest(manifest_path,entered_date,range(start_patient,end_patient+1),dataset_sha256) if retry_failed else None
    retry_ids={row['patient_id'] for row in previous_manifest['patients'] if row['status'] in FAILURES} if retry_failed else None
    if retry_failed:
        progress(f'Retry selection: {len(retry_ids)} failed patient(s); {sum(r["status"]=="SUCCESS" for r in previous_manifest["patients"])} recorded successes will be retained.')
        progress('Retry patient IDs: '+(', '.join(map(str,sorted(retry_ids))) or 'none'))
        for reason,count in Counter(row.get('error','No recorded reason') for row in previous_manifest['patients'] if row['patient_id'] in retry_ids).most_common():
            progress(f'Previous failure ({count} patient(s)): {reason}')
        if not retry_ids:
            progress('No failed patients selected; manifest and outputs unchanged. Pending patients require a regular resumed run.')
            return previous_manifest
    manifest=dict(schema_version='2026-12-15',entered_date=entered_date,started_at=now(),
                  status='PREFLIGHT',archive=None,patients=[],clinical_review='PENDING',
                  model_timeout_seconds=timeout_seconds,resume_enabled=resume,
                  dataset_name=Path(dataset.path).name if hasattr(dataset,'path') else 'test-dataset',
                  dataset_sha256=dataset_sha256)
    if retry_failed:
        manifest.update(retry_patient_ids=sorted(retry_ids),previous_started_at=previous_manifest.get('started_at'),
                        previous_archive=previous_manifest.get('archive'),model_name=previous_manifest.get('model_name'))
    progress(f'Batch started {manifest["started_at"]}; entered date {entered_date}; patients {start_patient}-{end_patient}.')
    summaries={};preflight_errors=set()
    for pid in range(start_patient,end_patient+1):
        row=dict(patient_id=pid,status='PENDING',report_docx=None,report_json=None,
                 checkpoint=f'Patient_{pid}_entered_{entered_date}_checkpoint.json',log=f'logs/Patient_{pid}.log')
        if retry_failed:row=dict(previous_manifest['patients'][pid-start_patient])
        if retry_failed and pid not in retry_ids and row['status']!='SUCCESS':
            manifest['patients'].append(row)
            continue
        old_failure=dict(status=row['status'],error=row.get('error'),error_type=row.get('error_type'))
        passed=False
        try:
            summary=dataset.summary(pid,entered_date);summaries[pid]=summary
            if retry_failed and row['status']=='SUCCESS':verify_retained_success(row,output,summary)
            row['index_date']=summary['index_date']
            passed=True
        except (ClinicalDataError,ValueError) as error:
            if retry_failed and row['status']=='SUCCESS':raise RetrySetupError(f'Patient {pid}: retained success failed verification; original manifest unchanged') from None
            preflight_errors.add(pid)
            row.update(status='PREFLIGHT_FAILED',error_type=type(error).__name__,error='Patient data failed deterministic preflight')
        if retry_failed and pid in retry_ids and passed:
            # Keep the failure selectable until its actual attempt starts, including
            # when shared source/model setup fails or a retry pauses before reaching it.
            row['previous_failure']=old_failure
        manifest['patients'].append(row)
    # A retry preflight writes its plan separately, leaving the failed-patient selection intact.
    state_path=output/'retry_plan.json' if retry_failed and preflight_only else manifest_path
    if manifest_path.exists() and state_path==manifest_path:
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        previous=output/'history'/f'batch_manifest_{stamp}.json'
        previous.parent.mkdir(exist_ok=True)
        previous.write_bytes(manifest_path.read_bytes())
    persist(manifest,state_path)
    progress(f'Patient preflight: {len(summaries)}/{len(manifest["patients"])} ready; anonymous numbering only.')
    if not summaries:
        manifest['status']='PREFLIGHT_HAS_ERRORS';persist(manifest,state_path)
        progress(f'No patients passed data preflight. See {state_path}')
        return manifest
    progress('Checking shared guideline/reference preflight; no model call yet.')
    try:
        sources={category:retriever(category) for category in QUESTIONS}
        manifest['source_counts']={category:len(passages) for category,passages in sources.items()}
        issues=preflight_references(sources)
        if issues:
            manifest.update(status='BLOCKED_SOURCE_METADATA',source_issues=issues)
            persist(manifest,state_path)
            progress(f'Batch blocked before model calls: {len(issues)} source metadata issue(s). See {state_path}')
            return manifest
    except Exception as error:
        manifest.update(status='BLOCKED_SOURCE_PREFLIGHT',error_type=type(error).__name__)
        persist(manifest,state_path)
        progress(f'Guideline preflight failed ({type(error).__name__}). See {state_path}')
        return manifest
    if preflight_only:
        manifest['status']='PREFLIGHT_READY' if not preflight_errors else 'PREFLIGHT_HAS_ERRORS'
        persist(manifest,state_path)
        progress(f'{manifest["status"]}: {state_path}; no model was called.')
        return manifest
    if model_factory is None:
        def model_factory():
            from PineBioML.model.llm_factory import get_llm
            return get_llm(temperature=0,max_tokens=2500,timeout_seconds=timeout_seconds,max_retries=0)
    try:
        model=model_factory()
        if retry_failed and str(getattr(model,'model_name','configured-model'))!=previous_manifest.get('model_name'):
            raise ValueError('Retry model must match the previous model')
    except Exception as error:
        manifest.update(status='BLOCKED_MODEL_SETUP',error_type=type(error).__name__)
        persist(manifest,manifest_path)
        progress(f'Model setup failed ({type(error).__name__}). See {manifest_path}')
        return manifest
    manifest['status']='RUNNING';manifest['model_name']=str(getattr(model,'model_name','configured-model'))
    if hasattr(model,'runtime_profile'):
        manifest['generation_runtime']=model.runtime_profile()
        progress('Runtime profile: '+json.dumps(manifest['generation_runtime']))
    persist(manifest,manifest_path)
    progress(f'Shared model: {manifest["model_name"]}; response timeout {timeout_seconds:g}s; sequential report generation.')
    consecutive_request_failures=0
    consecutive_validation_failures=0;last_validation_error=None
    for row in manifest['patients']:
        if retry_failed and row['patient_id'] not in retry_ids:
            progress(f'[Patient {row["patient_id"]}] retained {row["status"]}; not regenerated')
            continue
        if row['patient_id'] in preflight_errors:continue
        pid=row['patient_id'];row.update(status='RUNNING',started_at=now())
        persist(manifest,manifest_path)
        progress(f'Patient {pid}/{end_patient}: starting or resuming; index {row["index_date"]}')
        with (output/row['log']).open('a',encoding='utf-8') as log:
            def log_progress(message):
                text=f'[Patient {pid}] {message}'
                progress(text);log.write(text+'\n');log.flush()
            try:
                report=generator(pid,entered_date,llm=model,dataset=dataset,
                                 retriever=lambda category:sources[category],progress=log_progress,
                                 checkpoint_path=output/row['checkpoint'],resume=resume,
                                 model_timeout_seconds=timeout_seconds)
                header=report['header']
                if (header['patient_id']!=pid or header['entered_date']!=entered_date.replace('-','/')
                        or header['index_date']!=row['index_date'] or list(report['blocks'])!=list(QUESTIONS)):
                    raise ValueError('Report identity or question structure mismatch')
                stem=f'Patient_{pid}_{row["index_date"].replace("/","-")}'
                docx_path,json_path=export_pair(report,output,stem,exporter)
                row.update(status='SUCCESS',report_docx=docx_path.name,report_json=json_path.name,
                           report_sha256=hashlib.sha256(docx_path.read_bytes()).hexdigest(),
                           report_json_sha256=hashlib.sha256(json_path.read_bytes()).hexdigest())
                row.pop('error',None);row.pop('error_type',None)
                consecutive_request_failures=0
                consecutive_validation_failures=0;last_validation_error=None
                log_progress('SUCCESS: Word and JSON exported; clinical review remains pending.')
            except ModelServiceError as error:
                consecutive_request_failures=0
                consecutive_validation_failures=0;last_validation_error=None
                row.update(status='FAILED_REQUEST',error_type=type(error).__name__,error=str(error))
                manifest['status']='PAUSED_MODEL_SERVICE'
                log_progress('FAILED_REQUEST: '+str(error))
            except ModelRequestError as error:
                consecutive_request_failures+=1
                consecutive_validation_failures=0;last_validation_error=None
                row.update(status='FAILED_REQUEST',error_type=type(error).__name__,error=str(error))
                log_progress('FAILED_REQUEST: '+str(error))
            except ModelOutputError as error:
                consecutive_request_failures=0
                reason=str(error)
                if isinstance(error, Q44OutputLimitError):
                    consecutive_validation_failures = 0
                    last_validation_error = None
                else:
                    consecutive_validation_failures=consecutive_validation_failures+1 if reason==last_validation_error else 1
                    last_validation_error=reason
                row.update(status='FAILED_VALIDATION',error_type=type(error).__name__,error=str(error))
                log_progress('FAILED_VALIDATION: '+str(error))
            except Exception as error:
                consecutive_request_failures=0
                consecutive_validation_failures=0;last_validation_error=None
                row.update(status='FAILED_RUNTIME',error_type=type(error).__name__,error='Report generation/export failed; inspect this patient separately.')
                log_progress('FAILED_RUNTIME: '+type(error).__name__)
            finally:
                row['finished_at']=now();persist(manifest,manifest_path)
        if manifest['status']=='PAUSED_MODEL_SERVICE':
            progress('Model API returned an HTTP failure: pausing immediately; remaining patients were not attempted.')
            break
        if consecutive_request_failures>=3:
            manifest['status']='PAUSED_MODEL_SERVICE'
            progress('Three consecutive model request failures: pausing; remaining patients stay pending for a resumed run.')
            break
        if consecutive_validation_failures>=3:
            manifest['status']='PAUSED_REPEATED_VALIDATION'
            progress('Three consecutive patients failed the same validation: pausing; inspect the manifest before resuming.')
            break
    if manifest['status'] not in {'PAUSED_MODEL_SERVICE','PAUSED_REPEATED_VALIDATION'}:
        manifest['status']='COMPLETE' if all(r['status']=='SUCCESS' for r in manifest['patients']) else 'COMPLETE_WITH_FAILURES'
    if manifest['status']=='COMPLETE':
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        archive=output/f'ColonoSense_{entered_date}_patients_{start_patient}-{end_patient}_{stamp}.zip'
        try:
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as bundle:
                for row in manifest['patients']:
                    path=output/row['report_docx'];bundle.write(path,arcname=path.name)
            manifest['archive']=archive.name
        except Exception as error:
            if archive.exists():archive.unlink()
            manifest.update(status='ARCHIVE_FAILED',archive_error_type=type(error).__name__)
    manifest['finished_at']=now();persist(manifest,manifest_path)
    progress(f'{manifest["status"]}: {manifest["counts"]}; manifest: {manifest_path}')
    if manifest['archive']:progress(f'Word reports for review: {output/manifest["archive"]}')
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--entered-date',required=True)
    parser.add_argument('--start-patient',type=int,default=1)
    parser.add_argument('--end-patient',type=int)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--timeout-seconds',type=float,default=300)
    parser.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--retry-failed',action='store_true',help='Retry only failed rows from a matching manifest; retain verified SUCCESS outputs')
    parser.add_argument('--native-ollama',action='store_true',help='Use Ollama native API with explicit bounded context and prompt batch')
    parser.add_argument('--fresh',action='store_true',help='Start new question checkpoints instead of resuming')
    args=parser.parse_args()
    if args.retry_failed and args.fresh:parser.error('--retry-failed cannot be combined with --fresh')
    try:
        output=args.output_dir or Path('clinical_reports')/('batch_'+args.entered_date)
        model_factory=None
        if args.native_ollama:
            def model_factory():
                from PineBioML.model.llm_factory import get_llm
                from PineBioML.model.ollama_report import native_report_model
                return native_report_model(get_llm(temperature=0,max_tokens=2500,timeout_seconds=args.timeout_seconds,max_retries=0))
        with batch_lock(output):
            manifest=run_batch(args.entered_date,args.start_patient,args.end_patient,output,args.timeout_seconds,
                               resume=not args.fresh,preflight_only=args.preflight_only,
                               retry_failed=args.retry_failed,
                               model_factory=model_factory,
                               progress=lambda message:print(message,flush=True))
    except BatchAlreadyRunningError:
        parser.exit(2,'Another batch is using this output directory; do not start a duplicate.\n')
    except RetrySetupError as error:
        parser.exit(2,f'{error}\n')
    except (ValueError,OSError) as error:
        parser.exit(2,f'Batch setup failed: {type(error).__name__}. Verify date, range and output path.\n')
    raise SystemExit(0 if manifest['status'] in {'COMPLETE','PREFLIGHT_READY'} else 1)


if __name__=='__main__':main()
