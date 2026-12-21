"""Bounded service recovery while validated report checkpoints continue to advance."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from PineBioML.clinical import ClinicalDataset, ROOT
from PineBioML.report.clinical_report import QUESTIONS, retrieve, request_model_output
from batch_clinical_reports import atomic_json, batch_lock, run_batch, BatchAlreadyRunningError
from check_report_service import reload_local_ollama
from inspect_report_batch import checkpoint_state


def loaded_code_info():
    """Inspect the loaded function, not source text that may change during a job."""
    code=request_model_output.__code__
    try:
        commit=subprocess.run(['git','rev-parse','--short','HEAD'],cwd=ROOT,capture_output=True,
                              text=True,timeout=5,check=True).stdout.strip()
    except (OSError,subprocess.SubprocessError):commit='unknown'
    return dict(started_at=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
                git_commit=commit,python=sys.executable,report_module=code.co_filename,
                output_budget_logging='output_budget' in code.co_varnames,
                q44_budget_4096=4096 in code.co_consts,
                private_truncation_capture='save_truncated_output' in code.co_names)


def checkpoint_progress(output,entered_date,patient_count):
    states=[checkpoint_state(Path(output)/f'Patient_{pid}_entered_{entered_date}_checkpoint.json',list(QUESTIONS))
            for pid in range(1,patient_count+1)]
    if any(state['state']=='UNREADABLE_OR_INVALID' for state in states):
        raise ValueError('A checkpoint failed integrity checks; automatic recovery stopped')
    return sum(state['completed'] for state in states)


def recoverable_failure(manifest):
    if manifest.get('status')!='PAUSED_MODEL_SERVICE':return False
    rows=[r for r in manifest['patients'] if r['status']=='FAILED_REQUEST']
    if not rows:return False
    row=max(rows,key=lambda r:r.get('finished_at',''))
    error=row.get('error','')
    if row.get('error_type')=='ModelRequestError':
        return 'model timeout failure' in error or 'model connection failure' in error
    return bool(re.search(r'HTTP 5\d\d; reason=(?:backend_connection_lost|runner_failed|out_of_memory|gpu_error|unclassified|unavailable)\b',error))


def supervise(entered_date='2026-02-11',output_dir='clinical_reports',max_recoveries=100,
              max_no_progress=2,backoff_seconds=5,max_runtime_seconds=14400,
              dataset=None,model=None,retriever=retrieve,batch_runner=run_batch,
              reloader=reload_local_ollama,sleeper=time.sleep,clock=time.monotonic,progress=print):
    if (type(max_recoveries) is not int or not 0<=max_recoveries<=200
            or type(max_no_progress) is not int or not 1<=max_no_progress<=5
            or not math.isfinite(backoff_seconds) or not 0<=backoff_seconds<=30
            or not math.isfinite(max_runtime_seconds) or max_runtime_seconds<=0):
        raise ValueError('Invalid recovery limits')
    output=Path(output_dir)
    # Require a previous job: this command must never silently start all patients afresh.
    original=json.loads((output/'batch_manifest.json').read_text())
    if original.get('entered_date')!=entered_date:raise ValueError('Entered date differs from the saved batch')
    progress('Loading current patient dataset and checkpoint state; no model request yet.')
    dataset=dataset or ClinicalDataset()
    before=checkpoint_progress(output,entered_date,dataset.patient_count)
    if model is None:
        from PineBioML.model.llm_factory import get_llm
        from PineBioML.model.ollama_report import native_report_model
        model=native_report_model(get_llm(temperature=0,max_tokens=2500,timeout_seconds=300,max_retries=0))
    progress('Loading shared guideline sources once; no model request yet.')
    started=clock();sources={cat:retriever(cat) for cat in QUESTIONS}
    state=dict(status='RUNNING',entered_date=entered_date,started_at=datetime.now(timezone.utc).isoformat(),
               recoveries=0,cycles=0,no_progress_cycles=0,validated_questions=before,
               max_recoveries=max_recoveries,max_no_progress=max_no_progress,
               max_runtime_seconds=max_runtime_seconds,events=[])
    state_path=output/'service_recovery.json'
    if state_path.exists():
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        history=output/'history'/f'service_recovery_{stamp}.json'
        history.parent.mkdir(exist_ok=True)
        history.write_bytes(state_path.read_bytes())

    def persist(status):
        state.update(status=status,updated_at=datetime.now(timezone.utc).isoformat())
        atomic_json(state_path,state)

    persist('RUNNING')
    progress(f'Recovery supervisor: {before} validated questions saved; maximum {max_recoveries} model recoveries; '
             f'stop after {max_no_progress} consecutive cycles with no checkpoint progress.')
    while True:
        if clock()-started>=max_runtime_seconds:
            persist('STOPPED_TIME_BUDGET');break
        state['cycles']+=1
        progress(f'Recovery cycle {state["cycles"]}: retry failed patients; successful outputs stay unchanged.')
        manifest=batch_runner(entered_date,output_dir=output,dataset=dataset,
                              retriever=lambda cat:sources[cat],model_factory=lambda:model,
                              retry_failed=True,resume=True,progress=progress)
        after=checkpoint_progress(output,entered_date,dataset.patient_count)
        gained=after-before
        state.update(validated_questions=after,counts=manifest['counts'],last_batch_status=manifest['status'])
        state['events'].append(dict(cycle=state['cycles'],new_validated_questions=gained,
                                    batch_status=manifest['status'],counts=manifest['counts']))
        progress(f'Checkpoint progress: +{gained} validated questions; total {after}; reports: {manifest["counts"]}')
        if gained<0:
            persist('STOPPED_CHECKPOINT_REGRESSION');break
        if manifest['status']=='COMPLETE':
            state['archive']=manifest.get('archive');persist('COMPLETE');break
        if not recoverable_failure(manifest):
            persist('STOPPED_NEEDS_REVIEW');break
        state['no_progress_cycles']=state['no_progress_cycles']+1 if gained==0 else 0
        if state['no_progress_cycles']>=max_no_progress:
            persist('STOPPED_NO_PROGRESS');break
        if state['recoveries']>=max_recoveries:
            persist('STOPPED_RECOVERY_BUDGET');break
        if clock()-started>=max_runtime_seconds:
            persist('STOPPED_TIME_BUDGET');break
        state['recoveries']+=1;persist('RECOVERING')
        progress(f'Recovery {state["recoveries"]}/{max_recoveries}: unload only the configured model, '
                 'then resume the failed question; no extra synthetic probes.')
        try:
            reloader(model)
        except Exception as error:
            state['recovery_error_type']=type(error).__name__
            persist('STOPPED_RECOVERY_FAILED');break
        if backoff_seconds:sleeper(backoff_seconds)
        before=after;persist('RUNNING')
    progress(f'{state["status"]}: {state_path}; checkpoints and successful reports retained.')
    return state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--entered-date',default='2026-02-11')
    parser.add_argument('--output-dir',type=Path,default=Path('clinical_reports'))
    parser.add_argument('--max-recoveries',type=int,default=100)
    parser.add_argument('--max-no-progress',type=int,default=2)
    parser.add_argument('--backoff-seconds',type=float,default=5)
    parser.add_argument('--max-runtime-seconds',type=float,default=14400)
    parser.add_argument('--verify-code',action='store_true',help='Print loaded code features and exit without reading patient data or calling a model')
    args=parser.parse_args()
    info=loaded_code_info()
    print('SUPERVISOR START: '+json.dumps(info),flush=True)
    if not all(info[key] for key in ['output_budget_logging','q44_budget_4096','private_truncation_capture']):
        parser.exit(2,'Loaded report module lacks the required output-budget update; update the checkout and start a fresh Python process.\n')
    if args.verify_code:return
    options=vars(args);options.pop('verify_code')
    try:
        with batch_lock(args.output_dir):
            result=supervise(**options,progress=lambda message:print(message,flush=True))
    except BatchAlreadyRunningError:
        parser.exit(2,'A batch already holds this output directory; no second recovery job was started.\n')
    except Exception as error:
        parser.exit(2,f'Recovery stopped during setup/runtime: {type(error).__name__}. Existing outputs retained.\n')
    raise SystemExit(0 if result['status']=='COMPLETE' else 1)


if __name__=='__main__':main()
