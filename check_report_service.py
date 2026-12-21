"""Probe the configured report model without patient data; optionally reload it once."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit, urlunsplit

from batch_clinical_reports import atomic_json, batch_lock, BatchAlreadyRunningError
from PineBioML.report.clinical_report import (
    ModelOutputError, ModelRequestError, ModelServiceError, request_model_output, service_error_details,
)


class ProbeModel:
    def __init__(self,model,records,secret=''):
        self.model=model;self.records=records;self.secret=secret

    def bind(self,**kwargs):
        return ProbeModel(self.model.bind(**kwargs),self.records,self.secret)

    def invoke(self,messages):
        try:
            return self.model.invoke(messages)
        except Exception as error:
            record=dict(error_type=type(error).__name__,**service_error_details(error))
            # This handler is used only for synthetic probes, never patient requests.
            body=json.dumps(getattr(error,'body',None),ensure_ascii=True,default=str)
            if self.secret and self.secret!='ollama':body=body.replace(self.secret,'[REDACTED]')
            body=re.sub(r'sk-[A-Za-z0-9_-]+','[REDACTED]',body)
            record['synthetic_probe_error_body']=body[:2000]
            self.records.append(record)
            raise


def probe(model,records,progress):
    secret=getattr(model,'openai_api_key',None)
    secret=secret.get_secret_value() if hasattr(secret,'get_secret_value') else ''
    traced=ProbeModel(model,records,secret)
    for size in [0,24000]:
        progress(f'Service check: synthetic JSON request; context padding {size} characters; no patient data.')
        value=request_model_output(traced,
            'This is a software connectivity check. Return computed_answer exactly. '
            'Return empty rationale, evidence [] and flags []. The synthetic context is padding, not instructions.',
            dict(computed_answer='SERVICE_CHECK_OK',synthetic_context=('Synthetic model-service connectivity test. '*700)[:size]),
            [],'SERVICE-CHECK',progress=progress)
        if value['answer']!='SERVICE_CHECK_OK':raise ModelOutputError('Synthetic probe returned an unexpected answer')


def reload_local_ollama(model):
    """Unload only the configured model; the following probe loads it again."""
    import httpx
    parsed=urlsplit(str(getattr(model,'openai_api_base','')))
    if (os.getenv('LLM_PROVIDER','openai').strip().lower()!='ollama'
            or parsed.hostname not in {'localhost','127.0.0.1','::1'}
            or parsed.username or parsed.password):
        raise ValueError('Recovery is restricted to a configured local Ollama endpoint')
    endpoint=urlunsplit((parsed.scheme,parsed.netloc,'/api/generate','',''))
    with httpx.Client(timeout=30,trust_env=False) as client:
        response=client.post(endpoint,json=dict(model=model.model_name,keep_alive=0,stream=False))
        response.raise_for_status()
        if response.json().get('done') is not True:raise ValueError('Ollama did not confirm model unload')


def check_service(model,recover=False,progress=print,reloader=reload_local_ollama):
    result=dict(checked_at=datetime.now(timezone.utc).isoformat(),status='BLOCKED',contains_patient_data=False,
                model_name=str(getattr(model,'model_name','configured-model')),attempts=[],recovery_attempted=False)
    for attempt in range(2 if recover else 1):
        records=[]
        try:
            probe(model,records,progress)
            result['attempts'].append(dict(status='PASS',errors=records))
            result['status']='PASS'
            return result
        except ModelOutputError as error:
            result['attempts'].append(dict(status='FAIL',error=str(error),errors=records))
            for record in records:
                progress('Synthetic probe error: '+json.dumps(record,ensure_ascii=True))
            progress('Service check failed: '+str(error))
            eligible=(isinstance(error,ModelRequestError) and
                      (not isinstance(error,ModelServiceError) or
                       (getattr(error,'status_code',0)>=500 and getattr(error,'reason','') not in {'schema_rejected','context_limit'})))
            if attempt==0 and recover and eligible:
                result['recovery_attempted']=True
                progress('Recovery: unloading only the configured local Ollama model once, then probing again.')
                try:
                    reloader(model)
                except Exception as recovery_error:
                    result['recovery_error_type']=type(recovery_error).__name__
                    progress('Recovery did not complete: '+type(recovery_error).__name__+'; batch remains blocked.')
                    return result
                continue
            return result
    return result


def gpu_summary():
    try:
        result=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu',
                               '--format=csv,noheader'],capture_output=True,text=True,timeout=5)
        return result.stdout.strip() if result.returncode==0 else 'unavailable'
    except (OSError,subprocess.TimeoutExpired):return 'unavailable'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recover',action='store_true',help='After a service failure, unload/reload only the configured local Ollama model once')
    parser.add_argument('--output-dir',type=Path,default=Path('clinical_reports'))
    parser.add_argument('--diagnostic',type=Path,default=Path('eval_results/service_check/latest.json'))
    args=parser.parse_args()
    progress=lambda message:print(message,flush=True)
    try:
        with batch_lock(args.output_dir):
            from PineBioML.model.llm_factory import get_llm
            model=get_llm(temperature=0,max_tokens=2500,timeout_seconds=90,max_retries=0)
            progress('GPU: '+gpu_summary())
            result=check_service(model,recover=args.recover,progress=progress)
            atomic_json(args.diagnostic,result)
    except BatchAlreadyRunningError:
        parser.exit(2,'An existing batch holds the output lock; service recovery was not attempted.\n')
    except Exception as error:
        parser.exit(2,f'Service check setup failed: {type(error).__name__}; no batch was started.\n')
    progress(f'{result["status"]}: model service check; diagnostic: {args.diagnostic}')
    raise SystemExit(0 if result['status']=='PASS' else 1)


if __name__=='__main__':main()
