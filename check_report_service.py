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
    service_error_body, request_failure_kind, parse_model_json, report_response_format,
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
            body=json.dumps(service_error_body(error),ensure_ascii=True,default=str)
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
    probe_four_source_schema(traced,progress)


def probe_four_source_schema(model,progress):
    """Exercise the production four-slot evidence grammar with synthetic text only."""
    response_format=report_response_format([],computed_answer='SERVICE_CHECK_OK')
    slots={f'S{i}':{'type':'object','additionalProperties':False,'required':['quote_id','statement'],
                   'properties':{'quote_id':{'type':'string','minLength':1,'enum':[f'S{i}Q{q}' for q in range(1,7)]},
                                 'statement':{'type':'string','minLength':1,'maxLength':600}}} for i in range(1,5)}
    response_format['json_schema']['schema']['properties']['evidence']={
        'type':'object','properties':slots,'required':list(slots),'additionalProperties':False}
    progress('Service check: four-source production JSON schema; 28000 synthetic context characters; no patient data.')
    bound=model.bind(response_format=response_format)
    messages=[('system','Software service check only. Return answer SERVICE_CHECK_OK, rationale empty, flags []. '
                       'Evidence must be an object with S1,S2,S3,S4; each contains its own quote_id such as S1Q1 '
                       'and statement Software service check. Follow this JSON schema: '+json.dumps(response_format['json_schema']['schema'])),
              ('human',json.dumps(dict(synthetic_context=('Synthetic model-service test. '*1100)[:28000])))]
    try:
        response=bound.invoke(messages)
    except Exception as error:
        kind=request_failure_kind(error)
        if kind in {'server','http'}:
            details=service_error_details(error)
            failure=ModelServiceError(f'Four-source schema probe: HTTP {details["status_code"]}; reason={details["reason"]}')
            failure.status_code=details['status_code'];failure.reason=details['reason']
            raise failure from None
        if kind is not None:raise ModelRequestError('Four-source schema probe: model '+kind+' failure') from None
        raise
    try:
        value=parse_model_json(response.content)
        if (set(value)!={'answer','rationale','evidence','flags'} or value['answer']!='SERVICE_CHECK_OK'
                or not isinstance(value['rationale'],str) or value['flags']!=[] or set(value['evidence'])!=set(slots)):
            raise ValueError('Wrong probe fields')
        for slot in slots:
            entry=value['evidence'][slot]
            if (set(entry)!={'quote_id','statement'} or entry['quote_id'] not in slots[slot]['properties']['quote_id']['enum']
                    or not isinstance(entry['statement'],str) or not entry['statement'].strip()):
                raise ValueError('Wrong evidence fields')
    except (ValueError,TypeError,KeyError):
        raise ModelOutputError('Four-source schema probe returned invalid structured output') from None


def reload_local_ollama(model):
    """Unload only the configured model; the following probe loads it again."""
    import httpx
    parsed=urlsplit(str(getattr(model,'inference_base_url',None) or getattr(model,'openai_api_base','')))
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
    parser.add_argument('--native-ollama',action='store_true',help='Probe the bounded Ollama-native report runtime')
    parser.add_argument('--output-dir',type=Path,default=Path('clinical_reports'))
    parser.add_argument('--diagnostic',type=Path,default=Path('eval_results/service_check/latest.json'))
    args=parser.parse_args()
    progress=lambda message:print(message,flush=True)
    try:
        with batch_lock(args.output_dir):
            from PineBioML.model.llm_factory import get_llm
            model=get_llm(temperature=0,max_tokens=2500,timeout_seconds=90,max_retries=0)
            if args.native_ollama:
                from PineBioML.model.ollama_report import native_report_model
                model=native_report_model(model)
                progress('Runtime profile: '+json.dumps(model.runtime_profile()))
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
