"""Opt-in report transport with bounded Ollama-native context and prefill batch."""
import copy
import math
import os
from types import SimpleNamespace

import httpx


class NativeOllamaReportModel:
    def __init__(self,configured_model,num_ctx=32768,num_batch=128):
        if type(num_ctx) is not int or not 4096<=num_ctx<=65536:raise ValueError('Context must be 4096..65536')
        if type(num_batch) is not int or not 1<=num_batch<=512:raise ValueError('Prompt batch must be 1..512')
        for key in ['model_name','openai_api_base','temperature','max_tokens','openai_api_key']:
            setattr(self,key,getattr(configured_model,key,None))
        self.previous_client_type=type(configured_model).__module__+'.'+type(configured_model).__qualname__
        self.inference_base_url=self.openai_api_base
        self.timeout=getattr(configured_model,'request_timeout',300)
        self.num_ctx=num_ctx;self.num_batch=num_batch;self.response_format=None

    def bind(self,**kwargs):
        if set(kwargs)-{'response_format','max_tokens'}:raise ValueError('Unsupported native report binding')
        result=copy.copy(self)
        result.response_format=kwargs.get('response_format',self.response_format)
        if 'max_tokens' in kwargs:
            limit=kwargs['max_tokens']
            if type(limit) is not int or not 1<=limit<=8192:raise ValueError('Invalid native output budget')
            result.max_tokens=limit
        return result

    def invoke(self,messages):
        if str(self.inference_base_url)!=str(self.openai_api_base):self.runtime_profile()
        wire=[]
        for role,content in messages:
            role={'human':'user','ai':'assistant'}.get(role,role)
            if role not in {'system','user','assistant'} or not isinstance(content,str):raise ValueError('Invalid native report message')
            wire.append(dict(role=role,content=content))
        fixed = getattr(self, 'fixed_context', None)
        if fixed is not None and (type(fixed) is not int or not self.num_ctx <= fixed <= 65536):
            raise ValueError('Invalid fixed native context')
        server_guard = self.uses_server_context_guard()
        if server_guard:
            context = fixed
        else:
            # Older endpoints use a conservative byte bound with room for the
            # chat template and the entire output budget.
            required = sum(len(m['content'].encode('utf-8')) for m in wire) + (self.max_tokens or 2500) + 512
            context = fixed if fixed is not None else max(self.num_ctx, math.ceil(required / 4096) * 4096)
            if context > 65536 or required > context:
                from PineBioML.report.clinical_report import ModelOutputError
                raise ModelOutputError('Report request exceeds the bounded native context; no request sent')
        options=dict(num_ctx=context,num_batch=self.num_batch,num_predict=self.max_tokens or 2500,
                     temperature=self.temperature if self.temperature is not None else 0)
        payload=dict(model=self.model_name,messages=wire,stream=False,options=options)
        if server_guard:
            # The verified Ollama release tokenizes the actual rendered input.
            # Preserve both messages, and let generation stop before context shift.
            payload.update(truncate=False, shift=False)
        if self.response_format:
            if self.response_format.get('type')=='json_schema':
                payload['format']=self.response_format['json_schema']['schema']
            elif self.response_format.get('type')=='json_object':payload['format']='json'
            else:raise ValueError('Unsupported native response format')
        endpoint=str(self.inference_base_url).rstrip('/').removesuffix('/v1')+'/api/chat'
        with httpx.Client(timeout=self.timeout, trust_env=not server_guard) as client:
            response=client.post(endpoint,json=payload)
            response.raise_for_status()
            data=response.json()
        if data.get('error') or not isinstance(data.get('message',{}).get('content'),str):
            from PineBioML.report.clinical_report import ModelServiceError
            error=ModelServiceError('Native Ollama returned an error or no assistant content')
            error.status_code=response.status_code;error.reason='invalid_native_response';error.body=data
            raise error
        metadata={key:data[key] for key in ['done_reason','prompt_eval_count','eval_count','load_duration','total_duration'] if key in data}
        metadata.update(request_context_tokens=context,request_prompt_batch=self.num_batch)
        return SimpleNamespace(content=data['message']['content'],response_metadata=metadata)

    def runtime_profile(self):
        profile=self.checkpoint_reference_profile()
        if str(self.inference_base_url)!=str(self.openai_api_base):
            if not getattr(self,'endpoint_identity_sha256',None):raise ValueError('Unverified inference endpoint')
            profile.update(inference_endpoint=self.inference_base_url,model_identity_sha256=self.endpoint_identity_sha256,
                           inference_server_version=getattr(self,'inference_server_version',None))
        if getattr(self,'fixed_context',None) is not None:
            profile.update(context_policy='fixed',context_tokens=self.fixed_context)
        if self.uses_server_context_guard():
            profile['prompt_overflow'] = 'backend_no_truncate_no_shift'
        return profile

    def uses_server_context_guard(self):
        # These chat flags are verified against the pinned private release.
        return (getattr(self, 'fixed_context', None) is not None
                and getattr(self, 'inference_server_version', None) == '0.40.25'
                and bool(getattr(self, 'endpoint_identity_sha256', None))
                and self.inference_base_url != self.openai_api_base)

    def checkpoint_reference_profile(self):
        return dict(transport='ollama_native',model=self.model_name,context_min=self.num_ctx,
                    context_max=65536,prompt_batch=self.num_batch,output_tokens=self.max_tokens)


def native_report_model(configured_model):
    if os.getenv('LLM_PROVIDER','openai').strip().lower()!='ollama':
        raise ValueError('Native report mode requires LLM_PROVIDER=ollama')
    return NativeOllamaReportModel(configured_model)
