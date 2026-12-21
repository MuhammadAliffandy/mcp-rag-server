"""Compare GGUF weights and prompt settings before moving validated report work."""
import hashlib
import json
import re
import shlex
from urllib.parse import urlsplit


def model_parameters(value):
    if isinstance(value,dict):return value
    result={}
    for line in (value or '').splitlines():
        parts=line.strip().split(None,1)
        if not parts:continue
        if len(parts)<2:raise ValueError('Unreadable model parameter')
        key,raw=parts
        try:parsed=json.loads(raw)
        except ValueError:parsed=' '.join(shlex.split(raw))
        if key=='stop':result.setdefault(key,[]).append(parsed)
        elif key in result:raise ValueError('Unexpected repeated model parameter')
        else:result[key]=parsed
    return result


def model_identity(metadata):
    if re.search(r'^\s*(?:ADAPTER|MESSAGE)\s',metadata.get('modelfile',''),re.M|re.I):
        raise ValueError('Adapter/few-shot models require an explicit migration; automatic plain-GGUF migration refused')
    match=re.search(r'^FROM\s+(.+)$',metadata.get('modelfile',''),re.M)
    digest=re.search(r'sha256[:-]([0-9a-f]{64})',match.group(1),re.I) if match else None
    if digest is None:raise ValueError('Model GGUF digest is unavailable; checkpoint migration refused')
    return dict(gguf_sha256=digest[1].lower(),template=metadata.get('template') or '',
                system=metadata.get('system') or '',parameters=model_parameters(metadata.get('parameters')))


def bind_verified_endpoint(model,endpoint,reference_metadata,target_metadata,server_version=None):
    from copy import copy
    parsed=urlsplit(endpoint)
    if parsed.scheme!='http' or parsed.hostname not in {'127.0.0.1','localhost','::1'} or parsed.username or parsed.password:
        raise ValueError('Private runtime endpoint must be local loopback')
    before=model_identity(reference_metadata);after=model_identity(target_metadata)
    if before!=after:raise ValueError('Model weights/template/system/parameters differ; checkpoint migration refused')
    result=copy(model)
    result.inference_base_url=endpoint.rstrip('/')
    result.endpoint_identity_sha256=hashlib.sha256(json.dumps(before,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    result.inference_server_version=server_version
    return result
