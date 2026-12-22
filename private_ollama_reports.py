"""Rootless, GPU-pinned Ollama runtime with verified weights and report resume."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time

import httpx

from batch_clinical_reports import FAILURES, atomic_json, batch_lock, export_pair, load_retry_manifest
from check_report_service import check_service
from PineBioML.clinical import ClinicalDataset
from PineBioML.model.llm_factory import get_llm
from PineBioML.model.ollama_identity import model_identity, bind_verified_endpoint
from PineBioML.model.ollama_report import native_report_model
from PineBioML.report.clinical_report import ModelOutputError, QUESTIONS, export_docx, generate_report
from resume_failed_reports import loaded_code_info, supervise

VERSION='0.40.25'
PRIVATE_CONTEXT = 32768
ARCHIVE_SHA256='48dae470e2cf4a5d42d36dcf8a9364facef4bd277bf2a7a5e7518a9991d4ef99'
ARCHIVE_URL=f'https://github.com/ollama/ollama/releases/download/v{VERSION}/ollama-linux-amd64.tar.zst'


def log(message):print(message,flush=True)


def file_sha(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):checksum.update(chunk)
    return checksum.hexdigest()


def download_portable(archive,max_attempts=8,sleeper=time.sleep):
    """Retain interrupted bytes, validate Range replies and verify before install."""
    partial=archive.with_suffix(archive.suffix+'.part')
    if partial.is_file() and file_sha(partial)==ARCHIVE_SHA256:
        log('Completed partial archive verified; reusing it without downloading.')
        partial.replace(archive);return
    for attempt in range(1,max_attempts+1):
        offset=partial.stat().st_size if partial.is_file() else 0
        headers={'Accept-Encoding':'identity','Cache-Control':'no-cache'}
        if offset:headers['Range']=f'bytes={offset}-'
        log(f'Portable download attempt {attempt}/{max_attempts}; saved {offset//1024**2} MiB.')
        try:
            timeout=httpx.Timeout(300,connect=30,write=30,pool=30)
            with httpx.Client(follow_redirects=True,timeout=timeout) as client,client.stream('GET',ARCHIVE_URL,headers=headers) as response:
                if response.status_code==416 and partial.is_file() and file_sha(partial)==ARCHIVE_SHA256:
                    partial.replace(archive);log('Completed archive verified after interrupted connection.');return
                response.raise_for_status()
                total=None
                if response.status_code==206:
                    span=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                    if not span or int(span[1])!=offset or not offset<=int(span[2])<int(span[3]):
                        raise RuntimeError('Invalid download Content-Range; saved partial retained')
                    total=int(span[3]);mode='ab'
                elif response.status_code==200:
                    if offset:log('Server did not accept Range; restarting this response without appending duplicate bytes.')
                    offset=0;mode='wb'
                    if response.headers.get('Content-Length'):total=int(response.headers['Content-Length'])
                else:raise RuntimeError('Unexpected download status; saved partial retained')
                if response.headers.get('Content-Encoding','identity').lower() not in {'','identity'}:
                    raise RuntimeError('Encoded archive response cannot be resumed safely')
                written=offset;reported=offset;last_report=time.monotonic()
                with partial.open(mode) as output:
                    for chunk in response.iter_bytes(1024*1024):
                        output.write(chunk);written+=len(chunk)
                        if written-reported>=128*1024**2 or time.monotonic()-last_report>=20:
                            log(f'Portable download: {written//1024**2} MiB');reported=written;last_report=time.monotonic()
                if total is not None and written!=total:
                    raise httpx.RemoteProtocolError('Incomplete archive response')
            break
        except (httpx.TransportError,httpx.HTTPStatusError) as error:
            if isinstance(error,httpx.HTTPStatusError) and error.response.status_code not in {408,429,500,502,503,504}:raise
            saved=partial.stat().st_size if partial.is_file() else 0
            if attempt==max_attempts:
                raise RuntimeError(f'Archive download stopped after {attempt} attempts; {saved//1024**2} MiB retained. Rerun the same launcher to resume.') from error
            delay=min(2**attempt,30)
            log(f'Portable download interrupted ({type(error).__name__}); {saved//1024**2} MiB retained; retry in {delay}s.')
            sleeper(delay)
    if file_sha(partial)!=ARCHIVE_SHA256:
        partial.replace(partial.with_suffix(partial.suffix+'.invalid'))
        raise RuntimeError('Official archive checksum mismatch; rejected file kept as .part.invalid; refusing to execute it')
    partial.replace(archive)
    log('Portable archive download complete; official checksum verified.')


def extract_members(archive,destination):
    """Keep archive files and link targets inside the private distribution folder."""
    destination=Path(destination).resolve()
    for member in archive:
        target=(destination/member.name).resolve()
        if not target.is_relative_to(destination) or member.isdev() or member.isfifo():
            raise ValueError('Unsafe portable archive member')
        if member.issym() or member.islnk():
            parent=target.parent if member.issym() else destination
            if not (parent/member.linkname).resolve().is_relative_to(destination):
                raise ValueError('Unsafe portable archive link')
        member.mode &= 0o777
        archive.extract(member,path=destination,set_attrs=True,numeric_owner=False)


def install_portable(runtime):
    destination=runtime/f'ollama-{VERSION}';binary=destination/'bin/ollama'
    marker=destination/'verified_release.json'
    if binary.is_file() and marker.is_file() and json.loads(marker.read_text()).get('sha256')==ARCHIVE_SHA256:
        log(f'Reusing verified private Ollama {VERSION}.');return binary
    if shutil.disk_usage(runtime).free<16*1024**3:raise RuntimeError('At least 16 GiB free disk is required for the private runtime/model cache')
    archive=runtime/f'ollama-{VERSION}-linux-amd64.tar.zst'
    if not archive.is_file() or file_sha(archive)!=ARCHIVE_SHA256:
        log(f'Downloading official Ollama {VERSION} Linux AMD64 package (about 1.64 GB).')
        download_portable(archive)
    try:import zstandard
    except ImportError:
        log('Installing required zstandard decompressor into the active Python environment.')
        subprocess.run([sys.executable,'-m','pip','install','zstandard==0.25.0'],check=True)
        import zstandard
    destination.mkdir(parents=True,exist_ok=True)
    log('Extracting verified portable package into the project runtime folder.')
    with archive.open('rb') as source,zstandard.ZstdDecompressor().stream_reader(source) as reader:
        with tarfile.open(fileobj=reader,mode='r|') as bundle:extract_members(bundle,destination)
    if not binary.is_file():raise RuntimeError('Portable archive has no bin/ollama')
    atomic_json(marker,dict(version=VERSION,sha256=ARCHIVE_SHA256,source=ARCHIVE_URL))
    return binary


def gpu_device(index):
    result=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu',
                           '--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10)
    for line in result.stdout.splitlines():
        parts=[p.strip() for p in line.split(',')]
        if len(parts)==4 and parts[0]==str(index):
            if int(parts[2])<24*1024:raise RuntimeError(f'Authorized GPU {index} has less than 24 GiB free; no other GPU will be used')
            return dict(index=index,uuid=parts[1],free_mib=int(parts[2]),utilization=int(parts[3]))
    raise RuntimeError('Authorized GPU was not found')


def native_root(model):return str(model.openai_api_base).rstrip('/').removesuffix('/v1')


def show_model(client,base,name):
    response=client.post(base+'/api/show',json={'model':name});response.raise_for_status()
    return response.json()


def reference_model(client,base,name,cache):
    stored=json.loads(cache.read_text()) if cache.is_file() else None
    if stored and (stored.get('model')!=name or stored.get('endpoint')!=base):
        raise RuntimeError('Cached reference belongs to a different endpoint/model')
    try:
        result=show_model(client,base,name)
    except httpx.HTTPError:
        if not stored:raise
        result=stored['metadata']
        log('Original API unavailable; using the previously verified private reference metadata.')
    signature=hashlib.sha256(json.dumps(model_identity(result),sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    if stored and stored.get('identity_sha256')!=signature:
        raise RuntimeError('Reference model identity changed; automatic migration stopped')
    atomic_json(cache,dict(model=name,endpoint=base,metadata=result,identity_sha256=signature))
    return result


def prepare_model(client,base,name,reference,runtime):
    identity=model_identity(reference)
    expected=identity['gguf_sha256'];blob=runtime/'models/blobs'/('sha256-'+expected)
    response=client.post(base+'/api/show',json={'model':name})
    if response.status_code==200 and model_identity(response.json())==identity and blob.is_file() and file_sha(blob)==expected:
        log('Private model already matches the reference weights and prompt configuration.');return response.json()
    match=re.search(r'^FROM\s+(.+)$',reference['modelfile'],re.M)
    path=Path(match[1].strip().strip('"'))
    if not blob.is_file():
        if path.is_absolute() and path.name=='sha256-'+expected and os.access(path,os.R_OK):
            log('Copying readable reference GGUF into the private model cache; no network model download.')
            blob.parent.mkdir(parents=True,exist_ok=True)
            temporary=blob.with_suffix('.part');shutil.copyfile(path,temporary)
            if file_sha(temporary)!=expected:raise RuntimeError('Reference GGUF checksum mismatch')
            temporary.replace(blob)
        else:
            if name not in {'llama3.1','llama3.1:latest','llama3.1:8b'}:
                raise RuntimeError('Reference weights are unreadable and model name is not an approved public Llama tag')
            log('Reference GGUF is not readable; pulling the public Llama model into the private cache (several GB).')
            last_status=None;last_bytes=0;last_report=time.monotonic()
            with client.stream('POST',base+'/api/pull',json=dict(model=name,stream=True)) as pull:
                pull.raise_for_status()
                for line in pull.iter_lines():
                    if not line:continue
                    event=json.loads(line)
                    if event.get('error'):raise RuntimeError('Public model pull failed; private server log retained')
                    status=event.get('status','');completed=event.get('completed',0)
                    if status!=last_status or completed-last_bytes>=128*1024**2 or time.monotonic()-last_report>=20:
                        log('Model pull: '+json.dumps(dict(status=status,completed_mib=completed//1024**2)))
                        last_status=status;last_bytes=completed;last_report=time.monotonic()
            pulled=show_model(client,base,name)
            if model_identity(pulled)['gguf_sha256']!=expected:
                raise RuntimeError('Public tag has different GGUF weights; existing checkpoints will not be migrated')
    if not blob.is_file() or file_sha(blob)!=expected:raise RuntimeError('Private GGUF verification failed')
    log('Importing the same verified GGUF with the original template, system prompt and stop parameters.')
    response=client.post(base+'/api/create',json=dict(model=name,files={'model.gguf':'sha256:'+expected},
                        template=identity['template'],system=identity['system'],parameters=identity['parameters'],
                        license=reference.get('license') or '',stream=False))
    response.raise_for_status()
    if response.json().get('status')!='success':raise RuntimeError('Private model import did not finish')
    actual=show_model(client,base,name)
    if model_identity(actual)!=identity:raise RuntimeError('Imported model identity differs; report generation blocked')
    return actual


def run_canary(patient_id, output_dir, model):
    """Resume one failed patient from a copy and export only a complete report."""
    entered_date = '2026-02-11'
    output = Path(output_dir)
    dataset = ClinicalDataset()
    manifest = load_retry_manifest(output / 'batch_manifest.json', entered_date,
                                   range(1, dataset.patient_count + 1), file_sha(dataset.path))
    if not 1 <= patient_id <= dataset.patient_count:
        raise ValueError('Canary patient is outside the anonymous batch range')
    if manifest['patients'][patient_id - 1]['status'] not in FAILURES:
        raise ValueError('Choose a failed patient from the saved batch for the canary')

    checkpoint_name = f'Patient_{patient_id}_entered_{entered_date}_checkpoint.json'
    original = output / checkpoint_name
    if not original.is_file():
        raise ValueError('This canary requires a saved checkpoint for the selected patient')
    canary_dir = Path(tempfile.mkdtemp(prefix=f'patient_{patient_id}_canary_', dir=output))
    checkpoint = canary_dir / checkpoint_name
    shutil.copyfile(original, checkpoint)
    checkpoint.chmod(0o600)
    log(f'CANARY START patient {patient_id}, commit {loaded_code_info()["git_commit"]}. Output: {canary_dir}')

    def canary_progress(message):
        log(message)
        marker = 'private truncated-output diagnostic saved: '
        if ': ' + marker not in message:
            return
        path = Path(message.split(marker, 1)[1])
        try:
            record = json.loads(path.read_text())
            content = record['rejected_partial_response']
            if not isinstance(content, str):
                return
        except (OSError, ValueError, KeyError, TypeError):
            return
        details = dict(characters=len(content), trailing_whitespace=len(content) - len(content.rstrip()))
        try:
            details['complete_json_object'] = isinstance(json.loads(content), dict)
        except json.JSONDecodeError as error:
            details.update(complete_json_object=False, invalid_json_offset=error.pos, json_error=error.msg)
        log('CANARY OUTPUT LIMIT: ' + json.dumps(details))

    try:
        report = generate_report(patient_id, entered_date, llm=model, dataset=dataset, progress=canary_progress,
                                 checkpoint_path=checkpoint, resume=True)
    except ModelOutputError as error:
        log(f'CANARY FAILED: {error}')
        return {'status': 'CANARY_FAILED'}
    header = report['header']
    if (header['patient_id'] != patient_id or header['entered_date'] != entered_date.replace('-', '/')
            or list(report['blocks']) != list(QUESTIONS)):
        raise ValueError('Canary report identity or question structure mismatch')
    stem = f'Patient_{patient_id}_{header["index_date"].replace("/", "-")}'
    word, _ = export_pair(report, canary_dir, stem, export_docx)
    log(f'CANARY COMPLETE. Word report: {word}. Clinical review pending.')
    return {'status': 'COMPLETE'}


def run_private(gpu,port=11435,runtime_dir='runtime_ollama',output_dir='clinical_reports',canary_patient=None,
                repair_q44=False, acceptance_plan=None, acceptance_full=False, clinical_acceptance=None):
    if platform.system()!='Linux' or platform.machine() not in {'x86_64','amd64'}:
        raise ValueError('Portable runtime requires Linux x86_64 on the DGX')
    if type(gpu) is not int or gpu<0 or not 1024<=port<=65535:raise ValueError('Invalid GPU or unprivileged port')
    runtime=Path(runtime_dir).resolve();runtime.mkdir(parents=True,exist_ok=True,mode=0o700)
    saved=json.loads((Path(output_dir)/'batch_manifest.json').read_text())
    if saved.get('entered_date')!='2026-02-11':raise ValueError('Private recovery requires the saved 2026-02-11 batch')
    configured=get_llm(temperature=0,max_tokens=2500,timeout_seconds=300,max_retries=0)
    model=native_report_model(configured);reference_base=native_root(model)
    if saved.get('model_name')!=model.model_name:raise ValueError('Configured model differs from the saved batch')
    if reference_base.rstrip('/')==f'http://127.0.0.1:{port}':raise ValueError('Private port must differ from the existing service')
    with socket.socket() as check:check.bind(('127.0.0.1',port))
    selected=gpu_device(gpu);log('Authorized GPU: '+json.dumps(selected))
    with httpx.Client(timeout=30) as client:reference=reference_model(client,reference_base,model.model_name,runtime/'reference_model.json')
    model_identity(reference)  # Validate reference metadata before downloading/installing.
    binary=install_portable(runtime)
    selected=gpu_device(gpu)
    environment=os.environ.copy()
    for key in list(environment):
        if key.startswith('OLLAMA_') or any(word in key.upper() for word in ['API_KEY','TOKEN','PASSWORD','SECRET']):environment.pop(key)
    environment.update(OLLAMA_HOST=f'127.0.0.1:{port}',OLLAMA_MODELS=str(runtime/'models'),
                       CUDA_VISIBLE_DEVICES=selected['uuid'],OLLAMA_NUM_PARALLEL='1',
                       OLLAMA_MAX_LOADED_MODELS='1',OLLAMA_CONTEXT_LENGTH=str(PRIVATE_CONTEXT),OLLAMA_DEBUG='false',
                       OLLAMA_KEEP_ALIVE='30m',OLLAMA_LOAD_TIMEOUT='5m',OLLAMA_DEBUG_LOG_REQUESTS='false',
                       OLLAMA_NO_CLOUD='true')
    bundled_lib=str(binary.parent.parent/'lib/ollama')
    environment['LD_LIBRARY_PATH']=bundled_lib+(':'+environment['LD_LIBRARY_PATH'] if environment.get('LD_LIBRARY_PATH') else '')
    base=f'http://127.0.0.1:{port}';server_log=runtime/'server.log'
    log(f'Starting private Ollama on {base}, GPU {gpu}; server log: {server_log}')
    output=os.fdopen(os.open(server_log,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600),'ab',buffering=0)
    try:
        process=subprocess.Popen([str(binary),'serve'],env=environment,cwd=binary.parent.parent,
                                 stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
    except Exception:
        output.close();raise
    try:
        atomic_json(runtime/'server_state.json',dict(pid=process.pid,port=port,gpu=selected,version=VERSION))
        deadline=time.monotonic()+90
        with httpx.Client(timeout=2,trust_env=False) as client:
            while True:
                if process.poll() is not None:raise RuntimeError('Private server exited; inspect runtime_ollama/server.log')
                try:
                    response=client.get(base+'/api/version')
                    if response.status_code==200:
                        if response.json().get('version')!=VERSION:raise RuntimeError('Unexpected private server version')
                        break
                except httpx.TransportError:pass
                if time.monotonic()>deadline:raise RuntimeError('Private server startup timed out')
                time.sleep(1)
        with httpx.Client(timeout=httpx.Timeout(900,connect=10),trust_env=False) as client:
            actual=prepare_model(client,base,model.model_name,reference,runtime)
            version=client.get(base+'/api/version').json()['version']
        model=bind_verified_endpoint(model,base+'/v1',reference,actual,version)
        model.fixed_context = PRIVATE_CONTEXT
        if not model.uses_server_context_guard():
            raise RuntimeError('The private server version must support untruncated fixed-context chat')
        atomic_json(runtime/'identity_proof.json',dict(model=model.model_name,reference_endpoint=reference_base,
                    private_endpoint=base,model_identity_sha256=model.endpoint_identity_sha256,version=version,gpu=selected))
        log(f'Model identity verified. Fixed native context {PRIVATE_CONTEXT} across probes and reports. Starting synthetic probes.')
        gpu_device(gpu)
        if process.poll() is not None:raise RuntimeError('Private server stopped before readiness checks')
        health=check_service(model,recover=False,progress=log)
        atomic_json(runtime/'health_check.json',health)
        if health['status']!='PASS':raise RuntimeError('Private service probe failed; no patient batch started')
        with httpx.Client(timeout=10,trust_env=False) as client:
            loaded=client.get(base+'/api/ps').json().get('models',[])
        if not any((m.get('size_vram') or 0)>0 for m in loaded):
            raise RuntimeError('Private model did not use GPU; refusing an unintended CPU batch')
        if canary_patient is not None:
            return run_canary(canary_patient, output_dir, model)
        if repair_q44:
            from repair_q44_rag import run_repair
            return run_repair(output_dir, model, progress=log)
        if acceptance_plan is not None or clinical_acceptance is not None:
            from repair_clinical_acceptance import run_acceptance
            return run_acceptance(output_dir, model, acceptance_plan,
                                  full=acceptance_full or clinical_acceptance == 'full', progress=log,
                                  revise_draft=clinical_acceptance == 'revise-draft')
        return supervise(output_dir=output_dir,model=model,progress=log)
    finally:
        log('Stopping only the private server created by this job; checkpoints, cache and logs retained.')
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                process.wait(timeout=10)
        output.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,required=True,help='GPU explicitly allocated to this project')
    parser.add_argument('--port',type=int,default=11435)
    parser.add_argument('--runtime-dir',default='runtime_ollama')
    parser.add_argument('--output-dir',default='clinical_reports')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--canary-patient', type=int,
                       help='Resume one failed patient from a checkpoint copy and write to a separate directory')
    modes.add_argument('--repair-q44', action='store_true',
                       help='Use DGX RAG to repair the 42 audited Q4.4 blocks and export a separate 62-report ZIP')
    modes.add_argument('--acceptance-plan', type=Path,
                       help='Use RAG to regenerate only the blocks in an audited acceptance plan, starting with its pilot')
    modes.add_argument('--clinical-acceptance', choices=('pilot', 'full', 'revise-draft'),
                       help='Derive the repair plan from the audited reports on this DGX and generate a review draft')
    parser.add_argument('--acceptance-full', action='store_true',
                        help='Continue from the verified acceptance pilot to the full review draft')
    args=parser.parse_args()
    if args.acceptance_full and args.acceptance_plan is None:
        parser.error('--acceptance-full requires --acceptance-plan')
    try:
        with batch_lock(args.output_dir):result=run_private(**vars(args))
    except Exception as error:
        detail=str(error) if type(error) in {RuntimeError,ValueError} else ''
        if isinstance(error,httpx.HTTPStatusError):detail=f'HTTP {error.response.status_code} from {error.request.url.host}'
        try:
            record=dict(error_type=type(error).__name__,message=str(error)[:3000])
            if isinstance(error,httpx.HTTPStatusError):
                record.update(http_status=error.response.status_code,backend_body=error.response.text[:8000])
            atomic_json(Path(args.runtime_dir)/'bootstrap_error.json',record)
        except (OSError,ValueError,TypeError):pass
        log(f'PRIVATE RUNTIME STOPPED: {type(error).__name__}: {detail}')
        log('Private diagnostics: '+str(Path(args.runtime_dir)/'bootstrap_error.json')+' and '+str(Path(args.runtime_dir)/'server.log'))
        raise SystemExit(2)
    raise SystemExit(0 if result['status']=='COMPLETE' else 1)


if __name__=='__main__':main()
