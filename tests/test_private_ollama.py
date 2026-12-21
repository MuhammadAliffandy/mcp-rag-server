"""Rootless isolation, model identity gates and preserved checkpoint migration."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
from langchain_openai import ChatOpenAI
from PineBioML.clinical import ClinicalDataset, ROOT
from PineBioML.model.ollama_identity import model_identity, model_parameters, bind_verified_endpoint
from PineBioML.model.ollama_report import NativeOllamaReportModel
from PineBioML.report import clinical_report as reports
from PineBioML.report.checkpoints import digest, save_checkpoint
import private_ollama_reports as private
from tests.test_evidence_source_slots import four_sources


def metadata(digest='a'*64,path=None):
    return dict(modelfile='FROM '+str(path or '/root/models/blobs/sha256-'+digest),
                template='Software model template.',system='',parameters='stop "<|eot_id|>"\nstop "\\n"',license='Fixture.')


class PrivateRuntimeTests(unittest.TestCase):
    def setUp(self):
        patcher=patch('private_ollama_reports.log')
        patcher.start();self.addCleanup(patcher.stop)

    def test_canary_uses_a_checkpoint_copy_and_never_writes_the_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            workbook = output / 'fixture.xlsx'
            workbook.write_bytes(b'workbook fixture')
            manifest_path = output / 'batch_manifest.json'
            manifest = dict(schema_version='2026-12-15', entered_date='2026-02-11',
                            dataset_sha256=private.file_sha(workbook),
                            patients=[dict(patient_id=1, status='FAILED_VALIDATION')])
            manifest_path.write_text(json.dumps(manifest))
            original = output / 'Patient_1_entered_2026-02-11_checkpoint.json'
            original.write_bytes(b'checkpoint fixture')
            diagnostic = output / 'output_truncated_fixture.json'
            diagnostic.write_text(json.dumps(dict(rejected_partial_response='{"answer":"PRIVATE_FIXTURE')))
            dataset = SimpleNamespace(path=workbook, patient_count=1)
            model = object()

            def generate(pid, entered_date, **options):
                copy_path = options['checkpoint_path']
                self.assertNotEqual(copy_path.parent, output)
                self.assertEqual(copy_path.read_bytes(), original.read_bytes())
                self.assertEqual(copy_path.stat().st_mode & 0o777, 0o600)
                self.assertIs(options['llm'], model)
                self.assertTrue(options['resume'])
                copy_path.write_bytes(b'new checkpoint fixture')
                options['progress'](f'Q4.4: private truncated-output diagnostic saved: {diagnostic}')
                raise reports.ModelOutputError('Q4.4: output limit')

            with patch.object(private, 'ClinicalDataset', return_value=dataset), \
                 patch.object(private, 'generate_report', side_effect=generate), \
                 patch.object(private, 'export_pair') as export, patch.object(private, 'log') as logs:
                self.assertEqual(private.run_canary(1, output, model), {'status': 'CANARY_FAILED'})
            export.assert_not_called()
            self.assertEqual(original.read_bytes(), b'checkpoint fixture')
            self.assertEqual(json.loads(manifest_path.read_text()), manifest)
            output_log = '\n'.join(call.args[0] for call in logs.call_args_list)
            self.assertIn('CANARY OUTPUT LIMIT:', output_log)
            self.assertIn('Unterminated string', output_log)
            self.assertNotIn('PRIVATE_FIXTURE', output_log)

    def test_complete_canary_exports_only_to_its_temporary_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest = output / 'batch_manifest.json'
            original = output / 'Patient_13_entered_2026-02-11_checkpoint.json'
            manifest.write_bytes(b'main manifest fixture')
            original.write_bytes(b'main checkpoint fixture')
            patients = [dict(status='SUCCESS')] * 12 + [dict(status='FAILED_VALIDATION')]
            dataset = SimpleNamespace(path=original, patient_count=13)
            report = dict(header=dict(patient_id=13, entered_date='2026/02/11', index_date='2025/12/04'),
                          blocks={question: {} for question in reports.QUESTIONS})
            with patch.object(private, 'ClinicalDataset', return_value=dataset), \
                 patch.object(private, 'load_retry_manifest', return_value=dict(patients=patients)), \
                 patch.object(private, 'generate_report', return_value=report), \
                 patch.object(private, 'export_docx', side_effect=lambda _, path: path.write_bytes(b'Word fixture')):
                self.assertEqual(private.run_canary(13, output, object()), {'status': 'COMPLETE'})
            word, = output.glob('patient_13_canary_*/Patient_13_*.docx')
            self.assertEqual(json.loads(word.with_suffix('.json').read_text()), report)
            self.assertEqual(manifest.read_bytes(), b'main manifest fixture')
            self.assertEqual(original.read_bytes(), b'main checkpoint fixture')

    def base(self):
        return ChatOpenAI(model='llama3.1',api_key='ollama',base_url='http://reference.invalid/v1',
                          temperature=0,max_tokens=2500,max_retries=0,timeout=300)

    def download_fixture(self,handler,initial=b'',contents=b'archive fixture',attempts=8):
        real_client=httpx.Client;requests=[]
        def handle(request):requests.append(request);return handler(request,len(requests))
        def client(*args,**kwargs):
            return real_client(*args,**kwargs,transport=httpx.MockTransport(handle))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'release.tar.zst';partial=path.with_suffix('.zst.part')
            if initial:partial.write_bytes(initial)
            with patch('private_ollama_reports.httpx.Client',side_effect=client),\
                 patch('private_ollama_reports.ARCHIVE_SHA256',hashlib.sha256(contents).hexdigest()),\
                 patch('private_ollama_reports.time.sleep') as sleeper:
                private.download_portable(path,max_attempts=attempts,sleeper=sleeper)
            self.assertEqual(path.read_bytes(),contents)
            self.assertFalse(partial.exists())
        return requests

    def test_download_resumes_existing_partial_and_retries_transient_status(self):
        contents=b'archive fixture'
        def handler(request,attempt):
            self.assertEqual(request.headers['Range'],'bytes=7-')
            self.assertEqual(request.headers['Accept-Encoding'],'identity')
            if attempt==1:return httpx.Response(503)
            return httpx.Response(206,headers={'Content-Range':f'bytes 7-{len(contents)-1}/{len(contents)}'},content=contents[7:])
        self.assertEqual(len(self.download_fixture(handler,initial=contents[:7])),2)

    def test_download_retries_timeout_from_actual_saved_offset(self):
        contents=b'a'*(1024*1024)+b'end'
        class Interrupted(httpx.SyncByteStream):
            def __iter__(self):
                yield contents[:-3]
                raise httpx.ReadTimeout('Synthetic inactivity')
        def handler(request,attempt):
            if attempt==1:return httpx.Response(200,stream=Interrupted())
            self.assertEqual(request.headers['Range'],f'bytes={len(contents)-3}-')
            return httpx.Response(206,headers={'Content-Range':f'bytes {len(contents)-3}-{len(contents)-1}/{len(contents)}'},content=b'end')
        self.assertEqual(len(self.download_fixture(handler,contents=contents)),2)

    def test_download_range_ignored_restarts_without_duplicating_bytes(self):
        self.download_fixture(lambda r,n:httpx.Response(200,content=b'archive fixture'),initial=b'archive')

    def test_download_completed_partial_needs_no_network(self):
        def handler(request,attempt):raise AssertionError('Complete partial must be verified and reused')
        self.assertEqual(self.download_fixture(handler,initial=b'archive fixture'),[])

    def test_download_bad_range_keeps_original_partial(self):
        real_client=httpx.Client
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'release';partial=path.with_suffix('.part');partial.write_bytes(b'saved')
            def client(*args,**kwargs):
                return real_client(transport=httpx.MockTransport(lambda r:httpx.Response(206,headers={'Content-Range':'bytes 0-2/3'},content=b'bad')))
            with patch('private_ollama_reports.httpx.Client',side_effect=client),self.assertRaisesRegex(RuntimeError,'Content-Range'):
                private.download_portable(path)
            self.assertEqual(partial.read_bytes(),b'saved');self.assertFalse(path.exists())

    def test_download_retry_budget_preserves_bytes_for_next_launch(self):
        real_client=httpx.Client
        def fail(request):raise httpx.ReadTimeout('Synthetic outage',request=request)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'release';partial=path.with_suffix('.part');partial.write_bytes(b'saved')
            with patch('private_ollama_reports.httpx.Client',side_effect=lambda **kw:real_client(transport=httpx.MockTransport(fail))),\
                 patch('private_ollama_reports.log') as logs,\
                 self.assertRaisesRegex(RuntimeError,'after 3 attempts'):
                private.download_portable(path,max_attempts=3,sleeper=lambda _:None)
            self.assertEqual(partial.read_bytes(),b'saved')
            self.assertEqual(sum('attempt ' in call.args[0] for call in logs.call_args_list),3)

    def test_download_checksum_mismatch_is_never_promoted_to_archive(self):
        real_client=httpx.Client
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'release'
            with patch('private_ollama_reports.httpx.Client',side_effect=lambda **kw:real_client(transport=httpx.MockTransport(lambda r:httpx.Response(200,content=b'corrupt')))),\
                 self.assertRaisesRegex(RuntimeError,'checksum mismatch'):
                private.download_portable(path)
            self.assertFalse(path.exists());self.assertEqual(path.with_suffix('.part.invalid').read_bytes(),b'corrupt')

    def test_identity_preserves_escaped_stop_tokens_and_rejects_changes(self):
        self.assertEqual(model_parameters('stop "\\n"\nstop "true"\nnum_ctx 32768'),
                         dict(stop=['\n','true'],num_ctx=32768))
        original=NativeOllamaReportModel(self.base());reference=metadata()
        isolated=bind_verified_endpoint(original,'http://127.0.0.1:11435/v1',reference,reference,private.VERSION)
        self.assertEqual(original.inference_base_url,original.openai_api_base)
        self.assertEqual(isolated.openai_api_base,original.openai_api_base)
        self.assertEqual(isolated.runtime_profile()['inference_endpoint'],'http://127.0.0.1:11435/v1')
        for field in ['modelfile','template','system','parameters']:
            changed=copy.deepcopy(reference)
            changed[field]=('FROM /blobs/sha256-'+'b'*64) if field=='modelfile' else changed[field]+' changed'
            with self.subTest(field=field),self.assertRaises(ValueError):
                bind_verified_endpoint(original,'http://127.0.0.1:11435/v1',reference,changed)
        with self.assertRaises(ValueError):bind_verified_endpoint(original,'http://remote.invalid',reference,reference)
        for directive in ['ADAPTER /private/adapter','MESSAGE user hidden conversation']:
            unsupported={**reference,'modelfile':reference['modelfile']+'\n'+directive}
            with self.assertRaises(ValueError):model_identity(unsupported)

    def test_archive_rejects_parent_traversal_and_external_symlink(self):
        for kind in ['parent','link']:
            data=io.BytesIO()
            with tarfile.open(fileobj=data,mode='w') as archive:
                entry=tarfile.TarInfo('../outside' if kind=='parent' else 'bin/link')
                if kind=='link':entry.type=tarfile.SYMTYPE;entry.linkname='../../outside'
                archive.addfile(entry)
            data.seek(0)
            with tempfile.TemporaryDirectory() as directory,tarfile.open(fileobj=data,mode='r:') as archive:
                with self.assertRaises(ValueError):private.extract_members(archive,directory)

    def test_archive_extracts_private_binary_and_strips_special_permissions(self):
        data=io.BytesIO()
        with tarfile.open(fileobj=data,mode='w') as archive:
            entry=tarfile.TarInfo('bin/ollama');entry.size=4;entry.mode=0o4755
            archive.addfile(entry,io.BytesIO(b'test'))
        data.seek(0)
        with tempfile.TemporaryDirectory() as directory,tarfile.open(fileobj=data,mode='r:') as archive:
            private.extract_members(archive,directory)
            path=Path(directory)/'bin/ollama'
            self.assertEqual(path.read_bytes(),b'test');self.assertEqual(path.stat().st_mode&0o7777,0o755)

    def test_gpu_binding_never_switches_to_another_unapproved_gpu(self):
        value=SimpleNamespace(stdout='3, GPU-three, 80000, 0\n7, GPU-seven, 80000, 0\n')
        with patch('private_ollama_reports.subprocess.run',return_value=value):
            self.assertEqual(private.gpu_device(3)['uuid'],'GPU-three')
        value.stdout='3, GPU-three, 1000, 100\n7, GPU-seven, 80000, 0\n'
        with patch('private_ollama_reports.subprocess.run',return_value=value),self.assertRaises(RuntimeError):
            private.gpu_device(3)

    def test_readable_reference_blob_is_copied_and_imported_without_pull(self):
        requests=[]
        with tempfile.TemporaryDirectory() as directory:
            runtime=Path(directory)/'private';runtime.mkdir()
            contents=b'Software GGUF fixture';checksum=hashlib.sha256(contents).hexdigest()
            source=Path(directory)/('sha256-'+checksum);source.write_bytes(contents)
            reference=metadata(checksum,source)
            def handler(request):
                requests.append(request)
                if request.url.path=='/api/create':return httpx.Response(200,json={'status':'success'})
                return httpx.Response(200 if len(requests)>1 else 404,json=reference)
            with httpx.Client(transport=httpx.MockTransport(handler)) as client:
                result=private.prepare_model(client,'http://private.invalid','llama3.1',reference,runtime)
            self.assertEqual(model_identity(result),model_identity(reference))
            self.assertEqual((runtime/'models/blobs'/('sha256-'+checksum)).read_bytes(),contents)
            self.assertFalse(any(r.url.path=='/api/pull' for r in requests))
            create=next(json.loads(r.content) for r in requests if r.url.path=='/api/create')
            self.assertEqual(create['parameters']['stop'],['<|eot_id|>','\n'])

    def test_different_public_weights_stop_before_import_or_report_generation(self):
        requests=[];reference=metadata();target=metadata('b'*64)
        def handler(request):
            requests.append(request)
            if request.url.path=='/api/pull':return httpx.Response(200,content=b'{"status":"success"}\n')
            return httpx.Response(404 if len(requests)==1 else 200,json=target)
        with tempfile.TemporaryDirectory() as directory,httpx.Client(transport=httpx.MockTransport(handler)) as client:
            with self.assertRaisesRegex(RuntimeError,'different GGUF'):
                private.prepare_model(client,'http://private.invalid','llama3.1',reference,Path(directory))
        self.assertFalse(any(r.url.path=='/api/create' for r in requests))

    def test_cached_reference_survives_original_service_outage(self):
        reference=metadata()
        with tempfile.TemporaryDirectory() as directory:
            cache=Path(directory)/'reference.json'
            with httpx.Client(transport=httpx.MockTransport(lambda r:httpx.Response(200,json=reference))) as client:
                private.reference_model(client,'http://old.invalid','llama3.1',cache)
            def offline(request):raise httpx.ConnectError('Original service is offline',request=request)
            with httpx.Client(transport=httpx.MockTransport(offline)) as client:
                restored=private.reference_model(client,'http://old.invalid','llama3.1',cache)
            self.assertEqual(model_identity(restored),model_identity(reference))
            changed=metadata('b'*64)
            with httpx.Client(transport=httpx.MockTransport(lambda r:httpx.Response(200,json=changed))) as client:
                with self.assertRaisesRegex(RuntimeError,'identity changed'):
                    private.reference_model(client,'http://old.invalid','llama3.1',cache)

    def test_rootless_launcher_uses_only_gpu3_and_stops_its_own_process(self):
        class Process:
            pid=12345
            stopped=False
            def poll(self):return 0 if self.stopped else None
            def terminate(self):self.stopped=True
            def wait(self,timeout):return 0
        process=Process();reference=metadata();real_client=httpx.Client
        configured=SimpleNamespace(model_name='llama3.1',openai_api_base='http://reference.invalid/v1',
                                   temperature=0,max_tokens=2500,openai_api_key=None,request_timeout=300)
        def handler(request):
            if request.url.path=='/api/version':return httpx.Response(200,json={'version':private.VERSION})
            if request.url.path=='/api/ps':return httpx.Response(200,json={'models':[{'size_vram':5*1024**3}]})
            return httpx.Response(200,json=reference)
        def client(*args,**kwargs):return real_client(transport=httpx.MockTransport(handler))
        gpu=dict(index=3,uuid='GPU-authorized-three',free_mib=80000,utilization=0)
        with tempfile.TemporaryDirectory() as directory,patch.multiple('private_ollama_reports.platform',system=lambda:'Linux',machine=lambda:'x86_64'),\
             patch('private_ollama_reports.get_llm',return_value=configured),patch.dict('os.environ',{'LLM_PROVIDER':'ollama','SOME_API_KEY':'SECRET','OLLAMA_KEEP_ALIVE':'0','OLLAMA_LOAD_TIMEOUT':'1s','OLLAMA_DEBUG_LOG_REQUESTS':'true','OLLAMA_LLM_LIBRARY':'unrelated'}),\
             patch('private_ollama_reports.socket.socket'),patch('private_ollama_reports.gpu_device',return_value=gpu),\
             patch('private_ollama_reports.install_portable',return_value=Path(directory)/'dist/bin/ollama'),\
             patch('private_ollama_reports.prepare_model',return_value=reference),patch('private_ollama_reports.httpx.Client',side_effect=client),\
             patch('private_ollama_reports.subprocess.Popen',return_value=process) as popen,\
             patch('private_ollama_reports.check_service',return_value={'status':'PASS'}) as health,\
             patch('private_ollama_reports.supervise',return_value={'status':'COMPLETE'}) as supervisor:
            (Path(directory)/'batch_manifest.json').write_text(json.dumps(dict(entered_date='2026-02-11',model_name='llama3.1')))
            result=private.run_private(3,runtime_dir=directory,output_dir=directory)
            self.assertEqual(result['status'],'COMPLETE')
            environment=popen.call_args.kwargs['env']
            self.assertEqual(environment['CUDA_VISIBLE_DEVICES'],'GPU-authorized-three')
            self.assertEqual(environment['OLLAMA_HOST'],'127.0.0.1:11435')
            self.assertEqual(environment['OLLAMA_NUM_PARALLEL'],'1')
            self.assertEqual(environment['OLLAMA_CONTEXT_LENGTH'],'32768')
            self.assertEqual(environment['OLLAMA_KEEP_ALIVE'],'30m')
            self.assertEqual(environment['OLLAMA_LOAD_TIMEOUT'],'5m')
            self.assertEqual(environment['OLLAMA_DEBUG_LOG_REQUESTS'],'false')
            self.assertNotIn('OLLAMA_LLM_LIBRARY',environment)
            self.assertNotIn('SOME_API_KEY',environment)
            model=supervisor.call_args.kwargs['model']
            self.assertEqual(model.fixed_context,32768)
            self.assertEqual(model.inference_base_url,'http://127.0.0.1:11435/v1')
            self.assertEqual(model.openai_api_base,'http://reference.invalid/v1')
            self.assertTrue(process.stopped)
            self.assertEqual(health.call_args.args[0].inference_base_url,model.inference_base_url)
            process.stopped=False;supervisor.side_effect=RuntimeError('Synthetic batch failure')
            with self.assertRaisesRegex(RuntimeError,'Synthetic batch failure'):
                private.run_private(3,runtime_dir=directory,output_dir=directory)
            self.assertTrue(process.stopped)

    def test_verified_private_endpoint_reuses_the_7b_native_checkpoint(self):
        base=self.base();native=NativeOllamaReportModel(base);reference=metadata()
        model=bind_verified_endpoint(native,'http://127.0.0.1:11435/v1',reference,reference,private.VERSION)
        model.fixed_context=32768
        sources=four_sources();dataset=ClinicalDataset();requests=[];real_client=httpx.Client
        def handler(request):
            body=json.loads(request.content);requests.append(request)
            schema=body['format'];evidence=schema['properties']['evidence']
            slots={k:dict(quote_id=v['properties']['quote_id']['enum'][0],statement='Software test.') for k,v in evidence.get('properties',{}).items()}
            value=dict(answer=schema['properties']['answer'].get('enum',['Software test.'])[0],rationale='',
                       evidence=slots if evidence['type']=='object' else [],flags=[])
            return httpx.Response(200,json={'message':{'content':json.dumps(value)},'done_reason':'stop'})
        def client(*args,**kwargs):return real_client(transport=httpx.MockTransport(handler))
        paths=['PineBioML/report/clinical_report.py','PineBioML/report/source_references.py','PineBioML/report/checkpoints.py',
               'PineBioML/report/questions_20261215.json','PineBioML/report/reviewed_references.json','PineBioML/clinical.py',
               'PineBioML/model/llm_factory.py','PineBioML/model/ollama_report.py']
        code={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}
        code.update({'PineBioML/report/clinical_report.py':'21f7d88a43d7c8698ce5ad8efee54b4c16411599c9702c8476db63221d9047aa',
                     'PineBioML/model/ollama_report.py':'f5cdbc76790a2d09a00dec8f5eb14db4b8be55eecdd4aca985f75498c56b5996'})
        config={k:str(getattr(native,k,None)) for k in ['model_name','openai_api_base','temperature','max_tokens']}
        config.update(client_type=type(native).__module__+'.'+type(native).__qualname__,runtime_profile=native.checkpoint_reference_profile())
        old=digest(dict(summary=dataset.summary(2,'2026-02-11'),sources={cat:sources for cat in reports.QUESTIONS},model=config,code=code))
        with tempfile.TemporaryDirectory() as directory,patch('PineBioML.model.ollama_report.httpx.Client',side_effect=client):
            path=Path(directory)/'checkpoint.json'
            result=reports.generate_report(2,'2026-02-11',llm=model,dataset=dataset,retriever=lambda _:sources,checkpoint_path=path)
            prefix={cat:result['blocks'][cat] for cat in list(reports.QUESTIONS)[:11]}
            save_checkpoint(path,old,prefix);requests=[]
            result=reports.generate_report(2,'2026-02-11',llm=model,dataset=dataset,retriever=lambda _:sources,checkpoint_path=path,resume=True)
            self.assertEqual({cat:result['blocks'][cat] for cat in prefix},prefix)
            self.assertTrue(all(str(r.url)=='http://127.0.0.1:11435/api/chat' for r in requests))
            self.assertEqual(result['generation_runtime']['inference_server_version'],private.VERSION)
            self.assertEqual(result['generation_runtime']['context_tokens'],32768)
            old_private_code={**code,
                              'PineBioML/report/clinical_report.py':'b68cf638ac252cf316e829f50f93f88879f8df07724a52d83480ba76fd1b6f8a',
                              'PineBioML/model/ollama_report.py':'584f4d799453661377e96627f466a507d6986687920272d92e180cccd4d164c7',
                              'PineBioML/model/ollama_identity.py':hashlib.sha256((ROOT/'PineBioML/model/ollama_identity.py').read_bytes()).hexdigest()}
            old_profile=dict(model.runtime_profile())
            for key in ['context_policy', 'context_tokens', 'prompt_overflow']:
                old_profile.pop(key)
            old_private_config={**config,'runtime_profile':old_profile}
            old_private=digest(dict(summary=dataset.summary(2,'2026-02-11'),sources={cat:sources for cat in reports.QUESTIONS},
                                    model=old_private_config,code=old_private_code))
            save_checkpoint(path,old_private,prefix);requests=[]
            result=reports.generate_report(2,'2026-02-11',llm=model,dataset=dataset,retriever=lambda _:sources,checkpoint_path=path,resume=True)
            self.assertEqual({cat:result['blocks'][cat] for cat in prefix},prefix)
            self.assertTrue(all(json.loads(r.content)['options']['num_ctx']==32768 for r in requests))
            larger_code = {**old_private_code,
                           'PineBioML/report/clinical_report.py': '3dd426603cbf2af0c89bc52216408db70cfde305275398c8848097f56ced6355',
                           'PineBioML/model/ollama_report.py': 'f0b5208fe08c4dc399e5e5840570aa4145d3dd8f24148db481baec9d5c2ae005'}
            larger_profile = dict(old_profile, context_policy='fixed', context_tokens=65536)
            earlier_fixed = digest(dict(summary=dataset.summary(2,'2026-02-11'),sources={cat:sources for cat in reports.QUESTIONS},
                                        model=dict(config, runtime_profile=larger_profile),code=larger_code))
            save_checkpoint(path,earlier_fixed,prefix)
            result=reports.generate_report(2,'2026-02-11',llm=model,dataset=dataset,retriever=lambda _:sources,checkpoint_path=path,resume=True)
            self.assertEqual({cat:result['blocks'][cat] for cat in prefix},prefix)
            previous_code = {**code,
                             'PineBioML/report/clinical_report.py': '684aa2dd463c3a5f161af7800fd4b9ddb19f36c744c39a586032f9dc5c548b49',
                             'PineBioML/model/ollama_report.py': hashlib.sha256((ROOT/'PineBioML/model/ollama_report.py').read_bytes()).hexdigest(),
                             'PineBioML/model/ollama_identity.py': old_private_code['PineBioML/model/ollama_identity.py']}
            previous_fingerprint = digest(dict(summary=dataset.summary(2, '2026-02-11'),
                                               sources={cat: sources for cat in reports.QUESTIONS},
                                               model=dict(config, runtime_profile=model.runtime_profile()),
                                               code=previous_code))
            save_checkpoint(path, previous_fingerprint, prefix)
            requests.clear()
            result = reports.generate_report(2, '2026-02-11', llm=model, dataset=dataset,
                                             retriever=lambda _: sources, checkpoint_path=path, resume=True)
            self.assertEqual({cat: result['blocks'][cat] for cat in prefix}, prefix)
            first_request = json.loads(requests[0].content)
            self.assertEqual(json.loads(first_request['messages'][1]['content'])['question'], reports.QUESTIONS['Q4.4'])


if __name__=='__main__':unittest.main()
