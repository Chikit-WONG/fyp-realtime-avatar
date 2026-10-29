"""Local CPU guard regressions. No SSH, real models, services or GPU calls."""
import base64,copy,hashlib,importlib.util,json,os,sys,tempfile,unittest,subprocess
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parent;WORK=HERE.parents[1];sys.path.insert(0,str(HERE))
import runtime_guard as rg
import gpu_identity as gi
import monitor
import service

def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
tunnel=load('r8_test_tunnel',WORK/'tmp/r8c-ops/manual_tunnel.py')
rpc=load('r8_test_rpc',WORK/'tmp/r8c-ops/interactive_rpc.py');control=load('r8_test_control',WORK/'tmp/r8c-ops/interactive_control.py')
U=('GPU-00000000-0000-0000-0000-000000000001','GPU-00000000-0000-0000-0000-000000000002')
class Driver:
 def initialize(self):pass
 def count(self):return 2
 def device(self,n):return dict(ordinal=n,uuid=U[n],name='NVIDIA H100 80GB HBM3',pci_bus_id='0000:'+str(n+1).zfill(2)+':00.0',total_bytes=80*1024**3)
def runner(args,**kwargs):
 from types import SimpleNamespace
 uuid=args[1].split('=',1)[1];n=U.index(uuid)
 return SimpleNamespace(returncode=0,stderr='',stdout=uuid+', NVIDIA H100 80GB HBM3, 8, 81920, Disabled, 0000:'+str(n+1).zfill(2)+':00.0, 580.1\n')
class GPUIdentityTests(unittest.TestCase):
 def test_two_ordered_complete_UUIDs_and_no_mask_rewrite(self):
  env={'CUDA_VISIBLE_DEVICES':'2,3'};v=gi.probe(Driver(),runner,env);self.assertEqual(v['ordered_uuids'],list(U));self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'2,3');self.assertFalse(v['context_created'])
 def test_three_or_duplicate_or_partial_masks_rejected(self):
  for mask in ('0,1,2','0,0','0,00','GPU-short,1','0, 1','MIG-a,1',''):
   with self.subTest(mask=mask),self.assertRaises(ValueError):gi.mask({'CUDA_VISIBLE_DEVICES':mask})
 def test_wrong_count_duplicate_gpu_or_foreign_NVML_rejected(self):
  with patch.object(Driver,'count',return_value=3),self.assertRaises(ValueError):gi.probe(Driver(),runner,{'CUDA_VISIBLE_DEVICES':'0,1'})
  def foreign(args,**kwargs):
   result=runner(args,**kwargs);result.stdout=result.stdout.replace('Disabled','Enabled');return result
  with self.assertRaisesRegex(ValueError,'MIG'):gi.probe(Driver(),foreign,{'CUDA_VISIBLE_DEVICES':'0,1'})
 def test_second_cuda_device_must_have_unique_physical_identity(self):
  original=Driver.device
  with patch.object(Driver,'device',lambda self,n:{**original(self,0),'ordinal':n}),self.assertRaisesRegex(ValueError,'distinct'):gi.probe(Driver(),runner,{'CUDA_VISIBLE_DEVICES':'0,1'})

class PayloadTests(unittest.TestCase):
 def manifest(self,root,files):
  rows=[dict(path=n,size=len(raw),sha256=hashlib.sha256(raw).hexdigest()) for n,raw in files.items()]
  m=dict(root=str(root),files=rows,payload_sha256=rg.signature(rows));(root/'deployment-manifest.json').write_text(json.dumps(m));return m
 def test_real_byte_stage_and_manifest_binding_then_drift_rejected(self):
  with tempfile.TemporaryDirectory(dir=HERE) as td:
   root=Path(td).resolve();files={'worker.py':b'# CPU fixture\n','interactive.sbatch':b'#!/bin/bash\nset -euo pipefail\n'};m=self.manifest(root,files)
   request=dict(files={n:base64.b64encode(raw).decode() for n,raw in {**files,'deployment-manifest.json':json.dumps(m).encode()}.items()},payload_sha256=m['payload_sha256'])
   with patch.object(rpc,'ROOT',root):self.assertTrue(rpc.stage(request)['staged'])
   env={'FYP_MANUAL_ROOT':str(root),'FYP_MANUAL_PAYLOAD_SHA256':m['payload_sha256']};self.assertEqual(rg.verify_payload(root,env),m['payload_sha256'])
   (root/'worker.py').write_bytes(b'drift')
   with self.assertRaisesRegex(ValueError,'differs'):rg.verify_payload(root,env)
 def test_CRLF_transport_rejected_before_any_shell_execution(self):
  with tempfile.TemporaryDirectory(dir=HERE) as td:
   with patch.object(rpc,'ROOT',Path(td).resolve()),self.assertRaisesRegex(ValueError,'CR byte'):
    rpc.stage(dict(files={'x.sh':base64.b64encode(b'#!/bin/bash\r\n').decode()},payload_sha256='0'*64))
 def test_frozen_CRLF_shell_rejected_even_if_manifest_matches(self):
  with tempfile.TemporaryDirectory(dir=HERE) as td:
   root=Path(td).resolve();raw=b'#!/bin/bash\r\n';(root/'x.sh').write_bytes(raw);m=self.manifest(root,{'x.sh':raw})
   with self.assertRaisesRegex(ValueError,'CR byte'):rg.verify_payload(root,{'FYP_MANUAL_ROOT':str(root),'FYP_MANUAL_PAYLOAD_SHA256':m['payload_sha256']})
 def test_path_escape_and_duplicate_manifest_rejected(self):
  with tempfile.TemporaryDirectory(dir=HERE) as td:
   root=Path(td).resolve();m=self.manifest(root,{'../escape':b'x'})
   with self.assertRaisesRegex(ValueError,'Unsafe'):rg.verify_payload(root,{'FYP_MANUAL_ROOT':str(root),'FYP_MANUAL_PAYLOAD_SHA256':m['payload_sha256']})
 def test_actual_source_pins_copy_preserved_and_all_shell_LF(self):
  expected=json.loads((HERE/'runtime-source-pins.json').read_text())
  for r in expected:
   if r['path']=='fixtures/voice-input-16k.wav':self.assertEqual(r['sha256'],'da688bb3a349c09ec42c1e741742729b780de75013a0ce583a6ad07f445fe0c3');self.assertEqual(r['size'],105644)
   else:self.assertEqual(hashlib.sha256((WORK/'deployment/liveact-e-20261022-r3'/r['path']).read_bytes()).hexdigest(),r['sha256'])
  self.assertEqual(hashlib.sha256((HERE/'runtime-model-pins.json').read_bytes()).hexdigest(),'0a4a9416e7cf7c8d55a494145269f475319c5ae44559cf40cc35c20e7dbb0876')
  for p in HERE.glob('*.sh'):self.assertNotIn(b'\r',p.read_bytes())
  shell=(HERE/'interactive.sbatch').read_bytes();self.assertNotIn(b'\r',shell)
  for text in (b'--gres=gpu:2',b'--cpus-per-task=16',b'--mem=192G',b'--time=00:40:00',b'--no-requeue',b'owned_processes_init 15'):self.assertIn(text,shell)
  for text in (b'$R:$R:ro',b'$E:$E:ro',b'$B:$B:ro',b'$O:$O:ro'):self.assertIn(text,shell)

class ServiceContractsTests(unittest.TestCase):
 def test_host_monitor_really_imports_in_isolated_interpreter(self):
  r=subprocess.run([sys.executable,'-I','-B',str(HERE/'monitor.py'),'--help'],capture_output=True,text=True,timeout=10,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  self.assertEqual(r.returncode,0,r.stderr);self.assertIn('wait-upstream',r.stdout)
 def test_existing_service_argv_and_gateway_own_app(self):
  q=service.command('qwen',Path('/actual/qwen'));self.assertIn('--mem-fraction-static',q);self.assertEqual(q[q.index('--mem-fraction-static')+1],'0.66');self.assertIn('qwen3.6-35b',q)
  for name,port in (('asr','19767'),('tts','19501'),('gateway','19224')):
   args=service.command(name,Path('/actual/prefix'));self.assertEqual(args[args.index('--port')+1],port);self.assertIn('--no-access-log',args)
 def test_secret_parser_only_reads_normal_existing_key_assignment(self):
  with tempfile.TemporaryDirectory(dir=HERE) as td:
   root=Path(td).resolve();(root/'deployment').mkdir();p=root/'deployment/runtime.env';p.write_text('OTHER=value\nFYP_DEMO_KEY="CPU-test-only-value"\n')
   with patch.object(service,'RUNTIME',root):self.assertEqual(service.demo_key(),'CPU-test-only-value')
   p.write_text('FYP_DEMO_KEY=a\nFYP_DEMO_KEY=b\n')
   with patch.object(service,'RUNTIME',root),self.assertRaises(ValueError):service.demo_key()
 def test_cpu_environment_cannot_load_renderer_and_private_cache(self):
  with tempfile.TemporaryDirectory(dir=HERE) as td:
   root=Path(td).resolve();(root/'cache').mkdir();e=root/'envs'
   for name in ('qwen','asr','cosyvoice','liveact'):(e/name/'conda-meta').mkdir(parents=True);(e/name/'conda-meta/history').write_text('test only')
   with patch.object(service,'ROOT',root),patch.object(service,'ENVROOT',e),patch.dict(os.environ,FYP_MUSE_CONFIG='/foreign/config',CUDA_VISIBLE_DEVICES='GPU-owned'):
    prefix,env=service.configure('gateway',cpu=True);self.assertEqual(env['PYTHONPATH'],str(root/'app'));self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'');self.assertEqual(env['FYP_MUSE_ALLOW_LOAD'],'0');self.assertNotIn('FYP_MUSE_CONFIG',env);self.assertEqual(env['FYP_MUSE_REQUIRE_DIALOGUE_WARMUP'],'0');self.assertTrue(Path(env['TMPDIR']).is_relative_to(root));self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'GPU-owned')

class TunnelContractsTests(unittest.TestCase):
 def config(self):return dict(job_id='123',reservation_id='r-'+'a'*32,payload_sha256='b'*64,root=rg.ROOT.as_posix(),job_name='fyp-musetalk-interactive-r8c',gpus=2,maximum_seconds=2400,cpus=16,memory_gb=192)
 def test_only_one_exact_mapping_and_payload_bound_receipt(self):
  config=self.config()
  record=dict(schema_version=2,job_id='123',reservation_id=config['reservation_id'],payload_sha256=config['payload_sha256'],remote_root=tunnel.MANUAL_ROOT,node='ACD1-55',ports=[18224],forwardings=tunnel.forwardings('ACD1-55'),pid=1234,creation_filetime=7,command_sha256='f'*64)
  with patch.object(tunnel,'CONFIG',config):
   self.assertEqual(tunnel._verify_receipt(record)[0]['remote_port'],19224)
   for key,value in (('payload_sha256','c'*64),('remote_root','/foreign'),('ports',[18190]),('pid',0)):
    with self.subTest(key=key),self.assertRaises(ValueError):tunnel._verify_receipt({**record,key:value})
  with self.assertRaises(ValueError):tunnel.forwardings('ACD1-55,ACD1-56')
 def test_local_powershell_identity_helper_always_hidden(self):
  result=subprocess.CompletedProcess([],0,'[]','')
  with patch.object(tunnel.common.subprocess,'run',return_value=result) as run:
   self.assertEqual(tunnel.hidden_powershell('CPU identity stub only'),[])
   self.assertEqual(run.call_args.kwargs['creationflags'],getattr(subprocess,'CREATE_NO_WINDOW',0));self.assertIn('-NonInteractive',run.call_args.args[0])

class DualMaskTransportTests(unittest.TestCase):
 def test_dual_mask_uses_only_APPTAINERENV_not_comma_delimited_env_option(self):
  text=(HERE/'interactive.sbatch').read_text();begin=text.index('container(){');end=text.index('\n}\nexport -f container',begin);body=text[begin:end]
  self.assertIn('APPTAINERENV_CUDA_VISIBLE_DEVICES="$gpu" apptainer',body)
  envline=next(line for line in body.splitlines() if '--env ' in line)
  self.assertNotIn('CUDA_VISIBLE_DEVICES=',envline);self.assertNotIn('CUDA_VISIBLE_DEVICES=$gpu,',body)
  old=(HERE.parent/'musetalk-interactive-20261025-r8b/interactive.sbatch').read_text();self.assertIn('--env "CUDA_VISIBLE_DEVICES=$gpu,',old)
 def test_production_change_is_exact_root_rename_plus_one_transport_removal(self):
  old=(HERE.parent/'musetalk-interactive-20261025-r8b/interactive.sbatch').read_text()
  expected=old.replace('musetalk-interactive-20261025-r8b','musetalk-interactive-20261025-r8c').replace('fyp-musetalk-interactive-r8b','fyp-musetalk-interactive-r8c').replace('FYP_R8B_RESERVATION','FYP_R8C_RESERVATION').replace('--env "CUDA_VISIBLE_DEVICES=$gpu,','--env "')
  self.assertEqual((HERE/'interactive.sbatch').read_text(),expected)

class ApprovedVoiceAliasTests(unittest.TestCase):
 def fixture(self,root):
  m=root/'new';r=root/'runtime';l=root/'legacy'
  for p in (m,r/'assets',l/'assets'):p.mkdir(parents=True)
  rows=[]
  for name,raw in (('voice.wav',b'CPU fixture voice bytes'),('voice.txt',b'CPU fixture transcript')):
   canonical=l/'assets'/name;canonical.write_bytes(raw);alias=r/'assets'/name;os.link(canonical,alias)
   rows.append(dict(alias=str(alias),canonical=str(canonical),size=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
  (m/'voice-alias-pins.json').write_text(json.dumps(dict(root=str(m),files=rows)))
  return m,r,l,rows
 def exercise(self,m,r,l):
  # NTFS hardlinks test real samefile/inode/bytes. Only directory-symlink
  # resolution is injected; real target symlink validation remains mandatory.
  real_resolve=Path.resolve;real_symlink=Path.is_symlink
  aliases={r/'assets':l/'assets',r/'assets/voice.wav':l/'assets/voice.wav',r/'assets/voice.txt':l/'assets/voice.txt'}
  def resolve(path,*a,**kw):return aliases[path] if path in aliases else real_resolve(path,*a,**kw)
  def symlink(path):return True if path==r/'assets' else real_symlink(path)
  from contextlib import ExitStack
  stack=ExitStack()
  for name,value in (('ROOT',m),('RUNTIME',r),('LEGACY',l)):stack.enter_context(patch.object(rg,name,value))
  stack.enter_context(patch.object(Path,'resolve',resolve));stack.enter_context(patch.object(Path,'is_symlink',symlink));return stack
 def test_only_approved_alias_targets_with_real_sameinode_and_hash_are_accepted(self):
  with tempfile.TemporaryDirectory(dir=HERE) as td:
   m,r,l,rows=self.fixture(Path(td).resolve())
   with self.exercise(m,r,l):
    proof=rg.verify_voice_aliases();self.assertEqual(len(proof),2);self.assertTrue(all(v['same_inode'] for v in proof))
    with self.assertRaises(ValueError):rg.ordinary(r/'assets/voice.wav')
   # ordinary is deliberately not relaxed for even an approved alias.
 def test_copied_or_changed_voice_cannot_pass_sameinode_and_hash_guards(self):
  with tempfile.TemporaryDirectory(dir=HERE) as td:
   m,r,l,rows=self.fixture(Path(td).resolve());alias=r/'assets/voice.wav';raw=alias.read_bytes();alias.unlink();alias.write_bytes(raw)
   with self.exercise(m,r,l),self.assertRaisesRegex(ValueError,'same inode'):rg.verify_voice_aliases()
  with tempfile.TemporaryDirectory(dir=HERE) as td:
   m,r,l,rows=self.fixture(Path(td).resolve());(r/'assets/voice.wav').write_bytes(b'changed both hardlinks')
   with self.exercise(m,r,l),self.assertRaisesRegex(ValueError,'bytes drifted'):rg.verify_voice_aliases()
 def test_foreign_alias_target_is_refused_before_reading_it(self):
  with tempfile.TemporaryDirectory(dir=HERE) as td:
   m,r,l,rows=self.fixture(Path(td).resolve());rows[0]['canonical']=str(l/'assets/foreign.wav');(m/'voice-alias-pins.json').write_text(json.dumps(dict(root=str(m),files=rows)))
   with self.exercise(m,r,l),self.assertRaisesRegex(ValueError,'Unreviewed'):rg.verify_voice_aliases()
 def test_TTS_actually_consumes_canonical_voice_files(self):
  with tempfile.TemporaryDirectory(dir=HERE) as td:
   root=Path(td).resolve();(root/'cache').mkdir();e=root/'envs';(e/'cosyvoice/conda-meta').mkdir(parents=True);(e/'cosyvoice/conda-meta/history').write_text('CPU test only')
   with patch.object(service,'ROOT',root),patch.object(service,'ENVROOT',e):
    _,env=service.configure('tts',cpu=True);self.assertEqual(env['VOICE_WAV'],str(service.LEGACY/'assets/voice.wav'));self.assertEqual(env['VOICE_TEXT'],str(service.LEGACY/'assets/voice.txt'));self.assertNotIn('fyp-liveact-e-',env['VOICE_WAV'])

class HealthBudgetTests(unittest.TestCase):
 def test_health_bound_to_exact_job_payload_GPU_and_reference(self):
  v=dict(job_id='123',root=str(rg.ROOT),payload_sha256='a'*64,renderer_gpu_uuid=U[1],reference_sha256=rg.B_SHA,ready=True,real_model_inference=True,contract_test_double=False,first_buffer_s=.55,reply_limit_s=60,batch_size=4,max_ahead_frames=16,dialogue_warmup_required=True,dialogue_warmup_passed=True,representative_warmup_cases=2)
  monitor.validate_health(v,'123','a'*64,U[1])
  for key,value in (('job_id','124'),('payload_sha256','b'*64),('renderer_gpu_uuid',U[0]),('real_model_inference',False),('reference_sha256','0'*64)):
   with self.subTest(key=key),self.assertRaises(ValueError):monitor.validate_health({**v,key:value},'123','a'*64,U[1])
 def zero(self):
  return dict(gpu_released=True,queue='',state='CANCELLED',elapsed_seconds=0,alloc_tres='',req_tres='cpu=16,mem=192G,gres/gpu=2',accounting_start='None',accounting_end='2026-10-25T00:50:12',accounting_node='None assigned',scheduler_identity=dict(workdir=rg.ROOT.as_posix(),command=(rg.ROOT/'interactive.sbatch').as_posix(),account='ckwong627',start='2026-10-25T00:50:12',end='2026-10-25T00:50:12',node=None,runtime='00:00:00',alloc_tres='(null)',restarts='0',requeue='0'))
 def test_unallocated_cancel_None_start_is_valid_only_with_full_zero_evidence(self):
  self.assertEqual(control.validate_settlement(self.zero())['elapsed_seconds'],0)
  for key,value in (('elapsed_seconds',1),('queue','123|...'),('alloc_tres','cpu=16'),('req_tres','gres/gpu=3'),('state','FAILED')):
   with self.subTest(key=key),self.assertRaises(ValueError):control.validate_settlement({**self.zero(),key:value})
  for key,value in (('node','ACD1-55'),('start','2026-10-25T01:00:00'),('restarts','1'),('workdir','/foreign')):
   v=self.zero();v['scheduler_identity'][key]=value
   with self.subTest(key=key),self.assertRaises(ValueError):control.validate_settlement(v)
 def test_RPC_state_preserves_missing_node_and_both_terminal_timestamp_sources(self):
  rid='r-'+'a'*32;sha='b'*64;stamp='2026-10-25T00:50:12';root='/data/user/ckwong627/workdir/fyp-musetalk-interactive-20261025-r8c'
  fields=dict(Comment=rid+':'+sha,WorkDir=root,Command=root+'/interactive.sbatch',Account='ckwong627',StartTime=stamp,EndTime=stamp,RunTime='00:00:00',AllocTRES='(null)',Restarts='0',Requeue='0')
  row='|'.join(['123','CANCELLED by 13355','0','','ckwong627',rpc.JOB_NAME,'acd_u','cpu=16,mem=192G,gres/gpu=2','ckwong627','None',stamp,'None assigned'])
  def command(args):
   if args[0]=='squeue':return ''
   self.assertIn('Account%30,Start,End,NodeList%128',args[-1]);return row
  with patch.object(rpc,'receipt',return_value={}),patch.object(rpc,'fields',return_value=fields),patch.object(rpc,'command',side_effect=command):value=rpc.state(dict(job_id='123',reservation_id=rid,payload_sha256=sha))
  self.assertIsNone(value['node']);self.assertEqual(value['accounting_start'],'None');self.assertTrue(value['gpu_released']);self.assertEqual(control.validate_settlement(value)['elapsed_seconds'],0)
 def test_observed_sacct_none_scontrol_cancel_timestamp_requires_both_evidences(self):
  audit=json.loads((WORK/'tmp/r7-ops/job-760238-terminal-audit.json').read_text());audit=json.loads(audit['stdout']);d=audit['scheduler'];a=audit['accounting'].split('|')
  self.assertEqual(a[9],'None');self.assertEqual(d['StartTime'],d['EndTime']);self.assertIsNone(d['NodeList'])
  v=self.zero();v.update(accounting_start=a[9],accounting_end=a[10],accounting_node=a[11]);v['scheduler_identity'].update(start=d['StartTime'],end=d['EndTime'],node=d['NodeList'],runtime=d['RunTime'],alloc_tres=d['AllocTRES'])
  self.assertEqual(control.validate_settlement(v)['elapsed_seconds'],0)
  for k,value in (('accounting_start',d['StartTime']),('accounting_end','2026-10-25T00:50:13'),('accounting_node','ACD1-55')):
   with self.subTest(k=k),self.assertRaises(ValueError):control.validate_settlement({**v,k:value})
  for k,value in (('end','2026-10-25T00:50:13'),('alloc_tres','gres/gpu=2'),('runtime','00:00:01'),('start','2026-10-25T00:50:11')):
   bad=copy.deepcopy(v);bad['scheduler_identity'][k]=value
   with self.subTest(k=k),self.assertRaises(ValueError):control.validate_settlement(bad)
 def test_allocated_cost_uses_two_GPU_seconds(self):
  g=control.guard();self.assertEqual(str(g.cost(2,2400)),'3.200000');self.assertNotEqual(g.cost(3,2400),g.cost(2,2400))
  v=self.zero();v.update(state='COMPLETED',elapsed_seconds=123,alloc_tres='cpu=16,mem=192G,gres/gpu=2');self.assertEqual(control.validate_settlement(v)['elapsed_seconds'],123)
 def test_fresh_budget_counts_all_pending_including_unrelated_labels(self):
  g=control.guard();data=json.loads(control.LEDGER.read_text());control.check_scope(g,data)
  entry=dict(reservation_id='r-'+'f'*32,label='other-model-pending-contract-test',gpus=2,max_seconds=18000,reserved_cost=str(g.cost(2,18000)),state='reserved',external=False,job_id=None)
  data['entries'].append(entry)
  with self.assertRaisesRegex(ValueError,'pending'):control.check_scope(g,data)
 def test_receipt_exact_shape_rejects_foreign_resources(self):
  c=dict(job_id='123',reservation_id='r-'+'a'*32,payload_sha256='b'*64,root=rg.ROOT.as_posix(),job_name='fyp-musetalk-interactive-r8c',gpus=2,maximum_seconds=2400,cpus=16,memory_gb=192);control.validate_config(c)
  for k,v in (('gpus',3),('maximum_seconds',3600),('memory_gb',320),('root','/foreign')):
   with self.subTest(k=k),self.assertRaises(ValueError):control.validate_config({**c,k:v})
if __name__=='__main__':unittest.main()
