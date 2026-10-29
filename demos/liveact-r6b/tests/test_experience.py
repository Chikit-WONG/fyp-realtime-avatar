"""New ownership/storage/deadline wrappers only; no SSH, GPU or actual ledger."""
import ast,hashlib,importlib.util,json,os,sys,tempfile,unittest,uuid
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parents[1];WORK=HERE.parents[1];sys.path.insert(0,str(HERE))
import experience_guard as guard
import common_service as common
spec=importlib.util.spec_from_file_location('new_runtime_audit',HERE/'remote_control.py');audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
class WrapperTests(unittest.TestCase):
 def test_all_core_model_UI_protocol_source_and_reference_assets_are_original_bytes(self):
  old=WORK/'deployment/liveact-g-continuity-20261024-r6b';manifest=json.loads((old/'deployment-manifest.json').read_text())
  permitted={'remote_control.py','interactive.sbatch','manual_container.sh','manual_gateway.py','r4_warmup.py','renderer_bootstrap.py','cuda_gpu_identity.py','uuid_nvml_compat.py','deployment/verify_target_audio.py'}
  for r in manifest['files']:
   if r['path'] not in permitted:self.assertEqual(hashlib.sha256((HERE/r['path']).read_bytes()).hexdigest(),r['sha256'],r['path'])
  for n in ('app.py','session.py','dialogue.py','audio_snapshot.py','patch_demo.py','fyp_liveact_bridge.py'):
   self.assertEqual((HERE/'deployment'/n).read_bytes(),(old/'deployment'/n).read_bytes(),n)
 def test_only_root_changes_in_identity_and_native_boundary_adapters(self):
  old=WORK/'deployment/liveact-g-continuity-20261024-r6b'
  for n in ('cuda_gpu_identity.py','uuid_nvml_compat.py','renderer_bootstrap.py','manual_gateway.py','r4_warmup.py','deployment/verify_target_audio.py'):
   expected=(old/n).read_bytes().replace(b'fyp-liveact-g-continuity-20261024-r6b',b'fyp-liveact-r6b-experience-20261025-r8');self.assertEqual((HERE/n).read_bytes(),expected,n)
 def test_original_service_command_arguments_are_identical(self):
  old=WORK/'deployment/musetalk-interactive-20261025-r8c/service.py';tree=ast.parse(old.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='command')
  namespace={'BASE':common.BASE,'SERVICES':common.SERVICES};exec(compile(ast.Module(body=[node],type_ignores=[]),'old-command','exec'),namespace)
  for action in ('qwen','asr','tts'):self.assertEqual(common.command(action,Path('/same/frozen/conda')),namespace['command'](action,Path('/same/frozen/conda')))
 def test_runtime_and_upload_paths_are_private_and_old_roots_readonly(self):
  s=(HERE/'interactive.sbatch').read_text();self.assertIn('--home "$M/home:/home/ckwong627"',s);self.assertIn('$R:$R:ro',s)
  for name in ('uploads','hls_output'):self.assertIn('$OUT/'+name+':$R/source/LiveAct/'+name+':rw',s)
  self.assertNotIn('$R/cache/',s);self.assertNotIn('$R/container-home',s)
  s=(HERE/'manual_container.sh').read_text();self.assertNotIn('$R/cache/',s);self.assertIn('--video_save_path "$M/results/$SLURM_JOB_ID/videos"',s);self.assertNotIn('exec bash "$R/deployment/integrated_container.sh"',s)
  cpu=(HERE/'candidate_preflight.sh').read_text();self.assertNotIn('$R/cache/',cpu);self.assertIn('$R:$R:ro',cpu);self.assertIn("APPTAINERENV_CUDA_VISIBLE_DEVICES=''",cpu)
 def test_45minute_outer_limit_does_not_change_three_minute_native_session(self):
  s=(HERE/'interactive.sbatch').read_text();self.assertIn('#SBATCH --time=00:45:00',s);self.assertIn('#SBATCH --no-requeue',s);self.assertIn('FYP_CONTINUITY_SESSION_LIMIT_SECONDS=180',s);self.assertIn('FYP_CONTINUITY_MAX_AHEAD_FRAMES=64',s);self.assertIn('FYP_FIRST_BUFFER_S=.55',s);self.assertNotIn('FYP_PRIOR_ROUND_SECONDS',s);self.assertNotIn('39500',s)
  self.assertIn('deadline=min(start+limit-60,ready+1800)',s)
  self.assertEqual(min(0+2700-60,500+1800)-500,1800);self.assertEqual(min(0+2700-60,1100+1800)-1100,1540)
  self.assertIn('manual-stop-request.json',s);self.assertIn('owned_processes_init 15',s)
 def test_plain_owned_receipt_requires_3gpu45minute_and_real_payload(self):
  with tempfile.TemporaryDirectory(dir=HERE) as td:
   root=Path(td).resolve();(root/'logs').mkdir();value=dict(job_id='123',root=str(root),job_name='fyp-liveact-r6b-experience-r8',owner='ckwong627',account='ckwong627',partition='acd_u',gpus=3,cpus=24,memory_gb=320,maximum_seconds=2700,command=str(root/'interactive.sbatch'),workdir=str(root),no_requeue=True,reservation_id='r-'+'a'*32,payload_sha256='b'*64)
   p=root/'logs/job-123.json';p.write_text(json.dumps(value))
   with patch.object(guard,'ROOT',root):self.assertEqual(guard.owned_receipt('123')['gpus'],3)
   for key,v in (('gpus',2),('maximum_seconds',1920),('no_requeue',False),('root','/other')):
    p.write_text(json.dumps({**value,key:v}))
    with patch.object(guard,'ROOT',root),self.assertRaises(ValueError):guard.owned_receipt('123')
 def test_common_cpu_configuration_never_writes_old_runtime_cache(self):
  with tempfile.TemporaryDirectory(dir=HERE) as td:
   root=Path(td).resolve();(root/'cache').mkdir();e=root/'envs'
   for name in ('qwen','asr','cosyvoice'):(e/name/'conda-meta').mkdir(parents=True);(e/name/'conda-meta/history').write_text('CPU fixture')
   with patch.object(common,'ROOT',root),patch.object(common,'ENVROOT',e):
    for action in ('qwen','asr','tts'):
     _,env=common.configure(action,cpu=True);self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'');self.assertTrue(Path(env['TMPDIR']).is_relative_to(root));self.assertNotIn('fyp-liveact-e-',env['HF_HOME'])
 def test_validation_plan_is_bounded_unique_and_keeps_original_profile_contract(self):
  tasks=[dict(task_id=uuid.uuid4().hex,profile=p) for p in ('anchored_reference','recursive_baseline') for _ in range(18)]
  raw=json.dumps(dict(schema_version=1,job_id='123',purpose='liveact-reference-ablation',tasks=tasks)).encode();audit.validate_plan(raw,'123')
  with self.assertRaises(ValueError):audit.validate_plan(raw,'124')
  tasks[1]['task_id']=tasks[0]['task_id']
  with self.assertRaises(ValueError):audit.validate_plan(json.dumps(dict(schema_version=1,job_id='123',purpose='liveact-reference-ablation',tasks=tasks)).encode(),'123')
 def test_actual_pcm_equivalence_validator_binds_new_full_manifest_and_job(self):
  with tempfile.TemporaryDirectory(dir=HERE) as td:
   root=Path(td).resolve();(root/'deployment').mkdir();(root/'results/123').mkdir(parents=True)
   hashes={}
   for name in ('audio_snapshot.py','patch_demo.py','verify_target_audio.py'):
    raw=('exact '+name).encode();(root/'deployment'/name).write_bytes(raw);hashes['deployment/'+name]=hashlib.sha256(raw).hexdigest()
   hashes['new_wrapper.py']=hashlib.sha256(b'new wrapper source').hexdigest()
   sha=hashlib.sha256(json.dumps(hashes,sort_keys=True,separators=(',',':')).encode()).hexdigest()
   manifest=dict(root=root.as_posix(),runtime_root=audit.RUNTIME.as_posix(),payload_sha256=sha,files=[dict(path=n,sha256=h) for n,h in hashes.items()]);(root/'deployment-manifest.json').write_text(json.dumps(manifest))
   proof=dict(job_id='123',root=root.as_posix(),passed=True,payload_sha256=sha,source_sha256={n:hashes['deployment/'+n] for n in ('audio_snapshot.py','patch_demo.py','verify_target_audio.py')},gpu_used=False,torch_cuda_initialized=False,torchaudio_version='CPU fixture',tensor_equal=True,resample_equal=True,max_abs_error=0,resample_max_abs_error=0,original_audio_features_sha256='66ed1a15d83c8cbbd83aaa5e99f001857d806c18972c4c79924e53b12d737405',original_demo_sha256='5a1b905c3cdbea63152db9d416dfcd018f5974aff7f2ca99b33c68d6faf4b637',initial_branch_unchanged=True,nonstream_branch_unchanged=True,bad_snapshot_rejected_without_fallback=True,finished_epoch=100)
   (root/'results/123/audio-snapshot-equivalence.json').write_text(json.dumps(proof))
   self.assertTrue(audit.verified_audio_equivalence(root,'123',90,110,sha)['passed'])
   with self.assertRaises(ValueError):audit.verified_audio_equivalence(root,'123',90,110,'f'*64)
   (root/'deployment/audio_snapshot.py').write_bytes(b'drift')
   with self.assertRaises(ValueError):audit.verified_audio_equivalence(root,'123',90,110,sha)
if __name__=='__main__':unittest.main()
