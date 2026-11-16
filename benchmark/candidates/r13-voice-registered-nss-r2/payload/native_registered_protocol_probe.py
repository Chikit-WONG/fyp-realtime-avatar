"""Draft for installed VoxCPM2 registered-voice protocol checks, CPU only.

Uses this candidate's new 999924 SHA-bound CPU-chain request/registration evidence, not its
mock model as an acoustic result. Creates only a new isolated speaker-table
fixture; neither an HTTP service nor a model is started or registered here.
This file is prepared locally; a compile receipt is not an execution result.
"""
from pathlib import Path
from types import SimpleNamespace,MethodType
import argparse,asyncio,hashlib,importlib,json,os,sys,wave

ROOT=Path('/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261112-r2')
# Current chain SHA must be provided by its checked driver receipt.
SOURCE_SHA={
 'vllm_omni.entrypoints.openai.protocol.audio':'d71e86e4632fed6d20f04596739a0aa8e190d9866c871f27cb0a5aef1045bd3b',
 'vllm_omni.entrypoints.openai.tts_adapters.voxcpm2':'08296597164db14eeb245d189ac79cc6b9b0ad5671d4bd42c8e18f668a5faf7d',
 'vllm_omni.entrypoints.openai.serving_speech':'7d72600796525065804a8087f83e847f9f7b1adf0cde860086de12885c234941',
 'vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker':'35fecd86200b5c91fde7032bcf282b8cfb0680ce29e7666e5fb444f74edb6403',
}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,value):
 with p.open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--chain-sha256',required=True);args=ap.parse_args()
 output=Path(args.output)
 assert output.is_absolute() and output.resolve().is_relative_to(ROOT/'state') and output.name.startswith('cpu-native-registered-')
 assert ROOT.resolve()==ROOT and not (ROOT/'payload/job-binding.json').exists()
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 chain_root=ROOT/'state/999924';chain_path=chain_root/'cpu-chain-result.json'
 assert len(args.chain_sha256)==64 and sha(chain_path)==args.chain_sha256
 chain=json.loads(chain_path.read_bytes());assert chain['passed'] and not chain['actual_model'] and not chain['GPU_used']
 assert len(chain['model_fixture']['requests'])==15 and len(chain['model_fixture']['registrations'])==3
 output.mkdir(exist_ok=False)
 import numpy as np
 import torch
 from safetensors.torch import save_file
 from transformers import AutoTokenizer
 assert not torch.cuda.is_initialized()
 modules={name:importlib.import_module(name) for name in SOURCE_SHA}
 source_proof={}
 for name,module in modules.items():
  actual=sha(Path(module.__file__));assert actual==SOURCE_SHA[name],name
  source_proof[name]=dict(path=module.__file__,sha256=actual)
 Request=modules['vllm_omni.entrypoints.openai.protocol.audio'].OpenAICreateSpeechRequest
 Adapter=modules['vllm_omni.entrypoints.openai.tts_adapters.voxcpm2'].VoxCPM2Adapter
 Server=modules['vllm_omni.entrypoints.openai.serving_speech'].OmniOpenAIServingSpeech
 talker=modules['vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker']
 sys.path.insert(0,str(ROOT/'payload'));import dual_reference_adapter as a
 expected_texts=list(a.TEXTS)*3
 requests=chain['model_fixture']['requests']
 assert [x['input'] for x in requests]==expected_texts
 assert all(set(x)=={'model','input','voice','response_format','stream','stream_format'} for x in requests)
 assert all(x['model']=='voxcpm2' and x['response_format']=='pcm' and x['stream'] is True and x['stream_format']=='audio' for x in requests)
 model=Path('/data/models/VoxCPM2');config=json.loads((model/'config.json').read_bytes())
 tokenizer=AutoTokenizer.from_pretrained(str(model),trust_remote_code=True,local_files_only=True)
 registry={};waveforms={};registration_proof=[]
 for row in chain['model_fixture']['registrations']:
  name=row['name'];assert name.startswith('spk_') and '/' not in name
  raw_path=chain_root/'upstream-fixture'/(name+'.wav')
  assert sha(raw_path)==row['sha256'] and raw_path.stat().st_size==row['bytes'] and row['ref_text_omitted']
  with wave.open(str(raw_path)) as wav:
   assert wav.getnchannels()==1 and wav.getsampwidth()==2 and wav.getframerate()==24000
   frames=wav.getnframes();raw=wav.readframes(frames);assert len(raw)==2*frames
  samples=np.frombuffer(raw,'<i2').astype(np.float32)/32768
  tensor_path=output/(name+'.safetensors');assert not tensor_path.exists()
  save_file({'audio':torch.from_numpy(samples.copy())},str(tensor_path),metadata={'sample_rate':'24000'})
  registry[name]=dict(embedding_source='audio',file_path=str(tensor_path),sample_rate=24000,created_at=1)
  waveforms[name]=samples
  registration_proof.append(dict(voice=name,original_proxy_upload_sha256=row['sha256'],frames=frames,sample_rate=24000,
      isolated_safetensors_fixture_sha256=sha(tensor_path),actual_endpoint_registration=False))
 server=SimpleNamespace(uploaded_speakers=registry)
 # These are the actual installed storage-loader/metadata methods bound to a
 # deliberately isolated table. The production server constructor is not run.
 for name in ('_load_uploaded_audio','_voice_created_at','_get_available_speakers'):
  setattr(server,name,MethodType(getattr(Server,name),server))
 context=SimpleNamespace(server=server,engine_client=SimpleNamespace(model_config=SimpleNamespace(
  model=str(model),hf_config=SimpleNamespace(audio_vae_config=config['audio_vae_config'],patch_size=config['patch_size']))))
 adapter=Adapter(context);server._adapter=adapter
 adapter._tokenizer=tokenizer;adapter._split_map=talker.build_cjk_split_map(tokenizer)
 rows=[]
 for index,value in enumerate(requests):
  request=Request(**value);assert request.ref_audio is None and request.ref_text is None
  assert adapter.validate(request) is None
  prepared=asyncio.run(adapter.build(request,[],has_inline_ref_audio=False))
  prompt=prepared.prompt;info=prompt['additional_information']
  assert 'prompt_audio' not in info and 'prompt_text' not in info
  samples,rate=info['reference_audio'][0]
  assert rate==24000 and np.array_equal(np.asarray(samples,dtype=np.float32),waveforms[value['voice']])
  assert info['voice_name']==value['voice'] and info['voice_created_at']==1
  assert request.input==expected_texts[index] and request.ref_audio is None and request.ref_text is None
  rows.append(dict(id=('default','S1','R5')[index//5]+'-T'+str(index%5+1),voice=value['voice'],
   source_request_sha256=hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest(),
   full_proxy_waveform_exact=True,reference_sample_rate=rate,prompt_tokens=len(prompt['prompt_token_ids']),
   text_tokens=len(info['text_token_ids'][0]),registered_reference_branch=True,continuation_branch=False))
 invalid=Request(**dict(requests[0],voice='unregistered_explicit_fixture'))
 assert adapter.validate(invalid) is not None
 name=requests[0]['voice'];registry[name]['embedding_source']='direct'
 try:
  try:asyncio.run(adapter.build(Request(**requests[0]),[],has_inline_ref_audio=False))
  except ValueError as exc:assert 'embedding' in str(exc)
  else:raise AssertionError('direct embedding must be rejected for VoxCPM2')
 finally:registry[name]['embedding_source']='audio'
 assert not torch.cuda.is_initialized()
 save(output/'receipt.json',dict(passed=True,source=source_proof,chain_sha256=args.chain_sha256,rows=rows,registrations=registration_proof,
  protocol_cases=15,negative_cases=2,actual_protocol_adapter_tokenizer_and_storage_loader=True,
  speaker_table_and_engine_are_fixtures=True,production_server_initialized=False,HTTP_requests=0,new_synthesis_requests=0,
  CUDA_initialized=False,model_loaded=False,real_model_voice_registration=False,listening_verified=False,
  full_qualification=False,execution_allowed=False,config_sha256=sha(model/'config.json'),script_sha256=sha(Path(__file__))))
 print(json.dumps(dict(passed=True,protocol_cases=15,negative_cases=2,HTTP_requests=0,CUDA_initialized=False,model_loaded=False)))
if __name__=='__main__':main()
