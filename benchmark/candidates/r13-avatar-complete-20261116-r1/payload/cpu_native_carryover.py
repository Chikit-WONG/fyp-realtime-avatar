SOURCE_SHA={'vllm_omni.entrypoints.openai.protocol.audio': 'd71e86e4632fed6d20f04596739a0aa8e190d9866c871f27cb0a5aef1045bd3b', 'vllm_omni.entrypoints.openai.tts_adapters.voxcpm2': '08296597164db14eeb245d189ac79cc6b9b0ad5671d4bd42c8e18f668a5faf7d', 'vllm_omni.entrypoints.openai.serving_speech': '7d72600796525065804a8087f83e847f9f7b1adf0cde860086de12885c234941', 'vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker': '35fecd86200b5c91fde7032bcf282b8cfb0680ce29e7666e5fb444f74edb6403'}
TEXTS=('早上好。别着急，我们先把今天最重要的一件事做好，剩下的慢慢来。', '你想先喝杯水，还是先聊聊今天的安排？', '明天下午三点半开会，预算是二百三十八元五角，记得提前十分钟到。', '今天辛苦了。没做好也没关系，我们休息一下，再一起想办法。', '做好小组项目，可以先确定目标，再把任务分给合适的人，最后定期一起检查进度，遇到问题及时沟通。')

from pathlib import Path
from types import SimpleNamespace,MethodType
import asyncio,faulthandler,hashlib,importlib,json,os,sys,wave
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reference_contract as c,demo_assets
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not (c.ROOT/'payload/job-binding.json').exists()
faulthandler.enable();faulthandler.dump_traceback_later(45,repeat=True)
before={row['target']:c.sha(c.ROOT/row['target']) for row in demo_assets.verify(c.ROOT)['copy_files']}
import numpy as np
import torch
from transformers import AutoTokenizer
assert not torch.cuda.is_initialized()
modules={name:importlib.import_module(name) for name in SOURCE_SHA}
proof={}
for name,module in modules.items():
 assert c.sha(Path(module.__file__))==SOURCE_SHA[name],name
 proof[name]=dict(path=module.__file__,sha256=SOURCE_SHA[name])
Request=modules['vllm_omni.entrypoints.openai.protocol.audio'].OpenAICreateSpeechRequest
Adapter=modules['vllm_omni.entrypoints.openai.tts_adapters.voxcpm2'].VoxCPM2Adapter
Server=modules['vllm_omni.entrypoints.openai.serving_speech'].OmniOpenAIServingSpeech
talker=modules['vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker']
server=SimpleNamespace(uploaded_speakers={},uploaded_speakers_dir=c.ROOT/'inputs/runtime-cache/voxcpm-omni/speakers',_last_upload_ts=0)
for name in ('_speaker_metadata_from_header','_restore_uploaded_speakers','_load_uploaded_audio','_voice_created_at','_get_available_speakers'):
 raw=Server.__dict__[name]
 if isinstance(raw,staticmethod):bound=raw.__func__
 elif isinstance(raw,classmethod):bound=getattr(Server,name)
 else:bound=MethodType(raw,server)
 setattr(server,name,bound)
server._restore_uploaded_speakers();assert set(server.uploaded_speakers)==demo_assets.SPEAKERS
waves={};references=[]
for speaker in sorted(demo_assets.SPEAKERS):
 samples,rate=server._load_uploaded_audio(speaker);samples=np.asarray(samples,dtype=np.float32)
 assert rate==24000 and samples.ndim==1 and samples.size>0 and np.isfinite(samples).all()
 target=c.ROOT/'inputs/voice-cache'/speaker/'reference.wav'
 if target.exists():
  with wave.open(str(target),'rb') as wav:
   assert wav.getframerate()==24000 and wav.getsampwidth()==2 and wav.getnchannels()==1
   pcm=wav.readframes(wav.getnframes());expected=np.frombuffer(pcm,'<i2').astype(np.float32)/32768
  assert np.array_equal(samples,expected),'stored speaker does not equal full original 24k reference'
 waves[speaker]=samples.copy();references.append(dict(speaker=speaker,sample_rate=rate,samples=int(samples.size),float32_pcm_sha256=hashlib.sha256(samples.tobytes()).hexdigest(),original_24k_WAV_compared=target.exists()))
model=Path('/data/models/VoxCPM2');cfg=c.read(model/'config.json')
context=SimpleNamespace(server=server,engine_client=SimpleNamespace(model_config=SimpleNamespace(model=str(model),hf_config=SimpleNamespace(audio_vae_config=cfg['audio_vae_config'],patch_size=cfg['patch_size']))))
adapter=Adapter(context);server._adapter=adapter
tokenizer=AutoTokenizer.from_pretrained(str(model),trust_remote_code=True,local_files_only=True)
adapter._tokenizer=tokenizer;adapter._split_map=talker.build_cjk_split_map(tokenizer)
rows=[]
for label,speaker in [('default','spk_bcec238c7c9543fe'),('S1','spk_e98171a06bb94e90'),('R5','spk_faf2cdcb67e04893')]:
 for i,text in enumerate(TEXTS):
  value=dict(model='voxcpm2',input=text,voice=speaker,response_format='pcm',stream=True,stream_format='audio')
  request=Request(**value);assert request.ref_audio is None and request.ref_text is None and adapter.validate(request) is None
  prepared=asyncio.run(adapter.build(request,[],has_inline_ref_audio=False));info=prepared.prompt['additional_information']
  assert 'prompt_audio' not in info and 'prompt_text' not in info
  samples,rate=info['reference_audio'][0]
  assert rate==24000 and np.array_equal(np.asarray(samples,dtype=np.float32),waves[speaker])
  assert info['voice_name']==speaker and info['voice_created_at']==server._voice_created_at(speaker)
  rows.append(dict(id=label+'-T'+str(i+1),speaker=speaker,request_sha256=c.canonical(value),samples=len(samples),registered_reference_branch=True,prompt_tokens=len(prepared.prompt['prompt_token_ids']),text_tokens=len(info['text_token_ids'][0])))
bad=Request(**dict(value,voice='unregistered_explicit_fixture'));assert adapter.validate(bad) is not None
original=server.uploaded_speakers[speaker]['embedding_source'];server.uploaded_speakers[speaker]['embedding_source']='direct'
try:
 try:asyncio.run(adapter.build(Request(**value),[],has_inline_ref_audio=False))
 except ValueError as exc:assert 'embedding' in str(exc)
 else:raise AssertionError('direct embedding must be rejected')
finally:server.uploaded_speakers[speaker]['embedding_source']=original
assert before=={name:c.sha(c.ROOT/name) for name in before} and not torch.cuda.is_initialized()
faulthandler.cancel_dump_traceback_later()
result=dict(passed=True,source=proof,rows=rows,references=references,protocol_cases=15,negative_cases=2,actual_persisted_speaker_restore=True,actual_protocol_adapter_tokenizer_and_storage=True,engine_and_server_object_are_CPU_fixtures=True,model_loaded=False,CUDA_initialized=False,HTTP_requests=0,registration_requests=0,preview_requests=0,persisted_inputs_unchanged=True,configuration_sha256=c.sha(model/'config.json'))
c.save(Path('/state/native-carryover-result.json'),result);print(json.dumps(result))
