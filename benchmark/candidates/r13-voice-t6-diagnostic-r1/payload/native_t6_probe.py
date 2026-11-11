"""Actual installed protocol/adapter/tokenizer; no synthesis, CUDA or weights."""
from pathlib import Path
import asyncio, base64, hashlib, io, json, sys, wave
from types import SimpleNamespace
import numpy as np
import torch
from transformers import AutoTokenizer
from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters.voxcpm2 import VoxCPM2Adapter
from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import build_cjk_split_map
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reference_client as rc
assert not torch.cuda.is_initialized()
model=Path('/data/models/VoxCPM2')
config=json.loads((model/'config.json').read_bytes())
tokenizer=AutoTokenizer.from_pretrained(str(model),trust_remote_code=True,local_files_only=True)
class ExplicitReferenceDecoder:
    # The backend resolver/engine are not running. This fixture decodes each
    # original inline WAV on CPU and supplies its unchanged full waveform.
    def _get_available_speakers(self):return ['default']
    async def _resolve_ref_audio(self,value):
        raw=base64.b64decode(value.split(',',1)[1],validate=True)
        with wave.open(io.BytesIO(raw)) as wav:
            assert wav.getsampwidth()==2 and wav.getnchannels()==1
            sr=wav.getframerate();data=np.frombuffer(wav.readframes(wav.getnframes()),'<i2').astype(np.float32)/32768
        return data.tolist(),sr,hashlib.sha256(raw).hexdigest()
ctx=SimpleNamespace(server=ExplicitReferenceDecoder(),engine_client=SimpleNamespace(model_config=SimpleNamespace(
    model=str(model),hf_config=SimpleNamespace(audio_vae_config=config['audio_vae_config'],patch_size=config['patch_size']))))
adapter=VoxCPM2Adapter(ctx)
adapter._tokenizer=tokenizer;adapter._split_map=build_cjk_split_map(tokenizer)
rows=[]
for row,(_,serialized) in zip(rc.load_plan()['attempts'],rc.requests()):
    req=OpenAICreateSpeechRequest(**json.loads(serialized))
    assert req.ref_text is None and adapter.validate(req) is None
    prompt=asyncio.run(adapter._build_prompt(req));info=prompt['additional_information']
    assert 'prompt_audio' not in info and 'prompt_text' not in info
    assert ('reference_audio' in info)==(row['mode']=='reference')
    if row['mode']=='reference':
        samples,sr=info['reference_audio'][0];assert sr==48000
        raw=base64.b64decode(req.ref_audio.split(',',1)[1],validate=True)
        expected_sha=rc.load_plan()['references'][row['direction']]['sha256']
        assert hashlib.sha256(raw).hexdigest()==expected_sha
        with wave.open(io.BytesIO(raw)) as original:
            expected=np.frombuffer(original.readframes(original.getnframes()),'<i2').astype(np.float32)/32768
        assert np.array_equal(np.asarray(samples,dtype=np.float32),expected)
        assert req.input==row['request']['input'] and req.seed==row['request']['seed']
    rows.append(dict(id=row['id'],mode=row['mode'],seed=req.seed,request_sha256=hashlib.sha256(serialized.encode()).hexdigest(),original_reference_sha256=expected_sha,full_reference_waveform_exact=True,prompt_tokens=len(prompt['prompt_token_ids']),
        text_tokens=len(info['text_token_ids'][0]),reference_audio_branch='reference_audio' in info,continuation_branch=False))
assert len(rows)==16 and sum(x['reference_audio_branch'] for x in rows)==16
assert not torch.cuda.is_initialized()
proof=dict(passed=True,requests=16,inline_reference_requests=16,actual_protocol_adapter_and_tokenizer=True,
    reference_resolver_fixture=True,engine_fixture=True,CUDA_initialized=False,model_loaded=False,
    speech_synthesized=False,listening_verified=False,config_sha256=hashlib.sha256((model/'config.json').read_bytes()).hexdigest(),rows=rows)
target=Path('/state/native-t6-probe.json')
with target.open('x') as f:json.dump(proof,f,indent=2)
print(json.dumps({k:v for k,v in proof.items() if k!='rows'}))
