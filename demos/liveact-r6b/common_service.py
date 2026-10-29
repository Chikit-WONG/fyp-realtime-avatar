"""Exec one already-owned service; no shell secrets/source mutations."""
import json,os,re,shlex,sys
from pathlib import Path
from experience_guard import ROOT,RUNTIME,BASE,ENVROOT,LAB,LEGACY,require,verify_payload,verify_voice_aliases
SERVICES={'qwen':('qwen',19410),'asr':('asr',19767),'tts':('cosyvoice',19501),'gateway':('liveact',19224)}

def configure(action,*,cpu=False):
 require(action in SERVICES,'Unknown service');prefix=ENVROOT/SERVICES[action][0]
 require((prefix/'conda-meta/history').is_file(),'Existing real Conda required')
 env=dict(os.environ);cache_root=ROOT/'cache';require(cache_root.is_dir() and not cache_root.is_symlink() and cache_root.resolve()==cache_root,'Canonical new-root cache required');cache=cache_root/action
 cache.mkdir(exist_ok=True);require(cache.resolve()==cache and not cache.is_symlink(),'Unsafe service cache')
 for name in ('tmp','hf','torch','triton','torchinductor','xdg','numba','cuda','extensions','matplotlib'):
  child=cache/name;child.mkdir(exist_ok=True);require(child.resolve()==child and not child.is_symlink(),'Unsafe service cache child')
 env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',AWS_EC2_METADATA_DISABLED='true',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_HOME='/usr/local/cuda-12.8',C_INCLUDE_PATH='/usr/local/cuda-12.8/include',PATH=str(prefix/'bin')+':/usr/local/cuda-12.8/bin:'+env.get('PATH','/usr/bin:/bin'))
 for key,name in {'TMPDIR':'tmp','HF_HOME':'hf','TORCH_HOME':'torch','TRITON_CACHE_DIR':'triton','TORCHINDUCTOR_CACHE_DIR':'torchinductor','XDG_CACHE_HOME':'xdg','NUMBA_CACHE_DIR':'numba','CUDA_CACHE_PATH':'cuda','TORCH_EXTENSIONS_DIR':'extensions','MPLCONFIGDIR':'matplotlib'}.items():env[key]=str(cache/name)
 env['LD_LIBRARY_PATH']=env.get('FYP_CUDA_COMPAT','')+'/.singularity.d/libs'
 env['PYTHONPATH']=str(RUNTIME/'deployment')
 if action=='qwen':env.update(CUDA_HOME='/data/apps/cuda/13.0',PATH='/data/apps/cuda/13.0/bin:'+env['PATH'])
 elif action=='asr':env['ASR_MODEL']=str(BASE/'models/nemotron-3.5-asr-streaming-0.6b')
 elif action=='tts':
  if not cpu:verify_voice_aliases()
  env.update(PYTHONPATH=':'.join(str(p) for p in (RUNTIME/'deployment',BASE/'source/CosyVoice',BASE/'source/CosyVoice/third_party/Matcha-TTS')),FYP_WETEXT_DIR=str(BASE/'models/wetext'),TTS_MODEL=str(BASE/'models/Fun-CosyVoice3-0.5B-2512'),VOICE_WAV=str(LEGACY/'assets/voice.wav'),VOICE_TEXT=str(LEGACY/'assets/voice.txt'))
  env['LD_LIBRARY_PATH']=str(prefix/'lib/python3.12/site-packages/nvidia/cudnn/lib')+':'+str(prefix/'lib/python3.12/site-packages/nvidia/cublas/lib')+':'+env['LD_LIBRARY_PATH']
 else:
  env['PYTHONPATH']=str(ROOT/'app');env.update(FYP_MUSE_ALLOW_LOAD='0' if cpu else '1',FYP_MUSE_REQUIRE_DIALOGUE_WARMUP='0' if cpu else '1',FYP_MUSE_WARMUP_ZH=str(RUNTIME/'fixtures/voice-input-16k.wav'),FYP_MUSE_WARMUP_EN=str(ROOT/'assets/warmup/english-greeting-16k.wav'))
  ff=ENVROOT/'liveact/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2';env.update(FYP_FFMPEG=str(ff),IMAGEIO_FFMPEG_EXE=str(ff))
  libs=[prefix/'lib/python3.12/site-packages/torch/lib']+sorted((prefix/'lib/python3.12/site-packages/nvidia').glob('*/lib'))+[Path('/.singularity.d/libs')]
  env['LD_LIBRARY_PATH']=':'.join(str(p) for p in libs if p.is_dir())
 for name in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):env.pop(name,None)
 if cpu:env['CUDA_VISIBLE_DEVICES']='';env.pop('FYP_MUSE_CONFIG',None)
 return prefix,env

def demo_key():
 path=RUNTIME/'deployment/runtime.env';require(path.is_file() and not path.is_symlink(),'Existing authenticated Demo key unavailable')
 values=[]
 for raw in path.read_text(encoding='utf8').splitlines():
  raw=raw.strip()
  if raw.startswith('export '):raw=raw[7:].strip()
  if not raw.startswith('FYP_DEMO_KEY='):continue
  parts=shlex.split(raw,comments=True,posix=True);require(len(parts)==1 and parts[0].startswith('FYP_DEMO_KEY='),'Normal Demo key assignment required');values.append(parts[0].split('=',1)[1])
 require(len(values)==1 and 1<=len(values[0])<=512,'Expected one configured existing Demo key');return values[0]

def command(action,prefix):
 py=str(prefix/'bin/python')
 if action=='qwen':return [py,'-B','-m','sglang.launch_server','--model-path',str(BASE/'models/Qwen3.6-35B-A3B-FP8'),'--served-model-name','qwen3.6-35b','--host','127.0.0.1','--port','19410','--context-length','8192','--mem-fraction-static','0.66','--max-total-tokens','8192','--max-mamba-cache-size','8','--attention-backend','triton','--reasoning-parser','qwen3','--enable-multimodal','--mm-feature-transport','cpu','--disable-cuda-graph','--max-running-requests','1','--default-chat-template-kwargs','{"enable_thinking":false}']
 module={'asr':'asr_service:app','tts':'tts_service:app','gateway':'r8_server:app'}[action]
 return [py,'-B','-m','uvicorn',module,'--host','0.0.0.0' if action=='gateway' else '127.0.0.1','--port',str(SERVICES[action][1]),'--no-access-log']

if __name__=='__main__':
 action=sys.argv[1];require(action in ('qwen','asr','tts'),'Only unchanged common service roles are allowed');verify_payload();prefix,env=configure(action)
 if action=='gateway':
  env['FYP_DEMO_KEY']=demo_key();require(env.get('FYP_MUSE_CONFIG')==str(ROOT/'results'/env['SLURM_JOB_ID']/'model-config.json'),'Expected owned job model config')
 require(re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',env.get('CUDA_VISIBLE_DEVICES','')) is not None,'Each service gets exactly its verified full physical GPU UUID')
 os.chdir(ROOT/'app' if action=='gateway' else ROOT);args=command(action,prefix);os.execve(args[0],args,env)
