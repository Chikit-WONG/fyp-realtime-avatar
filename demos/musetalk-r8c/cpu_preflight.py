"""Actual no-CUDA codec/model-hash/import gate. Never starts model lifespans."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
from runtime_guard import ROOT,RUNTIME,BASE,ENVROOT,LAB,require,digest,verify_payload,verify_runtime,verify_model_pins,write_json
from service import configure
CONDA=ENVROOT/'liveact'
FFMPEG=CONDA/'lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
FFMPEG_SHA='e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99'
def encoder_preflight(out,*,require_empty_cuda=True):
    """Hash + actual CPU libx264/AAC encode and decode, without model/CUDA imports."""
    require(Path(sys.prefix).resolve()==CONDA and (CONDA/'conda-meta/history').is_file(),'Actual existing Conda required for encoder probe')
    if require_empty_cuda:require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Independent CPU probe requires an empty CUDA mask')
    require(FFMPEG.is_file() and not FFMPEG.is_symlink(),'Pinned existing Conda FFmpeg missing')
    require(digest(FFMPEG)==FFMPEG_SHA,'Pinned FFmpeg binary changed')
    require(os.environ.get('FYP_FFMPEG',str(FFMPEG))==str(FFMPEG),'Unexpected FFmpeg override')
    out=Path(out)
    require(out.is_absolute() and out.is_relative_to(ROOT) and out.parent.is_dir()
            and out.parent.resolve()==out.parent and not out.exists() and not out.is_symlink(),'Use a new canonical encoder-probe output under this root')
    video=out.with_suffix('.mp4');require(not video.exists(),'Preserve earlier encoder smoke')
    env={**os.environ,'CUDA_VISIBLE_DEVICES':''}
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    version=subprocess.run([str(FFMPEG),'-version'],capture_output=True,timeout=15,env=env,creationflags=flags)
    require(version.returncode==0,'Pinned FFmpeg version probe failed')
    command=[str(FFMPEG),'-hide_banner','-v','error','-nostdin','-n','-f','rawvideo','-pixel_format','rgb24',
        '-video_size','32x32','-framerate','20','-i','pipe:0','-f','lavfi','-i','anullsrc=r=48000:cl=mono',
        '-t','0.1','-c:v','libx264','-threads','1','-pix_fmt','yuv420p','-c:a','aac','-b:a','64k','-shortest',str(video)]
    encoded=subprocess.run(command,input=bytes(32*32*3*2),capture_output=True,timeout=30,env=env,creationflags=flags)
    require(encoded.returncode==0 and video.is_file() and video.stat().st_size>0,'Actual CPU H264/AAC encoder smoke failed')
    decoded=subprocess.run([str(FFMPEG),'-hide_banner','-v','error','-nostdin','-xerror','-i',str(video),'-f','null','-'],
        capture_output=True,timeout=30,env=env,creationflags=flags)
    require(decoded.returncode==0,'Actual CPU encoder-smoke full decode failed')
    report=dict(passed=True,root=ROOT.as_posix(),conda_prefix=sys.prefix,ffmpeg=str(FFMPEG),ffmpeg_sha256=FFMPEG_SHA,
        version_line=version.stdout.decode('utf8',errors='replace').splitlines()[0],gpu_used=False,cuda_imported=False,
        gpu_identity_probe_performed=False,actual_h264_aac_encode=True,complete_smoke_decode=True,smoke_video=video.name,
        smoke_video_sha256=digest(video),scope='Explicit CPU libx264/AAC encode and decode with empty child CUDA mask; no model or GPU identity calls')
    write_json(out,report);return report


PROBES={
 'qwen':"import sglang.launch_server; modules=['sglang.launch_server']",
 'asr':"import asr_service; import nemo.collections.asr; assert asr_service.model is None; modules=['asr_service','nemo.collections.asr']",
 'tts':"import tts_service; from cosyvoice.cli.cosyvoice import CosyVoice3; assert tts_service.model is None; modules=['tts_service','cosyvoice.cli.cosyvoice']",
 'gateway':"import r8_server,r8_engine; from muse_core.preflight import inspect; core=inspect(Path('"+str(LAB/"models/MuseTalk")+"'),Path('"+str(LAB/"source/MuseTalk")+"'),rehash=True,imports=True); assert r8_server.app.state.engine is None; modules=['r8_server','r8_engine','muse_core']"
}
def main(out):
 require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU probe requires explicitly empty CUDA mask')
 sha=verify_payload();runtime=verify_runtime();models=verify_model_pins();out=Path(out)
 require(out.is_absolute() and out.is_relative_to(ROOT) and not out.exists(),'New owned CPU evidence path required')
 encoder=encoder_preflight(out.with_name(out.stem+'-encoder.json'))
 reports={}
 for action,probe in PROBES.items():
  prefix,env=configure(action,cpu=True)
  code="import json,sys\nfrom pathlib import Path\nimport torch\n"+probe+"\nassert not torch.cuda.is_initialized()\nassert Path(sys.prefix).resolve()==Path("+repr(str(prefix))+")\nprint('FYP_R8_CPU_PROOF='+json.dumps(dict(passed=True,prefix=sys.prefix,modules=modules,torch_cuda_initialized=False,weights_loaded=False,lifespan_invoked=False,core_validation=locals().get('core'))))\n"
  began=time.monotonic();r=subprocess.run([str(prefix/'bin/python'),'-s','-B','-c',code],env=env,capture_output=True,text=True,timeout=240,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  for label,text in (('stdout',r.stdout),('stderr',r.stderr)):(out.parent/(out.stem+'-'+action+'.'+label+'.log')).write_text(text,encoding='utf8',newline='\n')
  lines=[line.split('=',1)[1] for line in r.stdout.splitlines() if line.startswith('FYP_R8_CPU_PROOF=')]
  require(r.returncode==0 and len(lines)==1,'Actual CPU import gate failed: '+action)
  value=json.loads(lines[0]);require(value.get('passed') is True and value['torch_cuda_initialized'] is False,'CPU CUDA state gate failed')
  reports[action]=dict(elapsed_s=time.monotonic()-began,proof=value,code_sha256=hashlib.sha256(code.encode()).hexdigest())
 proof=dict(passed=True,root=str(ROOT),payload_sha256=sha,finished_epoch=time.time(),gpu_used=False,models=models,runtime_sources=runtime,encoder=encoder,imports=reports,scope='Real existing Conda CPU imports, full frozen cached model SHA and H264/AAC smoke; no lifespans, GPU model load or inference')
 write_json(out,proof);print(json.dumps(dict(passed=True,output=str(out),gpu_used=False)))
if __name__=='__main__':main(Path(sys.argv[1]))
