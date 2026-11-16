"""Full-length 48k -> 16k registration conversion; no synthesis or registration."""
from __future__ import annotations
from pathlib import Path
import subprocess
import time
import audition_transport as transport
import dual_reference_adapter as a

def prepare(root, destination, ffmpeg, auth_raw, source_raw, originals):
    a.authorize(auth_raw,source_raw,originals)
    root=Path(root).resolve(strict=True)
    out=a.path_under(root,destination)
    binary=Path(ffmpeg)
    a.need(binary.is_absolute() and binary.resolve()==binary and binary.is_file(), 'exact existing ffmpeg required')
    binary_sha=a.sha(binary.read_bytes())
    out.mkdir(parents=True,exist_ok=False)
    results={}
    for ref,raw in originals.items():
        src=out/(ref+'-original.wav');dest=out/(ref+'-16k.wav')
        with src.open('xb') as f:f.write(raw)
        cmd=[str(binary),'-nostdin','-v','error','-n','-i',str(src),'-map','0:a:0',
             '-ac','1','-ar','16000','-c:a','pcm_s16le',str(dest)]
        before=a.wav(raw,rate=48000)
        record=dict(reference=ref,original_sha256=a.sha(raw),original_frames=before['frames'],original_rate=48000,
            converted_rate=16000,authorization_sha256=a.AUTH_SHA,full_length=True,crop=False,denoise=False,
            fade=False,gain_change=False,speed_change=False,agent_listened=False,quality_accepted=False,
            ffmpeg_sha256=binary_sha,command=cmd,start_epoch=time.time(),passed=False)
        try:
            p=subprocess.run(cmd,capture_output=True,timeout=30)
            (out/(ref+'-conversion.stdout')).write_bytes(p.stdout)
            (out/(ref+'-conversion.stderr')).write_bytes(p.stderr)
            record['exit']=p.returncode
            a.need(p.returncode==0,'conversion failed; partial file retained')
            converted=dest.read_bytes();after=a.wav(converted,rate=16000)
            record.update(converted_sha256=a.sha(converted),converted_frames=after['frames'])
            a.validate_conversion(ref,raw,converted,record)
            a.need(src.read_bytes()==raw and a.sha(binary.read_bytes())==binary_sha,'converter/input changed')
            record['passed']=True
        except Exception as exc:
            record['error_type']=type(exc).__name__
            raise
        finally:
            record['end_epoch']=time.time()
            if dest.exists():record['retained_output_sha256']=a.sha(dest.read_bytes())
            transport.save(out/(ref+'-conversion.json'),record)
        results[ref]=record
    transport.save(out/'conversion-complete.json',dict(references=results,registered=False,
        model_loaded=False,GPU_used=False,quality_accepted=False,originals_unchanged=True))
    return results
