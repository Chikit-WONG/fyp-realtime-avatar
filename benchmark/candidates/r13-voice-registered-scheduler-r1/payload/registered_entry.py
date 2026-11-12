"""One fresh fully qualified job's serial private registration/audition entry."""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reference_contract as c
import host_step_launch
import dual_reference_adapter as a
import registered_trial_client as client
import prepare_trial_inputs
import audition_transport as transport
import trial_ownership as ownership

def run():
    root=c.ROOT
    binding=c.read(root/'payload/job-binding.json');a.validate_binding(binding)
    executing=[__file__,c.__file__,a.__file__,client.__file__,prepare_trial_inputs.__file__,transport.__file__,ownership.__file__,host_step_launch.__file__]
    frozen=c.sources(root,executing);c.qualification(root,frozen,binding);c.external_sources(root)
    env=dict(os.environ);step=env.pop('SLURM_STEP_ID',None)
    c.need(step in (None,'batch'),'unexpected step')
    _,scope=host_step_launch.capture(env)
    state=root/'state'/binding['job']
    ready=c.read(state/'registered-ready.json')
    qualification_raw=(root/'cpu-validation-complete.json').read_bytes()
    a.validate_ready(root,ready,binding,frozen,qualification_raw,os.environ,scope)
    auth=(root/'payload/trial-authorization.json').read_bytes();source=(root/'payload/user-message-source.json').read_bytes()
    originals={ref:(root/'payload/originals'/f'{ref}.wav').read_bytes() for ref in a.REFS}
    a.authorize(auth,source,originals)
    with ownership.phase_lock(state/'registered-entry.lock'):
        c.need(c.read(state/'registered-ready.json')==ready and c.read(root/'payload/job-binding.json')==binding,'ready changed while locking')
        c.sources(root,executing);c.qualification(root,frozen,binding)
        binary=shutil.which('ffmpeg');c.need(binary is not None,'normal ffmpeg missing')
        ffmpeg=Path(binary).resolve(strict=True)
        # Converter identity is part of the independently read external source list.
        c.need(any(r['resolved']==str(ffmpeg) and r['sha256']==c.sha(ffmpeg)
            for r in c.read(root/'payload/reference-external-sources.json')),'ffmpeg not bound by source qualification')
        dest='state/'+binding['job']+'/registration-inputs'
        proofs=prepare_trial_inputs.prepare(root,dest,ffmpeg,auth,source,originals)
        converted={ref:(root/dest/(ref+'-16k.wav')).read_bytes() for ref in a.REFS}
        trial=client.RegisteredTrial(root=root,output='state/'+binding['job']+'/registered-auditions',
            gateway_url=ready['gateway_url'],omni_url=ready['omni_url'],token=os.environ.get('DH_INTERNAL_API_KEY',''),
            assets=ready['assets'],voice_cache=ready['voice_cache'],proxy_log=ready['proxy_log'],configuration_sha256=ready['tts_configuration_sha256'],
            binding=binding,deadline_epoch=ready['deadline_epoch'],auth_raw=auth,source_raw=source,
            originals=originals,converted=converted,conversion_proofs=proofs,synthetic_fixture=False)
        try:return trial.run(a.plan(binding),ready['builtin_speaker'])
        finally:trial.close()

if __name__=='__main__':
    result=run()
    print(json.dumps(dict(passed=result['passed'],registrations=len(result['registrations']),previews=len(result['previews']),quality_accepted=False)))
    if not result['passed']:raise SystemExit(2)
