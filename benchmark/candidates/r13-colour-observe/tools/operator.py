"""Reuse the existing guarded Slurm operator with this pilot's identity, rate and hard limit."""
import ast
import importlib.util
import json
import sys
from decimal import Decimal
from pathlib import Path
HERE=Path(__file__).resolve().parent
source=(HERE.parent/"dh-engine-sr2-ab-20261026-r1/full_operator_r14.py").read_text(encoding="utf8")
def replace(old,new):
    global source
    assert old in source,old
    source=source.replace(old,new)
for old,new in [
    ("fyp-dh-engine-sr2-ab-20261026-r1","fyp-r13-colour-observe-20261110-r1"),
    ("dh-engine-live041-hopper-fp8-full-20261026-r14","r13-colour-observe-20261110-r1"),
    ("Decimal('190.00')","Decimal('500.00')"),("==9000","==7200"),
    ("'18.000000'","'14.400000'"),("Decimal('18.00')","Decimal('14.40')"),
    ("minutes='150'","minutes='120'"),("fyp-dh-sr-ab-r14","fyp-r13-restart-latency"),
    ("02:30:00","02:00:00"),("full-budget-approval-r14.json","budget-authorization.json"),
    ("job-full-r14.json","job.json"),("reservation-full-r14.json","reservation.json"),
    ("final-settlement-full-r14.json","settlement.json")]:
    replace(old,new)
# Keep the job's full ownership, environment, accounting and safe-cancel checks.
# Switch the old interactive queue/Edge gate to the tested server-side acquisition.

replace("len(cpu['checks'])==2","len(cpu['checks'])==3")
replace("for arm in ['A','B']:","for arm in ['A','V','W']:")
replace("checks[0]['payload_sha256']==checks[1]['payload_sha256']","len({c['payload_sha256'] for c in checks})==1")
replace("arm in [None,'A','B']","arm in [None,'window']")
replace("for tag in ['A','B']:","for tag in ['window']:")
start=source.index("def fresh_browser_gate():")
end=source.index("def submit():",start)
source=source[:start]+"""def fresh_browser_gate():
 admission=json.loads((H/'preflight-admission.json').read_text())
 assert admission['passed'] and admission['gpu_used'] is False and admission['unit_tests']==14
 linker=json.loads((H/'preflight-tts-link.json').read_text())
 assert linker['passed'] and linker['gpu_used'] is False
 assert linker['unit_tests']==15 and linker['proof']['regular_project_inputs']
 assert linker['production_nv_probe']['regular_project_inputs']
 masked=linker['masked_legacy_lib64_probe']
 assert masked['passed'] and masked['positive_link_passed'] and masked['negative_control_failed'] and masked['cuda_initialized'] is False
 assert not any(p['exists'] for p in masked['paths']['legacy'])
 assert masked['artifact_sha256']==linker['proof']['artifact_sha256']
 entry=json.loads((H/'preflight-entry.json').read_text())
 assert entry['passed'] and entry['gpu_used'] is False and entry['old_launcher_rejected'] and entry['actual_new_controller_guard']
 vad=json.loads((H/'preflight-vad.json').read_text())
 assert vad['passed'] and vad['gpu_used'] is False and vad['prototype_unit_tests']==33 and vad['real_vad_frames']==560 and vad['runtime_http_passed']
 semantic=json.loads((H/'semantic-qualification.json').read_text())
 assert semantic.get('new_idle_inventory_CPU_tests')==30 and semantic.get('idle_inventory_WebRTC_verified') is True
 assert semantic.get('new_ordinary_PCM_tests')==28 and semantic.get('ordinary_PCM_WebRTC_verified') is True
 assert semantic.get('new_natural_tail_CPU_tests')==35 and semantic.get('natural_tail_WebRTC_verified') is True
 assert semantic.get('new_presented_CPU_tests')==31 and semantic.get('strict_presented_HTTP') is True
 assert semantic.get('qualifies_for_GPU') is True, 'Finite action duration must be qualified before GPU submission'
 assert semantic['host_phase_instrumentation_only'] and semantic['baseline_AY_sixteen_files_exact_817515']
 assert all(x['decode_diagnostic_CPU_tests']==9 and x['worker_cpu_passed']==563 and x['gateway_passed']==162 for x in semantic['cpu'].values())
 assert all(x['backend_reserve_CPU_tests']==15 and x['backend_parser_CPU_tests']==7 and x['actual_bound_backend_CPU_tests']==2 for x in semantic['cpu'].values())
 assert all(x['actual_source_post_backend_CPU_tests']==31 and x['host_step_differential_parser_CPU_tests']==37 and x['actual_bound_host_step_CPU_tests']==3 for x in semantic['cpu'].values())
 assert all(x['colour_branch_parser_CPU_tests']==46 and x['colour_wire_CPU_tests']==4 and x['actual_bound_colour_CPU_tests']==3 for x in semantic['cpu'].values())
 assert semantic['controller_tests']==56
 out=json.loads((H/'preflight-browser.json').read_text())
 assert out['exit']==0
 proof=json.loads(out['output'].strip().splitlines()[-1])
 assert proof['gpu_used'] is False and proof['passed'] and proof['all_cases_passed']
 assert semantic['payload_sha256']==proof['payload_sha256']
 assert len(proof['real_CPU_inventory_sessions'])==4 and all(x['passed'] and x['exact_samples']==9600 and x['gate_waited_for_actual_inventory'] and x['native_mapper_pacer_unchanged'] for x in proof['real_CPU_inventory_sessions'])
 assert len(proof['real_CPU_ordinary_sessions'])==4 and all(x['passed'] and x['PCM_exact'] and x['continued_media_frames']>=2 for x in proof['real_CPU_ordinary_sessions'])
 assert len(proof['real_CPU_natural_sessions'])==4 and all(x['passed'] and x['tail_emitted']==list(range(120,126)) and not x['gpu_used'] for x in proof['real_CPU_natural_sessions'])
 assert len(proof['sessions'])==4 and all(x['media_decode'] and x['rendered_fps_median']>=17 and x['stamped']>0 for x in proof['sessions'])
 assert len(proof['real_CPU_VAD_sessions'])==4 and all(x['passed'] and x['frames']>0 and x['input_admitted']==0 and x['owner']['max_inflight']==1 and not x['owner']['thread_alive'] for x in proof['real_CPU_VAD_sessions'])
 assert len(proof['real_CPU_presented_sessions'])==4 and all(x['passed'] and x['real_browser_presentation_feedback'] for x in proof['real_CPU_presented_sessions'])
 proof_window=json.loads((H/'preflight-window.json').read_text())
 assert proof_window['exit']==0 and proof_window['payload_sha256']==proof['payload_sha256']
 assert entry['payload_sha256']==proof['payload_sha256']
 assert admission['payload_sha256']==proof['payload_sha256']
 assert linker['payload_sha256']==proof['payload_sha256']
 allocator=json.loads((H/'preflight-allocator.json').read_text())
 assert allocator['passed'] and allocator['gpu_used'] is False and allocator['payload_sha256']==proof['payload_sha256']
 assert vad['payload_sha256']==proof['payload_sha256']
 assert [x['label'] for x in allocator['arms']]==['AY','AZ'] and all(x['dispatch_passed'] and x['proof']['passed'] for x in allocator['arms'])
 port=json.loads((H/'preflight-ports.json').read_text())
 assert port['exit']==0 and port['payload_sha256']==proof['payload_sha256']
 assert port['proof']['passed'] and port['proof']['gpu_used'] is False and port['proof']['blocked_6665_confirmed'] and port['proof']['browser_security_unchanged'] and port['proof']['page_navigations']==20
 for label in ('AY','AZ'):
  result=json.loads((H/'revisions'/label/'qualified.json').read_text())
  assert result['passed'] and result['gpu_used'] is False
 return proof

"""+source[end:]
replace("pre=stage();fresh_browser_gate();reservation=budget(", "pre=stage();assert fresh_browser_gate()['payload_sha256']==pre['payload_sha256'];reservation=budget(")
start=source.index("def release(d):");end=source.index("def stop(d):",start)
source=source[:start]+'''def release(d):
 assert fresh_browser_gate()['payload_sha256']==d['payload_sha256']
 report=budget()
 assert Decimal(report['settled_compute_cost'])+Decimal(report['pending_reserved_cost'])<=CEILING
 before=status(d)
 assert before['scheduler'] and before['scheduler']['JobState']=='PENDING' and before['scheduler']['Reason']=='JobHeldUser'
 return remote('B='+repr(d)+r\'\'\'
import json,subprocess
from pathlib import Path
r=Path(ROOT);assert json.loads((r/'payload/job-binding.json').read_text())==B
assert json.loads((r/'payload/browser-qualification.json').read_text())['payload_sha256']==B['payload_sha256']
subprocess.run(['scontrol','release',B['job']],check=True,timeout=15)
print(json.dumps({'released_for_autonomous_recording':B['job'],'queue':subprocess.run(['squeue','--start','-j',B['job']],capture_output=True,text=True,timeout=15).stdout.strip()}))
\'\'\')

''' + source[end:]
source=source[:source.index("if __name__=='__main__':")]
# Explicit user approval: one 0.892675 CNY transfer; historical guard unchanged.
replace("H.parent/'dh-engine-hpc3-live041-fp8-candidate-20261026-r1/mixed_budget_guard.py'", "H/'authorized_budget_guard.py'")

scope={"__file__":str(HERE/"operator.py"),"__name__":"owned_r13_operator"}
exec(compile(source,str(HERE/"operator.py"),"exec"),scope)
assert scope['ROOT']=='/data/user/ckwong627/workdir/fyp-r13-colour-observe-20261110-r1' and scope['LABEL']=='r13-colour-observe-20261110-r1'

def main():
    action=sys.argv[1]
    if action=="submit-held":
        audit=json.loads((HERE/'independent-final-audit.json').read_text())
        qualification=json.loads((HERE/'cpu-validation-complete.json').read_text())
        assert audit['passed'] and qualification['passed']
        assert audit['payload_sha256']==qualification['payload_sha256']
        for arm in ('AY','AZ'):
            actual=json.loads((HERE/'revisions'/arm/'qualified.json').read_text())
            assert audit['revision_digests'][arm]==actual['digest']
    if action in ("stage","budget","submit-held"):
        d=scope[{"stage":"stage","budget":"budget","submit-held":"submit"}[action]]()
    elif action in ("status","release","stop","settle"):
        d=scope[action](scope["binding"]())
    else:raise ValueError(action)
    if action=="budget":
        d={k:d[k] for k in ("settled_compute_cost","pending_reserved_cost")}
    elif action in ("status","submit-held","stop"):
        f=d.get("scheduler") or {}
        d=dict(job=d["job"],state=f.get("JobState"),reason=f.get("Reason"),start=f.get("StartTime"),
            queue=d["queue"],accounting=d["accounting"],active_arm=d["active_arm"],
            arms={k:{n:v for n,v in a.items() if n in ("service-ready.json","controller-end-reason.json","processes-reaped.json") and v} for k,a in d["arms"].items()})
    elif action=="settle":
        d={k:v for k,v in d.items() if k!="status"}
    print(json.dumps(d))
if __name__=="__main__":main()
