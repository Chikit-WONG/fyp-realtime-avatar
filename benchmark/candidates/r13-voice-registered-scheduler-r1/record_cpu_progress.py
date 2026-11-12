from pathlib import Path
import hashlib,json,shutil,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');H=P/'deployment/r13-voice-registered-audition-20261112-r1';O=P/'deployment/r13-voice-selection-study-20261110-r1/demo-resumption-20261111-r1'
D=H/'heartbeats/20261112-015231-r1';D.mkdir(exist_ok=False);before=D/'before';before.mkdir()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
stage=json.loads((H/'qualification-source-staged.json').read_bytes());assert stage['remote']['passed'] and stage['files']==232
steps={p.stem:json.loads(p.read_bytes()) for p in (H/'qualification-run-r1').glob('*.json')}
assert all(r['exit']==0 for r in steps.values())
state='DUAL_REFERENCE_NEW_CANDIDATE_CPU_QUALIFICATION_IN_PROGRESS'
next_text='New candidate source package is staged once with all 232 SHA values verified. The 19-step CPU runner was started once; inspect its complete actual process command and qualification-run-r1 receipts before continuing. Do not re-upload or repeat completed steps. No GPU, reservation, real model registration, preview or demo exists. Preserve CPU fixture scopes. After all steps finish, collect original text evidence, verify process cleanup and prepare a separate final audit/freeze. Pending132 GitHub publication still awaits its existing question.'
progress=dict(state=state,remote_staged=True,files=232,bytes=9460575,source_manifest_sha256=stage['remote'].get('source_manifest_sha256'),payload_sha256=stage['payload_sha256'],completed_steps=sorted(steps),step_count=len(steps),local_runner_observed_pid=53812,local_runner_session_id=13855,runner_pid_is_history_requires_complete_command_check=True,runner='deployment/r13-voice-registered-audition-20261112-r1/run-cpu-qualification.py',new_GPU_jobs=0,new_reservations=0,full_qualification=False,frozen=False,real_new_voice_samples=0,new_demo=False,C_free_bytes_observed=162217984,C_space_not_permanently_fixed=True,epoch=time.time())
rows=[]
for path in (H/'continuation.json',H/'qualification-work-plan.json',O/'continuation.json'):
    rel=path.relative_to(P);dst=before/rel;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(path.read_bytes());obj=json.loads(path.read_bytes());obj.update(state=state,next=next_text,remote_staged=True,latest_CPU_qualification=progress)
    if isinstance(obj.get('active_work'),dict):obj['active_work'].update(state=state,phase='fresh_independent_CPU_qualification_running',next=next_text,latest_CPU_qualification=progress)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8');rows.append(dict(path=rel.as_posix(),before_sha256=sha(dst),after_sha256=sha(path)))
auto=Path('C:/Users/chikitwong/.codex/automations/hpc3-r13/automation.toml');(D/'automation-before.toml').write_bytes(auto.read_bytes())
(D/'progress.json').write_text(json.dumps(dict(progress=progress,updated=rows,source_upload_tool_chunk='dd1d93',CPU_runner_tool_chunk='04756f',automation_before_sha256=sha(D/'automation-before.toml')),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps(dict(saved=True,completed_steps=len(steps),state=state,new_GPU_jobs=0)))