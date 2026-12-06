"""Create a separate unfrozen repair candidate; leave job845710 byte-exact."""
from pathlib import Path
import hashlib,json,time

F=Path(__file__).resolve().parent
OLD=F.parent/'r13-avatar-complete-20261116-r1'
sha=lambda raw:hashlib.sha256(raw).hexdigest()
def save(name,value):
    p=F/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as out:json.dump(value,out,ensure_ascii=False,indent=2);out.write('\n')
def write(name,raw):
    p=F/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as out:out.write(raw)
def rebase(raw):
    return raw.replace(OLD.name.encode(),F.name.encode()).replace(b'fyp-r13-avatar-s1r5',b'fyp-r13-avatar-s1r5-r2')

def main():
    assert {p.name for p in F.iterdir()}=={'prepare_candidate.py'}
    verdict=json.loads((OLD.parent.parent/'output'/OLD.name/'job-845710/review/verdict.json').read_bytes())
    assert verdict['state']=='FULL_AVATAR_FAILED_GPU_ADMISSION_PHASE_CONTRACT' and verdict['GPU_released']
    old_source=json.loads((OLD/'full-source-manifest.json').read_bytes())
    origins={}
    for name,digest in old_source['files'].items():
        raw=(OLD/name).read_bytes();assert sha(raw)==digest,name
        if name=='tts-link-qualified.json':continue  # New real CPU link proof is required.
        current=rebase(raw);write(name,current)
        origins[name]=dict(parent_sha256=digest,sha256=sha(current),bytes=len(current),root_binding_changed=current!=raw)
    local=['run_full_cpu.py','run_composed_cpu_r5.py','run_local_page_routes.py',
           'test_full_capture.cjs','test_page_measurement.cjs','check_local_recording_decode.py',
           'demo-scenario-plan.json','read_live_job.py']
    local += [x.relative_to(OLD).as_posix() for x in (OLD/'tests').iterdir() if x.is_file()]
    for name in local:
        raw=rebase((OLD/name).read_bytes())
        if name=='run_composed_cpu_r5.py':
            raw=raw.replace(b"composed-cpu-r5",b"composed-cpu-r1").replace(b"source-composition-r5.json",b"source-composition.json")
            raw=raw.replace(b"for role,paths in [('engine',gateway_paths)]:",b"for role,paths in [('engine',gateway_paths),('liveact',worker_paths)]:")
        write(name,raw)
    # Copy only fresh harness sources, not old tests' outputs or qualifications.
    test=F/'payload/test_full_controller.py';raw=test.read_bytes()
    for suffix,num in [('A','1'),('B','2'),('C','3')]:
        raw=raw.replace(('fixture-'+suffix).encode(),('GPU-00000000-0000-0000-0000-'+num.zfill(12)).encode())
    old=b"start(patch.object(gpu_admission,'require_idle',return_value=[]))"
    assert raw.count(old)==1
    raw=raw.replace(old,b"self.gpu_query=start(patch.object(gpu_admission.subprocess,'check_output',return_value=''))")
    test.write_bytes(raw)
    support=json.loads((OLD/'full-support-current.json').read_bytes())
    save('full-support-current.json',{name:dict(bytes=(F/name).stat().st_size,sha256=sha((F/name).read_bytes())) for name in support})
    composition=json.loads((OLD/'source-composition-r5.json').read_bytes())
    save('source-composition.json',dict(kind='NEW_CANDIDATE_INPUTS_NOT_QUALIFICATION',parent_candidate=OLD.name,
        files={name:dict(bytes=(F/name).stat().st_size,sha256=sha((F/name).read_bytes())) for name in composition['files']},CPU_results_inherited=False))
    save('source-origin.json',dict(parent_candidate=OLD.name,parent_job='845710',parent_source_manifest_sha256=sha((OLD/'full-source-manifest.json').read_bytes()),files=origins,
        parent_frozen_source_modified=False,parent_qualification_inherited=False,parent_reservation_reused=False,
        old_sampling_link_proof_not_reused=True,production_phase_repair_applied=False,
        test_gap_repair='Use real gpu_admission.require_idle; only nvidia-smi transport is an explicit CPU fixture, with syntactically valid fixture UUIDs.',epoch=time.time()))
    save('continuation.json',dict(state='FULL_AVATAR_PHASE_REPAIR_CANDIDATE_PREPARING',task_complete=False,execution_allowed=False,new_reservation=False,new_GPU=False,
        candidate=F.name,failed_parent_job='845710',parent_terminal_settled_exported=True,
        source_frozen=False,qualification_complete=False,publication_complete=False,
        next=['Reproduce the actual caller/helper mismatch with the revised CPU harness',
              'Repair only explicit known phase names; add busy/query/cleanup negatives through the real helper',
              'Run fresh complete CPU qualification with exact new ROOT and source binding',
              'Audit, freeze and prepare exact private publication before requesting its batch approval',
              'Submit one fresh bounded job only after publication and live budget checks'],epoch=time.time()))
    print(json.dumps(dict(candidate=str(F),copied_runtime_files=len(origins),rebound_files=sum(x['root_binding_changed'] for x in origins.values()),old_source_unchanged=True,GPU_used=False)))

if __name__=='__main__':main()
