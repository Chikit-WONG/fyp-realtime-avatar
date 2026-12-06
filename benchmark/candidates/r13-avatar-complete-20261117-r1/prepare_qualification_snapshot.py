"""Bind the fresh candidate and its observed linker artifact; preserve CPU/freeze distinction."""
from pathlib import Path
import hashlib,json,sys,time
F=Path(__file__).resolve().parent
sys.path.insert(0,str(F/'payload'));import reference_contract as c
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
original=F/'validation/cpu-text-originals-r1/originals/state/cpu-tts-link-build-r1/full/tts-link-runtime.json'
link=json.loads(original.read_bytes());imports=c.read(F/'validation/full-imports-cpu-r1/receipt.json')
record=next(x for x in imports['records'] if x['name']=='tts-link-build')
assert record['exit']==0 and not record['timed_out'] and record['cleanup']['all_reaped']
printed=json.loads([line for line in record['stdout'].splitlines() if line.startswith('{')][-1]);assert link==printed
assert link['passed'] and not link['gpu_used'] and not link['cuda_initialized']
assert link['negative_control_failed'] and link['positive_link_passed'] and len(link['libraries'])==3
assert len(link['artifact_sha256'])==64
with (F/'tts-link-qualified.json').open('xb') as stream:stream.write(original.read_bytes())
app=c.read(F/'source-composition.json')['files'];support=c.read(F/'full-support-current.json')
for name,row in {**app,**support}.items():assert sha(F/name)==row['sha256'],name
names=set(app)|set(support)|{
 'tts-link-qualified.json','demo-assets-r2/plan.json','demo-assets-r2/voice-catalog.json','demo-assets-r2/image-catalog.json',
 'listening-review-844592-r1/review.json','listening-review-844592-r1/actual-user-reply.json',
 'operator.py','monitor.py','export.py','stage.py','publication_gate.py','mixed_budget_guard.py'}
assert len(names)==904
compiled=0
for name in names:
 if name.endswith('.py'):compile((F/name).read_bytes(),str(F/name),'exec');compiled+=1
files={name:sha(F/name) for name in sorted(names)}
snapshot=dict(schema=1,kind='CPU_CANDIDATE_SOURCE_SNAPSHOT',execution_frozen=False,execution_allowed=False,payload_sha256=c.canonical(files),files=files)
with (F/'full-source-manifest.json').open('x',encoding='utf-8') as stream:json.dump(snapshot,stream,indent=2);stream.write('\n')
assert c.sources(F)==snapshot
proof=dict(passed=True,source_manifest_sha256=sha(F/'full-source-manifest.json'),payload_sha256=snapshot['payload_sha256'],files=len(files),Python_modules=compiled,
 all_Python_compiled=True,tts_link_original_bytes_retained=True,tts_link_qualified_sha256=sha(F/'tts-link-qualified.json'),observed_new_candidate_sampling_artifact_sha256=link['artifact_sha256'],
 private_voice_inputs_bound_by_asset_manifest_without_publication=True,parent_qualification_not_inherited=True,execution_frozen=False,epoch=time.time())
c.save(F/'source-snapshot-complete.json',proof);print(json.dumps(proof))
