"""Prepare the exact new private-main package; do not copy into Git or mutate its index."""
from pathlib import Path
from decimal import Decimal
import gzip,hashlib,importlib.util,io,json,re,subprocess,tarfile,time
F=Path(__file__).resolve().parent;P=F.parent.parent;G=P/'fyp-realtime-avatar'
PREFIX='benchmark/candidates/'+F.name;REPO='https://github.com/Chikit-WONG/fyp-realtime-avatar'
BASE='f38f39720bc16bef1d3f33dc3c6f599bd5b54986'
D=F/'publication-preparation-r1';D.mkdir();B=D/'package'/PREFIX;B.mkdir(parents=True)
sha=lambda data:hashlib.sha256(data).hexdigest()
def call(args):
 r=subprocess.run(args,cwd=G,capture_output=True,timeout=90);assert r.returncode==0,r.stderr.decode(errors='replace')[-1200:];return r.stdout
repo=json.loads(call(['gh','repo','view','Chikit-WONG/fyp-realtime-avatar','--json','nameWithOwner,isPrivate']))
assert repo==dict(nameWithOwner='Chikit-WONG/fyp-realtime-avatar',isPrivate=True)
head=call(['git','rev-parse','HEAD']).decode().strip();remote=call(['git','ls-remote','origin','refs/heads/main']).decode().split()[0]
assert head==remote==BASE
assert call(['git','symbolic-ref','--short','HEAD']).decode().strip()=='main'
assert call(['git','remote','get-url','origin']).decode().strip().removesuffix('.git')==REPO
staged=call(['git','diff','--cached','--raw','-z']);pending=[x for x in call(['git','diff','--cached','--name-only','-z']).split(b'\0') if x]
assert len(pending)==132 and sha(staged)=='82e5d4d3b4c56584b4c80532aa9fa47d6d2f4a1ca73d87321053e10e299257f0'
assert not (G/PREFIX).exists();(D/'original132-staged.raw').write_bytes(staged)
source=json.loads((F/'full-source-manifest.json').read_bytes());q=json.loads((F/'cpu-validation-complete.json').read_bytes());freeze=json.loads((F/'execution-freeze-manifest.json').read_bytes())
assert source['payload_sha256']==q['payload_sha256']==freeze['payload_sha256'] and freeze['files']==source['files']
assert source['execution_frozen'] is False and freeze['execution_frozen'] is True
assert json.loads((F/'qualification-uploaded.json').read_bytes())['passed']
media={'.png','.jpg','.jpeg','.wav','.mp3','.mp4','.webm','.safetensors','.so','.12'}
provenance={};omitted={}
def put(name,data,origin):
 dest=B/name;assert dest.resolve().is_relative_to(B.resolve()) and '..' not in Path(name).parts
 if dest.exists():assert dest.read_bytes()==data;return
 if not name.endswith('.tar.gz'):data.decode('utf-8')
 dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data);provenance[name]=origin
def copy(name):put(name,(F/name).read_bytes(),dict(local_source=name,sha256=sha((F/name).read_bytes())))
for name,digest in source['files'].items():
 data=(F/name).read_bytes();assert sha(data)==digest
 if Path(name).suffix.lower() in media:omitted[name]=dict(bytes=len(data),sha256=digest,reason='SHA-bound original media or existing vendor binary stays on HPC3; excluded from Git')
 else:put(name,data,dict(local_source=name,sha256=digest))
extras=set(q['evidence'])|{
 'full-source-manifest.json','cpu-validation-complete.json','execution-freeze-manifest.json','qualification-uploaded.json','source-snapshot-complete.json','demo-scenario-plan.json',
 'tests/test_qualification_binding.py','tests/check_completion_expression.cjs','tests/test_lifecycle_local.py','tests/check_publication_preservation.py',
 'tests/test_public_images.py','tests/fixture_server.py','tests/rtc_fixture.js','test_full_capture.cjs','test_page_measurement.cjs',
 'publish_private_candidate.py','with_publication_cli.py','publication-local-prerequisites.json','prepare_private_publication.py',
 'prepare_candidate.py','stage_repair_inputs.py','run_full_cpu.py','run_composed_cpu_r5.py','run_local_page_routes.py','run_local_qualification.py',
 'run_phase_contract_cpu.py','complete_phase_contract_cpu.py','complete_phase_contract_cpu_r2.py','check_local_recording_decode.py',
 'collect_cpu_texts.py','prepare_qualification_snapshot.py','stage_qualification_sources.py','finalize_cpu_qualification.py',
 'validation/publication-preservation-r1/receipt.json','phase-repair-r1/source-scope-audit.json','phase-helper-test-scope-repair-r1/receipt.json',
}
for path in (F/'parent-failure-845710-r1').rglob('*'):
 if path.is_file():extras.add(path.relative_to(F).as_posix())
for name in sorted(extras):copy(name)
history={}
for root in sorted((F/'validation').iterdir()):
 if not root.is_dir() or root.name in {'publication-preservation-r1','cpu-text-originals-r1'}:continue
 for p in sorted(root.iterdir()):
  if p.is_file() and not p.name.startswith('ssh.') and p.suffix in {'.json','.raw','.stdout','.stderr','.txt','.log'}:
   raw=p.read_bytes();raw.decode('utf-8');history[p.relative_to(F).as_posix()]=raw
for folder in ('phase-repair-r1','phase-CPU-launcher-repair-r1','phase-helper-test-scope-repair-r1'):
 for p in sorted((F/folder).rglob('*')):
  if p.is_file():
   raw=p.read_bytes();raw.decode('utf-8');history[p.relative_to(F).as_posix()]=raw
for folder in ('a','b'):
 p=F/'validation/page-measurement-r1'/folder/'metrics.json';history[p.relative_to(F).as_posix()]=p.read_bytes()
raw_archive=io.BytesIO()
with gzip.GzipFile(fileobj=raw_archive,mode='wb',mtime=0) as gz:
 with tarfile.open(fileobj=gz,mode='w') as tar:
  for name,raw in sorted(history.items()):
   assert Path(name).suffix.lower() not in media
   info=tarfile.TarInfo(name);info.size=len(raw);info.mtime=0;info.mode=0o600;tar.addfile(info,io.BytesIO(raw))
archive=raw_archive.getvalue();put('cpu-proof/preserved-CPU-history.tar.gz',archive,dict(generated=True,text_members=len(history),no_media_members=True))
put('cpu-proof/history-manifest.json',(json.dumps(dict(files={n:dict(bytes=len(raw),sha256=sha(raw)) for n,raw in history.items()},archive_sha256=sha(archive),original_failures_retained=True),indent=2)+'\n').encode(),dict(generated=True))
put('source-bindings-omitted.json',(json.dumps(dict(files=omitted,private_voice_inputs='16 original files bound by demo-assets-r2/plan.json; no new registration or preview'),indent=2)+'\n').encode(),dict(generated=True))
put('.gitattributes',b'* -text\n',dict(generated=True,reason='Preserve exact original bytes in Git'))
spec=importlib.util.spec_from_file_location('cost_operator',F/'operator.py');op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)
budget=op.budget();assert Decimal(budget['available_compute_budget'])>=Decimal('14.40')
cost=dict(total_limit='600.00',compute_limit='550.00',protected_buffer='50.00',settled=budget['settled_compute_cost'],other_reservations=budget['pending_reserved_cost'],available_compute=budget['available_compute_budget'],
 parent_job=dict(job='845710',terminal='FAILED',elapsed_seconds=1079,actual_settled_cost='2.158000',GPU_released=True),
 proposed=dict(partition='acd_u',H100_GPUs=3,max_minutes=120,rate_per_GPU_hour='2.40',maximum_cost='14.40'),available_after_cap=str(Decimal(budget['available_compute_budget'])-Decimal('14.40')),new_reservation=False,recheck_before_submit=True,epoch=time.time())
assert Decimal(budget['total_limit'])==600 and Decimal(budget['compute_limit'])==550 and Decimal(budget['noncompute_buffer'])==50
put('cost-proposal-current.json',(json.dumps(cost,indent=2)+'\n').encode(),dict(generated=True,ledger_read_only=True))
zh='''# 完整数字人：GPU 检查阶段契约修复

已结束的作业845710在渲染器启动前失败：控制器传入renderer-before-preflight，但GPU空闲检查函数仅接受旧阶段名。旧CPU测试替换了整个函数，漏掉此接口问题。该作业已释放、结算2.158元并保留完整失败原件；没有录制出新demo。

本候选只给生产检查函数增加两个明确阶段名，保留原GPU UUID、空闲进程、身份、预算和清理规则。控制器回归改为调用真实函数，只有nvidia-smi输出等系统依赖使用CPU替身。原失败已在Linux重现，修复后23项控制器和15项函数检查通过，四个渲染检查位置的忙碌GPU都被拒绝。

- [资格范围与替身边界](semantic-qualification.json)：904份运行源码、718个Python整模块、19类新CPU资格。所有初次失败、警告和诊断均保留，未累计重复测试。
- [独立审核](independent-final-audit.json)、[原CPU快照](full-source-manifest.json)、[单独执行冻结](execution-freeze-manifest.json)、[HPC资格同步](qualification-uploaded.json)。原CPU快照仍为execution_frozen=false。
- [父作业失败原件索引](parent-failure-845710-r1/manifest.json)、[修复范围](phase-repair-r1/source-scope-audit.json)、[完整CPU原件索引](validation/cpu-text-originals-r1/receipt.json)。
- [场景计划](demo-scenario-plan.json)：S1/R5各五场景，黑裙双手身前原图，保留双向原速声音和全部等待、卡顿、失败；另有两次页面换图/换音色流程。两种声音沿用用户已试听认可的844592登记结果，不重复登记或试听。
- [本次费用](cost-proposal-current.json)：新一次3张H100，最多120分钟，最高14.40元。600元总限额内保留50元非计算缓冲；启动前重查实时账本。
- 页面可在服务运行时选择或上传参考图、选择声音，并在结束会话后更换。CPU测试不证明真实外观、动作或质量通过；离线录屏页不提供常驻推理。
- [未重传资源](source-bindings-omitted.json)：原媒体及16份私有声音输入留在HPC3，新Git包零媒体。

当前无新GPU作业或预算预留。必须取得本精确新包的私有main发布授权后，再按新资格及held/batch/release流程提交。原132份暂存保持不变；旧作业不重投，旧资格不继承。已有单一监控器负责下一次作业的状态检查及一次终态导出，无需增加定时任务。

[English](README.en.md)
'''
en='''# Complete-avatar GPU admission phase repair

Completed job845710 failed before renderer startup because the controller's renderer-before-preflight label was absent from the GPU helper allowlist. The previous CPU harness mocked the entire helper. Cleanup, settlement (2.158CNY) and original export are complete; no new avatar demo was recorded.

The production repair adds only the two explicit controller phase labels. GPU UUID/idle-process, identity, budget and cleanup rules are preserved. The revised controller tests call the real helper, with nvidia-smi and other system services disclosed as CPU fixtures. Linux reproduces the original failure;23 repaired controller cases and15 helper cases pass, including all four busy-renderer rejection positions.

- [Qualification scope](semantic-qualification.json):904 bound runtime files,718 whole Python modules and19 fresh CPU categories. Original failures and diagnostics remain preserved.
- [Audit](independent-final-audit.json), [original CPU snapshot](full-source-manifest.json), [separate freeze](execution-freeze-manifest.json), [HPC sync](qualification-uploaded.json). CPU snapshot execution_frozen=false is unchanged.
- [Parent failure originals](parent-failure-845710-r1/manifest.json), [repair scope](phase-repair-r1/source-scope-audit.json), [CPU original-byte index](validation/cpu-text-originals-r1/receipt.json).
- [Scene plan](demo-scenario-plan.json):five identical cases for each S1/R5 voice with the official original image, full-speed duplex recordings and all waits/failures; two further image/voice page flows. Persisted844592 voices use no new registration or preview requests.
- [Cost](cost-proposal-current.json):one new3-H100 allocation, at most120minutes and14.40CNY;600total/550compute/50protected-buffer limits, checked again before submission.
- Page image selection/upload and voice selection operate while GPU services run; end a session before changing choices. CPU fixtures do not validate actual appearance/actions/quality. Offline recordings do not provide permanent inference hosting.
- [Omitted resources](source-bindings-omitted.json):existing media and16 private voice files remain on HPC3. This Git package contains no media.

No new GPU job or reservation exists. Exact new private-main authorization is required before publication and a fresh held/batch/release lifecycle. Preserve the original132 staged files. The existing unique monitor handles state checks and once-only terminal export; no additional scheduled task is needed.

[中文](README.md)
'''
put('README.md',zh.encode(),dict(generated=True));put('README.en.md',en.encode(),dict(generated=True))
put('publication-status.json',(json.dumps(dict(state='FULL_AVATAR_PHASE_REPAIR_CPU_QUALIFIED_FROZEN_PUBLICATION_APPROVAL_PENDING',execution_allowed=False,new_GPU=False,new_reservation=False,original132_preserved=True,previous952_already_published=True,exact_new_main_approval_required=True,epoch=time.time()),indent=2)+'\n').encode(),dict(generated=True))
files={}
for p in sorted(B.rglob('*')):
 if p.is_file():
  name=p.relative_to(B).as_posix();raw=p.read_bytes();files[PREFIX+'/'+name]=dict(bytes=len(raw),sha256=sha(raw),package_relative=name,provenance=provenance[name])
assert all(Path(n).suffix.lower() not in media for n in files)
for name in ('README.md','README.en.md'):
 for link in re.findall(r'\]\(([^)]+)\)',(B/name).read_text(encoding='utf-8')):assert (B/link).is_file(),link
assert call(['git','diff','--cached','--raw','-z'])==staged and call(['git','rev-parse','HEAD']).decode().strip()==head
plan=dict(schema=1,repository=REPO,branch='main',destination_prefix=PREFIX,expected_base_HEAD=head,existing_staged_raw_sha256=sha(staged),existing_staged_files=132,file_count=len(files),total_bytes=sum(x['bytes'] for x in files.values()),new_media_files=0,source_manifest_sha256=sha((F/'full-source-manifest.json').read_bytes()),qualification_sha256=sha((F/'cpu-validation-complete.json').read_bytes()),execution_freeze_sha256=sha((F/'execution-freeze-manifest.json').read_bytes()),files=files,package_directory=str(B),exact_new_user_authorization_required=True,prior952_authorization_already_fulfilled=True,epoch=time.time())
(D/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
verification=dict(passed=True,repository_private=True,HEAD=head,remote_HEAD=remote,files=len(files),bytes=plan['total_bytes'],new_media_files=0,preserved_history_text_members=len(history),source_omissions=len(omitted),relative_document_links_valid=True,Git_working_tree_copied=False,Git_staging_commit_push_executed=False,old132_unchanged=True,plan_sha256=sha((D/'plan.json').read_bytes()),epoch=time.time())
(D/'verification.json').write_text(json.dumps(verification,indent=2)+'\n');print(json.dumps(verification))
