"""Publish this new reference deployment once; no old or new media uploads."""
from pathlib import Path
from decimal import Decimal
import hashlib,json,subprocess,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-audition-20261110-r2';repo=P/'fyp-realtime-avatar'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
def git(*args,timeout=120):
 p=subprocess.run(['git',*args],cwd=repo,capture_output=True,timeout=timeout)
 if 'push' in args:
  (H/'source-push.stdout.log').write_bytes(p.stdout);(H/'source-push.stderr.log').write_bytes(p.stderr)
 if args[:1]==('ls-remote',):(H/'source-remote-head.txt').write_bytes(p.stdout)
 if p.returncode:raise RuntimeError((args,p.returncode,p.stderr.decode(errors='replace')[-2500:]))
 return p.stdout
assert not (H/'publication-pending.json').exists() and not (H/'private-publication.json').exists()
assert not git('status','--porcelain').strip()
before=git('rev-parse','HEAD').decode().strip();assert before=='1e49fa12bba3e1f16a1deaf6d610393ed3058a83'
assert git('ls-remote','origin','refs/heads/main').decode().split()[0]==before
b=read(H/'job.json');q=read(H/'cpu-validation-complete.json');s=read(H/'semantic-qualification.json')
a=read(H/'independent-final-audit.json');frozen=read(H/'voice-source-manifest.json')
assert q['passed'] and s['passed'] and a['passed'] and q['phase']=='references'
assert b['payload_sha256']==q['payload_sha256']==frozen['payload_sha256']
assert b['qualification_sha256']==sha(H/'cpu-validation-complete.json')
status=read(H/'post-release-status.json');budget=read(H/'post-release-budget.json')
assert status['binding']==b and read(H/'release.json')['exit']==0
state=(status['scheduler'] or {}).get('JobState') or (status['accounting'][1] if status['accounting'] else 'UNKNOWN')
reason=(status['scheduler'] or {}).get('Reason')
worst=Decimal(budget['settled_compute_cost'])+Decimal(budget['pending_reserved_cost'])
assert worst<=450 and Decimal(budget['noncompute_buffer'])==50
prefix='benchmark/candidates/r13-voice-audition-r2';sources={};omitted={}
for n,digest in frozen['files'].items():
 assert sha(H/n)==digest
 if Path(n).suffix in ('.wav','.so','.12'):
  omitted[n]=dict(sha256=digest,reason='Existing CPU fixture or existing runtime library; retained locally and on HPC, no duplicate media or library publication.')
 else:sources[prefix+'/'+n]=H/n
proofs=set(q['evidence'])|{'cpu-validation-complete.json','voice-source-manifest.json','qualification-staged.json','reference-execution-plan.json','reference-runtime-source.json','historical-read.json','initial-readonly-state.json','submission-preflight.json','submission-attempt.json','submission-result-local.json','job.json','reservation.json','submission-intent.json','release.json','post-release-status.json','post-release-budget.json','monitor-launch.json','monitor-process-check.json','monitor-lock-proof.json','source-freeze-final.json','predecessor-rejection.json','reservation-adoption.json','local-permission-failure.json','line-ending-correction-r1/before.json','line-ending-correction-r1/driver-failure.json','line-ending-correction-r1/driver-failure-2.json','line-ending-correction-r1/complete.json'}
for n in proofs:
 if n.endswith('.tar.gz'):continue
 assert n!='preflight-actual-imports-r2.json'
 if n in ('operator.py','export.py','monitor.py'):continue
 sources[prefix+'/proofs/'+n]=H/n
for p in H.glob('*.py'):sources[prefix+'/tools/'+p.name]=p
for p in (H/'post-submit-control-r1').rglob('*'):
 if p.is_file():sources[prefix+'/post-submit-control-r1/'+p.relative_to(H/'post-submit-control-r1').as_posix()]=p
for n in ('post-submit-raw-reconciliation.json','submit-held.stdout.log','submit-held.stderr.log'):
 sources[prefix+'/proofs/'+n]=H/n
for dest,src in sources.items():assert src.is_file() and not (repo/dest).exists(),(dest,src)
backup=H/'publication-before';backup.mkdir()
for dest,src in sources.items():
 p=repo/dest;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(src.read_bytes())
paths=list(sources)
manifest_name=prefix+'/omitted-existing-binaries.json'
save(repo/manifest_name,dict(files=omitted,new_media_files=0));paths.append(manifest_name)
en=f'''# Voice reference generation — job {b['job']}

The user asked for both male and female voices, with listening before selection, because the current speech sounds too synthetic. This independent job generates six complete reference attempts: two described voice profiles with three seeds each, using the same Mandarin sentence. A profile or seed does not prove the perceived gender or naturalness. All original responses and failures are retained. Nothing is registered or added to the public voice list in this phase.

At the recorded post-release check the job was **{state} / {reason}**. One ordinary H100, 12 CPUs and 240G host memory, a 3540-second soft limit and 3600-second hard limit, maximum **2.40 CNY**, with no renewal, automatic retries, overwrite or automatic reference selection. The actual submitted batch script was read back before its one release. The original 450 CNY compute limit and 50 CNY noncompute buffer remain intact; settled plus all reservations is **{worst} CNY** under the total 500 CNY cap. The expired 818315 buffer exception is not reused. The first 24-CPU/256G sbatch was explicitly rejected by the site policy before creating a job. Its immutable source and receipt remain preserved. This independent correction passed actual sbatch --test-only with no CPU or memory overrides, and reuses only that exact unbound 2.40 CNY reservation after checking the live rejection, empty matching queue/accounting and current ledger. No second reservation and no fabricated settlement were made.

The new source map binds 218 files, compiles whole Python modules, checks 29 actual HPC source bindings and runs the original 95-model inventory gate (path/size and configured supplement SHA, not a claim that every weight file was newly byte-hashed). Both independent AX/AY CPU baselines preserve the original 16 revision files. Each passed 510 worker cases, with 19 GPU-only skips, and 162 gateway cases. Full CPU evidence includes 55 controller cases, 8 entry cases, 14 admission cases, 20 real Chromium navigations, 15 TTS/linker cases, allocator checks, 560 real Silero frames/12 resets/1120 state-array checks, legacy A/V/W dual-Conda HTTP, and four CPU WebRTC sessions covering inventory, ordinary PCM, strict native presentation and natural tails. New reference checks cover 39 cases plus 12 reservation-adoption cases, 37 strict scope cases, the original 40 runtime and 19 entry cases, 40 selector cases, 12 actual gateway authorization/registration/preview cases and 13 lifecycle/transport cases. Repeated runs and operating systems are not additional unique cases.

Actual imports include the unchanged original service, VoxCPM adapter and valid AY fast_sr. CUDA was not initialized and no model was loaded during qualification. Model, PCM, scheduler and RTP fixtures remain explicit. CPU success does not establish H100 output quality, naturalness, latency, memory or physical audiovisual acceptance. Earlier import timeouts, fixture errors, the Windows-to-Linux path failure, the rejected 24-CPU request, the 256G memory resource-check failure and the CRLF script/test-preparation failures are preserved; the current literal POSIX-path checks and real remote transport pass. The failed 818315 AZ payload remains unchanged and is not retried.

The controller requires actual allocated GPU identity and empty compute-process admission, exact job/node/batch scope, the original TTS libraries/configuration and actual sampling-artifact SHA, then actual service readiness. The unique monitor only observes and, after verified terminal state/release/owned cleanup/empty lane, settles and exports once with every-file SHA. Payload `{b['payload_sha256']}`, qualification `{b['qualification_sha256']}`, reservation `{b['reservation']}`. This source publication contains no media; existing fixtures and runtime libraries are referenced by SHA instead of uploaded again.

After export, listen to every complete reference and check spoken text, descriptions read aloud, clipping and truncation. Only reviewed references may enter a separately qualified original authenticated registration/ready path and five same-text auditions against the current voice. The user then chooses. Full ongoing p11/p12 action interruption, old-task stop, complete new task and recovery/natural tail remain required in a separate full-avatar run. The delivered 817515 demo remains selected; no newer recording is assumed better. Voice improvement and overall r13 acceptance remain unverified.
'''
zh=f'''# 声音参考生成：作业 {b['job']}

用户要求“男女声都提供，先试听再选”，希望减少当前声音的AI味。本次独立任务用同一句普通话生成六次完整参考：两种声音描述各三个seed。描述和seed不证明实际听感、性别或自然度；全部原始输出和失败保留。本阶段不登记音色、不修改公开声音列表。

释放后真实状态为 **{state} / {reason}**。普通1张H100、12核和240G主机内存，3540秒软限、3600秒硬限，最多 **2.40元**，不续租、不自动重试、不覆盖、不自动选声。释放前核实实际提交的batch脚本，只释放一次。原450元计算限和50元非计算缓冲保留，累计结算加全部预留 **{worst}元**，总硬限500元；不复用818315已用完的缓冲授权。首次24核/256G的sbatch被集群策略明确拒绝，未生成作业，原包及回执保留。新独立12核/240G候选通过真实sbatch --test-only，不靠命令行覆盖资源；只有核原拒绝/本线队列与accounting空/当前账本后才复用原未绑定的2.40元预留，不新增预留或虚构结算。

新source map绑定218文件，整模块compile，29份实际HPC源码逐SHA，原95模型准入按路径/大小及配置的补充SHA核实，未冒称全部权重逐字节重算。独立AX/AY各保留原16文件，各510 worker通过、19 GPU专用跳过、162 gateway通过。完整CPU证据包括55 controller、8入口、14准入、20真实Chromium导航、15 TTS/linker、allocator、560真实Silero/12reset/1120状态数组、旧A/V/W双Conda HTTP，以及四通CPU WebRTC库存/普通PCM/strict native呈现/自然尾。新参考39用例与12预留复用用例、37严格scope、原40运行/19入口、40选声、12实际gateway认证/登记/试听、13生命周期/跨系统传输检查通过；重复执行和两个系统不重复累计。

实际导入原service、VoxCPM adapter和有效AY fast_sr；资格期间CUDA未初始化、无模型载入。model、PCM、Slurm和RTP替身明确保留，CPU通过不等于H100声音质量、自然度、时延、显存或物理声画验收。先前整模块导入超时、fixture错误、Windows到Linux路径失败、24核提交拒绝、256G资源预检失败和CRLF及测试准备失败证据均保留；本次字面POSIX路径负例及真实远端入口已通过。818315失败AZ冻结包不改、不自动重测。

控制器必须核实际分配GPU身份、空计算进程准入、确切job/node/batch scope、原TTS配置及库、实际sampling SHA和真实service-ready。唯一监控只观察，在真实终态/释放/归属进程退出/本线队列空后一次结算、一次导出、逐文件SHA。payload `{b['payload_sha256']}`，资格 `{b['qualification_sha256']}`，预留 `{b['reservation']}`。本次源码发布无媒体，旧CPU音频fixture和运行库保留SHA引用，不重复上传。

导出后逐段听审全部参考，核文案完整、是否念出描述、爆音和截断。通过后才能独立资格化原认证登记/ready路径，生成现有声与候选声五句同文案试听，再由用户选择。完整p11/p12旧回答/动作进行中打断、停旧任务、完整新任务及恢复/自然尾仍需单独完整数字人实测。已交付817515 demo继续保留，不凭录制日期新判断更好；声音改善与r13整体验收均未完成。
'''
en+='\nThe real sbatch accepted job 819398 and bound its existing reservation before the local status command failed on pending NumNodes=1-1. No repeat submission occurred. Slurm 23.11.11 prints pending node requests as a min/max range ([official formatter](https://github.com/SchedMD/slurm/blob/slurm-23-11-11-1/src/api/job_info.c#L649-L665)). A separate administrative adapter, checked by 37 actual-record and conflict cases and live read-only verification, permits only this exact unallocated single-node pending form while preserving the raw fields. All original 218 payload files and qualification bytes remain unchanged, and runtime/running admission is untouched. The only monitor is monitor-adapted.py, with post-submit-control-r1/operator_adapter.py and export-adapted.py; the original three files and failed status receipt remain preserved.\n'
zh+='\n实际sbatch已接受819398并绑定原预留，随后本地状态解析因PENDING的NumNodes=1-1退出1；没有重复提交。Slurm23.11.11官方formatter将待分配节点数量输出为最小/最大范围。另建管理层适配经37项真实原始字段/冲突负例及实际只读核实，只允许精确单节点、未分配的PENDING形式，并保留原始字段。原218文件和资格逐字节不变，运行时准入完全不改。唯一监控monitor-adapted.py，管理入口post-submit-control-r1/operator_adapter.py，导出export-adapted.py；原三文件和失败回执全部保留。\n'
for name,body in [('docs/R13_VOICE_AUDITION.md',en),('docs/R13_VOICE_AUDITION.zh-CN.md',zh)]:
 p=repo/name;assert not p.exists();p.write_text(body,'utf8');paths.append(name)
n='benchmark/r13-voice-audition.json';save(repo/n,dict(binding=b,phase='references_only',state=state,reason=reason,source_payload_sha256=b['payload_sha256'],CPU_qualified=True,GPU_quality_accepted=False,registered_voices=0,reviewed_new_voices=0,new_media_files=0,budget_commitment_cny=str(worst),previous_result_commit=before,source_files={n:sha(p) for n,p in sources.items()},epoch=time.time()));paths.append(n)
for n in ('README.md','README.zh-CN.md','docs/R13_TRANSITION_PILOT.md','docs/R13_TRANSITION_PILOT.zh-CN.md','.gitattributes'):
 p=repo/n;old=p.read_bytes();back=backup/n;back.parent.mkdir(parents=True,exist_ok=True);back.write_bytes(old)
 if n=='.gitattributes':extra='\nbenchmark/candidates/r13-voice-audition-r2/** -text\n'
 else:
  link=('' if n.startswith('docs/') else 'docs/')+'R13_VOICE_AUDITION'+('.zh-CN' if 'zh-CN' in n else '')+'.md'
  extra=f'\n\n当前声音需求：[六次男女声参考生成，作业{b["job"]}]({link})。独立CPU资格通过，最多2.40元；实际听审、正式试听与完整动作打断仍待完成。\n' if 'zh-CN' in n else f'\n\nCurrent voice request: [six designed voice references, job {b["job"]}]({link}). Independent CPU qualification passed, maximum 2.40 CNY; listening, same-text auditions and full action interruption remain pending.\n'
 with p.open('a',encoding='utf8') as f:f.write(extra)
 paths.append(n)
save(H/'publication-plan.json',dict(before=before,paths=paths,source_files={n:sha(p) for n,p in sources.items()},omitted_existing_binaries=omitted,new_media_files=0,epoch=time.time()))
git('add','-f','--',*paths)
assert set(git('diff','--cached','--name-only','-z').decode().rstrip('\0').split('\0'))==set(paths)
proof=[]
for n,p in sources.items():
 raw=git('show',':'+n);assert raw==p.read_bytes(),n;proof.append(dict(path=n,source_sha256=sha(p),index_sha256=hashlib.sha256(raw).hexdigest()))
save(H/'source-publication-byte-proof.json',dict(passed=True,files=proof,new_media_files=0,omitted_binaries=len(omitted),epoch=time.time()))
git('commit','-m',f'Qualify six voice reference requests ({b["job"]})')
commit=git('rev-parse','HEAD').decode().strip();save(H/'publication-pending.json',dict(state='committed_push_pending',commit=commit,epoch=time.time()))
git('-c','http.version=HTTP/1.1','push','origin','HEAD:main',timeout=180)
remote=git('ls-remote','origin','refs/heads/main').decode().split()[0]
assert remote==commit and not git('status','--porcelain').strip()
receipt=dict(state='complete',job=b['job'],commit=commit,remote_head=remote,push_exit=0,remote_HEAD_verified=True,working_tree_clean=True,new_media_files=0,old_media_unchanged=True,files=len(paths),byte_proof='source-publication-byte-proof.json',epoch=time.time())
save(H/'private-publication.json',receipt)
print(json.dumps(receipt))
