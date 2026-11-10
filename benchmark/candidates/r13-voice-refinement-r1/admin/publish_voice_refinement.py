"""Publish the new qualified female reference source once, with no media."""
from pathlib import Path
from decimal import Decimal
import hashlib,json,subprocess,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-refinement-20261110-r1';repo=P/'fyp-realtime-avatar'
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
before=git('rev-parse','HEAD').decode().strip();assert before=='55335bca8051655aeac1c03342ffb4134e88d0a2'
assert git('ls-remote','origin','refs/heads/main').decode().split()[0]==before
b=read(H/'job.json');q=read(H/'cpu-validation-complete.json');s=read(H/'semantic-qualification.json');a=read(H/'independent-final-audit.json');frozen=read(H/'voice-source-manifest.json')
assert q['passed'] and s['passed'] and a['passed'] and q['phase']=='references'
assert b['payload_sha256']==q['payload_sha256']==frozen['payload_sha256'] and b['qualification_sha256']==sha(H/'cpu-validation-complete.json')
status=read(H/'post-release-status.json');budget=read(H/'post-release-budget.json')
assert status['binding']==b and read(H/'release.json')['exit']==0
state=(status['scheduler'] or {}).get('JobState') or (status['accounting'][1] if status['accounting'] else 'UNKNOWN');reason=(status['scheduler'] or {}).get('Reason')
worst=Decimal(budget['settled_compute_cost'])+Decimal(budget['pending_reserved_cost'])
assert worst<=450 and Decimal(budget['noncompute_buffer'])==50
prefix='benchmark/candidates/r13-voice-refinement-r1';sources={};omitted={}
for n,digest in frozen['files'].items():
    assert sha(H/n)==digest
    if Path(n).suffix in ('.wav','.so','.12'):
        omitted[n]=dict(sha256=digest,reason='Existing CPU fixture or runtime library retained locally and on HPC; no repeat media/library upload.')
    else:sources[prefix+'/'+n]=H/n
proofs=set(q['evidence'])|{'cpu-validation-complete.json','voice-source-manifest.json','qualification-staged.json','reference-execution-plan.json','historical-read.json','historical-proof-read.json','initial-readonly-state.json','submission-preflight.json','submission-attempt.json','submission-result-local.json','job.json','reservation.json','submission-intent.json','release.json','post-release-status.json','post-release-budget.json','monitor-launch.json','monitor-process-check.json','monitor-lock-proof.json','source-freeze-final.json','predecessor-integrity.json','runtime-differential-proof.json','build-source-proof.json','preparation-read-failures.json','submission-release-proof.json','submit-held-execution.json','release-execution.json','submit-held.stdout.log','submit-held.stderr.log','release.stdout.log','release.stderr.log'}
for n in proofs:
    if n.endswith('.tar.gz'):continue
    sources[prefix+'/proofs/'+n]=H/n
for p in H.glob('*.py'):sources[prefix+'/tools/'+p.name]=p
for sub in ('admin','local-reference-probes-r1','qualification-run-r3','lifecycle-audit-r2'):
    for p in (H/sub).rglob('*'):
        if p.is_file() and p.suffix not in ('.wav','.pyc') and ('__pycache__' not in p.parts):
            # Lifecycle fixture roots are retained locally; publish actual audit source and receipt/log.
            if sub=='lifecycle-audit-r2' and p.parent!=H/sub:continue
            sources[prefix+'/'+p.relative_to(H).as_posix()]=p
feedback=P/'deployment/r13-voice-selection-study-20261110-r1/s1-feedback-study-20261110-r1'
for n in ('user-feedback.json','next-reference-comparison-plan.json','s1-signal-inspection.json'):
    sources[prefix+'/user-feedback/'+n]=feedback/n
sources[prefix+'/user-feedback/reference-image-request.json']=feedback.parent/'reference-image-request-20261110.json'
for dest,src in sources.items():assert src.is_file() and not (repo/dest).exists(),(dest,src)
backup=H/'publication-before';backup.mkdir()
for dest,src in sources.items():
    p=repo/dest;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(src.read_bytes())
paths=list(sources);n=prefix+'/omitted-existing-binaries.json';save(repo/n,dict(files=omitted,new_media_files=0));paths.append(n)
en=f'''# S1 female voice refinement — job {b['job']}

The user prefers the direction of sample S1, but finds its delivery announcer-like and its opening “早上好” unsteady or buzzy. Their later clarification supersedes the earlier word “noise”: no background-noise diagnosis has been established. S1 remains intact and is not a final approved voice or registered reference. Female voices now take priority for the requested female avatar; male candidates are preserved for possible later use.

This separate job makes six predeclared complete requests with the same spoken sentence: two original-description seed-1001 observations, then two everyday-conversation descriptions at seeds 1001 and 1002. Both baseline observations are planned measurements, not automatic retries. Equal seeds, HTTP timing or distinct output hashes do not establish a perceptual cause, voice identity or improvement. Every raw response and failure is retained without trimming, denoising, fades, gain changes or speed changes. Descriptions are used only for offline reference design, never for ordinary continuous replies. There is no registration, public-catalog change or avatar run in this phase.

At the recorded release check the job was **{state} / {reason}**. The independently bound job uses one ordinary H100, 12 CPUs and 240G, with a 3540-second soft limit and 3600-second hard limit, maximum **2.40 CNY** and no renewal. It has one new reservation, not the settled 819398 reservation. The expired 818315 buffer exception is not reused. Settled costs plus all reservations total **{worst} CNY**, within the original 450 compute limit, with the full 50 noncompute buffer and total 500 cap retained. The actual submitted script was compared byte-for-byte before the single release. The strict parser now handles only the previously observed exact unallocated single-node PENDING range form; running admission and all original ownership/resource gates remain intact.

The new manifest binds 218 source files and whole-module compilation. Full independent qualification checks 29 actual HPC source hashes and the original 95-model path/size and configured supplemental-SHA gate; it does not claim a new full hash of every model weight. AX and AY each preserve their original 16 revision files, pass 510 worker cases with 19 GPU-specific skips, and 162 gateway cases. Evidence includes 55 controller, 8 entry, 14 admission, 20 real Chromium navigation, 15 TTS/linker cases, allocator checks, 560 real Silero frames with 12 resets and 1120 state-array checks, legacy A/V/W dual-Conda HTTP, and four CPU WebRTC conversations covering inventory, ordinary PCM, native presentation and natural tails. The new reference checks include 39 reference cases, 16 refinement transport/order cases, 36 pending-state conflict cases, 37 strict-scope cases, the retained 40 runtime/19 entry/40 selector cases, 12 actual gateway authorization/registration/preview route checks and 18 lifecycle/transport cases. Repeated execution across operating systems is not added to the unique case count.

Actual original VoxCPM adapter/proxy and valid AY fast_sr imports passed without initializing CUDA or loading models. CPU model/PCM/Slurm/RTP substitutes are explicit. Whole-module checks retain the failed AZ import-order counterexample; that old frozen payload is not modified or rerun. Old failures and new preparation-read failures remain available. CPU success does not establish H100 quality, naturalness, performance, memory usage or physical acceptance. The runtime still requires actual GPU UUID and empty-process admission, exact job/node/batch scope, original TTS libraries/configuration, actual sampling SHA and service-ready evidence. The single hidden monitor settles and exports only after real terminal state, owned cleanup, GPU release and an empty job line, then checks every exported SHA.

Payload `{b['payload_sha256']}`; qualification `{b['qualification_sha256']}`; reservation `{b['reservation']}`. This publication contains source and receipts only, with no media upload. Original S1 and all six 819398 files remain unchanged.

After verified export, the complete new samples must be compared with S1 for everyday delivery, opening steadiness, spoken text, unwanted description reading and cutoff. User preference remains required before final voice approval. Approved references still require a separately qualified original authenticated registration/ready path and five same-text auditions. The later complete avatar demo must use the original woman in a black dress with both hands in front (`official_neutral.png`, SHA `7f9c1d2567ca391200b1a76b2e07442111d4472493411b59195f80872d078550`) and retain full p11/p12 ongoing-action interruption, old-task stop, complete new task, recovery and natural tail with both voices and all waits. A separate full 3-GPU/120-minute reservation does not fit the current compute margin; prepare it fully and recheck the real ledger before any needed user budget decision. The delivered 817515 demo remains selected and is not resent. Voice improvement and overall r13 acceptance remain open.
'''
zh=f'''# S1女声优化：作业 {b['job']}

用户偏好S1的方向，但认为有“播音腔”，尤其“早上好”有“声音有点不稳，有点磁音”的感觉。后续更正优先于此前“杂音”的说法，未确诊为背景噪音。保留S1完整原件；偏好不等于最终声音或参考登记批准。当前女性图片优先女声，男声原件保留至以后男性参考图需求。

本独立任务预声明六次完整请求，同一句原文：原描述seed1001两次对照，加两种日常聊天描述各seed1001/1002。两次基线是计划内独立观察，不是自动重试；相同seed、HTTP时延或不同SHA不证明音色身份、原因或改善。保留全部原始响应和失败，不裁开头、不降噪、不淡入、不调音量或速度隐藏问题。描述仅用于离线设计参考，不进入普通连续回复。本阶段不登记、不改公开列表、不跑数字人。

释放后记录状态 **{state} / {reason}**。普通1H100、12核、240G，3540秒软限/3600秒硬限，最多 **2.40元**，不续租。本次只有一笔新独立预留，不复用已结算819398预留或失效的818315缓冲授权。结算加全部预留 **{worst}元**，原450计算限、50非计算缓冲及500总硬限保留。释放前实际batch与冻结文件逐字节相等，只释放一次。严格状态解析仅加入原已观察到的精确单节点未分配PENDING范围格式，运行准入与owner/资源门不变。

新manifest绑定218源码并整模块编译；29份实际HPC源码逐SHA，原95模型按路径/大小与配置补充SHA核查，未冒称全部权重新哈希。AX/AY各保留原16文件，各510worker通过、19GPU专用跳过、162gateway通过。完整资格包括55controller、8入口、14准入、20真实Chromium导航、15TTS/linker、allocator、560真实Silero/12reset/1120数组、旧A/V/W双Conda HTTP和四通CPU WebRTC库存/普通PCM/native呈现/自然尾。新检查含39参考、16优化请求/传输/顺序、36PENDING冲突、37严格scope、原40运行/19入口/40选声、12实际gateway认证登记试听路由和18生命周期/传输；同一检查重复执行或跨系统不重复累计。

实际原VoxCPM adapter/proxy与有效AY fast_sr导入通过，CUDA未初始化、未载模型。model/PCM/Slurm/RTP替身范围明确；整模块编译保留旧AZ导入次序反例，不改或重测旧失败冻结包。全部旧失败及本轮准备读取错误保留。CPU通过不等于H100声音自然度、开头稳定性、性能、显存或物理验收。实际运行仍需GPU UUID/空进程、确切job/node/batch、原TTS三库/配置、实际sampling SHA及service-ready新回执。唯一隐藏监控只在真实终态、归属进程退出、GPU释放、本线空后一次结算/导出及逐SHA。

payload `{b['payload_sha256']}`；资格 `{b['qualification_sha256']}`；预留 `{b['reservation']}`。本次仅发布源码与回执，无媒体上传，S1和819398六段原件全部不变。

导出后完整对照S1听审，核日常语气、“早上好”稳定性、原文、是否念出描述及截断，由用户决定是否批准。获准后另行资格化原认证登记/ready与五句同文案试听。后续完整demo指定黑裙、双手身前原图official_neutral.png，SHA `7f9c1d2567ca391200b1a76b2e07442111d4472493411b59195f80872d078550`，并核完整p11/p12动作中打断、停旧任务、完整新任务及恢复自然尾，双方声与全部等待保留。单独3GPU/120分钟当前不满足原计算余额，应先完成可审查准备并重读真实账本，再处理必要预算决定。已交付817515 demo继续选用、不重发；声音改善及r13整体验收仍未完成。
'''
for n,body in [('docs/R13_VOICE_REFINEMENT.md',en),('docs/R13_VOICE_REFINEMENT.zh-CN.md',zh)]:
    p=repo/n;assert not p.exists();p.write_text(body,'utf8');paths.append(n)
n='benchmark/r13-voice-refinement.json';save(repo/n,dict(binding=b,phase='female_reference_refinement_only',state=state,reason=reason,source_payload_sha256=b['payload_sha256'],CPU_qualified=True,GPU_quality_accepted=False,registered_voices=0,new_media_files=0,old_S1_preserved=True,budget_commitment_cny=str(worst),previous_result_commit=before,source_files={n:sha(p) for n,p in sources.items()},epoch=time.time()));paths.append(n)
for n in ('README.md','README.zh-CN.md','docs/R13_TRANSITION_PILOT.md','docs/R13_TRANSITION_PILOT.zh-CN.md','.gitattributes'):
    p=repo/n;back=backup/n;back.parent.mkdir(parents=True,exist_ok=True);back.write_bytes(p.read_bytes())
    if n=='.gitattributes':extra='\nbenchmark/candidates/r13-voice-refinement-r1/** -text\n'
    else:
        link=('' if n.startswith('docs/') else 'docs/')+'R13_VOICE_REFINEMENT'+('.zh-CN' if 'zh-CN' in n else '')+'.md'
        extra=f'\n\n当前声音需求：[S1女声自然语气与开头稳定性对照，作业{b["job"]}]({link})。独立完整CPU资格通过，最多2.40元；保留原S1，实际声音改善与完整双手身前女性demo待核。\n' if 'zh-CN' in n else f'\n\nCurrent voice request: [S1 female delivery and opening-stability comparison, job {b["job"]}]({link}). Full independent CPU qualification passed, maximum 2.40 CNY; original S1 is retained and real voice improvement plus the requested female-avatar demo remain unverified.\n'
    with p.open('a',encoding='utf8') as f:f.write(extra)
    paths.append(n)
save(H/'publication-plan.json',dict(before=before,paths=paths,source_files={n:sha(p) for n,p in sources.items()},omitted_existing_binaries=omitted,new_media_files=0,epoch=time.time()))
git('add','-f','--',*paths)
assert set(git('diff','--cached','--name-only','-z').decode().rstrip('\0').split('\0'))==set(paths)
proof=[]
for n,p in sources.items():
    raw=git('show',':'+n);assert raw==p.read_bytes(),n;proof.append(dict(path=n,source_sha256=sha(p),index_sha256=hashlib.sha256(raw).hexdigest()))
save(H/'source-publication-byte-proof.json',dict(passed=True,files=proof,new_media_files=0,omitted_binaries=len(omitted),epoch=time.time()))
git('commit','-m',f'Qualify S1 female voice refinement ({b["job"]})')
commit=git('rev-parse','HEAD').decode().strip();save(H/'publication-pending.json',dict(state='committed_push_pending',commit=commit,epoch=time.time()))
git('-c','http.version=HTTP/1.1','push','origin','HEAD:main',timeout=180)
remote=git('ls-remote','origin','refs/heads/main').decode().split()[0]
assert remote==commit and not git('status','--porcelain').strip()
receipt=dict(state='complete',job=b['job'],commit=commit,remote_head=remote,push_exit=0,remote_HEAD_verified=True,working_tree_clean=True,new_media_files=0,old_media_unchanged=True,files=len(paths),byte_proof='source-publication-byte-proof.json',epoch=time.time())
save(H/'private-publication.json',receipt);print(json.dumps(receipt))
