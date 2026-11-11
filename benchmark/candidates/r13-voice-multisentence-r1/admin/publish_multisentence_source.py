"""Publish only this new qualified source/receipts; never upload old media."""
from pathlib import Path
from decimal import Decimal
import hashlib,json,subprocess,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-multisentence-20261111-r1'
S=P/'deployment/r13-voice-multisentence-study-20261111-r1'
R=P/'fyp-realtime-avatar'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf8',newline='\n') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
def git(*args,timeout=120):
 p=subprocess.run(['git',*args],cwd=R,capture_output=True,timeout=timeout)
 if 'push' in args:
  for suffix,data in [('stdout',p.stdout),('stderr',p.stderr)]:
   with (H/('source-push.'+suffix+'.log')).open('xb') as f:f.write(data)
 if p.returncode:raise RuntimeError((args,p.returncode,p.stderr.decode(errors='replace')[-2500:]))
 return p.stdout
assert not any((H/n).exists() for n in ('publication-plan.json','publication-pending.json','private-publication.json'))
assert not git('status','--porcelain').strip()
before=git('rev-parse','HEAD').decode().strip()
assert before=='4d0a072d90727036d354d67287fd7a4967b18a30'
assert git('ls-remote','origin','refs/heads/main').decode().split()[0]==before
b=read(H/'job.json');q=read(H/'cpu-validation-complete.json');s=read(H/'semantic-qualification.json');audit=read(H/'independent-final-audit.json');manifest=read(H/'voice-source-manifest.json')
assert q['passed'] and s['passed'] and audit['passed'] and s['multisentence_tests']==22 and s['native_prompt_cases']==24 and s['lifecycle_tests']==22
assert b['payload_sha256']==q['payload_sha256']==manifest['payload_sha256'] and b['qualification_sha256']==sha(H/'cpu-validation-complete.json')
status=read(H/'post-release-status.json');budget=read(H/'post-release-budget.json')
assert status['binding']==b and read(H/'release.json')['exit']==0
assert read(H/'monitor-lock-proof.json')['OS_lock_held'] and read(H/'monitor-process-check.json')['binding']==b
state=(status['scheduler'] or {}).get('JobState') or (status['accounting'][1] if status['accounting'] else 'UNKNOWN')
reason=(status['scheduler'] or {}).get('Reason');worst=Decimal(budget['settled_compute_cost'])+Decimal(budget['pending_reserved_cost'])
assert worst<=450 and Decimal(budget['noncompute_buffer'])==50 and worst+50<=500
prefix='benchmark/candidates/r13-voice-multisentence-r1';sources={};omitted={}
for n,digest in manifest['files'].items():
 assert sha(H/n)==digest
 if Path(n).suffix in ('.wav','.so','.12'):
  omitted[n]=dict(sha256=digest,reason='Existing full reference/CPU fixture/runtime library retained locally and on HPC; no repeat media/library upload.')
 else:sources[prefix+'/'+n]=H/n
proofs=set(q['evidence'])|set('cpu-validation-complete.json voice-source-manifest.json qualification-staged.json reference-execution-plan.json historical-read.json submission-preflight.json submission-attempt.json submission-result-local.json job.json reservation.json submission-intent.json release.json post-release-status.json post-release-budget.json monitor-launch.json monitor-process-check.json monitor-lock-proof.json source-freeze-final.json predecessor-integrity.json build-source-proof.json preparation-read-failures.json preparation-read-failure-r2.json operation-wrapper-proof.json submission-release-proof.json submit-held-execution.json release-execution.json submit-held.stdout.log submit-held.stderr.log release.stdout.log release.stderr.log'.split())
for n in proofs:
 if not n.endswith('.tar.gz'):sources[prefix+'/proofs/'+n]=H/n
for p in H.glob('*.py'):sources[prefix+'/tools/'+p.name]=p
for sub in ('admin','local-reference-probes-r1','qualification-run-r3','qualification-completion-r1','lifecycle-audit-r2','preparation-failure-r1'):
 for p in (H/sub).rglob('*'):
  if not p.is_file() or p.suffix in ('.wav','.pyc') or '__pycache__' in p.parts:continue
  if sub=='lifecycle-audit-r2' and p.parent!=H/sub:continue
  sources[prefix+'/'+p.relative_to(H).as_posix()]=p
for n in ('user-feedback.json','user-message-source.json','multisentence-plan.json','native-source-read/receipt.json'):
 sources[prefix+'/study/'+n]=S/n
for dest,src in sources.items():assert src.is_file() and not (R/dest).exists(),(dest,str(src))
backup=H/'publication-before';backup.mkdir()
for dest,src in sources.items():
 p=R/dest;p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as f:f.write(src.read_bytes())
paths=list(sources);n=prefix+'/omitted-existing-binaries.json';save(R/n,dict(files=omitted,new_media_files=0));paths.append(n)
en=f'''# Voice opening stability across six texts — job {b['job']}

The user has not selected a final voice. They hear S1/R1/R2 as similar, generally acceptable except for an unstable, buzzy opening. R3 sometimes sounds drawn out, R4/R6 rushed, and R5 is also promising but has the same concern on “早上好”. Perceived similarity does not establish byte identity: only the earlier R1/R2 pair was byte-identical. The user's request is to test more sentences before deciding whether the issue is specific to this sentence.

This private test predeclares 24 complete requests: six texts × two promising directions (S1 and R5) × two modes. Texts retain the original sentence, substitute the greeting, remove it, move “早上好” to the middle, and add two everyday utterances. One mode uses each original design description and seed 1001. The other supplies the complete unchanged original S1 or R5 WAV through the installed native reference_audio path, with plain target text, no ref_text and seed 1001. This is private reference-conditioned testing, not registration or a public selectable voice. The four cells rotate their starting order across texts. No retries, fragments, trimming, fades, denoising, volume adjustment or speed changes are applied. Reference conditioning may carry flaws from the reference; a description/seed does not guarantee an identical voice across sentences. One seed and six texts do not establish population prevalence or a causal mechanism.

At the recorded release check the new independently bound job was **{state} / {reason}**. It uses one H100, 12 CPUs and 240G, with a 3540-second soft deadline and 3600-second hard limit, maximum **2.40 CNY**, no renewal. Settled charges plus all reservations total **{worst} CNY**. The original 450 compute limit, full 50 noncompute buffer and 500 hard cap remain intact; no settled reservation or expired 818315 exception is reused. The actual submitted batch was checked byte-for-byte before one release.

Independent full CPU qualification binds {len(manifest['files'])} frozen source files, whole-module compilation, actual installed protocol/adapter/tokenizer checks for all 24 requests, 31 external source hashes and the original 95-model path/size plus configured supplemental-SHA gate. That is not a new complete hash of every weight. It also covers both unchanged 16-file AX/AY revisions (each 510 worker passes, 19 GPU-specific skips and 162 gateway cases), four CPU WebRTC calls, actual native presentation/natural tail/ordinary PCM/inventory/VAD behavior, 560 Silero frames, allocator/TTS/linker/HTTP/browser/entry checks and 22 lifecycle checks. The same cases run on multiple operating systems are not counted twice. Actual imports do not initialize CUDA or load models. CPU model, PCM, reference resolver, engine and scheduler substitutes are explicitly recorded, together with all warnings and failures. They do not establish speech quality or physical acceptance.

The new monitor performs export within its own process after terminal, owned cleanup, GPU release, an empty job line and one settlement. This removes the former export-child process boundary; the earlier 0xC000013A causes remain unknown and no runtime reliability fix is claimed yet. Old monitors and completed jobs are not restarted. Actual GPU admission, job/node/batch identity, frozen sources, TTS libraries/configuration, sampling SHA and service-ready must still pass at runtime. Full responses, partial responses and failures are retained and exported with per-file SHA checks.

Payload `{b['payload_sha256']}`; qualification `{b['qualification_sha256']}`; reservation `{b['reservation']}`. This publication includes only source and receipts, zero media. No voice is registered or publicly selected, no authentication is changed, and no production or previous frozen revision is replaced. The later approved-voice five-text preview and complete avatar demonstration require their own qualifications and budget. The previously delivered 817515 demo remains selected. Voice quality and overall r13 acceptance remain open.
'''
zh=f'''# 六句原文的开头稳定性测试：作业 {b['job']}

用户尚未选定最终声音。实际反馈为：S1/R1/R2听感相似，除开头不稳、带点磁音外其余还好；R3有时太拖，R4/R6太急；R5也不错，但“早上好”同样有磁音。听感相似不等于文件相同，旧结果仅R1/R2逐字节一致。本次按用户要求多测几句话，判断问题是否只出现在原句。

预声明24次完整请求：六段文本×S1/R5两个方向×两种方式。文本含原句、换问候、去掉问候、把“早上好”移至中间和两句日常表达。方式一沿用各原设计描述及seed1001；方式二通过实际原生reference_audio路径传完整未修改的S1/R5原WAV，目标只放纯文本、不传ref_text，seed1001。四组按文本轮换起始顺序。这是私有参考条件合成测试，不是登记或公开选声；不自动重试，不分片，不裁切、淡入、降噪、调音量或变速。参考可能携带原问题；相同描述和seed不保证跨句音色完全相同，单seed六句话也不足以证明普遍率或因果。

释放后记录状态 **{state} / {reason}**。新独立作业1H100、12核、240G，3540秒软限、3600秒硬限，最多 **2.40元**，不续租。结算加全部预留 **{worst}元**，保留原450计算限、50非计算缓冲与500硬上限，不复用已结算预留或818315失效授权。实际提交batch逐字节核对后仅释放一次。

完整独立CPU资格绑定{len(manifest['files'])}个冻结文件及整模块编译，实际协议/adapter/tokenizer验证24次请求，31份外部源码SHA，原95模型按路径/大小及配置补充SHA核查，不冒称全部权重新哈希。两份AX/AY各保留原16文件，各510worker通过/19GPU专用跳过/162gateway；还含四通CPU WebRTC、native呈现/自然尾/普通PCM/库存/VAD、560Silero帧、allocator/TTS/linker/HTTP/浏览器/入口及22项生命周期检查。同一检查跨平台不重复累计。实际import未初始化CUDA或载模型；CPU模型、PCM、参考解析器、engine和scheduler替身均明确记录，所有警告与失败保留，不能代替真实声音或物理验收。

新监控在真实终态、归属进程退出、GPU释放、本线空及一次结算后，在自身进程内执行导出，去掉旧export子进程边界。旧0xC000013A原因仍未知，不预先宣称故障已修复，不重启旧监控或已结束作业。运行仍须实际GPU准入、job/node/batch、冻结源码、三TTS库/配置、sampling SHA及service-ready。全部完整响应、部分响应和失败按原字节保存并逐SHA导出。

payload `{b['payload_sha256']}`；资格 `{b['qualification_sha256']}`；预留 `{b['reservation']}`。此发布仅源码/回执，零媒体；未登记/公开选声、未改认证/生产或旧冻结revision。用户认可后原认证五句试听与完整数字人demo仍须另行资格及预算；已交付817515 demo保持选用。声音改善与r13整体验收仍未完成。
'''
for n,body in [('docs/R13_VOICE_MULTISENTENCE.md',en),('docs/R13_VOICE_MULTISENTENCE.zh-CN.md',zh)]:
 with (R/n).open('x',encoding='utf8',newline='\n') as f:f.write(body)
 paths.append(n)
n='benchmark/r13-voice-multisentence.json'
save(R/n,dict(binding=b,phase='private_24_request_six_text_comparison',state=state,reason=reason,CPU_qualified=True,GPU_quality_accepted=False,registered_voices=0,new_media_files=0,old_reference_bytes_preserved=True,budget_commitment_cny=str(worst),previous_result_commit=before,source_files={n:sha(p) for n,p in sources.items()},epoch=time.time()));paths.append(n)
for n in ('README.md','README.zh-CN.md','docs/R13_TRANSITION_PILOT.md','docs/R13_TRANSITION_PILOT.zh-CN.md','.gitattributes'):
 p=R/n;back=backup/n;back.parent.mkdir(parents=True,exist_ok=True)
 with back.open('xb') as f:f.write(p.read_bytes())
 if n=='.gitattributes':extra='\n'+prefix+'/** -text\n'
 else:
  link=('' if n.startswith('docs/') else 'docs/')+'R13_VOICE_MULTISENTENCE'+('.zh-CN' if 'zh-CN' in n else '')+'.md'
  extra=f'\n\n当前声音测试：[S1/R5六句开头稳定性，作业{b["job"]}]({link})。24次私有完整请求，独立CPU资格通过、最多2.40元；尚未选定、登记或替换数字人声音。\n' if 'zh-CN' in n else f'\n\nCurrent voice test: [S1/R5 opening stability across six texts, job {b["job"]}]({link}). 24 private complete requests, full independent CPU qualification, maximum 2.40 CNY; no final selection, registration or avatar voice replacement.\n'
 with p.open('a',encoding='utf8',newline='\n') as f:f.write(extra)
 paths.append(n)
assert not any(Path(n).suffix.lower() in ('.wav','.mp4','.webm','.png','.jpg') for n in paths)
save(H/'publication-plan.json',dict(before=before,paths=paths,source_files={n:sha(p) for n,p in sources.items()},omitted_existing_binaries=omitted,new_media_files=0,epoch=time.time()))
git('add','-f','--',*paths)
assert set(git('diff','--cached','--name-only','-z').decode().rstrip('\0').split('\0'))==set(paths)
proof=[]
for n,p in sources.items():
 raw=git('show',':'+n);assert raw==p.read_bytes(),n
 proof.append(dict(path=n,source_sha256=sha(p),index_sha256=hashlib.sha256(raw).hexdigest()))
save(H/'source-publication-byte-proof.json',dict(passed=True,files=proof,new_media_files=0,omitted_binaries=len(omitted),epoch=time.time()))
git('commit','-m',f'Qualify six-text S1/R5 voice comparison ({b["job"]})')
commit=git('rev-parse','HEAD').decode().strip();save(H/'publication-pending.json',dict(state='committed_push_pending',commit=commit,epoch=time.time()))
git('-c','http.version=HTTP/1.1','push','origin','HEAD:main',timeout=180)
remote=git('ls-remote','origin','refs/heads/main').decode().split()[0]
assert remote==commit and not git('status','--porcelain').strip()
receipt=dict(state='complete',job=b['job'],commit=commit,remote_head=remote,push_exit=0,remote_HEAD_verified=True,working_tree_clean=True,new_media_files=0,old_media_unchanged=True,files=len(paths),byte_proof='source-publication-byte-proof.json',epoch=time.time())
save(H/'private-publication.json',receipt);print(json.dumps(receipt))
