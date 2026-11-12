"""Prepare a new private publication package without touching the Git checkout/index."""
from pathlib import Path
import ast,hashlib,json,subprocess,time
H=Path(__file__).resolve().parent;P=H.parent.parent;G=P/'fyp-realtime-avatar';D=H/'publication-preparation-r1';D.mkdir(exist_ok=False)
sha=lambda b:hashlib.sha256(b).hexdigest()
head=subprocess.check_output(['git','-C',str(G),'rev-parse','HEAD'],text=True).strip();index=subprocess.check_output(['git','-C',str(G),'diff','--cached','--raw','-z']);assert head=='fc2f7ef99c8708cd50fd4fa7de098f87123d06b7'
pending=[p for p in subprocess.check_output(['git','-C',str(G),'diff','--cached','--name-only','-z']).split(b'\0') if p];assert len(pending)==132
source=json.loads((H/'voice-source-manifest.json').read_bytes());q=json.loads((H/'cpu-validation-complete.json').read_bytes());assert q['passed'] and json.loads((H/'qualification-uploaded.json').read_bytes())['passed']
prefix='benchmark/candidates/r13-voice-registered-scheduler-r1';base=D/'package'/prefix;base.mkdir(parents=True)
names=set(source['files'])|set(q['evidence'])|{'cpu-validation-complete.json','voice-source-manifest.json','source-provenance.json','candidate-source-manifest.json','qualification-source-staged.json','qualification-uploaded.json','cpu-transfer-manifest.json','qualification-transfer-manifest.json'}
names|={p.name for p in H.glob('*.py')}
for sub in ('qualification-transfer-recovery-r1','qualification-transport-proof-r1','independent-audit-run-r1','audit-preparation-r1'):
    names|={p.relative_to(H).as_posix() for p in (H/sub).rglob('*') if p.is_file() and p.suffix in ('.json','.py','.log','.txt','.raw')}
for n in ('tests/test_scheduler_controller_local.py','tests/test_lifecycle_local.py','scheduler-controller-local-probes/scheduler-r2/unittest.log','lifecycle-audit-r2/unittest.log'):
    if (H/n).is_file():names.add(n)
rows={};omitted={}
for name in sorted(names):
    src=H/name;assert src.is_file() and src.resolve().is_relative_to(H.resolve());b=src.read_bytes()
    if src.suffix.lower() in ('.wav','.mp3','.mp4','.webm','.png','.jpg','.jpeg','.so','.zip') or '.so.' in src.name:
        omitted[name]=dict(bytes=len(b),sha256=sha(b),reason='Existing media/library, or complete raw text archive retained locally and on HPC; not uploaded in this private text/source package.');continue
    b.decode('utf-8-sig' if b.startswith(bytes([239,187,191])) else 'utf8')
    dst=base/name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(b);rows[prefix+'/'+name]=dict(bytes=len(b),sha256=sha(b),source=src.relative_to(P).as_posix(),source_sha256=sha(b),derived=False)
def generated(name,text):
    b=text.encode('utf8');dst=base/name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(b);rows[prefix+'/'+name]=dict(bytes=len(b),sha256=sha(b),derived=True)
# Avoid publishing unrelated ledger entries or unrelated process command lines.
post=H/'post-qualification-readonly-r2/receipt.json';r=json.loads(post.read_bytes());derived={k:v for k,v in r.items() if k!='budget'};derived['budget']={k:v for k,v in r['budget'].items() if k!='entries'};derived['original_local_receipt_sha256']=sha(post.read_bytes());derived['omission']='Unrelated ledger entries retained only in the local original.'
generated('post-qualification-readonly-summary.json',json.dumps(derived,ensure_ascii=False,indent=2)+'\n')
generated('omitted-assets.json',json.dumps(omitted,indent=2)+'\n')
generated('.gitattributes','* -text\nREADME*.md text eol=lf\n')
generated('README.md','''# S1/R5 registered audition: scheduler access candidate

The private gateway previously could not find `scontrol` in its clean CPU container. This independent candidate supplies verified read-only Slurm dependencies only to the private gateway/client roles and checks scheduler access before any GPU identity or model launch.

All 19 newly bound CPU qualification steps passed. This includes 20 actual gateway/client entry cases, normal and partial/empty-stream HTTP chains, 15 native request captures plus two negatives, AX/AY, HTTP/WebRTC, allocator, the original three TTS libraries, CPU VAD and actual module imports. The frozen runtime manifest covers 231 files and 174 Python modules. Existing local controller21 and lifecycle23 receipts are source-bound fixtures and were not rerun.

[Qualification](cpu-validation-complete.json), [independent audit](independent-final-audit.json), [execution freeze](execution-freeze-manifest.json), [scope summary](semantic-qualification.json), [raw text manifest](cpu-text-evidence-r1/manifest.json).

CPU scheduler RUNNING replies, model output, trial transport and selected process tests are explicit fixtures. Linux cleanup uses inert real processes. The main/entry parsing and two full reference conversions are real, but no new voice quality or actual RUNNING GPU allocation is verified. The normal chain and fault chain each make 15 test-signal requests; partial and empty output remain failed in the fault case without retry. This is qualification for a future bounded 1-H100 audition only, not full avatar qualification.

The first qualification transfer stopped on AX JSON bytes. Both AX/AY JSON values were identical; only platform LF/CRLF differed. [Byte proof](qualification-transport-proof-r1/byte-proof.json) retains the originals and the prior qualification. Only missing files were then added; no existing remote file was overwritten. The authoritative qualification SHA is `'''+sha((H/'cpu-validation-complete.json').read_bytes())+'''`.

There is no new reservation, GPU job, real S1/R5 model registration, audition WAV or demo. Private publication and a fresh live budget check still precede any GPU submission. A future trial permits exactly two private registrations and default/S1/R5 times five unchanged sentences: 15 previews, full original48k to16k toproxy24k references, preempt enabled, empty retries0, guard1, trim0, pure target text, no ref_text, no extra retries or audio processing.

The requested later demo uses the original black-dress, hands-in-front official_neutral image and both S1/R5 with the same five scenarios: direct question, interrupt active speech, full action, stop an active action, interrupt an action then complete a new answer. Both sides' original-speed audio and all waits, stalls, failures and natural tails remain. This demo has not been recorded.

This package contains new-candidate source and text proofs only. [Omitted assets](omitted-assets.json) records existing audio/libraries and the complete raw text archive retained on D: and HPC; do not re-upload old media. It is not a self-contained GPU execution checkout. The prior132-file Git package remains staged and separately awaits its existing approval; preparation of this package changed no Git files or index and performed no commit/push.
''')
generated('README.zh-CN.md','''# S1/R5 登记试听：调度访问修复候选

旧私有网关在干净CPU容器内找不到scontrol。本独立候选仅给私有网关和客户端挂载已核SHA的只读Slurm依赖，并将调度访问检查提前到GPU身份查询和模型启动之前。

本候选全新19步CPU检查均已通过，独立终审完成。包括真实gateway.main/客户端入口20例、正常与断流/空输出链路、15请求原生协议及2负例、AX/AY、HTTP/WebRTC、allocator、三个普通TTS库、CPU VAD与实际模块导入。运行源码冻结为231文件、174个Python模块；此前本地controller21和生命周期23是明确替身范围，未重跑或重复累计。

[完整资格](cpu-validation-complete.json)、[独立终审](independent-final-audit.json)、[执行冻结](execution-freeze-manifest.json)、[检查范围](semantic-qualification.json)、[596原始文本证明清单](cpu-text-evidence-r1/manifest.json)。原CPU输入快照保留原字节，独立执行冻结清单另行绑定它，不改写原检查结果。

RUNNING调度回复、模型输出及部分进程/传输是明确替身；Linux清理使用真实惰性进程。正常链和异常链各15个测试信号请求，异常链的断流与空输出继续判失败且无重试。以上不代表声音改善、真实RUNNING分配已通过、用户听审通过或完整数字人资格。

首次资格传送因AX资格JSON字节不一致停止。核实AX/AY均仅LF与CRLF不同，JSON数据完全一致；两端原件、首次失败和旧资格已保存。[逐字节说明](qualification-transport-proof-r1/byte-proof.json)绑定修订资格；恢复仅新增缺失文件，没有覆盖任何远端原件，也没有重跑CPU检查。

目前没有新预留、GPU作业、真实S1/R5登记、试听音频或新demo。私有发布和实时预算门仍须完成后才可新单H100有界试听；不得重复824775或旧完成作业。未来最多两次私有登记，default/S1/R5各原五句共15preview；完整48k原件按原流程全长16k到代理24k，preempt=True、empty_retries0、guard1、trim0、纯目标文案、ref_text省略；不追加请求、不重试、不裁切降噪调增益变速。

后续完整demo仍采用黑裙双手身前的official_neutral原图和S1/R5相同五场景：直接问答、旧声中打断、完整动作遵循、动作中停止、动作中打断后完整新问答。双方原声原速、全部等待卡顿失败与自然尾均保留；新demo尚未录制。

本包仅含新候选源码及文本证明；[未重复上传资产](omitted-assets.json)记录已有音频/库和留在本地及HPC的原始文本压缩包，不重传旧媒体。本包不是可直接运行的完整GPU部署。原132文件Git暂存包仍独立等待原问题回复，本次本地准备未改Git工作区或暂存区、未commit/push。
''')
assert subprocess.check_output(['git','-C',str(G),'diff','--cached','--raw','-z'])==index
assert subprocess.check_output(['git','-C',str(G),'rev-parse','HEAD'],text=True).strip()==head
plan=dict(repository='https://github.com/Chikit-WONG/fyp-realtime-avatar',branch='main',base_HEAD=head,destination_prefix=prefix,files=rows,file_count=len(rows),bytes=sum(x['bytes'] for x in rows.values()),new_media_files=0,omitted_assets=omitted,qualification_sha256=sha((H/'cpu-validation-complete.json').read_bytes()),source_payload_sha256=source['payload_sha256'],local_package=str((D/'package').relative_to(P)),Git_index_unchanged=True,existing_pending_staged_files=132,existing_staged_raw_sha256=sha(index),commit_or_push=False,GitHub_authorization_for_this_new_package_received=False,existing_132_question_not_repeated=True,epoch=time.time())
(D/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
# Verify actual stored bytes and bounded relative documentation links.
import re
links=[]
for name in ('README.md','README.zh-CN.md'):
    for link in re.findall(r'\]\(([^)]+)\)',(base/name).read_text(encoding='utf8')):
        assert not '://' in link and (base/link).is_file(),link;links.append(link)
for name,row in rows.items():assert sha((D/'package'/name).read_bytes())==row['sha256']
(D/'verification.json').write_text(json.dumps(dict(passed=True,files=len(rows),new_media_files=0,relative_links_checked=len(links),Git_index_unchanged=True,old_132_package_untouched=True,qualified_source_unchanged=True),indent=2)+'\n',encoding='utf8')
print(json.dumps(dict(prepared=True,files=len(rows),bytes=plan['bytes'],media_files=0,relative_links=len(links),Git_index_unchanged=True,commit_or_push=False)))