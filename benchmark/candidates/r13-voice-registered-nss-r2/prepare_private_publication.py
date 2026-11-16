"""Prepare an exact private source/text package; leave the Git checkout and pending132 untouched."""
from pathlib import Path
import hashlib,json,re,subprocess,time
H=Path(__file__).resolve().parent;P=H.parent.parent;G=P/'fyp-realtime-avatar';D=H/'publication-preparation-r1'
sha=lambda b:hashlib.sha256(b).hexdigest()
source=json.loads((H/'voice-source-manifest.json').read_bytes());q=json.loads((H/'cpu-validation-complete.json').read_bytes())
assert q['passed'] and json.loads((H/'qualification-uploaded.json').read_bytes())['passed']
summary=json.loads((H/'semantic-qualification.json').read_bytes())
head=subprocess.check_output(['git','-C',str(G),'rev-parse','HEAD'],text=True).strip()
index=subprocess.check_output(['git','-C',str(G),'diff','--cached','--raw','-z'])
assert head=='c18c6a0380f29f4f8043e366ac7e77c2a7a91ae5'
assert len([x for x in subprocess.check_output(['git','-C',str(G),'diff','--cached','--name-only','-z']).split(b'\0') if x])==132
D.mkdir(exist_ok=False);prefix='benchmark/candidates/r13-voice-registered-nss-r2';base=D/'package'/prefix;base.mkdir(parents=True)
names=set(source['files'])|set(q['evidence'])|{'cpu-validation-complete.json','voice-source-manifest.json','source-provenance.json','candidate-source-manifest.json',
 'qualification-source-staged.json','qualification-uploaded.json','cpu-transfer-manifest.json','qualification-transfer-manifest.json','local-source-audit.json'}
names|={p.name for p in H.glob('*.py')}
for sub in ('cpu-fixture-repair-r1','qualification-byte-alignment-r1','independent-audit-run-r1','lifecycle-test-correction-r1','chain-good-fixture-failure-r1'):
 names|={p.relative_to(H).as_posix() for p in (H/sub).rglob('*') if p.is_file() and p.suffix in ('.json','.py','.log','.txt','.raw','.stdout','.stderr')}
names|={'tests/test_scheduler_controller_local.py','tests/test_lifecycle_local.py','scheduler-controller-local-probes/nss-r1/unittest.log','lifecycle-audit-r1/unittest.log'}
rows={};omitted={}
for name in sorted(names):
 src=H/name;assert src.is_file() and src.resolve().is_relative_to(H.resolve());b=src.read_bytes()
 if src.suffix.lower() in ('.wav','.mp3','.mp4','.webm','.png','.jpg','.jpeg','.so','.zip') or '.so.' in src.name:
  omitted[name]=dict(bytes=len(b),sha256=sha(b),reason='Existing audio/library or full raw-text archive retained locally and on HPC, omitted from private source/text publication.');continue
 b.decode('utf-8-sig' if b.startswith(b'\xef\xbb\xbf') else 'utf8')
 dst=base/name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(b)
 rows[prefix+'/'+name]=dict(bytes=len(b),sha256=sha(b),source=src.relative_to(P).as_posix(),source_sha256=sha(b),derived=False)
def generated(name,text):
 b=text.encode('utf8');dst=base/name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(b)
 rows[prefix+'/'+name]=dict(bytes=len(b),sha256=sha(b),derived=True)
post=H/'post-qualification-readonly-r1/receipt.json';r=json.loads(post.read_bytes())
derived={k:v for k,v in r.items() if k!='budget'};derived['budget']={k:v for k,v in r['budget'].items() if k!='entries'}
derived['original_local_receipt_sha256']=sha(post.read_bytes());derived['omission']='Unrelated ledger entries remain in local original only.'
generated('post-qualification-readonly-summary.json',json.dumps(derived,ensure_ascii=False,indent=2)+'\n')
generated('omitted-assets.json',json.dumps(omitted,indent=2)+'\n');generated('.gitattributes','* -text\nREADME*.md text eol=lf\n')
generated('README.md',f'''# S1/R5 audition: normal NSS candidate

Job826546 returned numeric own-user/group names inside its clean CPU container, so the strict owner check stopped before GPU identity or model launch. This independent candidate adds the normal read-only nscd lookup socket. The original job parser functions remain exact; a new pre-model observation also verifies both username and UID, group and GID, effective process IDs, and the Slurm service identity. No numeric-owner fallback or system authentication change is introduced.

[Qualification](cpu-validation-complete.json), [independent audit](independent-final-audit.json), [execution freeze](execution-freeze-manifest.json), [scope](semantic-qualification.json), [raw text manifest](cpu-text-evidence-r1/manifest.json).

The20 required CPU gates now have passing evidence. The first5 keep their original source-snapshot binding. A CPU gateway wrapper retained old fixture job IDs and caused the first good-chain test to fail before any preview request. Only the two test job allowlists and derived inventory were corrected; the runtime sources and first5 dependencies stayed byte-identical. The reviewed [scope proof](cpu-fixture-repair-r1/source-scope-audit.json) links both snapshots; the original failure remains. The corrected good chain and remaining14 gates were then executed once. No completed GPU job qualification was reused.

Normal NSS and the actual scheduler runtime main have17 CPU checks. Actual gateway.main/client.run have20 cases; default/S1/R5 normal and faulty HTTP chains each issue15 test-signal requests. Partial and empty outputs remain failed without retry. Native protocol/tokenizer/storage, AX/AY, HTTP/WebRTC, allocator, three original TTS libraries, CPU VAD, actual imports and real Linux inert-process cleanup are included. Local controller22 tests contain26 subordinate case records. The lifecycle suite originally had22/23 passing; one test assumed a source snapshot did not exist, and a focused isolated-empty-root correction verifies the intended missing-source guard without altering runtime code.

The execution freeze covers{summary['source_files']} files and{summary['compiled_modules']} runtime Python modules. The archive contains{summary['raw_text_files']} original text files. Original AX/AY LF and local CRLF are retained in [byte proof](qualification-byte-alignment-r1/byte-proof.json); exact remote originals were used before qualification transfer, without rerunning tests or overwriting remote originals.

Actual RUNNING scheduler replies and some transport/process outcomes are explicit CPU fixtures. Model output is a fixed test signal. Real NSS lookup was exercised in the clean CPU container, but an allocated compute-node RUNNING check and actual voice quality still require the future bounded GPU trial. No new reservation, GPU job, model registration, audition audio or demo exists.

The next trial allows two private registrations and default/S1/R5 five unchanged sentences each:15 previews, full48k→16k→proxy24k references, preempt=True, empty_retries0, guard1, trim0, pure text and omitted ref_text. No extra attempts, trimming, denoising, gain or speed changes. The later matched full demos use the original black-dress/hands-in-front official_neutral image with direct QA, active-speech interruption, full action, active-action stop, and action interruption followed by complete new QA. All waits, stalls, failures, both audio sides and natural tails remain.

This is a source/text package, not a self-contained GPU deployment; [omitted assets](omitted-assets.json) are already retained locally/HPC. The previous132-file package remains staged separately. Preparation performed no Git commit or push.
''')
generated('README.zh-CN.md',f'''# S1/R5 登记试听：正常NSS解析候选

826546在干净CPU容器里只得到数字用户/组名，严格归属门因此在GPU身份查询和模型启动前停止。本独立候选挂载正常只读nscd查询socket；保留原作业parser函数，新增启动前用户名与UID、组名与GID、进程实际/有效ID及Slurm服务用户核验。没有数字owner放宽，没有改系统认证。

[完整资格](cpu-validation-complete.json)、[独立终审](independent-final-audit.json)、[执行冻结](execution-freeze-manifest.json)、[范围说明](semantic-qualification.json)、[原始文本清单](cpu-text-evidence-r1/manifest.json)。

20项所需CPU检查证据已齐。前5项保留原输入快照绑定。最初good链的CPU网关包装器遗漏了新替身作业编号，因此在任何preview前失败；只更正两个测试入口编号及派生清单，生产运行源码与前5项依赖逐字节不变。[范围证明](cpu-fixture-repair-r1/source-scope-audit.json)保留两个快照和原失败。随后独立执行修正版good链与其余14项，没有重跑前5项、没有继承已完成GPU作业资格。

正常NSS与实际调度入口17项，真实gateway.main/client.run20例；正常/异常原认证HTTP链各15个固定测试信号请求，partial/empty仍判失败且无自动重试。还包含实际native协议/tokenizer/存储、AX/AY、HTTP/WebRTC、allocator、原三TTS库、CPU VAD、实际imports与Linux真实惰性进程组清理。本地controller22项包含26个从属记录；生命周期初轮23项中22通过，1项错误假设输入快照尚不存在，另在隔离空目录完成该一项复核，原失败保留且不相加。

执行冻结{summary['source_files']}文件、{summary['compiled_modules']}个运行Python模块；保留{summary['raw_text_files']}份原始文本。AX/AY的远端LF与本地CRLF原件在[字节说明](qualification-byte-alignment-r1/byte-proof.json)，资格传送前使用原远端字节，没有重跑检查或覆盖远端原件。

调度RUNNING、部分传输/进程结局仍是明确替身，模型输出是固定测试信号。真实NSS查询已经在干净CPU容器执行，但计算节点实际RUNNING及新声线质量仍未验证。目前没有新GPU、预留、真实登记、试听音频或demo。后续仍须私有发布和实时预算门。

未来最多两次私有登记，default/S1/R5各原五句共15preview；完整48k原件全长16k到代理24k，preempt=True、empty_retries0、guard1、trim0、纯目标文案且ref_text省略，不追加重试或裁切/降噪/增益/变速。完整新demo仍用黑裙双手身前official_neutral原图与S1/R5相同五场景，保留真实打断、停旧任务、完整新问答、恢复自然尾及双方原声原速的全部等待卡顿失败。

[已有资产省略清单](omitted-assets.json)注明留在本地/HPC的音频、库与完整文本归档；本包不是可直接运行的完整部署。原132份暂存仍保持原状，本次准备没有提交或推送。
''')
assert subprocess.check_output(['git','-C',str(G),'diff','--cached','--raw','-z'])==index
assert subprocess.check_output(['git','-C',str(G),'rev-parse','HEAD'],text=True).strip()==head
plan=dict(repository='https://github.com/Chikit-WONG/fyp-realtime-avatar',branch='main',base_HEAD=head,destination_prefix=prefix,files=rows,file_count=len(rows),
 bytes=sum(x['bytes'] for x in rows.values()),new_media_files=0,omitted_assets=omitted,qualification_sha256=sha((H/'cpu-validation-complete.json').read_bytes()),
 source_payload_sha256=source['payload_sha256'],local_package=str((D/'package').relative_to(P)),Git_index_unchanged=True,existing_pending_staged_files=132,
 existing_staged_raw_sha256=sha(index),commit_or_push=False,GitHub_authorization_for_this_new_package_received=False,existing_132_question_not_repeated=True,epoch=time.time())
(D/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
links=[]
for name in ('README.md','README.zh-CN.md'):
 for link in re.findall(r'\]\(([^)]+)\)',(base/name).read_text(encoding='utf8')):
  assert '://' not in link and (base/link).is_file();links.append(link)
for n,row in rows.items():assert sha((D/'package'/n).read_bytes())==row['sha256']
(D/'verification.json').write_text(json.dumps(dict(passed=True,files=len(rows),new_media_files=0,relative_links_checked=len(links),Git_index_unchanged=True,old132_package_untouched=True),indent=2)+'\n')
print(json.dumps(dict(prepared=True,files=len(rows),bytes=plan['bytes'],new_media_files=0,old132_unchanged=True,commit_or_push=False)))
