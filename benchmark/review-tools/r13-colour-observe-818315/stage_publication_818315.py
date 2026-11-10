from pathlib import Path
import json,hashlib,shutil,subprocess,re,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');J=P/'output/r13-colour-observe-20261110-r1/job-818315';R=J/'review';H=P/'deployment/r13-colour-observe-review-20261110-r1';repo=P/'fyp-realtime-avatar';W=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text('utf-8-sig'))
def put(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf8')
def git(*a):return subprocess.run(['git',*a],cwd=repo,capture_output=True,text=True,encoding='utf8',check=True).stdout.strip()
head=git('rev-parse','HEAD');assert head=='7f753c0a6fc56b93d7daffad0799cbd7f64b0316' and not git('status','--porcelain')
assert git('ls-remote','origin','refs/heads/main').split()[0]==head
for n in ['verdict.json','player-canvas-update-proof.json','player-browser-check.json','browser-process-exit-check.json']:
 d=read(R/n);assert d.get('review_complete',d.get('passed',False))
assert not read(R/'verdict.json')['accepted']
for s in ['stage_publication_818315.py','browser_player_818315.cjs']:shutil.copy2(W/s,H/s)
# Bind the new-generation exchange value directly to the actual trace, preserving the previous draft.
e=read(R/'largest-stall-generation-proof.json');dc=next(x for x in read(R/'AY-decode-host-phases.json')['decode_traces'] if x['record']['trace_id']=='1651522:196');e['new_worker']['exchange_ms']=dc['durations_ms']['exchange_host_elapsed'];put(R/'largest-stall-generation-proof.json',e)
put(R/'browser-visual-inspection.json',dict(screenshot_sha256=sha(R/'player-browser.png'),actual_image_viewed=True,observation='Current failed-job text and all six new full-recording links visible; old latest demo and38-group selector retained.',scope='Screenshot inspection plus muted Chrome decoding; not physical audiovisual acceptance.'))
files=['README.md','README.zh-CN.md','docs/R13_TRANSITION_PILOT.md','docs/R13_TRANSITION_PILOT.zh-CN.md','docs/R13_COLOUR_OBSERVE.md','docs/R13_COLOUR_OBSERVE.zh-CN.md','benchmark/r13-colour-observe.json','.gitattributes']
backup=R/'publication-before';backup.mkdir(exist_ok=False)
for n in files:
 dst=backup/n;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(repo/n,dst)
put(backup/'manifest.json',[dict(path=n,sha256=sha(backup/n)) for n in files])
old=read(repo/'benchmark/r13-colour-observe.json');assert all(sha(repo/x['path'])==x['sha256'] for x in old['source_bytes'])
v=read(R/'verdict.json');put(repo/'benchmark/r13-colour-observe.json',dict(old,state='FAILED_REVIEWED_NOT_ACCEPTED',active_gpu_job=None,active_reservation=None,review_complete=True,accepted=False,GPU_effect_proven=False,captured_calls={'AY':6,'AZ':0},colour_records=0,settled_cny='401.858675',all_reserved_cny='39.600000',worst_case_cny='441.458675',noncompute_buffer_cny='50.000000',available_compute_budget_cny='8.541325',single_job_buffer_credit_expired=True,verdict='results/r13-colour-observe-818315-verdict.json',next=v['study_decision'],updated_epoch=time.time()))
en='''818315 AY/AZ **failed and is fully reviewed; continuity is not accepted**. AZ stopped before service readiness because an inserted import preceded `from __future__ import annotations`. Prior extracted-body/AST qualification missed whole-module compilation. AY has six complete recordings with seven whole-call gaps, up to 2.150 seconds; AZ has no recording and there are no valid pairs. [Failure and evidence](docs/R13_COLOUR_OBSERVE.md). GPUs released; 4.966 CNY settled once and all 76 export hashes verified. Settled plus all reservations is 441.458675 CNY; the original 50 CNY buffer is restored and compute headroom is 8.541325 CNY. Next priority: real male/female same-text voice auditions, as requested. The already delivered 817515 full demo remains selected; no new deployment or reservation.'''
zh='''818315 AY／AZ **失败结果已完整审查，连续性仍未验收**。AZ因新增import位于`from __future__ import annotations`之前，服务启动失败；原提取体／AST资格漏掉整文件编译。AY六通完整，有7次整通间隔，最长2.150秒；AZ无录制，合法配对0。[失败与证据](docs/R13_COLOUR_OBSERVE.zh-CN.md)。GPU释放，只结算4.966元，76导出SHA核验；累计加全部预留441.458675元，原50元缓冲已恢复，计算余量8.541325元。下一优先事项是用户要求的真实男女声同文案试听。已交付817515完整demo继续保留，没有新部署或预留。'''
for n,needle,block in [('README.md','Next independent observation: [818315',en),('README.zh-CN.md','下一项独立观察：[818315',zh)]:
 p=repo/n;ls=p.read_text('utf8').split('\n');ids=[i for i,z in enumerate(ls) if z.startswith(needle)];assert len(ids)==1;ls[ids[0]]=block;p.write_text('\n'.join(ls),'utf8')
detail_en='''# AY/AZ colour observation 818315: startup failure, partial runtime reviewed

**Review complete; not accepted.** On 10 November 2026, ACD1-21 ran from 16:30:01 to 17:11:24 Beijing time, 2483 seconds. AY completed all six captures. AZ passed GPU admission but its decoder process rejected `fast_sr.py` at original line 13: an executable colour-helper import at line 12 preceded the future import. AZ never produced service-ready, capture, or colour-phase records. Its missing result is explicit; no paired comparison was generated.

The old qualification compiled extracted ColourLock/finish bodies and compared ASTs, but omitted whole-module compilation. `ast.parse` accepts this ordering while `compile` rejects it. Original tests, frozen payload, failure logs and all previous evidence remain. An independent draft swaps exactly those two imports and compiles locally; it has not been executed on H100, fully qualified, frozen, reserved or deployed. A repaired draft does not retroactively validate this run.

Seven distinct children were reaped across AY step cleanup and final cleanup; GPUs are released and the owned queue is empty. The unique monitor finished and exited with its OS lock released and empty stderr. The cost, settled exactly once, is **4.966000 CNY**. All **76** exported files match their individual SHA256; archive SHA256 is `eadfe7a817fd189f4a13f77769eab54d31958213d929865185b6c17d95d0e1ab`. Settled 401.858675 plus other independent reservations 39.600000 equals **441.458675 CNY**. The original 50 CNY noncompute buffer is restored; only 8.541325 CNY remains under the 450 CNY compute ceiling. The prior one-job buffer authorization has expired and cannot authorize another experiment.

AY's six input sequences match the fixture order and content: three formal calls, one early and one late interruption, and warmup. AZ has zero, so formal/holdout/warmup pairs are all zero. AY formal descriptive medians are ordinary first voice 3.136 seconds (six samples), recovery 3.561 seconds (three), old-voice stop estimate 0.589 seconds (three ongoing-voice samples). Early/late recovery is 3.579/2.519 seconds; they remain separate. No same-run or historical causal speed comparison is claimed.

The entire callback path has seven display or callback intervals at least 250 ms, maximum 2149.9 ms. One source advance is 550 ms, 3070 to 3081 across source generations, including the normal 50 ms step. Unknown callbacks, qualifying terminal gaps and clock reversals are zero. Warmup and intervals after the fourth ordinary input have no event meeting those thresholds. This is not a continuity pass.

At formal call 1, 37.1972–39.3471 seconds, source 1533 to 1537 spans 2149.9 ms in the browser and 2149.345 ms between server emissions. Original worker LF2578, generation 1, stage 192, first1561 records model-invocation host time 1911.116 ms and the enclosing original timer 1911.793 ms. The producer's overlapping 1928.892 ms is separate and cannot be added. Both owners finish at LF2582–2583 before restore ACK LF2584 creates worker generation 2. New source1537 uses trace196/stage189, host LF2593 and decode LF2600: model host166.768 ms, original timer176.109 ms, exchange88.222 ms, ACK-to-source447.649 ms. Earlier generation1 trace192 reused first1537 and is explicitly excluded. The long old-generation host call is not a pure DiT kernel measurement or proof that pruning is safe.

AY has 1105 valid complete decode records and 2210 backend records forming 1105 unique pairs, no missing or illegal pair. Worker source generation remains unknown. Maximum exchange918.560 ms belongs to trace1651522:127, worker generation0/stage126/first1025, raw worker LF2017. Matching backend LF161 reports colour/bg_lock host874.216 ms, decode with original sync37.276 ms (the20.095 ms sync subspan overlaps), colour sync0.054 ms and pixel pack1.784 ms. These host spans may include earlier tensor work and are not isolated colour kernels or pixel-layout benefits. Prefix/archive branches were not triggered. AY has1106 verified main-worker host-step records with real job/node/batch identity; AZ launch identity also verifies but its runtime is absent. These new scope receipts do not backfill817515's missing identity. Colour detail records remain zero.

Ordinary PCM has16 waits and16 admissions with matching byte counts and original reserve gates. Thirteen waits include emissions; three admit in0.514–1.251 ms and contain no emission sample. No GPU PCM content dump or short forced flush was exercised. The297 reserve snapshots retain required1200 ms and maximum no-progress677.264 ms;13 inventory markers have actual window evidence. Early owned release is continuous32+8 frames, exact last6176 is emitted, native-reported and browser-mapped in source generation11 after adoption. Four natural tails have continuous source/send/browser evidence; exact native endpoint4123 is missing. Drained still means sent, not physically displayed.

Ten complete15-second avatar-only intervals remain below.008 RMS while mouth and cheek/hair gestures continue. Replacement intervals lack matching natural-tail starts and are not blamed on that branch. Actual review used18 masked sheets (reviewer already knew only AY was captured), then7 dense gap sheets,4 tail sheets and5 quiet-detail sheets. These34 sheets are sampling, not uninterrupted original-speed human or physical audiovisual acceptance.

AY has15 dual-owner ACKs, five exact ready-prime sample counts[19200,19200,19200,19200,9600], six VAD sessions with actual thread exits, native concurrency1/FIFO8,175 prompt publications/30 terminals and no recorded memory-limit error. Both arms'374 GPU admission checks and five warnings each, seven raw empty compute-process queries, allocator true/8, two-latent segmentation,8 GiB pool/32 GiB combined limits,16 GiB history per owner,10 GiB free requirement,128 source frames/32 entries and80 ms old-audio tail are retained. Three regular TTS project libraries, actual sampling SHA `ad2fb9ca1f54658f069696945a1a2cbdaf0611ba2eff9392c417a9962fe809a7`, launch/source switches and AY service-ready are independently checked. AZ service-ready is missing, not inherited from admission.

Six complete AY videos retain both injected-user and decoded-avatar voices, original speed, every wait and failure; full decode and four-quarter audio checks passed with one near-silent warmup interval explicitly outside precise correlation acceptance. The player preserves all38 groups/528 chapters and old scripts, adds six full-video links, and passed33 actual Chrome seeks with0.677155 seconds of playback progress, positive audio/video decode and verified exit. Muted Chrome is not physical audio acceptance. Canvas is file-updated only. The already delivered817515 AY early demo stays selected: new early footage does not clearly establish the requested chin pose before interruption, and the new late take uses side-of-cheek support. No newer-is-better claim or repeated chat delivery.

Next priority is the user's male and female voice selector with real same-text auditions. The independent UI/HTTP/call-path candidate remains local, with no real new male/female output and no full runtime qualification. Whole-module compile/import coverage must be added before any new candidate qualifies. A fresh bounded plan, source/model/allocator/TTS/HTTP/WebRTC checks, freeze and current budget gate precede any deployment or GPU test. No automatic colour retry, PreSTP, pixel optimization or pruning is authorized by these host observations.
'''
detail_zh='''# AY／AZ colour观察818315：启动失败，已有录制完整审查

**审查完成，仍未验收。** 2026年11月10日北京时间16:30:01–17:11:24，ACD1-21运行2483秒。AY完成六通；AZ虽通过GPU准入，解码子进程导入fast_sr.py时失败：原LF12可执行colour import排在LF13 future import之前。AZ没有service-ready、录制或colour细分记录；合法配对0，没有伪造对照影片。

旧资格编译了提取出的ColourLock／finish体并比较AST，漏掉整模块编译。ast.parse接受该顺序，compile会拒绝。原CPU通过项、失败日志及冻结包全部保留。独立草稿只交换这两行，已本地编译，尚未完整资格、H100执行、冻结、预留或部署；不能回填旧作业成功。

AY步骤和最终清理共七个不同子进程回收，GPU释放，本线队列空，唯一监控正常退出、OS锁释放、stderr0。仅结算一次**4.966000元**。**76文件逐SHA通过**，archiveSHA `eadfe7a817fd189f4a13f77769eab54d31958213d929865185b6c17d95d0e1ab`。累计401.858675＋其它独立预留39.600000＝**441.458675元**。原50元非计算缓冲恢复，450元计算上限下余量8.541325元；旧单次0.892675元缓冲授权已失效，不能复用于下一项。

AY六通fixture内容、顺序完整，正式三通、早晚各一、预热分列。AZ0通，因此正式／早晚／预热合法配对均0。AY正式描述性普通首声中位3.136秒（六样本），恢复3.561秒（三样本），旧声取消估计0.589秒（三个通知前仍说话的样本）；早晚恢复3.579／2.519秒。没有跨版本或历史因果提速结论。

整通7个显示或回调至少250ms间隔，最大2149.9ms；一次源前进550ms为3070→3081跨源代际，包含正常50ms。未知回调0、终止前达到门限无回调0、显示时钟倒退0。预热及第四普通输入后没有达到上述门限的事件，不等于连续性通过。

正式1在37.1972–39.3471秒，1533→1537，浏览器2149.9ms、server2149.345ms。原worker LF2578为代际1／stage192／first1561，model invocation主机1911.116ms、原timer1911.793ms；producer另有重叠1928.892ms，不能相加。双owner在LF2582–2583完成后，LF2584恢复ACK进入worker代际2。新source1537为trace196／stage189，host LF2593、decode LF2600，model主机166.768ms、原timer176.109ms、exchange88.222ms、ACK到source447.649ms。此前代际1的trace192也曾用first1537，明确排除，不能将旧最长跨度接到新首帧。主机模型区间含调用／调度／通信等可能性，不是纯DiT内核或pruning安全冗余证明。

AY1105完整decode，2210backend记录组成1105唯一配对，无非法／丢配；worker source generation仍未知。最大交换918.560ms为trace1651522:127、worker代际0／stage126／first1025，原worker LF2017。对应backend LF161的colour/bg_lock主机874.216ms，decode含原sync37.276ms（sync20.095ms重叠），colour sync0.054ms，pack1.784ms。主机跨度可能包含此前排队张量工作，不是纯colour内核或像素收益；prefix/archive未触发。AY1106主worker host-step记录实际job/node/batch身份通过，AZ launch身份也通过但运行缺失；817515旧缺失scope保持未验证。新colour细分记录0。

普通PCM16次wait／16次admit，字节与原reserve/begin对应；13次等待内有emitted，另外3次仅0.514–1.251ms，窗口内没有发送样本。无GPU PCM内容dump或短force flush覆盖。297reserve快照保留required1200ms及最大无进展677.264ms；13库存marker有实际窗口。早插话strict owned连续32＋8帧，精确末6176同源代际11发送／native／浏览器均对应，并核adopt后近期反馈。4自然尾部源／发送／浏览器连续，末4123缺精确native；drained仅表示发送。

10个完整15秒数字人解码音量低于.008RMS区间仍有嘴动及摸脸／拨发。替换区间没有匹配natural-tail start，不归因该分支。实际先看18匿名图，但已知只有AY捕获，不能冒称跨版本盲测；再看7密集／4尾部／5静音细节，共34图，仅抽帧，不是完整原速人工或物理声画验收。

AY15次双owner后ACK，五次prime真实样本[19200,19200,19200,19200,9600]与首ready输出对应；6VAD会话实际线程退出，native最大1/FIFO8，175次prompt发布／30terminal，无记录的内存上限错误。两版374GPU准入通过和各5警告、7原始空计算进程查询、host-register true/8、2-latent、8GiB池/32GiB合计/每owner16GiB历史/10GiB空闲/128帧32条/80ms旧音尾保留。TTS三普通项目库、实际sampling SHA `ad2fb9ca1f54658f069696945a1a2cbdaf0611ba2eff9392c417a9962fe809a7`、每步launch/source开关和AY服务ready核实；AZ服务ready缺失，不由准入通过替代。

六通AY完整视频保留双方注入／解码声音、原速、所有等待、卡顿和失败；全片解码与四分区声轨检查通过，预热一近静音分区不冒称精确相关通过。播放器旧38组528章和脚本不变，增加六条完整反例链接；真实Chrome33次seek、正音视频解码、0.677155秒推进并核实际退出。静音浏览器不是物理声音验收；Canvas仅文件更新。已交付817515 AY早插话完整demo保留：本轮早插话前未清楚建立要求的托下巴姿态，晚插话偏托侧脸；版本或日期新不自动更好，不重复聊天发送旧文件。

下一优先事项是用户要求的“男女声都提供，先试听再选”。声音选择候选已有本地UI/HTTP/实际调用路径检查，真实新男女声输出与全套运行资格仍0。下一候选必须加入整模块编译／导入覆盖，再完成独立源码、模型、allocator、TTS、HTTP/WebRTC资格、冻结和当时真实预算守卫后才能部署或GPU实测。不自动重跑colour，不把本地准备或关闭假设当整个r13完成。
'''
for n,t in [('docs/R13_COLOUR_OBSERVE.md',detail_en),('docs/R13_COLOUR_OBSERVE.zh-CN.md',detail_zh)]:
 (repo/n).write_text(t+'\n[Machine-readable verdict](../benchmark/results/r13-colour-observe-818315-verdict.json)\n','utf8')
for n,target,label in [('docs/R13_TRANSITION_PILOT.md','R13_COLOUR_OBSERVE.md','818315: AZ startup failure; six complete AY recordings retained; voice auditions next'),('docs/R13_TRANSITION_PILOT.zh-CN.md','R13_COLOUR_OBSERVE.zh-CN.md','818315：AZ启动失败；六通AY完整证据保留，下一优先男女声试听')]:
 p=repo/n;p.write_text(p.read_text('utf8')+'\n\n## 818315\n\n['+label+']('+target+')\n','utf8')
copied=[];sources=[]
def copy(src,rel):
 dst=repo/rel;assert not dst.exists(),rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);assert sha(src)==sha(dst);copied.append(rel);sources.append(dict(path=rel,source=str(src),sha256=sha(src)))
for p in sorted(R.glob('*.json')):copy(p,'benchmark/results/r13-colour-observe-818315-'+p.name)
for p,n in [(J/'settlement.json','settlement.json'),(J/'receipt-final.json','export-receipt.json')]:copy(p,'benchmark/results/r13-colour-observe-818315-'+n)
for dn in ['local-verification-failures','review-tools-before-partial-r1','before-generation-resolution','proposed-startup-repair','partial-scope-tests','review-command-logs','supplement-command-logs','media-command-logs','partial-scope']:
 for p in sorted((R/dn).rglob('*')):
  if p.is_file():copy(p,'benchmark/review-tools/r13-colour-observe-818315/evidence/'+dn+'/'+p.relative_to(R/dn).as_posix())
for p in sorted(H.iterdir()):
 if p.suffix in ['.py','.cjs']:copy(p,'benchmark/review-tools/r13-colour-observe-818315/'+p.name)
for rel in ['step-002-AZ/private-diagnostics/liveact.log','step-002-AZ/private-diagnostics/runs/pipeline-vae.log','slurm.err']:
 copy(J/rel,'benchmark/review-tools/r13-colour-observe-818315/raw-startup-failure/'+rel.replace('/','__')+'.txt')
for p in sorted(R.glob('*.jpg')):copy(p,'assets/demos/r13-colour-observe-cards/'+p.name)
copy(R/'player-browser.png','assets/demos/r13-colour-observe-player.png')
records=[]
for x in read(R/'full-video-check.json'):
 src=Path(x['path']);rel='assets/demos/r13-colour-observe-'+x['arm']+'-'+x['phase']+'-full.mp4';dst=repo/rel;assert not dst.exists();shutil.copy2(src,dst);assert sha(src)==sha(dst);records.append(dict(source=str(src),path=rel,bytes=dst.stat().st_size,sha256=sha(dst)))
for n in ['docs/R13_COLOUR_OBSERVE.md','docs/R13_COLOUR_OBSERVE.zh-CN.md']:
 p=repo/n;p.write_text(p.read_text('utf8')+'\n\n'+' · '.join('['+x['path'].split('/')[-1]+'](../'+x['path']+')' for x in records)+'\n','utf8')
p=repo/'.gitattributes';p.write_text(p.read_text('utf8')+'\n# Preserve818315 failed result/review/raw-failure bytes.\nbenchmark/results/r13-colour-observe-818315-* -text\nbenchmark/review-tools/r13-colour-observe-818315/** -text\n','utf8')
batches=[[x['path'] for x in records[:2]],[x['path'] for x in records[2:4]],[x['path'] for x in records[4:]],copied+files]
assert len(set(p for b in batches for p in b))==sum(map(len,batches))
put(R/'publication-plan.json',dict(base_head=head,media=records,files=copied+files,batches=batches,byte_sources=sources,total_new_media=6,old_media_unchanged=True,candidate_source_hashes_preserved=True))
print(json.dumps(dict(media=6,bytes=sum(x['bytes'] for x in records),proofs=len(sources),batches=len(batches))))
