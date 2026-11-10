import hashlib,json,re,shutil,subprocess,datetime
from pathlib import Path
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');H=P/'deployment/r13-backend-observe-20261109-r1';R=P/'deployment/r13-backend-observe-review-20261109-r1';J=P/'output/r13-backend-observe-20261109-r1/job-816064';V=J/'review';repo=P/'fyp-realtime-avatar'
read=lambda p:json.loads(p.read_text('utf-8-sig'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf8')
def git(*args):return subprocess.run(['git',*args],cwd=repo,capture_output=True,text=True,encoding='utf8',check=True).stdout.strip()
head=git('rev-parse','HEAD');assert head=='438ddf52fb345db2231dd901dcf4aced5a7b345d' and not git('status','--porcelain')
v=read(V/'verdict.json');assert v['review_complete'] and not v['accepted']
for f in ['player-handler-check.json','player-browser-check.json','browser-process-exit-check.json']:assert read(V/f)['passed']
files=['README.md','README.zh-CN.md','docs/R13_TRANSITION_PILOT.md','docs/R13_TRANSITION_PILOT.zh-CN.md','docs/R13_BACKEND_OBSERVE.md','docs/R13_BACKEND_OBSERVE.zh-CN.md','benchmark/r13-backend-observe.json','.gitattributes'];backup=V/'publication-before';backup.mkdir(exist_ok=False)
for n in files:
 dst=backup/n;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(repo/n,dst)
old=read(repo/'benchmark/r13-backend-observe.json');assert all(sha(repo/x['path'])==x['sha256'] for x in old['source_bytes'])
put(repo/'benchmark/r13-backend-observe.json',dict(old,state='COMPLETED_REVIEWED_NOT_ACCEPTED',active_gpu_job=None,active_reservation=None,GPU_diagnostic_results=1,review_complete=True,accepted=False,GPU_effect_proven=False,settled_cny='389.756675',all_reserved_cny='39.600000',worst_case_cny='429.356675',verdict='results/r13-backend-observe-816064-verdict.json',next=v['study_decision'],updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
copied=[];byte_sources=[]
def copy(src,dst):
 assert not dst.exists();dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);assert sha(src)==sha(dst);rel=dst.relative_to(repo).as_posix();copied.append(rel);byte_sources.append(dict(path=rel,source=str(src),sha256=sha(src)))
for p in sorted(V.glob('*.json')):copy(p,repo/'benchmark/results'/('r13-backend-observe-816064-'+p.name))
for p,n in [(V/'AW-AX/clip-check.json','clip-check.json'),(H/'heartbeat-terminal-20261109-233400.json','terminal.json'),(J/'settlement.json','settlement.json')]:copy(p,repo/'benchmark/results'/('r13-backend-observe-816064-'+n))
for p in sorted(R.iterdir()):
 if p.suffix in ['.py','.cjs']:copy(p,repo/'benchmark/review-tools/r13-backend-observe-816064'/p.name)
for pattern in ['finish-review-before-*.py','finish-review-*-failure.txt']:
 for p in sorted(V.glob(pattern)):copy(p,repo/'benchmark/review-tools/r13-backend-observe-816064'/p.name)
copy(V/'player-browser.png',repo/'assets/demos/r13-backend-observe-player.png')
media=[(V/'AW-AX/r13-AW-vs-AX.mp4','r13-backend-observe-AW-AX-full.mp4'),(V/'AW-AX/r13-AW-vs-AX-listen-right.mp4','r13-backend-observe-AW-AX-right.mp4')]+[(Path(x['path']),'r13-backend-observe-'+x['arm']+'-'+x['phase']+'-full.mp4') for x in read(V/'full-video-check.json')]
records=[]
for src,n in media:
 dst=repo/'assets/demos'/n;assert not dst.exists();shutil.copy2(src,dst);assert sha(src)==sha(dst);records.append(dict(source=str(src),path=dst.relative_to(repo).as_posix(),bytes=dst.stat().st_size,sha256=sha(dst)))
en='''816064 AW/AX backend observation is reviewed; **continuity remains unaccepted**. All 12 calls are complete, with three formal pairs, but AW still holds for 5.933 s. AX supplies 1,085 matched backend traces; the rare 4.597 s AW exchange remains without a backend breakdown. [Review](docs/R13_BACKEND_OBSERVE.md) · [Original-speed comparison](assets/demos/r13-backend-observe-AW-AX-full.mp4) · [Complete AW counterexample](assets/demos/r13-backend-observe-AW-pair-1-full.mp4). GPUs released; 6.84 CNY settled once; 103 export hashes verified. Settled plus all remaining reservations: 429.356675 CNY of 500. No new GPU reservation or optimization claim; 814404 and earlier failures remain unchanged.'''
zh='''816064 AW／AX后端观察已审查，**连续性仍未验收**。12通完整、3对正式，但AW仍停5.933秒。AX有1085对后端trace，AW稀有4.597秒交换仍缺后端细分。[完整审查](docs/R13_BACKEND_OBSERVE.zh-CN.md) · [原速对照](assets/demos/r13-backend-observe-AW-AX-full.mp4) · [完整AW反例](assets/demos/r13-backend-observe-AW-pair-1-full.mp4)。GPU释放，仅结算6.84元，103导出SHA通过；已结算加全部剩余预留429.356675元，硬限500元。无新GPU预留或优化结论，814404及更早失败保留。'''
for n,needle,block in [('README.md','Next independent observation: [816064',en),('README.zh-CN.md','下一项独立观测：[816064',zh)]:
 p=repo/n;lines=p.read_text('utf8').split('\n');ids=[i for i,t in enumerate(lines) if t.startswith(needle)];assert len(ids)==1,(n,ids);lines[ids[0]]=block;p.write_text('\n'.join(lines),'utf8')
en_detail='''# AW/AX backend and reserve observation 816064

**Review complete; not accepted.** This is observation only. AW retains the previous 13 bound source files, with the original backend and a default-off helper additionally bound. AX adds bounded client/backend timing and reserve-progress fields. Original synchronization, completion/clear boundary, 5 ms polling, outputs, audio, actions, threads and capacities remain unchanged. No pixel rearrangement, pruning or performance optimization was implemented.

ACD1-25 ran on 10 November 2026, 06:26:16–07:23:16 Beijing: 3,420 seconds, 6.840000 CNY settled once. Six children were reaped, GPUs released and the owned queue emptied. Monitor exited normally. All 103 export files and archive SHA `e2b21235a0b1dd455df538b41ef8123665c329a43989686cde6b2ed90529930a` were verified. Cumulative settlement 389.756675 plus all remaining independent reservations 39.600000 equals 429.356675 CNY, below 500. No repeated submission, commands, qualification, settlement or export.

All 12 inputs are complete and match fixture content/order. Three formal pairs, two early/late holdout pairs and two warmups are separate. Formal ordinary decoded first voice: AW 3.122 / AX 2.807 s (six each); recovery: 3.682 / 3.121 s (three each). Old-voice cancellation has three AW observations but only one AX observation (0.549 / 0.589 s); AX formal 2/3 were already naturally quiet before notice and are excluded. Fixed AW-before-AX order and different answers do not establish causal or general speedup.

Whole-call auditing retains 18 display or callback gaps at least 250 ms and seven known source advances at least 500 ms: 19 union events, AW 12 / AX 7. Source advance includes the normal 50 ms step. Unknown callbacks and terminal callback absence at least 250 ms are both zero. AW formal 1 includes an expected-display clock regression and a callback-only source advance, retained without smoothing. AW warmup stalls 433.4 ms; after fourth ordinary input AW formal 1 stalls 283.4 ms and AW late stalls 500.0 ms. AX warmup has no threshold event; this does not erase other failures or warnings.

AW formal 1 holds from 39.8168 to 45.7332 s: display 5916.4 ms, callback 5933.1 ms, gateway emission 5932.216 ms. Source 1597→1609 advances 600 ms across source generations. Raw worker LF2308 is trace200, stage199, first1617, **pre-rewind worker generation 0**: exchange4596.690001 ms, post-final-response32.589987 ms, full guard4629.911151 ms. Following trace201 queues4390.585184 ms. Producer201 LF2310 gate4563.103801 ms overlaps both; intervals are not additive. After both-owner restores and ACK to worker generation1, new first1609 is trace202/stage198 LF2339: exchange42.311555 ms. ACK-to-source is1881.80009 ms. LF2337 `wan_stage_198_step_1` is a1607.012128 ms host interval, with queued work and original synchronization; it is not pure DiT kernel time. Reusing first-frame proximity across generations would misattribute the largest exchange.

AW has1117 and AX1085 complete bounded decode records. Probe source generation is absent throughout and remains unknown; engine source and worker generations are separately proven. Prefix and archive-write branches did not execute. AW's new backend probe is off (zero records). AX has2170 records forming1085 unique complete client/backend pairs, no invalid/unpaired records. AX backend decode plus original synchronization has median43.975751 / p9576.204996 / maximum79.781777 ms. Original-sync subspans overlap the decode span and are not summed. AX request-send→first-response maximum165.674526 ms is startup trace2/stage1, with colour96.606833 ms. The multi-second AW exchange did not recur under AX instrumentation: the largest historical/current AW stalls still lack an internal backend breakdown. Host spans are not CUDA kernel times; no material DiT bottleneck or isolated pixel-layout benefit is established.

Ordinary wait/admit AW16/16 and AX15/15, with all recorded byte counts matching the original begin and minimum19200 bytes. Each arm has16 ordinary opening events. AX formal2 fourth ordinary takes the retained speculative path: engineLF20374 ordinary opening, LF20922–20925 rewind/stage0/playback open, LF20938 reports35220 prefed bytes. This is outside `_FypOrdinaryDeferred` wait/admit coverage, not a sixteenth proven defer branch. Original source `_maybe_open` calls the live begin and later promotes the early turn. There is no GPU PCM content dump or short forced-flush coverage. AX232 actual reserve snapshots expose required1200 ms, deficit, elapsed and no-progress; maximum no-progress1038.771 ms. AW451 snapshots lack the new progress fields. Longer waits still emit frames. Inventory markers AW8 / AX11 have real window, target and admission correspondence. No prior reserve timeout reproduced; that does not prove it fixed.

Strict-owned releases trigger AW formal1 and AX early, each32+8 contiguous ActionPlan frames. End-1 AW1648 has emitted/browser correspondence but lacks exact native feedback (sample1649); AX6040 has exact emitted/browser/native evidence. Original at-or-above gate and recent feedback after adoption remain separately checked. Natural tails AW2682–2683,7059–7060,7447–7449 and AX546–548,5459–5460,7195–7196 have continuous source/send and exact browser mapping; AW7449 and AX5460/7196 lack exact native endpoints. Drained proves sending only, never physical display. One frame per receive, next receive to drain,60-frame/10-second limits and invalidation rules remain.

Twenty complete15-second incoming-avatar decoded audio windows stay below0.008 RMS while sampled mouth motion continues. Replacement-window motion has no corresponding natural-tail start, so no automatic causal tail attribution. Actual review viewed24 anonymous images before unmasking (operational status already known), then8 dense cards,6 exact-tail cards,5 quiet details and2 title frames. Individual phase-anchor cards were not separately viewed. This is sampled visual inspection, not full-speed human or physical audiovisual acceptance.

Both GPU suites report374 checks and five warnings each. Seven original bootstrap/renderer compute queries are empty. Both owners finish before all12/13 ACKs; five prime restarts each have exact19200 samples and actual first-window output. Six VAD sessions per arm close with actual thread exit, native maximum1 and FIFO cap8; repeated thread IDs do not merge sessions. Host registration true/8,2-latent segments,8 GiB pool,32 GiB combined limit,16 GiB per-GPU history,10 GiB free headroom,128 source frames/32 entries remain. Segment counts are not per-token endpoints. TTS has three regular project libraries, actual sampling SHA `85111034be5912cf6c5a8460f381b4cccdc1ca56e14aaa722318bdff9bcd60ae`,84 successful speech calls and each step's real service-ready receipt. Warnings and untriggered branches remain in the original evidence; monitor window-ready is not a substitute.

Two comparison tracks contain15 chapters /3387 frames /25 FPS =135.48 s; exact PCM join offset0 ms. Seven full counterexample exports retain all waits and both injected-user and decoded-avatar voices; all decode fully.27 voiced quarter samples have correlation at least0.99992470345, maximum absolute offset21.333333 ms; one silent quarter is explicitly retained. Existing player retains36 old groups, now37 groups/513 chapters. Real isolated Chrome performs30 seeks, positive audio/video decode counts and0.666628 s playback advance, then exits. Muted browser verification is not physical sound verification. Canvas file was updated; editor rendering is not claimed.

Next: local exact-source analysis of the rare exchange, post-ACK host delay and speculative ordinary path. Preserve failures and measurement gaps. No PreSTP or pixel experiment is launched from these host spans. Any new GPU candidate needs independent source, complete CPU/HTTP/WebRTC/source/model/allocator/TTS admission, freezing and budget guard before one sequential bounded run. No early gate clear, shortened action, hidden wait, relaxed owner/scene/run/memory/presented-prefix condition, or audio change is justified.
'''
zh_detail='''# AW／AX后端与reserve观察816064

**审查完成，仍未验收。** 本轮只做观察。AW原13文件逐字节保留，额外绑定原后端和默认关闭helper；AX仅增加有界客户端／后端阶段计时与reserve进展字段。原同步、完成后清门、5ms轮询、输出、声音、动作、线程、容量全部保持，无像素重排、剪枝或性能优化。

2026年11月10日北京时间06:26:16–07:23:16，ACD1-25运行3420秒，仅结算6.840000元。六子进程回收、GPU释放、本线队列空、监控正常退出。103个导出文件及归档SHA `e2b21235a0b1dd455df538b41ef8123665c329a43989686cde6b2ed90529930a`通过。累计389.756675元＋全部剩余独立预留39.60元＝429.356675元，低于500元。没有重提、重发命令、重复资格、结算或导出。

12通输入完整且内容SHA／顺序符合fixture。3对正式、早晚两对、两预热分别统计。正式普通首声AW3.122／AX2.807秒，各6；恢复3.682／3.121秒，各3。旧声取消AW3样本0.549秒、AX仅1样本0.589秒；AX正式2／3通知前自然停声已排除。固定AW先AX后、回答不同，不证明总体或因果提速。

整通18个显示或回调≥250ms间隔、7次已知源前进≥500ms，合并19事件（AW12／AX7）。源前进包含正常50ms；未知回调0，终止前≥250ms无回调0。AW正式1的expected-display时钟倒退与纯源前进事件保留，不平滑。AW预热回调停433.4ms；第四普通输入之后，AW正式1停283.4ms、AW晚插话停500.0ms。AX预热无阈值事件不能抹除其他失败或警告。

AW正式1在39.8168–45.7332秒停顿：显示5916.4ms、回调5933.1ms、服务器发帧5932.216ms。1597→1609跨源代际前进600ms。原worker LF2308 trace200／stage199／first1617属于**回退前worker代际0**：exchange4596.690001ms、final-response后32.589987ms、guard4629.911151ms。后trace201排队4390.585184ms；producer201 LF2310 gate4563.103801ms同时覆盖两者，不可相加。双owner恢复并ACK到worker代际1后，新首1609是trace202／stage198 LF2339，exchange42.311555ms；ACK至source1881.80009ms。LF2337的`wan_stage_198_step_1`为1607.012128ms主机区间，包含排队及原同步，不是纯DiT内核。跨代际仅按首帧接近会错配最大交换。

AW1117／AX1085条完整有界decode记录；probe均缺source generation，保持未知，engine源代际与worker代际独立核实。prefix与archive写分支未触发。AW新backend开关关闭、0记录；AX2170记录成1085唯一完整配对，无非法或未配对。AX后端decode含原同步中位43.975751／p95 76.204996／最大79.781777ms，原同步子跨度重叠不相加。AX发送至首回应最大165.674526ms为启动trace2／stage1，其中colour96.606833ms。AX未复现AW多秒交换；历史及本次最大AW交换仍缺后端内部细分。主机跨度不是CUDA内核时间，未证明DiT实质瓶颈或像素布局收益。

普通wait/admit AW16／16、AX15／15，已记录字节数与原begin一致，最小19200字节。两版各16次ordinary opening；AX正式2第四普通走保留的预开场路径：engine LF20374普通开场、LF20922–20925 rewind／stage0／playback_open、LF20938记录35220 prefed字节。原`_maybe_open`直接live begin后promote早开turn；它不经过`_FypOrdinaryDeferred`，不能写成第16次普通defer门通过。没有GPU PCM内容dump，短force flush未触发。AX232次reserve快照有实际required1200ms／deficit／elapsed／no_progress，最大无进展1038.771ms；AW451快照没有新字段。较长等待仍发帧，库存marker AW8／AX11有实际源窗口、target和准入对应。旧reserve超时未复现不等于修复。

strict owned实际触发AW正式1与AX早插话，均为连续32＋8帧ActionPlan。AW精确末帧1648有emitted与浏览器、native仅1649，精确末端未验证；AX6040三者精确对应。原≥end-1门及adopt之后近期反馈另证。自然尾部AW2682–2683、7059–7060、7447–7449；AX546–548、5459–5460、7195–7196均连续源／发送并精确浏览器对应，但AW7449及AX5460／7196缺精确native末端。drained仅发送，不是物理呈现。每recv一帧、下一recv才drained、60帧／10秒及全部失效规则保留。

20段完整15秒数字人解码音量窗口低于0.008RMS，抽帧仍见嘴部动作。替换回答区间没有对应natural-tail start，不作尾帧因果归因。实际先看24匿名图（运行状态已知，解盲前保存scope），再看8密集、6尾部、5静音细节、2标题首帧；15张单独phase-anchor卡未另看。这不是完整原速人工或物理声画验收。

每版GPU374检查通过、5警告保留；7次原始bootstrap／renderer进程查询为空。12／13次ACK前双owner完成；每版5次prime精确19200样本且首窗口真实输出。每版6个VAD会话实际线程退出，native最大1、FIFO上限8，复用线程ID不强接。host-register true／8、2-latent、8GiB池、32GiB合计、每GPU16GiB历史、10GiB空闲、128源帧32条不变；分段数非逐token端点。TTS三普通项目库、实际sampling SHA `85111034be5912cf6c5a8460f381b4cccdc1ca56e14aaa722318bdff9bcd60ae`、84次成功speech和每step真实service-ready核实；警告／未触发项保留，monitor window-ready不代替服务回执。

两声轨对照15章3387帧／25FPS＝135.48秒，精确PCM拼接偏移0ms。7完整反例保留双方注入／解码声与全部等待，全片解码通过；27个有声四分区样本最低相关0.99992470345、最大绝对偏移21.333333ms，1静音区明确保留。播放器旧36组不变，现37组513章；实际隔离Chrome完成30次跳转，正音视频解码数和0.666628秒推进，随后退出。静音浏览器不等于物理声音验收。Canvas仅文件更新，不冒称编辑器渲染。

后续先本地查稀有exchange、ACK后主机延迟及预开场分支，保留失败和缺口。主机跨度不触发PreSTP或像素实验。任何新GPU候选仍须独立源码、完整CPU／HTTP／WebRTC／源码／模型／allocator／TTS资格、冻结、预算守卫后逐次有界实测。不得提前清gate、缩动作、隐藏等待、放宽owner／scene／run／内存／已播前缀或改音频。
'''
# Space English prose without changing inline code, paths, hashes or links.
def space_english(t):
 parts=re.split(r'(`[^`]*`|\[[^\]]*\]\([^)]*\))',t)
 return ''.join(x if i%2 else re.sub(r'(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])',' ',x) for i,x in enumerate(parts))
for n,t in [('docs/R13_BACKEND_OBSERVE.md',space_english(en_detail)),('docs/R13_BACKEND_OBSERVE.zh-CN.md',zh_detail)]:
 (repo/n).write_text(t+'\n\n'+' · '.join('['+x['path'].split('/')[-1]+'](../'+x['path']+')' for x in records)+'\n\n[Machine-readable verdict](../benchmark/results/r13-backend-observe-816064-verdict.json)\n','utf8')
for n,target,label in [('docs/R13_TRANSITION_PILOT.md','R13_BACKEND_OBSERVE.md','816064: backend observation complete; long holds and missing endpoints remain'),('docs/R13_TRANSITION_PILOT.zh-CN.md','R13_BACKEND_OBSERVE.zh-CN.md','816064：后端观察完成，长停顿和精确末端缺口仍在')]:
 p=repo/n;p.write_text(p.read_text('utf8')+'\n\n## 816064\n\n['+label+']('+target+')\n','utf8')
p=repo/'.gitattributes';p.write_text(p.read_text('utf8')+'\n# Preserve 816064 result and review source bytes.\nbenchmark/results/r13-backend-observe-816064-* -text\nbenchmark/review-tools/r13-backend-observe-816064/** -text\n','utf8')
batches=[[records[0]['path']],[records[1]['path']],[x['path'] for x in records[2:5]],[x['path'] for x in records[5:7]],[x['path'] for x in records[7:]],copied+files]
assert len(records)==9 and all(len(b)>0 for b in batches)
put(V/'publication-plan.json',dict(base_head=head,media=records,files=copied+files,batches=batches,byte_sources=byte_sources,total_new_media=9,old_media_unchanged=True,candidate_source_hashes_preserved=True))
print(json.dumps(dict(media=9,bytes=sum(x['bytes'] for x in records),proofs=len(byte_sources),batches=len(batches))))
