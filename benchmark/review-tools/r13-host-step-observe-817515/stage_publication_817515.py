import datetime,hashlib,json,re,shutil,subprocess
from pathlib import Path
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');N=P/'deployment/r13-host-step-observe-20261110-r1';R=P/'deployment/r13-host-step-observe-review-20261110-r1';J=P/'output/r13-host-step-observe-20261110-r1/job-817515';V=J/'review';repo=P/'fyp-realtime-avatar'
read=lambda p:json.loads(p.read_text('utf-8-sig'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf8')
def git(*a):return subprocess.run(['git',*a],cwd=repo,capture_output=True,text=True,encoding='utf8',check=True).stdout.strip()
head=git('rev-parse','HEAD');assert head=='6ea19bb6f1d07adb590a6a062c4b1944ca4061ea' and not git('status','--porcelain')
v=read(V/'verdict.json');assert v['review_complete'] and not v['accepted']
for n in ['player-handler-check.json','player-browser-check.json','demo-browser-check.json','browser-process-exit-check.json']:assert read(V/n)['passed']
files=['README.md','README.zh-CN.md','docs/R13_TRANSITION_PILOT.md','docs/R13_TRANSITION_PILOT.zh-CN.md','docs/R13_HOST_STEP_OBSERVE.md','docs/R13_HOST_STEP_OBSERVE.zh-CN.md','benchmark/r13-host-step-observe.json','.gitattributes']
backup=V/'publication-before';backup.mkdir(exist_ok=False)
for n in files:
 dst=backup/n;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(repo/n,dst)
put(backup/'manifest.json',[dict(path=n,sha256=sha(backup/n)) for n in files])
old=read(repo/'benchmark/r13-host-step-observe.json');assert all(sha(repo/z['path'])==z['sha256'] for z in old['source_bytes'])
put(repo/'benchmark/r13-host-step-observe.json',dict(old,state='COMPLETED_REVIEWED_NOT_ACCEPTED',active_gpu_job=None,active_reservation=None,GPU_diagnostic_results=1,review_complete=True,accepted=False,GPU_effect_proven=False,settled_cny='396.892675',all_reserved_cny='39.600000',worst_case_cny='436.492675',verdict='results/r13-host-step-observe-817515-verdict.json',latest_demo='assets/demos/r13-host-step-observe-AY-stress-early-full.mp4',next=v['study_decision'],updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
copied=[];sources=[]
def copy(src,dst):
 assert not dst.exists(),dst;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);assert sha(src)==sha(dst);rel=dst.relative_to(repo).as_posix();copied.append(rel);sources.append(dict(path=rel,source=str(src),sha256=sha(src)))
shutil.copy2(__file__,R/'stage_publication_817515.py')
pub=(P/'deployment/r13-backend-observe-review-20261109-r1/publish_816064.py').read_text('utf8').replace('r13-backend-observe-20261109-r1/job-816064','r13-host-step-observe-20261110-r1/job-817515').replace('816064','817515').replace('r13-backend-observe.json','r13-host-step-observe.json').replace('backend/reserve result','host-step result and current complete interruption demo')
(R/'publish_817515.py').write_text(pub,'utf8')
for p in sorted(V.glob('*.json')):copy(p,repo/'benchmark/results'/('r13-host-step-observe-817515-'+p.name))
for p,n in [(V/'AX-AY/clip-check.json','clip-check.json'),(N/'heartbeat-20261110-045848.json','terminal.json'),(J/'settlement.json','settlement.json'),(J/'receipt-final.json','export-receipt.json')]:copy(p,repo/'benchmark/results'/('r13-host-step-observe-817515-'+n))
for dirname in ['raw-loop-search-before-r2','finish-observations-path-failure-r1']:
 for p in sorted((V/dirname).rglob('*')):
  if p.is_file():copy(p,repo/'benchmark/review-tools/r13-host-step-observe-817515/failures'/dirname/p.relative_to(V/dirname))
for p in sorted(R.iterdir()):
 if p.suffix in ['.py','.cjs']:copy(p,repo/'benchmark/review-tools/r13-host-step-observe-817515'/p.name)
for p in sorted(V.glob('*.jpg')):copy(p,repo/'assets/demos/r13-host-step-observe-cards'/p.name)
copy(V/'player-browser.png',repo/'assets/demos/r13-host-step-observe-player.png')
media=[(V/'AX-AY/r13-AX-vs-AY.mp4','r13-host-step-observe-AX-AY-full.mp4'),(V/'AX-AY/r13-AX-vs-AY-listen-right.mp4','r13-host-step-observe-AX-AY-right.mp4')]+[(Path(z['path']),'r13-host-step-observe-'+z['arm']+'-'+z['phase']+'-full.mp4') for z in read(V/'full-video-check.json')]
records=[]
for src,name in media:
 dst=repo/'assets/demos'/name;assert not dst.exists();shutil.copy2(src,dst);assert sha(src)==sha(dst);records.append(dict(source=str(src),path=dst.relative_to(repo).as_posix(),bytes=dst.stat().st_size,sha256=sha(dst)))
en='''817515 AX/AY is reviewed; **continuity remains unaccepted**. [Latest complete action-interruption demo: AY, 10 November 2026, 85.45 seconds](assets/demos/r13-host-step-observe-AY-stress-early-full.mp4) retains both voices, the interrupted chin-hand task, new breakfast answer, all waits and a 0.9-second hold. Selected from this run, not proof of global superiority. [Full review](docs/R13_HOST_STEP_OBSERVE.md). Twelve complete calls retain25 whole-call events; AY host-step capture is unverified because the exact Slurm step is missing. AX's1.436-second exchange includes a1.391-second colour host span, not pure kernel time. GPU released,7.136 CNY settled once,105 hashes checked; settled plus all reservations436.492675 CNY of500. No new GPU reservation.'''
zh='''817515 AX／AY审查完成，**连续性仍未验收**。[最新完整动作打断demo：AY，2026年11月10日，85.45秒](assets/demos/r13-host-step-observe-AY-stress-early-full.mp4)保留双方声音、托下巴任务中途打断、早餐新回答、全部等待及0.9秒停顿。这是本轮选片，不证明总体最优。[完整审查](docs/R13_HOST_STEP_OBSERVE.zh-CN.md)。12通完整，25个整通事件；AY主步骤缺确切Slurm step仍未验证。AX1.436秒交换中colour主机跨度1.391秒，不是纯内核时间。GPU释放，仅结算7.136元，105SHA核验；累计加全部预留436.492675元／500元，无新GPU预留。'''
for n,needle,block in [('README.md','Next independent observation: [817515',en),('README.zh-CN.md','下一项独立观察：[817515',zh)]:
 p=repo/n;ls=p.read_text('utf8').split('\n');ids=[i for i,z in enumerate(ls) if z.startswith(needle)];assert len(ids)==1;ls[ids[0]]=block;p.write_text('\n'.join(ls),'utf8')
detail_en='''# AX/AY main-worker phase observation 817515

**Review complete; not accepted.** The newest complete action-interruption recording selected for the user is [AY early,85.45 seconds](../assets/demos/r13-host-step-observe-AY-stress-early-full.mp4), recorded10 November2026 on ACD1-22. Original capture `step-002-AY/captures/stress-early/20261110045804095.webm`, SHA `d1a5f54ca30fd0c8dbe9067b3aa47eeae63c231d5f76a3469913bf25a01e3b86`; MP4 SHA `80e455a50699cdbbaecb35359e993cf8d685ac76903e0f0babbc995c7f4fe7a3`. It contains the full p02/p11/p12/p02 sequence, both injected-user and decoded-avatar voices, original speed, every wait, the recovery and quiet tail. It is a selected current take, not a population-best or causal optimization claim.

The long task asks for a finger under the chin and three slow sentences about teamwork. Around40.82s the user interrupts: lower the hand and recommend one breakfast in one sentence. Old decoded voice is genuinely ongoing before notice; measured last old voice is about0.540s after estimated spoken interruption. Dense samples show chin hand41.2–42.3s and lowering42.4–42.8s. New reply's first decoded voice follows the new input end by3.399s; generated answer is “要不试试热腾腾的包子，吃完胃里暖和，还有劲儿干活。” Streaming reaches idle, the complete sound track and15-second low-avatar-RMS interval are retained, followed by another ordinary question. Generated text is not word-by-word listening proof. This take still has an899.9ms display/callback hold, missing exact native endpoint6080, and mouth motion after voice falls below0.008 RMS. These defects are visible, not cut out. AY late has larger holds, unknown callbacks and terminal callback absence; AX late suggests two breakfast alternatives; AX early uses palm/cheek and raises the hand again after the replacement. Those full counterexamples remain available.

AX retains816064 AX's15 bound source files byte-for-byte and explicitly binds the default-off host-step helper. AY adds only bounded main-worker observations and `LIVEACT_HOST_STEP_PHASE_TRACE=1`. Both arms have decode/backend/reserve tracing enabled. Original two synchronizations, model call, advance, timer, completion gate,5ms polling, outputs, audio, actions, threads, thresholds and memory limits remain unchanged. No pixel optimization, pruning or new producer observer was implemented. Fresh source/CPU/HTTP/WebRTC/model/allocator/TTS qualification preceded this job; it is not rerun here and does not imply H100 output/quality acceptance.

The job completed12:01:48–13:01:16 Beijing,3568 seconds,7.136000 CNY settled once. Six children were reaped, GPUs released and owned queue empty. The unique monitor exited and its OS lock released; export_ready is not restarted. All105 export SHA values passed, archive `96d75f30a063bce612cf0627cd0a04f0402f66fb43ef5b28b1d3b9f0e037bbdb`. Cumulative396.892675 plus all remaining independent reservations39.600000 equals436.492675 CNY, cap500. No new GPU reservation or job.

All12 input sequences match exact fixture hashes/order and are complete. Three formal pairs, early/late holdouts and warmups are separate. Formal ordinary first voice: AX3.422/AY2.6855s (six each); replacement voice3.341/4.461s (three each). Old-voice cancellation medians0.609/0.529s, AX three samples and AY two; AY formal1 was naturally quiet before notice and is excluded. Fixed AX-before-AY order and different generated answers prevent causal/general speedup claims.

Whole-call auditing finds25 display-or-callback gaps>=250ms (AX12/AY13), one known source advance>=500ms and five unknown callbacks, all in AY late. The550ms source advance1630→1641 in AX formal1 crosses source generations and includes the normal50ms step. AY late has1849.9ms callback hold,8095→unknown, a1000ms RTC flat interval, and1138.7ms right-censored terminal callback absence. Source generation and worker generation are independent; unknown RTP frames are not connected by one/two-frame proximity. Fourth ordinary gaps AX late350ms and AY late500ms, and AX warmup583.3ms, remain part of the result. The AY engine's original LF52110 loop_lag1545ms and nearby fanout/JPEG/logging stacks are retained observations, not a single causal explanation.

AX1150 and AY1102 complete decode traces; both probe source generations absent and unknown. Prefix/archive branches do not execute. Backend records2300/2204 form1150/1102 unique client/backend pairs with no illegal/unpaired records. Exact AX worker LF5385,trace3193473:590,worker generation3,stage575,first4697–4704 pairs to backend LF624: exchange1436.373204ms,colour/bg_lock host interval1390.652945ms,decode including original sync37.018257ms,post-final13.823754ms,guard1450.697241ms. Subsequent trace591 queues1158.883130ms; producer577 LF5389 gate1313.319660ms overlaps both and is not added. The corresponding buffered browser source4696→4697 gap is500ms, not1.436s. Original pending work/synchronization inside or before colour can contribute: no pure colour/DiT/CUDA kernel attribution follows. AY trace1035 first8121–8128 exchange583.088190ms includes backend decode-plus-sync516.766821ms; it must not be forced onto the earlier unknown8095 gap.

The new host-step diagnostic failed scope qualification. AX switch off produces zero records; AY switch on produces1102 records, **zero verified**. Both actual launch receipts have `batch_query_identity_conflict`: scheduler `StepId=817515.batch`, parsed `Nodes=1`, effective step null. Do not guess, reinterpret Nodes as hostname, or retroactively mark the traces valid. Both actual worker source hashes, other feature switches, launches and per-step service-ready are checked. The old producer intervals are separately retained. No material DiT bottleneck, PreSTP gate or isolated pixel-layout benefit is established.

Ordinary wait/admit AX16/16 and AY15/15, but ordinary openings16 each. AY formal2 fourth ordinary goes through retained speculative direct begin/promote: raw engine LF20815,21385–21392 and21404–21405;35220 prefed bytes. This is not a sixteenth _FypOrdinaryDeferred pass. Recorded ordinary PCM byte counts match original begin, no below-minimum flush; no GPU PCM content dump or short-force-flush coverage. Actual reserve snapshots AX192/AY470 expose required1200ms, deficit/elapsed/no-progress; maximum no-progress676.455949/1215.832448ms. Waits still emit frames, including AY late fourth ordinary4.193290s with84 emissions. Scope-overlapping reserve intervals are not summed into the whole wait. Inventory markers11/16 have actual window/admission linkage. Prior reserve timeouts not recurring is not a fix proof.

Strict owned triggers in both early calls:32+8 contiguous ActionPlan frames, exact same-generation emitted/browser ends6584/6080. Exact native end feedback is absent for both; completion samples6585/6082 satisfy the original >=end-1 gate but are not exact-end proofs. Adoption and fresh feedback remain separately checked. Five natural tails are source/send/browser aligned: AX2370–2371,2733–2736,3985,6025–6027 and AY5508. Ends3985/5508 lack exact native; drained remains sending only. Original one-frame-per-recv/next-recv drain,60-frame10-second bounds and all invalidation rules remain.

Twenty complete15-second avatar-decoded windows stay below0.008 RMS while sampled mouth motion persists. Replacement windows lack a natural-tail start, so motion is not automatically assigned to that branch. Actual visual review:23 anonymous images before unblinding,10 dense counterexamples,5 natural-tail,5 quiet-detail and2 title images. This is sampled inspection, not complete original-speed human/physical audiovisual acceptance.

Each GPU suite reports374 passed with five retained warnings. Seven original bootstrap/renderer process queries are empty. Both owners finish before all11/15 ACKs. Five prime restarts per arm have exact arithmetic and real ready-window output; AX counts19200/19200/19200/9600/9600, AY19200/9600/19200/19200/9600. Six VAD sessions per arm close their actual native threads; maximum native1, FIFO cap8, thread-ID reuse is not joined across sessions. Prompt publications193/184 with33 terminal events each, no recorded publication errors/HTTP409. Segments162/165 retain both owners and memory limits; allocation maxima2142.788/2555.371ms and capture2306.611/2758.171ms are host clocks, not per-token endpoints or GPU-copy completion. Host-register true/8,2-latent,8GiB pool/32GiB combined/16GiB per-owner history/10GiB headroom/128 frames32entries/80ms old-audio tail remain unchanged. TTS three regular project libraries and actual sampling SHA `6fc64e05bf660eaa9e2dc58db70cc8c854e1d222b3b5d1c6ef746e1d670ea32d` are checked with each service-ready receipt. All warning lines, untriggered branches and proof issues remain machine-readable; monitor ready=false never substitutes for service receipts.

Nine new videos: two audio-side comparisons with15 chapters/3359 frames at25FPS=134.36s, exact PCM join0ms, plus seven complete counterexamples. All full videos decode;27 voiced quarters match original audio above0.99989 correlation with at most21.333334ms AAC offset; one silent quarter is explicitly unverified for precise correlation. Player preserves37 prior groups and now has38 groups/528 chapters. Actual Chrome performs30 comparison seeks,9 complete-demo seeks, positive audio/video decoding and0.671907s playback advancement, then exits. Muted decoding is not physical audio verification. Canvas is file-updated only. Previous empty loop report, corrected underscore search, display-read error and supplemental-path error remain archived with original scripts.

Next work is local exact-source analysis of Slurm scope parsing and the observed colour/event-loop boundaries. No new GPU launch is justified automatically by host durations. Any future candidate requires independent source, negative cases, full fresh admission, freezing and budget guard. Old814404/816064 and all other failed evidence, models, Conda and immutable payloads remain unchanged; no repeated controls/settlement/export/source push or old-media upload.
'''
detail_zh='''# AX／AY主worker分段观察817515

**审查完成，连续性仍未验收。** 给用户选取的[最新完整动作打断demo为AY早插话，85.45秒](../assets/demos/r13-host-step-observe-AY-stress-early-full.mp4)，2026年11月10日ACD1-22实录。原始`step-002-AY/captures/stress-early/20261110045804095.webm`，SHA `d1a5f54ca30fd0c8dbe9067b3aa47eeae63c231d5f76a3469913bf25a01e3b86`；MP4 SHA `80e455a50699cdbbaecb35359e993cf8d685ac76903e0f0babbc995c7f4fe7a3`。完整p02／p11／p12／p02顺序、双方注入／解码声音、原速、全部等待、恢复和尾部保留。这是本轮选片，不证明总体最优或性能优化。

任务先要求手指托下巴、慢慢用三句话介绍小组项目；约40.82秒插话要求放手并用一句话推荐一种早餐。通知前旧声确实进行中，估计说话开始到旧解码声结束0.540秒；实际密集抽帧41.2–42.3秒见托下巴，42.4–42.8秒放手。新输入结束到首解码声3.399秒；生成回答“要不试试热腾腾的包子，吃完胃里暖和，还有劲儿干活。”。流转idle、整段声轨及完整15秒低音量尾部均保留，之后继续普通提问。生成文本不等于逐词人工听验；这条仍有899.9ms停顿、精确native末帧6080缺口和停声后嘴动，未剪除。AY晚插话有更长停顿、未知帧和末尾无回调；AX晚插话给两种早餐选择，AX早插话是掌心托脸且替换后再次抬手。其他完整反例全部保留。

AX保留816064 AX原15绑定文件字节，额外明确绑定默认关闭host-step helper；AY只增加主worker有界观察开关。两版decode／backend／reserve均开启；原两sync、model调用、advance、原timer、完成后清gate、5ms轮询、输出、音频、动作、线程、门限和内存不变。没有像素优化、pruning或新producer观察器。新源码／CPU／HTTP／WebRTC／模型／allocator／TTS资格在提交前已完成，本轮不重跑旧资格，CPU通过不能代替H100质量验收。

北京时间12:01:48–13:01:16运行3568秒，仅结算7.136000元，六子进程回收、GPU释放、本线队列空。唯一监控正常退出、OS锁释放，export_ready不重启。105文件逐SHA通过，archive `96d75f30a063bce612cf0627cd0a04f0402f66fb43ef5b28b1d3b9f0e037bbdb`。累计396.892675元＋全部剩余独立预留39.60元＝436.492675元，硬限500元，无新GPU预留／提交。

12通输入均按fixture内容SHA和顺序完整。正式3对、早晚两对、预热分列。正式普通首声AX3.422／AY2.6855秒各6；恢复3.341／4.461秒各3。旧声取消AX0.609秒3样本，AY0.529秒2样本；AY正式1通知前自然停声排除。固定AX先AY后且回答不同，不能证明总体或因果提速。

整通25个显示或回调≥250ms间隔，AX12／AY13；已知源前进≥500ms一次，AX正式1的1630→1641跨源代际550ms含正常50ms步长。AY晚插话5个未知回调，8095→未知处回调1849.9ms、RTC平段1000ms，终止前1138.7ms无回调为右截断。worker／source代际独立，不按差1–2帧强接未知RTP。第四普通之后AX晚350ms、AY晚500ms，以及AX预热583.3ms均保留。AY engine原LF52110 loop_lag1545ms和附近fanout／JPEG／logging瞬时栈不是单一因果解释。

AX1150／AY1102完整decode记录，probe的source generation全缺并保持未知，prefix／archive未触发。两版backend2300／2204记录形成1150／1102唯一完整配对，无非法或丢配。AX原worker LF5385 trace3193473:590、worker代际3、stage575、first4697–4704，精确对应backend LF624：exchange1436.373204ms、colour/bg_lock主机1390.652945ms、decode含原同步37.018257ms、final后13.823754ms、guard1450.697241ms。后trace591排队1158.883130ms、producer577 LF5389 gate1313.319660ms同时覆盖，不能相加。对应浏览器4696→4697停500ms，不是1.436秒。主机colour区间可能包含原排队／同步，不能称纯colour／DiT／CUDA内核。AY trace1035 first8121–8128 exchange583.088190ms、后端decode含sync516.766821ms，不能强接更早8095未知帧间隔。

新host-step观测**资格失败**：AX开关关、0记录；AY开关开、1102记录、0条verified。两版实际launch均`batch_query_identity_conflict`，scheduler `StepId=817515.batch`、解析`Nodes=1`，effective step为空。不猜、不把计数改称主机名、不追溯标成通过。实际开关、源码SHA、launch及每step service-ready另证；旧producer跨度独列。未证明DiT实质瓶颈、PreSTP门或像素布局收益。

ordinary wait/admit AX16／16、AY15／15，但ordinary opening各16。AY正式2第四普通走原speculative直接begin／promote，engine LF20815、21385–21392、21404–21405记录35220 prefed字节，不算第16次_FypOrdinaryDeferred通过。已记录PCM字节与原begin一致，没有低于门限短flush；无GPU内容dump。AX192／AY470实际reserve快照有required1200ms、deficit／elapsed／no_progress，最大无进展676.455949／1215.832448ms。等待仍发帧，AY晚第四普通等待4.193290秒期间84次emitted；多scope reserve区间不能相加当整段等待。库存11／16有源窗口与准入对应；旧超时未复现不是修复证据。

strict owned两版早插话均连续32＋8帧，精确末6584／6080有同代际emitted和浏览器对应，但native末帧均缺；完成时样本6585／6082满足原≥end-1门，不能冒称精确末端。adopt后的近期反馈另核。自然尾部5次：AX2370–2371、2733–2736、3985、6025–6027与AY5508均连续源／发送／浏览器，3985与5508缺精确native。drained仅发送；每recv一帧、下一recv才drained、60帧10秒及全部失效规则保留。

20段完整15秒数字人解码音量低于.008RMS仍嘴动。替换区间没有对应natural-tail start，不归因该分支。实际先看23匿名图，再10密集／5尾部／5静音细节／2标题首帧，仅抽帧，不是完整原速人工或物理声画验收。

GPU每版374通过、5警告保留，7次原始bootstrap／renderer空进程查询。11／15次ACK之前双owner完成。每版5次prime精确算式与首ready真输出；AX样本19200／19200／19200／9600／9600，AY19200／9600／19200／19200／9600，不能沿用旧版“全部19200”。VAD每版6会话实际线程退出，native最大1、FIFO8，复用线程ID不跨会话接。prompt发布193／184、terminal各33，无记录错误或HTTP409。分段162／165，host分配最大2142.788／2555.371ms、capture2306.611／2758.171ms，不是逐token端点或DMA完成。host-register true／8、2-latent、8GiB池／32GiB合计／每owner16GiB历史／10GiB空闲／128帧32条／80ms旧音尾不变。TTS三普通库、实际sampling SHA `6fc64e05bf660eaa9e2dc58db70cc8c854e1d222b3b5d1c6ef746e1d670ea32d`和每step服务ready已核，全部警告及未触发项保留，不以monitor ready替代。

9新视频：双声轨对照15章3359帧25FPS＝134.36秒、精确PCM拼接0ms；7完整反例全片解码通过。有声四分区27项相关大于.99989，AAC最大偏移21.333334ms，1静音区精确相关未验证。播放器旧37组不变、现38组528章；真实Chrome30次对照跳转和9次完整demo关键位置、正声画解码和.671907秒播放推进，随后退出。静音浏览器不等于物理声音验收。Canvas只更新文件，不冒称渲染。旧空loop派生报告、下划线检索修正、显示读取错误和辅助路径错误与原脚本均留档。

后续只做本地确切scope解析和colour／事件循环边界研究。主机时长不会自动触发GPU：新候选仍须独立源码、负例、全套资格、冻结与预算守卫。814404／816064及全部旧失败、模型、Conda、冻结包原样保留，无重复控制／结算／导出／源码push或旧媒体重传。
'''
def space(t):
 parts=re.split(r'(`[^`]*`|\[[^\]]*\]\([^)]*\))',t);return ''.join(z if i%2 else re.sub(r'(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])',' ',z) for i,z in enumerate(parts))
for n,t in [('docs/R13_HOST_STEP_OBSERVE.md',space(detail_en)),('docs/R13_HOST_STEP_OBSERVE.zh-CN.md',detail_zh)]:
 (repo/n).write_text(t+'\n\n'+' · '.join('['+z['path'].split('/')[-1]+'](../'+z['path']+')' for z in records)+'\n\n[Machine-readable verdict](../benchmark/results/r13-host-step-observe-817515-verdict.json)\n','utf8')
for n,target,label in [('docs/R13_TRANSITION_PILOT.md','R13_HOST_STEP_OBSERVE.md','817515: new complete interruption demo, unresolved holds and host-step scope failure'),('docs/R13_TRANSITION_PILOT.zh-CN.md','R13_HOST_STEP_OBSERVE.zh-CN.md','817515：新完整打断demo，停顿及host-step身份缺口保留')]:
 p=repo/n;p.write_text(p.read_text('utf8')+'\n\n## 817515\n\n['+label+']('+target+')\n','utf8')
p=repo/'.gitattributes';p.write_text(p.read_text('utf8')+'\n# Preserve817515 result/review/failure bytes.\nbenchmark/results/r13-host-step-observe-817515-* -text\nbenchmark/review-tools/r13-host-step-observe-817515/** -text\n','utf8')
batches=[[records[0]['path']],[records[1]['path']],[z['path'] for z in records[2:5]],[z['path'] for z in records[5:7]],[z['path'] for z in records[7:]],copied+files]
assert len(records)==9 and len(set(p for b in batches for p in b))==sum(map(len,batches))
put(V/'publication-plan.json',dict(base_head=head,media=records,files=copied+files,batches=batches,byte_sources=sources,total_new_media=9,old_media_unchanged=True,candidate_source_hashes_preserved=True))
print(json.dumps(dict(media=9,bytes=sum(z['bytes'] for z in records),proofs=len(sources),batches=len(batches))))
