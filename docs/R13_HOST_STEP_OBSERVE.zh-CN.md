# AX／AY主worker分段观察817515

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


[r13-host-step-observe-AX-AY-full.mp4](../assets/demos/r13-host-step-observe-AX-AY-full.mp4) · [r13-host-step-observe-AX-AY-right.mp4](../assets/demos/r13-host-step-observe-AX-AY-right.mp4) · [r13-host-step-observe-AX-warmup-full.mp4](../assets/demos/r13-host-step-observe-AX-warmup-full.mp4) · [r13-host-step-observe-AX-pair-1-full.mp4](../assets/demos/r13-host-step-observe-AX-pair-1-full.mp4) · [r13-host-step-observe-AX-stress-early-full.mp4](../assets/demos/r13-host-step-observe-AX-stress-early-full.mp4) · [r13-host-step-observe-AX-stress-late-full.mp4](../assets/demos/r13-host-step-observe-AX-stress-late-full.mp4) · [r13-host-step-observe-AY-pair-1-full.mp4](../assets/demos/r13-host-step-observe-AY-pair-1-full.mp4) · [r13-host-step-observe-AY-stress-early-full.mp4](../assets/demos/r13-host-step-observe-AY-stress-early-full.mp4) · [r13-host-step-observe-AY-stress-late-full.mp4](../assets/demos/r13-host-step-observe-AY-stress-late-full.mp4)

[Machine-readable verdict](../benchmark/results/r13-host-step-observe-817515-verdict.json)
