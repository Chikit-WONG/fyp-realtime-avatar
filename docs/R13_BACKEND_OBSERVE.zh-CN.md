# AW／AX后端与reserve观察816064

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


[r13-backend-observe-AW-AX-full.mp4](../assets/demos/r13-backend-observe-AW-AX-full.mp4) · [r13-backend-observe-AW-AX-right.mp4](../assets/demos/r13-backend-observe-AW-AX-right.mp4) · [r13-backend-observe-AW-warmup-full.mp4](../assets/demos/r13-backend-observe-AW-warmup-full.mp4) · [r13-backend-observe-AW-pair-1-full.mp4](../assets/demos/r13-backend-observe-AW-pair-1-full.mp4) · [r13-backend-observe-AW-stress-early-full.mp4](../assets/demos/r13-backend-observe-AW-stress-early-full.mp4) · [r13-backend-observe-AW-stress-late-full.mp4](../assets/demos/r13-backend-observe-AW-stress-late-full.mp4) · [r13-backend-observe-AX-pair-1-full.mp4](../assets/demos/r13-backend-observe-AX-pair-1-full.mp4) · [r13-backend-observe-AX-pair-2-full.mp4](../assets/demos/r13-backend-observe-AX-pair-2-full.mp4) · [r13-backend-observe-AX-stress-early-full.mp4](../assets/demos/r13-backend-observe-AX-stress-early-full.mp4)

[Machine-readable verdict](../benchmark/results/r13-backend-observe-816064-verdict.json)
