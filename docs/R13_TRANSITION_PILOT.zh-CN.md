# r13 说话与聆听之间为什么会跳？

[English](R13_TRANSITION_PILOT.md) · 简体中文

在上次[待机手势对照](R13_IDLE_GESTURES.zh-CN.md)里，三次正常回答结束时，有八张画面已经到达网关，却没被选来播放。另一通对话里，动作突变已经存在于连续生成的两帧中。

六通对话在回答“什么是人工智能”时都触发了 `think`，这个动作会把手指抬到下巴。动作本身指定两段收手，运行配置统一压成一段。H0 第二轮第 2635、2636 帧就在收手结束后的第一个生成块，这使收手时长成为可以单独验证的因素。

## 怎么对照

- **A 原版**用原来的选帧和动作配置。
- **F 选帧版**在正常回答接近结尾，且确认音频终点与动作时间对得上时，根据实际送出的声音逐步调整画面。它也会更均匀地消化小段积压的帧。旧声音的打断流程沿用 A。[补丁](../benchmark/candidates/r13-transition-selection.patch)
- **M 收势版**在回答自然结束或被打断时，提示生成器沿用当前身体姿势，让已经开始的动作逐步收住。已经发出的明确手势保留自己的收手计划。[补丁](../benchmark/candidates/r13-transition-settle.patch)

三个版本用同一节点的三张 H100、同一套录音，各做一次预热、三通正式网页对话。每通都包含正常回答、语音打断和恢复。录像保留提问和回答声音。逐段检查原速画面，并核对浏览器首声、首帧和旧声音停止的时间。[验收口径](../benchmark/r13-transition-pilot.json)

**后续候选 R** 单独恢复 `think` 的第二段收手。对真实网关的 CPU 检查覆盖了 18 种已注册动作，只有 `think` 的时长发生变化，显式设为零时仍可关闭收手。另有明确要求“托下巴”的录音，用于检查提早插话和较晚插话。[补丁](../benchmark/candidates/r13-think-release.patch)

每个补丁各用一份独立副本运行，原版保留作对照。

## 第一轮结果

九通正式对话都录到了双方声音、语音打断和恢复回答。12,728 次浏览器画面回调全部匹配到输出帧，人物首次出现后没有再次接近全黑。可以看[第一轮语音打断](../assets/demos/r13-transition-pilot-first-barge.mp4)和[第二轮正常回答结束](../assets/demos/r13-transition-pilot-second-answer-end.mp4)。左侧是 A，右侧是 F。

普通回答首声／首帧中位数，A 为 2.05／2.58 秒，F 为 1.93／2.34 秒。插话到旧声音停止，A 为 0.37 秒，F 为 0.61 秒。三轮里看得见的大动作各有差异。F 的收尾时钟没有记录到一次实际调整。原版关闭可选播放调度时，当前人物要从真实网页会话取得。

M 记录到三次打断标记，选中和生成的收势提示均为零。正在运行的配置关闭了它所依赖的可选动作模块。这批画面无法验证收势方向的效果。复核版改接实际生效的原生结束和打断方法，并要求核对 worker 收到指令、生成了哪些块、浏览器显示了哪些帧。[逐通结果](../benchmark/results/r13-transition-pilot.json) · [复核方案](../benchmark/r13-transition-confirmation.json)

复核中，**S** 从当前网页会话取得人物，**Q** 从原生入口发送一个生成块的收势指令，**R** 恢复托下巴动作已有的两段收手。三项分别与 A 对照。[S 补丁](../benchmark/candidates/r13-transition-selection-v2.patch) · [Q 补丁](../benchmark/candidates/r13-native-settle.patch)

## 打断时，已经生成的画面去了哪里？

原版 A 的三次打断发生时，网关均已提前收到 2.35 秒的画面。浏览器收到打断通知后，各轮仍分别显示了提前生成的 10、14、13 张不同画面，发送时已标为倾听。接到下一段时，只过了 50～67 毫秒，模型画面的时间却分别往前跳了 2.70、2.50、2.55 秒。三处切换前后的原始画面都在录像中。这些提前生成的画面也可能在做倾听动作，这一计数不能用来推断旧声音还在播放。[测量代码](../benchmark/r13_commit_window.py) · [逐通证据](../benchmark/results/r13-commit-window-pilot.json)

Speculative Sampling 把已经播出的部分保留，允许重做尚未播出的部分。论文在 8 张 B300 上测得，低频指令、长窗口条件下，Sol-H3 从收到新指令到显示新画面的中位数从 4.49 秒降到 1.42 秒。我们借鉴它来追踪打断处前后两张画面能不能接上。语音回答的等待时间、模型连续两帧之间的手部跳动，仍各自测量。[论文表 3](https://arxiv.org/html/2610.20556v1#S4.SS3) · [作者代码](https://github.com/Yubo-Shankui/SpeculativeSampling)

## 11月1日复核结果

作业 786565 在同一组三张 H100 上，每版完成三通正式对话、两通提早／较晚打断。20 通都录到双方声音并恢复回答；人物首次出现后没有再接近全黑。87 分 18 秒后释放 GPU，费用 10.476 元。

正式中位数，单位秒（普通首声／首帧；旧声停止；恢复首声／首帧）：**A：2.32／2.70；0.49；2.52／2.70。R：2.03／2.53；0.55；2.78／2.89。Q：2.03／2.54；0.59；2.28／2.43。S：1.83／2.48；0.55；2.28／2.76。**普通回答每版六次，其余各三次。回答内容和动作会变化，这个小样本还不能证明延迟稳定下降。[逐通与追加用例结果](../benchmark/results/r13-transition-confirmation.json)

**跳变仍未解决。**R 虽然延长了收手，第一轮回答结束仍漏播了三幅已到网关的画面。Q 的收势帧确实生成并显示了，但没有落在三处检查边界的前后 0.75 秒内。S 的选帧分支已生效，但正式打断中仍会在 33～50 毫秒内跳过 1.9～2.5 秒的源画面。另一个 A 的突变就发生在相邻生成帧之间，因此单改播放还不够。

[看 A 与 S：第一轮语音打断](../assets/demos/r13-confirmation-A-S-first-barge.mp4) · [看 A 与 R：第一轮回答结束](../assets/demos/r13-confirmation-A-R-first-end.mp4)。左边是 A，默认声音来自 A；第二音轨是候选版。打断片段含提问和回答声音，保持原速。本次先看匿名帧序列再解盲；网页扩展未连接，未完成独立的原速界面播放复核，不能称为完整人工声画验收。

下一轮分别验证 **T：快速停声与连续画面接续**，以及 **U：将普通思考与明确要求的托下巴手势分开**，继续独立对照 A。[下一轮方案](../benchmark/r13-intent-tail-pilot.json) · [U 补丁](../benchmark/candidates/r13-reply-intent.patch)

## 短音尾与手势语义对照

作业 787574 完成 **9 通正式、6 通追加测试**，另有独立预热。均录到双方声音，GPU 已释放，花费 8.018 元。**T 和 U 都还没有解决跳变。**

正式测试中位数，单位秒：

| 版本 | 普通首声 | 普通首帧 | 旧声停止 | 恢复首声 | 恢复首帧 |
|---|---:|---:|---:|---:|---:|
| A · 原版 | 2.23 | 2.35 | 0.47 | 2.52 | 2.65 |
| T · 短音尾 | 2.55 | 2.68 | 0.57 | 3.40 | 3.56 |
| U · 区分手势语义 | 1.92 | 2.36 | 0.53 | 2.28 | 2.69 |

普通回答各六次，停声和恢复各三次。T 五次打断都实际保留了最多 80 毫秒音尾，但会先停住 0.65～0.85 秒，再跳过 1.65～2.55 秒的源画面。原来只统计 100 毫秒内跳帧会漏掉它，现在已补上“停顿后再跳”的检查。U 的普通思考不再自动变成托下巴，但仍有跳变；一次提早打断还在生成端停了约 20 秒，对应 step0 耗时 20.97 秒，具体慢因尚未确定。

[看 A／T：第一轮打断](../assets/demos/r13-intent-tail-A-T-first-barge.mp4) · [看 A／U：提早打断，保留完整等待](../assets/demos/r13-intent-tail-A-U-early-barge.mp4) · [逐通结果](../benchmark/results/r13-intent-tail.json)。左侧和默认声音都是 A，第二音轨是右侧；两条音轨都包含输入和回答。录像来自服务器浏览器，本次先看匿名帧序列，再核对源帧日志，尚未完成独立人工原速声画验收。

下一版 **V** 单独保留已完成手势的双卡回退记录，让接续点更靠近最后播出的画面；仍拒绝正在执行的手势和场景切换。用 **A／T／V** 对照，区分回退记录和短音尾各自的作用。[方案](../benchmark/r13-gesture-history-pilot.json) · [基于冻结 r13 的补丁](../benchmark/candidates/r13-gesture-history.patch)。CPU 回退与原协议测试 122 项通过，3 项 GPU 测试暂跳过；GPU 效果待验证。

## 手势回退记录结果

作业 **788058** 完成9通正式、6通追加测试，预热另列，均录到双方声音。三张 GPU 已在60分钟后释放，费用 **7.20元**。**V 版仍未通过连续性验收。**

正式测试中位数，单位秒：

| 版本 | 普通首声 | 普通首帧 | 旧声停止 | 恢复首声 | 恢复首帧 |
|---|---:|---:|---:|---:|---:|
| A | 1.82 | 2.42 | 0.57 | 2.24 | 2.64 |
| T | 2.58 | 2.74 | 0.59 | 3.30 | 3.48 |
| V | 2.67 | 2.82 | 0.53 | 3.38 | 3.52 |

普通回答各六次，打断和恢复各三次。V 发出四次历史接续请求，三次收到回退成功确认，但只有提早打断那通实际恢复了历史手势。多数请求只剩两到四个双卡共同回退点，有些仍远在正在播放的画面之后。V 仍会停住0.65～1.10秒，再跳过1.30～3.80秒的源画面。较晚打断虽未测到向前跳帧，却有一次1.79秒绘图间隔及缺失的源帧标记，也不能算通过。

[第一轮打断](../assets/demos/r13-history-A-V-first-barge.mp4) · [确实恢复历史手势的提早打断](../assets/demos/r13-history-A-V-early-barge.mp4) · [逐通结果](../benchmark/results/r13-gesture-history.json)。左侧 A，右侧 V；默认音轨是 A，第二音轨是 V，均含输入和回答，保留完整等待。已审看匿名帧序列和跳变前后连续帧，独立人工原速声画验收待完成。

下一版 **W** 保留 V 的代码，把每张渲染卡的回退历史从8GiB显存改为最多32GiB锁页内存，仍最多八个生成阶段。先测双卡回退正确性，再用相同录音比较 A／V／W。这是整项存储策略的对照，暂不单独区分容量和存放位置的贡献；历史可能更完整，也可能增加复制延迟。[方案及配置](../benchmark/r13-host-history-pilot.json)

## 内存历史结果与连续调试

作业 **788560** 完成了15通正式及追加测试，GPU已释放，费用 **9.804元**。W三轮正式测试跳过的源画面缩短到0.50～0.55秒，但仍先停住1.00～1.55秒。回退恢复本身耗时0.28～0.83秒，因此仍未通过。W普通／恢复首声中位数是2.61／3.82秒，A是2.06／2.22秒。[逐通结果](../benchmark/results/r13-host-history.json)。

下一版X把重复覆盖的缓存区间只恢复一次，每张卡集中等待一次复制完成，保留精确KV、量化尺度及归属检查。采用最多四小时的一次GPU分配，保留语音后端，连续短测、修改、复测；不用的时间提前释放。短测改善后，再完成三轮正式对照。

[观看A／W第一轮打断](../assets/demos/r13-host-history-A-W-first-barge.mp4)。原速；左侧和默认声音是A，右侧和第二音轨是W。两条音轨均包含提问及回答。

## 合并缓存恢复结果与真实音频终点

作业 **789182** 为 W、X 各录制一通短对照，预热另计。X 的 **172 项 GPU 环境测试全部通过**，包括双卡精确恢复。双方声音和全部 2,849 个源帧标记均已核验。GPU 使用 57 分 39 秒后释放，实际费用 **6.918 元**。

| 单通结果 | W | X |
|---|---:|---:|
| 精确回退耗时 | 478 毫秒 | 280 毫秒 |
| 插话到恢复期间最大画面停顿 | 1.08 秒 | 0.75 秒 |
| 此停顿后跳过的源画面时间 | 0.55 秒 | 0.60 秒 |
| 再次回答：解码首声／显示首帧 | 5.76／5.10 秒 | 5.98／6.12 秒 |

**X 仍未通过连续性验收。** 缓存恢复更快，但停顿和跳帧还在；X 后面还出现 0.32 秒和 0.45 秒停顿。服务端发帧记录也有这些间隔，因此不能只归因于浏览器录像。X 的一次波形估计显示，插话开始后 28 毫秒就是最后一个旧音节，但它处于打断通知之前的自然停顿，不能当成“28 毫秒停声”。

[看 W／X：回答结束、打断和恢复](../assets/demos/r13-coalesced-W-X.mp4) · [逐次延迟](../benchmark/results/r13-coalesced-undo.json)。**左侧 W，右侧 X。** 第一音轨是 W，第二音轨是 X，两条都有输入和回答。27 秒视频保持原速和打断后的完整等待。已先匿名看连续帧再解盲，独立人工原速声画验收仍待完成。

四小时只是占卡上限。两组短测结束后，模型检查没有赶上 15 分钟接续窗口，节点按设定停止；该作业没有再跑正式 A 组。

**Y** 只额外改一处：旧语音结束后，WebRTC 仍发静音，时钟继续走；不能用这个时钟把切换点推到真实语音终点之外。Y 限制这个源画面时钟，同时保留已发出的帧边界及双卡回退检查。这是在验证已定位的边界问题，还不能说整体已修好。

作业 **789937** 预先排好 **X／A／Y**，各三轮正式测试、两次早晚打断，最后明确停止。同三张 H100、同录音，最多两小时／14.40 元；开始录制和释放 GPU 都不依赖模型唤醒。[实验方案](../benchmark/r13-finite-endpoint.json) · [在 X 上的增量补丁](../benchmark/candidates/r13-finite-endpoint.patch) · [7 项网关边界测试](../benchmark/candidates/test_r13_finite_endpoint.py)。测试需在已安装 Y 网关的 engine Conda 环境中运行。

## 真实音频终点：正式对照结果

作业**789937**完成9通正式和6通早／晚插话测试，随后释放GPU。本次**8.958元**，累计已结算**244.02元**。**Y减少了源画面前跳，但仍会停住，整体回答延迟也没有改善。**

| 正式测试 | A原版 | X合并恢复 | Y真实音频终点 |
|---|---:|---:|---:|
| 普通回答：解码首声 | 2.00秒 | 2.66秒 | 2.60秒 |
| 普通回答：显示首帧 | 2.50秒 | 2.77秒 | 2.75秒 |
| 打断后回答：解码首声 | 2.62秒 | 4.44秒 | 4.76秒 |
| 打断后回答：显示首帧 | 2.86秒 | 4.56秒 | 4.90秒 |
| 各通打断至恢复的最大画面间隔 | 0.07～0.12秒 | 0.60～1.13秒 | 0.55～1.00秒 |
| 该区间最大的源时间前跳 | 2.55～2.80秒 | 0.60～1.75秒 | 0.15～0.40秒 |

回答时间为中位数：各版6次普通回答、3次打断后回答。源时间前跳包含正常的一帧间隔，不能全部算作丢失画面。追加的提前插话中，Y仍停住0.73秒后前跳1.70秒；较晚插话也停住1.12秒，均未通过。

Y的音频终点修正实际触发4／5次，其中3次收到生成线程的回退确认，恢复耗时306～312毫秒。提前插话没有进入这条路径。X／Y预热录像只有8帧／秒，未通过帧率检查，单独保留；15通正式和追加录像均通过声画记录检查。A第1通和Y第3通的旧声恰好处在自然停顿，不计入停声速度中位数。原始值保存在[逐通结果](../benchmark/results/r13-finite-endpoint.json)和[63轮回答CSV](../benchmark/results/r13-finite-endpoint-per-turn.csv)中。

**观看：左A、右Y。**[第一轮插话](../assets/demos/r13-finite-A-Y-pair-1-barge.mp4) · [第二轮停顿](../assets/demos/r13-finite-A-Y-pair-2-barge.mp4) · [提前插话反例](../assets/demos/r13-finite-A-Y-stress-early-barge.mp4)。音轨1为A，音轨2为Y；两边都有提问和回答，保留原速及完整等待。已先匿名复核连续画面和回答结束后的15秒，再解盲。这里是服务器浏览器录制，尚未进行独立人工声画验收；固定测试顺序及回答内容差异也限制了结论范围。

下一版**Z**保留Y的终点修正，尝试把精确回退缓存放在GPU显存：每份最多16GiB，并保留10GiB空闲余量，不足时回到主内存。历史长度、GPU归属和已播前缀检查保留。CPU生成器回归177项通过，11项GPU专用检查留待实测。[实验协议](../benchmark/r13-resident-undo.json) · [基于Y的独立补丁](../benchmark/candidates/r13-resident-undo.patch) · [显存与精确恢复测试](../benchmark/candidates/test_r13_resident_undo.py)。

## 显存历史对照结果

作业 **790268** 完成六通正式和四通早／晚打断测试，录下双方声音。GPU已释放，88个导出文件校验通过；花费 **5.444元**，累计249.46元。**Z缓存恢复更快，但画面仍卡顿，尚未通过。**

| 同作业正式中位数（秒） | Y | Z |
|---|---:|---:|
| 普通回答首声／首帧 |2.75／2.92|2.59／2.71|
| 插话有声开始→旧声停止 |0.59|0.52|
| 插话说完→恢复首声／首帧 |3.64／3.83|4.56／4.70|

普通回答每版六次、恢复三次。Z有一次旧声音在打断通知前已自然停顿，所以停声只统计另外两次。顺序固定为Y→Z，生成的回答也不同，这还不是最终随机化benchmark。

Z三次正式测试的真实缓存恢复耗时143～196毫秒；Y两次实际进入该分支时为291～311毫秒。显存恢复及内存回退都确实发生了。但Z画面仍停住0.72～0.78秒，随后源时间前跳0.25～0.60秒。另一次正常回答结束从源帧7112跳到7145，前跳1.65秒；两段回答结束后的待机还有0.82～1.28秒服务端停顿。源时间前跳数包含正常50毫秒帧间隔。

[正式插话](../assets/demos/r13-resident-Y-Z-pair-2-barge.mp4) · [提前插话](../assets/demos/r13-resident-Y-Z-stress-early-barge.mp4) · [回答结束跳变反例](../assets/demos/r13-resident-Y-Z-stress-late-end.mp4) · [逐通结果](../benchmark/results/r13-resident-undo.json) · [延迟CSV](../benchmark/results/r13-resident-undo-per-turn.csv)。左边及默认声音是Y，右边及音轨2是Z。录像保留完整等待和双方声音，来自服务器网页注入录音及真实WebRTC；已审看匿名连续帧和密集反例帧，尚无独立人工原速声画验收。

接下来 **AA** 只修已复现的播放切换错误：`show_idle_motion()`还在“说话”模式时过滤队列，误删了后面有效的待机过渡帧。改为先进入聆听再筛选，并以已验证的真实PCM终点为界。CPU上原版四种情况失败，AA能保留32张过渡帧，12项媒体用例全部通过。打断隔离和明确的切换边界不变。[基于Z的增量补丁](../benchmark/candidates/r13-natural-handoff.patch) · [测试计划](../benchmark/r13-natural-handoff.json)。作业 **790639** 已正常排队，自动完成Z／AA录制后停止；仍需GPU实测。

## 回答结束接续结果

作业 **790639** 完成6通正式、4通早晚插话及2次独立预热，录下双方声音，GPU已释放。本次 **6.434元**，累计 **255.895元**。

**AA改善了正常收尾，但打断仍未通过。** AA五次正常结束均未跳过源画面；Z有两次源时间前跳1.30秒和1.85秒。不过AA正式打断仍停顿0.617～0.917秒，晚打断停顿1.217秒，一次正常待机停顿1.717秒。

| 同作业正式中位数 | Z | AA |
|---|---:|---:|
| 正常回答：解码首声／显示首帧 | 2.684／2.841秒 | 2.513／2.640秒 |
| 恢复回答：解码首声／显示首帧 | 4.301／4.425秒 | 3.418／3.570秒 |
| 插话后旧声停止 | 0.588秒（3次） | 0.547秒（1次） |

正常／恢复分别每版6／3次。AA另两次旧声在打断通知前已经自然暂停，不计入取消速度。固定先Z后AA、回答内容不同，不能据此宣称整体延迟稳定下降。

**左Z／右AA：**[正常收尾](../assets/demos/r13-natural-Z-AA-pair-2-end.mp4) · [正式打断](../assets/demos/r13-natural-Z-AA-pair-2-barge.mp4) · [较晚打断](../assets/demos/r13-natural-Z-AA-stress-late-barge.mp4)。音轨1是Z、音轨2是AA，均含输入和回答声音，保留原速及完整等待；完整拼接视频的音频对齐偏差不超过36毫秒。[逐通结果](../benchmark/results/r13-natural-handoff.json) · [延迟CSV](../benchmark/results/r13-natural-handoff-per-turn.csv)。

已审看匿名全区间和密集连续帧。这是服务器浏览器注入固定录音的测试，不是物理麦克风／扬声器实测，也尚无独立人工声画验收。

下一版 **AB2** 针对已定位的2.018秒等待：下一音频窗口未声明、可播画面偏少时，保留80毫秒元数据宽限，再补充原有有界静音目标。已声明窗口、源时钟边界和归属检查不变；CPU与GPU结果分别记录。

## 空窗口补充对照结果

作业 **791256** 完成六通正式、四通早／晚打断，以及两通独立预热，均录下双方声音。GPU 已释放，用时56分37秒，花费 **6.794元**，累计 **262.69元**。**AB2 仍未通过连续性验收。**

| 正式中位数（秒） | AA | AB2 |
|---|---:|---:|
| 普通回答首声／首帧 |2.64／2.81|2.67／2.75|
| 插话有声开始→旧声停止 |0.57|0.61|
| 插话说完→恢复首声／首帧 |3.34／3.53|4.32／4.53|

普通回答每版六次，停声和恢复各三次。测试顺序固定、生成回答不同，不能据此认定整体延迟稳定改善。

AB2 的空窗口补充分支实际触发四次，但正式打断仍停住 **0.67～0.87秒**；AA 为 **0.57～0.77秒**。AB2 提前插话时停住0.95秒，再前跳0.85秒源时间。所检查的正常结束路径没有大段跳过源帧，但 AB2 一段待机仍停住1.22秒；AA 一段待机有三个源标记未匹配，不能忽略。缓存恢复也不是全部等待：一个 AB2 片段约0.42秒用于到达并完成回退，再约0.45秒生成第一段新画面。

[第一轮插话](../assets/demos/r13-empty-window-AA-AB2-first-barge.mp4) · [提前插话](../assets/demos/r13-empty-window-AA-AB2-early-barge.mp4) · [正常结束后完整15秒](../assets/demos/r13-empty-window-AA-AB2-normal-tail.mp4) · [逐通结果](../benchmark/results/r13-empty-window.json) · [延迟CSV](../benchmark/results/r13-empty-window-per-turn.csv)。

左边及默认声音是 AA，右边及音轨2是 AB2。保留双方声音和完整等待。计时来自服务器网页注入录音、解码声音和显示帧；已审看匿名连续帧及密集反例帧，尚未完成独立人工原速声画验收。88个导出文件 SHA 全部核验。

下一步把双卡缓存恢复与首段画面生成分开检查。缩短首段可能减少等待，但不能单独解决切换位置太粗的问题。原 Demo 和历次候选均保留。

CPU候选：**AC** 让两张卡在原有线程中同时恢复精确缓存；**AD2** 再将打断后的首段改为经双方协商的4帧，随后8帧、16帧。AA作为基线。[计划](../benchmark/r13-restart-latency.json) · [AC补丁](../benchmark/candidates/r13-parallel-owner-restore.patch) · [AD2补丁](../benchmark/candidates/r13-four-frame-restart.patch)。HPC3实际CPU检查通过：AA177项、AC182项、AD2 202项模型侧测试，网关每组31项；四通CPU自动录像均通过20FPS校准。作业791928录完AA一轮后退出：第二轮网页随机分到Chromium禁止的6665端口，AC／AD2尚未运行。GPU已释放，花费3.796元，累计266.48元。录制工具的端口修复已通过8项回归、20次真实Chromium页面检查和4通20FPS的CPU声画录制。作业792294已正常排队，AA／AC／AD2模型代码不变，实际效果仍待实测。[失败记录](../benchmark/results/r13-restart-port-failure.json) · [录制补丁](../benchmark/candidates/r13-recorder-ports.patch) · [Chromium端口规则](https://github.com/chromium/chromium/blob/main/net/base/port_util.cc)。


## 并行恢复与四帧首段结果

**792294** 完成18通：9通正式、6通早晚打断、3通预热。GPU已释放；本次 **8.11元**，累计 **274.59元**。**两种候选均未通过连续性验收。**

| 正式中位数（秒） | AA | AC | AD2 |
|---|---:|---:|---:|
| 普通回答首声／首帧 | 2.97 / 3.10 | 2.57 / 2.72 | 2.79 / 2.99 |
| 开始插话→旧声音停止 | 0.57 | 0.55 | 0.55 |
| 插话说完→恢复首声／首帧 | 4.44 / 4.61 | 3.96 / 3.65 | 5.62 / 5.75 |

普通回答每版6条、恢复3条；停声3/2/3条，排除自然停顿。组序固定且回答不同，不能据此宣称整体延迟稳定改善。

AC双卡并行恢复、AD2四帧首段均生效，但AA/AC/AD2正式打断仍分别停住 **0.57～0.82／0.87～0.95／0.68～0.75秒**。AD2提前插话停0.67秒后源时间前跳3.30秒，AA前跳2.10秒；两次均因当前手势未结束而拒绝回退。AD2还有一次13.82秒恢复等待，视频生成侧约5秒停顿抬高了后续缓冲要求。源前跳包含正常50毫秒帧间隔。

**左AA，右候选：**[AC正式打断](../assets/demos/r13-restart-AA-AC-formal.mp4) · [AD2提前打断](../assets/demos/r13-restart-AA-AD2-early.mp4) · [AD2完整长等待](../assets/demos/r13-restart-AA-AD2-long-wait.mp4)。音轨1为AA、音轨2为候选，均有双方声音，原速和完整等待保留。完整拼接音轨偏移上限30毫秒（AA/AC）、16毫秒（AA/AD2）。

[结果](../benchmark/results/r13-restart-latency.json) · [延迟CSV](../benchmark/results/r13-restart-latency-per-turn.csv)。127个导出SHA通过。解盲前审看完整打断和15秒收尾连续帧；服务器网页注入录音不等同于真人麦克风、物理扬声器或独立人工原速声画验收。

下一步将当前手势交接成有界收手动作，保留场景、归属、已播前缀和双卡KV检查。AE已通过CPU检查，作业792955正常排队，预排AA/AE录像和STOP，本次新增最多14.40元。

AE实现：[AA之后的增量补丁](../benchmark/candidates/r13-owned-action.patch)、[worker测试](../benchmark/candidates/test_r13_owned_action_worker.py)、[网关生命周期测试](../benchmark/candidates/test_r13_owned_action_gateway.py)、[CPU证据](../benchmark/results/r13-owned-action-cpu.json)、[实验方案](../benchmark/r13-owned-action.json)。HPC3实际CPU环境通过208项worker和38项网关测试；11项GPU专用测试待实测。补丁按LF换行重新应用后，4个修改文件逐字节相同。worker测试使用现有 `/opt/liveact/tests` 夹具，并将 `test_r13_gesture_history.py` 按 `test_gesture_history.py` 文件名放入测试目录；网关测试使用engine的Conda环境。


## 当前手势接续结果

作业 **792955** 完成12通：6正式、4早晚插话、2预热。GPU已释放；本次 **6.39元**，累计 **280.99元**。**AE仍未通过连续性验收。**

| 正式中位数（秒） | AA | AE |
|---|---:|---:|
| 普通回答首声／首帧 | 2.66／2.82 | 2.74／2.81 |
| 开始插话→旧声停止 | 0.53 | 0.59 |
| 插话说完→恢复首声／首帧 | 3.72／3.88 | 3.64／3.78 |

每版普通回答6次，打断和恢复各3次。组序固定、生成回答不同，不能据此宣称整体延迟稳定下降。

AE在提前插话时确实接管了当前手势，并完成收手，但正式画面仍停 **0.87～0.95秒**，AA为 **0.62～0.78秒**。AE提前插话停0.97秒后源时间前跳0.45秒。第一轮AA前跳2.20秒，AE前跳0.60秒；其中包含正常的50毫秒帧间隔。20段结束后15秒路径均没有0.50秒以上源时间前跳，但AE一段正常待机仍停0.87秒。

**左AA／右AE：**[第一轮打断](../assets/demos/r13-owned-AA-AE-formal.mp4) · [提前打断](../assets/demos/r13-owned-AA-AE-early.mp4) · [较晚打断](../assets/demos/r13-owned-AA-AE-late.mp4)。音轨1为AA，音轨2为AE，均含提问和回答；原速保留完整等待。完整版改用PCM精确拼接，实测音轨拼接偏移0毫秒。

[结果](../benchmark/results/r13-owned-action.json) · [逐轮延迟](../benchmark/results/r13-owned-action-per-turn.csv)。88个导出文件SHA通过。匿名连续抽帧已审看，尚无独立人工原速声画验收；计时来自服务器网页注入录音和解码声音。

下一步核查更短的原生运行分块，让可接续位置更靠近当前姿态，同时测持续生成速度；保留手势和所有GPU、归属检查。

AE之后的CPU候选：**AF**持续补充原生8帧分块，**AG**交替补充4／8帧分块。已预取的块和已有待执行指令不改，原1,2,4基础计划及完整预热保留。两版各通过263项worker、38项网关CPU测试；11项GPU检查待实测。[方案](../benchmark/r13-cadence.json) · [AF补丁](../benchmark/candidates/r13-cadence-AF.patch) · [AG补丁](../benchmark/candidates/r13-cadence-AG.patch) · [测试](../benchmark/candidates/test_r13_cadence.py)。小分块可能降低吞吐，两版均未推广。


**CPU语义检查：AF／AG不提交GPU。** 原程序按块数计算手势时长，缩小分块会把同一个2＋1阶段手势从48帧缩短为24帧（AF）或16帧（AG），会干扰公平比较。[反例](../benchmark/results/r13-cadence-semantic-counterexample.json)。

独立草稿 **AH** 改用视频帧数计算动作时长，**AI** 在AH上使用8帧分块。动作不会提前结束，预取内容和分块长度一起核对，计时也随回退快照恢复。每版追加模块通过20项本地CPU测试，含200组变化时间线，另检查了worker预览函数。分块边界仍可能让动作延长不到一块，后续必须记录实际时长。目前都是CPU草稿，没有GPU效果或连续性改善结论。

[AE之后的AH补丁](../benchmark/candidates/r13-frame-budget-AH.patch) · [AH之后的AI补丁](../benchmark/candidates/r13-frame-budget-AI.patch) · [CPU测试](../benchmark/candidates/test_r13_frame_budget.py) · [草稿证据](../benchmark/results/r13-frame-budget-draft-cpu.json)。四份补丁按LF换行应用后均逐字节复现目标文件。上述草稿检查阶段未新增GPU作业或费用预留。

HPC3实际CPU环境已通过：AE208、AH228、AI283项worker测试，各38项网关测试，11项GPU专用测试跳过；4通CPU WebRTC录制均20FPS。[AE／AH／AI方案](../benchmark/r13-frame-budget.json) · [CPU证据](../benchmark/results/r13-frame-budget-cpu.json)。AE→AH检查计时改动，AH→AI再检查分块改动，GPU效果仍待验证。

作业 **793604** 已正常排队，AE／AH／AI每版1预热、3正式、提前／较晚打断各1次，最后自动停止。新增最多14.40元，计入所有预留后累计最高334.99元，上限500元。尚无模型效果结论。

## 动作时长与视频分块

作业 **793604** 完成18通录制：每版3正式、2次早晚打断、1预热。127份文件SHA通过，GPU已释放；4566秒实际费用 **9.132元**，累计 **290.12元**。

**连续性仍未通过。** AH按帧数保持手势时长，AI再缩小为8帧分块，两条实际路径都已运行；动作阶段保留目标帧数，边界最多多8帧。AI部分停顿变短，但较晚打断仍停住0.70秒，随后跳过3.80秒源画面。

| 版本 | 普通回答首声 | 恢复回答首声 | 正式打断停顿 |
|---|---:|---:|---:|
| AE · 手势接续 |3.37秒|4.08秒|0.65～0.90秒|
| AH · 按帧计时 |2.65秒|3.30秒|0.65～0.92秒|
| AI · 按帧计时＋8帧分块 |2.63秒|3.38秒|0.43～0.63秒|

普通回答每版6个样本，恢复回答3个。AI第一正式还包含区间起点后的449毫秒停顿，以及0.95秒源时间前跳。组序固定、生成回答不同，不能据此宣布总体延迟稳定改善。30段回答结束后15秒路径均无≥500毫秒源前跳，但待机仍有停顿：AE最大1.57秒、AH1.18秒、AI0.55秒。

[正式AH／AI打断](../assets/demos/r13-frame-AH-AI-formal.mp4) · [提前打断](../assets/demos/r13-frame-AH-AI-early.mp4) · [较晚打断反例](../assets/demos/r13-frame-AH-AI-late.mp4) · [结果](../benchmark/results/r13-frame-budget.json) · [逐条回答计时](../benchmark/results/r13-frame-budget-per-turn.csv)。左AH、右AI，默认听左侧，第二音轨听右侧；两边均包含输入与回答声音，原速保留完整等待。精确PCM拼接测得偏移0毫秒。已审看匿名全区间连续帧、密集反例并核对源日志；这是服务器网页注入录音与浏览器解码，尚非物理麦克风／扬声器或独立人工全程声画验收。

较晚打断暴露了历史覆盖退化：仍保留8个块时，短块覆盖的视频时长减少，先前协商好的历史在producer执行回退时已不存在。CPU用例重现了多执行一个已排入的producer阶段导致淘汰的情形。下一候选 **AJ** 按128源帧保留历史，同时保持每份日志32GiB字节上限、每卡16GiB显存历史及10GiB空闲余量，另设32条记录硬限；内存限制优先。它针对这条失效路径，剩余生成重启停顿还需继续处理。[AI／AJ方案](../benchmark/r13-history-span.json) · [增量补丁](../benchmark/candidates/r13-history-span.patch) · [CPU证据](../benchmark/results/r13-history-span-cpu.json)。

在独立AI副本中应用增量补丁，源码先统一LF；精确复现可用 `git -c core.autocrlf=false -c core.eol=lf apply benchmark/candidates/r13-history-span.patch`。原r13及所有旧候选保持不变。HPC3实际CPU检查通过283／309项worker、每版38项网关；11／13项GPU专用测试待分配后执行，4通CPU WebRTC均20FPS。GPU效果仍待验证。

作业 **794299** 已完成，见下方整通复核结果。


## 历史覆盖与整通复核

作业 **794299** 完成12通录制，GPU已释放，本次 **6.192元**，累计 **296.31元**。**AJ仍未通过。** 第一轮普通回答停住 **5.17秒**，随后源画面前跳 **2.90秒**，对应服务端发帧间隔5.14秒。这段跨过回答结束时刻，之前的15秒尾部窗口漏掉了完整事件；新的[整通检查](../benchmark/r13_full_call.py)先保留相邻帧完整路径，再按事件分段。

| 正式样本中位数 | AI | AJ |
|---|---:|---:|
| 普通首声／首帧 |2.76／2.89秒|2.78／2.91秒|
| 恢复首声／首帧 |3.74／3.88秒|5.06／5.21秒|
| 有声插话→旧声停止 |0.61秒（2次）|0.59秒（1次）|

普通回答每版6次，恢复3次。打断前已经自然停声的样本不计入取消速度。正式打断后即时停顿仍为AI0.57～0.80秒、AJ0.50～0.75秒；AJ另有一次恢复前停顿1.28秒。源时间前跳包含正常50毫秒帧间隔。

AJ实际保留了14～16条共同历史，未出现恢复记录缺失，但这次AI也没有重现此前晚插话跳过3.80秒的故障。较长历史还触发了内存回退，不能据此宣布稳定改善。

**左AI／右AJ：**[普通回答长停顿](../assets/demos/r13-history-AI-AJ-normal-end.mp4) · [首轮打断](../assets/demos/r13-history-AI-AJ-formal.mp4) · [提早打断](../assets/demos/r13-history-AI-AJ-early.mp4) · [较晚打断](../assets/demos/r13-history-AI-AJ-late.mp4)。第一音轨AI，第二音轨AJ，两边均有输入和回答声音，保留原速及完整等待；PCM拼接实测偏移0毫秒。[结果](../benchmark/results/r13-history-span.json) · [逐次延迟](../benchmark/results/r13-history-span-per-turn.csv)。

88个导出文件SHA均通过。已审看匿名全区间和尾部抽帧、密集反例，并核对整通源帧路径；尚无独立人工完整声画验收。计时来自服务器网页注入录音及解码输出，固定组序和不同生成回答限制了总体延迟比较。

**实验794537：AJ对照AK（已停止，结果见下文）。** 日志显示精确回退后，首段生成还要等待约100～150毫秒补充静音。AK在现有音频锁内一次补足首段所需数据，任何GPU写入前先验证边界。两版同时加入相同的生成阶段计时，区分历史复制、等待解码器和模型执行，定位4.25秒综合耗时的来源。这是针对性候选和诊断，尚未证明修好。

[AJ→AK补丁](../benchmark/candidates/r13-restart-prime.patch) · [两版共同计时补丁](../benchmark/candidates/r13-producer-profile.patch) · [CPU证据](../benchmark/results/r13-restart-prime-cpu.json) · [测试协议](../benchmark/r13-restart-prime.json)。在独立目录给两版应用计时补丁，仅候选应用AK补丁；文件保持LF，使用 `git -c core.autocrlf=false -c core.eol=lf apply`。实际HPC3通过AJ311／AK351项worker测试、各38项网关测试；每版13项GPU专用测试待实测。四通CPU WebRTC均显示20FPS。修正后的794537原定每版1次预热、3正式、早晚插话各1通后STOP；后来因下文的AJ恢复超时而停止。所有旧版保留。

## 启动入口修正

作业 **794468** 在 **8秒** 后退出，模型尚未启动：Slurm 入口仍指向上一包目录，原有归属检查拒绝了不匹配的作业绑定。GPU已释放，本次 **0.016元**，累计 **296.328675元**。这次没有新的模型录像或延迟结果。

独立 r4 包修正了入口，AJ／AK 模型代码逐字节不变。新增8项启动回归通过；在 HPC3 实际执行同一 Slurm 脚本，已进入新控制器，并在原有的“尚未分配作业”保护处退出，没有启动模型。新包完整重验通过：AJ311／AK351项worker、各38项网关、每版13项GPU专用测试跳过，四通CPU WebRTC均20FPS。作业 **794537** 使用原定对照方案，未完成的结果见下文。

[失败证据](../benchmark/results/r13-restart-prime-launcher-failure.json) · [入口检查](../benchmark/r13_launch_contract.py) · [回归测试](../tests/test_r13_launch_contract.py) · [r4 CPU证据](../benchmark/results/r13-restart-prime-r4-cpu.json)

## 恢复超时与主机缓存复用

**794537** 保存了六通 AJ 录像：首轮正式通话在打断后未能回答，其余两轮正式、早晚插话和预热完成。AK 启动期间停止，尚无对照结果。GPU 已释放，2193秒费用 **4.386元**，累计 **300.71元**。

第3代生成中，从源帧1465开始的第179阶段，保存回退历史用了 **3538毫秒**，模型及已有同步275.7毫秒，解码器等待接近零。随后网关等待待机库存超时，断开会话；生成服务仍在后台继续。分配内存是否占主要时间还需细分实测，不能把整个保存时间直接归为分配。

[完整失败录像](../assets/demos/r13-AJ-timeout-full.mp4) 保留原速、双方声音和全部等待。最后一次画面回调到末尾网页记录间 **60.60秒** 没有新回调。只检查相邻帧会漏掉这种一直不恢复的定格；整通检测现已补上末尾区间，并保留一次0.2毫秒显示时间预测倒退的记录。11项CPU回归通过，六通双方声音文件校验通过，57个导出文件哈希通过。此次审查为连续抽帧，尚非独立人工完整原速声画验收。

新候选 **AL** 复用已完成复制的主机缓存，缓存池最多8GiB，历史与池合计仍受原32GiB上限约束，历史优先。每GPU16GiB历史、10GiB空闲保留、128源帧历史、精确KV与缩放值及归属检查不变，也不延长网关超时或缩短动作。HPC3实际环境通过AJ311／AL323项worker测试、各38项网关测试；13／15项GPU专用检查待执行。AL新增12项CPU和2项GPU测试；启动8项、控制器9项、端口8项、20次Chromium导航与四通20FPS CPU WebRTC录制通过。

[证据](../benchmark/results/r13-restart-prime-timeout.json) · [逐次回答](../benchmark/results/r13-restart-prime-timeout-per-turn.csv) · [整通画面路径](../benchmark/results/r13-restart-prime-timeout-full-call.json) · [在AJ上应用AL补丁](../benchmark/candidates/r13-host-pool.patch)。

作业 **794705** 已于 **11月3日北京时间10:23** 在HPC3启动，AJ／AL各1次预热、3轮正式和早晚插话各1通，最后自动STOP。最多120分钟／14.40元，累计计入全部预留最高 **354.71元**，GPU效果仍待实测。[方案](../benchmark/r13-host-pool.json) · [CPU证据](../benchmark/results/r13-host-pool-cpu.json) · [缓存复用测试](../benchmark/candidates/test_r13_host_pool.py)。在冻结AJ的独立副本上以LF换行应用AL补丁，将测试按 `test_host_pool.py` 放入原有worker测试目录。

794705已于11月3日北京时间11:37完成并释放全部GPU，实际4435秒／8.87元，累计309.58元。本地监控中断后，11月4日已恢复导出与分析，目前尚无连续性结论。

## 主机缓存复用实测

**794705已录完12通，AJ和AL仍未通过连续性验收。** AL实际复用了146次主机缓存，但遇到更大的快照时，仍花4.04秒分配锁页内存。第二轮最后一次普通回答停住3.75秒，随后源画面前跳0.75秒；末尾另有1.60秒没有新画面回调。AJ第二轮末尾也有4.89秒停顿。同期RTP收帧也停止增长；录像在恢复前结束，因此不能给出恢复耗时。

| 正式用例中位数 | AJ | AL |
|---|---:|---:|
| 普通回答首声／首帧 |2.61／2.75秒|2.69／2.82秒|
| 打断后回答首声／首帧 |3.96／4.14秒|3.90／4.09秒|
| 插话开始有声→旧声停止 |0.59秒（3条）|0.56秒（2条）|

普通回答每版6条，恢复回答3条。正式打断仍停0.65～0.75秒（AJ）、0.47～0.77秒（AL）。组序固定且生成回答不同，不能据此断言总体更快。提前插话的收手动作确实运行，仍为32+8帧。两组GPU精确恢复检查通过（AJ273项、AL287项），但画面仍不流畅。

**左AJ／右AL：**[15段事件并排](../assets/demos/r13-pool-AJ-AL-full.mp4) · [正式打断](../assets/demos/r13-pool-AJ-AL-formal.mp4) · [提前打断](../assets/demos/r13-pool-AJ-AL-early.mp4) · [较晚打断](../assets/demos/r13-pool-AJ-AL-late.mp4)。[AJ第二轮完整录像](../assets/demos/r13-pool-AJ-pair2-full.mp4) · [AL第二轮完整反例](../assets/demos/r13-pool-AL-pair2-full.mp4)。原速保留双方声音和全部等待；并排第一音轨为AJ，第二音轨为AL，PCM拼接实测偏移0毫秒。[结果](../benchmark/results/r13-host-pool.json) · [逐轮延迟](../benchmark/results/r13-host-pool-per-turn.csv) · [整通检查](../benchmark/results/r13-host-pool-full-call-audit.json)。

88个导出文件SHA通过。审看了18张匿名完整区间／尾部连续帧，以及2张解盲后的密集反例图，并核对整通源帧和RTP日志；尚无独立人工完整原速声画验收。源时间前跳包含正常50毫秒步长；旧版局部窗口统计不能代替整通检查。GPU已释放，用时4435秒，本轮 **8.87元**，累计 **309.58元**。

**下一轮：AL对比AM，作业799555。** AM保留有界复用池，主机回退改用普通内存，并明确等待复制完成，针对已定位的锁页分配停顿。复制可能变慢，需要实测。模型、动作时长、历史覆盖、内存上限和归属检查不变。[方案](../benchmark/r13-pageable-history.json) · [AL之上的补丁](../benchmark/candidates/r13-pageable-history.patch) · [测试](../benchmark/candidates/pageable_history_tests) · [CPU证据](../benchmark/results/r13-pageable-history-cpu.json)。

在独立AL副本中以LF换行执行 `git -c core.autocrlf=false -c core.eol=lf apply benchmark/candidates/r13-pageable-history.patch`。实际HPC3的worker CPU检查为323／336项通过，网关各38项；15／18项GPU专用检查留待获卡，四通CPU WebRTC均为20FPS。节点已预排AL、AM及STOP，最多3张H100、120分钟、14.40元；含全部预留最高 **363.58元**，低于500元上限。AM尚无GPU结果。复制策略依据[PyTorch同步语义](https://docs.pytorch.org/docs/main/notes/cuda.html)，速度以冻结环境实测为准。

## 普通内存回退实测

**799555已录完12通，AL和AM仍未通过连续性验收。** GPU已释放，本轮6.734元，累计316.32元。双方声音和全部等待均保留。

[15段事件并排视频](../assets/demos/r13-pageable-AL-AM-full.mp4) · [听AM声音](../assets/demos/r13-pageable-AL-AM-listen-right.mp4) · [AL第二轮完整录像](../assets/demos/r13-pageable-AL-pair2-full.mp4) · [AM第三轮完整录像](../assets/demos/r13-pageable-AM-pair3-full.mp4) · [逐轮延迟](../benchmark/results/r13-pageable-history-per-turn.csv) · [详细证据](../benchmark/results/r13-pageable-history.json)

| 正式测试 | AL | AM |
| --- | ---: | ---: |
| 完成通数 | 3/3 | 3/3 |
| 普通回答首声中位数（秒） | 2.764 | 2.924 |
| 恢复回答首声中位数（秒） | 6.722 | 3.057 |
| 打断后的即时停顿（秒） | 0.667～0.933 | 0.650～1.350 |

AM确实使用了普通内存：最大分配耗时降到34毫秒，但阻塞复制最长974毫秒；AL最大分配耗时2144毫秒。AL第二轮仍停1.55秒，随后另有0.60秒源画面前跳。AM第三轮在聆听时停1.60秒，最后回答前又停1.58秒。这些是实际经过时间，不是纯GPU运算时间。AM有3帧画面标记与RTP元数据不一致，[整通检查](../benchmark/results/r13-pageable-history-full-call.json)保留为未知，没有强行接起来计算。

两版提前插话都实际完成了32+8帧收手。GPU检查分别通过287／303项；已审看18张匿名完整区间及尾部序列、4张密集反例图，尚未完成人工原速声画验收。组序固定、生成回答不同，表中延迟只能描述本次结果。源画面前跳包含正常50毫秒帧间隔。

**AL／AN首轮尝试：作业799744（启动结果见下文）。** AN的8个模型及网关源码与AL逐字节一致，仅启用PyTorch的 `pinned_use_cuda_host_register=True` 和 `pinned_num_register_threads=8`，保留锁页内存的异步复制、有界复用池、内存上限、动作时长及全部归属检查。[官方文档](https://docs.pytorch.org/docs/main/notes/cuda.html)说明该方式在注册前并行映射内存页；实际效果仍待GPU测试。

在独立AL副本的 `feature.json` 上应用[配置补丁](../benchmark/candidates/r13-host-register.patch)，两个分配配置别名必须一致，无需升级Conda。[启动核验和测试](../benchmark/candidates/host_register_tests)在真实worker中读取配置，再启动原有 `/opt/liveact/demo.py`。[测试方案](../benchmark/r13-host-register.json) · [CPU证据](../benchmark/results/r13-host-register-cpu.json)。实际PyTorch2.8.0+cu128已确认AL为false／1线程、AN为true／8线程；两版各324项worker与38项网关检查通过，各17项GPU测试待执行。四通CPU WebRTC均20FPS。已预排AL、AN和STOP，最多3张H100、120分钟／14.40元；含全部预留最高370.32元。


## 语音服务启动修复

**799744在AL／AN开始录制前失败。** FlashInfer的采样扩展已进入链接阶段，但找不到cudart和cuda库。三个已启动子进程均已回收，GPU已释放，734秒实际费用1.468元；11个导出文件及补充的3份启动日志均通过SHA核验。[失败证据](../benchmark/results/r13-host-register-startup-failure.json)。原链接命令在登录节点可以通过，计算节点的具体路径差异尚未复现，不能断言是某个挂载或符号链接导致。

独立r2仅给语音服务容器增加只读CUDA工具包路径及独立FlashInfer缓存。实际采样扩展已在CPU环境完成编译，未初始化CUDA；共享模型加载前先限时核对链接及编译产物。驱动桩库只供链接使用，不加入运行时库路径。AL／AN全部revision文件与失败作业逐字节一致。[补丁及用法](../benchmark/candidates/tts_link_tests) · [语音启动CPU证据](../benchmark/results/r13-tts-link-cpu.json) · [r2完整资格检查](../benchmark/results/r13-host-register-r2-cpu.json) · [补丁复现](../benchmark/results/r13-tts-link-patch-proof.json)。

新增4项语音启动检查、两版各324项worker及38项网关检查、真实分配器wrapper、四通20FPS CPU WebRTC均通过；每版17项GPU专用检查仍待执行。**800074已开始运行**，[计算节点的模型加载前链接检查已通过](../benchmark/results/r13-tts-link-runtime.json)，共享服务正在加载，尚无AL／AN结果。预排AL正式组、AN正式组和STOP，每组1次预热、3次正式及早晚插话各1次。节点自行录制双方声音和全部等待，最多120分钟退出。这次修复的是启动依赖，尚无新的连续性结果。

首次提交遇到HPC3账户查询超时；确认本线空队列后复用同一预算预留补交成功，没有新建重复预留或并行作业。累计已结算 **317.79元**，含全部预留最高 **371.79元**，低于500元上限。此前AL／AM的反例和可播放录像仍是最新完整对照。


<a id="并行锁页实测"></a>
## 并行锁页实测 · 800074

**AL／AN共12通完成，两版仍未通过。** 6正式、4早晚追加、2预热保留双方声音和全部等待。TTS已在计算节点正常启动。六个子进程回收、GPU释放，3129秒实际6.258元，累计324.044675元；95个导出文件SHA通过。

实际worker确认AL为native false/1线程，AN为host-register true/8线程，两版各290项GPU检查通过。正式插话后停顿AL0.600～0.817秒、AN0.550～0.767秒；AN第一正式源时间前跳0.60秒。普通首声中位数AL／AN为2.697／2.562秒，恢复首声3.662／3.721秒。固定组序和不同回答不能证明稳定总体改善。

整通检查发现AL第一正式最后普通回答在68.8545～71.9044秒停3.050秒，源2040→2041，服务端发帧间隔3.059秒；随后另停1.017秒并源前跳1.40秒。run `v-20261105-015233-179ccb21`、generation5、stage250 first2041/16帧对应liveact.log2342/2343：两owner新锁页分配3.489／3.483秒，复制入队52.6／51.3ms。AN第一正式首答停0.883秒；run `v-20261105-021031-878f6f54`、generation2、stage86 first697/16帧对应1345/1346行：分配1.140／0.983秒，复制入队50.0／123.5ms。每个owner当时有4.944GB闲置池，但形状不匹配新3.178GB快照。这些是实际墙钟时间，不是纯GPU或DMA时间；后续其他停顿仍须分别归因。

两版各17次ACK之前都有两条完成恢复记录。AL提前插话实际接管手势并完成32+8帧收手，但仍源前跳0.85秒且再次抬手；AN本轮没有触发该分支，不能称两版都验证了接管。整通没有未知帧或终止前无回调反例，不代表历史尾部故障已消失。源前跳包含正常50ms步长。先审看18张匿名完整区间／尾部，再审看4张密集反例；尚非独立人工完整原速声画或物理麦克风扬声器验收。

[原速15段并排](../assets/demos/r13-host-register-AL-AN-full.mp4) · [听右侧AN](../assets/demos/r13-host-register-AL-AN-right-audio.mp4) · [AL第一正式整片](../assets/demos/r13-host-register-AL-pair1-full.mp4) · [AN第一正式整片](../assets/demos/r13-host-register-AN-pair1-full.mp4)。精确PCM拼接偏移0ms；完整双声混音在48kHz核对相关性≥0.99997，编码延迟21.333ms，全片解码通过。[结果](../benchmark/results/r13-host-register-result.json) · [整通路径](../benchmark/results/r13-host-register-full-call.json) · [逐轮CSV](../benchmark/results/r13-host-register-per-turn.csv)。

**下一独立候选AO以AN为基线。** 只把主机fallback的同一dirty-range并集拆成2个latent长度的小段，让较小闲置缓冲可拼出大快照；默认直接构造仍不分段，显存快照、精度、复制围栏、已播前缀、动作时长、32GiB合计／8GiB闲置池、每GPU16GiB历史／10GiB空闲、128源帧／32条上限均保留。小段增加复制次数，必须实测完整等待及复制开销。缩小张量的CPU重现显示14→18 latent形状变化可复用两个较小快照，不代表GPU时间。[AN后补丁](../benchmark/candidates/r13-segmented-host.patch) · [测试](../benchmark/candidates/test_r13_segmented_host.py) · [LF实际应用核对](../benchmark/results/r13-segmented-host-patch-proof.json)。逐命令使用`git -c core.autocrlf=false -c core.eol=lf apply`，未改全局Git设置。独立r1的旧TTS目录前缀在CPU阶段拒绝了新命名空间，失败保留；r2绑定确切新缓存目录并拒绝其他目录，没有为此使用GPU。

AN/AO 实际 CPU 准入分别通过 324/347 项 worker、各 38 项网关，17/19 项 GPU 专用检查留待分配硬件。入口 8、控制器 13、端口 8、20 次真实 Chromium 导航、allocator 实际 dispatch、5 项 TTS 检查及两套真实 HTTP 环境通过。首轮合成浏览器预热在 50 个回调后视频/RTP 停止，声音/控制继续，原因未证实；完全不改代码和阈值的串行四通复核均为 20FPS，CPU 子进程已回收。[CPU 证据含保留的失败](../benchmark/results/r13-segmented-host-cpu.json)。

**历史提交状态（已由下文失败结果取代）：800383 曾正常排队。** AN formal、AO formal、STOP 及实际 Slurm 入口已逐项核实；每版 1 预热、3 正式、早晚各 1 通。节点录下双方声音及全部等待，7140 秒软限、7200 秒硬限自行退出。本轮最多 14.40 元，全部预留 54 元，最坏累计 378.044675 元，低于 500 元。[冻结协议与绑定](../benchmark/r13-segmented-host.json)。尚无 AO GPU 效果结果。监视器仅在终态空队列后结算导出，不续租。

## 分段快照启动失败与独立 r3 修复

**800383 在编译器和模型启动前失败。** `/opt/fyp-cuda-link/lib64/libcudart.so` 与 `lib64/stubs/libcuda.so` 至少一个不存在。登录节点两者都存在；失败计算节点日志不能指出具体缺哪个文件，也不能证明某个符号链接或挂载故障。GPU 使用33秒、0.066元，队列已空，没有启动子服务；12个导出文件及归档SHA通过。没有AN/AO录像或效果结果。[失败证据](../benchmark/results/r13-segmented-host-800383-failure.json)。

独立r3把相同SHA的运行库及链接stub复制为项目内三个普通文件，以只读方式挂入TTS容器。stub不进入运行时加载路径，原toolkit仍供编译器和头文件。AN/AO全部18个revision文件与r2逐字节一致。遮住旧库目录后已实际CPU编译成功，正常及遮蔽旧目录的production `--nv`探针均通过，CUDA未初始化；15项启动与完整性测试通过。[可复现补丁](../benchmark/candidates/r13-segmented-startup-r3.patch) · [实际CPU链接证据](../benchmark/results/r13-segmented-startup-r3-tts.json) · [测试和复现](../benchmark/candidates/segmented_startup_r3_tests)。

第一次补丁验证将已有CRLF清单规范化，逐字节比较失败，记录保留。随后按原始字节生成并在新目录实际应用，17文件完全相同，未改冻结包或全局Git设置。完整CPU准入已通过：AN324／AO347项worker、各38项网关，17／19项GPU专用测试明确跳过；入口8、控制器13、端口8项、20次真实Chromium导航、allocator实际dispatch及两套真实Conda HTTP接口通过。串行四通WebRTC均20FPS，实际CPU进程已回收。[完整r3 CPU证据](../benchmark/results/r13-segmented-startup-r3-cpu.json)。

**800493是本线唯一活动作业，北京时间11月5日04:31:38已获卡RUNNING。** ACD1-55计算节点实际模型前链接检查已通过，使用项目内普通库文件，sampling SHA与CPU准入完全相同；正在加载共享服务，暂无AN/AO比较结果。此前失败节点是ACD1-33，不能称所有节点toolkit布局相同。[计算节点证据](../benchmark/results/r13-segmented-startup-r3-runtime.json)。Slurm硬截止06:31:38，控制器软截止06:30:38。 实际Slurm入口与AN formal／AO formal／STOP逐项核实，绑定冻结包。每版仍为1预热、3正式、早晚各1通。节点自行录制双方声音及全部等待，7140秒软限、7200秒硬限退出；唯一隐藏监视器以OS锁约束，只在终态释放后结算导出。累计324.110675元、全部预留54元，最高378.110675元，低于500元。这是启动修复及尚待实测的AN/AO对照，不代表连续性通过。

另修复现有本机播放器中800074与799555两组共30个章节缺少起点的问题，按已测25FPS片段帧数补齐，保留27组对照和完整反例入口。JavaScript选择逻辑逐章节核对跳转位置均有效，没有重编视频或音轨，也不算独立声画验收。


<a id="分段快照实测"></a>
## 分段主机快照实测 · 800493

**AN／AO仍未通过连续性验收。** 六通正式录制完整，但12通捕获中仅11通输入序列完整。AO提前插话在第三次注入后超时，最后普通问题未发送；保留整通作为失败证据，不进入配对比较。两通预热与其余三通早晚追加单独记录。800493运行3172秒、结算6.344元，GPU已释放、六子进程回收；96文件及归档SHA通过，累计结算330.454675元。

正式插话的画面停顿AN为0.567～0.733秒、AO为0.650～0.883秒。AO第三正式源4222→4233前跳0.55秒，包含正常50ms步长。普通首声中位数2.634／2.617秒，恢复7.281／3.242秒；可归因停声样本3／2条。固定组序和不同生成回答只能得到描述统计，不能证明稳定总体改善。AO三次帧身份仍未知（预热两次、晚插话一次），未凭猜测接合。

AO两个设备实际使用2-latent分段，129条捕获日志、121次复用，已记录事件未发现combined／pool上限违规。两版allocator均true／8，实际GPU检查AN290／AO315项通过。AN13个、AO12个接受ACK前各有两条resident恢复完成记录；旧AN捕获日志不含显式owner_device和combined字节，不能声称完整测得每次线程身份或上限。分段数量也不是逐token端点证明，精确KV／scale GPU测试是另一项证据。

分配卡顿仍在。AO最大分配1399.962ms，复制入队118.809ms、capture1539.782ms，对应run `v-20261105-051455-4b2b3744`、stage174、first1433、8帧、cuda0、liveact.log1911；另一owner在line1909分配1266.459ms。闲置池为0，新主机字节2471884800，combined20834457600。AO第一正式后续source1448→1453停1416.6ms，不能只凭时长相近把整段归因于前面的capture。AN提前插话source5808→5809还停3249.9ms。分配墙钟不是纯GPU时间，复制入队不是DMA完成。

最严重反例是AO提前插话：**截至录制结束至少67.1697秒没有下一次显示回调**，恢复时间未知。run `v-20261105-051455-4b2b3744`、generation9、release1793827298678846168已offer、adopt，双owner恢复完成后ACK，restore94.502ms。worker实际生成40+8帧收手／聆听，保留了块边界产生的8帧延长，terminal边界5841；浏览器最后只到5816。真实`/prompt-plan` GET返回409，原网关失败关闭，后续audio被拒绝，再回答无法获得continuous session。回调、RTP解码／接收帧数及字节同时停止，采样覆盖66.9999秒，而音频遥测继续。worker有terminal，但网关没有complete。AN提前插话实际32+8帧完成，不能把AO也称为完整早插话对照。

409来自worker状态文件读取错误分支，具体错误正文未保存，最终诊断文件有效且release正确。写入方原本已使用临时文件替换，因此**尚未确定具体I/O根因**，不能称为已证实非原子写、NFS故障或worker未计算终态。两版全run的prompt-plan409日志分别1／3条。

[整通结果](../benchmark/results/r13-segmented-host-result.json) · [全部显示间隔、源前跳和未恢复尾部](../benchmark/results/r13-segmented-host-full-call.json) · [逐轮计时](../benchmark/results/r13-segmented-host-per-turn.csv) · [实际分段证据](../benchmark/results/r13-segmented-host-segments.json)。

[12段配对，听AN](../assets/demos/r13-segmented-host-AN-AO-full.mp4) · [听AO](../assets/demos/r13-segmented-host-AN-AO-right-audio.mp4) · [AN提前插话整片](../assets/demos/r13-segmented-host-AN-early-full.mp4) · [AO第一正式整片](../assets/demos/r13-segmented-host-AO-pair1-full.mp4) · [AO提前插话失败整片，含全部停流等待](../assets/demos/r13-segmented-host-AO-early-failure-full.mp4)。全部原速、双方声音和等待均保留；12段配对2840帧／25FPS，共113.6秒，精确PCM拼接漂移0ms。全片48kHz混音相关性≥0.999998，AN早插话实测源至导出偏移18ms、AO两片21.333ms，静音尾部同样保留，全片解码通过。既有播放器保留28组对照、393章节。已审看18张匿名区间／尾部图及4张具名密集反例；不是独立人工完整原速声画验收，也不是物理麦克风／扬声器实测。

### 独立AP候选：拥有者发布精确动作状态

AP以AO为逐字节不变基线，仅改`worker-api-V.py`及`worker-demo-V.py`。生成拥有线程在原诊断文件写入成功后，把有界不可变JSON发布到既有RunRecord；读取接口直接读取该run精确内存状态，不推断terminal、不拿无关旧文件兜底。日志保留run、command、owner线程、sequence和stage／源边界。网关逐字节不变，仍要求正确release、显式terminal及已播end边界，归属未知、failed／cancelled和超时仍失败。GPU状态、KV／scale、已播前缀、动作、队列、全部内存上限及80ms旧音尾未改。写入失败仍可能存在；AP针对读取依赖，不等于修好全部状态／存活问题或分配停顿。

[两文件补丁](../benchmark/candidates/r13-prompt-state.patch) · [独立LF应用及源码证明](../benchmark/results/r13-prompt-state-patch-proof.json) · [测试及审查工具](../benchmark/candidates/prompt_state_tests)。实际应用后九文件与冻结AP一致；移除两处发布调用后demo AST等于AO。CPU注入无效、不可读取及删除文件，验证的是已观察错误类别，不是精确复现800493当时的文件系统原因。真实两Conda HTTP使用原网关观察者：AO遇409失败关闭；AP同时等terminal与已播5841后才释放归属。

r1 CPU提取的发布器夹具遗漏了生产对象已有的lock／identity；r2又把新观察器测试误用于没有此接口的旧A路径。失败记录均保留，未占GPU。独立r3显式要求AO／AP运行观察器并核对预期内存传输，旧A／V／W的原HTTP检查仍完整执行，各草稿AO／AP源码逐字节一致。最终CPU资格与新作业绑定见[AP协议](../benchmark/r13-prompt-state.json)；CPU通过不代表画面通过。

最终独立r3 CPU通过AO349／AP366 worker、网关各38项。AO跳过19项GPU专用及17项AP专用，AP跳过19项GPU专用。入口8、控制器13、端口8、20次实际Chromium导航、15项TTS链接／完整性检查、实际allocator dispatch、旧A／V／W路径及四通20FPS CPU WebRTC均通过，真实CPU子进程已回收。**提交当时800690是本线唯一作业，PENDING Priority；现已完成，结果见下节**，远端真实Slurm入口及AO formal／AP formal／STOP已核实。每版1预热、3正式、早晚各1；普通3H100，7140秒软限／7200秒硬限，最高14.40元。已结算330.454675元，加全部54元预留，最坏384.454675元。唯一隐藏monitor有OS锁，只在终态空队列后结算导出，不续租、不按预计开始时间唤醒。该提交时点尚无AP GPU结果；下节记录现已完成的实际结果。

## 拥有者内存状态实测

**800690已完成并释放全部GPU**，3279秒结算6.558元，96文件及archive `bdec5a8eb0f2a6f421e9c14687bb147c1c36b24050d179cc8630a3289b686ec2` SHA通过，六个子进程回收。**仍未通过连续性验收。**12通保留服务器注入提问和模型解码声音，但只有11通输入完整：AO第一正式未发送最后一个普通问题。缺尾通保留为失败证据，两版第一轮均不进入完整配对统计；正式配对仅第2、3轮，预热与早晚追加分开。

[AO／AP原速配对](../assets/demos/r13-prompt-state-AO-AP-full.mp4) · [听AP声音](../assets/demos/r13-prompt-state-AO-AP-right-audio.mp4) · [AO第一正式失败全片](../assets/demos/r13-prompt-state-AO-pair1-failure-full.mp4) · [AP第一正式全片](../assets/demos/r13-prompt-state-AP-pair1-full.mp4) · [AO晚插话全片](../assets/demos/r13-prompt-state-AO-late-full.mp4) · [结果](../benchmark/results/r13-prompt-state-result.json) · [整通检查](../benchmark/results/r13-prompt-state-full-call.json)

AP实际176次状态发布与同run、owner、sequence的ActionPlan匹配，含30条terminal，未见prompt-plan409；AO有两条409。**AP本轮未触发owned-release分支**，不能声称内存观察与当前手势接管的组合已通过GPU验证。AO早插话实际32+8帧接管完成，terminal7337且网关complete。AO12／AP13次接受ACK前都有两条owner恢复完成；实际GPU测试317／334项通过，AO跳过17项AP专用。两版真实allocator均true／8，2-latent分段及已记录combined上限通过。分配最大1376.59／1589.86ms主要位于早期，不能按时长相近解释其他完整停顿；入队不是DMA完成。

仅完整匹配的正式第2、3轮：普通首声中位数AO2.6105／AP2.580秒，恢复4.031／3.271秒，取消可归因样本仅2／1。AP自己三通完整正式的恢复中位数3.401秒属于不同描述样本。固定组序、回答不同，不能证明稳定总体改善。正式画面仍停AO0.700～0.717秒、AP0.550～0.767秒。AO第一正式源1446→1457前跳0.55秒，早／晚追加各2帧身份未知；AP本轮无未知帧或≥500ms已知源前跳，不代表历史故障消失。源前跳包含正常50ms帧步长。

AO第一正式末尾**至少60201.8ms无新显示回调**，最后source1605；RTP接收、解码及字节采样平段59000ms，音频遥测继续。实际失败是`idle reserve unavailable for continuous handoff`，不能直接把另一时刻的409当作超时根因；未测得恢复。AO晚插话另有8816→8817停2000ms、8824→8826停1916.7ms。首窗口8817未就绪2071.57ms，而stage1082 producer总计196.50ms。后续stage1084 first8833综合2556.33ms，其中model／existing-sync2541.22ms；这些边界不能合并成同一根因，更不是纯kernel计时。

12段有效配对保留全部等待和双方音轨，2653帧／25FPS＝106.12秒，精确PCM拼接最大实测偏移0ms。三段完整反例保留失败尾部和无声区间，声音相关性≥.99999913、编码偏移21.333ms，全片解码通过。实际审看23张匿名全区间／尾部／总览与4张密集反例，仅抽帧检查，**不是独立人工完整原速声画或物理麦克风／扬声器验收**。GET响应metadata未记录，发布日志不能冒充直接响应观测。

独立下一候选**AP／AQ**只处理已记录的恢复首窗口35.49～226.89ms等待：GPU写入前纯预览保存计划，双owner成功恢复后在原PCM锁内恰好补足首8帧所需静音，再ACK。已播前缀、手势时长、窗口边界、队列、80ms旧音尾及所有内存上限不变。它把早前CPU通过但未运行到GPU的AK机制移植至AP；794537没有执行AK。它不宣称修复另一个聆听缓冲超时或分配停顿。[补丁](../benchmark/candidates/r13-ready-prime.patch) · [实际应用逐字节证明](../benchmark/results/r13-ready-prime-patch-proof.json) · [当前资格与作业](../benchmark/r13-ready-prime.json)。


## 首窗口补齐准入

新AP／AQ各通过366／406项worker CPU检查及38项网关检查，各19项GPU专用跳过；AQ新增40项。真实两Conda HTTP验证内存状态与原网关等待terminal和已播边界；入口8、控制器13、端口8、20次Chromium导航、15项TTS链接／完整性、实际allocator dispatch及旧A／V／W路由全部通过。四通串行CPU WebRTC为20.01／20.00／20.00／20.00 FPS，输入完整、音画解码通过，实际CPU子进程已回收。AP九文件逐字节等于800690的AP，AQ只改变两文件，补丁独立LF应用九文件逐字节一致。[CPU证据](../benchmark/results/r13-ready-prime-cpu.json)。

以下为提交时的历史记录；800855随后在模型启动前失败。**本线唯一新作业800855正常PENDING Priority，未分配GPU。** 真实Slurm入口及AP formal／AQ formal／STOP已逐项核实；每版1预热、3正式、早晚各1，双方声音和完整等待由获卡节点自主录制。3H100，7140秒软限／7200秒硬限，单次最高14.40元；累计已结算337.012675元，含其他39.60元及本次14.40元预留后最坏391.012675元，硬上限500元。隐藏OS锁监控只在终态空队列后结算／导出／SHA，不续租。CPU通过不是GPU效果，原手势、前缀、双owner精确恢复和全部内存限制保留。

## GPU启动准入失败与AP／AQ接续

800855于北京时间11月5日12:44:40至12:45:08在ACD1-56失败，早于TTS、模型及任何子服务启动。原runtime_base.py的GPU准入断言收到按UUID查询计算进程的非空结果，原始正文、UUID及PID未留存；不能认定外来占用、回收延迟或驱动／查询异常。后续只读节点查询因无活动分配被pam_slurm_adopt拒绝，未尝试绕过。Slurm终态及本线空队列确认GPU释放，子进程和录像均为零。28秒结算0.056元，九文件SHA及归档SHA a6172af84689dbd05bb866b986b303b2265b515804671f034d93416426c5acaf通过。此作业没有AP／AQ声画结果。[失败证据](../benchmark/results/r13-ready-prime-800855-failure.json)。

独立ready-prime r2逐字节保留AP／AQ全部十八个revision文件，只修改启动留证及调度：gpu-admission.jsonl记录设备枚举和bootstrap／renderer每次进程查询的UUID、命令、返回内容或异常。仍为完全相同的查询、15秒超时及去除空白后必须为空的拒绝条件；非空、未知文字、查询异常或证据写入失败均停止准入，不忽略PID、不重试、不杀进程。原因未分类的ACD1-56暂被排除。这是限制失败范围和补足诊断，不证明节点已修复。移除诊断后准入及控制器AST与原版一致。[可复现补丁](../benchmark/candidates/r13-ready-prime-admission.patch)和[实际应用84文件逐字节证明](../benchmark/results/r13-ready-prime-admission-patch-proof.json)。

实际HPC3 CPU通过14项准入检查，AP366／AQ406项worker、每版38项网关，以及真实两Conda HTTP拥有状态／terminal／已播边界检查；每版跳过19项GPU专用。入口8、控制器13、端口8、20次真实Chromium导航、15项TTS及实际allocator dispatch均通过。四通串行合成WebRTC均20FPS，输入完整、音画解码通过，实际CPU子进程已回收。新TTS sampling SHA为b70fe55fabc13b564caf0302870d02e164555c7e83aa3a8f86348bf58ae23258，仍须核实真实计算节点普通库和runtime回执。旧冻结包、模型及Conda未改。CPU通过既不是原未知GPU返回的精确重现，也不是连续性验收。[CPU证据](../benchmark/results/r13-ready-prime-admission-cpu.json)。

以下保留提交时的历史记录；801523现已完成，结果见后节。提交时本线唯一活动作业801523为PENDING Priority，尚未获卡。AP formal、AQ formal和STOP、实际Slurm脚本、节点排除及作业／预留／payload绑定均已核实后释放。每版1预热、3正式、早晚各1，双方声音和全部等待保留。3H100，7140秒软限／7200秒硬限，单次最多14.40元。已结算337.068675元，加全部54元预留后最坏391.068675元，硬上限500元。独立暂挂773549／765656未触碰。隐藏OS锁监控只在终态空队列后结算、导出并核验SHA，不续租。[准入及绑定回执](../benchmark/results/r13-ready-prime-admission-binding.json)。

在上述提交时，最新模型结果为800690，800855没有新增录像。全部29组对照、405章节及完整反例保留。后续必须先检查整通回调停顿、源前跳、未知帧和终止前无回调，再解释事件窗口，并在发布统计前执行scoped_summary。AQ实际补齐样本数、首窗口ready／输出、双owner恢复后ACK、动作帧数与已播terminal仍须GPU验证。AP／AQ拥有者状态发布和owned接管须按run、owner、sequence、command及源边界对应，没触发即未验证。既往停顿和存活故障均未宣布消除。

## AP／AQ首窗口补齐实测：仍未通过

801523于北京时间2026年11月5日14:20:30至15:16:22在ACD1-28运行并COMPLETED，3352秒结算6.704元。队列空、GPU释放，六子进程全部回收。99文件和归档SHA `3f9a8b40e5363308870342ebed1d35a1725872c441956533d761bdc9773d918d`通过。12通输入序列完整：6通正式、4通早晚插话、2通预热。三轮正式均纳入匹配统计，预热和追加分开。此前本机monitor中断，最后是status_retry，stderr为空且无退出回执；原因未知。本次只补缺少的结算、导出和分析，没有重跑或重复结算。当前本线没有GPU作业；累计343.772675元，其他预留39.60元后最坏383.372675元，硬上限500元。

**连续性仍未通过。** 正式插话画面停顿AP为0.517～1.933秒，AQ为0.550～0.733秒；普通首声中位数2.860／2.699秒，恢复首声3.561／3.699秒。取消可归因样本1／3，通知前自然声音暂停未计入。固定组序和不同生成回答不能证明总体改善。[完整结论](../benchmark/results/r13-ready-prime-801523-verdict.json) · [筛选后的分组统计](../benchmark/results/r13-ready-prime-801523-summary.json) · [整通审计](../benchmark/results/r13-ready-prime-801523-full-call-audit.json)。

AQ第三正式在11.8798～13.9964秒停2116.6ms，下一帧身份未知；15.2129～16.9629秒另停1750ms，源3848→3849，服务发帧间隔1743.780ms；34.4122～35.7788秒另停1366.6ms，源4176→4177。该通三帧身份仍未知，不把相差一帧的RTP候选强行拼接。AP预热停2783.1ms，AP第一正式插话停1933.2ms。本轮未见已知身份的≥500ms源前跳或≥250ms终止前无回调，不证明过去的故障已消失。源前跳包括正常50ms步长。[AQ第三正式全片](../assets/demos/r13-ready-prime-AQ-pair3-full.mp4) · [AP第一正式全片](../assets/demos/r13-ready-prime-AP-pair1-full.mp4) · [AP预热全片](../assets/demos/r13-ready-prime-AP-warmup-full.mp4)。

AQ的5次restart_prime已实际执行：24000Hz下补19200／9600／19200／19200／19200个样本，keep＋appended＝total精确相等。两版各15个接受ACK前都对应两个owner恢复完成。AQ首窗口not_ready至ready为26.811～52.010ms，AP为86.669～1405.180ms；这里包含既有特征处理，不能当成纯PCM等待或总体恢复改善。两版提前插话都实际完成32＋8帧接管，AP终态6145、AQ5865，网关均记录complete；不是靠缩短手势通过。[prime证明](../benchmark/results/r13-ready-prime-801523-restart-prime-proof.json) · [两owner与逐边界对应](../benchmark/results/r13-ready-prime-801523-runtime-correlation.json) · [接管证明](../benchmark/results/r13-ready-prime-801523-owned-action-proof.json) · [AP提前插话全片](../assets/demos/r13-ready-prime-AP-early-full.mp4) · [AQ提前插话全片](../assets/demos/r13-ready-prime-AQ-early-full.mp4)。

AP／AQ实际GPU检查334／374项通过；内存状态发布188／181条，各32条terminal，无prompt-plan409，状态按run／owner_thread／sequence／command／源边界匹配ActionPlan。GET响应metadata未保存，不能把发布日志当作直接响应观测。真实allocator均host-register true／8、host分段2，已记录的32GiB合计、8GiB闲置池、每卡16GiB历史／10GiB空闲及128帧／32条限制通过。最大分配仍1613.697／1637.983ms，主要发生在早期，不能用相近时长解释后面所有停顿。复制入队不是DMA完成，model/existing_sync也不是纯kernel时间。

新线索在网关而非只在快照分配：AQ第三正式期间记录1708ms事件循环延迟，一次采样栈位于同步VAD的ONNX推理调用，另一较短采样在日志写入。一条栈只描述采样瞬间，不能证明整个1708ms都花在VAD，亦不能解释全部停顿。源3849的首窗口未就绪4733.630ms，但对应producer阶段总计仅191.339ms，和实际发帧停顿必须分别分析。下一步先在独立候选做CPU隔离验证，保持VAD语义、顺序、reset、取消和线程归属；当时尚未创建新GPU作业，后续AQ／AR提交见下节。[原始事件栈证据](../benchmark/results/r13-ready-prime-801523-event-loop-evidence.json)。

[15段原速配对](../assets/demos/r13-ready-prime-AP-AQ-full.mp4) · [听AQ侧](../assets/demos/r13-ready-prime-AP-AQ-right.mp4)。3342帧／25FPS＝133.68秒，精确PCM拼接偏移0ms；五段全片保留双方声音和全部等待，逐片声音相关性、源至导出偏移及解码检查见[声音核验](../benchmark/results/r13-ready-prime-801523-full-video-check.json)。实际审看18张匿名全区间／尾部／总览及4张密集反例，仅抽帧检查，**尚非独立人工完整原速声画或物理麦克风／扬声器验收**。播放器累计30组420章节，处理器逻辑复核与实际浏览器播放验收分开。

实际ACD1-28准入日志包含三个bootstrap GPU UUID及每版两个匹配的renderer UUID，七次原始进程查询均为空并通过。三个普通项目TTS库与sampling SHA均和CPU资格一致，实际语音请求返回HTTP 200。此证据不能识别或修复先前ACD1-56的未知条件。[计算节点运行证明](../benchmark/results/r13-ready-prime-801523-startup-runtime-proof.json)。


## AQ／AR：VAD 顺序与线程隔离候选

801523 仍未通过连续性验收。AQ 第三正式的 1708ms 事件循环延迟附近，一次采样栈位于同步 VAD／ONNX 推理，另一较短采样位于日志写入。单次采样不能把整段停顿都归因于 VAD，生成等待和主机分配问题也仍保留。

新候选 **AR** 以冻结 AQ 为基线，只在网关启用一个专用 VAD 线程。推理和重置按序归同一线程；完整输入处理以 FIFO 串行，最多容纳当前一帧及七帧等待。取消须等真实推理结束才释放位置，重置／代际变化丢弃过期结果，关闭等待线程实际退出。默认仍走旧同步路径。VAD 模型、阈值、概率计算、1280 样本分块及输入顺序不改；原九文件中八个源文件逐字节不变，配置仅为 AR 加开关，GPU 精度、两 owner、动作时长、已播前缀和内存上限不变。[补丁](../benchmark/candidates/r13-vad-owner.patch) · [可复现 CPU 检查](../benchmark/candidates/vad_owner_tests/README.md)

独立 r5 的实际 HPC3 CPU 检查中，AQ／AR 各 406 项 worker、38 项网关通过，每版 19 项 GPU 专用跳过。新增 33 项覆盖并发、FIFO、重置、取消、关闭和失败负例；现有 Silero ONNX 对 560 帧、12 次重置及 1120 次内部状态数组核对完全一致，其中 368 帧来自六段原录音。实际两路 HTTP 检查包含并发输入，四通 CPU WebRTC 均为 20 FPS、输入完整、音画可解码，真实 VAD 线程均已退出。CPU WebRTC 使用实际 VAD 和 Session 分块的测试接口，不能等同完整 ASR／数字人或物理麦克风验收。[CPU 证据](../benchmark/results/r13-vad-owner-cpu.json)

r1 只容许一个调用时拒绝了麦克风与注入并发，已保留失败并在独立 r2 改成有界 FIFO。r3／r4 的测试辅助程序缺依赖、输出目录和旧标签错误也保留；r5 没有改动 r3／r4 的 22 个生产 revision 文件。补丁实际应用后逐字节相符，旧冻结包和 Conda 未改。[失败记录](../benchmark/results/r13-vad-owner-cpu-harness-failures.json)

**804722在ACD1-64于11月6日北京时间18:29:42至19:23:11完成，3209秒、6.418元只结算一次。** GPU已释放，本线队列空，六子进程回收；99文件及压缩包SHA通过。累计350.190675元，加其他独立预留39.60元后最坏389.790675元。之前的SSH中断、监控恢复回执完整保留。[终态审计](../benchmark/results/r13-vad-owner-804722-terminal.json)。

12通输入全部完整：三对正式、四通早晚插话和两通预热。正式插话画面停AQ0.6665～1.3333秒／AR0.7167～0.8333秒；普通首声中位数2.734／2.5595秒、恢复3.722／3.263秒，取消可归因样本1／3。固定组序和不同生成回答不证明稳定总体改善。AQ预热停1.3833秒；AR早插话停1.5333秒，晚插话停1.1166／0.6166秒且5帧身份未知，AQ预热另1帧未知。本轮未见已知≥500ms源前跳或≥250ms终止前无回调，不代表历史故障消失。[结果](../benchmark/results/r13-vad-owner-804722-verdict.json) · [整通审计](../benchmark/results/r13-vad-owner-804722-full-call-audit.json)。

AR六个会话实际处理4806帧VAD，native峰值1、输入峰值1／上限8，所有提交均完成，线程实际退出。本轮没有触发reset或取消分支，不能把CPU负例当GPU已触发。两版374项GPU检查通过，实际allocator true／8、分段2和记录的原内存上限通过。AQ10／AR13接受ACK前均有双owner恢复完成。各五次prime样本算术精确，首窗口等待AQ35.781～50.381ms／AR42.638～46.449ms，包含既有特征处理。内存发布175／197条、terminal31／34条对应run、owner、sequence、command和源边界，无prompt-plan409；GET metadata未落盘，不称直接响应观测。七次准入查询原始输出均空，TTS普通库和sampling SHA一致，79次真实语音HTTP200；仅为ACD1-64证据。

**纠正此前“已播终态”的表述：** 冻结网关adopt_owned_release实际检查live.video_frames生成游标。两版早插话worker确实生成32+8帧，terminal边界6145／5849，但gateway complete时最新浏览器反馈仅6123／5827，最后已发送帧6125／5829；首次收到到达或越过终态的反馈在1004.634／1063.892ms之后。此为反馈收取时间，不是物理显示延迟。旧代码和旧报告全部保留，不能把complete单独当作已播证明。下一独立候选优先加强这一门限。[精确边界证据](../benchmark/results/r13-vad-owner-804722-owned-completion-boundary.json)。

剩余事件循环采样涉及图像解码、WebSocket压缩／发送及fanout，不用单栈归因整段停顿。最大分配2120.441／2084.516ms主要在早期，不解释后续所有停顿；model／existing-sync包含排队，copy入队不是DMA完成。已只读核对实际共享源码及冻结绑定media-T逐SHA相同；该历史审查时点尚无新候选实现、CPU资格或GPU作业。

原速对照15段，共3268帧／25FPS=130.72秒，精确PCM拼接偏移0ms；六通完整反例保留双方声音及全部等待，全部解码通过。有声片段源至导出偏移18／21／21.333ms；AQ预热一段近静音区间偏移估计有歧义，证据明确保留。实际审看18张匿名和6张密集抽帧图，不是独立人工完整原速声画或物理麦克风／扬声器验收。既有播放器保留全部旧数据，现31组435章节，仅逻辑检查。[AQ对照声音](../assets/demos/r13-vad-owner-AQ-AR-full.mp4) · [AR对照声音](../assets/demos/r13-vad-owner-AQ-AR-right.mp4) · [AR早插话全片](../assets/demos/r13-vad-owner-AR-stress-early-full.mp4) · [AR晚插话全片](../assets/demos/r13-vad-owner-AR-stress-late-full.mp4) · [AR第三正式全片](../assets/demos/r13-vad-owner-AR-pair-3-full.mp4) · [AQ第一正式全片](../assets/demos/r13-vad-owner-AQ-pair-1-full.mp4) · [AQ早插话全片](../assets/demos/r13-vad-owner-AQ-stress-early-full.mp4) · [AQ预热全片](../assets/demos/r13-vad-owner-AQ-warmup-full.mp4)。

提交历史：11月6日SSH恢复，最终独立审计确认CPU子进程已回收、实验进程为空、冻结源码不变且预算守卫通过。首次sbatch遇到账户查询超时；核对远端绑定、队列、最近账单与Slurm日志均无新作业后，只做一次有界补交，复用同一份14.40元预留，没有重复CPU检查或预留。AQ formal、AR formal和STOP均与实际Slurm入口逐项相符，已经释放到普通队列，不再暂挂或依赖预计开始时间。[审计、失败及恢复绑定回执](../benchmark/results/r13-vad-owner-804722-binding.json)

每版获卡后自主执行1预热、3正式、早晚各1，录下双方声音及全部等待；普通3H100、7140秒软限和7200秒硬限。隐藏OS锁监控器只在终态且队列空后结算、导出与核对SHA，不续租。累计343.772675元，全部预留54元，最坏397.772675元，低于500元硬上限；两项无关暂挂作业未触碰。CPU通过不代表原1708ms故障已重现或修复，AR尚无GPU效果结论。[当前接续状态](../benchmark/r13-vad-owner.json)


**历史提交快照，以下805268终态结果取代该时点状态。**

**独立 AR／AS 作业805268已进入普通队列（本次核对为Priority，尚无GPU分配）。** AS只加强接管动作的完成门限：显式terminal及生成完成之外，还必须有原生RTP映射的近期浏览器呈现反馈，到达终态半开边界的最后一帧，并核对同run、owner及代际。AR完整保留804722的11文件；AS只改网关观察器和独立开关，其余9个源码、动作时长、VAD、模型、KV／scale及全部上限不变。它不代表所有解码、日志或分配停顿已解决。[当前状态](../benchmark/r13-presented-release.json)。

HPC3 CPU资格已通过：两版worker各406项（各跳过19项GPU专用），AR网关原38项、AS69项（新增31项），真实双Conda HTTP及四通完整20FPS合成WebRTC。实际AS观察器和NativePlaybackFeedback均已触发，浏览器反馈到达终态source79或以后才完成；这不是物理显示或GPU数字人验收。最终独立进程／队列／95模型源码及预算审计通过。累计350.190675元、全部预留54元，最坏404.190675元，低于500元。AR formal、AS formal和STOP已逐项核实实际Slurm入口。尚无新GPU结果或录像。

[Exact patch](../benchmark/candidates/r13-presented-release.patch) · [CPU qualification](../benchmark/results/r13-presented-release-semantic-qualification.json) · [Byte preservation](../benchmark/results/r13-presented-release-presented-patch-proof.json)


## AR／AS已播终态门限实测805268

805268在ACD1-61于2026年11月6日北京时间21:29:32至22:23:38完成，3246秒、6.492元只结算一次，GPU释放、本线队列空、六子进程回收。99文件及archive SHA bfca2a112123e2607276cfc1f4ef2ceb6a8fcdd81c8a435e9a25e24fa8fa65fd通过。累计356.682675元，加其他预留39.60元最坏396.282675元；本线无活动作业或预留。[终态](../benchmark/results/r13-presented-release-805268-terminal.json)

连续性仍未通过。12通捕获、11通输入完整、6通正式完整；AR晚插话恢复失败，最后p02未发送，合法前缀保留为失败。三对正式及早插话可配对，晚插话双方排除统计和影片，AS晚恢复3.199秒另列描述。正式打断停AR0.6666～1.0834／AS0.7333～0.8000秒；普通首声中位数2.4475／2.6875秒（各6次）、恢复5.781／4.082秒（各3次）、可归因取消0.599／0.6285秒（各2次）。固定组序和不同回答不证明总体改善。[筛选统计](../benchmark/results/r13-presented-release-805268-summary.json)

整通反例：AR预热source560→561停3.1166秒；AR晚最后浏览器source7977后至少57.7699秒无回调，接收／解码／字节／回调采样平段57.0001秒，fatal为idle reserve unavailable for continuous handoff，网关detach而worker继续，恢复未测得。AS第一正式3帧未知、第四普通回答停1.5833秒；AS第二正式2288→2325停3.4499秒、源前进1.85秒含正常50ms步长，不用附近RTP候选强接未知帧。[整通](../benchmark/results/r13-presented-release-805268-full-call-audit.json) · [失败](../benchmark/results/r13-presented-release-805268-terminal-failure-proof.json)

AS早插话一例实际触发新门限：run v-20261106-221436-51d69d07、command1793974880162281199、generation10，实际动作32+8帧、exclusive end5849；同代际emitted5848及原生presented5848均先于native-presented-v1 complete。这只验证该次分支，不等于整体连续性。AR两次legacy complete只证明生成，终态反馈晚776.283／889.451ms到达；反馈收取时间不是物理显示时刻。[边界证据](../benchmark/results/r13-presented-release-805268-presented-terminal-proof.json)

AS自然结束handoff时audio endpoint／lip_until116.25秒，最后发送画面114.40秒，随后36帧2289～2324确实生成但未发送，被音频边界过滤。此为丢弃边界，非全部生成等待原因。worker stage279 first2289 producer196.008ms与stage281 first2305 decoder-gate4070.321ms／total4282.758ms分别解释，按原始LF日志次序定位；源／发帧generation0与worker listen_window generation3不同字段。[详细时间线](../benchmark/results/r13-presented-release-805268-AS-pair-2-jump-detail.json)

两版GPU374项通过；AR6／AS13接受ACK前均双owner恢复完成，各5次prime算术精确。VAD各六会话4727／4919帧、native及输入峰值1、线程全退出，reset／取消／并发>1未触发GPU验证。内存发布198／183、terminal34／33按run／owner／sequence／command／源边界对应，无409；GET metadata未落盘不称直接观测。allocator true／8、分段2及原上限通过，分配最大1973.128／1865.674ms多在早期，不解释全部后续停顿。copy入队非DMA完成，model／existing_sync含排队。[运行](../benchmark/results/r13-presented-release-805268-compact-runtime-proof.json)

7次原始GPU进程查询均空；3个普通项目TTS库及sampling SHA d3dc50238a07d50979296d73a0906f3c5916bae43d707459ae3dba76d72a5d21和CPU相同，61条speech HTTP200。冻结launcher路径不含链接stub，但无实际进程环境dump。启动警告保留，节点证据仅适用ACD1-61。[启动](../benchmark/results/r13-presented-release-805268-startup-runtime-proof.json)

18张匿名及6张密集图已实际抽帧审看，非独立人工全片原速声画或物理麦克风／扬声器验收。12段配对2812帧／25FPS=112.48秒，原速、全部等待、双方声音保留，PCM拼接0ms。六通全片解码通过；四区间有声抽样相关性≥0.99993389465、偏移21.333333ms。AR预热近静音RMS5.225e-6／相关性0.827694保留，偏移不可靠。播放器32组447章节、原31组数据未变，只做逻辑验证。[音频及导出](../benchmark/results/r13-presented-release-805268-full-video-check.json)

下一独立候选调查自然结束保留迟到源帧，尚无新实现、CPU资格或提交。idle reserve fatal及图像／日志／decoder／分配等待分别保留，不放宽归属、终态、精确KV／scale、动作长度或内存上限。

[AR-AS-full](../assets/demos/r13-presented-release-AR-AS-full.mp4) · [AR-AS-right](../assets/demos/r13-presented-release-AR-AS-right.mp4) · [AR-warmup-full](../assets/demos/r13-presented-release-AR-warmup-full.mp4) · [AR-stress-late-full](../assets/demos/r13-presented-release-AR-stress-late-full.mp4) · [AS-pair-1-full](../assets/demos/r13-presented-release-AS-pair-1-full.mp4) · [AS-pair-2-full](../assets/demos/r13-presented-release-AS-pair-2-full.mp4) · [AR-stress-early-full](../assets/demos/r13-presented-release-AR-stress-early-full.mp4) · [AS-stress-early-full](../assets/demos/r13-presented-release-AS-stress-early-full.mp4)


**历史提交快照，以下805924终态结果取代该时点状态。**

**独立 AS／AT 作业 805924 当前为 PENDING（Priority）。** AT针对805268自然结束时迟到源帧被过滤的精确反例：2289～2324均已生成却未发送。新路径在既有容量内（实际环境60帧）逐帧发送，固定10秒失败关闭，不增加JPEG缓存。音频、worker／VAD／模型、动作时长、原生已呈现接管门限及全部内存和归属检查保持。AS基线11文件与805268逐字节一致，AT只改media-T.py及开关。保留迟到画面可能延长声音结束后的嘴部动作，必须在GPU录像中测量；它不解决所有生成等待或独立的idle-reserve fatal。[当前状态](../benchmark/r13-natural-tail.json)。

新HPC3 CPU资格通过：两版worker各406项（各跳过19项GPU专用），AS网关70项通过／34项AT专用跳过，AT104项通过；35项自然尾帧测试及原31项已呈现门限保留。真实双Conda HTTP、33项VAD并发／reset／close、560帧真实Silero及12次reset／1120次数组精确比对、四通完整合成WebRTC均通过。实际AT媒体recv在注入180ms延迟后逐帧发送120～125，原生浏览器反馈到达125或以后；这证明合成媒体下的机制，不是原GPU故障精确重现、完整数字人／ASR或物理显示验收。独立进程／队列／95模型源码与预算审计通过。累计356.682675元，全部预留54元后最坏410.682675元，低于500元。尚无新GPU结果或媒体。

r1本地显式接管失败和r2容量负例失败均保留。r3仅按实际既有容量构造负例，22个生产revision文件与r2逐字节一致，没有增加生产容量。

[Exact patch](../benchmark/candidates/r13-natural-tail.patch) · [CPU qualification](../benchmark/results/r13-natural-tail-semantic-qualification.json) · [Exact byte proof](../benchmark/results/r13-natural-tail-natural-tail-patch-proof.json)


## ASAT自然尾帧实测805924

805924于2026年11月7日北京时间01:20:34～02:11:50在ACD1-64完成，3076秒、6.152元只结算一次；GPU释放、队列空、六子进程回收。99文件及archive SHA2362b09c8566ed049c0d06a4c05f9dffa25e300b704ed3c36527b55dd1e60d07通过。累计362.834675元加其他预留39.60元，最坏402.434675元，本线无活动分配。[终态](../benchmark/results/r13-natural-tail-805924-terminal.json)

12通输入及顺序全部完整：6正式、4早晚、2预热。三对正式插话停AS0.7001～0.7833／AT0.6500～0.7999秒；普通首声中位数2.598／2.579秒（各6）、恢复3.462／4.001秒（各3），可归因取消0.549秒（3）／0.508秒（1）。通知前自然停声不算取消速度。固定组序、不同回答及动作不证明总体改善，早晚及预热另列。[筛选统计](../benchmark/results/r13-natural-tail-805924-summary.json)

整通仍有反例：AT预热400→401停2666.6ms、服务2665.560ms；AT第三正式4381→4393停733.3ms，源前进600ms含正常50ms，11个中间源索引；AS第一正式1501→1505停783.3ms。AT第一正式545→546浏览器停433.3ms、服务49.954ms，随后546→550跨266.7ms。AT早插话第四普通开口6632→6633停500ms。AT第一正式58.5017～59.1350秒停顿发生在第四输入63.4712秒之前，不能误标。本轮无未知身份或终止前无回调，不证明历史故障消失。[整通](../benchmark/results/r13-natural-tail-805924-full-call-audit.json) · [第四输入范围](../benchmark/results/r13-natural-tail-805924-fourth-answer-scope.json)

AT自然尾部两次实际触发：3916单帧及5450～5452三帧，逐帧发送与浏览器精确映射齐全，drain耗时61.834／180.596ms。第一例精确原生终帧3916存在；第二例5452未记录，首先到达的是稍后5453，不能插值补齐。drained只证明发送。0.1秒密集抽帧中这些范围未见明显延长张嘴，不能当成逐帧嘴部分析、全片原速声画或物理显示验收。AS关闭该分支。[顺序](../benchmark/results/r13-natural-tail-805924-natural-tail-proof.json) · [时序范围](../benchmark/results/r13-natural-tail-805924-natural-tail-timing-detail.json)

第三正式前跳属于独立插话边界：已承诺4382要求最低4383，两个owner共同历史点从4377到4393，因此offer选择4393；回到4377会违反已播前缀。发帧代际9→10与worker listen_window不同字段，重复stage532按原始LF次序解释。预热playback_open后约1931ms才收首PCM、约3086ms才释放PCM，包含嘴部就绪与原lead；实际源码已有延迟开口路径，但普通模式可绕过，原日志未直接记录分支选择状态。不能把全部等待归为纯kernel。[前跳](../benchmark/results/r13-natural-tail-805924-AT-pair-3-jump-detail.json) · [预热](../benchmark/results/r13-natural-tail-805924-AT-warmup-opening-detail.json)

AT早插话一例32+8帧严格complete：command1793988572821130060、generation11、exclusive end6017／last6016；原生6017及同代际emitted6017先到，未称精确6016反馈存在。AS本轮未触发该门限。两版GPU各374通过，AS12／AT16接受ACK均在双owner恢复后，各5次prime精确。VAD各六会话5004／4965帧，native／输入峰值1、线程退出；reset／取消／并发>1未触发GPU。内存发布189／194、terminal33／34逐项对应，无409；GET metadata未落盘。register true／8、2-latent分段与原内存上限通过；最大分配1241.863／1575.414ms多在早期，copy入队非DMA完成，model／existing_sync含排队。[运行](../benchmark/results/r13-natural-tail-805924-compact-runtime-proof.json)

7次bootstrap／renderer原始进程查询均空；三个普通项目TTS库及sampling SHA5961ab7388d381b5e82725e13d2c6a2b3824b1fe59d9dd33e8e11f3f2921eb4e与CPU一致，86条speech HTTP200。没有实际环境dump；启动OOM／JIT／listening边界警告保留。节点ACD1-64证据不泛化到全部节点；事件循环采样栈含证书导入、weakref，瞬时栈不代表整段延迟原因。[启动](../benchmark/results/r13-natural-tail-805924-startup-runtime-proof.json)

实际审看23匿名图及6密集图，仅抽帧，不是独立人工全片原速声画或物理实测。15段配对3375帧／25FPS=135秒、精确PCM拼接0ms，双方声音和全部等待保留。六通全片解码通过，四时间区间有声抽样相关性≥0.99981428879、源至导出偏移21.333ms。播放器33组462章节逻辑通过、旧32组数据不变，未做实际浏览器播放验收。[完整导出](../benchmark/results/r13-natural-tail-805924-full-video-check.json)

下一步独立候选调查普通开口等待首PCM，保留reserve、归属、终态、动作长度、精确KV／scale与全部内存上限；历史阶段前跳和其他等待单独保留。本次发布时尚无下一候选实现、CPU资格或GPU提交。

[AS-AT-full.mp4](../assets/demos/r13-natural-tail-AS-AT-full.mp4) · [AS-AT-right.mp4](../assets/demos/r13-natural-tail-AS-AT-right.mp4) · [AS-pair-1-full.mp4](../assets/demos/r13-natural-tail-AS-pair-1-full.mp4) · [AS-stress-early-full.mp4](../assets/demos/r13-natural-tail-AS-stress-early-full.mp4) · [AT-warmup-full.mp4](../assets/demos/r13-natural-tail-AT-warmup-full.mp4) · [AT-pair-1-full.mp4](../assets/demos/r13-natural-tail-AT-pair-1-full.mp4) · [AT-pair-3-full.mp4](../assets/demos/r13-natural-tail-AT-pair-3-full.mp4) · [AT-stress-early-full.mp4](../assets/demos/r13-natural-tail-AT-stress-early-full.mp4)

805924 比较片标题纠正：AS 是严格已呈现释放门限基线，AT 增加自然尾部逐帧发送。此前沿用的 VAD/已播门限名称错误。15 章节、3375 帧、源锚点、时长及双声轨 PCM 字节均不变，精确拼接偏移仍为 0ms。原片保留于提交 69950562 和本地 label-original-AS-AT 目录。

## ATAU普通PCM候选806698

唯一修复作业806698当前PENDING（Priority），冻结payload `41fc3796e32d05ef3a7f569f0644a571ef9bb8e5f1f1cbbc52c61fbc4eb49b47`。基线保留805924 AT原11文件，AU原10源码不变；显式加入此前shared spec_open.py，基线SHA与实际运行源相同，AU仅修改该overlay和feature开关DH_ORDINARY_PCM_DEFER=1。32原方法AST保留，默认旧路径、已提升推测、连续／headless路径保留。新增显式绑定使基线digest变化，未改旧生产字节。

AU复用原DeferredAvatarLive字节缓冲、真实PCM阈值、短回答flush及reserve等待，在PCM到来前继续原聆听。绑定run／源代际／owner／video／pacer／scene，取消、close及失归属作废，原5秒无进展／10秒硬失败不变。VAD、模型、worker、动作长度、80ms旧声尾、KV／scale及全部原内存上限不变；严格native-presented释放和自然尾部保留不变。600ms历史阶段前跳及其他等待仍独立未解决。

实际HPC3 CPU两版各406worker通过、19GPU跳过；AT105gateway通过＋27AU跳过，AU132通过。新增28普通PCM负例，旧35自然尾部／31已呈现／33VAD保留；真实Silero560帧／12reset／1120状态数组精确一致，CUDA未初始化。四通20FPS合成WebRTC实际调用AU SpecOpen／Deferred、原reserve、HTTP、原media recv；不足阈值无native开口，注入180ms等待期间实际画面前进[4, 4, 4, 4]帧，各38400PCM字节精确一次送达。旧原生反馈门限和120～125自然尾部顺序继续通过。VAD帧[131, 805, 896, 877]，线程实际退出、队列0。此为机制／协议验证，非原GPU故障精确重现、完整ASR／数字人或物理实测。

r1 headless负例、r2日志字段夹具遗漏、r3合成接口遗漏生产已有pacing开关的失败均保留；r4只补测试env及命名空间，24生产文件与r3／r2逐字节一致。独立最终CPU-end／ps／账号队列／95模型source_check／新旧冻结SHA及预算均通过。入口8、控制器13、端口8、Chromium20、GPU准入14、TTS15、allocator和旧A/V/W双Conda HTTP通过。CPU samplingSHA `ff9d4a288d7fff537d12d5189090a253f93d04c26cb59a927de9f11d0f75de04`，GPU仍须核对真实路径／SHA／启动。

已预排AT formal、AU formal、STOP各一次，普通3H100最多120分钟14.40元，7140软／7200硬限；每版1预热3正式早晚各1，双方声音和全部等待保留，自主退出、不续租。实际GPU ordinary wait/admit/begin／PCM字节／归属／原reserve及等待期间发帧必须结合整通RTP／显示检查，短尾flush和未触发分支单列，不能仅凭CPU分支称改善。


## ATAU普通PCM实测806698

806698于2026年11月7日北京时间04:20:50～05:09:19在ACD1-64完成，2909秒只结算5.818元。GPU释放、本线队列空、六子进程回收；99文件及archive SHA dcd4c824ea927ef90b3312d6f3a339a8aa369171294c698a2853f57f5af79e6a通过。累计368.652675元+其他预留39.60元=408.252675元，本线无活动分配。[终态](../benchmark/results/r13-ordinary-pcm-806698-terminal.json)

12通捕获、11通输入内容与顺序完整、5通正式完整。仅第一／第三正式两对进入配对统计，第二正式双方排除。AU第二正式只发送p02／p10，p10无回复，未发送p03及末尾p02；合法前缀仍保留失败。早晚及预热单列。正式插话停AT0.6833～0.8499／AU0.5666～0.6167秒；普通首声中位数2.488／4.3615秒（各4），恢复3.583／4.071秒（各2），取消可归因各1。通知前自然停声不算取消速度；固定组序、不同回答不能证明总体改善。[筛选统计](../benchmark/results/r13-ordinary-pcm-806698-summary.json)

整通反例：AT预热504→505停1833.2ms、服务1835.132ms；AT第一正式1664→1665停716.6ms发生在第四输入前。AT早插话5920→5937停783.3ms、源前进850ms含正常50ms和16个中间索引，发帧代际0→11；offer committed5921／preferred5922，下一安全共同历史5937，不能重播已播前缀补洞。AU第一正式1432→1434停1083.3ms。AU晚9016→9017停2516.6ms、服务2539.450ms，在第四输入69.5716～72.6940秒之后，首声80.0444秒。AU第二正式3帧、第三正式1帧身份未知，不能拿相邻RTP强接。[整通](../benchmark/results/r13-ordinary-pcm-806698-full-call-audit.json) · [第四回答](../benchmark/results/r13-ordinary-pcm-806698-fourth-answer-scope.json)

AU第二正式39869.6ms最后回调精确映射2874，直到87671.7ms无后续回调，至少47802.1ms；接收／解码／字节／回调采样平段47000.1ms。原reserve抛出idle reserve unavailable for continuous handoff，关闭会话并detach，worker继续。失败等待只发送2794～2874共81帧。后续会话复用run／源代际，辅助脚本曾把其后帧算入失败等待，现按真实run_switch更正并保留旧证明；未伪造恢复。[失败](../benchmark/results/r13-ordinary-pcm-806698-terminal-failure-proof.json)

AU实际14次等待、13次准入及原deferred begin，并有前置原reserve就绪，PCM字节数一致；一次失败。原门限19200字节，短回答force flush／低于门限GPU分支未触发。GPU未落盘精确PCM内容，字节数一致不能称逐字节内容一致。部分长等待只有少量发帧，门限生效不等于连续性通过；AT开关关闭。[PCM](../benchmark/results/r13-ordinary-pcm-806698-ordinary-pcm-proof.json)

两版早插话各一条32+8帧严格owned完成。AT release1793998262807731514／gen11／end5977所需5976，原生与同代际emitted5977先于complete；AU release1793999213830388934／gen9／end6753所需6752，原生与emitted6753先到，不冒充精确5976／6752反馈或物理显示时刻。自然尾部AT3900一帧53.428ms；AU805～806两帧129.038ms、6183～6185三帧196.210ms、7823～7825三帧196.873ms、9228一帧71.703ms，均逐帧发送并精确浏览器映射。806／9228无精确原生反馈，稍后808／9229另列；drained仅发送。五张0.1秒卡中精确尾部近闭嘴，部分后续嘴部仍有变化，不算全片声画验收。[已播](../benchmark/results/r13-ordinary-pcm-806698-presented-terminal-proof.json) · [自然尾部](../benchmark/results/r13-ordinary-pcm-806698-natural-tail-timing-detail.json)

两版GPU各374通过；14／11接受ACK均在两owner恢复后，5／4次prime样本算术精确。VAD六会话各4821／4665帧、native／输入峰值1、上限8、线程全退出；reset／取消／并发>1未触发GPU。内存发布184／189、terminal32／34、无409，GET metadata未落盘。host-register true／8、2-latent及原内存上限保留，最大分配1997.513／1747.989ms多在早期；copy入队非DMA完成，model/existing_sync含排队。[运行](../benchmark/results/r13-ordinary-pcm-806698-compact-runtime-proof.json)

7次bootstrap／renderer原始进程查询全空；三个普通项目TTS库和sampling实际SHA ff9d4a288d7fff537d12d5189090a253f93d04c26cb59a927de9f11d0f75de04与CPU一致，83条speech HTTP200。没有实际进程env dump。OOM／自动调优／Triton／listen cue警告保留；最终engine／liveact原字节NUL为0，早先运行中有界尾部异常保留且不用于推断最后活动。AU瞬时栈包含fanout、SRTP unprotect和后续新会话VAD构造，不能据此归因整段lag。[启动](../benchmark/results/r13-ordinary-pcm-806698-startup-runtime-proof.json)

27张匿名图先审后解盲，随后6张密集图及5张自然尾部图，仅抽帧，不是独立人工全片原速声画或物理实测。12段配对2669帧／25FPS=106.76秒、精确PCM拼接0ms；七通反例全片保留双方声音／全部等待，完整解码通过。四时间区间有声抽样相关性≥.9997175269、偏移21.333ms；AT预热近静音RMS约1e-6、-132.29ms估计不可靠，AU失败后两区间静音。实际查看两比较片首帧标题正确。播放器34组474章节逻辑通过、旧33组未变，不称实际浏览器播放验收。

下一步按真实会话和源边界独立调查reserve饥饿，原5秒无进展／10秒硬失败、reserve门限、双owner／精确KV-scale／动作长度／已播前缀及内存限制不放宽。本次发布尚无新候选资格或新预留。

[AT-AU-full.mp4](../assets/demos/r13-ordinary-pcm-AT-AU-full.mp4) · [AT-AU-right.mp4](../assets/demos/r13-ordinary-pcm-AT-AU-right.mp4) · [AT-warmup-full.mp4](../assets/demos/r13-ordinary-pcm-AT-warmup-full.mp4) · [AT-pair-1-full.mp4](../assets/demos/r13-ordinary-pcm-AT-pair-1-full.mp4) · [AT-stress-early-full.mp4](../assets/demos/r13-ordinary-pcm-AT-stress-early-full.mp4) · [AU-pair-1-full.mp4](../assets/demos/r13-ordinary-pcm-AU-pair-1-full.mp4) · [AU-pair-2-full.mp4](../assets/demos/r13-ordinary-pcm-AU-pair-2-full.mp4) · [AU-stress-early-full.mp4](../assets/demos/r13-ordinary-pcm-AU-stress-early-full.mp4) · [AU-stress-late-full.mp4](../assets/demos/r13-ordinary-pcm-AU-stress-late-full.mp4)

## AUAV真实库存供帧候选806963

唯一修复作业806963当前PENDING（Priority），冻结payload `8132ef19ae4594d13859281faf4c190913c5dfbfa7878ed1e2a671dfac284997`。AU原12文件逐字节保留806698 AU，另显式绑定shared idle_pacing.py，SHA`656f6c65addb926721de6fc7dd7d63637e14089be1eda3f0959c69d36d05519c`。AV只改该overlay和DH_IDLE_READY_INVENTORY=1，另外11源码不变；补丁独立应用字节一致，去除helper/feed分支后原整个AST一致。

原engine LF17466保留24帧含已发2801，未发2802～2824共23帧=1.15秒；native140.00到末PTS141.20旧算1.20秒。原ListenBudget重建显示旧target141.65、实际库存target142.05，即24kHz下9600样本。只证明该次供帧决策，不能解释整个47.8秒无回调区间或全部事件循环延迟。

AV仅普通非continuous开口等待、同live/pacer/video/owner/run、分别正确的源代际和worker代际、scene空闲、原容量内index/PTS连续时使用原idle_budget_sec。无新JPEG缓存/线程；native已播游标、原已声明窗口/原reserve门限/5秒无进展和10秒硬失败保持。失归属/协议/场景/序列不满足沿旧路径；原PCM/短尾flush、owned已播、自然尾部、VAD FIFO8/native1、动作/80ms旧音、双卡精确KV/scale及全部内存上限不变。

实际CPU每版406worker通过/19GPU跳过，AU133gateway通过+29AV跳过，AV162通过；30新库存、28普通/35自然/31已呈现/33VAD保留。真实Silero560帧/12reset/1120状态精确一致，CUDA未初始化。四通完整20FPS合成WebRTC实际IdlePacer/feed/原media库存与recv/原SpecOpen reserve，每通9600样本/19200字节静音HTTP精确一次；保留真实native快照模拟短延迟，原门等实际JPEG。180ms合成源等待期间画面前进[3, 3, 3, 3]帧；旧38400PCM/原生已播/120～125尾部通过，VAD[135, 876, 805, 896]帧、线程退出/队列0。仅机制验证，非原GPU时序复现、完整ASR/数字人/物理实测。

首次本地夹具错误保留，仅修辅助。独立CPU-end/ps/队列/95模型source_check/新旧六冻结包SHA/预算通过；入口8/控制器13/端口8/Chromium20/准入14/TTS15/allocator/旧A-V-W双Conda HTTP通过。CPU samplingSHA`f511cd91e089d892f76775ec988b9689082e274d034555e1055d2b958c6adb0e`仍须GPU核对实际库/路径/SHA/启动与七次空进程查询。AU formal/AV formal/STOP各一次，普通3H100最多120分钟14.40元、7140软/7200硬；每版1预热3正式早晚各1、双声/全部等待自主录制退出，不续租。GPU marker按会话/原LF/独立源及worker代际对应listen_window/idle_admission/ordinary/原reserve；未触发未验证，整通间隔/前跳/未知帧/终止前无回调和严格完整fixture先查，不称总体改善或全部fatal已修。


## 806963

[AU／AV806963：库存机制生效，连续性仍未通过](R13_IDLE_INVENTORY_806963.zh-CN.md)


下一项独立诊断：[814404 AV/AW 阶段耗时观察](R13_DECODE_OBSERVE.zh-CN.md)。CPU资格通过，GPU结果待取得；806963未验收结论保留。


## 814404

[814404：主机阶段可见，reserve失败和整通停顿仍存在](R13_DECODE_OBSERVE.zh-CN.md)


下一项独立观测：[816064 AW/AX 后端阶段与reserve进展](R13_BACKEND_OBSERVE.zh-CN.md)。新CPU资格通过，GPU结果待取得；814404未验收结论保留。


## 816064

[816064：后端观察完成，长停顿和精确末端缺口仍在](R13_BACKEND_OBSERVE.zh-CN.md)


下一项独立观察：[817515 AX/AY主worker分段诊断](R13_HOST_STEP_OBSERVE.zh-CN.md)。新CPU资格已通过，GPU结果待取得；816064未验收结论保留。


## 817515

[817515：新完整打断demo，停顿及host-step身份缺口保留](R13_HOST_STEP_OBSERVE.zh-CN.md)


下一项独立观察：[818315 AY/AZ colour与严格scope诊断](R13_COLOUR_OBSERVE.zh-CN.md)。新CPU资格通过，GPU结果待取得；已交付817515完整打断demo及失败结论保留。


## 818315

[818315：AZ启动失败；六通AY完整证据保留，下一优先男女声试听](R13_COLOUR_OBSERVE.zh-CN.md)


历史声音结果：[819398六段原声与S1反馈](R13_VOICE_REFERENCE_RESULTS.zh-CN.md)。已结算0.472元；用户选S1为女声方向，播音腔及开头不稳/磁音感待改善，后续使用双手放身前的女性原图。尚未登记或完成完整数字人验收。


历史声音对照：[819892已完成，原S1与R1–R6完整对照](R13_VOICE_REFINEMENT_RESULTS.zh-CN.md)。费用0.532元，R1/R2字节相同；听感改善待用户试听，未登记或替换数字人。


上次声音测试：[822300完成，24段六句完整对照](R13_VOICE_MULTISENTENCE_RESULTS.zh-CN.md)。费用0.489334元，技术核验完成；用户已反馈：两参考方向T1–T5无明显磁音、T6有电流杂音感；描述对照尚未听审，后续T6已完成，见下方最新诊断；未选定或登记。


当前声音诊断：[822878完成，16段完整T6对照](R13_VOICE_T6_DIAGNOSTIC_RESULTS.zh-CN.md)。费用0.395334元，GPU释放；技术审查完成，等待本次实际听感，尚未选声或登记。


当前声音任务：[S1/R5私有登记与五句试听](R13_REGISTERED_AUDITION.zh-CN.md)。新完整CPU资格与空输出重试修复复核通过；尚无真实试听或新demo，原指定女图的双声动作/打断demo继续准备。
