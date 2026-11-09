# AV／AW阶段观察814404

**审查完成，仍未验收。** AW仅增加有界主机时间戳，AV保留旧13绑定文件逐字节一致，AW只改两处worker计时源码和开关。没有像素布局、剪枝、输出、动作时长、同步、容量或原gate清除点变化。

2026年11月9日北京时间17:23:03～18:31:00，ACD1-6运行4077秒。六子进程回收、GPU释放、本线队列空，只结算8.154000元。101个导出文件及归档SHA `e9acefcf80ac9a0bf4d0a66f30a62c3146033a36d50373e85ffd413f36f6226c`独立核验通过。累计382.916675元＋其他独立预留39.60元＝422.516675元，低于500元，无重提、续租或重复结算导出。

12通捕获中10通输入完整；AV正式1／2只完成首输入，保留失败，不纳完整配对。仅正式3配对，早晚两对和两预热另列。正式普通首声AV3.232／AW3.430秒（各2），恢复3.181／2.682秒（各1）；固定AV先AW后、回答不同，不证明总体提速。AV正式3通知前自然停声不能计为取消速度。

AV正式1／2结束前57752.8／59820ms无后续回调。原engine LF4664／6432是原reserve门超时；对应ordinary wait没有admit。AV23次库存供帧仍未排除这两次失败。AV23／AW4 marker均核实同会话run、独立源与worker代际、声明窗口、精确target和真实idle_admission；AV普通PCM12等待10准入，AW16／16。原reserve／PCM门保持；字节数不是GPU内容一致，短force flush未触发。

AW正式3在16.223～20.1228秒停3899.8ms，4096→4097、源代际0不变，源只正常前进50ms，网关发帧间隔3877.786ms。engine LF25115的worker代际7、stage499 listen_service为4.987787秒；worker LF4405 trace519／stage499／first4097的主机exchange为4781.615ms，final-response后16.145ms、整个guard4798.226ms。随后trace520／stage500排队4530.894ms；LF4408 producer501 gate等待4695.790ms，model/existing_sync218.925ms。该等待覆盖两条trace，不能相加或作唯一因果分配。源／worker代际独立；exchange含后端及通信，不称纯VAE／DiT内核。

AW正式2在52.5078～54.4243秒停1916.5ms，3298→未知，4个回调身份不以附近RTP补接。收发／解码／字节／回调采样平段1002.1ms；原engine LF19644记录1092ms loop lag，附近SRTP、fanout等瞬时栈保留，不能解释整段因果。第四普通输入后仍有1016.6ms停顿。整通保留AV10／AW19个显示、回调或源前进事件，含显示时间相同但回调延迟的事件。AV早插话37.7974～38.5474秒停750ms、6376→6393，跨源0→3前进850ms。两预热捕获的回调路径无阈值停顿，不代表启动警告或其他停顿消失。

AW1079条probe全部完整有scope和原清门后callback；1079条未给source generation，全部保留未知，archive全关闭，prefix分支未触发。exchange主机中位45.760／p95 89.134／最大4781.615ms；final-response至body中位14.990／p95 26.632／最大305.655ms；body至清门后callback中位0.053／最大0.906ms。102个producer等待唯一重叠，3个多重叠，1026个无匹配。关闭的写盘和未触发prefix不冒称实际成本。AV无probe；启动源码SHA与每step服务回执另证。

两版早插话实际ActionPlan均32＋8帧。AV end6433／AW end5977的精确end-1有同代际发送及浏览器映射，native只采到6433／5977，没有6432／5976；原至少末端门在adopt后近期反馈完成，精确native end-1保持未验证。自然尾部AV4355～4356、5848～5849、8823～8824；AW906～907、2508、4001、7014～7016连续发送且浏览器精确对应。AV4356及AW2508／4001没有精确native末端；drained仅发送。

16段完整15秒数字人解码音量都低于0.008RMS，但嘴部动作仍存在：AW正式2替换回答45.56～47.6秒、AW正式3替换43.32～46.4秒、AV早插话替换50.46～52.9秒等。这些替换区间没有natural_tail start，不作尾帧因果归因。动作、声音、全部等待都保留。

真实节点每版GPU374项通过，三bootstrap＋每版两renderer共7个原始计算进程查询为空。6／15次ACK前双owner恢复，prime精确样本及首窗口真实输出核对；每版6个VAD会话实际线程退出。allocator true／8、2-latent、8GiB池／32GiB合计／每GPU16GiB历史／10GiB空闲／128源帧32条不变。TTS三普通项目库、实际sampling SHA `b904d998acfa3f4faaa49f0e8241aba86db80aa91d110e2e9fd74ec302c88758`、每step service-ready及speech调用核对。警告、缺口和未触发GPU分支全部保留，分段数不是逐token端点。

实际先看31匿名图（已知运行状态，真实scope在解盲前记录），再看7密集、7自然尾部、5停声细节和2标题首帧，仅抽帧，不是独立人工全片原速或物理验收。9章2048帧／25FPS＝81.92秒，精确PCM拼接偏移0ms。五条完整反例全片解码通过、全部等待及双方注入／解码声保留；14个分四区选取有声样本相关至少0.9999362392、偏移21.0／21.333ms，静音区不虚构偏移。播放器旧35组保留，498逻辑跳转通过；独立Chrome实际加载两版本、18次跳转、解码声画及播放推进通过，测试静音，不是物理声音测试。Canvas仅文件更新，不冒称已渲染。

决定：尚未证明DiT计算为实质瓶颈，不进入PreSTP捕获或剪枝；像素布局也未被单独测量为根因，保留独立H100逐字节与显存门槛。后续本地先定位原reserve超时及decode exchange边界，新GPU候选仍须完整资格、冻结、预算守卫后逐次提交。本结果不允许提前清gate、放宽门限、缩动作、隐藏等待或新增JPEG缓存。


[r13-decode-observe-AV-AW-full.mp4](../assets/demos/r13-decode-observe-AV-AW-full.mp4) · [r13-decode-observe-AV-AW-right.mp4](../assets/demos/r13-decode-observe-AV-AW-right.mp4) · [r13-decode-observe-AV-pair-1-full.mp4](../assets/demos/r13-decode-observe-AV-pair-1-full.mp4) · [r13-decode-observe-AV-pair-2-full.mp4](../assets/demos/r13-decode-observe-AV-pair-2-full.mp4) · [r13-decode-observe-AW-pair-2-full.mp4](../assets/demos/r13-decode-observe-AW-pair-2-full.mp4) · [r13-decode-observe-AW-pair-3-full.mp4](../assets/demos/r13-decode-observe-AW-pair-3-full.mp4) · [r13-decode-observe-AV-stress-early-full.mp4](../assets/demos/r13-decode-observe-AV-stress-early-full.mp4)

[Machine-readable verdict](../benchmark/results/r13-decode-observe-814404-verdict.json)
