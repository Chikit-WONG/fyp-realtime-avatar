# AU／AV真实库存实测806963

**仍未验收。** 库存供帧机制实际生效，但整通停顿及停声后嘴部动作仍存在。固定AU先AV后、回答内容不同，不能证明整体改善；旧失败、冻结包、模型及Conda全部保留。

2026年11月8日北京时间03:16:26～04:07:21在ACD1-24运行3055秒，GPU释放、六子进程回收，真实只结算6.110000元，99个导出文件逐SHA通过。归档SHA为`2f2c9afd060bf951c2f57006d509d07949dfc6b28d5965e6eb137f3faef1dc8e`。累计374.762675元+其他全部独立预留39.60元=414.362675元，低于500元。旧本机监控退出原因没有回执，逐SHA完整归档后只恢复一个原监控补缺终态步骤，随后正常退出；没有重跑或重复控制。

12通输入内容、顺序完整，三对正式、早晚两对及两预热分开。普通首声中位数AU2.9875／AV3.234秒（各6），恢复2.942／3.861秒（各3）。通知前自然停声排除取消归因。整通没有已知源前进达到500ms；AV第一正式3个回调仍未知，不以相邻RTP补接。两版预热、第四普通输入之后及结束前没有达到250ms阈值的停顿，但其他整通停顿保留。

AV第一正式5.3366～8.0032秒停2666.6ms，525→未知。接收／解码／字节／回调采样平段2000.3ms；原engine LF2127／2150有1023／1354ms loop lag，LF2074／2224有fanout_drop，STUN／SRTP瞬时栈保留。网关尚有库存仍暂停发帧，不能统一解释为库存不足。随后833.3ms区间为未知→539、presentedFrames增加11，不拼造精确源链。

同通56.5345～58.5512秒停2016.7ms，源1456→1457、源代际3不变，包含正常50ms源步长，网关发帧间隔2044.446ms；早于第四输入71.4051秒。worker代际3、stage177／first1457的listen_service为3.197556秒；原worker177主机model/existing_sync为191.932ms，下一worker178／first1465为3110.610ms。保留不同stage和原LF次序，不能把主机排队／同步计为纯DiT或证明其造成前一输出延迟。AU第一正式1656→1657停933.2ms、1768→1769停1066.6ms，所有跨代际和整通间隔均保留。

两版各16次普通PCM等待、16次原reserve准入和16次原deferred begin。AV11次库存marker均对应真实会话、分别独立的源／worker代际、selected帧、已声明listen_window、精确target、真实idle_admission及原reserve；AU为0。GPU字节数一致，无内容dump，短force flush未触发。只证明分支机制，不称旧路径每次必失败或全部reserve fatal消失。

严格owned早插话两版各一次32+8帧，ActionPlan／run／command、adopt和complete对应，所需末帧AU6240（end6241）／AV6040（end6041）的精确native及同代际发送都先于complete。gate-start日志比adopted早约0.1ms，审查改为检查反馈晚于两者，运行门限未改。自然尾部AU704、1070～1073；AV2333～2334、3923～3924、7060～7062、8390均连续发送且浏览器精确映射。AU末端无精确native，稍后705／1074另列；AV四末端有精确native。drained仍只证明发送。

AV第一正式正常及替换回答声音阈值终点20.1243／55.0202秒后，完整15秒仅数字人解码音量均不超过0.008RMS，最大0.004582／0.004380；密集图仍见嘴部变化，以及后段停顿中的张嘴笑容，约59.1秒闭合。这里没有natural_tail start，不能归因于自然尾帧保留。六个精确尾部端点抽帧嘴部近闭合，也不能替整通嘴部质量验收。

GPU374项各通过，15／14次ACK前双owner完成，5／5精确prime及首窗口真实输出。VAD各6会话、4961／5021帧、native和输入峰值1／上限8、实际线程退出，reset／取消／并发大于1未触发GPU验证。内存发布178／202、terminal32／35，无409，GET metadata响应没保存。host-register true／8、2-latent、8GiB池／32GiB合计及原限制保持；最大主机分配1304.310／1962.157ms，入队不是DMA完成。7次GPU原始进程查询均为空；TTS三普通项目库、sampling SHA `f511cd91e089d892f76775ec988b9689082e274d034555e1055d2b958c6adb0e`、每step service-ready及83次speech HTTP200通过。警告保留，最终engine／liveact原字节NUL为0，无实际进程环境dump，不泛化所有节点。

实际先看20匿名图再解盲，补看6密集、6精确自然尾部、2静音窗口及2首帧标题；仅抽帧，不是独立人工全片原速声画或物理验收。15章3271帧／25FPS=130.84秒，PCM拼接偏移0ms；四通完整反例全片解码通过，保留双方声音和全部等待。16个分四区间选取的有声样本相关性最低0.9999987747、源至导出偏移21.333ms，非逐时刻偏移验证。播放器35组489章逻辑检查通过，旧34组不变，未宣称实际浏览器播放／Canvas渲染通过。

后续先独立测量decode_busy覆盖的解码、复制、发布、写盘、事件、future完成及清gate阶段。新候选须CPU／HTTP／WebRTC／源码／模型／allocator／TTS资格、冻结和预算守卫后逐次HPC3运行，原同步和清gate点不动。像素布局另作单因素实际H100逐字节及显存测量。PreSTP仅在DiT实质瓶颈证实后考虑有界dense观察，尚不实施剪枝。


[r13-idle-inventory-AU-AV-full.mp4](../assets/demos/r13-idle-inventory-AU-AV-full.mp4) · [r13-idle-inventory-AU-AV-right.mp4](../assets/demos/r13-idle-inventory-AU-AV-right.mp4) · [r13-idle-inventory-AU-pair-1-full.mp4](../assets/demos/r13-idle-inventory-AU-pair-1-full.mp4) · [r13-idle-inventory-AV-pair-1-full.mp4](../assets/demos/r13-idle-inventory-AV-pair-1-full.mp4) · [r13-idle-inventory-AU-stress-early-full.mp4](../assets/demos/r13-idle-inventory-AU-stress-early-full.mp4) · [r13-idle-inventory-AV-stress-early-full.mp4](../assets/demos/r13-idle-inventory-AV-stress-early-full.mp4)
