# AY／AZ colour观察818315：启动失败，已有录制完整审查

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

[Machine-readable verdict](../benchmark/results/r13-colour-observe-818315-verdict.json)


[r13-colour-observe-AY-warmup-full.mp4](../assets/demos/r13-colour-observe-AY-warmup-full.mp4) · [r13-colour-observe-AY-pair-1-full.mp4](../assets/demos/r13-colour-observe-AY-pair-1-full.mp4) · [r13-colour-observe-AY-pair-2-full.mp4](../assets/demos/r13-colour-observe-AY-pair-2-full.mp4) · [r13-colour-observe-AY-pair-3-full.mp4](../assets/demos/r13-colour-observe-AY-pair-3-full.mp4) · [r13-colour-observe-AY-stress-early-full.mp4](../assets/demos/r13-colour-observe-AY-stress-early-full.mp4) · [r13-colour-observe-AY-stress-late-full.mp4](../assets/demos/r13-colour-observe-AY-stress-late-full.mp4)
