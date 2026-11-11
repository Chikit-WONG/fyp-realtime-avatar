> 822300实际试听回复已收到：两种参考声音T1–T5均未听到明显磁音，T6两种参考声音在说话时均有类似电流杂音的听感。仅覆盖12段沿用参考，12段描述对照尚无新听审反馈；仍未最终选声或批准登记。T6恰为最后四次合成，文案与靠后顺序尚未分离。现已准备16请求的本地T6诊断草案，比较完整句、分别新合成两句、互换句序、seed及预声明首尾重复；尚无部署、资格、冻结、预留或提交，不处理或裁切旧音频，没有新增GPU。[用户原文](../benchmark/results/r13-voice-multisentence-822300/t6-feedback-study/user-feedback.json) · [现有证据及限制](../benchmark/results/r13-voice-multisentence-822300/t6-feedback-study/existing-evidence-inspection.json) · [本地方案](../benchmark/results/r13-voice-multisentence-822300/t6-feedback-study/t6-diagnostic-plan.json)。

以下为收到此回复前的技术结果；最新回复覆盖“等待822300反馈”，不代表全量听审或整体验收完成。

# 女声六句完整对照结果

**822300已COMPLETED**：ACD1-33，北京时间2026-11-11 13:12:45–13:24:59，单H100运行734秒，一次结算 **0.489334元**。两个归属子进程退出0并回收、GPU释放、本线队列空。累计结算403.352009元加全部其它预留39.600000元为 **442.952009元**；原450计算限余7.047991元，50元非计算缓冲完整。没有新预留或挪缓冲。

[六句完整试听对照](../assets/demos/r13-voice-multisentence-822300/listen.html)。用户尚未选定：S1/R1/R2听起来相似，开头不稳带磁音；R3有时拖，R4/R6急；R5也不错但“早上好”同样磁音。本轮按反馈检验不同句子：T1保留原句，T2换成“你好”，T3去掉问候，T4把“早上好”移到句中，T5日常问答，T6安排与关心。

共 **24次预声明请求**：六句×S1/R5方向×原描述设计/原生inline参考两方式，seed1001。24段完整原声均保留，4.32–7.04秒，13,087,776字节、24组不同SHA；不同SHA不代表24种可听辨音色。12次参考方式使用纯目标文本与完整未处理48k原S1/R5 WAV，不带ref_text。不登记、不改公开列表、认证或生产声音；描述仅作离线对照。无自动重试、第25次诊断请求、裁切、降噪、淡入、调音量或变速。原服务启动warmup单独记录，不算新试听样本。

archiveSHA `db34eba6a8538145899901de94e881252cb3c9420c37fdcb689d2fac4e739346`，27,472,397字节，**165文件逐SHA通过**。221冻结文件不变；实际822300.batch/ACD1-33/Nodes1、GPU UUID及初始空进程、31实际安装源码SHA、三普通TTS库、配置/sampling与service-ready均核实。实际samplingSHA `6bc924c6ee2a2ea6014f3c4a38739be8b5f3567b6ff9477f20b916be9f98638e`。95模型检查为路径/大小与配置补充SHA，并非所有权重新哈希；真实模型/CUDA已执行。

24个完整HTTP响应与48k单声道16位WAV逐字节一致；12个inline参考解码后与原件一致。请求按固定顺序、客户端无重叠时间、原始日志24组交替start/end出现顺序关联。HTTP没有回显服务request ID，重复响应长度只是相容性检查，不能当唯一键。31条warning/error、全部编译/启动/退出日志按原字节LF保留。数字满幅0不否定磁音听感，也不能证明文案正确、无截断、同声线或声音改善。

monitor成功结算、远端export后，SCP返回 **255**，留下2,916,352字节本地部分归档，原因未知，不与旧0xC000013A混同。先逐SHA保留13份原文件（含部分归档），再只下载既有完整远端归档；没有重导出、重结算或重启monitor。七个已完成监控完整命令均0、OS锁均释放。

真实Chrome **33项检查**通过：24段新原声与两段旧参考均完整1倍速解码到ended并退出0；真实编号、URL、互斥播放、反馈及390/1280布局通过，实际查看三张截图。浏览器静音，反馈选项是fixture；助手没有音频输入能力，未声称听过。**技术审查完成，听感审查、音色批准与r13整体验收未完成。** 六句和单seed不能证明普遍性或单一原因；原参考可能带入瑕疵，描述加不同文案不保证同声线。

只发布24段新WAV，旧S1/R5链接原资产；含旧参考base64的请求在私有仓库保留明确SHA摘要，完整未改请求仍留在本地原始导出。旧源码和媒体不重推。播放器38组528章脚本数据不变；Canvas仅文件更新不声称渲染。817515已交付demo继续保留，不重发。声音认可后才另走新完整资格的原认证登记/ready与五句试听，再用黑裙双手身前原图完成完整p11/p12动作中打断、停旧任务、新任务和恢复/自然尾；双方声原速全部等待失败。3GPU14.40元当前仍不满足原450计算门。

见[判定](../benchmark/results/r13-voice-multisentence-822300/review/verdict.json)、[请求顺序](../benchmark/results/r13-voice-multisentence-822300/review/request-order-proof.json)、[原始LF证明](../benchmark/results/r13-voice-multisentence-822300/review/runtime-log-proof.json)、[运行绑定](../benchmark/results/r13-voice-multisentence-822300/review/runtime-binding-proof.json)。
