# AX/AY 主 worker 分段观察：作业 817515

816064已完整审查并发布于 `8739591be1ffa1c4e321a1b1592e656936fb47ad`，连续性仍未验收。AW正式1保留5.933秒回调停顿；回退前旧worker代际的4.596690秒exchange不能接到新代际首帧1609，新帧对应exchange为42.311555ms。附近末步原主机计时为1607.012128ms，前置原sync在外、model调用/advance/尾sync在内，尚未证明DiT实质瓶颈。

本次独立AX/AY作业为 **PENDING**，尚无新GPU结果。AX原15文件逐字节保留，另显式绑定默认关闭的helper；AY只启用 `LIVEACT_HOST_STEP_PHASE_TRACE=1` 和主worker有界观察。移除观察增量后整worker AST等同原AX。两版都保留原decode/backend/reserve观察，producer未改、没有新producer观察资格。原同步、gate完成清除、5ms轮询、输出、门限、完整动作、线程、KV-scale和内存限制保持；未实现像素重排或pruning。

每条最多32 marks，区分配置、原前sync、model invocation、advance、原尾sync及原timer。跨cleanenv显式传递并落盘实际job/node/Slurm-step身份；缺失或冲突仍未知。run/worker代际/rank/源帧身份独立，source generation恒未知，须另核engine原日志；嵌套区间不相加，主机返回不等于CUDA完成或纯内核耗时。

全新HPC3资格两版各510项worker通过、19项GPU专用跳过、162项gateway通过；25项controller、8项入口、20次Chromium导航、allocator/TTS、560真实Silero/12reset/1120状态数组、旧A/V/W双Conda HTTP及四通CPU WebRTC通过。新增71项为31实际源码用例、37观察差分/原LF解析负例、3实际绑定helper/共享源码检查。DeferredAvatarLive已绑定实际容器源码SHA；局部单元用例的model/传输/时钟替身仍明确保留。原speculative mismatch保留预喂前缀后转发不同PCM，不算内容一致。Windows沙箱临时目录失败和所有旧probe失败留存。CPU不是H100输出、速度、显存、连续性或物理验收。

独立终审核对95模型、9旧冻结包、原调用/同步、全套回执及进程退出。payload `7bc0e760c7b31d44490488e892e432f7b60b7646e6c0526435560847d4e45a50`，预留 `r-9a4204828678423793b46594f3a0df55`；AX formal、AY formal、STOP各排入一次并核实实际Slurm入口/digest。普通3H100，7140秒软限/7200秒硬限，最多14.40元，节点自主录双方声音及全部等待、限时退出、不续租。已结算389.756675元加全部预留54.000000元，最坏 **443.756675元**，硬限500元；排队不计消耗。

终态、GPU释放、一次结算和导出SHA后，先匿名实际观察完整插话到恢复及15秒尾部，再解盲整通审查。逐一保留所有显示/回调间隔、源前跳、fixture完整性、未知/独立代际、ordinary PCM、strict native末端、自然尾部、VAD/双owner/prime/allocator/TTS及原始字节LF诊断。新通用审查工具不复制旧硬编码事件。物理验收与PreSTP门仍未满足。本次只发布新源码证据，不上传媒体、不重复旧作业。
