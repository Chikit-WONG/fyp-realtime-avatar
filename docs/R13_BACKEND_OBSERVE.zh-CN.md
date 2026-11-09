# AW/AX 后端与reserve观测：作业 816064

814404已完成审查和私有发布，仍未验收。AV前两条正式在原reserve门超时，终止前57.753／59.820秒无回调；AW仍有3.8998秒停顿，源4096→4097正常前进50ms。精确worker记录中，解码exchange为4.781615秒，同处最终响应后为16.145ms。这些主机区间没有证明纯DiT或VAE内核耗时。

新的独立AW/AX作业目前为 **PENDING**，尚无GPU诊断结果。AW保留814404 AW原13个文件逐字节一致，并将原始后端及默认关闭的共用观测helper纳入只读绑定，因此15文件manifest具有新digest。AX仅增加worker socket exchange、原后端接收/复制/decode/同步/colour/SR/RGB打包及主机复制/pickle/send的有界主机时间戳，以及原reserve事件中的实际required、deficit、elapsed与no-progress值。AX启用两个新开关；两版均保留原decode计时。

原计算、舍入、输出表达式、同步、gate清除点、5ms轮询、线程、容量、动作、PCM、已播边界及owner/run/场景限制保持。没有像素布局优化、pruning或新增CUDA事件。每条client/backend记录最多48个mark；按同节点捕获scope、run/pid/producer/worker身份和原始字节LF关联，源代际未知保持未知，缺失/失败/歧义保留。

两版新HPC3 CPU资格各439项worker通过、19项GPU专用跳过、162项gateway通过，包含真实提取体/Future/transport/负例及实际只读后端绑定检查。17项controller、8项入口、20次Chromium导航、allocator/TTS、560帧真实VAD及12次reset/1120状态数组、双Conda HTTP和四通CPU WebRTC均通过。独立终审核对精确源码反向还原、原CUDA调用、95模型文件、8旧冻结包、实际进程退出和预算。CPU通过不等于H100字节一致、开销、显存峰值或物理验收。

payload `f6c0d10d8641a124d522c083e769af0e3939fa120f7c50b2a732784185550ad7`，预留 `r-c495063e92054bed80c25b57621f77eb`。AW formal、AX formal、STOP各真实排队一次，命令digest与Slurm入口已核对。普通3H100，7140秒软限/7200秒硬限，最多14.40元，节点自主录双方声音和所有等待并退出，不续租。结算382.916675元加全部独立预留54.000000元，最坏 **436.916675元**，不超过500元；排队不当消耗，不触碰无关暂挂作业。

真实终态、GPU释放、一次结算及导出SHA后，先实际匿名抽帧覆盖完整插话至恢复和15秒尾部，再解盲整通审查；核对全部显示/回调间隔、源前跳、未知/独立代际、fixture完整性、native/PCM/VAD/allocator/TTS及新增原始后端/reserve证明。缺尾不纳完整配对，固定顺序与不同回答不作因果提速，发布入队/drained不冒充呈现。DiT与像素假设仍未验证，不因主机计时自动推进PreSTP。本次只发布新候选源码证据，不重传旧媒体，全部旧失败保留。
