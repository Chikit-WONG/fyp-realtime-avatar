# AY/AZ colour 分段观察：作业 818315

817515完整审查保留1436.373204ms交换，其同身份后端colour/bg_lock主机跨度为1390.652945ms，可能包含此前未完成张量工作，不能称纯内核耗时。旧scope helper把Nodes=1误作节点名，1102条新host-step记录全部未验证。失败和未验收结论保留在 `6a1f4479af92b33adb4e87e5e032ee8eab58fdab`。

本次新独立AY/AZ作业 **PENDING**，新GPU结果仍为0。AY原16文件逐字节保留，另显式绑定已核实际HPC fast_sr及默认关闭colour helper；AZ只加有界colour观察和实际worker rank观察字段。两版共享新严格scope helper：缺step时只接受确切StepId、State RUNNING、Nodes=1、实际NodeList与host一致；缺失、重复、冲突及跨job/node均保持未知。已核Slurm23.11.11官方formatter，不能回填旧817515缺失身份。

colour仅AZ开，decode/backend/reserve/host-step两版均保留。最多32 marks覆盖原warmup、quantile、原标量读取、inlier/gather、三次lstsq和apply。去除观察后整worker、pipeline及fast_sr AST等于原源码；原CUDA调用、两sync、model/advance/timer、gate、5ms、输出、线程、动作和内存上限不改，无额外sync或新producer。apply子段不包含最后clamp/dtype返回，完整返回另由function_return_ready界定；嵌套跨度不相加。未做像素重排或pruning。

全新实际HPC3资格两版各563 worker通过、19 GPU专用跳过、162 gateway通过；56 controller含37 scope负例、8入口、20 Chromium导航、准入/TTS/allocator、旧A/V/W双Conda HTTP、560真实Silero/12reset/1120数组和四通CPU WebRTC通过。colour新增46分支/解析、4真实wire、3容器绑定用例。CPU用真实lstsq和明确浮点容差，提取finish体只替换原CUDA synchronize；局部model/时钟/传输替身明确保留。CUDA未初始化，不是H100逐字节、速度、显存、画质或物理验收。

独立终审核实95模型、10旧冻结包、实际挂载源码SHA、退出和全部回执。payload `4e0a1a192e14f79b422ea6bafec55069c8f52462f629fa4957136cd302e7deca`，预留 `r-499a0d07094348d9816416134bb68564`；AY formal、AZ formal、STOP各一次，核实实际入口与digest。普通3H100，7140秒软限/7200秒硬限，最多14.40元，节点自主录双方声音和全部等待、限时退出、不续租。已结算396.892675加全部预留54.000000，最坏 **450.892675元**，硬限500元；排队不是消耗。

终态/释放/一次结算/exportSHA后，用新通用审查工具实际匿名观察完整插话至恢复及15秒尾部，再解盲整通审查所有间隔/源前跳/fixture完整性、strict native末端、自然尾、ordinary PCM/speculative、独立代际、VAD/双owner/prime/allocator/TTS及原字节LF阶段。不复制旧硬编码事件。新真实scope成功仍待实测，旧未验证记录不改。已交付完整打断demo保留，观察源码新不等于demo更好；本次无媒体上传，PreSTP门与整体验收仍未满足。

首次预留被原450元计算上限/50元非计算缓冲守卫拒绝，发生在实际预留和sbatch之前。用户明确批准仅本次动用0.892675元缓冲。新部署独立预算适配器24项边界/负例及补充终审通过，原共享守卫和账本政策保留；拒绝其它作业和重复预留，结算后恢复缓冲。计算承诺450.892675元，余缓冲49.107325元，合计500元。拒绝证据和初次终审遗漏实际缓冲门的范围纠正均保留。
