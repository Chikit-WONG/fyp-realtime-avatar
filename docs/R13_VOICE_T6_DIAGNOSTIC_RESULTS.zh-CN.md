# T6词句、顺序与seed诊断：完整原声结果

**822878已COMPLETED**：ACD1-20，北京时间2026-11-11 15:28:56–15:38:49，单H100 **593秒**，一次结算 **0.395334元**。两个归属子进程退出0并回收，GPU释放、本线队列空。累计结算403.747343元＋其它全部预留39.600000元＝**443.347343元**，本线预留0。450计算限余6.652657元、50非计算缓冲完整；3GPU14.40元仍不满足计算门。

[16段完整试听](../assets/demos/r13-voice-t6-diagnostic-822878/listen.html)。最新实际822300反馈：两方向T1–T5共10段无明显磁音，T6两段说话时有电流杂音感；12段描述对照尚未听审，未最终选声、登记或替换。

固定计划为8条件×原S1/R5：完整T6 seed1001首尾各一次、T5对照、单说安排、单说关心、互换句序、完整T6 seed1002/1003，两方向AB/BA交替。短句各自重新合成，未裁切旧音频。**16次预声明请求**，无第17次、自动重试或登记；原服务warmup单独记录。原完整48k参考逐字节不变，ref_text省略、纯目标文本。所有输出保留完整开头结尾、原速音量，无裁切、降噪、淡入或任何音频处理。

16个完整HTTP响应/WAV：**2.56–7.04秒、8,172,224字节、15组不同SHA**，不同SHA不是不同可听辨音色证明。首尾相同请求中，S1完整WAV/PCM不同、R5完整WAV/PCM相同；两份新首轮T6均与822300旧文件不同。这不能证明预热、顺序、seed因果、同声线或听感改善。数字满幅0也不能否定用户反馈。助手无音频输入能力，不声称听过、发音完整或无截断。

archiveSHA `b4ac6b75571e5d0eff7a5b9fe904ddacc936c0fc3e5377236ec38c7b7652e358`，21,408,310字节，**125导出文件逐SHA通过**。222冻结文件不变，实际822878.batch/ACD1-20/Nodes1、GPU UUID/初始空进程、31实际外部源码SHA、三普通TTS库、配置/sampling及service-ready已核。samplingSHA `4e2b315b673c3eb535ed5c940f516111fbfa9835fe3f7c4542305d0736090791`；95模型检查为路径/大小与配置补充SHA，不是全权重新哈希。真实模型/CUDA执行已发生。

固定串行顺序、客户端无重叠与16组原字节LF交替start/end对应；HTTP无服务request ID回显，重复长度不作唯一键。**31条warning/error**和全部日志保留。CPU替身、每版19项GPU跳过与实际import堆栈诊断另有完整记录，不是声音质量通过。

monitor成功结算后，在进程内export的首次terminal读取时遭遇 **SSH connection closed**，原因未知，不与旧SCP255/0xC000013A混同。先逐SHA保留12份原件，实际只读证明远端archive与receipt均缺失，才补首次缺失export并下载核SHA；没有重复结算、导出或重启。八个已完成monitor完整命令0、OS锁释放。本地接续脚本和只读核验失败独立保留。

真实静音Chrome完整1倍速解码16新＋6旧原声至ended，核真实编号/URL、互斥播放、fixture反馈与390/1280布局，退出0；三张截图已实际查看。这是播放验证，不是听审。**技术审查完成，实际用户听审、音色批准和r13整体验收未完成。** 822878新试听问题与已回答的819892/822300问题分开。

只新增16段WAV，6段历史音频链接原资产。私有仓库仅省略旧参考重复base64，明确保留原request/ref SHA，完整未改请求留在本地导出。源码 `8d668324832c619cde9845dc53633fb3006f87ba` 已发布不重推。播放器38组528章数据不变，Canvas仅文件更新不声称渲染，817515已交付demo不重发。明确认可参考后才另走完整资格的原认证登记/ready和五句试听；后续完整p11/p12用official_neutral黑裙双手身前原图、认可女声，保留动作/回答中打断、停旧任务、完整新任务、恢复自然尾，双方声原速和全部等待失败。

见[判定](../benchmark/results/r13-voice-t6-diagnostic-822878/review/verdict.json)、[运行绑定](../benchmark/results/r13-voice-t6-diagnostic-822878/review/runtime-binding-proof.json)、[原LF日志](../benchmark/results/r13-voice-t6-diagnostic-822878/review/runtime-log-proof.json)、[首尾证明](../benchmark/results/r13-voice-t6-diagnostic-822878/review/early-late-repeat-proof.json)。
