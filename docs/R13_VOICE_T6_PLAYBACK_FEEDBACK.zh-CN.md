# 822878：实际听感与 Edge 播放差异

最新单段复查（2026-11-11）：用户对同一 control_T5-R5 原 WAV 的 Edge 直接播放与 listen.html 对照，回复“这次两种入口都不明显”。四个问题均已回答。保留此前 15/16 段评分和单段系统播放器观察；其余十五段未在本次重新评分。问题要求保持设备、音量和速度，但未由助手独立核实。本次未复现此前入口差异，不能认定原因、修复或音色批准；没有新合成、GPU、音频处理、登记或设置修改。

新证据：[第四条实际回复](../benchmark/results/r13-voice-t6-direct-wav-recheck-822878-20261111/user-message-source.json)、[单段范围](../benchmark/results/r13-voice-t6-direct-wav-recheck-822878-20261111/comparison-result.json)、[四条答复记录](../benchmark/results/r13-voice-t6-direct-wav-recheck-822878-20261111/user-feedback.json)。以下段落保留此前观察。

用户在 Edge 打开 listen.html 试听：16 段中 15 段有电流杂音感，只有 control_T5-S1 未听到明显杂音。用户形容“几乎是每说一个字就有一次电流杂音”。随后对同一份 control_T5-R5 原 WAV 的系统播放器对照，回复“换系统播放器后不明显”。这是一段的播放环境差异，不是其余十五段重新听审通过，也不是最终选声、登记或替换批准。

16 份保存的 HTTP 响应与对应 WAV 逐字节相等。两轮 T5 的完整请求（包括原参考）一致，31 份服务源码 SHA 和主要参数一致，但 PCM 不同；R5 从 4.48 秒变为 5.28 秒。节点、运行次序、缓存及编译产物也不同，不能据此锁定模型、seed 或顺序因果。

页面用原生音频控件、1 倍速和互斥播放，没有 Web Audio 滤镜或增益处理。尝试读取用户当前 Edge 时，桌面工具两次初始化失败，没有取得该会话状态。独立 Edge 临时配置的五份原 WAV 解码检查保留了实际差异：采样率与样本数一致，最大浮点差异约 0.000019789，小于一个 16-bit 采样单位；并非逐字节相等。首轮严格相等断言失败及脚本完整保留。后续三个原生播放器完整解码至 ended；浏览器静音，不是听感验收，也未观察用户的音频输出链路。

28 份既有 PCM 的跳变与候选周期检查没有提供统一的固定断点证据。160/480ms 仅是探索网格，不是已证实的模型分块时间或字词对齐。数值结果不能否定实际听感。

目前优先排查 Edge 播放链路；需要声音判断时使用未处理原 WAV 的系统播放器作对照。不自动改浏览器/系统设置、不继续 GPU 换文案或 seed、不处理音频。822878 已完成，所有旧生命周期、冻结及媒体均保留；本次零媒体反馈发布。预算 403.747343 已结算加 39.600000 其它预留为 443.347343 元，50 元非计算缓冲完整。声音选择和 r13 验收未完成。

证据：[三条实际回复](../benchmark/results/r13-voice-t6-playback-feedback-822878/user-message-source.json)、[反馈与限制](../benchmark/results/r13-voice-t6-playback-feedback-822878/assessment.json)、[独立 Edge 原始检查](../benchmark/results/r13-voice-t6-playback-feedback-822878/edge-isolated-decode-r2/proof.json)、[原声试听页](../assets/demos/r13-voice-t6-diagnostic-822878/listen.html)。
