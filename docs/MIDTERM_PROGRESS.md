# r13 团队进展 · 2026-12-06

当前可复核的成果包括黑裙 R5 的五场景真实交互、同一份提问音频换参考图的两段对照，以及一次浏览器缓冲消融。个人中期汇报由各成员单独准备。

## 代码与实际录制

作业 **888495** 使用预先录好的九段人声经 WebRTC 驱动黑裙 R5，每段回答由当时运行的系统生成。五个场景依次为上下文追问、打断说话、完成手势、动作中停止、切换任务。对应的录音编号分别是 1+2、3+4、5+6、7+8、7+9。第 7 段在后两种场景复用。演示音轨对提问者的麦克风做了降噪，浏览器回执记录了从一次播放点击开始，以 1 倍速、零跳播连续播完五段，总时长 241.958 秒。[实录索引与哈希](../benchmark/candidates/r13-midterm-recording-20261126-r1/evidence/recordings.json)

团队可以直接查看本次变更或在本地还原源树。索引覆盖 796 个应用文本文件和 102 个录制、预检与测试源码文件。其中 74 个有更新，其余复用此前发布的版本。重点改动包括同侧手势维持、语音打断后的动作指令处理、浏览器录制与页面测量，以及渲染预检。[源码入口与验证方法](../benchmark/candidates/r13-midterm-recording-20261126-r1/) · [手势指令处理](../benchmark/candidates/r13-midterm-recording-20261126-r1/overrides/app/engine/hand_instruction.py)

作业 **857435** 用 R5、同一份 p02 WAV（“请用一句话解释什么是人工智能。”）分别完成黑裙和白毛衣交互。黑裙走标准入口，白毛衣走页面换图入口，两次回答独立生成。两段能展示换图后继续对话。要估计某张图片是否增加延迟，还需控制入口、顺序和回答。另四张候选图的同音频输出待录。[两段来源及音频指纹](../benchmark/candidates/r13-midterm-recording-20261126-r1/evidence/recordings.json)

## 实验与尚待验证的判断

| 条件 | 音画共同就绪时间均值 | 出现 Web Audio 调度间隙的试次 |
| --- | ---: | ---: |
| 550 ms 播放缓冲 | 6.13 s | 0/20 |
| 120 ms 播放缓冲 | 5.80 s | 20/20 |

这是较早的 LiveAct 作业 **746190** 的模拟麦克风消融，涉及 10 个输入提示、20 个配对试次。用未取整数据计算，短缓冲平均提前 0.3245 秒。间隙列来自浏览器调度事件。听感、手势质量和 r13 整体性能需要各自的证据。[逐对汇总](../benchmark/candidates/r13-midterm-recording-20261126-r1/evidence/buffer-paired-effects.csv) · [各条件覆盖](../benchmark/candidates/r13-midterm-recording-20261126-r1/evidence/buffer-control-coverage.csv)

在早期 R5 托手场景 **853013** 中，约 13.98 秒可见开始放手，约 14.45 秒系统才收到包含明确放手语义的识别结果，相差约 0.47 秒。现在的交互规则在用户插话时先停声，收到有效放手指令后才推进可见手势。识别文本到达与词语进入麦克风是不同的计时点。规则的整体误放率仍待成对测试。[事件记录](../benchmark/candidates/r13-midterm-recording-20261126-r1/evidence/gesture-observation.json)

## 下一轮验证

1. 使用完全相同的语音、动作要求和 R5，为另外四张参考图补齐实录。
2. 使用 Full-Duplex-Bench 的正式交互协议，与开源系统 OpenAvatarChat 比较共同支持的指标。StreamEval 的数字人任务按兼容性选择，报告具体版本、配置、失败试次和缺测项。[Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench/tree/main/v1_v1.5) · [StreamEval](https://github.com/StreamEval/StreamEval) · [OpenAvatarChat](https://github.com/HumanAIGC-Engineering/OpenAvatarChat)
3. 固定参考图、说话音频、音色与模型，在是否等待明确放手指令两种条件间交换顺序，测量指令至可见下降的时间、应保持时的误放率。保存未下降及自然结束的试次。

文件索引可供有项目存储权限的组员核对原件。数据表和源码可在本仓库内直接打开。
