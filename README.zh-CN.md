# FYP Realtime Avatar

[English](README.md) | 简体中文

[2026 年 12 月团队进展：r13 录制源码、同音频换图对照与实验结果](docs/MIDTERM_PROGRESS.md)

实时交互数字人：语音、生成视频、打断及恢复。

**当前以 dh-engine r13 为工程改进主线。** 保留 r13 原版，在独立新版中改进姿态连续性、打断恢复和声音自然度。LiveAct r6b、MuseTalk R8c 保留作历史对照；公开来源的 LiveAct／FlashHead Lite／MuseTalk 分支用于可复现比较和方法迁移。



<!-- r13-idle-inventory-result -->
**AU／AV作业806963已完成，连续性仍未通过。** 12通输入完整，三对正式全部保留。AV实际11次已声明窗口库存补帧，两版各16次普通PCM经原reserve准入；但AV第一正式仍停2.667秒及2.017秒，3个回调身份未知。解码声音降至既定阈值以下后，嘴部仍有动作。[结论](benchmark/results/r13-idle-inventory-806963-verdict.json) · [原速对照](assets/demos/r13-idle-inventory-AU-AV-full.mp4) · [AV完整反例](assets/demos/r13-idle-inventory-AV-pair-1-full.mp4)。

配对正式普通首声中位数AU2.9875／AV3.234秒（各6），恢复首声2.942／3.861秒、首画面3.077／4.046秒（各3）。固定组序及不同回答不证明总体改善。GPU释放，3055秒只结算6.11元；累计374.762675元+其他预留39.60元=414.362675元，低于500元。下一步独立资格的解码／输出阶段观察，本次发布尚无新GPU预留。[详细边界](docs/R13_IDLE_INVENTORY_806963.zh-CN.md)。
<!-- /r13-idle-inventory-result -->

<!-- r13-ordinary-pcm-result -->
**AT／AU作业806698已完成，连续性仍未通过。** AU实际14次普通PCM等待、13次原deferred准入；第二正式通话在原reserve门限超时，最后精确source2874后至少47.802秒无新显示回调。12通捕获、11通输入完整，仅第一／第三正式两对配对；第二正式保留失败全片。[结论](benchmark/results/r13-ordinary-pcm-806698-verdict.json) · [原速配对](assets/demos/r13-ordinary-pcm-AT-AU-full.mp4) · [AU失败全片](assets/demos/r13-ordinary-pcm-AU-pair-2-full.mp4)。

有效配对普通首声中位数AT2.488／AU4.3615秒（各4），恢复3.583／4.071秒（各2），不证明总体改善。AT早插话5920→5937源前进850ms，AU晚第四普通输入后停2.517秒，4帧身份仍未知。GPU释放、六子进程回收、99文件SHA通过，2909秒只结算5.818元。累计368.652675元加其他预留39.60元，最坏408.252675元，低于500元；该完成时点本线无活动GPU作业或预留，当前AU/AV绑定见上文。[测量边界](docs/R13_TRANSITION_PILOT.zh-CN.md#atau普通pcm实测806698)。
<!-- /r13-ordinary-pcm-result -->

<!-- r13-natural-tail-result -->
**AS／AT 作业805924已完成，连续性仍未通过。** 12通输入全部完整。AT两次自然尾部按顺序发送1帧、3帧，浏览器均精确映射；第二例没有精确终帧5452的原生反馈，稍后5453另列。AT预热仍停2.667秒，第三正式插话4381→4393源前进600ms（含正常50ms步长）。[结论](benchmark/results/r13-natural-tail-805924-verdict.json) · [原速配对](assets/demos/r13-natural-tail-AS-AT-full.mp4) · [AT预热全片](assets/demos/r13-natural-tail-AT-warmup-full.mp4) · [AT第三正式全片](assets/demos/r13-natural-tail-AT-pair-3-full.mp4)。

三对正式插话停AS0.700～0.783／AT0.650～0.800秒；普通首声中位数2.598／2.579秒、恢复3.462／4.001秒；可归因取消样本3／1。早晚与预热另列，固定组序及不同回答不证明总体改善。GPU释放、六子进程回收、99文件SHA通过，3076秒只结算6.152元。累计362.834675元加其他预留39.60元，最坏402.434675元，低于500元；该完成时点本线无活动GPU作业或预留；当前AT/AU绑定见上文。[完整解释与测量边界](docs/R13_TRANSITION_PILOT.zh-CN.md#asat自然尾帧实测805924)。
<!-- /r13-natural-tail-result -->

首轮 r13 同条件对照后，继续保留原版播放策略。开启播放进度调度让旧声音停得更慢，画面接续也没有稳定改善。[逐轮结果和并排视频](docs/R13_PACING_PILOT.zh-CN.md)

关闭主动待机手势后，等待画面更安静，回答收尾仍会出现突然的手部动作。[三轮并排视频和延迟结果](docs/R13_IDLE_GESTURES.zh-CN.md)

此前 **AP／AQ作业801523已完成，连续性仍未通过。**12通输入全部完整、6通正式完整。AQ第三正式仍停2.1166秒和1.750秒，并保留3帧身份未知；5次首窗口补齐及两版早插话32＋8帧接管实际完成。[原速双声轨配对](assets/demos/r13-ready-prime-AP-AQ-full.mp4) · [AQ完整反例](assets/demos/r13-ready-prime-AQ-pair3-full.mp4) · [完整证据](docs/R13_TRANSITION_PILOT.zh-CN.md#apaq首窗口补齐实测仍未通过)

历史作业801523已结算6.704元；其中1708ms事件循环延迟及同步VAD采样栈促成了已保留的AR候选，但不能说明全部停顿的根因。[历史状态](benchmark/r13-ready-prime.json)。

历史 **AQ／AR作业804722已完成，连续性仍未通过。** 12通输入完整；AR早插话停1.533秒，晚插话停1.117／0.617秒并有5帧身份未知。六个实际VAD线程均已退出。另已纠正旧表述：接管 `complete` 检查的是已生成帧，而非浏览器已播终态。本次6.418元、累计350.190675元，GPU已释放，该次结算后本线当时无活动作业。[结果与证据](benchmark/results/r13-vad-owner-804722-verdict.json)。

**AR／AS作业805268已完成，连续性仍未通过。** AS一例32＋8帧接管确实等待原生呈现反馈到终态5848后才完成。另有两类失败：AR晚插话至少57.77秒无新显示回调、恢复未测得；AS第二正式停3.4499秒并从source2288前进到2325（1.85秒，含正常50ms步长）。AS第一正式3帧身份未知。12通捕获、11通输入完整、6通正式完整；晚插话双方均排除配对统计。[结论](benchmark/results/r13-presented-release-805268-verdict.json) · [原速配对](assets/demos/r13-presented-release-AR-AS-full.mp4) · [AS完整前跳反例](assets/demos/r13-presented-release-AS-pair-2-full.mp4) · [AR完整失败尾部](assets/demos/r13-presented-release-AR-stress-late-full.mp4)。

本次在ACD1-61运行3246秒，6.492元已结算一次、GPU释放、六子进程回收，99文件及archive SHA通过。累计356.682675元、其他独立预留39.60元，最坏396.282675元，低于500元硬上限；该次完成后本线当时无活动GPU作业或预留。此后完成资格的新AS／AT候选及当前绑定见上方。旧CPU、源码和媒体证据全部保留。[完整解释及测量边界](docs/R13_TRANSITION_PILOT.zh-CN.md#aras已播终态门限实测805268)。

这个私有团队仓库已在 **[demos/](demos/README.zh-CN.md) 收录可编辑的历史 Demo 源码**，同时保留公开对照接口、评测工具和展示录像。组员可以克隆后修改 r13 的网关、生成端、网页、HPC3 适配，以及其他历史对照应用。Conda 安装、权重、私人参考人声和正在运行的作业状态不放入 Git。请结合[源码说明](demos/README.zh-CN.md)和[运行指南](docs/RUN_DEMOS.zh-CN.md)使用；有源码后仍需准备依赖并验证新的 GPU 作业。

## 有哪些 Demo

状态核对日期：**2026-10-29**。“曾运行”表示有真实网页运行记录，不表示现在服务正在开启，也不表示完成了正式 benchmark。

| Demo | 是什么／优点 | 已知不足 | 定位和状态 |
| --- | --- | --- | --- |
| **dh-engine r13** | 完整语音对话，生成面部和身体动作；正常回答、语音打断和再次回答已演示。短时检查未再出现先前的噪声画面和黑屏。 | 仍有姿态跳变；首次回答可能较慢；长期稳定性和声音自然度待改进。它是 HPC3 的 FP8＋SDPA 适配版，不是 FP4 原样部署。 | **主基线。** 曾用 3 张 H100，[可编辑源码已入仓库](demos/dh-engine-r13/README.zh-CN.md)，原部署保留。 |
| **r13＋2倍超分候选** | 计划将 352×608 输出放大到 704×1216。 | 画质、延迟和打断代价尚未完成 GPU 对照；超分不解决姿态跳变。 | 已准备的候选，不能称为效果更好的已验收版。 |
| **LiveAct r6b** | 部分正常片段自然，脸、手和身体会动；抽检未见明显重影或逐渐偏色。 | 回答等待较长；用户报告过打断后旧画面继续播放；卡顿和长期稳定性仍有问题。 | 历史画质对照。曾用 3 张 H100；r8 是后来的启动包装。 |
| **LiveAct v8** | 较早的完整 Demo，有待机动画和姿态接续。 | 早期连续性／打断问题，缺少可直接比较的浏览器统计。 | 原版保留；本次 LiveAct 展示选 r6b。 |
| **MuseTalk R8c** | 短回答较平稳，主要在稳定人物图上生成嘴部动作，已用 GPU 配置较少。 | 身体基本固定；已录到一次讲话中打断和恢复，长期稳定性和嘴型质量仍待评估。 | 历史轻量对照。曾用 2 张 H100。 |
| **公开 OAC＋LiveAct** | 公开依赖记录、本项目的 LiveAct 接口和共同语音／视频测试链路。 | CPU 集成已检查，完整 GPU 对话仍待验收。 | 可复现／迁移候选，与 r6b、r13 分开。 |
| **公开 OAC＋FlashHead Lite** | 采用 OAC 处理器和共同语音链路的轻量流式头像候选。 | 本项目尚无已验收端到端结果。 | 已准备的公开对照。 |
| **公开 OAC＋MuseTalk 1.5** | 与另外两个公开候选共享语音链路和输入的嘴部动画方案。 | 不是历史 R8c 运行包，完整 GPU 验收待做。 | 已准备的公开对照。 |
| **LTX-2.3 离线参考** | 已跑通过离线视频生成，可作画质参考。 | 不是可打断的实时对话，生成耗时不能当成对话延迟。 | 历史画质参考，不列入主交互实验。 |

GPU 数量是曾用配置，不是最低要求。见[证据与测量口径](docs/DEMO_EVIDENCE.zh-CN.md)及[公开分支技术说明](docs/PUBLIC_BASELINES.zh-CN.md)。

## 看看实际效果

在 GitHub 的这份 README 中，点击下方播放器即可观看；如果开始时没有声音，点击喇叭图标取消静音。需要有本私有仓库的访问权限。原始 MP4 下载入口仍保留，可下载后离线观看。两段录像都能听见输入问题与实际回答，维持原速并保留等待。

### dh-engine r13：回答、语音打断与恢复

https://github.com/user-attachments/assets/0a76001a-7156-41fa-8bad-64d9ae0aa6e6

[打开／下载68秒视频](assets/demos/dh-engine-r13-answer-interrupt-recover.mp4)。复用真实网页会话；输入声音使用当时的原始固定录音，依据保存的时间戳补回，输出是当时实际生成的结果。跳变仍可见，不是新录的真人麦克风测试，也不表示连续性问题已经修复。

### LiveAct r6b：正常对话精选片段

https://github.com/user-attachments/assets/2adecf61-52e7-4003-86d7-22ff166f058a

[打开／下载18秒视频](assets/demos/liveact-r6b-normal-conversation.mp4)。画面相对稳定的蓝卡问答，包含原问题、等待和回答。**它使用不同用例，也没有打断，不能当作下面要求的同条件对照。**

**LiveAct r6b 同用例录像（70 秒）。** 约第 32 秒可以听到用户插话，随后数字人重新回答，再接下一轮提问。录像保留了双方声音和实际等待。[观看完整录像](assets/demos/liveact-r6b-answer-interrupt-recover.mp4)

**MuseTalk R8c 同用例录像（69 秒）。** 可从约第 30 秒观看语音打断，随后是替代回答和下一轮问答。双方声音和等待时间均按原速保留。[观看完整录像](assets/demos/musetalk-r8c-answer-interrupt-recover.mp4)

## 三版统一的组会用例

三版使用**完全相同的 WAV 文件**，不只是类似的文字：

1. 用“请用一句话介绍你自己。”预热，预热不放入展示片段。
2. 输入“请用一句话解释什么是人工智能。”，保留完整回答及等待。
3. 输入“请用三句话介绍做小组项目的步骤。”。
4. 回答声音开始约 1.2 秒后，说“请用一句话推荐一种早餐。”进行语音打断。
5. 新回答结束后，再问一次人工智能问题，展示恢复。

录下输入与输出声音、真实等待、残留旧声音／画面、姿态跳变及失败，维持原速并保留完整原片。复用的 r13 已覆盖此用例；**以上三版录像均已完成**。这是同输入的整套系统演示，各版音色、参考姿态、流程和 GPU 配置仍不同，不能单独归因渲染器的延迟差异。见[录制协议](docs/MEETING_DEMOS.zh-CN.md)。

## 如何运行

### 只使用本仓库运行 CPU 检查

```bash
git clone https://github.com/Chikit-WONG/fyp-realtime-avatar.git
cd fyp-realtime-avatar
conda env create -f environment-cpu.yml
conda activate fyp-avatar-cpu
python -B -m unittest discover -s tests -v
python -B tools/preflight.py --scope specification
```

这些命令运行接口测试和规格检查，不会启动 Demo 或申请 GPU。已有记录中的 CPU 套件通过 53 项；组员新机器上的安装仍需验证。

### 在已准备的 HPC3 环境运行历史 Demo

按 [HPC3 运行指南](docs/RUN_DEMOS.zh-CN.md)执行：选择准确冻结包 → 核对依赖和预算 → 浏览器校准 → 启动并监督 Slurm 作业 → 等待真实就绪 → 打开麦克风页 → 停止、确认 GPU 释放并结算。指南列出实际操作入口，区分旧作业与新启动。

- **r13：**运行包与隧道就绪后，打开 `http://127.0.0.1:18580/`，点 **开始对话**，允许麦克风后直接说话。回答时说话可测试打断。点 **结束** 结束对话；操作员还需停止 GPU 作业。
- **r6b：**历史体验隧道为 `http://127.0.0.1:18190/`。连接会话后点 **开启语音**，以当前作业访问回执为准。
- **R8c：**历史隧道为 `http://127.0.0.1:18224/`。开始会话后启用麦克风，以当前作业访问回执为准。

这些是本机隧道地址，不是常驻网站；对应作业和隧道运行时才能用。固定录音校准页是测试客户端，不是麦克风体验页。

## 可以选择音色吗？

**当前 r13 体验页面没有音色选择器。** 后端支持参考人声，但普通对话入口固定选择配置中的默认音色；随便给页面加参数并不能切换。已部署 r13 的 TTS 服务是 **VoxCPM2**，“chatterbox”目录名只是沿用的缓存命名，不能据此判断当前语音模型。

LiveAct r6b、MuseTalk R8c 使用固定的 **CosyVoice3** 参考音色。公开对照分支使用 **CosyVoice-300M-SFT**，服务可返回可用内置音色，当前生成配置选 `中文女`。后端可以配置，不等于用户页面已经有可用的音色菜单。

接下来在 r13 独立候选中加入少量可试听、有使用权限的音色，按会话固定选择。先用同一组句子比较自然度、读音、分句衔接、首声等待及打断。参考录音、语调和切句方式都可能造成机械感，目前尚不能认定具体原因。见[音色状态和计划](docs/VOICES.zh-CN.md)。

## 改进主线与 FYP

新增 [ELLSA2／Pika H3 Flex 调研](research/20261030-ellsa2-pika.zh-CN.md)：优先借鉴听／说动作连续性及交互评测，暂缓大型离线生成模型。

[团队计划](docs/TEAM_PLAN.zh-CN.md)明确以 **r13 为主要工程基线**：

1. 冻结 r13 和证据，补齐同用例展示录像。
2. 分别定位回答开始、回答结束、打断及恢复四处的跳变，结合播放／生成时间线判断。
3. 在独立新版中一次改一个机制，先检查旧帧取消、实际显示姿态接续和待机切换，再决定改法。
4. 单独对照音色自然度，连续性消融期间保持音色不变。
5. 先在 r13 验证，再迁移适用的原创改进到公开基线，保留失败及负结果。

FYP 贡献是自己的设计、实现、受控实验和分析。上游功能、预训练模型和 AI 辅助分别注明。好看的精选片段不能当作 benchmark。这次文档更新不代表完成了新的连续性或延迟优化。

## 简要项目介绍 PPT

[8页中文介绍（PPTX）](presentations/FYP-Realtime-Avatar-Introduction-ZH.pptx) · [PDF](presentations/FYP-Realtime-Avatar-Introduction-ZH.pdf)。包含可编辑的 r13 架构图，第5–6页已内嵌视频；用 PowerPoint 幻灯片放映，点击视频即可带声音播放，见[使用说明](presentations/README.zh-CN.md)。

## 仓库内容

- `demos/`：各版网关、生成端、网页及 HPC3 适配源码。
- `presentations/`：给老师看的简要介绍。
- `adapters/`、`services/`、`tools/`：本项目的公开分支接口及准备工具。
- `benchmark/`：共同用例、浏览器录像、测量定义和分析。
- `tests/`、`integration_tests/`：CPU 与框架契约检查。
- `assets/demos/`：已核对的片段、预览图和来源清单。
- `provenance/`：源码／模型／环境固定版本和上游声明，不存权重。
- `research/`：组件与评测调研，不表示全部已部署。
- `docs/`：证据、运行、音色及团队计划。

阅读[协作约定](CONTRIBUTING.zh-CN.md)、[验证记录](docs/VALIDATION.zh-CN.md)、[首次迁入](docs/FIRST_IMPORT.zh-CN.md)、[评测协议](benchmark/PROTOCOL.zh-CN.md)和[发布范围](provenance/RELEASE_BOUNDARY.zh-CN.md)。默认英文，主要文档可跳转中文。保留旧版、原始证据及负结果；下载放项目目录，测试或体验后及时释放 GPU。


814404 AV／AW阶段诊断完成，**连续性仍未验收**。AV正式1／2在原reserve门失败，只有正式3完整配对。AW仍停3.900秒、4帧未知；AV早插话跨代际源前进850ms。对应AW主机解码交换4.782秒，不能称纯DiT／VAE内核耗时。[完整审查](docs/R13_DECODE_OBSERVE.zh-CN.md) · [原速对照](assets/demos/r13-decode-observe-AV-AW-full.mp4) · [完整失败通话](assets/demos/r13-decode-observe-AV-pair-1-full.mp4)。GPU已释放，仅结算8.154元，101导出文件SHA通过；累计已结算加全部剩余预留422.516675元。像素布局／PreSTP无新预留，806963旧失败结论保留。


816064 AW／AX后端观察已审查，**连续性仍未验收**。12通完整、3对正式，但AW仍停5.933秒。AX有1085对后端trace，AW稀有4.597秒交换仍缺后端细分。[完整审查](docs/R13_BACKEND_OBSERVE.zh-CN.md) · [原速对照](assets/demos/r13-backend-observe-AW-AX-full.mp4) · [完整AW反例](assets/demos/r13-backend-observe-AW-pair-1-full.mp4)。GPU释放，仅结算6.84元，103导出SHA通过；已结算加全部剩余预留429.356675元，硬限500元。无新GPU预留或优化结论，814404及更早失败保留。


817515 AX／AY审查完成，**连续性仍未验收**。[最新完整动作打断demo：AY，2026年11月10日，85.45秒](assets/demos/r13-host-step-observe-AY-stress-early-full.mp4)保留双方声音、托下巴任务中途打断、早餐新回答、全部等待及0.9秒停顿。这是本轮选片，不证明总体最优。[完整审查](docs/R13_HOST_STEP_OBSERVE.zh-CN.md)。12通完整，25个整通事件；AY主步骤缺确切Slurm step仍未验证。AX1.436秒交换中colour主机跨度1.391秒，不是纯内核时间。GPU释放，仅结算7.136元，105SHA核验；累计加全部预留436.492675元／500元，无新GPU预留。


818315 AY／AZ **失败结果已完整审查，连续性仍未验收**。AZ因新增import位于`from __future__ import annotations`之前，服务启动失败；原提取体／AST资格漏掉整文件编译。AY六通完整，有7次整通间隔，最长2.150秒；AZ无录制，合法配对0。[失败与证据](docs/R13_COLOUR_OBSERVE.zh-CN.md)。GPU释放，只结算4.966元，76导出SHA核验；累计加全部预留441.458675元，原50元缓冲已恢复，计算余量8.541325元。下一优先事项是用户要求的真实男女声同文案试听。已交付817515完整demo继续保留，没有新部署或预留。


历史声音结果：[819398六段原声与S1反馈](docs/R13_VOICE_REFERENCE_RESULTS.zh-CN.md)。已结算0.472元；用户选S1为女声方向，播音腔及开头不稳/磁音感待改善，后续使用双手放身前的女性原图。尚未登记或完成完整数字人验收。


历史声音对照：[819892已完成，原S1与R1–R6完整对照](docs/R13_VOICE_REFINEMENT_RESULTS.zh-CN.md)。费用0.532元，R1/R2字节相同；听感改善待用户试听，未登记或替换数字人。


上次声音测试：[822300完成，24段六句完整对照](docs/R13_VOICE_MULTISENTENCE_RESULTS.zh-CN.md)。费用0.489334元，技术核验完成；用户已反馈：两参考方向T1–T5无明显磁音、T6有电流杂音感；描述对照尚未听审，后续T6已完成，见下方最新诊断；未选定或登记。


当前声音诊断：[822878完成，16段完整T6对照](docs/R13_VOICE_T6_DIAGNOSTIC_RESULTS.zh-CN.md)。费用0.395334元，GPU释放；技术审查完成，等待本次实际听感，尚未选声或登记。


当前声音任务：[S1/R5私有登记与五句试听](docs/R13_REGISTERED_AUDITION.zh-CN.md)。新完整CPU资格与空输出重试修复复核通过；尚无真实试听或新demo，原指定女图的双声动作/打断demo继续准备。
