# FYP Realtime Avatar

[English](README.md) | 简体中文

用于实时交互数字人可复现评测与打断恢复优化的研究原型。

这是团队的私有协作仓库，包含本项目编写的接口、评测工具及固定版本的公开依赖记录。模型权重、实际运行环境、凭据和原始录像另行存放。完整模型交互仍待验收。

## 从这里开始

先阅读[团队计划](docs/TEAM_PLAN.zh-CN.md)、[协作约定](CONTRIBUTING.zh-CN.md)、[评测协议](benchmark/PROTOCOL.zh-CN.md)、[验证记录](docs/VALIDATION.zh-CN.md)、[首次迁入范围](docs/FIRST_IMPORT.zh-CN.md)和[发布范围](provenance/RELEASE_BOUNDARY.zh-CN.md)。

仓库所有者已创建并克隆私有仓库 [Chikit-WONG/fyp-realtime-avatar](https://github.com/Chikit-WONG/fyp-realtime-avatar)。首批文件来自独立准备目录。已有 Demo 和操作记录保留在原位置，其他组员稍后加入。

## 研究问题

能否用不依赖具体视频渲染模型的交互策略，缩短打断后的停止和恢复时间，同时不增加误打断、音视频不连续、正常回答延迟或 GPU 费用？

建议毕业设计题目：**面向实时交互数字人的端到端评测与打断恢复优化**。

预期贡献包括可复现的测量工具、依据问题诊断实现的系统改进，以及跨渲染器的受控实验。已有模型和框架功能分别注明来源；部署本身不作为新算法。独立设计、实现、可靠实验和有证据的分析，比部署数量更重要。评测协议要构成贡献，也需要说明它补充了什么相关缺口，并验证测量可靠性。项目类别和最终范围由导师及课程确认，不承诺分数。

## 当前状态——2026-10-28

- 迁入后的仓库已通过 **53 项 CPU 单元／回环测试及规格预检查**。实际环境和限制见[验证记录](docs/VALIDATION.zh-CN.md)。
- 另一次更早的集成记录包含 66 项 CPU 检查，覆盖 PCM 服务、LiveAct 接口、取消归属、HTTP 超时及框架契约。最小环境中跳过的 3 项已有单独后续检查记录。这些都不是 GPU 验收结果。
- 浏览器的 CPU 音视频传输、双录像和重连校准已通过；此前的浏览器连接问题已在校准中解决。三模型 GPU 测试、生成画质、完整对话和端到端性能仍未验收。
- **75 个公开模型文件、87.04 GB 已在 HPC2 下载并校验，再传入 HPC3。** 六套独立 Conda 环境也已迁移。首批模型、源码和环境传输包含 83 个文件、共 112.50 GB；后续公开 VAE、注意力编译依赖和 WebRTC 中继组件另有记录。
- 固定版本的 WebUI 已通过类型检查和生产构建。LiveAct 处理器注册、有界传输、流式重采样、CPU 语音检测及 SmartTurn 合成输入兼容性检查已通过。真实生成和 GPU 内核仍需验收。
- 正式样本尚未冻结。[试跑定义](benchmark/pilot-plan.json)固定了共同语音链路、输入、帧率和测量方法。作业身份、预算及临时服务信息保存在仓库之外的本机操作记录中。

评测客户端支持通过 WebRTC 输入固定语音、合成摄像头场景、语音打断及恢复。它分别保存带时间线的对照录像和原尺寸解码输出录像；后者用于画质核查，不能代替实际呈现计时。目前尚无正式模型性能结果。

## 候选系统与共同链路

三个画面主对照候选是官方 **LiveAct**、**FlashHead Lite** 和 **MuseTalk 1.5**。它们尚不是三个已通过交互验收的 Demo。

- 框架：固定版本的 HumanAIGC-Engineering/OpenAvatarChat，保留其已有 FlashHead 和 MuseTalk 处理器。
- LiveAct：本项目编写的接口保留上游双卡推理、21/32 帧分块及音频上下文，增加有界传输、按轮次取消和独立控制线程。
- 语音：Silero VAD、SenseVoiceSmall、Smart Turn v3.1，以及 CosyVoice-300M-SFT 的内置音色。
- 语言与摄像头内容理解：Qwen2.5-VL-7B-Instruct，通过本地 OpenAI 兼容接口调用。
- 人物：[合成参考图](assets/generated/neutral-front-avatar-v1.png)为本项目生成，提示词和内容哈希保存在同目录。MuseTalk 接收图片目录，FlashHead 使用同一张图。

上游默认配置使用云端 API。本候选版本改用独立的本地 Conda 服务，并记录这些接入差异；它不是原封不动的默认云端 Demo。

在兼容条件下，共享语音链路、音色、传输、客户端和输入，并记录硬件与控制条件差异。嘴型和外观在共同脸部区域比较；生成的身体动作与 MuseTalk 保留的来源视频动作分别报告。跨渲染器结果属于系统比较，不是纯模型消融。模型 FPS 或公开的 TTS 首包延迟不能当作浏览器或物理端到端延迟。

## 执行计划

1. **验收公开来源基线。** 复用 OAC、OpenSpline 和 Mynah 中相关的公开接口与取消机制，验收独立 LiveAct 接口。额外头像、原生双工及 3D 方案保留为研究候选，不默认增加部署组。
2. **测量并定位问题。** 同时采用完整系统比较和共享语音链路比较；借鉴 Anam 等公开评测时，保留其来源和样本边界。核对 StreamEval、HumDial-FDBench 的适用子集。测正常说话、打断、附和、背景说话、句中停顿、摄像头问答和持续会话；补充回声、网络抖动、重连及浏览器后台绘制条件。检查改口后的任务理解、未播放内容是否被误记，以及显示帧的帧龄。自动裁判需要人工抽检校准。
3. **实现一项主要改进。** 根据基线证据，从媒体队列同步取消、可撤销的提前暂停或动态缓冲中选择方向。引用已有上游功能，集成修复不自动等于新算法。
4. **做消融与迁移检查。** 三个候选使用共同场景；先在一个系统上深入消融，再迁移选定策略。更换语音架构、渲染器和画质设置分别比较。
5. **交付可复现证据。** 提供测量工具、原创脚本和可使用的输入、固定配置、原始记录、配对统计、对比录像、贡献说明和报告。保留无效及尚无定论的结果。

[研究目录](research/20261027-open-avatar-landscape.json)包含 12 个模块的 131 项资源，其中包括组件、数据集和未发布项目，并不代表 131 个可运行的 Demo。[第六轮复核](research/20261027-omissions-review.round6.json)规定何时重开定向调研：候选无法运行、测量发现新瓶颈、新证据改变算力与画质取舍，或导师调整范围。MiniCPM-o 4.5、Lychee-FD、Realtime-Venus、LeapTalk、Avatar-Forever 和 Ditto/LAM 保留为筛选选项。XTurnix 是中文文字轮次备选，权重和许可仍需核实，总体延迟必须包含 ASR 等待。

OAC 在队列为空时存在静态参考图回退路径。目前这是待测假设，不是已确认原因或已完成修复。正式音视频输入尚未录制；环境准备和 CPU 检查不能证明延迟或画质改善。

## 测量边界

[评测协议](benchmark/PROTOCOL.zh-CN.md)借鉴已有工作；若改变官方场景、重复次数、评分或观测端点，应称为 FYP 派生协议，不称为官方 benchmark 分数。

浏览器实际呈现、解码输出回调、服务端首包和物理播放分开报告。保留失败、超时和不确定结果。τ-Voice 等模拟时钟不能代替浏览器端到端测量。开发脚本和合成单元测试轨迹不是实验结果。使用独立测试集前冻结设置，报告成功样本延迟的同时报告失败率。

## 依赖与许可记录

[源码锁](provenance/sources.lock.json)、模型锁及 [Linux 依赖锁](provenance/environment-locks/linux-py311)记录当前选定实现，不代表最低算力要求或最优配置。记录包含六套 Conda 基础包导出及 SHA256，以及 pip 依赖锁。

LiveAct 环境移除了额外安装、并非必需且与 FlashAttention 冲突的 `xformers`。官方注意力模块和 `xfuser` 已通过 CPU 导入检查，没有绕过版本检查。SageAttention 使用公开 CUDA 工具链为 SM90 编译，编译时未占 GPU。固定版本 LightX2V VAE wheel 做了已记录的纯打包导入修正，详见[环境调整](provenance/environment-adjustments.json)及[运行补充依赖](provenance/liveact-runtime-extras.lock.json)。历史环境压缩包早于这些改动。保留的 `pip check` 警告涉及四项未使用的完整 LightX2V 依赖和 Decord wheel 标签。选定 VAE／注意力导入通过，但完整引擎安装和 GPU 推理仍未验收。

CosyVoice SFT 原生输出 22.05 kHz PCM，接口持续转换为固定 RTC 路径的 24 kHz 播放采样率。已有 FlashHead／MuseTalk 配置使用 25 FPS 和相同的 24 kHz 音频。这是接入要求，不是已测加速。两个 Transformers 版本在三项确定性 CPU 用例中产生相同的 SmartTurn 特征和 ONNX 输出。MuseTalk 仍使用 4.44.2，低于 SmartTurn 声明的 >=4.48，自然语音验收尚未完成。`USE_TF=0` 和 `USE_TORCH=1` 用于避开未使用的 TensorFlow 导入路径。

模型可下载不代表统一授权。FlashHead Lite 使用的确切 VAE 适用已归档的 LTX 0.9 RAIL-M 条款，含学术／研究限制；SenseVoice 权重适用自定义 FunASR Model License。辅助人脸模型仍需发布核查。[LiveAct 源码](provenance/liveact-source-candidate.json)单独跟踪，因为检查的提交中没有找到根目录代码 LICENSE，不能将权重许可自动套用到源码。保留全部上游声明，公开范围仍受项目权属及相应授权约束。

## CPU 快速开始

此配方用于 `tests/` 中的单元测试，不安装 PyTorch、数字人模型、GPU 驱动或完整推理环境。各组员机器上的安装仍需验证。

在仓库根目录执行：

```text
conda env create -f environment-cpu.yml
conda activate fyp-avatar-cpu
python -B -m unittest discover -s tests -v
python -B tools/preflight.py --scope specification
```

规格检查可以通过，同时仍列出缺失的运行证据。完整就绪检查 `python -B tools/preflight.py` 在缺少模型及验收回执的新克隆目录中预期会失败。它不会申请 GPU 或启动服务。完整推理环境及下载步骤另见 `provenance/` 和 `tools/`。

分析经过独立标注并关联证据的 JSONL 记录：

```text
python -B benchmark/analyze.py recordings/formal.jsonl --output outputs/summary.json
python -B benchmark/analyze.py recordings/formal.jsonl --output outputs/paired.json --baseline baseline --candidate method-a --metric interrupt_video_stop_ms
```

配对命令要求明确的 `repeat_id`、相同控制条件和测量口径。失败、缺失及未匹配的配对仍保留在输出中。延迟估计只针对完整成功配对，必须结合失败率及误打断率解读。`formal` 标签不能证明录像实际采集过。`benchmark/cases.dev.jsonl` 中最初的 12 个开发脚本尚无对应录音／录像，不属于独立正式测试结果。

下载、环境和录像放在项目目录内。依赖及权重从固定版本的官方来源获取。发布时使用明确审核的文件清单，不能只依靠 `.gitignore`。分别记录上游代码、预训练模型、评测借鉴、AI 辅助及每位学生经过验证的贡献。
