# FYP Realtime Avatar

Research prototype: reproducible evaluation and interruption recovery for real-time conversational avatars.

Private team workspace for an FYP on real-time conversational avatars. This repository contains project-authored interfaces, evaluation tools and pinned public-source dependency records. Company server snapshots, private weights, voice references, company portraits, credentials and old deployment history are not included. Complete interactive model acceptance is still pending.

## 团队协作（2026-10-28）

仓库：[Chikit-WONG/fyp-realtime-avatar](https://github.com/Chikit-WONG/fyp-realtime-avatar)，由用户创建为 **Private** 并克隆。首批代码来自独立准备目录；其他 Demo、环境、模型和运行记录保留在原位置。组员稍后加入。

[下一步计划与分工建议](docs/TEAM_PLAN.md)、[协作约定](CONTRIBUTING.md)和[首次迁入范围](docs/FIRST_IMPORT.md)说明工作顺序、贡献记录和文件边界。新成员先阅读这些文档，再运行下面的 CPU 检查。仓库不包含实际 Conda 环境或模型权重。

首次迁入已在本机 Conda 环境通过 **53 项 CPU 单元/回环传输测试**及配置规格检查；范围和环境差异见[验证记录](docs/VALIDATION.md)。这些结果不代表三模型推理或延迟已经验收。

截至 2026-10-28 的归档记录：网页扩展的 CPU 音视频、双录像和重连校准已通过；三模型 GPU 试跑仍待运行。模型画质、完整对话和端到端性能尚未验收。具体作业、预算和临时服务信息继续保存在仓库之外的本机操作记录中。

## FYP 主线（2026-10-27）

最新阶段（2026-10-28）：**75 个公开模型文件、87.04 GB 已在 HPC2 下载并校验，随后全部传入 HPC3；六套独立 Conda 环境已迁移。** 首批模型、源码和环境包共 83 个传输文件、112.50 GB，均通过内容校验；随后补充的公开 VAE、注意力编译依赖和 WebRTC 中继组件另有记录。固定版本 WebUI 已完成类型检查和生产构建。原创 PCM 服务、LiveAct 接口、取消归属、HTTP 超时和框架契约共 66 项 CPU 测试通过；最小环境跳过的 3 项已有另行检查记录。完整模型推理、网页声画和端到端延迟尚未验收。

[研究目录](research/20261027-open-avatar-landscape.json)保留131项资源、12个模块；范围收尾条件见[第六轮复核](research/20261027-omissions-review.round6.json)。目录包含组件、数据及未发布观察项，不是131个可运行Demo。

固定 OpenAvatarChat 自带 FlashHead/MuseTalk 接口；本项目已编写官方 LiveAct 的独立接口，保留其双卡推理、21/32 帧分块及音频上下文，增加有界传输、按轮次取消和独立控制线程。三组处理器注册及 CPU 契约检查通过，但 LiveAct 的真实生成和 GPU 内核尚未验收，不能称为已跑通的 Demo。三组公开权重已下载并锁定；流式重采样、CPU 语音检测及 SmartTurn 合成输入兼容性检查通过。正式样本尚未冻结。

[三组试跑定义](benchmark/pilot-plan.json)固定共同语音链路、输入、帧率和测量方法。统一网页支持 WebRTC 录音输入、合成摄像头场景、语音打断和恢复，同时保存带时间线的对照录像及原始尺寸的解码输出录像。后者用于画质检查，不能代替屏幕呈现计时。浏览器连接问题已在后续 CPU 校准中解决；三模型正式性能数据尚未产生。

画质比较区分共同脸部区域、生成身体动作和来源视频动作；OAC源码存在队列空时静态参考图回退路径，目前只是待测假设，未运行或修复。XTurnix提供中文文字轮次备选，但总体时延必须包含ASR等待，权重文件与许可仍需核实。

接下来只做与接入瓶颈直接相关的定向核查。出现主候选不可运行、实测新瓶颈、明确改变资源/质量取舍的新证据或导师改范围时，才重开相应调研；不承诺全球无遗漏。本阶段已经安装独立环境并下载公开权重，尚无付费 API 或 GPU 推理；旧 Demo、旧作业和自动任务未改动。

建议题目：**面向实时交互数字人的端到端评测与打断恢复优化**。

核心问题：用户说完后多久能听到并看到回答？用户打断时，旧声音和旧画面多久真正停止？新回答是否能自然接上？降低这些延迟时，会不会增加误打断、卡顿、画面跳变或显卡成本？

按以下顺序执行，旧版只作为保留的历史成果：

1. **先核对现成系统，再建立公开可复现基线。** 优先复用OAC、OpenSpline、Mynah已经公开的接口和取消机制。LiveAct、FlashHead Lite、MuseTalk保留为三个画面主对照候选，尽量共享ASR、LLM、TTS、音色、传输和测试环境；OAC没有现成LiveAct处理器，需独立公开适配。额外头像、原生双工和3D方案保留为资料候选，只在基线暴露对应问题时选择专项，不默认增加部署组。公司运行版本不进入公开项目。
2. **先评测定位。** 借鉴Anam公开的整机和共享语音链路两类比较，保留厂商来源及样本边界。 核对StreamEval及HumDial-FDBench的小型适用子集；改变官方场景、重复数、评分或观测端点后，明确标为FYP派生协议。用同一组语音和视觉输入，测正常对话、真实打断、附和、背景说话、句中停顿和长期稳定；补耳机/扬声器回声、网络抖动、重连、后台绘制条件。保留失败、超时和不确定结果。浏览器首帧、接收回调、服务端首包和物理播放分开，裁判判断需人工抽检校准。新增少量改口后任务是否答对、未播放内容是否误记、画面帧龄等检查；τ-Voice模拟时钟不得替代浏览器端到端测量。
3. **实现一个主要改进。** 在媒体队列同步取消、可撤销的提前暂停、动态播放缓冲中，根据基线证据选择一个主要方向。已经存在于上游的功能要引用；集成修复不冒充新算法。
4. **消融并检查可迁移性。** 三个入选主对照都测统一场景；在一个系统上做深入消融，再把最终策略迁移到其他系统。更换语音架构、人物模型和画质设置的比较分别报告，不能同时改变后混称单项优化。
5. **形成可答辩成果。** 交付测量工具、原创测试脚本及有权公开的输入、固定配置、原始记录、配对统计、对比录像、贡献说明和论文。若某项改进无效，解释原因、适用边界和代价。

这条路线的评分依据是独立设计和实现、严谨实验、可靠基线与有证据的分析；不是部署数量或演示精美程度。Benchmark 本身也可以构成贡献，但需要证明现有评测遗漏了什么，并验证测量的可靠性，而不只是收集排行榜数字。项目类别和最终研究范围应在下一次组会与导师确认；不承诺分数。

正式输入尚未录制。环境下载和 CPU 测试不等于整机验收，不能据此声称延迟或画质已有改善。

## Research question

Can a renderer-independent interaction policy reduce the time to stop and recover after an interruption, without increasing false interruptions, audiovisual discontinuities, or ordinary response latency?

The intended engineering contribution combines a reproducible measurement harness, a diagnosed system improvement, and controlled evaluation across renderers. Deploying existing models alone is not claimed as a new model or algorithm.

## Candidate systems

Proposed renderer baselines: official LiveAct, FlashHead Lite, and MuseTalk. None is a newly accepted interactive system in this directory. Existing OpenAvatarChat preparation is retained; final speech/framework selection is under review following the broader survey.

Use the same speech stack, voice, transport, client and inputs where compatible. Record hardware allocation and conditioning differences. MiniCPM-o 4.5, Lychee-FD or Realtime-Venus plus a common renderer would be a separate architecture comparison. LeapTalk, Avatar-Forever, Ditto/LAM and other alternatives are screening options, not extra committed deployments. Cross-renderer results are system comparisons, not pure model ablations. Model FPS and published TTS first-byte latency must not be relabelled as browser or physical end-to-end delay.

## Selected integration and dependency records

The source/model locks and [Linux dependency locks](provenance/environment-locks/linux-py311) document the selected first implementation. They are not a claim that these are the best possible choices. Change the shared speech stack only when qualification or measured evidence justifies a separate controlled comparison.

The locks include six Conda base-package exports with SHA256 hashes as well as pip dependency locks. The LiveAct environment needed removal of an unnecessary added `xformers` package, which conflicted with FlashAttention. The official attention module and `xfuser` pass CPU import checks without a version-check bypass. Subsequently SageAttention was built for SM90 using the public CUDA toolkit without a GPU, and a pinned compatible LightX2V VAE wheel was installed with a documented packaging-only import correction. See [environment adjustments](provenance/environment-adjustments.json) and [extra source/wheel locks](provenance/liveact-runtime-extras.lock.json). The historical packed environment predates these changes. The retained `pip check` warnings cover four unused full-LightX2V engine dependencies and Decord's wheel tag; this is not a clean full-engine install. Selected actual VAE/attention imports pass, but GPU inference remains unqualified.

- Framework: HumanAIGC-Engineering/OpenAvatarChat, pinned commit recorded in `provenance/sources.lock.json`.
- Renderer: pinned official SoulX-FlashHead submodule; Lite DiT and LTX VAE checkpoints are separately licensed.
- Speech: Silero VAD, SenseVoiceSmall, Smart Turn v3.1, and CosyVoice-300M-SFT's built-in speaker. No company reference recording is required.
- Language and camera grounding: Qwen2.5-VL-7B-Instruct, local OpenAI-compatible endpoint.
- The stock configuration uses cloud APIs. This candidate requires separate local Conda services and documents those integration differences; it is not advertised as an unchanged stock cloud Demo.

Model availability is not a blanket license. In particular, the exact FlashHead Lite VAE uses the archived LTX 0.9 RAIL-M license with an academic/research restriction, and SenseVoice weights use the custom FunASR Model License. Auxiliary pretrained face models still need release review. Official LiveAct source is tracked [separately](provenance/liveact-source-candidate.json) because a root code LICENSE was not found at the inspected commit; its model license is not assigned to its source. Dependency notices remain in force. Publication of project-authored work remains subject to applicable university/company IP arrangements.

The SFT speech service emits native 22.05 kHz PCM. The public adapter converts it continuously to 24 kHz because the pinned RTC implementation plays at that fixed rate. Both renderer configurations use 25 FPS and the same 24 kHz audio; conversion is an integration requirement, not an experimental latency improvement. The two Transformers versions produced identical features and SmartTurn ONNX outputs on three deterministic CPU cases. MuseTalk still uses 4.44.2, below SmartTurn's declared >=4.48; natural-speech qualification remains required. The selected PyTorch runtime sets `USE_TF=0` and `USE_TORCH=1` to avoid an unused TensorFlow import path. This is an environment fix, not a measured response-latency improvement.

The reference portrait in `assets/generated/neutral-front-avatar-v1.png` was generated for this project; its generation prompt and content hash are recorded beside it. MuseTalk receives an image directory, while FlashHead receives the same image. Static source-body motion and generated body motion must be distinguished in the quality report.

## Reproduction and status

The `tools` and `tests` directories contain CPU-only provenance and measurement tooling. The source lock, model lock, environment recipes and resolved configuration must pass their individual checks before any GPU run. A successful CPU check is not evidence of functional avatar inference or reduced latency.

The experiment definition is in `benchmark/protocol.json`; the human-readable plan is `benchmark/PROTOCOL.md`. Unit-test traces are synthetic and explicitly excluded from performance summaries. No model measurement has been fabricated.

All runtime downloads, environments, and recordings go under project directories. Dependencies and weights are fetched from their official repositories at fixed revisions. A public release must use an explicit file allowlist; `.gitignore` alone is not a publication audit.

## Safe local checks

Create a small CPU-only Conda environment from the recipe below. It does not install the avatar models, PyTorch, GPU drivers or full inference environments. The recipe is intended for the unit tests in `tests/`; platform-specific installation still needs verification on each teammate's machine.

```text
conda env create -f environment-cpu.yml
conda activate fyp-avatar-cpu
```

From the repository root:

```text
python -B -m unittest discover -s tests -v
python -B tools/preflight.py --scope specification
```

The specification check can pass while listing missing runtime evidence. For a complete deployment readiness check, run `python -B tools/preflight.py`; it is expected to fail on a fresh clone without models and acceptance receipts. It never requests GPUs or starts a service. Full inference environments and source/model downloads are separate steps recorded under `provenance/` and `tools/`.

To analyze independently annotated, evidence-linked JSONL recordings:

```text
python -B benchmark/analyze.py recordings/formal.jsonl --output outputs/summary.json
python -B benchmark/analyze.py recordings/formal.jsonl --output outputs/paired.json --baseline baseline --candidate method-a --metric interrupt_video_stop_ms
```

The second command performs a within-renderer paired ablation. It requires an explicit `repeat_id`, equal controls and the same measurement level. Failed, missing and unmatched pairs remain in the output. Its latency estimate is conditional on complete successful pairs and must be read alongside failure and false-interruption rates. A file labelled `formal` is a researcher assertion, not proof that a recording was genuinely collected.

The initial 12 development scenario scripts in `benchmark/cases.dev.jsonl` have no audio/video recordings yet and are not the held-out formal test set. They must not be counted as 12 experimental results.

## Academic reporting

Record external code, pretrained models, benchmark inspiration, AI-assisted work and the student's verified contributions separately. Preserve negative and inconclusive results. Use development scenarios to tune the policy; freeze settings before held-out evaluation. Report failures as well as latency among successful trials.
