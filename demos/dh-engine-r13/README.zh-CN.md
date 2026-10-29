# dh-engine r13

[English](README.md) | 简体中文

HPC3 FP8 + SDPA 工程主基线。

## 从哪里改

app/engine/：对话、轮次及播放；app/web/：网页；app/server/：语音服务；app/third_party/liveact/：生成与流式处理；hpc3/：GPU 身份、端口和已用配置。

## 运行依赖

3张 H100；独立 engine、LiveAct、LLM、VoxCPM Conda 环境；匹配的 LiveAct/Wan/Gemma、ASR/EOT、Qwen、VoxCPM2 权重；TURN／媒体工具及本地配置的获准参考图、人声。

权重、缓存、本地路径、参考人声和运行回执需按目标环境配置。不要原样执行历史 SBATCH：其中账号、路径、清单、CPU 证明和作业身份属于当时部署。建立新部署配置时保留检查。

## 核对和运行

在仓库根目录：

```bash
conda activate fyp-avatar-cpu
python -B tools/check_demo_sources.py --demo dh-engine-r13
```

这是源码完整性检查，不跑模型。用独立 Conda 准备上述依赖，再按 [HPC3 运行流程](../../docs/RUN_DEMOS.zh-CN.md)完成 CPU 导入、本轮预算／作业绑定、GPU 身份检查、预热、网页验收和释放。新克隆并不等于一台已经装好模型的 GPU 服务器。

组员从新功能分支修改，保留源码清单作基线，在新候选中记录改动机制和同用例证据。见[现有质量限制及指标](../../docs/DEMO_EVIDENCE.zh-CN.md)。

## 依赖清单

[模型来源、固定版本及缺项](dependencies/model-sources.json)。 [实际 Conda／包版本快照](dependencies/environment-snapshot.json)。同目录有环境创建起点和观测到的 pip 包版本；完整冷安装尚未验收。
