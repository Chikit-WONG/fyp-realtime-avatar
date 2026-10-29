# MuseTalk R8c

[English](README.md) | 简体中文

历史轻量对照。R8c 沿用 R8b 应用，修正 GPU 环境变量传递。

## 从哪里改

app/r8_server.py、app/r8_engine.py、app/muse_core/、app/static/index.html；service.py、runtime_guard.py 保留部署安全检查。

## 运行依赖

2张 H100；MuseTalk 源码、权重、Whisper/VAE 和姿态预处理；共享 Qwen/Nemotron/CosyVoice3 服务。原依赖在 runtime-source-pins.json/runtime-model-pins.json。

权重、缓存、本地路径、参考人声和运行回执需按目标环境配置。不要原样执行历史 SBATCH：其中账号、路径、清单、CPU 证明和作业身份属于当时部署。建立新部署配置时保留检查。

## 核对和运行

在仓库根目录：

```bash
conda activate fyp-avatar-cpu
python -B tools/check_demo_sources.py --demo musetalk-r8c
```

这是源码完整性检查，不跑模型。用独立 Conda 准备上述依赖，再按 [HPC3 运行流程](../../docs/RUN_DEMOS.zh-CN.md)完成 CPU 导入、本轮预算／作业绑定、GPU 身份检查、预热、网页验收和释放。新克隆并不等于一台已经装好模型的 GPU 服务器。

组员从新功能分支修改，保留源码清单作基线，在新候选中记录改动机制和同用例证据。见[现有质量限制及指标](../../docs/DEMO_EVIDENCE.zh-CN.md)。

## 依赖清单

[模型来源、固定版本及缺项](dependencies/model-sources.json)。 [实际 Conda／包版本快照](dependencies/environment-snapshot.json)。同目录有环境创建起点和观测到的 pip 包版本；完整冷安装尚未验收。

本地配置起点：[runtime.env.example](runtime.env.example)。填入自己的路径与外部服务地址，不提交实际口令或参考人声。
