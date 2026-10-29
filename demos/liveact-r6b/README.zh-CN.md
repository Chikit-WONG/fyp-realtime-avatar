# LiveAct r6b

[English](README.md) | 简体中文

历史对照；r8 是体验启动包装，不是另一个渲染器。

## 从哪里改

deployment/app.py、dialogue.py、session.py、continuity_splice.py、static/index.html；manual_gateway.py、renderer_bootstrap.py；support/ 保存固定版本的共享服务源码。

## 运行依赖

3张 H100；LiveAct 推理代码及权重、Qwen3.6-35B-A3B-FP8、Nemotron ASR、CosyVoice3、四个 Conda 环境及获准参考素材。runtime-source-pins.json 与 runtime-model-pins.json 记录原运行依赖。

权重、缓存、本地路径、参考人声和运行回执需按目标环境配置。不要原样执行历史 SBATCH：其中账号、路径、清单、CPU 证明和作业身份属于当时部署。建立新部署配置时保留检查。

## 核对和运行

在仓库根目录：

```bash
conda activate fyp-avatar-cpu
python -B tools/check_demo_sources.py --demo liveact-r6b
```

这是源码完整性检查，不跑模型。用独立 Conda 准备上述依赖，再按 [HPC3 运行流程](../../docs/RUN_DEMOS.zh-CN.md)完成 CPU 导入、本轮预算／作业绑定、GPU 身份检查、预热、网页验收和释放。新克隆并不等于一台已经装好模型的 GPU 服务器。

组员从新功能分支修改，保留源码清单作基线，在新候选中记录改动机制和同用例证据。见[现有质量限制及指标](../../docs/DEMO_EVIDENCE.zh-CN.md)。

## 依赖清单

[模型来源、固定版本及缺项](dependencies/model-sources.json)。 [实际 Conda／包版本快照](dependencies/environment-snapshot.json)。同目录有环境创建起点和观测到的 pip 包版本；完整冷安装尚未验收。

本地配置起点：[runtime.env.example](runtime.env.example)。填入自己的路径与外部服务地址，不提交实际口令或参考人声。
