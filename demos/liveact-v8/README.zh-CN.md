# LiveAct v8

[English](README.md) | 简体中文

早期 renderer-lab 基线，与 r6b 分开保存。

## 从哪里改

app.py、renderer_service.py、renderer_backends.py、idle_service.py、static/；patch_sources.py 与 patch_pose_conditioning.py 记录生成端适配。

## 运行依赖

历史脚本指定的 LiveAct 模型／源码、语音服务和容器。导入的是应用源码，不是打包的 Conda 安装目录。

权重、缓存、本地路径、参考人声和运行回执需按目标环境配置。不要原样执行历史 SBATCH：其中账号、路径、清单、CPU 证明和作业身份属于当时部署。建立新部署配置时保留检查。

## 核对和运行

在仓库根目录：

```bash
conda activate fyp-avatar-cpu
python -B tools/check_demo_sources.py --demo liveact-v8
```

这是源码完整性检查，不跑模型。用独立 Conda 准备上述依赖，再按 [HPC3 运行流程](../../docs/RUN_DEMOS.zh-CN.md)完成 CPU 导入、本轮预算／作业绑定、GPU 身份检查、预热、网页验收和释放。新克隆并不等于一台已经装好模型的 GPU 服务器。

组员从新功能分支修改，保留源码清单作基线，在新候选中记录改动机制和同用例证据。见[现有质量限制及指标](../../docs/DEMO_EVIDENCE.zh-CN.md)。
