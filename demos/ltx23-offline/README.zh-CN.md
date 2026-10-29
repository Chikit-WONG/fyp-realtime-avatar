# LTX-2.3 offline

[English](README.md) | 简体中文

离线音视频生成参考，不是实时对话。

## 从哪里改

ltx_* Python／Shell 工具用于源码、模型检查及配对生成。

## 运行依赖

公开 LTX-2.3、匹配的 Gemma 文本编码器及 LTX 源码／环境；历史成功试跑使用1张 H100。

权重、缓存、本地路径、参考人声和运行回执需按目标环境配置。不要原样执行历史 SBATCH：其中账号、路径、清单、CPU 证明和作业身份属于当时部署。建立新部署配置时保留检查。

## 核对和运行

在仓库根目录：

```bash
conda activate fyp-avatar-cpu
python -B tools/check_demo_sources.py --demo ltx23-offline
```

这是源码完整性检查，不跑模型。用独立 Conda 准备上述依赖，再按 [HPC3 运行流程](../../docs/RUN_DEMOS.zh-CN.md)完成 CPU 导入、本轮预算／作业绑定、GPU 身份检查、预热、网页验收和释放。新克隆并不等于一台已经装好模型的 GPU 服务器。

组员从新功能分支修改，保留源码清单作基线，在新候选中记录改动机制和同用例证据。见[现有质量限制及指标](../../docs/DEMO_EVIDENCE.zh-CN.md)。

## 依赖清单

[模型来源、固定版本及缺项](dependencies/model-sources.json)。
