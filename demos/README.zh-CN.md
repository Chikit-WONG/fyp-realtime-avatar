# 可编辑的 Demo 源码

[English](README.md) | 简体中文

这里保存供组员开发的实际版本源码，不只是启动链接或展示录像。原服务器上的旧部署保持不变。请从基线新建功能分支，把新实验及结果与基线分开。

| 版本 | 源码与开发入口 | 状态 |
| --- | --- | --- |
| **dh-engine r13** | [网关、网页、对话与生成端源码](dh-engine-r13/README.zh-CN.md) | 改进主线，HPC3 FP8 + SDPA 配置 |
| r13 + 2倍超分 | [独立 A/B 控制器和配置](dh-engine-r13-sr2/README.zh-CN.md) | 复用 r13 核心；画质、延迟对照待完成 |
| LiveAct r6b | [对话、会话、连续性与网页](liveact-r6b/README.zh-CN.md) | 历史三卡对照；r8 是后来的体验启动包装 |
| LiveAct v8 | [早期 renderer-lab 应用及补丁](liveact-v8/README.zh-CN.md) | 保留的早期基线 |
| MuseTalk R8c | [服务、渲染适配与网页](musetalk-r8c/README.zh-CN.md) | 历史两卡对照；应用代码沿用 R8b |
| 公开版 LiveAct / FlashHead Lite / MuseTalk | [公开方案说明](../docs/PUBLIC_BASELINES.zh-CN.md)；适配器和共享服务在仓库根目录 | 公开依赖固定版本，完整 GPU 验收待完成 |
| LTX-2.3 | [离线验证和生成工具](ltx23-offline/README.zh-CN.md) | 离线画质参考，不是实时对话 Demo |

## 组员如何开始修改

```bash
conda env create -f environment-cpu.yml
conda activate fyp-avatar-cpu
python -B tools/check_demo_sources.py
git switch -c feature/your-change
```

哈希检查用于核对导入的原始基线，不启动 GPU。有意修改源码后哈希会变化，应在新候选版本记录修改，不要为了消除提示而覆盖历史锁定记录。

r13 跳变改进主要从 `app/engine/`、`app/web/` 和 `app/third_party/liveact/liveact_experiments/` 入手。音色工作从网关中的 TTS 客户端和后端模块入手。保留上游署名；仓库不会把依赖统一重新授权。

## 仓库里包含什么

包含可编辑的 Python/JavaScript/CUDA 源码、网页、源码测试、配置示例、依赖要求及 HPC3 接入参考。[source-manifest.json](source-manifest.json) 逐项记录导入文件及哈希，r13 包含实际运行时挂载的 SDPA 实现。

模型权重、Conda 安装目录、编译缓存、私人参考音频、口令、会话凭据和运行产物不提交。按固定来源另行准备权重，并在本地配置获准使用的参考素材。这些是运行依赖，不是应用源码缺失。

历史 HPC 脚本为保留审计依据，仍有原部署路径和严格身份检查，**不是可移植的一键安装器**，旧作业回执也不能复用。[运行说明](../docs/RUN_DEMOS.zh-CN.md) 区分源码开发、依赖准备和受监督的 GPU 启动。源码迁入完成不代表新机器已经通过 GPU 或浏览器验收。

本次按项目负责人的要求放入私有团队仓库；保留来源、版权和模型记录。将来公开发布时仍需另行核对依赖与媒体授权。
