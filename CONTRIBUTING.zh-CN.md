# 团队协作约定

[English](CONTRIBUTING.md) | 简体中文

仓库采用 Private 可见性，由用户手动创建并克隆。旧 Demo、运行环境和模型权重保留在仓库之外。

## 一项任务、一条分支、一个 PR

1. 用 Issue 说明问题、负责人与验收条件。实验任务写明变量、固定条件及费用范围。
2. 从 main 创建工作分支，例如 `feature/liveact-adapter`、`fix/interruption-queue`、`experiment/buffer-ablation` 或 `docs/evaluation`。
3. PR 说明改了什么、为什么、如何验证以及仍未解决的问题，附对应 Issue 和实验编号。
4. 由另一名组员复核后合并。不要强推共享分支或覆盖别人的工作。

以上是协作约定，尚未在 GitHub 配置强制分支保护或必需审批。

## 开发与运行

- 使用 Conda，独立保存 CPU、语音与各渲染器环境。固定依赖见 `provenance/environment-locks/linux-py311/`；Linux 锁文件不能直接当作 Windows 环境保证。
- 先在合适的 CPU 环境运行 `python -B -m unittest discover -s tests -v` 和 `python -B tools/preflight.py --scope specification`。
- 环境缺失、跳过测试、CPU 通过、GPU 通过分别报告。CPU 通过不等于 Demo 已验收。
- GitHub 工作流和普通测试不得自动申请 GPU。远程实验应使用已审核、绑定预算和明确归属的启动流程。
- 不把此协作仓库当成已经具备完整 HPC 一键部署的发行版；部署接口仍需整理和验证。

## 实验与个人贡献

- 记录输入和模型哈希、代码版本、硬件、配置、种子、原始指标和失败情况。
- 将预热、试跑、正式测试和人工展示分开。没有测到的数值不填零，不根据服务端首包推断总体延迟。
- 保留每个人的设计、代码、实验和分析记录，明确上游贡献、共享贡献与 AI 辅助内容。
- 大录像、权重、环境包放在授权的项目存储中；仓库记录它们的版本、校验值及受控获取方法。

## 首批内容边界

遵循[首次迁入范围](docs/FIRST_IMPORT.zh-CN.md)和[发布范围](provenance/RELEASE_BOUNDARY.zh-CN.md)。
私有仓库也有成员访问范围；新增受限来源代码、未公开权重或人声/人物素材前，先确认可分享给这些成员。
不得提交账号口令、token、私钥、聊天导出、实际 SSH 配置或未脱敏日志。
