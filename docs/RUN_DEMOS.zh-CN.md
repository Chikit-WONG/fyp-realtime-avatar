# Demo 运行指南

[English](RUN_DEMOS.md) | 简体中文

区分三件事：播放已有录像、使用已开启的麦克风 Demo、申请 GPU 启动服务。打开本机网页不会自动申请 GPU。

## 1. 播放录像

打开 [assets/demos](../assets/demos/) 中的 MP4，无需模型、Conda、SSH 或 GPU。两段文件都包含输入语音与生成回答。

## 2. 使用已经开启的 HPC3 Demo

操作员应先提供当前作业核验过的地址和结束时间。历史默认映射为：

| 版本 | 隧道运行时的本机地址 | 操作 |
| --- | --- | --- |
| dh-engine r13 | `http://127.0.0.1:18580/` | 点 **开始对话**，允许麦克风，直接说话；它回答时说话可打断；**结束** 结束会话。 |
| LiveAct r6b | `http://127.0.0.1:18190/` | 连接／开始会话，再点 **开启语音**。 |
| MuseTalk R8c | `http://127.0.0.1:18224/` | 开始会话并启用麦克风；固定录音按钮属于另一种测试模式。 |

受控测试用耳机，并保持浏览器可见。本机地址拒绝连接通常表示对应作业／隧道没开；只看到海报不代表真实生成已就绪。不能把同一地址悄悄换成另一台服务器。

标注 **CPU校准／固定录音** 的页面用于可复现测试。“输入这段录音”发送固定语音，并不是启用真实麦克风。

## 3. 从仓库开始开发

实际源码已经在 [demos/](../demos/README.zh-CN.md)，无需向另一台机器索取应用代码。每版都有开发入口、依赖说明和来源锁定记录。

```bash
conda env create -f environment-cpu.yml
conda activate fyp-avatar-cpu
python -B tools/check_demo_sources.py
git switch -c feature/continuity-change
```

这一步核对源码，不启动模型。修改 r13 时从 `demos/dh-engine-r13/app/engine/`、`app/web/`、`app/third_party/liveact/` 入手；HPC3 适配在其 `hpc3/` 下。r6b 和 R8c 也有独立目录。

原服务器冻结运行目录仍用于复现和验收。模型、Conda、容器、获准使用的参考图／人声需要另行安装或配置。历史脚本保留原路径及严格作业身份检查；新机器不能照搬旧作业绑定。原运行环境的冷安装、缓存重建和新分配自助入口尚未完成独立验收，这与缺少源码是不同的问题。

## 4. 操作员新开一轮的流程

1. 获得准确运行包与依赖清单的使用权限，核验哈希及真实 CPU 导入。冻结应用保持不动，使用**新的运行／操作目录**。
2. 在共享的混合费率账本中创建这次预算和作业绑定，累计同时计入已花费用及所有暂挂预留。已终止作业不能恢复。
3. 申请／释放 GPU 暂挂前，验证网页扩展控制、真实音视频、录像保存、重连和前台绘制。不调用原生窗口接口。
4. 以暂挂方式提交，固定硬时限及 `--no-requeue`，核对精确作业。保留 HPC3 分配检查、GPU UUID 核验及原 Conda／容器流程。
5. 持续监督时才释放暂挂。短期拿不到资源就重新暂挂，确认没有分配 GPU，不留下无人监督、可能自行启动的作业。
6. 启动监督程序，等待模型预热和真实服务就绪，建立该作业专属隧道。实际声画验收后才开放上面的麦克风体验页。
7. 录像和事件保存到项目，停止准确作业，确认 Slurm 终态及队列为空，再结算实际时间，只关闭该作业隧道。

**目前缺项：**此 Git 克隆尚无经过审核的新开历史作业自助入口。旧操作员脚本绑定过往作业、预算预留和旧额度，不能把它们复制成 README 的“一键启动”，也不能关闭检查硬跑。新开／补录仍需操作员准备独立绑定。组员可以基于已入库源码修改；新部署仍需配置外部依赖及本轮作业。

### 在原操作电脑上的安全查询示例

PowerShell 中本地填写工作区位置，并使用已有 Conda Python：

```powershell
$FypWorkspace = Read-Host '已准备的 FYP 父工作区路径'
$FypPython = Join-Path $FypWorkspace 'environments/liveact-validation/python.exe'
$R13Operator = Join-Path $FypWorkspace 'deployment/dh-engine-r13-recording-20261028-r1/full_operator_r13.py'
& $FypPython -X utf8 -I -B $R13Operator budget
& $FypPython -X utf8 -I -B $R13Operator status
```

这里只查询旧绑定，不开新 Demo。这个包装对应的重复 r13 录屏作业已经取消，分配用时为零。不要调用旧 `submit-held`，也不要把 `release` 当成重启；新操作入口需要独立审核绑定和预算。旧 r6b／R8c 操作脚本也使用旧预算假设。

点网页结束、关标签页、关隧道，都**不一定释放 GPU**；要以 Slurm 终态和空队列回执为准。

## 5. 公开来源候选

公开分支是另一套运行环境，不等于从 Git 克隆重建历史 r13。依赖说明见 [PUBLIC_BASELINES](PUBLIC_BASELINES.zh-CN.md)。

独立 Linux 目录中的源码、模型和 Conda 环境全部安装好后，可生成命令／配置：

```bash
python -m tools.prepare_runtime --runtime-root /path/to/prepared-public-runtime --run-directory /path/to/prepared-public-runtime/runs/new-run
```

此命令只生成计划，不执行。登录节点不能跑推理。计划中的 GPU 位置还需与实际分配身份核验并受监督启动。完整公开三模型 GPU／网页验收尚待完成。
