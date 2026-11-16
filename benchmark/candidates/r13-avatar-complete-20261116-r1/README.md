# S1/R5 完整数字人候选

S1、R5 的 15 段原声试听已经交付。用户反馈两种音色自然、发音完整、没有明显杂音；保留两种，不代选最终音色。此前 403 与 472 文件发布已经完成。

这批新增完整运行控制器、录制调度与生命周期保护，将已登记声音直接恢复，组合已验证的页面换图/换音色功能。**当前只完成 CPU 资格和源码冻结，尚未启动新的 GPU 作业、渲染指定形象或录制完整 demo。**

- [CPU 范围及替身边界](semantic-qualification.json)：904 个绑定文件、718 个 Python 整模块；19 类资格。保留全部初次失败和诊断，未把多轮结果相加。
- [独立审核](independent-final-audit.json)、[原始 CPU 源快照](full-source-manifest.json)、[单独执行冻结](execution-freeze-manifest.json)、[HPC 同步回执](qualification-uploaded.json)。源快照的 execution_frozen=false 原字节未改。
- [五场景计划](demo-scenario-plan.json)：S1/R5 各直接问答、旧声中打断、完整动作、动作中停止、动作中打断后新问答。全部使用黑裙双手身前原图；另两次页面检查验证选择/上传图片。保留原速双向声音、所有等待、卡顿与失败。
- [费用方案](cost-proposal-current.json)：新一次 3 H100、最多120分钟，最高14.40元；550计算额度与50非计算缓冲分开。启动前再核实时账本。
- 页面在 GPU 服务运行时可以选形象和音色、上传参考图，并在结束当前会话后更换。离线录屏页不运行数字人模型；本次发布也不代表常驻服务已经上线。
- [未随 Git 重传的资源](source-bindings-omitted.json)：原图片、音频和现有厂商二进制仅保留精确 SHA 绑定；16份私有声音输入留在 HPC3。新 Git 包没有媒体文件。

必须先取得这批包的私有 main 发布授权，再按新资格、实时预算、独立预留及 held/batch/release 流程启动。原132份待批准暂存不包含在本批，旧作业和旧媒体不重投、不重发。实际计算节点 NSS、RUNNING身份、GPU UUID/空闲、模型就绪、动作和画面质量仍须新运行验证。

[English](README.en.md)
