# 完整数字人：GPU 检查阶段契约修复

已结束的作业845710在渲染器启动前失败：控制器传入renderer-before-preflight，但GPU空闲检查函数仅接受旧阶段名。旧CPU测试替换了整个函数，漏掉此接口问题。该作业已释放、结算2.158元并保留完整失败原件；没有录制出新demo。

本候选只给生产检查函数增加两个明确阶段名，保留原GPU UUID、空闲进程、身份、预算和清理规则。控制器回归改为调用真实函数，只有nvidia-smi输出等系统依赖使用CPU替身。原失败已在Linux重现，修复后23项控制器和15项函数检查通过，四个渲染检查位置的忙碌GPU都被拒绝。

- [资格范围与替身边界](semantic-qualification.json)：904份运行源码、718个Python整模块、19类新CPU资格。所有初次失败、警告和诊断均保留，未累计重复测试。
- [独立审核](independent-final-audit.json)、[原CPU快照](full-source-manifest.json)、[单独执行冻结](execution-freeze-manifest.json)、[HPC资格同步](qualification-uploaded.json)。原CPU快照仍为execution_frozen=false。
- [父作业失败原件索引](parent-failure-845710-r1/manifest.json)、[修复范围](phase-repair-r1/source-scope-audit.json)、[完整CPU原件索引](validation/cpu-text-originals-r1/receipt.json)。
- [场景计划](demo-scenario-plan.json)：S1/R5各五场景，黑裙双手身前原图，保留双向原速声音和全部等待、卡顿、失败；另有两次页面换图/换音色流程。两种声音沿用用户已试听认可的844592登记结果，不重复登记或试听。
- [本次费用](cost-proposal-current.json)：新一次3张H100，最多120分钟，最高14.40元。600元总限额内保留50元非计算缓冲；启动前重查实时账本。
- 页面可在服务运行时选择或上传参考图、选择声音，并在结束会话后更换。CPU测试不证明真实外观、动作或质量通过；离线录屏页不提供常驻推理。
- [未重传资源](source-bindings-omitted.json)：原媒体及16份私有声音输入留在HPC3，新Git包零媒体。

当前无新GPU作业或预算预留。必须取得本精确新包的私有main发布授权后，再按新资格及held/batch/release流程提交。原132份暂存保持不变；旧作业不重投，旧资格不继承。已有单一监控器负责下一次作业的状态检查及一次终态导出，无需增加定时任务。

[English](README.en.md)
