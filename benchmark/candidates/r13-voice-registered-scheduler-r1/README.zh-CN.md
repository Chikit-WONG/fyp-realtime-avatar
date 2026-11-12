# S1/R5 登记试听：调度访问修复候选

旧私有网关在干净CPU容器内找不到scontrol。本独立候选仅给私有网关和客户端挂载已核SHA的只读Slurm依赖，并将调度访问检查提前到GPU身份查询和模型启动之前。

本候选全新19步CPU检查均已通过，独立终审完成。包括真实gateway.main/客户端入口20例、正常与断流/空输出链路、15请求原生协议及2负例、AX/AY、HTTP/WebRTC、allocator、三个普通TTS库、CPU VAD与实际模块导入。运行源码冻结为231文件、174个Python模块；此前本地controller21和生命周期23是明确替身范围，未重跑或重复累计。

[完整资格](cpu-validation-complete.json)、[独立终审](independent-final-audit.json)、[执行冻结](execution-freeze-manifest.json)、[检查范围](semantic-qualification.json)、[596原始文本证明清单](cpu-text-evidence-r1/manifest.json)。原CPU输入快照保留原字节，独立执行冻结清单另行绑定它，不改写原检查结果。

RUNNING调度回复、模型输出及部分进程/传输是明确替身；Linux清理使用真实惰性进程。正常链和异常链各15个测试信号请求，异常链的断流与空输出继续判失败且无重试。以上不代表声音改善、真实RUNNING分配已通过、用户听审通过或完整数字人资格。

首次资格传送因AX资格JSON字节不一致停止。核实AX/AY均仅LF与CRLF不同，JSON数据完全一致；两端原件、首次失败和旧资格已保存。[逐字节说明](qualification-transport-proof-r1/byte-proof.json)绑定修订资格；恢复仅新增缺失文件，没有覆盖任何远端原件，也没有重跑CPU检查。

目前没有新预留、GPU作业、真实S1/R5登记、试听音频或新demo。私有发布和实时预算门仍须完成后才可新单H100有界试听；不得重复824775或旧完成作业。未来最多两次私有登记，default/S1/R5各原五句共15preview；完整48k原件按原流程全长16k到代理24k，preempt=True、empty_retries0、guard1、trim0、纯目标文案、ref_text省略；不追加请求、不重试、不裁切降噪调增益变速。

后续完整demo仍采用黑裙双手身前的official_neutral原图和S1/R5相同五场景：直接问答、旧声中打断、完整动作遵循、动作中停止、动作中打断后完整新问答。双方原声原速、全部等待卡顿失败与自然尾均保留；新demo尚未录制。

本包仅含新候选源码及文本证明；[未重复上传资产](omitted-assets.json)记录已有音频/库和留在本地及HPC的原始文本压缩包，不重传旧媒体。本包不是可直接运行的完整GPU部署。原132文件Git暂存包仍独立等待原问题回复，本次本地准备未改Git工作区或暂存区、未commit/push。
