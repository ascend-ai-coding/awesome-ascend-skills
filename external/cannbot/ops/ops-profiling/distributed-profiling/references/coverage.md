# 通道可用性与按需补采

先根据所需结论确定同轮范围。对照目标设备上的通道配置、原始记录与 trace，核实每个通道对应的采样组和核角色，确认驱动能否报告丢数。映射未知时保留原始输出，不套用其他机型的通道编号或掩码。

以下命令和通道编号适用于已登记的 aarch64 设备放行模式。Python 工具在 `scripts/contract.py` 中统一定义映射。迁移时还需独立验证底层选择器、分块格式和驱动返回码。默认入口继续严格审计整轮。需要利用局部结果时，先选分析范围，再读该范围的 coverage.json。原始文件只用于追溯，分析入口只读 selected 中的文件。

| --scope | 一个可用单元 | 允许的分析 |
|---|---|---|
| channel | 同一轮、同一 Rank 的单个 BIU 通道 | 单轨道内的 Pipe 活动与空档 |
| group | 同一轮、同一 Rank、同一采样组的 Cube、Vector0、Vector1 | 组内通算依赖和同步 |
| simultaneous | 同一轮全部 Rank 的全部目标组 | 同轮覆盖检查。跨卡时钟与定量时序还要另行核验 |

后两种要求完整三通道组。不同轮次可分别提供独立单元，不得用不同轮次的事件做时间差、重叠或关键路径分析。需要扩大范围时从原始采集重新运行对应范围。禁止拼接时间轴。采样组不代表任意逻辑 block。

## 全通道采集如何判断丢数上报能力

新版 AArch64 device 适配包在 PipeTimeline 请求全部 6 组、每组 3 条轨道时，默认记录 18 个 BIU 通道的配置与启停返回码，保留全部通道。已有适配包缺少通道观测能力时，先评估能否复用匹配的已验证版本。遇到驱动丢数告警时仍拒绝整轮，保留日志供下文离线筛选和补采。

检查 `index.json` 中的 `biu_loss_reporting`。每卡每个目标通道都有唯一的 V2 配置（`bytes=17 loss=1`），且启停均成功时才标为 `v2_no_loss_reported`。字段缺失或为 `unknown` 时无法确认驱动是否上报丢数。此时即使 `raw_checked` 为真，也只能说明已检查收到的原始记录。不要把零告警作为完整性证明。

## 核验原始数据的结束标记

在已验证的 Ascend950DT_9581 和 Ascend950DT_9582 上，登记版 PipeTimeline 会按通道检查 `instrprof_end.cpp` 发出的 8 个 SCALAR 结束标记。读取各分块 validLen 内的数据，按顺序查找 0xd88、0xd99、0xdaa、0xdbb、0xdcc、0xddd、0xdee、0xdff。标记可以跨分块，不能跨通道。严格审计通过后，在 index.json 的 ranks 中查看 `biu_end_checked`。其他机型、指令模式和便携复核不执行这项检查。

- `driver_loss` 表示通道停止时返回 2326。即使标记齐全也必须排除。严格采集的 failure.json 中可从 `biu_losses` 查看设备和通道。
- `incomplete_biu_end` 表示原始通道缺少完整结束序列。即使驱动未告警，也不能用该通道做分析。可用下文的离线筛选检查其他通道。
- `v2_unconfirmed` 表示没有充分的驱动上报证据。换用支持上报的环境重新采集。

## 离线筛选

第一份采集的 profile.json 决定目标。后续目录提供候选补采证据，按参数顺序优先使用首个满足要求的单元。每份采集必须保留原目录、原始 dump、驱动启停、同步及精度证据。使用独立编译记录中的摘要。新适配包和 Skill 均包含脚本。

```bash
python3 "$skill/scripts/coverage_plan.py" --binary "$expected_sha" \
  --scope group --out "$view" "$first" "$second"
```

- 退出 0 表示该范围已覆盖。退出 2 且产生 coverage.json 表示仍有缺口。检查 complete、missing 和 retry.json。其他错误先检查采集身份和日志。发现产物、设备映射、芯片型号、工具、用例、稳定字段或精度不一致时拒绝组合。动态输入应把实际输入或路由摘要放进 stable_fields。仅专家计数相同不能保证逐字节一致。
- attempts 逐轮列出 Rank、设备、采样组、通道、轨道、状态和原因。usable 要求 V2 上报已启用、该通道启停成功、没有丢数报告、原始与导出通过检查。invalid 表示驱动报错、数据缺失或结构异常。unknown 表示无法确认上报能力。后两者都不进入 selected。没有丢数上报不等于已独立证明每条记录都完整。
- 每个 selected 单元只引用同一 attempt。每份过滤文件只含该 Rank 的选中 X 事件，保留原时间戳。coverage.json 不是整轮 index.json。定量解释仍需独立对照。一次采集的 precision、Kernel 身份、同步或未能归属的丢数告警等全局检查失败时停止，不做局部放行。

## 有界补采

沿用 SKILL.md 的 common 和 worker。仅在已分配且剩余时间足够的设备上执行。每次额外采集都会重新执行原生精度对照和采集，并占用全部 Rank。

```bash
"$build/msopprof-pipe" --scope group --retries 1 --out "$out" \
    "${common[@]}" -- "${worker[@]}"
```

--retries 默认 0，表示不追加采集。原始数据位于 capture-N，最新 view-N 是从第 0 轮到第 N 轮的累计审计。已有覆盖保留，只重新采集存在缺口的组，各 Rank 使用同一通道列表。simultaneous 缺口必须整套重采。覆盖完成、达到次数上限、整轮无法确认上报且无可用通道或出现全局错误时停止。不能用重试掩盖编译、运行、超时或精度错误。分次分配时也可把 retry.json 作为下次 --profile，保留初始目录并离线复核。若缺 V2 证据，应先换用支持上报的环境和新构建。

## 两个版本的同通道空闲分析

先对每个版本独立执行通道审计。使用各自的已验证编译产物摘要，保留原始记录和审计输出。下例的 a 和 b 指向两个通道视图目录，两个流水名称和最小空闲时长由问题决定。

```bash
python3 "$build/scripts/channel_gaps.py" "$a/coverage.json" "$b/coverage.json" \
    --binary-a "$sha_a" --binary-b "$sha_b" \
    --pipe "$pipe" --context "$context" --min-gap-us "$threshold"
```

- 只读 channel 视图的 selected 过滤文件。要求算子、输入标识、工具、芯片和设备映射一致。对每个 Rank 取两侧都可用的同一通道，保留各自的 attempt。核组采样范围可以不同，查看 targets、missing、unmatched 和 missing_pipes。没有可比轨迹时命令失败。
- 在同一通道内分别合并两条流水的重叠活动，排除时间标记和首尾空档。gap_us 只累加达到阈值的内部空闲段，context_in_gaps_us 是第二条流水在这些空闲段内的活动时长。active_us 和 context_active_us 分别是两条流水的总活动时长。缺流水不按零处理。
- 例如对照 VECTOR 空闲段与 SCALAR 活动可寻找软件轮询线索。不同采样范围、逻辑工作块或动态负载会影响可比性。结果保留 unverified，不将交集当作等待时间，不跨通道拼接或相加，不替代正式计时。若过滤文件可能被改动，先从原始采集重新审计。
