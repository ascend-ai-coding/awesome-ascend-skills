---
name: external-cannbot-ops-ops-profiling-distributed-profiling
description: ops-profiling 子技能。当用户需要采集或复核单机多卡分布式算子的核内 PipeTimeline、指令级 InstrTimeline，分析各
  Rank 的下发偏差，或排查多 Rank Replay 超时、丢数、插桩精度异常及 msopprof-pipe 适配问题时触发。常规计时、加速比和 PipeUtilization
  使用 ops-profiling。
original-name: distributed-profiling
synced-from: https://gitcode.com/cann/cannbot-skills
synced-date: '2027-01-02'
synced-commit: 41115840f7379fbf1813ca129155bde19770858a
license: UNKNOWN
---

# 分布式算子核内 Pipe 流水与指令级流水采集与核验

## 选择采集方式

| 要回答的问题 | 使用方式 |
| --- | --- |
| 多卡算子快了多少，哪类资源利用率低？ | 用 `ops-profiling` 做可比较计时、加速比或 PipeUtilization 统计。MC² 多 Rank fork 程序沿用其 `msprof` 限制。 |
| 单卡算子要生成含 PipeTimeline 的交互式报告？ | 用 `ops-profiling` 的 `msopprof-visualization`，先确认原生工具支持该指标。 |
| 某个 Rank 在哪段流水出现空档，是否受回放下发偏差影响？ | 用本 Skill 采集逐卡 PipeTimeline，已有数据直接从第 4 步复核。 |
| 各 Rank 的采样指令、PC 与耗时是什么？ | 先确认设备和工具支持 InstrTimeline。新采时用 `--metric InstrTimeline`，按[指令级采集说明](references/instructions.md)逐卡验收。 |
| 优化是否有效，流水如何解释变化？ | 分开采集。用常规计时确认收益，用同一输入和对应产物的流水解释原因。禁止用 Replay 时长计算加速比。 |

已有结果先按第 4 步复核。能回答当前问题就直接使用。需要新采时，先验证原生 `msopprof`，仅在确认能力缺口后考虑适配。

卡数由单机实际分配决定。变更卡数时，先确认算子支持该规模、各 Rank 属于同一通信域，保留调度器分配的设备顺序。仓内适配器使用本地共享屏障，无法直接跨机。

## 1. 确认原生能力

在目标 Linux 主机激活 CANN 环境，按已分配的设备设置 ASCEND_RT_VISIBLE_DEVICES。以下示例使用 Bash，`skill` 为本子技能的绝对路径。检查实际使用的工具版本、目标指标、kernel replay 和过滤参数。

```bash
command -v msopprof
msopprof --version
msopprof --help
```

- 找不到工具时，先检查环境和 PATH。也可从[可信安装包提取原生工具](references/recovery.md)，再验证包内工具。`build.py` 依赖已有的 msopprof，不能代替安装或提供缺失的采集指标。
- 对照[已登记版本](assets/version.json)和实际设备。未登记版本按[版本升级指引](references/recovery.md)核实原生支持，不能直接复用旧探针或宣称已通过本技能的格式核验。
- 帮助信息只能确认选项。没有可复用的用例证据时，按第 2 步实采。若目标明确依赖原版不提供的能力，例如逐 Rank 的 Host 提交时间，可记录缺口后直接进入第 3 步。

## 2. 复用已有用例验证原生采集

优先保留用例已有的启动和通信方式。先记录各 Rank 与设备的对应关系、输入、实际加载产物的摘要和目标 Kernel。用相同条件分别执行无 Profiler 的精度对照和原生采集。按用例的预热、重复和同步方式隔离目标调用，逐 Rank 检查输出、流水及回放错误。不能区分初始化和目标调用时，先补过滤或调整用例入口。

### 可选的 Python 采集脚本

仓内脚本适用于单机同一通信域、每个进程一个 Rank、共享本地目录的用例。核对工具登记版本和主机架构，按[接入协议](references/adapter.md)准备 profile、worker、产物及独立编译记录的 SHA-256。`profile.cards` 与实际分配的可见设备数和 Rank 数一致。脚本每个 Rank 采集一次 eager 调用。已有 C++ 或其他框架入口可按上面的原则独立采集。需要使用仓内审计时，先适配其报告和目录格式，不能直接把任意 fork 程序交给脚本。

在算子工作目录运行。示例使用自行拉起多进程的 worker，单 Rank 入口改用 `--launcher torchrun`。指定一个全新输出目录。使用提取包时把 `source_args` 设为 `(--extracted "$extracted")`。

```bash
source_args=()
metric=PipeTimeline
common=(--metric "$metric" --profile "$profile" --artifact "$artifact"
        --binary "$expected_sha" --profile-timeout "$timeout_s" --launcher python)
worker=(-m "$worker_module" --expected-sha256 '{binary}' --output-dir '{output}')
python3 "$skill/scripts/capture.py" --mode original "${source_args[@]}" \
    --out "$out" "${common[@]}" -- "${worker[@]}"
```

采集指令流水时，将上例的 `metric` 改为 `InstrTimeline`，按[指令级采集说明](references/instructions.md)配置必需流水和可选筛选条件。该脚本对两种指标均使用 kernel replay、warm-up=0、launch-count=1，分别使用独立目录。原版路径先运行无 Profiler 的精度对照，再使用原生工具采集，不编译或加载同步探针。

| 观察结果 | 下一步 |
| --- | --- |
| 全部 Rank 的目标、输入、精度和所需轨道均通过，指令模式还有逐轨 PC，证据满足问题 | 直接分析逐卡 trace，按第 4 步复核。仓内脚本生成 `index.json`，original 模式没有 Host 回调证据，提交偏差为空。 |
| 脚本未生成预期索引，或出现错核、缺卡、精度漂移、设备错误、丢数 | 保留现场，按[故障处理](references/recovery.md)区分用例、工具和设备问题。精度异常先定位首次差异发生在无采集对照、插桩、回放还是恢复阶段，再按证据选择排查方向，参考 [MegaMoE 八卡精度异常](references/instructions.md#megamoe-八卡精度异常)。不要自动构建或重复采集。 |
| 原生对照正常，已有证据表明多 Rank 回放需要同步，或原版缺少所需观测能力 | 明确缺少的证据或控制能力，按第 3 步选择适配方式。 |

PipeTimeline 还需核对原始分块、结束标记和驱动丢数上报能力。原版缺少上报证据时，将完整性标为未知。双轨标记按 `marker_pairs` 逐核比较发射与执行次数。禁止通过删除异常等待或降低精度要求放行。

## 3. 仅在存在能力缺口时适配

先说明原生采集在哪个阶段失败或缺少什么证据，再选择能满足目标的最小改动。优先复用同架构、同工具版本、同模式且校验通过的适配包。没有可复用包时，再参考[构建与验证指引](references/rebuild.md)。

- 需要判断下发偏差时，原版缺少 Host 回调证据。找不到匹配包时，按当前工具接口和实际回放顺序选择观测点，先观测各 Rank 的提交、回放和恢复顺序，不直接套用固定屏障。需要控制设备放行时，再核实异步提交、等待与释放条件。
- 需要判断同轮通道覆盖时，先确认驱动支持丢数上报。已登记的 AArch64 device 适配支持[通道选择与补采](references/coverage.md)。`--scope simultaneous` 要求所有目标在同一轮通过。分轮补齐的组仅支持组内分析，不能拼成同轮时序。
- 用相同产物、输入、设备映射和精度标准在新目录复测，核对逐卡输出、目标流水与新增的同步或通道证据。仍不满足需求时报告缺口。保留原生工具和失败现场，不修改系统安装。

## 4. 复核和比较

先确认目标调用、实际产物、输入和设备映射是否匹配，再按[可信度检查](references/trust.md)复核逐卡精度、原始轨道和可用的下发偏差证据。缺少设备分配记录时说明无法独立验证映射。以下命令适用于符合仓内协议的目录。

```bash
python3 "$skill/scripts/audit.py" "$out" --binary "$expected_sha" --log "$out/console.log"
# 以下比较仅用于 PipeTimeline
python3 "$skill/scripts/compare.py" "$a/index.json" "$b/index.json" --pipe "$pipe"
```

保留 capture.json、profile.json、identity.txt、native、precision、日志、原始 dump、trace.json 和 visualize_data.bin。改造版还需保留 build 和包清单。旧版无 capture.json 时严格按 aligned 处理，旧索引缺 profile 时显式传 --profile。扁平设备目录用 --portable，仅供离线复核，raw_checked 为 false。

compare 只比较同一模式、同一程序、相同输入标识和设备映射的复测。原版没有 Host 回调证据，偏差为 null。按[可信度检查](references/trust.md)分别报告精度、逐卡覆盖与时序可信度。各卡时钟不保证对齐，不能直接相减时间戳计算通信耗时。定量结论需独立计时对照和复测。

比较不同编译版本时，按[同通道空闲分析](references/coverage.md)使用 channel_gaps.py。仅在两侧审计均通过的同一通道内，对照目标流水空闲与另一条流水的活动。

## 验证范围

在 Skill 目录执行 python3 -m unittest discover -s tests。已从 CANN 9.3.0 的 x86_64、AArch64 Toolkit 包提取工具，历史 Host 适配覆盖双卡和八卡。设备放行已在 x86_64 双卡 AllGather 和 AArch64 八卡 MegaMoE 上实验。延迟提交未造成同量级的目标流水空档，仍需独立核查微秒级扰动。八卡曾出现重复时间戳标记和发射标记缺失，按[可信度检查](references/trust.md)逐次复核。采集命令成功不能代替算子的阶段标记检查。
