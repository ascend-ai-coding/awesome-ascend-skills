---
name: external-cannbot-ops-ascendc-crash-debug
description: Ascend C 算子卡死/崩溃/内存错误调试路由技能。用于处理程序无法运行完或执行异常崩溃的场景：(1) 程序卡死/挂起/超时，Kernel
  无响应，(2) 程序崩溃（Segmentation Fault、Abort），(3) Buffer 冲突/死锁导致的核心挂起，(4) 需要解析 plog 日志定位卡死/崩溃位置，(5)
  偶发崩溃/结果异常（怀疑内存越界踩踏），需要主动检测内存错误，(6) 通算融合算子（通信+计算融合，如 MC2 系列）卡死/AIC error 且现场有 DFX
  dump（StateDump）时定界通信还是算子、多核同时 AIC/AIV error + 上下文/融合参数非法、健壮性/编译期 coredump、尾块 padding
  越界（errcode=95）。触发关键词：卡死、挂起、超时、崩溃、hang、crash、deadlock、Segmentation Fault、Abort、Kernel
  hang、内存越界、plog、memcheck、内存检查、内存错误、偶发崩溃、aic error、非法读写、融合算子、通算融合、MC2、AllGatherMatmul、AlltoAllMatmul、MatmulAllReduce、MatmulReduceScatter、MoeDistribute、mega_moe、DFX、StateDump、STATE_DUMP、编译期coredump、errcode=95。
original-name: ascendc-crash-debug
synced-from: https://gitcode.com/cann/cannbot-skills
synced-date: '2026-12-26'
synced-commit: 7f23fb638ccc59b2342048389c5f72f69c6bc769
license: UNKNOWN
---

# Ascend C 算子卡死/崩溃调试

系统化调试 Ascend C 算子无法运行完的问题，包括程序卡死/挂起、Kernel超时、程序崩溃。

## 快速诊断

```
程序无法运行完或偶发崩溃
    │
    ├─ 程序崩溃（Segmentation Fault / Abort，Abort 常见于断言失败或异常终止）？
    │   ├─ 启用 coredump 捕获崩溃现场 → ulimit -c unlimited
    │   ├─ 重新运行程序，生成 core 文件
    │   └─ GDB 分析 core 文件 → gdb <exe> <core> → bt / bt full 查看调用栈、info locals 定位断言条件与终止位置
    │
    ├─ 程序卡死/超时？
    │   ├─ 查看 plog 日志 → 定位卡死位置
    │   ├─ 检查 Buffer 配对 → AllocTensor/FreeTensor（循环内 Alloc 后必须 Free）
    │   ├─ 检查同步 → EnQue/DeQue 配对
    │   ├─ AIV 卡死 → 跨核同步缺失：CrossCoreWaitFlag 没有对应的 CrossCoreSetFlag（SetFlag），等待一个永不发出的 flag
    │   ├─ drain 卡死 → 未发送 AIV 到 AIC 的 flag，检查 AIV 到 AIC 的 flag 发送链路是否完整（漏发/少发/重复发）
    │   ├─ PipeBarrier 滥用 → 过度或位置错误的屏障导致死锁/挂起，检查屏障位置与必要性
    │   └─ Kernel 调试 → AscendC::PRINTF / DumpTensor / msDebug
    │
    ├─ 通算融合算子（通信+计算融合，如 MC2 系列）卡死/超时 + 现场有 DFX dump（tiling_data_*/workspace_segN_typeM_*）？
    │   └─ 用 StateDump 定界「通信等待 vs 算子计算侧」→ 见下方「通算融合算子 DFX dump 定界」与 references/fused-op-dfx-dump.md
    │
    ├─ 多核同时 AIC/AIV Error + 上下文/融合参数字段非法大值（epRankId=0xCxxxxxxx、get win content 失败）？
    │   └─ 融合算子上下文/融合参数非法（模式G）→ references/fused-op-error-patterns.md
    │
    ├─ 健壮性测试 / 异常输入（atc --singleop）导致编译期 coredump 或主进程消失？
    │   └─ 先定崩溃阶段（infershape → tiling → TBE 编译），缺项类空指针优先 → references/fused-op-error-patterns.md 模式J
    │
    ├─ 日志包含 AIC/AIV Error、EXCP DS、ERR_INFO 或异常 PC？
    │   ├─ 先保留同一次故障的 kernelName、TilingKey、AIV/AIC core type、EXCP DS、ERR_INFO、PC 等字段（详见 references/aicore-errcode-pc.md）
    │   ├─ errcode=95（subErrType=0x4）+ fault_va 恰超 valid_range 上界 + 尾块场景 → 越界量对账 + padding 对齐契约（references/magnitude_accounting.md §1.1）
    │   └─ 需要定位具体指令 → tool-npu-objdump 的异常 PC 精确反汇编（详见下方「AIC/AIV 异常 PC 精确反汇编」）
    │
    └─ 偶发崩溃/怀疑内存错误导致异常？
        └─ 内存错误主动检测 → mssanitizer（代码逻辑复杂时用 --tool=memcheck 主动定位越界/非对齐）
            ├─ 越界读写（Illegal Read/Write）
            ├─ 多核踩踏（Multi-core Overwrite）
            ├─ 非对齐访问（Misaligned Access）
            └─ 内存泄漏（Memory Leak）
```

## 通算融合算子 DFX dump 定界（StateDump）

1. **解析入口**：运行 `python3 parse_mc2_dump.py mmrs <dump_dir>`（MatmulReduceScatterV2 别名 `mmrs`；通用用法 `parse_mc2_dump.py <operator> <dump_dir>`）。工具位于 ops-transformer 仓 `mc2/tools/dump_analysis/`；批量解析生成 TilingData / ArgsInfo / Workspace TXT。
2. **核心区域与字段**：type12/STATE_DUMP，每核 512B slot；slot 字段包含 `magic`（有效值 `0x5A5A5A5A`）、`coreId`、`turn`、`position`、`phase`、`commit`、`wait`。
3. **回绕语义**：`commit`/`wait` 为 `uint8_t` 类型，由 `+=` 累加、256 次后回绕；判定必须用模 256 差 `(commit - wait) & 0xFF`，并结合 `phase`（代码枚举 `COMM_INIT`/`COMM_PREPARE`/`COMM_COMMIT`/`COMM_WAIT`/`COMM_FINALIZE`）、`position` 与预期轮次。
4. **通信等待**：`(commit - wait) & 0xFF > 0` 且 `phase=COMM_COMMIT`（wait 不增长）→ 卡死在通信等待，转 HCCL 组件定位（communication 域）。
5. **算子侧**：`position` 停滞在计算位置或 `MM_RESULT` 内容异常 → 算子引入，转算子侧模式C/D/G + PC 反汇编。
6. **未初始化**：`magicValid=0` → 查 Kernel 初始化 / StateDump 起始地址 / 采集时机。
7. **执行序**：各核 `turn` 不一致 → 执行序/快慢卡，用 `log_graph_analysis.py` 对账。
8. 工具用法、通路差异（URMA 通路有 `comm_context_*`、CCU 通路有 `xn_addr_info_*`/`cke_addr_info_*`）与 workspace 布局详见 [fused-op-dfx-dump.md](references/fused-op-dfx-dump.md)。

## AIC/AIV 异常 PC 精确反汇编（tool-npu-objdump）

- **进入与故障字段**：按崩溃/非法访问症状进入 `ascendc-crash-debug`；先保留**同一次故障**的 `kernelName`、`TilingKey`、`AIV/AIC core type`、`EXCP DS`、`ERR_INFO`、`PC`（异常 PC 与 pc start）。
- **调用能力**：需要从异常 PC 定位具体指令时，调用 `tool-npu-objdump` skill 的**异常 PC 精确反汇编**；由它完成 OPP 对象筛选、ERR_INFO PC 核验、`_mix_aiv` 物理符号选择，并使用匹配 CANN 的 `llvm-objdump` 生成窄指令窗口。
- **流程边界**：本分支只处理 AIC/AIV 硬件异常，不转入稳定数值误差（ascendc-precision-debug）或普通 561xxx 运行时错误（ascendc-runtime-debug）流程。
- errcode 速查与反汇编前置要点见 [aicore-errcode-pc.md](references/aicore-errcode-pc.md)。

## 症状-原因速查表

| 症状 | 可能原因 | 诊断方向 |
|------|----------|----------|
| **程序卡死/超时** | Buffer 未释放 / 死锁 | 检查 AllocTensor/FreeTensor 配对（循环内 Alloc 后必须 Free）、EnQue/DeQue 配对、多核同步缺失（CrossCoreWaitFlag 无对应 SetFlag）、PipeBarrier 滥用（过度或位置错误） |
| **核心超时/挂起** | Buffer 冲突/死锁 | 检查 Alloc / Free 配对；排查 CrossCoreWaitFlag/SetFlag 配对与 PipeBarrier 滥用 |
| **Segmentation Fault** | 空指针解引用 / 内存越界 | GDB 分析 coredump → bt 查看调用栈；如堆栈不清晰 → [mssanitizer 内存检测](references/memcheck/) |
| **Abort** | 断言失败 / 异常终止 | 启用 coredump（`ulimit -c unlimited`）→ 重新运行生成 core → `gdb <exe> <core>` + `bt` / `bt full` 查看调用栈 → `info locals` 定位断言条件与终止位置（详见 references/crash_workflow.md） |
| **栈溢出** | 递归过深 / 大数组 | 检查 Kernel 内数组大小 |
| **aic/aiv error** | 内存访问越界 / 非对齐访问 / 非法指令 | 检查点：DataCopy/DataCopyPad 拷贝长度；GM 地址 offset 计算（基址+偏移、元素大小换算）；UB 访问越界（拷贝长度超过 InitBuffer 申请大小）；32 字节对齐（非对齐改用 DataCopyPad）；代码逻辑复杂时用 `mssanitizer --tool=memcheck` 主动定位越界/非对齐；已有 EXCP DS、ERR_INFO 或异常 PC 且需要具体指令时，使用 `tool-npu-objdump` 的异常 PC 精确反汇编 |
| **AIC/AIV 越界量恰为对齐/容量差** | 尾块 padding 多读 / 容量预留不足 / 相邻 TBuf 冲突 | 做越界量与容量元素级对账（[magnitude_accounting.md](references/magnitude_accounting.md)） |
| **全核同 PC trap（SC_ERR=0xffffffff、error 286）且无越界地址** | 编译宏/头文件副作用（ASCENDC_DUMP 默认开启并预留 UB） | 宏与 UB 预算对账（[magnitude_accounting.md](references/magnitude_accounting.md) §4） |
| **AIV 卡死** | 跨核同步缺失 | 检查 CrossCoreWaitFlag 对应 SetFlag（等待一个永不发出的 flag） |
| **drain 卡死** | 未发送 AIV 到 AIC 的 flag | 检查 AIV 到 AIC 的 flag 发送链路是否完整（漏发/少发/重复发） |
| **偶发崩溃无法复现** | 内存踩踏 / 竞争条件 | [mssanitizer 内存检测](references/memcheck/)（加 -g 编译选项定位） |
| **通算融合算子卡死/超时 + 现场有 DFX dump** | 通信等待 vs 算子计算侧待定界 | 用 `parse_mc2_dump.py` 解析 StateDump 定界（通信等待转 HCCL；算子侧转模式C/D/G），见上方「通算融合算子 DFX dump 定界」与 [fused-op-dfx-dump.md](references/fused-op-dfx-dump.md) |
| **多核同时 AIC/AIV error + 合法上下文字段出现非法大值（epRankId 等）** | 融合 Pass/上层传入非法上下文（mc2Context） | 见 [fused-op-error-patterns.md](references/fused-op-error-patterns.md) 模式G：先保留上下文证据，勿钻 kernel 内存越界 |
| **健壮性测试/异常 attr 导致编译期 coredump 或主进程消失（无业务错误码）** | infershape 空指针（缺项类高发）/ tiling 除零 | 先定崩溃阶段（infershape → tiling → TBE），扫描 `GetAttrPointer` 判空 → [fused-op-error-patterns.md](references/fused-op-error-patterns.md) 模式J |
| **AIC MTE errcode=95 + fault_va 恰超 valid_range 上界 + 尾块** | 尾块 padding GM 多读（对齐契约不一致） | 越界量对账（Δ≈对齐粒度）+ host/kernel 对齐契约核对 → [magnitude_accounting.md](references/magnitude_accounting.md) §1.1 |

## 按场景进入详细流程

| 场景 | 说明 | 详细步骤 |
|------|------|----------|
| 程序崩溃 | Segmentation Fault / Abort | [Coredump 调试](references/crash_workflow.md) |
| 程序卡死/超时 | Kernel 无响应、挂起 | [Kernel 挂起调试](references/crash_workflow.md) |
| Buffer 冲突/死锁 | Alloc/Free 不配对、同步缺失 | [Buffer 问题排查](references/crash_workflow.md) |
| 内存错误主动检测 | 越界读写/多核踩踏/非对齐访问/内存泄漏/偶发崩溃 | [mssanitizer 内存检测](references/memcheck/) |
| AIC/AIV 异常指令定位 | 已有 AIC/AIV Error 日志、EXCP DS/ERR_INFO 或异常 PC，需要查看对应指令 | `tool-npu-objdump` skill 的异常 PC 精确反汇编（OPP 对象筛选、ERR_INFO PC 核验、`_mix_aiv` 物理符号选择、匹配 CANN 的 `llvm-objdump` 窄指令窗口；只处理 AIC/AIV 硬件异常，不转入稳定数值误差 ascendc-precision-debug 或普通 561xxx 运行时错误 ascendc-runtime-debug 流程；errcode 速查见 [aicore-errcode-pc.md](references/aicore-errcode-pc.md)） |
| 融合算子卡死/异常 + DFX dump | 用 StateDump 定界通信等待 vs 算子计算侧 | [fused-op-dfx-dump.md](references/fused-op-dfx-dump.md) |
| 融合算子上下文/融合参数非法 | 多核同时 AIC/AIV Error + 非法上下文字段 | [fused-op-error-patterns.md](references/fused-op-error-patterns.md) 模式G |
| 健壮性/编译期 coredump | infershape → tiling → TBE 阶段定位 | [fused-op-error-patterns.md](references/fused-op-error-patterns.md) 模式J |
| 融合算子崩溃侧错误模式 | 模式去向表、崩溃/卡死侧模式 C/D/G/J/K、根因归属与环境变量/dump 解读 | [fused-op-error-patterns.md](references/fused-op-error-patterns.md) |

## 执行检查点

1. **确认故障身份**：固定同一次失败的 device、进程、kernelName、时间戳和输入摘要，TilingKey 已知时一并记录，避免混用不同故障记录。
2. **按症状选择流程**：主机进程崩溃走 coredump，Kernel 卡死走 plog/同步检查，疑似踩踏走 mssanitizer，AIC/AIV Error 需要具体指令时调用反汇编工具。
3. **控制写操作范围**：日志和已有 coredump 默认只读；新建结果目录、重新构建、插桩或运行检测脚本时只使用用户指定的工程、device 和输出目录，并记录改动。
4. **复核结论**：修复后使用原始最小复现输入回归，确认故障消失且没有新增精度或同步问题；单次未复现只能记为结果，不能证明根因成立。

故障日志、coredump、输入输出和内存报告可能包含业务数据。验证报告只保留定位所需的最小片段、路径、shape 和哈希，不提交原始数据、token、密钥或凭据。

## 修改验证

```bash
bash -n ops/ascendc-crash-debug/scripts/run_memcheck_pre.sh
python3 -m py_compile ops/ascendc-crash-debug/scripts/parse_plog.py
INCREMENTAL_SKILLS=ascendc-crash-debug bash tests/unit/skills/test-structure.sh
INCREMENTAL_SKILLS=ascendc-crash-debug bash tests/unit/skills/test-content.sh
git diff --check
```

验证应覆盖 Segmentation Fault、Kernel 卡死、内存踩踏和 AIC/AIV Error 四类路由；其中 AIC/AIV Error 用例需要确认会在已有 ERR_INFO/异常 PC 且用户要求具体指令时进入 `tool-npu-objdump`，普通稳定精度误差和 561xxx Kernel 查找错误不进入该分支。

## 详细资源

- **[crash_workflow.md](references/crash_workflow.md)**：完整调试流程 + 调试工具速查
- **[parse_plog.py](scripts/parse_plog.py)**：plog 日志解析脚本（自动识别卡死/崩溃/硬件异常信号）
- **[mssanitizer 内存检测](references/memcheck/)**：内存错误检测完整工作流
  - [自动化工作流指南](references/memcheck/automated_workflow.md) — 3步完成编译-安装-检测
  - [用户使用指南](references/memcheck/README.md) — 配置文件模板 + 常见问题
  - [msSanitizer 工具指南](references/memcheck/mssanitizer_guide.md) — 6类内存异常详解
- **[自动化检测脚本](scripts/run_memcheck_pre.sh)**：一键执行内存检测
- **[配置文件模板](scripts/memcheck_input.json.template)**：memcheck_input.json 模板
- **[magnitude_accounting.md](references/magnitude_accounting.md)**：越界量/容量元素级/相邻 buffer 落点/宏预留对账方法
- **[fused-op-dfx-dump.md](references/fused-op-dfx-dump.md)**：通算融合算子 DFX dump 定界（StateDump 判定表、解析工具、workspace 布局、文件缺失四步排查）
- **[fused-op-error-patterns.md](references/fused-op-error-patterns.md)**：融合算子崩溃/卡死侧错误模式与代码位置索引（模式 C/D/G/J/K）、模式去向表、根因归属、环境变量与硬件错误 dump 解读
- **[aicore-errcode-pc.md](references/aicore-errcode-pc.md)**：AIC/AIV errcode 速查与 PC 反汇编前置要点
- **[ascendc-env-check skill](skill:ascendc-env-check)**：环境变量配置指南
