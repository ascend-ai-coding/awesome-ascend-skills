---
name: external-cannbot-ops-pypto-framework-debug
description: PyPTO 框架开发与测试中的报错分析技能。Use when 用户正在开发或测试 PyPTO 框架本身，需要分析其中出现的报错：修改 PyPTO
  框架源码（如 function、pass、codegen、machine 等组件）后验证修改，或在运行 PyPTO 框架自身的测试（如回归测试、提测测试）时出现失败，需要根据测试产生的日志定位根因，并判断报错是
  PyPTO 框架的缺陷，还是测试用例中算子的写法问题。日志中常见的有 PyPTO 报出的以 F 开头的错误码（ErrCode）、aicore 或 aicpu 异常、编译卡死（COMPILE_MONITOR）、PyPTO
  进程崩溃（host coredump，调用栈含 libtile_fwk_interface.so）、workspace 分配失败或内存重叠，也可能只有输出比对不一致。为业务或模型开发算子、调优算子时遇到的报错和精度问题不使用本
  skill，这类问题用 pypto-general-debug、pypto-precision-debug、pypto-precision-compare、pypto-op-knowledge。触发关键词：PyPTO
  框架开发报错、PyPTO 框架测试失败、PyPTO 框架回归测试、PyPTO 提测问题、PyPTO 框架问题定位、PyPTO 框架缺陷判断、PyPTO pass
  报错、PyPTO codegen 报错、PyPTO machine 报错、PyPTO 测试日志分析、ErrCode 根因归属。
original-name: pypto-framework-debug
synced-from: https://gitcode.com/cann/cannbot-skills
synced-date: '2027-01-02'
synced-commit: 41115840f7379fbf1813ca129155bde19770858a
license: UNKNOWN
---

# PyPTO 框架开发与测试中的报错分析

> 本技能用于 PyPTO 框架开发与测试的场景，提供 PyPTO 报错的 5 步诊断流程、已知问题快速匹配（调用 `pypto-op-knowledge`）、错误码路由和组件深度定位。所有诊断判断和组件路由均依据日志证据或已知问题库中的条目作出。

## 核心理念

**PyPTO 诊断 = 错误码或症状归类 + 已知问题匹配 + 组件深度定位**

1. **证据驱动**：所有分析结论必须有证据支撑（日志证据或已知问题库匹配证据），不得给出猜测性结论。
2. **先查已知问题**：先调用 `pypto-op-knowledge` 查询，已验证的问题直接给出根因与修复方案，命中后不再做深度定位。
3. **按缺陷方归属根因**：根因归属于"有缺陷的一方"，而不是"最先报错的一方"。修复方式是修改用户代码、API 调用或参数配置时，问题归属为用户写法（`user_usage`）；修复方式是修改 PyPTO 编译器源码时，归属为框架缺陷（`cann_bug`）。
4. **信息缺失时降级**：日志不全时继续分析并标注缺失项及影响，置信度降一档；所有信息来源都无法提取错误码、症状关键词或负向特征时才终止。

## 使用前确认

本技能只在 PyPTO 框架开发与测试的场景下使用。开始诊断前，先确认用户所处的场景：

| 用户的情况 | 处理 |
|---|---|
| 正在修改 PyPTO 框架源码并验证修改，或运行 PyPTO 框架自身的测试（如回归测试、提测测试）后分析失败的用例 | 进入诊断流程 |
| 正在为业务或模型开发、调优算子 | 不进入诊断流程：开发过程中卡住或报错不明确，转 [pypto-general-debug](../pypto-general-debug/SKILL.md)；输出与 golden 比对不一致，转 [pypto-precision-debug](../pypto-precision-debug/SKILL.md)、[pypto-precision-compare](../pypto-precision-compare/SKILL.md)；按错误码查已知的修复方法，转 [pypto-op-knowledge](../pypto-op-knowledge/SKILL.md) |
| 从请求中无法判断属于哪种场景 | 先向用户确认，不做猜测 |

**与 PyPTO 仓内同名 skill 的关系**：本 skill 的定位流程（`references/procedures/` 下的各目录）迁自 PyPTO 仓的 `.agents/skills/`。在 PyPTO 仓目录内启动会话时，可用的 skill 列表中会同时出现仓内的同名 skill（如 `pypto-host-stacktrace-analyzer`）。执行本 skill 的诊断时，定位步骤一律按本 skill 中的流程文档执行，不调用仓内的同名 skill；两者内容相同，统一使用本 skill 的副本，诊断步骤才能与本 skill 的流程保持一致。这条规则只针对这些同名的定位流程，不影响使用仓内的其他 skill。

## 适用范围

| 问题类型 | 典型特征 |
|---|---|
| 外部写法问题 | `F0XXXX` 错误码，编译器按设计拦截了不支持的写法或参数 |
| 框架组件问题 | `F2XXXX`~`F9XXXX`、`FC0XXX`~`FC9XXX` 错误码，按前缀归属到 function、pass、codegen、machine、simulation 或算子类别 |
| 框架内部错误 | `F1XXXX` 错误码，且不带 aicore、aicpu 异常关键词；没有专属分析文档，按降级规则定位 |
| AICORE、AICPU 异常 | 打屏含 `aicore exception`、`aicpu exception` |
| 编译态、执行态卡死 | plog 含 `COMPILE_MONITOR` 告警，或长时间无报错无输出 |
| host coredump | `Segmentation fault`、`Aborted` 等进程崩溃 |
| workspace 内存问题 | `workspace` 过大、`rtMalloc failed`、内存重叠 |
| 环境问题 | `torch_npu` 导入失败、`ASCEND_HOME_PATH` 缺失、`npu-smi` 异常、依赖冲突 |

## 输入约定

| 信息 | 必需性 | 说明 |
|---|---|---|
| 日志目录 `<log_path>` | 是 | 故障现场目录，包含打屏日志、`log/` 下的 plog 与 device 日志、extra-info、编译产物等 |
| 报错算子的源码文件和测试文件 | 否，定位用户写法问题时需要 | 出错算子的 Python 源文件，以及运行它的测试文件。用于把 CCE 中的问题行映射回源码、核对报错处的写法、给测试文件加调试开关 |
| PyPTO 仓根目录 `<pypto_repo>` | 否，定位框架问题时需要 | PyPTO 框架源码所在的目录，只在需要阅读编译器源码（pass、codegen、machine 等）或重新编译 PyPTO 时使用。用户未提供时，按下方"获取 PyPTO 源码"处理 |
| 复现信息 | 否 | 测试命令；执行依赖上板的流程时需要 |

> 本文及参考文档中，`<path-to-pypto-framework-debug>` 指本 skill 所在目录，脚本按 `<path-to-pypto-framework-debug>/references/procedures/<名称>/scripts/...` 调用。定位流程和分析器一律使用本 skill 内的副本，`<pypto_repo>` 只用于阅读源码和重新编译。

## 获取 PyPTO 源码

需要阅读 PyPTO 源码时，按下面的顺序取得源码：

1. 用户提供了 PyPTO 仓的路径：直接使用该路径作为 `<pypto_repo>`。
2. 用户没有提供路径：先询问用户，是提供仓库路径，还是同意自动拉取。
3. 用户同意自动拉取后，把远端仓库的最新代码拉取到诊断目录下的子目录 `<log_path>/pypto_src`，然后把它作为 `<pypto_repo>`：

   ```bash
   git clone --depth 1 https://gitcode.com/cann/pypto.git <log_path>/pypto_src
   ```

   拉取到的是远端默认分支的最新代码，可能与故障现场使用的版本不同，这一点要在报告中说明。
4. 在报告的"代码版本"一项中记下实际使用的提交号：

   ```bash
   git -C <pypto_repo> log -1 --format=%H
   ```

5. 拉取失败（例如网络不可用），或者用户不同意自动拉取时，不使用源码，按下方"代码仓不可用处理"执行。

## 操作约束

| 操作 | 约束 |
|---|---|
| 上板复跑（重新执行用例以复现问题） | 执行前取得用户确认，并在有 NPU 的环境执行；无 NPU 或用户不确认时跳过并说明 |
| 修改 PyPTO 源码或配置（例如开启 AiCore Print 需要修改 `tile_fwk_config.json`、`aicore_print.h` 并重新编译安装） | 执行前告知用户要修改的文件及其影响并取得确认；诊断结束后恢复原配置，并请用户复核已还原 |
| 修改用户算子代码（插入检查点、调试代码） | 只做定位所需的临时修改，记录修改位置，定位结束后还原 |
| 诊断产物 | 写入 `<log_path>` 下的子目录，不覆盖原始日志 |
| 结论 | 证据不足时不给出确定性根因，如实标注缺失项与置信度 |

## 诊断流程

```mermaid
flowchart TD
    S1["步骤1: 前置处理<br/>提取错误信息，按问题类型检查所需信息"] --> S2["步骤2: 快速定位<br/>查询已知问题"]
    S2 --> HIT{"命中?"}
    HIT -->|"精确命中: 根因+修复方案"| S5["步骤5: 输出总结"]
    HIT -->|"未命中/部分命中"| S3{"步骤3: 问题类型判断<br/>错误码/症状路由"}
    S3 --> S4["步骤4: 深度定位<br/>路由到组件分析器"]
    S4 --> S5
    S5 --> END["流程结束"]
```

### 步骤 1：前置处理

**目标**：提取错误信息，初步判定问题类型，再按该类型检查所需的故障信息。只检查该类型真正需要的信息。

**操作**：

1. 按下面的"错误信息提取优先级"提取错误信息，并记录来源。
2. 提取三类信息：错误码（`FXXXXX`、`FCXXXX`）、症状关键词（`aicore exception`、`aicpu exception`、`PRECISION_FAIL`、`mismatch`、`Segmentation fault`、`Aborted`）、负向特征（plog 中的 `COMPILE_MONITOR` 告警、超时 30 分钟仍无 ERROR 日志）。
3. 所有来源均无法提取到上述任一信息时终止诊断，提示补齐打屏日志或 plog 日志后重试。
4. 用提取到的错误码或症状，按步骤 3 的"错误码路由"和"无错误码症状判定"两张表，得到初步的问题类型。
5. 按初步的问题类型，检查下面"按问题类型检查故障信息"表中该类型需要的信息是否存在；缺失时按表中的处理方式降级，并在结论中标注。
6. 定位日志文件：plog 与 device 日志位于 `<log_path>/log/`，文件名格式为 `plog-{PID}_{timestamp}.log`、`pypto-log-{PID}_{timestamp}.log`、`device-{PID}_{timestamp}.log`，按时间戳取最新文件。
7. 如有现场记录文件，从中提取环境信息（CANN 版本、服务器类型）、代码 commit 号（作为 PyPTO 源码版本的依据）和测试命令。
8. 输出结构化首报错信息：时间戳、设备 ID、错误类型（错误码或症状关键词）、错误消息（首报错行）、来源文件与行号，以及初步的问题类型；无法提取的字段留空。

**错误信息提取优先级**（打屏日志可用时直接从中提取；缺失时按 2→5 依次尝试替代来源）：

| 优先级 | 来源 | 可提取信息 | 搜索方法 |
|---|---|---|---|
| 1 | 打屏日志 | 错误码、错误关键词、错误消息文本 | 直接读取 |
| 2 | 现场记录文件 | 打屏信息副本、错误码、测试命令 | 搜索 `FXXXXX`、`FCXXXX` 错误码及 aicore、aicpu 异常关键词 |
| 3 | plog 日志 | PyPTO 错误码、异常关键词、`COMPILE_MONITOR` 卡死判定 | `grep -E "F[0-9A-F]{5}\|aicore exception\|aicpu exception\|COMPILE_MONITOR" <log_path>/log/plog-*.log` |
| 4 | 执行日志 | Python traceback、错误消息文本 | 搜索 Error、Exception、Failed 关键词 |
| 5 | 错误摘要 | 去重后的错误行 | 直接读取 |

**按问题类型检查故障信息**：

| 信息类型 | 哪些问题需要检查 | 缺失影响 | 缺失处理 |
|---|---|---|---|
| 打屏日志 | 所有问题 | 无法直接提取错误码或症状 | 从替代来源提取；替代来源也无法提取时终止 |
| plog 日志 | 所有问题 | 编译态、执行态卡死无法判定；组件深度定位缺少证据 | 可降级，标注"plog 缺失"，置信度降一档 |
| 编译产物 | 需要深度定位的问题（machine、kernel、pass 等） | machine、kernel 深度定位缺少产物佐证 | 可降级，标注"编译产物缺失" |
| device 日志 | aicore 异常、aicpu 异常 | 无法细分异常类型 | 可降级，标注"device 日志缺失" |
| atrace | 仅 aicore 异常 | AICORE 深度定位缺少 atrace 数据 | 可降级，标注"atrace 缺失" |
| extra-info | 仅 aicore 异常 | AICORE 深度定位缺少 extra-info 数据 | 可降级，标注"extra-info 缺失" |

> **无错误码的场景**：精度问题、卡死、host coredump 等问题本身没有 `FXXXXX` 错误码，通过症状关键词或负向特征判定，不因"无错误码"而终止。

### 步骤 2：快速定位（查询已知问题）

**目标**：用错误码和关键词查询已知问题，命中时直接得到根因和修复方案。

查询方式：调用 [pypto-op-knowledge](../pypto-op-knowledge/SKILL.md)。它按错误码和关键词依次查询经验表和问题查找表，返回"症状、根因、修复方案"，两步都未命中时返回"无匹配"。

**查询流程**：

```text
查询已知问题 → 精确命中 → 获得「根因 + 修复方案」→ 短路到步骤5
         → 部分命中 → 携带候选条目进入步骤3
         → 未命中   → 进入步骤3
```

**操作**：

1. 用步骤 1 提取的错误码和关键词查询，按"错误码 + 二级关键词"（`+` 后面的部分）匹配。
2. 命中后读取对应的条目，提取"症状 → 根因 → 修复方案"，并记下条目所在的分类和章节。
3. 同一错误码在索引中出现多次（二级关键词不同）时，优先返回二级关键词匹配的条目；没有精确匹配时返回该错误码的全部候选条目，按匹配度排序。
4. 条目包含多个修复方向时，结合报错中的内存池名称（UB、L0B、L1）、dtype、场景等二级信息收窄方向。

**诊断纪律**：

1. 不得猜测根因，结论必须基于已知问题库中已验证的条目，并注明支撑结论的条目。
2. 已知问题库未覆盖的问题不得编造修复方案，进入步骤 3 继续诊断。
3. 部分命中（错误码匹配、二级关键词不完全匹配）时，把候选条目作为步骤 3 的分析起点。

> 框架测试中出现输出比对不一致（`PRECISION_FAIL`、`mismatch`）时，同样由本技能分析，结论要写明它是 PyPTO 框架的缺陷，还是测试用例中算子的写法问题。先调用 `pypto-op-knowledge` 查询：已知问题中有精度相关的条目，命中后可直接给出根因与修复方案。需要插入检查点、对比中间结果才能定位时，使用 [pypto-precision-compare](../pypto-precision-compare/SKILL.md) 中的方法；需要检查测试用例的算子写法时，使用 [pypto-precision-debug](../pypto-precision-debug/SKILL.md)。

### 步骤 3：问题类型判断

**目标**：已知问题库未命中或部分命中时，根据错误码或症状判定问题类型。

**错误码路由**（打屏中有 `FXXXXX` 错误码）：

| 错误码范围 | 问题类型 |
|---|---|
| `F0XXXX` | 外部写法问题 |
| `F1XXXX` | 框架内部错误，没有专属分析文档；其中 `F1FFFF` 按下文规则先看症状关键词 |
| `F2XXXX`~`F3FFFF` | function 组件问题 |
| `F4XXXX`~`F5FFFF` | pass 组件问题 |
| `F6XXXX` | codegen 组件问题 |
| `F7XXXX`~`F8FFFF` | machine 组件问题 |
| `F9XXXX` | simulation 组件问题 |
| `FC0XXX`~`FC2XXX` | vector 算子问题 |
| `FC3XXX`~`FC5XXX` | matmul 算子问题 |
| `FC6XXX`~`FC8XXX` | conv 算子问题 |
| `FC9XXX` | view 算子问题 |

> **`F1FFFF` 的判定顺序**：`F1FFFF` 是通用错误码（`InternalError::COMMON_INNER_ERROR`），aicore 异常和 aicpu 异常都会携带它，单凭这个错误码无法判定问题类型。打屏中出现 `F1FFFF` 时，先看同一行或同一段日志中有没有 `aicore exception`、`aicpu exception` 关键词：有，就按对应的异常处理；都没有，才归为"框架内部错误"。

**无错误码症状判定**（打屏中没有 `FXXXXX` 错误码）：

| 症状特征 | 问题类型 |
|---|---|
| 打屏有 `aicpu exception` 和 `PyPTO error` | aicpu 异常 |
| 打屏有 `aicore exception` 和 `PyPTO error` | aicore 异常 |
| plog 含 `COMPILE_MONITOR` 的 WARN 日志 | 编译态卡死 |
| 超时 30 分钟 plog 仍无 ERROR 日志 | 执行态卡死 |
| 有 host coredump 关键词（`Segmentation fault`、`Aborted`） | host coredump |
| 有精度相关关键词（`PRECISION_FAIL`、`mismatch`） | 精度问题，按步骤 2 的说明处理：先查已知问题，未解决时使用 `pypto-precision-compare` 中的方法定位 |
| 有环境相关关键词（`torch_npu` 导入失败、`ASCEND_HOME_PATH`、`npu-smi` 异常、`prepare_env`、依赖冲突） | 环境问题 |

**AICPU、AICORE 异常细分**（深度定位前阅读 device 日志）：

| 异常类型 | 判定依据 |
|---|---|
| AICPU 超时 | device 日志中有超时的 `DEV_ERROR` 和 `DEV_ASSERT` |
| AICPU ERROR | 非超时的 `DEV_ERROR` 和 `DEV_ASSERT` |
| AICPU CoreDump | device 日志中有 `signum` |
| AICORE 超时 | plog 中 `The extend info: errcode:(0,0,0)`，且 device 日志有超时的 `DEV_ERROR`、`DEV_ASSERT` |
| AICORE ERROR | plog 中 `The extend info: errcode:(x,x,x)`，且不是 `(0,0,0)` |

> device 日志缺失导致无法细分时，标注"device 日志缺失，无法细分子分支"，按整体异常给出已知问题中的候选条目，置信度降一档。

### 步骤 4：深度定位

**目标**：按步骤 3 判定的问题类型，阅读对应组件分析器文档并执行深度定位。

**路由规则**：

| 问题类型 | 路由目标 | 是否依赖上板 |
|---|---|---|
| 外部写法问题 | [external-troubleshooting.md](references/analyzers/external-dfx-analyzer/external-troubleshooting.md) | 否 |
| 环境问题 | [pypto-environment-setup](references/procedures/pypto-environment-setup/pypto-environment-setup.md) | 否 |
| function 组件问题 | [function-dfx-analyzer](references/analyzers/function-dfx-analyzer/function-dfx-analyzer.md) | 否 |
| pass 组件问题 | 后续批次提供 | 否 |
| codegen 组件问题 | [codegen-dfx-analyzer](references/analyzers/codegen-dfx-analyzer/codegen-dfx-analyzer.md) | 否 |
| machine 组件问题 | [machine-dfx-analyzer](references/analyzers/machine-dfx-analyzer/machine-dfx-analyzer.md) | 否 |
| simulation 组件问题 | [simulation-dfx-analyzer](references/analyzers/simulation-dfx-analyzer/simulation-dfx-analyzer.md) | 否 |
| vector 算子问题 | [vector-dfx-analyzer](references/analyzers/vector-dfx-analyzer/vector-dfx-analyzer.md) | 否 |
| matmul 算子问题 | [matmul-dfx-analyzer](references/analyzers/matmul-dfx-analyzer/matmul-dfx-analyzer.md) | 否 |
| aicore 异常 | 后续批次提供 | — |
| host coredump | [host-stacktrace-dfx-analyzer](references/analyzers/host-stacktrace-dfx-analyzer/host-stacktrace-dfx-analyzer.md) | 否 |
| 编译态卡死 | 后续批次提供 | 否 |
| 执行态卡死、aicpu 异常 | 无专属分析文档，按下方降级规则处理 | 否 |
| 框架内部错误（`F1XXXX`，且不带 aicore、aicpu 异常关键词） | 无专属分析文档，按下方降级规则处理 | 否 |
| conv 算子问题 | 无专属分析文档，按下方降级规则处理 | 否 |
| view 算子问题 | 无专属分析文档，按下方降级规则处理（已知问题中有 view 算子条目） | 否 |

**降级规则**（路由目标没有专属分析文档时，依次执行）：

1. 已知问题：调用 `pypto-op-knowledge`，按错误码与关键词查询经验表和问题查找表（现有 external、function、pass、codegen、machine、matmul、vector、viewop 分类）。
2. 按首报错的源码位置做静态分析（需要 `<pypto_repo>`）：从首报错中提取关键词（错误消息中的标识符、错误码、函数名），在 PyPTO 源码中搜索，定位到文件和行号；阅读该处上下文；再反查调用链（最多 3 层）；据此给出根因假设。可用的搜索命令：

   ```bash
   grep -rn "<关键词>" <pypto_repo>/framework/src --include="*.cpp" --include="*.h" --include="*.py" | head -10
   ```

   这一级只做搜索和阅读，不上板、不编译、不重新运行用例，结论的置信度不高于"中"。
3. 无法获取 PyPTO 源码，或源码中找不到对应位置时，说明该问题暂无专属的定位手段，把步骤 2 得到的候选条目作为参考输出，并在结论中标注。

需要查阅官方排障文档的完整内容时，转 [pypto-docs-search](../pypto-docs-search/SKILL.md)，按错误码找到对应的排障文档。

**子流程输出收集**：路由到的组件分析器执行完成后，收集其结构化结论（如 `AICORE_DIAGNOSIS`、`PASS_DIAGNOSIS`），其中的 matched、issue_type、confidence 在步骤 5 中直接采用。

### 步骤 5：输出总结

**目标**：汇总分析结果，按标准格式输出诊断报告。

**操作**：

1. 汇总步骤 2（已知问题命中）或步骤 4（深度定位）的分析结果。
2. 确定置信度：

   | 等级 | 判定条件 |
   |---|---|
   | 高 | 已知问题精确命中（错误码与二级关键词完全匹配），根因已验证 |
   | 中 | 已知问题部分匹配，基于组件查找表推断，或基于源码静态分析得出 |
   | 低 | 已知问题未命中，基于错误码范围和症状推断 |

3. 判定 matched 和 issue_type：步骤 4 的组件分析器给出了这两个值时直接采用；否则按经验条目标注的值；都没有时按下表判定。

   | 判定条件 | matched | issue_type |
   |---|---|---|
   | 修复方式是修改用户代码、API 调用或参数配置（如 `set_vec_tile_shapes`、`unroll_list`、量化路径选择） | `false` | `user_usage` |
   | 修复方式是修改 PyPTO 编译器源码（如 pass 算法逻辑、codegen 代码生成、machine 机器码生成） | `true` | `cann_bug` |
   | 经验条目标注为"外部写法问题" | `false` | `user_usage` |
   | 经验条目标注为"编译器缺陷" | `true` | `cann_bug` |
   | 无法判定修复方向 | `true` | `cann_bug` |

   > `matched` 的含义是"问题是否由 PyPTO 编译器引起"。编译器按设计正确报错（如 UB 溢出检测）时 `matched=false`；编译器自身有缺陷时 `matched=true`。结论中的根因摘要必须与 `matched` 的取值一致。

4. 输出诊断报告，包含以下章节：

   | 章节 | 内容 |
   |---|---|
   | 问题根因 | 明确描述定位到的根因，并给出置信度等级 |
   | 判断依据 | 至少 2 条日志证据（时间戳、设备、日志内容、来源文件）；没有日志时注明"基于已知问题库匹配" |
   | 代码依据 | 可定位时给出文件路径、函数名、行号、代码片段 |
   | 问题代码位置 | 可定位时以表格汇总代码定位信息 |
   | 修复建议 | 基于已知问题库或组件分析结果的具体修复方案 |
   | 代码版本 | 使用的 PyPTO 源码路径和提交号；使用的是自动拉取的最新代码时，说明可能与故障现场的版本不同；未使用源码时说明原因 |
   | 参考文献 | 已知问题库中的条目或组件分析文档的章节 |

## 组件代码仓路径

以下路径相对各代码仓根目录，用于把报错定位到源码。

**PyPTO 仓**（`<pypto_repo>/`）：

| 模块路径 | 说明 | 对应问题类型 |
|---|---|---|
| `framework/src/interface/` | 编译器前端入口，参数校验、function 定义、IR | `F0` 前端校验、`F2`~`F3` function |
| `framework/src/passes/` | Pass 优化层（pass_mgr、pass_check、algorithms 等） | `F4`~`F5` pass |
| `framework/src/codegen/` | 代码生成层（codegen_cce、codegen_op、stmt_mgr 等） | `F6` codegen |
| `framework/src/machine/` | 机器码生成层（compile、host、device、runtime） | `F7`~`F8` machine |
| `framework/src/machine/compile/` | AICore 编译（aicore_compiler、gen_aicore_code） | machine 阶段 AICORE 编译异常 |
| `framework/src/machine/device/` | Device 侧机器码（debug、distributed、dynamic、dump） | machine 阶段 device 侧问题 |
| `framework/src/operator/` | 算子定义（activation、normalization、quantize、models） | `FC0`~`FC8` vector、matmul、conv 算子 |
| `framework/src/adapter/` | 适配层（api、manager、stubs），对接 CANN Runtime | 编译产物在 Runtime 执行边界的问题 |
| `framework/src/cann_host_runtime/` | CANN Host 运行时对接 | 编译产物在 Runtime 执行边界的问题 |
| `framework/src/platform/` | 平台解析（parser、platform） | 平台、SoC 版本相关的编译问题 |
| `framework/src/cost_model/` | 代价模型（simulation） | 编译策略选型问题 |
| `framework/include/` | 头文件（core、ir、tilefwk、pypto_pro） | 接口定义、IR 结构 |
| `python/pypto/` | Python 层（frontend、op、ir、converter、pass_config 等） | Python API 调用、Pass 配置 |

**pto-isa 仓**（`<pto-isa_repo>/`）：

| 模块路径 | 说明 | 对应问题类型 |
|---|---|---|
| `include/pto/` | PTO 指令集头文件（comm、common、costmodel、cpu、npu） | 指令定义、PTO_ISA 关键词命中 |
| `include/pto/pto-inst.hpp` | PTO 指令定义主文件 | 指令级问题 |
| `kernels/` | 内核实现（automode、custom、manual、include） | 内核执行、TileOp、TileLibrary |

**pypto-gym 仓**（`<pypto-gym_repo>/`）：PyPTO 算子库源代码，对应算子库相关问题。

## 代码仓不可用处理

`<pypto_repo>` 不可访问时，基于日志证据给出结论，置信度自动降低一档（高→中，中→低），在报告中标注降级原因 `code_unavailable`，并说明"建议获取代码仓后二次验证"。

## 参考资料

| 文档 | 何时阅读 |
|---|---|
| [pypto-op-knowledge](../pypto-op-knowledge/SKILL.md) | 步骤 2：按错误码或关键词查询已知问题（经验表和问题查找表） |
| [analyzers/](references/analyzers/) | 步骤 4：各组件分析器文档及其问题查找表 |
| [procedures/](references/procedures/) | 定位流程与工具脚本：host 堆栈分析、workspace 内存诊断、内存重叠检测、PyPTO 环境安装 |
