# AICore/AIVEC 异常 errcode 速查与 PC 反汇编定位

> 适用于 AIC/AIV 硬件异常（plog 含 `aicore error` / `aivec error`、EXCP DS、ERR_INFO 或异常 PC）。PC 反汇编的完整工具流程使用 `tool-npu-objdump` skill 的**异常 PC 精确反汇编**；本页只保留 errcode 判定与前置要点。
> 流程边界：本流程只处理 AIC/AIV 硬件异常，不转入稳定数值误差（ascendc-precision-debug）或普通 561xxx 运行时错误（ascendc-runtime-debug）流程。

## 进入前必须保留的故障身份字段

**同一次故障**的 `kernelName`、`TilingKey`、`AIV/AIC core type`、`EXCP DS`、`ERR_INFO`、`PC`（异常 PC 与 pc start）。

## errcode 速查

| errcode | errorStr | 含义 | 常见根因 |
| ------- | -------- | ---- | -------- |
| `0` | timeout or trap error | 超时/陷阱 | 等待同步超时（SetFlag/WaitFlag 不配对、CrossCore 同步缺失、死锁） |
| `95` | MTE access illegal GM address（subErrType=0x4，`mte error: 0x80000000`） | MTE 访问非法 GM 地址 | 越界访问（含尾块 padding 多读）→ 先做 [越界量对账](magnitude_accounting.md)，`fault_va` 恰超 `valid_range` 上界且 Δ≈对齐粒度 → 尾块 padding 契约问题 |
| `263` | address unaligned or out of bounds | 地址未对齐或越界 | GM 超 48bit、on-chip buffer 超限、DataCopy 长度未 32B 对齐 |
| `264` | address for scalar to access GM is invalid | scalar 访问 GM 地址非法 | 野指针、未初始化指针、GM 地址计算错误、上下文非法大值（→ [fused-op-error-patterns.md](fused-op-error-patterns.md) 模式G） |
| `271` | address for scalar to access internal buffer is out of bounds | scalar 访问片内 buffer 越界 | UB/L1 地址越界、TBuf 索引超限 |

> errcode 为 `0`（timeout）时，PC 指针指向的位置不一定是根因，而是超时发生时正在等待的位置；需要回溯调用链找同步缺失点。errcode `263`/`264`/`271`/`95` 时 PC 通常就是非法访问发生处。多核可能报不同 errcode，以最先报错的核为准。

## PC 反汇编前置要点

- **二进制版本必须匹配**：fatbin/aicore.o 必须是报错那一次运行所编译的版本，否则 PC 偏移对不上。
- 编译器默认产物是 fatbin（含 `.ascend.kernel` / `.aicore_binary` 等 section），不是 `*.aicore.o`；需先用 `msobjdump -l <fatbin>` 列出再 `msobjdump -e <fatbin> -o ./out` 提取 device ELF。
- 从 plog 取 `pc start`（加载基址）与 `current`（报错 PC）→ 计算二进制内偏移 `offset = current - pc_start` 基址部分 → 用符号表校验入口 → `llvm-objdump -d --source --print-imm-hex` 反汇编后按 offset 定位报错指令/函数。
- 调用 `tool-npu-objdump` skill 的**异常 PC 精确反汇编**完成该流程：由它完成 OPP 对象筛选、ERR_INFO PC 核验、`_mix_aiv`/`_mix_aic` 物理符号选择，并使用匹配 CANN 版本的 `llvm-objdump` 生成窄指令窗口。
- `errcode=0` 时回溯调用链；其余 errcode 直接看命中指令。
- 内核源码不可见（融合二进制）时不得把缺陷直接归到可见的 host 代码：标注"缺陷位于内核执行体"并用 PC 反汇编兜底。
