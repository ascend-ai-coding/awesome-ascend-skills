# 融合算子（通算融合）错误模式与代码位置索引（崩溃 / 卡死侧）

> 适用于通算融合算子（通信 + 计算融合，如 MC2 系列：AllGatherMatmul / AlltoAllMatmul / MatmulReduceScatter / MoeDistribute / mega_moe 等）的崩溃、卡死、硬件错误、越界类问题。
> 本页只保留崩溃/卡死侧模式：**C（逻辑/分支）、D（尾核尾块/Tiling 边界）、G（上下文非法）、J（健壮性 coredump）、K（尾块 padding 越界）**；拦截/量化/精度/规格/约束冲突类模式已按问题类别归入对应通用 skill，见下表。
> 算子目录映射与代码层次（`op_api` / `op_host` / `op_kernel` / `op_graph`）见 `ascendc-mc2-best-practice` 的 `references/foundations/hccl-matmul/codebase_map.md`、`op_architecture.md` 与 `ascendc-code-review/references/mc2-*.md`，本页不复述。

---

## 模式去向表（先按症状分流）

| 模式 | 问题类别 | 归属 skill / 文件 |
|------|---------|------------------|
| A 拦截逻辑缺陷（误拦截 / 漏拦截） | 校验过严、合法输入被拒 | ascendc-runtime-debug/references/interception_and_capacity.md §2 |
| B 精度计算错误（尾块/转换/scale 对齐/量化分支） | 数值精度 | ascendc-precision-debug（patterns/ 模式卡） |
| **C 代码逻辑 / 分支错误** | 崩溃、错误输出 | 本页 |
| **D 尾核尾块 / Tiling 边界** | 越界、精度 | 本页 |
| E 量化参数错误（量化契约校验） | 参数校验矩阵 | ascendc-runtime-debug/references/interception_and_capacity.md §5 |
| F Tiling 覆盖不足 | 策略选择 / 覆盖 | ascendc-runtime-debug/references/interception_and_capacity.md §6 |
| **G 算子上下文 / 融合参数非法** | 多核 AIC/AIVEC 硬件错误 | 本页 |
| H World-Size 依赖精度（offsetScale 双路径） | 精度 | ascendc-precision-debug/patterns/quant-scale-multipath-divergence.md |
| I 外部约束冲突（capture 模式同步操作被拒） | 运行时约束 | ascendc-runtime-debug/references/external_constraint_conflict.md |
| **J 健壮性测试崩溃（编译期 coredump）** | host 崩溃 | 本页 |
| **K 尾块 padding GM 越界（errcode=95）** | 内存越界 | 本页 + [magnitude_accounting.md](magnitude_accounting.md) §1.1 |
| L UB 容量溢出拦截（EZ1008） | 容量 / 规格 | ascendc-runtime-debug/references/interception_and_capacity.md §3 |
| M 硬件规格超限（CCU 256M 等） | 能力边界（非代码缺陷） | ascendc-runtime-debug/references/interception_and_capacity.md §4 |

---

### 模式C：代码逻辑/分支错误

**高发算子**：MatmulAllReduce、GroupedMatmulAllReduce、QuantAllReduce、AlltoAllvQuantGroupedMatMul

| 问题 | 代码位置 | 搜索模式 |
|------|---------|---------|
| memcpy_s 失败 | `op_tiling/*_tiling_base.cpp` 中 `postTiling` | `grep -rn "memcpy_s.*failed\|postTiling" <op>/op_host/op_tiling/` |
| Tiling 对齐不足 | `op_tiling/*_tiling_base.cpp` BuildTilingData | `grep -rn "not aligned\|align.*8\|TilingBuffer" <op>/op_host/op_tiling/` |
| 量化分支遗漏 | `op_tiling/*_tiling_base.cpp` quant 分支 | `grep -rn "if.*quant\|switch.*quant\|quantMode" <op>/op_host/op_tiling/` |
| D_TYPE_MAP 遗漏 | `op_tiling/*_tiling_base.cpp` D_TYPE_MAP | `grep -rn "D_TYPE_MAP\|out_of_range" <op>/op_host/op_tiling/` |
| 默认值不合理 | `op_api/*.cpp` 参数获取 | `grep -rn "GetAttr\|GetScalarValue\|default" <op>/op_api/` |
| HCCL_BUFFSIZE 不足 | `op_tiling/*_tiling_base.cpp` 缓冲区检查 | `grep -rn "HCCL_BUFFSIZE" <op>/op_host/op_tiling/` |

### 模式D：尾核尾块/Tiling边界

| 问题 | 代码位置 | 搜索模式 |
|------|---------|---------|
| M=0/Token=0 | `op_tiling/*_tiling_base.cpp` M 计算 | `grep -rn "M.*==.*0\|empty.*tensor\|isKZero" <op>/op_host/op_tiling/` |
| 尾块 Tiling 参数 | `op_tiling/*_tiling_base.cpp` tail 计算 | `grep -rn "mTailCnt\|nTailCnt\|kTailCnt" <op>/op_host/op_tiling/` |
| 尾块 Kernel 处理 | `op_kernel/arch*/*.h` tail 路径 | `grep -rn "tailBlock\|mTailMain\|nTailMain\|tail.*process" <op>/op_kernel/` |
| 三维合轴 | `op_tiling/*_tiling_base.cpp` flatten | `grep -rn "flatten\|merge.*axis\|3d\|batchDim" <op>/op_host/op_tiling/` |
| 分形对齐 | `op_tiling/*_tiling_base.cpp` baseM/N/K | `grep -rn "BaseM\|BaseN\|BaseK\|fractal.*16" <op>/op_host/op_tiling/` |

### 模式G：算子上下文 / 融合参数非法（AIC/AIVEC 硬件错误优先查）

> **典型机理**：通算融合算子的通信上下文（如 `Mc2MoeContext`）由上层**融合 Pass / GE 图融合**生成，作为 kernel 输入 `ctxPtr`/`mc2Context` 传入，**kernel 只是消费方**。融合 Pass 迁移产生非法 context 时，kernel 解析出的 `epRankId`/`epHcclBuffer_` 非法 → 多核 AIC/AIVEC 硬件错误。**根因在上层融合参数生产，不在算子内部 Kernel/Tiling 逻辑**，优先于模式 B/C/D 排查。

**高发算子**：分布式系列（MoeDistributeDispatch/Combine 系列）、AlltoAllvGrouped、GroupedMatmul 等上下文由融合 Pass 合并而来的融合算子。

**典型信号（命中 ≥2 个即强烈指向模式G）**：

| 信号 | 日志/现象 | 说明 |
|------|----------|------|
| **多核同时 AIC 异常** | 40+ core 同时报 `SU_ERROR_T0_0`/`AIVEC error` | 所有核一起挂 = 输入上下文/数据非法，而非单核局部逻辑 |
| **非法大值的上下文字段** | `epRankId` 出现 `0xCxxxxxxx`（如 3254796624）、`rankId` 异常 | 合法 epRankId 应为 0~rankSize |
| **context 字段访问报错** | `Failed to get win content`、`Mc2Exception` | 读 context 内 `epHcclBuffer_`/win 内容时越界/非法 |
| **次生 tiling 损坏** | tiling 参数出现异常值（地址位被踩） | 多为 context 非法后 kernel 执行异常的次生结果 |

**诊断流程**：

```text
AIC 硬件错误 + 上下文来源可疑？
├─ [1] 确认是否为融合算子 + 上下文为外部输入
│   ├─ kernel Init 签名含 mc2Context/GM_ADDR ctx 参数？（grep InitAndCheck / context_holder）
│   └─ context 结构定义？（如 mc2_moe_context.h 的 struct Mc2MoeContext{epRankId; epHcclBuffer_[];}）
├─ [2] 核对非法值合理性：epRankId 是否超出 0~epWorldSize-1；epHcclBuffer_ 是否落在合法 GM 范围；
│       对比合法运行（同 shape 换架构/版本通过）的 context 值
├─ [3] 关联上层生产方：定位 op_graph/ 与 gen_task 的 context 生成/传递路径，查 fusion pass 兼容性问题
└─ [4] 确认根因归属：context 非法但 kernel 消费逻辑正确 → 模式G（联动 ge/ascendc）；
        context 合法但 kernel 消费逻辑错误 → 回到模式 C/B
```

**定位原则**：多核 AIC + 非法上下文值 → 先做单根因假设（context 非法），把 tiling 损坏 / win content failed 当作次生现象，勿在 Kernel 内逐个找内存越界。

**搜索命令**：

```bash
# 定位 context holder 与 kernel 消费入口
grep -rn "InitAndCheck\|context_holder\|mc2Context_\|GM_ADDR.*Context" <op>/op_kernel/
# 定位 context 结构定义
grep -rn "struct Mc2MoeContext\|epRankId\|epHcclBuffer" <op>/common/ <op>/op_kernel/
# 定位 context 生产/传递路径（图融合/GenTask）
grep -rn "Mc2MoeContext\|GetContext\|ctxPtr\|Context" <op>/op_graph/ <op>/op_host/op_tiling/ --include="*.cpp"
```

**上下文解析函数索引**：

| 函数 | 作用 | 典型文件 |
|------|------|---------|
| `InitAndCheck(GM_ADDR ctxPtr, ...)` | kernel 入口消费上层传入 context 指针 | `op_kernel/*context_holder*.h`（如 `mc2_moe_context_holder.h`） |
| `mc2Context_ = (Mc2Aclnn::Mc2MoeContext*)ctxPtr` | 由外部指针强转获取 context | 各 `*context_holder*.h` |
| `GetEpRankId / GetEpHcclBuffer` | 解析 context 内通信字段，非法值时崩溃 | 各 `*context_holder*.h` |
| `Init(GM_ADDR mc2Context, ...)` | kernel Init 签名中的 context 入参 | `op_kernel/*.h`（如 `moe_distribute_dispatch_v2.h`） |

### 模式J：健壮性测试崩溃（编译期 coredump，infershape 空指针优先查）

> **典型场景**：健壮性测试（`atc --singleop`，json 构造异常参数）触发 atc 主进程 coredump。易被异常参数 `group_size=0` 锚定为 tiling 除零（SIGFPE），实际根因是健壮性 json **未提供 x1QuantMode/x2QuantMode attr**，infershape 中 `attrs->GetAttrPointer(...)` 返回 nullptr 后裸解引用（SIGSEGV）——崩溃在 **infershape 阶段，执行流根本到不了 tiling**。修复：为 `attrs`、`allToAllAxes->GetData()` 等补 `OPS_CHECK_NULL_WITH_CONTEXT` 判空。
> **编译期 host 流水线：infershape → tiling → TBE 编译**，infershape 崩溃则 tiling 不可达。

**高发算子**：AlltoAllMatmul、MatmulAlltoAll（同族算子同模式）；任何含可选 attr 的融合算子 infershape 均为高危区。

**典型信号（命中 ≥2 个即强烈指向模式J）**：

| 信号 | 日志/现象 | 说明 |
|------|----------|------|
| **异常测试标记** | 问题描述含【异常测试】/健壮性测试，json 含非法/缺失参数 | 健壮性测试标准构造：改值 + 删项 |
| **无业务错误码崩溃** | 仅 `TBE Subprocess[task distribute] raise error[], main process disappeared!` 或 atc coredump | 无 LOGE/E89999 等业务错误码可循 |
| **编译期转换场景** | `atc --singleop` 转换崩溃 | host 侧编译路径直接执行，无运行时防护 |
| **崩溃机制未证实** | 无 core 栈回溯、无信号类型信息 | 除零/空指针/越界从现象上不可区分，需枚举+差分 |

**健壮性测试输入模型（失效源分两类，缺项类更高频）**：

| 失效源类型 | 构造方式 | host 侧后果 | 高危 API |
|-----------|---------|------------|---------|
| **缺项类（第一高频）** | 删除可选 attr / 可选输入 / value 列表项 | `GetAttrPointer` 返回 **nullptr**；可选输入指针为 **nullptr** | `attrs->GetAttrPointer(idx)`、`context->GetAttrs()`、`attrs->GetData()`、`GetOptionalInputDesc` |
| **异常值类** | group_size=0、axes=[-2,-1]、越界 dim、非法 dtype | 传入校验/公式计算段，可能触发除零、越界、死循环 | 校验函数、公式化 tiling 计算 |

> ⚠️ `GetAttrPointer` 对**未设置的 attr 返回 nullptr 而非报错**，后续 `*x1QuantMode`、`x1QuantMode->`、`func(x1QuantMode)` 均为空指针解引用。异常值类假设（如除零）成立的前提是"缺项类已排除 + 执行流可达"。

**诊断流程**：

```text
异常测试 + 编译期 coredump？
├─ [1] 定崩溃阶段（铁律：infershape → tiling → TBE 编译）
│   ├─ 有 core 文件/栈回溯 → gdb 取崩溃帧
│   ├─ 无栈回溯 → 检查 infershape 是否有 GRAPH_FAILED 优雅返回路径
│   └─ 有 dmesg/journal → 提取信号类型（SIGSEGV=空指针/越界，SIGFPE=除零，SIGABRT=断言）
├─ [2] 候选机制枚举（禁止单假设锁定）：空指针解引用 / 整数除零 / 数组越界 / 断言 abort，
│       每项标注触发输入特征 + 崩溃阶段 + 可达性；排序：缺项类（空指针）> 异常值类
├─ [3] 空指针高危点扫描（infershape 优先，其次 tiling）：逐个检查 GetAttrPointer / GetAttrs() /
│       ->GetData() / GetOptionalInput 返回值是否有判空防护；对照 *_def.cpp 确认哪些 attr/输入可选
├─ [4] 异常值可达性验证：从 json 推演执行流，异常值能否穿过 infershape 校验到达 tiling 计算段
├─ [5] 差分实验：group_size 正常但 attr 缺失 vs group_size=0 但 attr 齐全，单变量判定；
│       无法上机时降置信度并标注"崩溃机制未经差分验证"
└─ [6] 横向对比同族算子（如 allto_all_matmul ↔ matmul_allto_all）infershape 是否有相同裸解引用
```

**假设证伪规则（编译期 coredump 强制；自洽 ≠ 正确）**：

| 强制规则 | 内容 | 违反后果 |
|---------|------|---------|
| 先定阶段再定位代码 | 崩溃阶段（infershape/tiling/TBE）未确认前，禁止将具体代码行定为根因 | 可能定位到执行流根本到不了的代码 |
| 双候选底线 | 证据不足以区分机制时，必须保留 ≥2 个候选并写出各自证伪条件 | 单假设锁定 = 锚定偏差 |
| 可达性验证 | "能推导出全部现象"不等于真因；必须验证执行流按流水线顺序可达嫌疑行 | 自洽的假根因通过验证 |
| 显眼参数 ≠ 触发源 | json 中"传了非法值"与"删了 attr"同时存在时，必须分别评估两类失效源 | 被显眼异常值锚定 |
| 低置信度闸门 | error_code=no_match 且 code_change=no_change（无修复提交佐证）时，机制结论必须降档并标注待验证 | 错误结论一路畅通无拦截 |

**搜索命令**：

```bash
# 空指针高危点扫描（infershape 优先）
grep -n "GetAttrPointer\|GetAttrs()\|->GetData()" <op>/op_host/*_infershape.cpp
# 确认哪些 attr/输入可选（可选即可能缺失 → nullptr）
grep -n "REQUIRED\|OPTIONAL\|Attr\|Param" <op>/op_host/*_def.cpp
# 除零高危点扫描（tiling 计算段）
grep -n "% \|/ " <op>/op_host/op_tiling/*_tiling_base.cpp | grep -v "//"
# 现有空指针防护宏使用情况
grep -n "OPS_CHECK_NULL_WITH_CONTEXT\|OPS_CHECK_NULL" <op>/op_host/
# 同族算子横向对比
grep -n "GetAttrPointer" <op>*/op_host/*_infershape.cpp
```

### 模式K：尾块 padding GM 越界（AIC MTE errcode=95）

> **典型场景**（fuzz 长跑首次触发）：尾块 M 对齐 16 的 padding 行在 GM→L1 拷贝时被一并搬入，尾块位于 GM/peer buffer 边界时 padding 区域不存在（host 未分配）→ MTE 读越界（errcode=95，subErrType=0x4）。fault_va 恰超 valid_range 上界 0x4000（=16 行 × 1KB 行字节，即一个完整 padding 区域）。修复：GM→L1 只拷贝有效数据行，不拷 padding 行。

| 问题 | 代码位置 | 搜索模式 |
|------|---------|---------|
| 内核 GM→L1 拷贝含 padding 行（⭐缺陷修复点） | `<op>/op_kernel/` 尾块拷贝路径 | `grep -rn "DataCopy" <op>/op_kernel/ --include="*.h" \| grep -i "tail\|pad"` |
| 尾块 padding 对齐（host 契约侧） | `<op>/op_host/op_tiling/` 中 `paddedTailM`/`M_TAIL_ALIGN=16` | `grep -rn "M_TAIL_ALIGN\|paddedTail" <op>/op_host/op_tiling/` |
| win/peer buffer 尺寸（host 是否预留 padding） | tiling 缓冲计算（`dataSlotSize`/`winBufferSize`/`slotNum`） | `grep -rn "dataSlotSize\|winBufferSize\|bufferCount" <op>/op_host/op_tiling/` |
| peer 内存布局证据 | tiling dump 字段 `dumpInfo.peermemLayout` | `grep -rn "peermemLayout\|peermemDataSize" <op>/op_host/` |
| PC 反汇编定位 | fault kernel 二进制 + PC offset（如 mix_aic+0x33cc） | 见 [aicore-errcode-pc.md](aicore-errcode-pc.md) |

**定位原则**：

- 先做**越界量对账**：Δ = fault_va − valid_range 上界。Δ≈对齐粒度 → padding 多读（模式K 主场景）；Δ≈tile/slot → 切片错误；随机大值 → 地址计算错误；Δ≈0 → off-by-one
- **内核源码不可见（融合二进制）时禁止把 bug_code 定到 host 可见代码充数**——标注"缺陷在内核执行体（源码不可见）"，host tiling 只作关联嫌疑，并给出内核侧假设
- PC offset 反汇编优先于代码形态推断；二进制可得时必须执行
- 复现构造：M%16!=0 且尾块紧贴 GM/peer buffer 边界的 shape

---

## 根因归属原则（定界核心判别）

> **判别准则**：定界归属「**缺陷需修复方**」，而非「最先报错 / 执行检查」的检测层。

| 根因类型 | 表象（最先报错方） | 实际缺陷归属 | 处理 |
|---------|-------------------|-------------|------|
| 数据错（模式G） | Runtime/GE 报 AIC/AIVEC 硬件错误 | 上层融合 Pass 传入非法 mc2context | 查 context 来源，联动 ge/ascendc |
| 行为错（模式I） | Runtime capture 检查拒绝（EE1016/107030），GE/OPS/框架逐层传播 | 融合算子接口在 aclgraph capture 约束下执行了不允许操作（同步 rtMemcpy） | 定界归融合算子，查 `HcclAllocComResourceByTiling`/`GenerateCommContext` 是否违反约束 |

**检测层 ≠ 缺陷层**：Runtime 的 capture 检查行为符合设计、正确拒绝违规操作，属检测/拦截层；违规操作来自融合算子资源分配路径，属缺陷归属层。模式I 完整诊断流程见 ascendc-runtime-debug/references/external_constraint_conflict.md。

## 环境变量与 AIC/AIVEC 硬件错误 dump 解读

| 环境变量 | 值 | 用途 |
|---------|-----|------|
| `ASCEND_GLOBAL_LOG_LEVEL` | 1 (INFO) | 开启 Tiling 参数打印 |
| `ASCEND_MC2_DEBUG_MODE` | 1=仅CUBE, 2=仅Vector, 4=仅通信 | 分层排除 |
| `ASCEND_MC2_BATCH_INVARIANT` | 1 | BI 开关：统一 LOCAL/GATHER 路径为单 GATHER 路径（AllGatherMatmulV2 workaround） |
| `HCCL_DETERMINISTIC` | true | 确定性通信模式，等价启用 BI 开关 |

> **判别原则**：**根因判定必须以 dump 硬证据为准**，不能仅凭 plog 关键字在 Kernel 内臆测内存越界。

| dump 线索 | 解读 | 指向 |
|-----------|------|------|
| 多核（core 0~N）同时报 `SU_ERROR_T0_0`/`SC_ERR_INFO=0xffffffff` | 所有核一起异常 = 输入上下文/数据非法，而非单核局部逻辑 | 模式G / 上层参数 |
| `error code 264`（scalar 访问 GM 地址无效）/ `AIVEC error` | AI Vector core 标量访存异常，常见于解析非法地址字段 | 模式G（context 地址非法） |
| `errcode=95`（subErrType=0x4，`mte error: 0x80000000`）+ 页错误 fault_va | MTE 访问非法 GM 地址/跨设备访问超时；必须做越界量对账（fault_va − valid_range 上界） | 模式K（差值≈对齐粒度 → padding 多读优先） |
| dump 中 `epRankId`/`rankId`/`buffer` 字段为非法大值 | context 内存内容非法（融合 Pass 生成问题） | 模式G |
| dump 中 context 字段地址越界 GM | `epHcclBuffer_` 等越界访问 | 模式G |

> dump 解读原则：dump 能定位到「算子消费了非法上下文」→ 优先模式G；仅当 dump 明确指向「合法上下文下 kernel 内部逻辑错误」时才回到模式B/C。
> **PC 指针精确定位**：dump 中的 `current` PC 值可通过反汇编定位到具体出错的源码函数/行号，见 [aicore-errcode-pc.md](aicore-errcode-pc.md)（含 errcode 速查表）。
