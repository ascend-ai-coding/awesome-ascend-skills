> 平台：Ascend910。本文件及其同目录资源仅用于此分支；相对脚本路径以本文件所在目录为基准。

# TileLang-Ascend 算子设计文档生成

## 1. 目标

根据算子需求信息，生成一份完整的 TileLang-Ascend 算子设计文档（`design.md`），涵盖以下核心决策：

- **编程模式选型**：Developer / Expert / 混合模式
- **API 映射设计**：将数学公式拆成计算步骤，为每步标明具体的 TileLang DSL API 或原语、参数和适用模式
- **内存层级规划**：GM → L1/UB → L0 的数据搬运路径
- **Tiling 策略**：Block 划分与 Tile Shape 设计
- **循环结构**：T.Parallel / T.serial / T.Pipelined / T.Persistent 的选择
- **同步策略**：自动同步 vs 手动同步标志
- **验证方案**：Golden 函数与 L0 门槛测试计划（完整分层套件 L1/L2/Boundary 由 tilelang-op-test-design 生成）

---

## 2. 输入要求

### 必需信息

| 字段 | 说明 |
|------|------|
| 算子名称 | 如 `softmax`、`layer_norm`、`flash_attention` |
| 数学公式 | 算子的数学表达，如 $\text{softmax}(x_i) = e^{x_i} / \sum e^{x_j}$ |
| 输入张量规格 | shape、dtype |
| 输出张量规格 | shape、dtype |
| 编程模式偏好 | Developer / Expert / 混合 |
| **迁移算子路径** ⭐ | 原算子文件路径（迁移时必需），用于获取**与原实现一致的 golden 实现**——迁移正确性的判定基准 |
| **输出形状** ⭐ | 原算子输出 shape（迁移时必需），用于**输出形状匹配与输出契约证明**，如 `(N, M)` 或 `(M, N)` |

**迁移算子时必须提供原算子路径和输出形状**，否则无法证明迁移正确性：前者是 golden 实现一致性的来源（checklist #9），后者是输出形状匹配与输出契约证明的依据（checklist #10）。**缺失任一必需字段时禁止自行推断**——包括按公式推导输出形状、以公式自造的参考实现替代原算子或其 golden（布局/归约轴/转置语义可能不同，公式推导不能替代原算子的输出契约）；一律按下方提问规则补齐。详见 [tilelang-op-develop checklist.md #9 Golden 实现一致 / #10 输出形状匹配](../../tilelang-op-develop/Ascend910/references/checklist.md)。

**提问规则（必须严格遵守）**：
1. **优先使用调用方传入的字段**：若调用方（如 `tilelang-op-orchestrator` 通过 analyst 传入 `op_requirements` 结构）已经提供了字段值，**全部跳过提问**，直接进入技术约束检测和 design 生成
2. **每次只询问一个字段**：使用 `question` 工具时，`questions` 数组中只包含一个元素
3. **按表格顺序依次询问**：算子名称 → 数学公式 → 输入张量规格 → 输出张量规格 → 编程模式偏好
4. **已提供的字段跳过**：如果用户在初始请求中已提供某个字段的值，跳过该字段继续下一个
5. **示例**：
   - 第 1 次询问：只问"数学公式"
   - 用户回答后，第 2 次询问：只问"输入张量规格"
   - 以此类推

**⚠️ 当被 orchestrator → analyst Subagent 链路调度时**：
- analyst 会把 orchestrator 在 Primary 上下文预检收集到的 `op_requirements` 完整传入
- 此时 5 个必需字段应当全部已 provided，跳过整个提问环节
- 若 skill 仍发现字段歧义或缺漏，**不要**在当前 Subagent 上下文调用 `AskUserQuestion`（透传不到真实用户），而是让 analyst 返回 `partial_input` + 缺失字段名给 orchestrator，由 orchestrator 在 Primary 上下文追问

### 推荐信息

| 字段 | 说明 |
|------|------|
| 典型配置 | 常用的 shape 组合与优先级 |
| 参考实现 | PyTorch / NumPy 参考代码 |
| 性能目标 | 目标吞吐量或延迟 |
| 动态轴说明 | 哪些维度在运行时变化 |

若用户未提供**必需信息**中的任一项，通过提问补全后再继续。

---

## 3. 技术约束（必须遵守）

本项目为 TileLang-Ascend（华为昇腾 NPU），与 GPU 版 TileLang 有显著差异。外部参考实现不可直接使用，必须转换为 Ascend 兼容方案。

**生成 design.md 前必须执行强制检测**：三维 Kernel、threads 参数、动态循环边界、GPU 专用 API、GEMM 非整除、L0C 溢出等。

详细已知限制清单、强制检测规则、警告输出模板见 [references/ascend-constraints.md](references/ascend-constraints.md)。

---

## 4. 算子设计准则（必须遵守）

以下三条准则在生成 design.md 的全程中必须遵守，影响 API 映射、内存规划和 dtype 决策。

### 准则 1：UB 空间复用与扩满

设计计算块时，尽可能实现 buffer 复用，减少临时 buffer 的申请；扩大 UB 使用量，实现尽可能用满所有可用 UB 空间。

- **复用优先**：当多个计算步骤的 buffer 生命周期不重叠时，应复用同一 TBuf/TQue 而非申请新 buffer
- **扩满 UB**：在不超过 `GetCoreMemSize(UB)` 上限的前提下，增大 tile size 使 UB 利用率尽可能接近 100%
- **设计期输出**：在 design.md §4（数据规格与内存规划）中列出 buffer 复用方案和 UB 利用率估算

### 准则 2：避免不必要的 Cast

在不影响精度的条件下，不考虑额外的数据类型转换（即 Cast 操作）。

- **默认不 Cast**：若输入为 fp16/bf16 且该 dtype 下 API 支持直接计算，则不做 fp16→fp32→fp16 的升降精度往返
- **精度优先例外**：当某步计算在当前 dtype 下会导致精度丢失（如 Softmax 的 reduce 在 fp16 下精度不足），才允许 Cast 到更高精度
- **设计期输出**：在 design.md §3（API 映射设计）中标注每步是否需要 Cast 及理由

### 准则 3：优先使用内置库算子或 API 接口

设计算子代码时，在保证精度及可运行的条件下，优先选择可调用的内置库算子或 API 接口的途径，可为了满足内置库算子或 API 的使用条件而进行数据类型转换。若该方法设计出的算子在最终性能测试过程中加速比低于 0.8x，则考虑将内置库算子或 API 替换为自定义步骤计算的途径。若自定义步骤计算性能更低，则仍采用内置库算子或 API 的途径。若某种途径会导致精度丢失或运行错误，则不予考虑该途径。

- **优先级**：内置库算子/API > 自定义步骤计算
- **允许为 API 做 Cast**：若内置 API 要求特定 dtype（如 Softmax API 仅支持 fp16/fp32），允许 Cast 以满足调用条件（本条优先于准则 2）
- **性能回退阈值 0.8x**：内置 API 路径加速比 < 0.8x 时，尝试自定义实现；若自定义更慢则回退到内置 API
- **精度/运行错误排除**：任一路径导致精度丢失或运行错误，立即排除该路径
- **设计期输出**：在 design.md §3（API 映射设计）中列出候选路径（内置 API vs 自定义）、各自的 dtype 要求和精度风险

---

## 5. 工作流程

### Phase 1：输入解析与算子特征分析

1. 解析算子名称与数学公式
2. 验证必需字段是否完整
3. 分析算子特征：
   - **计算类型判定**：
     - 纯 Vector（element-wise / reduction）→ 仅需 UB
     - 纯 Cube（仅 matmul）→ 需要 L1 + L0A/L0B/L0C
     - 混合（matmul + element-wise 后处理）→ 核间流水线，需要 CV 融合
     - **Host 预处理**：如 im2col 等 Python 侧预处理步骤，标明在 design 的 §1 和 §4 中
     - **稀疏 MLA 注意力变体**：算子名 `SparseFlashMla`，或输入含 `cmp_kv` / `cmp_sparse_indices` 时（`sinks`/`metadata` 为辅助信号），先做场景判定——SWA / DSpark / HCA / CSA 由输入张量存在性唯一确定（arch22 = A2/A3/910B）。命中即先读 [references/decision-tree.md](references/decision-tree.md) §2「稀疏 MLA 注意力变体结构选型」强制分支与 `examples/sparse_flash_mla_design.md` 权威示例（910B 硬件验证）；**覆盖范围门禁**：TileLang 设计完整支持 SWA / HCA，CSA（块粒度索引 gather）为显式扩展点，未覆盖必须在「风险点」声明且 wrapper 显式抛 `NotImplementedError`，禁止静默降级
     - **硬约束预检**：`D=512`、`KV_N=1`（K/V 共享存储）、`N1 % BLOCK_H == 0`；`BLOCK_H` 由 L0C 容量倒推（PV tile `[BLOCK_H, D]` fp32 ≤ 128KB，D=512 时 BLOCK_H=32），head 维以 32 行分块循环
     - **CV 同步不变量**（attention 类 CV 融合必查）：双段/分块 KV 循环为动态边界时用 `T.serial` 不用 `T.Pipelined`；全部跨 pipe 拷贝集中在**一个 serial 循环**（AUTO_CV_SYNC 按 workspace 配对 cube/vec 同步点计数，拆循环即破坏不变量）；AIV 写 P 必须先于 AIC 的 PV gemm（防环形跨核等待）；kernel body 内 helper 函数的语句会被 trace 静默丢弃（仅返回 TIR 表达式的标量 helper 可用），语句必须直写
     - **im2col 设计记号**：可用 `T.tile.im2col(dst_l0a, src_l1, image_shape, kernel, stride, dilation, padding, pos_m, pos_k, valid_m, valid_k)` 表达 NC1HWC0 L1 → L0A tile
     - **实现门禁**：`T.tile.im2col` 仅供 design 使用，当前未注册、不可编译或执行；实现阶段不得视为可用 API
     - **Conv 类算子（conv2d / img2col+GEMM）强制分支**：
       - **结构选型优先级**：direct 1x1 flipped GEMM（1x1 conv 的 im2col 是恒等变换，x NCHW 本身即 `[K=Ci, M=H*W]` 操作数；适用 `kH=kW=1, s=1, p=0, Ci%C0==0, (H*W)%C0==0`——对齐约束源于 B 操作数 raw x `[Ci, H*W]` Nd2Nz 加载的 32B 行对齐（C0=32B/元素宽，fp16/bf16=16），H*W 非对齐须回落 normal/fused；命中即省 wrepack + im2col 两级发射，重叠场景严格优于 fused）> fused img2col（LoadData3D 随路展开，用 `T.tile.im2col` 设计记号表达；适用 `Ci%C0==0` 且 xNz+B 面板 ≤ 480KB）> normal im2col 物化；判定顺序与 `examples/conv2d-template.md` `select_mode` 一致：先判 direct → 再判 fused → 否则 normal；满足 fused/direct 条件却退回 normal 时，必须在 design.md「风险点」中写明理由
       - **禁止默认标量逐元素 gather** 的 im2col 设计；k'=(ci,kh,kw) 解码必须按段连续块/向量化表达，标量仅限平台限制豁免场景且须注明理由
       - **dtype 适配强制声明**：fp32 走原生 fp32 cube / bf16 拆分替代等适配时，design.md 必须含「保留的优化结构清单」——fused/normal 模式、零标量、批量转置、epilogue 跨行块处理逐项标注 保留/丢弃+理由
       - **权重 repack 可缓存**：repack 结果是（weight 内容, shape, dtype）的确定函数，design.md 中标注可由 host 侧 LRU 缓存，推理场景跳过重复 repack
   - **复杂度级别**：
     - 单步（如 element-wise add）→ 无循环、单次搬运
     - 多步（如 softmax = max + sub + exp + sum + div）→ 多次计算、可能需要中间缓冲
     - 融合（如 flash attention = GEMM + softmax + GEMM）→ 核间协作、流水线
   - **动态 shape 判定**：是否存在运行时才确定的维度
4. **非整除场景预判**：检查输入 shape 是否可能不被 block size 整除。`T.ceildiv(M, block_M)` 对非整除或 `M < block_M` 返回 ≥1（非零），`T.copy` 已支持动态 shape 切片自动处理尾块，**不需要 host padding**。用 `T.ceildiv` + 动态切片 `T.copy(A[m:m+valid, ...])`，参考 `examples/chunk_gated_delta_rule/expert_chunk_gated_delta_rule.py:107-108`。仅当多个 group 共享同一输出 buffer 时需注意尾块写入竞态——用 metadata 的 valid_m 字段限制写入范围 `T.copy(C_L0, Y[m:m+valid_m, ...])`
5. **多 group 输出竞态约束**（grouped 类算子）：当多个 group 共享同一输出 buffer（紧凑排列，不 padding）时，尾块按 block_M 整块写会溢出到隔壁 group 的区域，导致竞态条件（执行顺序不确定→结果不确定）。解法：metadata 记录每组 valid_m，kernel 用 `T.copy(C_L0, Y[m_start : m_start + valid_m, ...])` 只写有效行（分组尾块必须启用 valid_m 限定写入范围，禁止整块直写）。metadata 任务表字段约定参考 `examples/grouped_gemm/example_grouped_gemm_fwd.py` 的 block_metadata[2]（valid_m 字段）。
6. **数据重排成本建模**：按 [references/ascend-constraints.md](references/ascend-constraints.md) §4.2 为每条路径和最大/关键 case 计算 DMA/GM
   标量访问/地址解码/并行度；不能只给 tile shape，不计算 transaction 数量。

### Phase 2：信息收集

**必须执行强制步骤 0：搜索本项目同类实现**。详细工具调用、信息收集步骤、禁止行为见 [references/info-sources.md](references/info-sources.md)。

### Phase 3：生成 design.md

> **⚠️ 生成 design.md 时必须遵守 [references/ascend-constraints.md](references/ascend-constraints.md) §5「Host 侧 Buffer 操作约束」**。下游
> `tilelang-op-develop` 会再次校验；违规设计在 Stage 2 返回 `[DESIGN_ERROR]`。

基于 [examples/design-template.md](examples/design-template.md) 模板，填充所有章节。
以下 11 节必须全部填充。介绍设计文档的核心环节时，按模板顺序说明编程模式选型（§2）、
API 映射设计（§3）、数据规格与内存规划（§4）和 Tiling 策略（§5），并写明各节的设计产物。

1. 概述
2. 编程模式选型
3. API 映射设计（公式拆解 → 逐步映射到具体 TileLang API 或原语并填写参数与模式 → 计算伪代码）
4. 数据规格与内存规划
5. Tiling 策略（非整除时用输入、输出两侧显式 valid extent/BufferRegion；前端负责
   按这些动态切片裁剪搬运，**不代表尾块无需设计**；host 侧不允许 padding + crop）
6. 循环与调度结构
7. 同步策略
8. CV 融合设计（**按模式分支**：Developer 默认消除 workspace/vid——`threads=2` + 片上直连，不产出 workspace 规格；仅 Expert/混合或复杂场景回退才设计 workspace + `workspace_idx`。详见 design-template.md §8.2）
9. 验证方案（Golden + **L0 门槛测试计划** + **性能可行性哨兵**；除规则
   shape 外，至少包含每条路径最坏 dtype/最大任务数的用户关键 case，并给出单 case 超时预算；
   完整分层套件 L1/L2/Boundary 交由 `tilelang-op-test-design`）。若算子支持
   NaN/Inf，精度方案必须声明位置敏感比较：特殊值用“有限值 + 稀疏特殊值”的
   混合输入，先严格比较 NaN/正 Inf/负 Inf mask，再只对有限值应用数值容差；
   禁止使用全 NaN/全 Inf 输入作为唯一特殊值用例，因为数据重排或索引错误可能被掩盖
10. 风险点与注意事项
11. 交付清单

### Phase 4：质量自检

**⚠️ 首要检查：host 侧 Buffer 操作合规性（违反则立即修订，不得继续）**

核对 design.md 的完整 host 路径是否只含经证明不物理化的 metadata view、kernel
调用与验证；命中真实拷贝或 aclnn 调用必须修订（详见 [references/ascend-constraints.md](references/ascend-constraints.md) §5）。

按照 [references/quality-checklist.md](references/quality-checklist.md) 中的自检清单逐项检查，确保文档质量。

### Phase 5：针对性修订

仅修正未通过自检的项目。信息确实不足的标注为「待确认」并说明原因。

### Phase 6：输出

- 将 `design.md` 输出到当前目录或用户指定路径。若文件已存在，询问是否覆盖。
- **同时产出 `proto.yaml`**（算子接口规格，模板见 [examples/design-template.md](examples/design-template.md) §11.5）：**dtype 全集取自 §9.3 精度表**（每个支持的 dtype 一行；§4.1 只给代表性 dtype，不作 dtype 全集来源）、attr 取自 §1/§4，**机械派生**写到同目录（`custom/{op}/proto.yaml`）。这是覆盖门禁 `coverage_check.py --proto` 的权威 dtype/attr 来源，**每个算子都必须产出**；`inputs[].dtype` 须与 §9.3 精度表的 dtype 行一致。

---

## 6. 算子特征分析决策树

详细决策树（Ascend 版）、平台识别、API 映射规则、NPU 硬件约束（分形限制 / 对齐要求 / 存储大小上限）见 [references/decision-tree.md](references/decision-tree.md)。

---

## 7. 信息源优先级

信息源优先级表与冲突处理原则见 [references/info-sources.md](references/info-sources.md)。

---

## 8. 错误处理

| 场景 | 处理方式 |
|------|----------|
| 用户未提供数学公式 | 提问补全，给出常见算子公式作为参考 |
| 必需字段缺失 | 列出缺失项，逐一提问 |
| API 查询无结果 | 标注为「需扩展」，在风险点中说明 |
| 目标文件已存在 | 询问用户是否覆盖或另存 |
| 算子过于复杂 | 建议拆分为多个子算子分别设计 |

---

## 9. 完成报告

文档生成完成后，按 [examples/completion-report-template.md](examples/completion-report-template.md) 输出报告。

---

## 10. 生成算子

完成报告后，询问用户是否根据此报告生成对应算子代码。

---

## 子目录索引

- [references/ascend-constraints.md](references/ascend-constraints.md) — 技术约束清单、强制检测规则、警告输出格式
- [references/decision-tree.md](references/decision-tree.md) — 算子特征分析决策树、平台识别、NPU 硬件约束、API 映射规则
- [references/quality-checklist.md](references/quality-checklist.md) — 质量自检清单
- [references/info-sources.md](references/info-sources.md) — 信息收集步骤、信息源优先级、冲突处理原则
- [references/BlockLevelDesign.md](references/BlockLevelDesign.md) — Block 级任务划分、流水骨架、workspace 与同步关系设计
- [references/attention-patterns/AttentionPatternIndex.md](references/attention-patterns/AttentionPatternIndex.md) — Attention / FlashAttention 模式路由索引（TND、paged KV、mask/causal、GQA/MQA、MLA、topk sparse、sink attention、FA 反向/FAG）
- [references/pooling/](references/pooling) — Pooling 类算子（AvgPool/MaxPool/AdaptivePool 及反向 Grad）**设计模式**：布局策略、行粒度 tile、reduce_d 快路径、adaptive 窗口、反向梯度语义（5 篇，命中路由见 §6 决策树 Pooling 分支；转译/实现篇在 tilelang2ascend-translator Pooling 类别 `references/pooling-patterns/`，含 tilelang-translation/ub-management/alignment-guards/precision-patterns/backward-implementation/grad-v2-lessons/pooling-anti-patterns）
- [examples/design-template.md](examples/design-template.md) — design.md 完整模板
- [examples/completion-report-template.md](examples/completion-report-template.md) — 完成报告输出模板
