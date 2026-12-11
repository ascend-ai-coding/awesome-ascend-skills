> 平台：Ascend950。本文件及其同目录资源仅用于此分支；相对脚本路径以本文件所在目录为基准。

# TileLang Ascend/PTO 性能最佳实践

按以下优先级使用事实来源：

1. 当前目标算子、TK 的 `src/cann_ops_tilelang/`、`tests/` 和公开接口约束。
2. TL 中的框架源码、`examples/ascend/` 与 `testing/ascend/`；用实际 Python 导入结果核对运行版本与参考源码是否一致。
3. `references/` 中按成熟度分类的 Python baseline、策略元数据和设计文档。

## 工作流

1. 先查目标仓库 `src/cann_ops_tilelang/` 下的同类实现和 `tests/`，优先引用当前分支已验证的调度与 API，再查框架示例或 bundled reference。
2. 在目标测试所用 Python 环境运行 `python -c 'import tilelang; print(tilelang.__file__, tilelang.__version__)'` 定位实际导入的 TileLang，再核对该版本的 API、`examples/ascend/`、`testing/ascend/` 和 PTO lowering。仅做方案评审时，说明待核验的路径和方法。
3. 容量、核数或架构影响实现时，阅读 [硬件资源与编译器有效容量发现](references/common/hardware_resource_discovery.md)，从目标设备配置确认可用核数并记录来源，再从实际 TileLang lowering 核对执行域预留。
4. 阅读 [优化点索引](references/index.md)、[模板成熟度](references/template_status.md) 和对应算子族文档；只有 `VERIFIED` 或 `PRODUCTION_REFERENCE` 可作为直接复用候选。
5. 先实现精度正确的最小路径，再根据基准数据优化。不得通过放宽容差、降低 reference 精度或跳过 shape 获得“通过”。
6. 先运行 PTO 定向精度测试：

   ```bash
   TILELANG_DEFAULT_TARGET=pto pytest <test_file> -x
   ```

7. 按公开接口合约确定测试矩阵。按 [精度与性能门禁](references/validation.md) 的顺序，在验证计划与报告中分别列出 PTO 定向精度测试、相关完整测试套、合入前项目要求的扩展测试三项。所有适用的精度门禁通过后做验收 benchmark，性能比较保持输入、dtype、warmup、repeat、设备和并发度一致。
8. 按 [精度与性能门禁](references/validation.md) 报告测试收集数、通过数、首个失败 case、shape、dtype、容差、异常类别和根因。有实测时附上 kernel latency 和基线，没有实测数据时只称“设计建议”。
9. 区分数值失败、编译失败和仓库主动抛出的 `NotImplementedError`。补齐未实现路径后从定向精度测试重新走第 6–8 步。禁止放宽容差、跳过测试或把此前通过的子集称为全量通过。

## 脚本工具

- `scripts/validate_templates.py`：默认执行结构、语法、旧路径和关键 tiling 回归；设置 `TILELANG_DEFAULT_TARGET=pto` 并传 `--npu --num-cores <已查询的AIV核数>` 时，编译运行 Broadcast、EuclideanNorm、Softmax、Scan 和 RoPE 代表用例。

## 代码准入规则

- Kernel 实现只使用 Python TileLang DSL；tiling、dispatch 与数学 reference 使用普通 Python。先从目标仓库同类算子实现 派生，再按 [模板成熟度](references/template_status.md) 选择 bundled reference。
- 不在 `@tilelang.jit` 中硬编码 `target="ascend"`；让 `TILELANG_DEFAULT_TARGET=pto` 选择 PTO，除非测试明确比较 target。
- Ascend `T.Kernel` 只使用一维 block 网格且不传 `threads=`；线程域写在 `T.SimtVF(threads=N)`。
- 执行域优先沿用同类已验证实现：规则逐元素通常使用 `T.SimdVF()`，而 Norm/Reduction 可使用仓库已验证的 `T.SimtVF + T.reduce_*`；离散索引、复杂分支或原子操作使用 `T.SimtVF()`。执行域变更必须通过精度与性能实测。
- 当前 PTO Ascend GEMM 优先沿用已验证的 L1 B `[N, K]` + `transpose_B=True`；其他布局不是 API 禁止项，但必须通过目标版本 lowering 与设备验证。首个有效 K 子 tile 清零 fp32 L0C，后续子 tile 累加。
- fp16/bf16 的归约、归一化、softmax 统计量和矩阵乘以 fp32 累加为起点。内部混合精度、HF32 和近似指令可实验，但必须保持原测试、容差和公开约定，并以正确性与同口径性能决定是否保留。
- Vector、Cube 与混合核分别使用硬件查询确认的可用 AIV、AIC 及配对资源；构建模板时显式传入核数，小任务核数不超过独立 task 数。
- Elementwise、gather/scatter 或布局转换优化必须按 [Tiling、任务与 Vector 数据流搜索](references/elementwise/tiling_task_vector_search.md) 建立任务树和有来源的 tile 边界。物理路线按完整数据路径分类：planar/scratch 中间 payload 属于 materialized transform，不能代替直接连续 load 后的寄存器重排。将 tile/task、数据流、精度和流水作为正交轴，并由同一实际激活候选裁决有交互的组合。
- UB 预算必须区分已确认的物理容量、当前 lowering 对最终 kernel body 的执行域预留和显式 buffer footprint；尤其在增加或移除 `T.SimtVF` 后重新计算。预算同时包含 buffer version、对齐 padding、常驻数据和有明确依据的安全余量。审查尾块时按 [非对齐尾块实现](references/common/tail_block_design.md) 核对 GM `valid`、UB/fragment footprint 和 lowering/精度边界用例。
- 流水任务必须按 [多版本流水设计](references/elementwise/double_buffer_design.md) 建立跨迭代依赖；所有仍存活的 buffer 都要版本化，自动分析不适用时改用显式 stage storage。是否生效以生成代码及同口径 latency/overlap 为准。
- 多轴 tile 域按 [Persistent 多轴任务映射](references/common/persistent_task_mapping.md) 核对，避免热循环中不必要的扁平索引解码。
- 归约计算较轻且非归约连续轴较宽时，按 [Reduction 宽输出轴 Tiling](references/reduce/wide_output_tiling.md) 评估合并连续输出 tile。
- 以公开接口合约确定 shape 矩阵；接口不支持任意尾块时只覆盖允许余数类，不把新 fallback 当成既有要求。同时检查 forward/backward、动态 shape、极小/极大 shape、NaN/Inf 语义和空任务边界。

## 算子族路由

| 算子族 | 首选模式 | 源码参考（复用前验证） |
|---|---|---|
| Elementwise / Quant | Persistent + UB staging + SimdVF；短记录索引变换读取 [结构参考](references/elementwise/indexed_short_record.md) | `examples/ascend/example_simdvf_per_token_cast_to_fp8.py` |
| Rowwise Reduction + Elementwise Epilogue | 精确归约轴 UB + 常驻广播参数 + SIMD fp32 归约；必须同时评估单行流水与跨行批处理，读取 [行归约与逐元素写回](references/reduce/rowwise_reduce_epilogue.md) 和 [批量短归约](references/reduce/batched_short_reduction.md) | 按目标算子验证 |
| Reduction / Norm / Softmax | fp32 累加、分层归约；按结构核对 [批量短归约](references/reduce/batched_short_reduction.md) 或 [固定小状态](references/reduce/fixed_small_state.md) | TileLang `examples/ascend/example_rmsnorm.py` |
| Transpose / Gather | 按源窗口跨度与密度选择连续 load + 寄存器重排、SIMD gather 或临时物化；不支持的路径再回退 SIMT | `testing/ascend/layout/test_ascend_l0_transpose.py`（L0 布局语义）、`tilelang/ascend/language/copy_op.py`（搬运 API），通用转置实现按目标算子核对 |
| MatMul | L1/L0C、已验证布局、K 维流水；Stream-K/full-load/SWAT 为候选 | TileLang `examples/ascend/example_gemm*.py` |
| FlashAttention | Cube/Vector 数据流、在线 softmax、fp32 状态 | TileLang `examples/ascend/flash_attention/example_mha.py` |
| TopK / irregular | SimdVF 指令或 SimtVF | `examples/ascend/example_simdvf_topk_gate.py`, `examples/ascend/example_simdvf_*topk*.py` |

## Reference 路由

从 [references/index.md](references/index.md) 选择算子族，并以 [template_status.md](references/template_status.md) 判断可用性。`EXECUTABLE_BASELINE` 只用于精度起点，`PARTIAL`/`DESIGN_ONLY` 不得描述为可直接拷贝的优化实现；状态升级必须同时留下 lowering、精度和性能证据。
