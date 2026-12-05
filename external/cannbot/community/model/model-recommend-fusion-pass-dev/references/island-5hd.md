# 向量岛 5HD 化融合模式（Eltwise Island → NC1HWC0）


## 1. 识别特征（何时用本模式）

CNN/视觉编码类模型（conv 主导 + eltwise 激活/残差/SE 结构）命中以下任一即考虑：

- **Profiling 特征**：TransData 占设备耗时 >5%；op_summary 中 TransData 成对出现 `NC1HWC0(5D) ↔ NCHW(4D)` 互转，且数量与 conv/eltwise 边界数同量级
- **图结构特征**：Conv2D/fixpipe 子图（PartitionedCall）输出 NC1HWC0，而 GE 格式推导把整片 eltwise 算子（Relu/Add/Mul/Sigmoid/ReduceMeanD 等）判为 NCHW 4D，每个 conv↔eltwise 边界插入 1~2 个 TransData
- **fusion_result.json 特征**：`TransdataFz2FzgFusionPass` / `TransdataFzg2FzFusionPass` / `TransdataCastFusionPass` match>0 且 effect=0

## 2. 改写模式

把 elementwise vector 向量算子岛（{Relu, Add, Mul, Sigmoid, ClipByValue, Pow} + {ReduceMeanD, MaxPoolV3}）整体迁移为 NC1HWC0 5D 运行格式：

- desc：`[N,C,H,W]` → `[N, C/C0, H, W, C0]`（fp32 C0=8，910B）；origin_format/origin_shape 保持 NCHW 4D 不变
- 边界策略：4D-only 直连消费者（AvgPoolUpdate、Reshape 头部等）处插入边界 TransData；MaxPoolV3 需一并并入 C0=8 域（见 §4-4）

## 3. 两条实现路线（二选一）

| 路线 | 注册阶段 | 机制 | 依赖与风险 |
| --- | --- | --- | --- |
| 预防式 | `kAfterBuiltinFusionPass`（格式判定/TD 插入**之前**，平图无分区无 TD） | 提前把岛算子 io desc 设为 5D，GE 后续格式推导见一致格式即不插 TD，少量边界 TD 由 GE 自动补 | FE 后续阶段必须尊重预设 desc（需实测验证）；命中数更多（fixpipe 分区前的全部 Relu） |
| 矫正式 | `kAfterOriginGraphOptimize`（TD 已插入、fixpipe 子图已分区**之后**） | 对已存在 TD 做不动点分析（生产者可供 5D ∧ 消费者可收 5D 才迁移，双向回退传播），旁路删除 TD；边界 TD 显式构造 | 需处理子图边界、TD-pair 链、多消费者 TD；已进 fixpipe 子图的 Relu 天然 5D 无需处理 |

## 4. 已验证事实（避免重复发现）

1. **GE 格式值带扩展位**：`TensorDesc.GetFormat()` 返回如 `0x4000003`——低 8 位才是基格式（3=NC1HWC0），高位是标志/子格式打包位；比较一律按低 8 位；构造新 desc 时沿用 5D 参考 desc 的**原始格式值**（保留标志位），不要 `SetFormat(FORMAT_NC1HWC0)` 裸枚举
2. **GNode 句柄不可按指针比较**：`GetInDataNodesAndPortIndexs` 等每次返回新对象，`shared_ptr` 指针不等；身份判断一律按 `GetName()` 字符串
3. **AvgPoolUpdate 不可迁移**：其 TBE prebuild 拒绝 NC1HWC0（实测报 `prebuild failed`）；保持 4D，上游用边界 TD 适配
4. **MaxPoolV3 的 C0=16 域**：GE 给 MaxPoolV3 判 NC1HWC0 但 C0=16，与 conv 的 C0=8 之间出现 `5D(C0=8)→4D→5D(C0=16)` 的 **TransData 对链**（两个 TD 格式串相同、仅 C0 不同）；必须把 MaxPoolV3 并入 C0=8 域整体折叠（输入输出各跨一对 TD 直连 PC），否则既慢又踩 §4-5
5. **C0 混域精度损坏陷阱**：岛边界 TD 若与两侧 C0 不一致（格式串相同 C0 不同），可能被 GE 的 TD 消除类 pass 误判冗余删除，导致**精度损坏**；用最小模型二分定位可复现；全图统一 C0=8 后无此隐患（最终图 `c0=16 descs: 0`）
6. **标量 const 输入安全**：ClipByValue 上下界、Pow 指数等 `[1]` 标量 const 在 5D 照常广播，保留 const desc 原样即可，不必保守回退（两盲区之一）
7. **边界 TransData 构造**：用 `NamedIoNodeBuilder`（`Type("TransData").Name(...).AddInput("src", desc).AddOutput("dst", desc).Attr("src_format"/"dst_format")`）；`AddNodeByOp(generic Operator)` 因无端口声明不可用；dst desc 取被迁移算子的**旧 4D desc**（而非消费者 desc），可适配任意下游
8. **净收益按"岛"评估，不按单节点**：尾部算子（如 Pow→Reshape）单看负收益，但解锁整条串行链后整体为正；逐节点门控会错杀整链
9. **TD 删除须循环 GC**：TD-pair 链从外向内死（外层先无消费者，内层才悬空），单趟遍历会留孤儿节点
10. **axis 语义不变**：H/W 在 NCHW 4D 与 NC1HWC0 5D 中同为 axis 2/3，ReduceMeanD/MaxPoolV3/池类的 axis、ksize、strides 属性无需修改

## 5. 负结果（勿重复尝试）

| 尝试 | 结果 | 结论 |
| --- | --- | --- |
| AvgPoolUpdate 迁移 5D | TBE prebuild 拒绝 | 保持 NCHW，边界 TD 适配 |
| MatMul 头 → Conv1x1（GapHead 式改写） | fp32 下 -1%~7% | 负收益，默认不启用 |
| 逐节点净收益门控 | 错杀尾部解锁链 | 改岛级评估 |
| C0=8/16 混域交付 | 边界 TD 被误删 → 精度损坏 | 全图 C0 统一 |

## 6. 验证口径

沿用本 skill 统一验收三件套，另加两项本模式特有检查：

1. `run.sh <id> --verify`：fp32 下 max_abs 应保持 ~4e-7 量级（vs onnxruntime golden）；出现 1e-2~1e-4 量级偏差优先查 §4-5 C0 混域
2. 同口径前后 3 次取中位数，收益超噪声带（±2%~5%）才判有效
3. `--dump_graph` 或 `fusion_result.json` 确认：TransData 数量、全图无 C0=16 desc
4. pass 日志 `flipped count / removed TransData / inserted boundary TransData` 与预期一致
