# 量化 Scale 多路径偏移与 World-Size 依赖分歧

## 形态指引

- 量化（MXFP8/PerBlock/PerChannel 等）matmul 类算子，**identity scale（全 1.0）通过、varying scale 失败**
- 同一份 scale 数据经**不同读取路径**处理后结果不一致：本卡路径 vs 通信/远端路径、单卡 vs 多卡（world size 相关）、主路径 vs 降级路径
- 多卡场景下**跨 rank 输出 byte 不一致**（同输入、同算法应 bit-exact）；特定 world size 失败而其他 world size 通过
- 误差呈**倍数/结构性**（如整块偏大 2^k）而非随机噪声

## 根因机理

多路径各自独立计算 scale 元素的地址偏移（offset/stride/打包因子），当某一路径的乘子与其他路径不一致时，同一逻辑位置读到**错位的 scale 元素**：

- 打包因子丢失：scale 按打包粒度存储（如每个 N 位置打包 `MXFP_MULTI_BASE_SIZE`=2 个 E8M0 值），推进 N-block 时步进应为 `nOffset × pack_factor`，少乘则读到前一位置的 scale
- LOCAL/REMOTE 双路径分歧：本卡数据与对端数据由不同 Block 类处理，各自独立计算 offsetScale，一侧乘打包因子、另一侧未乘
- world size 相关：特定 WS 下两条路径的 tiling 塌缩相同，offset 必须一致但实际不同，从而暴露分歧

identity scale 下所有位置都是 1.0，读错位置仍为 1.0 → 无误差；varying scale 下读错位置得到不同值 → 量级/符号错误。这是 **scale offset 索引 bug 的决定性信号**。

## MXFP8 Scale 内存布局与 offsetScale 公式

x2_scale (E8M0) 内存布局为 `[dimZeroValue, ceil(K,64), 2]`，**dim[2]=2** 表示每个 N 位置打包 2 个 E8M0 值：

```text
x2_scale 内存（扁平视图）:
[N=0: E8M0_0, E8M0_1] [N=1: E8M0_0, E8M0_1] ... [N=n: E8M0_0, E8M0_1]
 ^--- offsetScale=0 ---^  ^-- offsetScale=2 --^      ^-- offsetScale=2*n --^
正确：推进到下一 N-block 步进 nOffset * MXFP_MULTI_BASE_SIZE
错误：用 nOffset（少乘 2）→ 读到错位的 scale 元素
```

| 场景 | 正确公式 | 典型错误 |
|------|---------|---------|
| 非转置 (!bTrans) | `offsetScale = nOffset * MXFP_MULTI_BASE_SIZE` | `offsetScale = nOffset`（少乘 2） |
| 转置 (transB) | `offsetScale = nOffset * scaleK` | `offsetScale = nOffset` |

**三层 stride 契约（host → kernel → cube）**：host tiling 从 x2_scale 真实 shape 算一次 canonical scale-view（N-stride / K-block stride / pack 因子）写进 tiling；kernel Block 用 `offsetScale = nOff × tiling.scaleNStride`；cube `SetTensorScaleB` 消费同一描述。三层各自隐式假设 stride 只在部分 WS 巧合对齐 → 必须显式化契约，使 LOCAL 与 GATHER 对同一列必得同一 scale 元素。

## 第 0 步：输入规模对账（先于一切差分）

**做任何 scale 差分之前**，先把输入 shape 换算为字节数并与硬件规格上限对照：

| 对账项 | 计算 | 对照上限 |
|--------|------|---------|
| 数据量 | M × K × dtypeBytes（含 x1/x2/输出） | 单次搬运 / 缓冲区上限 |
| 通信量 | 通信张量字节 × rankSize | 通信计算单元规格（如 CCU 256M） |
| 累加缓冲 | M × N × dtypeBytes × 份数 | L1/UB/workspace 上限 |

- 任一维度超规格 → 优先怀疑**规格超限**（模式M），转 ascendc-runtime-debug/references/interception_and_capacity.md §4 做边界差分（规格内小 shape / 压线 / 超规格三档）。
- 规模在规格内 → 才进入下面的 identity vs varying scale 差分。
- 判别：**倍数 / 结构性误差**（整块偏大 2^k、特定位置错位）→ scale offset 索引缺陷；**极端无结构偏差**（错误占比 100%、RMSE≈51.5、diff ±千万级）→ 规格超限特征，不是代码缺陷。

## 验证方法

1. **identity vs varying scale 差分**：先用全 1.0 scale（如 E8M0 全 0x7F）运行，再用逐位置变化的 scale 运行；identity PASS + varying FAIL → offset 索引 bug
2. **跨 rank byte 对比**：多卡同输入逐 byte 比对输出，diff > 0 违反 bit-exact 预期
3. **world size 扫描**：WS=2/4/8 分别运行，特定 WS 失败 → 双路径 tiling 塌缩暴露 offset 分歧
4. **单路径对照**：同类但只有单一路径的实现（或无通信的本地等价场景）作为对照；单路径 PASS + 双路径 FAIL → 双路径分歧
5. **运行时插桩**（静态分析无法确定 offsetScale 是否一致时必须插桩）：在 kernel 的 `CalcGMOffset` 或 `SetTensorScaleB` 调用前用 `AscendC::printf` dump `nOffset` 与 `offsetScale`：

```cpp
AscendC::printf("Block=%s nOff=%u offScale=%u\n",
    isGather ? "GATHER" : "LOCAL", nOffset, offsetScale);
```

WS=2 场景下 LOCAL `offScale=nOff×2`、GATHER `offScale=nOff×1` → 相同 nOff 但 offScale 不同即确诊分歧。注意：printf 影响性能仅用于调试，输出在 plog 中查看；对比时确保两路径使用相同 TCubeTiling 参数。

## 修复 pattern

显式化 scale-view 契约，让所有路径消费同一份描述：

```text
host tiling：从 scale 真实 shape 计算一次 canonical scale-view
              （N-stride / K-block stride / pack 因子）写入 tiling
kernel：     各路径统一 offsetScale = nOffset × tiling.scaleNStride
             （禁止硬编码 pack 因子或按各自假设推算）
```

## 反例（像但不是）

- scale shape/dtype 校验失败 → 属参数校验类（ascendc-runtime-debug/references/interception_and_capacity.md §5），不走本模式
- 通信 dataType 配置错误 → 属通信参数类，勿因"跨卡不一致"直接归因通信
- 数值精度不足（微小误差 1e-3 量级、非结构性）→ 属精度不足类，见同类 reduction/cast 模式

## World-Size 依赖判别矩阵（多卡融合算子双路径）

| 信号 | 指向 |
|------|------|
| WS=2 FAIL + WS=4/8 PASS | 双路径 tiling 塌缩相同时 offset 必须一致，乘子不同即暴露分歧 |
| 跨 rank 输出 byte diff > 0 | scale offset 读错元素（违反 bit-exact 预期） |
| identity scale PASS / varying scale FAIL | 确认 offset 读错位置（identity 下错位仍读到 1.0） |
| 单卡本地去量化 PASS | 排除单卡 matmul 计算缺陷 |
| x2_scale（K/N 维）触发但 x1_scale（M 维）不触发 | x2_scale 的 N 维 offset 计算 bug |

- **区分通信问题**：HCCL AllGather 本身成功完成，问题在 AllGather 之后的 matmul scale offset 计算；勿误判为 HCCL dataType 参数问题。
- **相邻类别（规格超限）**：见上方「第 0 步」——超大 shape 且误差无结构时先做规模对账，不要只在代码缺陷类别内换假设；假设被证伪后跨类别扩展假设空间（算法缺陷/规格超限/版本错配/环境）。

## 搜索命令

```bash
grep -rn "offsetScale\|offScale" mc2/common/op_kernel/mc2_quant_batch_matmul_asw_block.h
grep -rn "MXFP_MULTI_BASE_SIZE" mc2/common/ mc2/3rd/ --include="*.h" --include="*.cpp"
grep -rn "SetTensorScaleB\|SetTensorScaleA" mc2/common/op_kernel/ --include="*.h"
```

## 相关入口

- 量化参数合法性校验（runtime 侧唯一真源）：ascendc-runtime-debug/references/interception_and_capacity.md §5
- 输入规模 / 规格超限对账：ascendc-runtime-debug/references/interception_and_capacity.md §4
