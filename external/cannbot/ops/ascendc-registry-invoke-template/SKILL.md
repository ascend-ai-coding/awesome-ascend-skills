---
name: external-cannbot-ops-ascendc-registry-invoke-template
description: 完整自定义算子工程模板，支持 Ascend C 与 CANNBot-DSL 两种实现语言。通过提供标准工程结构、代码模板、UT/ST 样例和多芯片架构参考，帮助快速搭建并实现
  registry-invoke 方式的自定义算子工程。当需要创建完整自定义算子工程、参考标准目录结构、补齐 UT/ST、适配多芯片架构、查找工程样例，或用 CANNBot-DSL
  编写设备侧 Kernel 并接入 aclnn 时使用。
original-name: ascendc-registry-invoke-template
synced-from: https://gitcode.com/cann/cannbot-skills
synced-date: '2026-12-26'
synced-commit: 7f23fb638ccc59b2342048389c5f72f69c6bc769
license: UNKNOWN
---

# Ascend C / CANNBot-DSL 自定义算子增强

工程模板类技能，为算子开发者提供标准工程结构、可运行的参考实现和开发指南。

## 核心能力

- **完整示例参考** - 提供完整的、独立自包含的 AddExample 算子实现（ascend910b/ascend910_93/ascend950等多芯片架构支持、UT/ST完整测试用例）
- **高级开发技巧** - Tiling模板编程、多架构隔离
- **开发指南精要** - 从基础到进阶的开发流程和最佳实践

## 框架选择（先路由再动手）

| 需求 | 实现语言 | 参考模板 | 说明 |
|------|----------|----------|------|
| 需要 op_host 注册、Tiling/TilingKey、GE 图模式、多芯片（910B/A3/950）、Host/API UT | **Ascend C** | `references/add_example/`、`references/matmul_blaze_example/` | 完整 registry-invoke 工程（op_host + op_kernel + op_api + op_graph + UT/ST） |
| 设备逻辑用 CANNBot-DSL 表达（SIMT/SIMD、搬运、同步），只暴露 aclnn 接口 | **CANNBot-DSL** | 见下方「CANNBot-DSL 样例」5 个模板 | DSL 写 Kernel，`op_api/` 为 ACLNN Host 层，ST 端到端验证；**不提供** GE 图模式/Tiling |
| 不确定选哪种 | — | — | 需要图模式或 Host Tiling 选 Ascend C；设备逻辑可用 DSL 表达、只走 aclnn 直调选 CANNBot-DSL |

CANNBot-DSL 的编译目标为 `dav-3510`（Ascend 950PR/950DT），DSL 样例仅覆盖 `ascend950`；
环境要求与诊断见 `cannbot-dsl-env-check` / `cannbot-dsl-best-practice` 技能。

## 使用场景

| 场景 | 推荐资源 |
|------|----------|
| 首次开发算子 | `references/basic-guide.md` + `references/add_example/` |
| 实现复杂算子 | `references/advanced-guide.md` |
| 多架构适配 | `references/advanced-guide.md` → 代际隔离章节 |
| Tiling模板编程 | `references/advanced-guide.md` → Tiling模板编程章节 |
| 理解 def/TilingKey/编译宏关系 | `references/advanced-guide.md` → def 文件与 TilingKey 的协作关系 |
| 编译部署 | `references/build-deploy-guide.md` |
| binary.json dtype 配置（ops-* 仓库） | `references/binary-json-dtype-guide.md` |
| 编写UT测试 | `references/basic-guide.md` → UT验证章节 |
| 编写ST测试 | `references/st-test-guide.md` + `references/add_example/tests/st/` |
| ACLNN 接口开发 | `references/add_example/op_api/`（代码注释自表达，见下方说明） |
| 算子调用示例 | `references/example-guide.md` + `references/add_example/examples/` |
| 查阅完整代码/手写AscendC | `references/add_example/` |
| 多芯片开发 | `references/npu-arch-adapt.md`。发起时提供：芯片名、SOC version、NpuArch 值、等价于哪个已有芯片（同架构/不同架构）、算子目录路径、待适配算子列表 |
| 平台注册与架构 helper | `references/arch-registration.md`；核对工程注册方式、helper 版本、目标展开配置与链接依赖 |
| SIMT 算子开发 | `references/simt-engineering-guide.md` |
| 用 CANNBot-DSL 写设备 Kernel（逐元素/归约/广播/矩阵乘/attention） | 下方「CANNBot-DSL 样例」对应模板 + `cannbot-dsl-best-practice` 技能 |

### ACLNN 接口开发指南

基于 `add_example/op_api/` 创建新算子：

1. **文件命名**：`aclnn_{op}.h/cpp`（L2 API）、`{op}.h/cpp`（L0 API）
2. **L2 API 核心流程**：CREATE_EXECUTOR → CheckParams → Contiguous → l0op::{Op} → ViewCopy → GetWorkspaceSize
3. **L0 API 核心流程**：InferShape → IsAiCoreSupport → AllocTensor → {Op}AiCore
4. **关键修改点**：
   - 数据类型支持列表（根据算子需求调整）
   - 形状推导规则（InferShape）
   - Kernel 名称（ADD_TO_LAUNCHER_LIST_AICORE）

## 资源导航

### references/add_example/

完整的 AddExample 算子实现，包含：

```
add_example/
├── build.sh            # 构建脚本
├── CMakeLists.txt      # CMake配置
├── op_host/            # Host侧实现
│   ├── add_example_def.cpp       # 算子定义
│   ├── add_example_infershape.cpp # Shape推导
│   ├── arch22/                    # Ascend910B Tiling
│   └── arch35/                    # Ascend950 Tiling
├── op_kernel/          # Kernel侧实现
│   ├── add_example_arch22.cpp    # Ascend910B Kernel
│   ├── add_example_arch35.cpp    # Ascend950 Kernel
│   ├── arch22/                    # Ascend910B 实现头文件
│   └── arch35/                    # Ascend950 实现头文件
├── op_api/             # ACLNN接口
│   ├── aclnn_add_example.cpp/h   # L2 API（对外接口）
│   └── add_example.cpp/h         # L0 API（内部实现）
├── op_graph/           # 图模式适配
├── examples/           # 用户调用示例
│   ├── test_aclnn_add_example.cpp  # aclnn两段式调用示例
│   └── test_geir_add_example.cpp   # 图模式(GE IR)调用示例
└── tests/              # UT/ST测试
    ├── ut/             # 单元测试
    │   ├── op_host/    # Host侧UT
    │   └── op_api/     # API侧UT
    └── st/             # 系统测试
```

### references/matmul_blaze_example/

基于 blaze library 的普通 MatMul 单算子样例，包含：

```
matmul_blaze_example/
├── build.sh            # 构建脚本
├── CMakeLists.txt      # CMake配置
├── op_host/            # Host侧实现（自包含，TilingData 定义在此）
│   ├── matmul_blaze_example_def.cpp              # 算子定义
│   ├── matmul_blaze_example_infershape.cpp       # Shape推导
│   └── arch35/                                    # Ascend950 Tiling
│       ├── matmul_blaze_example_tiling.cpp        # Tiling 实现（mock stub）
│       ├── matmul_blaze_example_tiling_data.h     # TilingData 结构体（Host/Kernel 共享）
│       └── matmul_blaze_example_tiling_key.h      # TilingKey 定义
├── op_kernel/          # Kernel侧实现
│   ├── matmul_blaze_example_arch35.cpp           # Ascend950 Kernel（blaze library GemmUniversal）
│   └── include/                                   # Blaze 库依赖（由 blaze skill 拉取）
│       ├── blaze/                                 # [拉取] Blaze 库
│       └── tensor_api/                            # [拉取] tensor_api 库
├── op_api/             # ACLNN接口
│   ├── aclnn_matmul_blaze_example.cpp/h           # L2 API（对外接口）
│   └── matmul_blaze_example.cpp/h                 # L0 API（内部实现）
├── op_graph/           # 图模式适配
├── examples/           # 用户调用示例
└── tests/              # UT/ST测试
    ├── ut/             # 单元测试
    └── st/             # 系统测试
```
│   └── test_aclnn_quant_matmul_gelu_example.cpp  # aclnn两段式调用示例
└── tests/              # UT/ST测试
    ├── ut/             # 单元测试
    │   ├── op_host/    # Host侧UT
    │   └── op_api/     # API侧UT
    └── st/             # 系统测试
```

### references/basic-guide.md

基础开发指南精要：
- 工程创建与目录结构
- 算子定义（OpDef）
- Tiling实现基础
- Kernel实现基础
- 编译部署流程
- UT验证方法

### references/advanced-guide.md

高级开发指南精要：
- 核心概念与术语表
- 算子原型高级配置
- Tiling模板编程
- def 文件与 TilingKey 的协作关系
- 多硬件平台差异化注册
- 代际隔离（arch22/arch35）
- 图模式适配
- aclnn接口配置
- 常见问题与约束条件

### references/build-deploy-guide.md

编译部署指南，包含：
- build.sh 脚本使用
- CMakeLists.txt 配置
- 构建产物说明
- 安装/卸载/升级流程
- 常见问题

### references/st-test-guide.md

ST 测试开发指南，包含：
- 目录结构规范
- 完整代码模板（基于 add_example 样例）
- Mock/Real 模式切换
- CPU Golden 实现
- 精度比对函数
- 开发流程与完成标准

### references/npu-arch-adapt.md

多芯片开发指南，原则先行 + 适配清单对照：
- 核心原则（同架构复用、构建系统与代码的分工、适配范围）
- 适配清单（_def.cpp、CMakeLists、build.sh 等）
- 编译配置两种模式（列表声明 / 条件分支）
- 常见陷阱与预防

### CANNBot-DSL 样例（`references/<type>_dsl_example/`）

5 个可独立构建、安装、跑通 aclnn 示例的 CANNBot-DSL 工程模板，分别覆盖典型算子类型。
工程形态相同：`op_dsl/<op>.py` 写 DSL Kernel，并用 `@opkit.aclnn` 声明 ACLNN 入口；
`references/common/publish_opkit.py` 调 `opkit.build` **生成 ACLNN Host 源码**（`op_api/`、`op_host/`）
并发布设备二进制；`references/common/CMakeLists.txt` 把生成的包编成 `libcust_opapi.so`；
`references/common/stage_vendor.py` 装配 OPP vendor 目录（含 `binary_info_config.json`）；
`build.sh` 完成 publish → 编译 → stage → 打包 `.run` → 安装 → 运行示例，
`tests/st/run.sh` 做端到端验收。

样例不再手写 ACLNN Host 胶水：入口里的 `assert` 会变成 Host 侧参数校验，
`torch.empty_like` 等分配与 `Owner().run(...)` 设备调用由 OpKit 编译成 Host C++。
构建期依赖 `opkit`、DirectInvoke opbase（`opdev/direct_invoke_task.h` + `libnnopbase.so`）
与 `nlohmann/json.hpp`（可用 `NLOHMANN_JSON_INCLUDE_DIR` 指定）。

| 样例 | 类型 | 公式 / 说明 | 参考来源 |
|------|------|-------------|----------|
| `references/add_dsl_example/` | 逐元素（动态 N） | `y[i] = x1[i] + x2[i]`，展平后 N ∈ [1, 16Mi] | cannbot-dsl `samples/vector/add` |
| `references/reduce_dsl_example/` | 归约 | `y[m] = sum_n x[m, n]`，`vreduce_sum` 行归约 | cannbot-dsl `samples/vector/cross_entropy` |
| `references/broadcast_dsl_example/` | 广播 | `y[m, n] = x[m, n] + bias[n]` | cannbot-dsl `samples/vector/add` 扩展 |
| `references/matmul_dsl_example/` | 矩阵乘 | 固定 64×64×64 `C = A·B`（SIMT 参考实现） | cannbot-dsl `samples/matmul/matmul`（Cube 生产实现） |
| `references/attention_dsl_example/` | attention | 固定 64×64 单头 `softmax(Q·Kᵀ/√D)·V` | cannbot-dsl `samples/attention/flash_attn` |

**初始化独立 DSL 工程**

从 Skill 根目录运行 [初始化脚本](scripts/init_dsl_op.py)。选择与目标输入输出和计算方式最接近的
`--template`（`add`、`reduce`、`broadcast`、`matmul` 或 `attention`），用 PascalCase
指定算子名，输出目录必须尚不存在。建议用自定义前缀避开已有 ACLNN 符号。

```bash
python3 scripts/init_dsl_op.py --template add --name MyMul --output ./my_mul
cd my_mul
```

脚本会生成独立工程，包含 `common/` 构建和打包脚本、算子源码、ACLNN 示例和测试。
文件名、环境变量前缀、ACLNN API、CSV 和 TTK 插件类名会一起更新。
**初始化保留模板的计算逻辑**。例如从 Add 创建 MyMul 后，还需要完成以下修改。

1. **计算和接口**。在 `op_dsl/my_mul.py` 中把 `x1_ub[index] + x2_ub[index]` 改为乘法。
   若参数或形状变化，同步修改 Kernel、`@host`、`build_program()` 的 TensorSpec、
   `@opkit.aclnn` 的参数校验、输出分配和设备调用。`@aot.export` 与 `@opkit.aclnn` 的名称应一致。
2. **独立参考计算**。在 `examples/test_aclnn_my_mul.cpp` 中将 CPU Golden 改为
   `x1Host[i] * x2Host[i]`，在 `tests/ttk/golden.py` 中返回 `[x1 * x2]`。若签名变化，
   同步修改 C++ 两段式调用、非法输入检查、插件参数和 `tests/ttk/cases.csv` 的输入输出定义。
   样例用 `common/examples/aclnn_sample.h` 管理 ACL 会话、张量和设备内存。变更 dtype 时同步调整数据大小和类型。
3. **验收**。更新 README 的公式与边界，覆盖正常、边界、尾块和非法输入。
   运行 ST 和 TTK，核对实际用例数、误差和失败数。记录未验证项。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh  # 按实际安装路径调整
"${PYTHON:-python3}" -c "import cannbotdsl, opkit"
bash tests/st/run.sh  # 构建、安装、运行示例并校验
# 使用 ops-test-kit 源码目录的绝对路径
OP_PKG="$PWD/build/install/vendors/my_mul" TTK_REPO=/path/to/ops-test-kit bash tests/ttk/run.sh
```

**多分支原型合并**

本模板为每个算子保留一个 `@opkit.aclnn` 入口。白盒原型沿用同一参数顺序和输出约定，
合并时在 Kernel 内按 shape 或算法分派，在 `build_program()` 中用 `TensorSpec` 和 `Dim`
表达形状范围。需要多个编译特化时，为每个特化使用独立的 `@host` 符号。
OpKit 0.8.3 曾因同名符号拒绝 AOT 构建，见 [ops-transformer #8885](https://gitcode.com/cann/ops-transformer/issues/8885)。

**输出布局**

对紧凑 ND 输出，保留分配后的同形视图赋值（例如 `y = y.view(y.shape)`）并返回该变量。
OpKit 0.8.5 可能省略直接返回分配结果时的输出步长和偏移校验。对每个输出分别构造
有行间隙的视图和非零存储偏移视图，验证 `GetWorkspaceSize` 拒绝，不能仅凭计算结果判定。

**运行时调度**

五个向量核样例通过 `get_platform_info().vector_core_num` 取得当前平台可用核数，
再用 `min` 与构建时的正整数上限取小值。将 `block_num` 作为最后一个内部参数传入
`Owner().run(..., block_num)`，在 `cbd.compile` 中为它追加 `dtypes.int64`。
Kernel 使用 `get_block_num()` 分核，ACLNN 公共接口无需暴露核数。查询失败时终止调用。

**发布与安装验收**

`common/publish_opkit.py` 在 CMake 编译前校验 OpKit 文件清单、目标平台、发布模式、
算子与模块映射，并检查模块的 `plan.json` 和 `CMakeLists.txt`。
新版 vendor 的 `version.info` 记录 `device_abi_version=1`。验收时检查
`libcust_opapi.so` 的 ACLNN 两段式符号和 `op_impl/ai_core/tbe/kernel/config/<soc>/binary_info_config.json`
索引指向的设备文件。OpKit 路线不生成 `<op>_provider.so`，也不写 `host_abi_version=9`。

限制：DSL 样例仅走 aclnn 直调（无手写 op_host Tiling、无 op_graph GE 图模式），编译目标
`dav-3510`（Ascend 950PR/950DT）；matmul/attention 样例为固定尺寸的参考实现，生产实现见
cannbot-dsl 仓对应 samples 与 `cannbot-dsl-best-practice` 技能。OpKit 运行时限制秩 ≤ 8
（`opkit::limits::kRank`）与 NZ 布局元素数 ≤ 2^30（`opkit::limits::kTensorElements`）。

## 快速参考

### 算子开发流程

```
算子设计 → 算子定义 → Tiling实现 → Kernel实现 → 测试验证 → 编译部署
```

### 关键交付件

| 阶段 | 交付件 | 位置 |
|------|--------|------|
| 算子定义 | `{op}_def.cpp` | `op_host/` |
| Tiling | `{op}_tiling.cpp` | `op_host/arch{32,35}/` |
| TilingData | `{op}_tiling_data.h` | `op_host/arch{32,35}/` |
| TilingKey | `{op}_tiling_key.h` | `op_host/arch{32,35}/` |
| Kernel | `{op}.cpp` / `{op}_apt.cpp` | `op_kernel/` |
| L0 API | `{op}.cpp` / `{op}.h` | `op_api/` |
| L2 API | `aclnn_{op}.cpp` / `aclnn_{op}.h` | `op_api/` |
| 图模式 | `{op}_proto.h` | `op_graph/` |
| 调用示例 | `test_aclnn_{op}.cpp` / `test_geir_{op}.cpp` | `examples/` |
| UT测试 | `test_{op}_*.cpp` | `tests/ut/` |

### 芯片架构映射
参见skill：`npu-arch`

### 核函数参数顺序（固定）

```c++
__global__ __aicore__ void {op_name}(
    GM_ADDR input1,   // 输入参数
    GM_ADDR input2,
    GM_ADDR output,   // 输出参数
    GM_ADDR workspace, // workspace（固定）
    GM_ADDR tiling     // tiling（固定）
)
```

## 相关技能

- `ascendc-tiling-design` - Tiling 设计指南
- `ascendc-api-best-practices` - API使用最佳实践
- `npu-arch` - NPU架构知识
