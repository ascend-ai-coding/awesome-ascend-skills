---
name: external-cannbot-ops-ascendc-registry-invoke-template
description: 完整自定义算子工程模板，支持 Ascend C 与 CANNBot-DSL 两种实现语言。通过提供标准工程结构、代码模板、UT/ST 样例和多芯片架构参考，帮助快速搭建并实现
  registry-invoke 方式的自定义算子工程。当需要创建完整自定义算子工程、参考标准目录结构、补齐 UT/ST、适配多芯片架构、查找工程样例，或用 CANNBot-DSL
  编写设备侧 Kernel 并接入 aclnn 时使用。
original-name: ascendc-registry-invoke-template
synced-from: https://gitcode.com/cann/cannbot-skills
synced-date: '2026-12-11'
synced-commit: 267f44b414b6b8c1b91776d7465ecaa1d46fe624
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
工程形态相同：`op_dsl/` 写 DSL Kernel 并经 `cannbotdsl.aot.build` 发布 `provider.so`
（Host ABI v9），`op_api/` 是 ACLNN Host 层，`build.sh` 完成 publish → 编译 aclnn 层 →
打包 `.run` → 安装 → 运行示例，`tests/st/run.sh` 做端到端验收。

| 样例 | 类型 | 公式 / 说明 | 参考来源 |
|------|------|-------------|----------|
| `references/add_dsl_example/` | 逐元素（动态 N） | `y[i] = x1[i] + x2[i]`，N ∈ [1, 16Mi] | cannbot-dsl `samples/vector/add` |
| `references/reduce_dsl_example/` | 归约 | `y[m] = sum_n x[m, n]`，`vreduce_sum` 行归约 | cannbot-dsl `samples/vector/cross_entropy` |
| `references/broadcast_dsl_example/` | 广播 | `y[m, n] = x[m, n] + bias[n]` | cannbot-dsl `samples/vector/add` 扩展 |
| `references/matmul_dsl_example/` | 矩阵乘 | 固定 64×64×64 `C = A·B`（SIMT 参考实现） | cannbot-dsl `samples/matmul/matmul`（Cube 生产实现） |
| `references/attention_dsl_example/` | attention | 固定 64×64 单头 `softmax(Q·Kᵀ/√D)·V` | cannbot-dsl `samples/attention/flash_attn` |

**初始化一个 DSL 工程**：复制对应样例目录到目标路径，再全局替换算子名
（`add_dsl`→`<op>`、`AddDsl`→`<Op>`、`ADD_DSL`→`<OP>`；reduce/broadcast/matmul/attention
同理替换各自前缀），然后按样例 README 执行：

```bash
# 1) 复制样例内容到目标目录（用 /. 避免多一层嵌套）
mkdir -p <op>_dsl_example
cp -r references/add_dsl_example/. <op>_dsl_example/

# 2) 只重命名目录内的文件、替换文件内容，项目根目录名保持不变
find <op>_dsl_example -type f | while IFS= read -r f; do
  d=$(dirname "$f"); b=$(basename "$f")
  nb=${b//add_dsl/<op>}; nb=${nb//AddDsl/<Op>}; nb=${nb//ADD_DSL/<OP>}
  [ "$nb" != "$b" ] && mv -- "$f" "$d/$nb"
done
find <op>_dsl_example -type f \
  -exec sed -i 's/add_dsl/<op>/g; s/AddDsl/<Op>/g; s/ADD_DSL/<OP>/g' {} +

# 3) 构建与验证
cd <op>_dsl_example
source <cann>/set_env.sh && pip install cannbot-dsl==0.8.5
bash build.sh --example          # 发布 provider + 编译 aclnn + 打包安装 + 运行示例（RESULT: PASS）
bash tests/st/run.sh             # ST 全流程
# PATH 上的 python3 不是安装 cannbot-dsl 的解释器时：PYTHON=/path/to/python3 bash build.sh --example
```

其中 `<op>`/`<Op>`/`<OP>` 为 snake/Camel/UPPER 三种写法（如 `my_add`/`MyAdd`/`MY_ADD`）；
reduce/broadcast/matmul/attention 样例把命令里的 `add_dsl`/`AddDsl`/`ADD_DSL` 换成
对应样例的前缀即可。替换后可用 `grep -rn 'aclnn<Op>GetWorkspaceSize'` 确认新符号存在，并确认没有 `ADD_DSL_` 这类旧宏残留（新算子名本身可能带 `AddDsl` 子串，属正常）。

安装 `.run` 后可用 **ops-test-kit** 的 ACLNN 通路复验（每个样例的 `tests/ttk/` 带
`cases.csv`、自定义 `golden.py` 与 `run.sh`）：

```bash
OP_PKG=<install-root>/vendors/<op> TTK_REPO=<ops-test-kit checkout> bash tests/ttk/run.sh
```

限制：DSL 样例仅走 aclnn 直调（无 op_host Tiling、无 op_graph GE 图模式），编译目标
`dav-3510`（Ascend 950PR/950DT）；matmul/attention 样例为固定尺寸的参考实现，生产实现见
cannbot-dsl 仓对应 samples 与 `cannbot-dsl-best-practice` 技能。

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
