# BroadcastDsl（CANNBot-DSL + OpKit registry-invoke 工程模板）

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----: |
| Ascend 950PR 系列产品 | √ |
| Ascend 950DT 系列产品 | √ |
| Atlas A2 / A3 系列产品 | ×（CANNBot-DSL 目标为 `dav-3510`） |

## 功能说明

- 算子类型：广播
- 计算公式：

$$
y[m, n] = x[m, n] + bias[n]
$$

设备侧 Kernel 由 CANNBot-DSL 编写（`op_dsl/broadcast_dsl.py`）。**ACLNN Host 侧不再手写**：
`op_dsl/broadcast_dsl.py` 里的 `@opkit.aclnn("BroadcastDsl")` 入口是唯一的合同来源，OpKit 会把它的
`assert`（dtype/秩/shape/连续性/取值范围）、输出分配（`torch.empty_like` 等）与
`BroadcastDsl().run(...)` 设备调用**编译成 ACLNN Host C++ 源码**（`op_api/`、`op_host/`），
并同时发布设备二进制（`kernel/<soc>/`）。工程侧只需要把生成的包编译成
`libcust_opapi.so` 并按 OPP 规范装配 vendor 目录。

因此工程里**没有**手写的 `op_api/aclnn_*.cpp`、`op_host/` Tiling、`op_kernel/` C++ Kernel
与 `op_graph/` GE 图适配。

## 与 AscendC 分支（`references/add_example/`）的差异

| 维度 | AscendC 分支 | CANNBot-DSL + OpKit 分支（本模板） |
|------|-------------|---------------------------|
| 设备代码 | `op_kernel/*.cpp` 手写 AscendC | `op_dsl/broadcast_dsl.py` DSL 源码 |
| Host 注册 | `op_host/_def.cpp` + Tiling + TilingKey | 无手写注册；OpKit 由 DSL 入口生成 `op_host/*_tiling.cpp` / `*_binding.cpp` |
| ACLNN 实现 | `op_api/aclnn_*.cpp` 调 L0 API | OpKit 生成 `op_api/broadcast_dsl.cpp`（L0）与 `op_api/aclnn_broadcast_dsl.cpp`（L2） |
| 参数校验 | 手写 | 源码 `assert` → 生成 Host 校验（带 DSL 源位置诊断） |
| 图模式 | `op_graph/*_proto.h`（GE IR） | 不支持（仅 aclnn 直调） |
| 多芯片 | arch22/arch35 双实现 | 仅 `ascend950` / `dav-3510` |
| 数据类型 | 由 `_def.cpp` 声明 | 由 `TensorSpec` 编译规格 + 入口 `assert` 决定（本模板 f32） |
| 构建 | CANN CMake + `npu_op_package` | `opkit.build` → CMake 编译生成包 → 自解压 `.run` |
| UT/ST | Host/API UT + ST | ST 端到端（aclnn 示例 + CPU Golden）+ ops-test-kit ACLNN 用例 |

## 目录结构

仓内样例使用同级的 `../common/`。创建独立工程请在 Skill 根目录执行
`python3 scripts/init_dsl_op.py --template broadcast --name MyOp --output ./my_op`。
生成的工程自带 `common/`，可单独迁移和构建。

```text
broadcast_dsl_example/
├── build.sh                    # publish → 编译 libcust_opapi.so → stage → 打包/安装/示例
├── op_dsl/
│   └── broadcast_dsl.py               # DSL Kernel + @host 方法 + @aot.export + @opkit.aclnn 入口
├── common/                     # 独立工程携带的公共脚本
│   ├── build.sh / CMakeLists.txt  # 构建库并打包
│   ├── package/                 # 安装、激活和卸载脚本
│   ├── examples/aclnn_sample.h # 统一管理示例的 ACL 会话、张量和设备内存
│   ├── publish_opkit.py        # opkit.build：生成 ACLNN Host 源码 + 发布设备二进制
│   └── stage_vendor.py         # 装配 vendor 目录并生成 binary_info_config.json
├── examples/
│   ├── test_aclnn_broadcast_dsl.cpp   # aclnn 两段式调用 + CPU Golden 比对
│   └── run.sh                  # 编译并运行示例
├── tests/
│   ├── st/run.sh               # ST：构建 → 安装 → 跑示例 → 校验 PASS
│   └── ttk/                    # ops-test-kit ACLNN 用例（cases.csv + golden.py + run.sh）
└── README.md
```

发布产物（`build/`）：

```text
build/opkit/                    # OpKit 包：package.json / manifest.json / runtime/ / aclnn/broadcast_dsl/ / kernel/<soc>/
build/lib/libcust_opapi.so      # 由生成源码编译出的 ACLNN 库
build/stage/vendors/broadcast_dsl/   # op_api + op_impl/ai_core/tbe/kernel（含 config/<soc>/binary_info_config.json）
```

## 环境要求

| 组件 | 要求 |
|------|------|
| CANN | ≥ 9.3（已在 9.3.0 验证），`source set_env.sh` 后 `ASCEND_HOME_PATH` 可用 |
| Python | 3.10–3.13；须能 `import cannbotdsl, opkit`，可用 `PYTHON=<解释器>` 覆盖 `python3` |
| CANNBot-DSL / OpKit | 与 CANN 配套的 `cannbot-dsl` 与 `opkit`（9.3.0 自带 0.8.3） |
| DirectInvoke opbase | `${ASCEND_HOME_PATH}/x86_64-linux/include/aclnn/opdev/direct_invoke_task.h` 与 `lib64/libnnopbase.so`（OpKit runtime 依赖） |
| nlohmann/json | 需 `nlohmann/json.hpp`；`build.sh` 自动探测，也可用 `NLOHMANN_JSON_INCLUDE_DIR` 指定 |
| 编译器 | g++ ≥ 7.3、cmake ≥ 3.19 |
| 设备 | Ascend 950PR / 950DT |

`build.sh` 会检查上述依赖；`opkit-opt` 若随 wheel 安装但缺少可执行位，会自动复制一份并通过
`CANNBOT_OPKIT_OPT` 使用。

## 快速验证

```bash
# 1. 加载 CANN 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 按实际安装路径

# 2. 只构建（publish + 编译 libcust_opapi.so + stage）
bash build.sh --soc=ascend950 -j8
#    若 PATH 上的 python3 不是安装 cannbot-dsl/opkit 的解释器：
#    PYTHON=/path/to/python3 bash build.sh --soc=ascend950 -j8

# 3. 打包 .run 并安装到 build/install/
bash build.sh --install

# 4. 打包 + 安装 + 运行 aclnn 示例（含 CPU Golden 比对）
bash build.sh --example

# 一次跑完
bash build.sh -a
```

安装 `.run` 后，可以用 **ops-test-kit** 的 ACLNN 层级再验一遍（自定义 Golden 在
`tests/ttk/golden.py`，用例在 `tests/ttk/cases.csv`）：

```bash
git clone https://gitcode.com/cann/ops-test-kit.git   # 或使用已有 checkout
OP_PKG=<install-root>/vendors/broadcast_dsl TTK_REPO=<ops-test-kit> bash tests/ttk/run.sh

# 只跑某个用例
OP_PKG=… TTK_REPO=… bash tests/ttk/run.sh -t broadcast_dsl_1
```

ST 会比对正常输入的计算结果，并检查输入有 128 列而 bias 长度为 127时，
`aclnnBroadcastDslGetWorkspaceSize` 是否返回 `ACLNN_ERR_PARAM_INVALID`。

```bash
bash tests/st/run.sh
```

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| x | 输入 | 公式中的 x | FLOAT | ND |
| bias | 输入 | 按最后一维广播的偏置 | FLOAT | ND |
| y | 输出 | 公式中的 y | FLOAT | ND |

约束：x 为二维连续 float32，`M ∈ [1, 1024]`、`N ∈ [1, 16384]`；bias 为长度 N 的一维连续 float32；y 与 x 同 shape。

运行期校验全部来自 `op_dsl/broadcast_dsl.py` 中 `@opkit.aclnn` 入口的 `assert`；不满足时
`aclnnBroadcastDslGetWorkspaceSize` 直接返回 `ACLNN_ERR_PARAM_INVALID`，并带上 DSL 源位置诊断
（例如 `output metadata mismatch`、`no matching device call`）。

## 扩展指引

1. **换算子名**：用初始化脚本指定新的 PascalCase 名称，脚本同步更新文件名、ACLNN API 和 TTK 插件类名。
2. **换计算公式**：修改 Kernel、`examples/` 下的 CPU 参考计算和 `tests/ttk/golden.py`，同步更新公式说明。
3. **换 dtype**：改 `TensorSpec` 的 dtype 与入口 `assert`（生成代码会按新合同匹配设备调用）。
4. **加形状/取值约束**：在入口里加 `assert`（支持 `ndim`/`shape[i]`/`numel()`/`is_contiguous()`/
   `dtype`/标量比较与 `and`/`or`），会直接变成 Host 侧校验。
5. **加属性参数**：入口参数可注解为 `int` / `float` / `bool` / `str` / `list[int]` /
   `list[torch.Tensor]`（TensorList）/ `Optional[torch.Tensor]`，OpKit 会生成对应 ABI。
6. **设置启动上限**：`BROADCAST_DSL_BLOCKS=32 bash build.sh -a`（默认上限 28，须为正整数）。每次调用取当前平台可用的向量核数与该上限的较小值。

## 已知边界

调用方提供的输出张量须使用紧凑行优先步长，存储偏移为 0。入口将输出重新绑定为同形
`view`，让 OpKit 同时校验调用方输出的步长和偏移。直接返回分配的张量时，部分版本只校验
输出的形状和类型；仅检查输入连续性无法保证输出写入位置正确。

新版 vendor 的 `version.info` 记录 `device_abi_version=1`。验收时检查
`libcust_opapi.so` 的 ACLNN 两段式符号和 `op_impl/ai_core/tbe/kernel/config/<soc>/binary_info_config.json`
索引指向的设备文件。OpKit 路线不生成 `<op>_provider.so`，也不写 `host_abi_version=9`。

- 仅 aclnn 直调，不提供 GE 图模式（无 op proto / `op_graph`）。
- 目标仅 `dav-3510`（Ascend 950PR / 950DT），未在 A2/A3 实机验证。
- OpKit 运行时预算：秩 ≤ 8（`opkit::limits::kRank`）、NZ 布局元素数 ≤ 2^30（`opkit::limits::kTensorElements`）、
  单次 workspace ≤ 1GiB、单次设备调用绑定数 ≤ 64、prepare 循环预算 65536。
- `@opkit.aclnn` 入口只支持受限 Python 子集：参数必须全部注解、必须显式 `return` 局部
  Tensor（各分支数量一致、不得复用入参）、不支持嵌套定义 / `try` / `match`。
- 设备代码与 CANNBot-DSL / CANN 版本绑定；升级后需重新 `build.sh`。
- `.run` 为“shell stub + tar.gz”自解压包，接受 `--install-path=`，但不含 CANN 完整安装器的
  升级/回滚能力。
