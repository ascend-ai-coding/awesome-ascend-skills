# AddDsl（CANNBot-DSL registry-invoke 工程模板）

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----: |
| Ascend 950PR 系列产品 | √ |
| Ascend 950DT 系列产品 | √ |
| Atlas A2 / A3 系列产品 | ×（CANNBot-DSL 目标为 dav-3510） |

## 功能说明

- 算子功能：逐元素加法。
- 计算公式：

$$
y = x1 + x2
$$

设备侧 Kernel 由 CANNBot-DSL 编写（`op_dsl/add_dsl.py`），经 `cannbotdsl.aot.build`
发布为 `provider.so`（设备二进制 + Host ABI v9 启动入口）；Host 侧只保留 ACLNN
接口层（`op_api/`），因此工程形态与 AscendC registry-invoke 工程一致，但**没有**
`op_host/` 的 tiling、`op_kernel/` 的 C++ Kernel、`op_graph/` 的 GE 图适配。

## 与 AscendC 分支（`references/add_example/`）的差异

| 维度 | AscendC 分支 | CANNBot-DSL 分支（本模板） |
|------|-------------|---------------------------|
| 设备代码 | `op_kernel/*.cpp` 手写 AscendC | `op_dsl/add_dsl.py` DSL 源码 |
| Host 注册 | `op_host/_def.cpp` + Tiling + TilingKey | 无（DSL Host ABI 自带启动参数） |
| ACLNN 实现 | `op_api/aclnn_*.cpp` 调 L0 API/kernel 注册 | `op_api/aclnn_*.cpp` 填 Host ABI 调用帧并启动 provider |
| 图模式 | `op_graph/*_proto.h`（GE IR） | 不支持（仅 aclnn 直调） |
| 多芯片 | arch22/arch35 双实现 | 仅 `ascend950` / `dav-3510` |
| 数据类型 | 由 `_def.cpp` 声明 | 由 `TensorSpec` 编译规格决定（本模板 f32） |
| 构建 | CANN CMake + `npu_op_package` | `aot.build` + CMake 编译 ACLNN 层 + 自解压 `.run` |
| UT/ST | Host/API UT + ST | ST 端到端（aclnn 示例 + CPU Golden），Host 无独立可测单元 |

## 目录结构

```
dsl_example/
├── build.sh                 # 构建入口（publish → 编译 ACLNN 层 → stage → 打包/安装/示例）
├── CMakeLists.txt           # 只编译 op_api/ 的 ACLNN Host 层
├── op_dsl/
│   ├── add_dsl.py           # DSL Kernel + @host 启动 + @aot.export 发布入口
│   └── publish_provider.py  # aot.build 收集器，产出 provider.so 与符号头
├── op_api/
│   ├── aclnn_add_dsl.h      # L2 API 头（aclnnAddDslGetWorkspaceSize / aclnnAddDsl）
│   └── aclnn_add_dsl.cpp    # L2 API 实现（Host ABI v9 调用帧 + ACL 流序）
├── examples/
│   ├── test_aclnn_add_dsl.cpp  # aclnn 两段式调用 + CPU Golden 比对
│   └── run.sh                  # 编译并运行示例
├── package/                 # .run 安装/激活/卸载/打包脚本
└── tests/st/run.sh          # ST：构建 → 安装 → 跑示例 → 校验 PASS
```

## 环境要求

| 组件 | 要求 |
|------|------|
| CANN | ≥ 9.2（已在 9.3.0 验证），`source set_env.sh` 后 `ASCEND_HOME_PATH` 可用 |
| Python | 3.10–3.13；须能 `import cannbotdsl`，可用 `PYTHON=<解释器>` 覆盖 `python3` |
| CANNBot-DSL | `pip install cannbot-dsl==0.8.5`（导入名 `cannbotdsl`） |
| torch / torch_npu | 与 CANN 匹配（示例仅在 Host 侧用 ACL，不需要 torch） |
| 编译器 | g++ ≥ 7.3、cmake ≥ 3.16 |
| 设备 | Ascend 950PR / 950DT |

## 快速验证

```bash
# 1. 加载 CANN 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 按实际安装路径

# 2. 只构建（publish + 编译 ACLNN 层 + stage）
bash build.sh --soc=ascend950 -j8
#    若 PATH 上的 python3 不是安装 cannbot-dsl 的解释器：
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
OP_PKG=<install-root>/vendors/add_dsl TTK_REPO=<ops-test-kit> bash tests/ttk/run.sh

# 只跑某个用例
OP_PKG=… TTK_REPO=… bash tests/ttk/run.sh -t add_dsl_1
```

示例输出（截取）：

```text
[INFO] [1/4] publish CANNBot-DSL provider
published AddDsl: _launch_xxxxxxxx (ABI 9, params ['x1', 'x2', 'y'])
[INFO] [2/4] build ACLNN host layer (libcust_opapi.so)
...
AddDsl aclnn example: 1024 elements, 0 mismatches, first=..., last=...
RESULT: PASS
```

ST 入口：

```bash
bash tests/st/run.sh
```

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| x1 | 输入 | 公式中的 x1 | FLOAT | ND |
| x2 | 输入 | 公式中的 x2 | FLOAT | ND |
| out | 输出 | 公式中的 y | FLOAT | ND |

约束：三张量 shape 完全一致、连续、元素数在 `Dim("N", 1, 16Mi)` 内；当前仅支持 float32。

## 扩展指引

1. **换算子名**：全局替换 `add_dsl` → 你的算子名、`AddDsl` → 对应 CamelCase；
   `op_api/aclnn_add_dsl.*` 随文件名一起改。
2. **换计算公式**：只改 `op_dsl/add_dsl.py` 的 `_add_dsl_kernel`，Host 层无需变化。
3. **换 dtype**：在 `build_program` 里按 dtype 编译，并把 `op_api` 的 dtype 校验改为支持列表；
   一个 provider 对应一种 dtype（本模板发布 f32）。
4. **换 shape 秩**：在 `op_dsl` 的 `_spec` 里声明对应 `TensorSpec`；`op_api` 按编译期
   `logicalRank` 填写 shape/stride 槽位（本模板固定 rank 1 + numel）。
5. **换核数**：`ADD_DSL_BLOCKS=32 bash build.sh -a`（默认 28，兼容 950PR/950DT）。
6. **新增 ACLNN 入口**：在 `op_api/aclnn_add_dsl.h/cpp` 复制 `aclnnAddDsl` 一对函数并改符号名。

## 已知边界

- 仅 aclnn 直调，不提供 GE 图模式（无 op proto / op_graph）。
- 无 Host Tiling：DSL 在 Kernel 内部用 `cbd.range` 做分块，启动核数在编译期固定。
- 设备代码与 CANNBot-DSL/CANN 版本绑定；升级 CANNBot-DSL 后需重新 `build.sh`。
- `.run` 为“shell stub + tar.gz”自解压包，接受 `--install-path=`，但不含 CANN 完整
  安装器的升级/回滚能力。
