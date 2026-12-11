# ReduceDsl（CANNBot-DSL registry-invoke 样例：row-wise reduce）

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----: |
| Ascend 950PR 系列产品 | √ |
| Ascend 950DT 系列产品 | √ |
| Atlas A2 / A3 系列产品 | ×（CANNBot-DSL 编译目标为 dav-3510） |

## 功能说明

逐行归约：对 (M, N) float32 张量沿最后一维求和，输出 (M,)。

$$
\mathrm{y}[m] = \sum_{n=0}^{N-1} \mathrm{x}[m, n]
$$

设备侧 Kernel 由 CANNBot-DSL 编写（`op_dsl/reduce_dsl.py`），经 `cannbotdsl.aot.build`
发布为 `provider.so`（设备二进制 + Host ABI v9 启动入口）；Host 侧只保留 ACLNN
接口层（`op_api/`）。工程形态与 AscendC registry-invoke 工程一致，但**没有**
`op_host/` 的 tiling、`op_kernel/` 的 C++ Kernel、`op_graph/` 的 GE 图适配。

## 目录结构

```
reduce_dsl_example/
├── build.sh                 # 构建入口（publish → 编译 ACLNN 层 → stage → 打包/安装/示例）
├── CMakeLists.txt           # 只编译 op_api/ 的 ACLNN Host 层
├── op_dsl/
│   ├── reduce_dsl.py          # DSL Kernel + @host 启动 + @aot.export 发布入口
│   └── publish_provider.py  # aot.build 收集器，产出 provider.so 与符号头
├── op_api/
│   ├── aclnn_reduce_dsl.h     # L2 API 头
│   └── aclnn_reduce_dsl.cpp   # L2 API 实现（Host ABI 调用帧 + ACL 流序）
├── examples/
│   ├── test_aclnn_reduce_dsl.cpp  # aclnn 两段式调用 + CPU Golden 比对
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
| 编译器 | g++ ≥ 7.3、cmake ≥ 3.16 |
| 设备 | Ascend 950PR / 950DT |

## 快速验证

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 按实际安装路径

bash build.sh --soc=ascend950 -j8     # publish + 编译 ACLNN 层 + stage
bash build.sh --example               # 打包 + 安装 + 运行 aclnn 示例（含 CPU Golden 比对）
bash tests/st/run.sh                  # ST 全流程

# PATH 上的 python3 不是安装 cannbot-dsl 的解释器时：
PYTHON=/path/to/python3 bash build.sh --example
```

安装 `.run` 后，可以用 **ops-test-kit** 的 ACLNN 层级再验一遍（自定义 Golden 在
`tests/ttk/golden.py`，用例在 `tests/ttk/cases.csv`）：

```bash
git clone https://gitcode.com/cann/ops-test-kit.git   # 或使用已有 checkout
OP_PKG=<install-root>/vendors/reduce_dsl TTK_REPO=<ops-test-kit> bash tests/ttk/run.sh

# 只跑某个用例
OP_PKG=… TTK_REPO=… bash tests/ttk/run.sh -t reduce_dsl_1
```

示例输出（截取）：

```text
[INFO] [1/4] publish CANNBot-DSL provider
published ReduceDsl: _launch_xxxxxxxx (ABI 9, params ['x', 'y'])
...
reduce_dsl: N mismatches
RESULT: PASS
```

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | 待归约的二维张量 | FLOAT | ND |
| `y` | 输出 | 逐行求和结果 | FLOAT | ND |

约束：x: (M, N)，y: (M,)；M ∈ [1, 1024]，N ∈ [64, 8192]；当前仅支持 float32、ND、连续内存。

## 实现说明

每个核按行分片：把一行的一个 64 元素 tile 搬入 UB，用 `reg.vadd` 以掩码累加到向量累加器，整行结束后用 `reg.vreduce_sum` 做二叉树归约，再 `mem_copy` 写回 GM。核心是「向量累加 + 单次归约」，避免逐元素标量读 UB。

参考来源：cannbot-dsl `samples/vector/cross_entropy`（逐行归约与在线统计模式）；本样例用 vreduce_sum 简化。

## 扩展指引

1. **改算子名**：用本目录替换目标文件，并把 `reduce_dsl`/`ReduceDsl`/`REDUCE_DSL` 全局替换为新算子名。
2. **换计算逻辑**：只改 `op_dsl/reduce_dsl.py` 的 Kernel，Host 层无需变化（签名不变时）。
3. **换 dtype**：在 `build_program` 里按 dtype 编译，并调整 `op_api` 的 dtype 校验；
   一个 provider 对应一种 dtype。
4. **换 shape**：动态维度用 `cbd.Dim`；固定 shape 样例（matmul/attention）需同步修改
   `op_api` 里的 rank/shape 校验与 Kernel 常量。
5. **接入自己的工程**：把 `op_dsl/`、`op_api/`、`package/` 拷入现有工程，或直接在
   `build.sh` 的构建链路里复用。

## 已知边界

- N ≥ 64（一个向量寄存器）；N < 64 需要补零或改为标量路径。

- 仅 aclnn 直调，不提供 GE 图模式（无 op proto / op_graph）。
- 启动核数在编译期固定（默认 28），可用 `<TYPE>_DSL_BLOCKS` 环境变量覆盖。
- 设备代码与 CANNBot-DSL/CANN 版本绑定；升级 CANNBot-DSL 后需重新 `build.sh`。
- `.run` 为“shell stub + tar.gz”自解压包，接受 `--install-path=`，不含 CANN 完整安装器的升级能力。
