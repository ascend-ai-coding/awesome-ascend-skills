# Host 堆栈信息分析器

> **此 Skill 遵循 DFX Skill 三步递进模型。**

## 使用场景

- Host 侧捕获异常后出现 C++ stack trace（含 `libtile_fwk_interface.so` 等二进制）
- Python traceback 涉及 PyPTO 框架内部错误
- 混合堆栈（Python + C++）需要地址到源码行映射
- 报错信息包含 `Errcode`、`Run pass failed` 等关键字

## 前置条件

1. **输入要求**：用户需提供堆栈信息（终端打屏输出、日志文件、或堆栈文件）
2. **无需 NPU**：Step 1 和 Step 2 完全离线执行

---

## Step 1：默认产物分析 —— 从已有堆栈信息中定位问题代码

> 先匹配已有问题知识库，再分析默认产物：堆栈信息、错误码、符号、二进制文件。

### Dowhat

**优先匹配已有问题知识库**，如果命中可以直接给结论跳过后续步骤。若未命中，从用户已有的堆栈信息中提取错误码、错误位置、函数符号，自动查找对应的二进制文件，尝试用现有工具（`addr2line`、`c++filt`）做地址到源码行的映射。这一步纯离线，所有信息来自用户已有产物。

### Do

**1.1 已有问题知识库匹配**

根据报错关键字（`Errcode`、`Run pass failed`、`libtile_fwk_interface.so`、特定函数名等）在以下知识库中搜索：

- 内部 Issue 跟踪系统（已知堆栈相关 issue）
- FAQ / 常见问题文档
- 历史排查案例（过往同类型堆栈报错的定位结论）

> 如果命中已知问题，直接输出结论并**跳过 Step 2 和 Step 3**。以下仅对未命中情况继续。

**1.2 收集堆栈信息**

使用 `question` 工具向用户收集以下信息（严禁猜测或使用默认值）：

- **stack_file**: 堆栈信息文件路径（如果用户已有文件）
- **stack_text**: 堆栈信息文本（如果用户只有终端输出）
- **test_case_file**: 测试用例文件路径（可选，供 Step 3 使用）

将收集的路径转换成绝对路径。

**1.3 提取错误信息**

```bash
python3 <path-to-pypto-framework-debug>/references/procedures/pypto-host-stacktrace-analyzer/scripts/extract_error_info.py <stack_file> -f
```

从堆栈信息中解析：

| 字段 | 含义 | 示例值 |
|------|------|--------|
| `Errcode` | 错误码 | `E4001` |
| `error_location` | 错误位置（file, line, func） | `pass_manager.cpp, line 128, func RunPass` |
| `error_message` | 错误消息 | `Run pass failed` |

**1.4 解析堆栈帧**

```bash
python3 <path-to-pypto-framework-debug>/references/procedures/pypto-host-stacktrace-analyzer/scripts/parse_stack.py <stack_file> -f
```

自动识别并解析：

- Python traceback：提取文件、行号、函数名
- C++ stack trace：提取二进制、符号、偏移、地址

**1.5 查找二进制文件**

```bash
python3 <path-to-pypto-framework-debug>/references/procedures/pypto-host-stacktrace-analyzer/scripts/auto_find_binary.py libtile_fwk_interface.so
```

在系统路径中自动查找 `libtile_fwk_interface.so` 等关键二进制文件的完整路径。

**1.6 符号反混淆**

从 Step 1.4 解析出的 C++ 帧中提取 mangled 符号名，使用 `c++filt` 还原为可读函数名：

```bash
python3 <path-to-pypto-framework-debug>/references/procedures/pypto-host-stacktrace-analyzer/scripts/demangle_symbols.py <mangled_symbol_1> <mangled_symbol_2> ...
```

**1.7 地址到源码行映射（初步）**

使用 Step 1.5 找到的二进制文件路径和 Step 1.4 解析出的地址列表：

```bash
python3 <path-to-pypto-framework-debug>/references/procedures/pypto-host-stacktrace-analyzer/scripts/resolve_address.py <binary_path> <address_1> <address_2> ...
```

使用 `addr2line` 尝试将地址映射到源码文件和行号。如果当前安装的二进制不带 debug 符号，映射结果可能不完整，需进入 Step 2。

**1.8 记录当前结论**

```markdown
### Step 1 结论
- 错误码：<Errcode>
- 错误位置：<file:line, func>
- 错误消息：<error_message>
- 堆栈类型：<Python traceback / C++ stack trace / 混合>
- 总帧数：<Python N 帧 / C++ M 帧>
- 关键二进制：<binary_path>
- 地址到源码映射结果：<已映射 K 个 / 未映射 J 个>
- 是否命中已知问题：<是/否>
- 是否需要 Step 2 深入分析：<是/否，及原因>
```

---

## Step 2：离线增量分析 —— Debug 编译 + 深入符号解析

> 不上 NPU 板子：编译 Debug 版本、深入符号解析、源码行映射。

### Dowhat

基于 Step 1 的堆栈解析结果，如果地址到源码行的映射不完整（当前二进制缺少 debug 符号），在**不上 NPU 板子**的前提下编译 Debug 版本 PyPTO，利用带符号的二进制做精确的 `addr2line` 映射。编译产出 whl 供 Step 3 使用。

### Do

**2.1 编译 Debug 版本 PyPTO（带符号）**

```bash
python3 <path-to-pypto-framework-debug>/references/procedures/pypto-host-stacktrace-analyzer/scripts/build_debug_pypto.py
```

编译产出带 debug 符号的 `.so` 和 whl 文件，**不安装到 NPU 环境**。

**2.2 使用 Debug 二进制做深入地址解析**

用 Step 2.1 编译出的带符号二进制替换 Step 1.5 找到的二进制，重新执行地址解析：

```bash
python3 <path-to-pypto-framework-debug>/references/procedures/pypto-host-stacktrace-analyzer/scripts/resolve_address.py <debug_binary_path> <address_1> <address_2> ...
```

**2.3 综合分析报告**

```bash
python3 <path-to-pypto-framework-debug>/references/procedures/pypto-host-stacktrace-analyzer/scripts/comprehensive_analyzer.py <stack_file> -f
```

综合分析器自动完成：

- 错误信息提取
- Python traceback 解析
- C++ stack trace 解析
- 二进制文件查找
- 符号解析与反混淆
- 源码行号映射
- 生成完整分析报告

**2.4 源码定位**

```bash
python3 <path-to-pypto-framework-debug>/references/procedures/pypto-host-stacktrace-analyzer/scripts/locate_source_code.py -b <debug_binary_path> -a <address>
```

对关键地址做精确的源码行定位。也可检查二进制是否包含 debug 符号：

```bash
python3 <path-to-pypto-framework-debug>/references/procedures/pypto-host-stacktrace-analyzer/scripts/locate_source_code.py -b <debug_binary_path> --check-debug
```

**2.5 记录当前结论**

```markdown
### Step 2 结论
- Debug 编译结果：<成功/失败>
- 产出的 whl 路径：<output_dir>/pypto-*.whl
- 精确源码映射：<file:line → function> 列表
- 错误根因定位：<具体源码文件和行号>
- 是否需要上板验证：<是/否，及原因>
```

---

## Step 3：上板增量分析 —— 安装 Debug 版本重跑验证

> 上 NPU 板子：安装 Debug 版本 PyPTO 并重新运行测试用例，获取更完整的堆栈信息。

### Dowhat

如果 Step 1/2 仍无法确定根因，或需要在真实 NPU 环境中验证堆栈分析的准确性，需要在 NPU 板子上安装 Step 2 编译好的 Debug 版本 whl，重新运行测试用例获取带 debug 符号的完整堆栈信息。

**如果当前无 NPU 板子**：以上操作需要在 NPU 环境执行，请手动执行下方 Do 中的操作。

### Do

⚠️ **需要 NPU 板子**

**3.1 安装 Step 2 编译好的 Debug whl**

```bash
pip install <step2_output_dir>/pypto-*.whl --force-reinstall --no-deps
```

**3.2 重新运行测试用例并收集新堆栈信息**

```bash
python3 <test_case_file> 2>&1 | tee /tmp/new_stack_trace.log
```

从新输出的日志中提取堆栈信息：

```bash
# 提取 C++ stack trace
grep -A 50 "libtile_fwk_interface.so" /tmp/new_stack_trace.log > /tmp/new_cpp_stack.txt

# 或提取 Python traceback
grep -A 100 "Traceback" /tmp/new_stack_trace.log > /tmp/new_python_stack.txt

# 或提取完整堆栈（包含错误信息）
grep -A 100 "Run pass failed" /tmp/new_stack_trace.log > /tmp/new_stack_trace.txt
```

**3.3 使用综合分析器分析新堆栈**

```bash
python3 <path-to-pypto-framework-debug>/references/procedures/pypto-host-stacktrace-analyzer/scripts/comprehensive_analyzer.py /tmp/new_stack_trace.txt -f
```

**3.4 对比 Step 1/2 与 Step 3 的分析结果**

对比安装 Debug 版本前后的堆栈信息，确认：

- 源码行映射是否一致
- 是否有新暴露的堆栈帧
- 根因定位是否得到验证

**3.5 记录当前结论**

```markdown
### Step 3 结论
- Debug whl 安装结果：<成功/失败>
- 新堆栈信息：<与 Step 1/2 一致 / 发现新帧>
- 源码行映射验证：<确认/不一致>
- 最终根因定位：<具体源码文件和行号>
- 修复建议：<基于根因的修复方向>
```

---

## 关键注意事项

1. **第一步不假设**：Step 1 只能基于用户已有的堆栈信息做分析，不能要求用户先编译或先重跑
2. **每步有产出**：每一步结束时必须输出"当前结论"小节，保证信息不丢失地传递到下一步
3. **Step 2 不上板**：编译 Debug 版本可以，但绝不 `pip install` 到 NPU 环境、不跑 NPU 测试
4. **Step 3 完整闭环**：安装 Debug whl → 重跑测试 → 分析新堆栈 → 对比验证
5. **路径规范**：所有路径必须使用绝对路径

---
