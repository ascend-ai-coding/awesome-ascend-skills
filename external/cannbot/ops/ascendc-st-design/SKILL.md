---
name: external-cannbot-ops-ascendc-st-design
description: Ascend C 算子系统测试（ST）设计技能。基于 aclnn 接口文档，完成算子参数定义、测试因子提取、约束关系分析、测试用例生成（L0/L1/L2）的完整流程。当需要以下任务时使用此技能：设计算子测试用例、生成ST用例。
original-name: ascendc-st-design
synced-from: https://gitcode.com/cann/cannbot-skills
synced-date: '2026-12-05'
synced-commit: f16999bffa33160b623ab9fa7418b3624e5214ba
license: UNKNOWN
---

# Ascend C 算子测试设计

本技能提供 Ascend C 算子测试设计的完整工作流程，并输出结构化用例数据支撑算子功能和精度验证。

## 核心工作流程

### 1. 输入文件校准

从以下文档获取算子接口信息：
- 需求文档：`operators/{operator_name}/docs/REQUIREMENTS.md`
- ACLNN 接口文档：`operators/{operator_name}/docs/aclnn{OperatorName}.md`

或者指定文件路径。


**按输入契约选择工作流**

- **关联输入**。题面给出参考计算，且存在间接取样、沿轴归一化或跨张量数值约束时，执行[关联输入与参考计算](references/correlated-inputs.md)。首先在算子测试目录编写按编号回放的构造器，从公式推导可核对的边界结果，先生成定向对照，再把适用的取值配方用于不同形状的泛化行，导出分级 CSV。验收最终清单后即完成任务，无需创建中间 YAML 或运行通用因子求解器。文件位置、分级规模及容量抽样沿用本文规范。
- **独立因子**。接口可以用独立区间与离散组合描述时，依次执行下文的参数定义、因子求解和用例筛选。

### 1.1 输出路径规范

**所有测试设计结果统一存放到算子目录下**：

```
operators/{operator_name}/tests/st/
├── testcases/                    # 最终测试用例（下游直接消费）
│   ├── {operator_name}_L0_test_cases.csv
│   ├── {operator_name}_L0_coverage_report.yaml
│   ├── {operator_name}_L1_test_cases.csv
│   └── {operator_name}_L1_coverage_report.yaml
│   ├── {operator_name}_L2_test_cases.csv
└── design/                       # 测试设计中间产物
    ├── 03_参数定义.yaml
    ├── 04_测试因子.yaml
    ├── 05_约束定义.yaml
    ├── 06_求解配置.yaml
    └── 07_因子值.csv
```

**路径变量**：
- `OPS_DIR`：算子目录，`operators/{operator_name}/`
- `DESIGN_DIR`：测试设计中间产物目录，`{OPS_DIR}/tests/st/design/`
- `TESTCASE_DIR`：最终测试用例目录，`{OPS_DIR}/tests/st/testcases/`

### 2. 算子参数定义

根据参数类型定义参数规范。支持 **3 大类 6 种**参数类型：

| 类别 | type 值 | 值配置字段 |
| ---- | ------- | ---------- |
| Tensor 类 | aclTensor, aclTensorList | dtype_with_ranges |
| Array 类 | aclIntArray, aclFloatArray, aclBoolArray, aclScalarList | dtype_with_ranges |
| Scalar 类 | aclScalar, 18种标量类型（int4_t~string） | dtype_with_values |

**详细规范和模板**：参考 [parameter-definition.md](references/parameter-definition.md)

**关键要点**：
- **aclnn_name 必填**：在参数定义文件的顶层添加 `aclnn_name` 字段，值为算子的 aclnn 接口名称（从接口文档名称获取，如 `aclnnGridSampler2DBackward.md` → `aclnnGridSampler2DBackward`）
- 为每个参数定义 `name`、`type`、`required`、`io_type` 属性
- **数据类型必须完整**：从原始资料的数据类型列中完整复制所有类型，不允许遗漏
- `io_type` 字段：标识参数的输入输出类型
  - `input`：输入参数（需准备测试数据）
  - `output`：输出参数（无需定义`value_range`和`special_range/special_value`）
- Tensor 类需定义 `format`、`dimensions`；TensorList 额外需定义 `length_ranges`
- `dimensions` 取值范围：通用最小为1、最大为8，需结合算子接口文档中的维度约束（如"不超过N维"）调整。例如接口文档写"不超过8维"时取 `[1, 2, 3, 4, 5, 6, 7, 8]`；写"3维"时取 `[3]`。
- Array 类需定义 `length_ranges`
- Scalar 类需定义 `is_enum`、`dtype_with_values`
- 明确 `value_range` 和 `special_range/special_value`
- 无需定义workspaceSize和executor参数

### 2.1 value_range 定义规范

**必须覆盖的取值范围**：
1. **全量默认值**：按照 `references/parameter-definition.md` 中的默认值定义
2. **算子特定值**：根据算子功能识别的特殊值

**定义步骤**：
1. 复制默认值模板（从 parameter-definition.md）
2. 根据算子功能删除不适用的范围（如归一化操作删除负值范围）
3. 添加算子特定的约束值

**float16 全量默认值示例**：参见 [parameter-definition.md](references/parameter-definition.md) 中的「默认 value_range 定义」表。

### 3. 使用脚本自动提取测试因子

**推荐方式**：使用 `generate_test_factors.py` 脚本自动提取

```bash
python scripts/generate_test_factors.py \
    operators/{operator_name}/tests/st/design/03_参数定义.yaml \
    operators/{operator_name}/tests/st/design/04_测试因子.yaml
```

**脚本功能**：自动识别参数类型，提取所有测试因子（存在性、格式、维度、数据类型、取值范围、特殊值等），生成规范的 YAML 格式输出。

### 4. 参数依赖关系分析

解析输入资料，理解算子的数学公式及计算逻辑，提取 GetWorkspaceSize 接口中950系列产品支持的参数、参数取值范围和参数依赖关系。

**详细规范**：参考 [dependency-yaml-spec.md](references/dependency-yaml-spec.md)

**约束类型速查**：

| 类型 | 语义 | 典型场景 |
|------|------|----------|
| `calculate` | 计算约束 | 类型等值、形状计算、自引用修改、多shape广播结果(`get_broadcast_result`) |
| `broadcast_dim` | 指定维度广播 | 单维度广播兼容性 |
| `broadcast_shape` | 张量广播 | 完整形状广播（单向/双向） |
| `conditional` | 条件约束 | if-then-else 分支 |
| `match` | 匹配约束（双向） | 维度/属性双向匹配 |
| `existential` | 存在性约束 | 可选参数联动 |
| `convertible` | 可转换约束 | 类型兼容性检查 |
| `inferable_filter` | 链式依赖约束 | 多 Tensor 类型互推导 |
| `inferable` | 可推导约束 | 类型推导检查 |

**约束类型完整示例**：参考 [constraint-examples.md](references/constraint-examples.md)

#### 4.1 约束分析维度（按优先级）

在识别因子依赖关系时，按以下优先级进行分析：

1. **数据类型依赖**：类型推导链、类型等价约束、类型可转换性、类型互斥规则、精度层级关系
2. **形状依赖**：维度数约束、维度大小计算、Broadcast方向性和兼容性、指定维度值匹配
3. **数值依赖**：标量取值范围、枚举值定义域、特殊数值语义、数值精度影响
4. **存在性依赖**：可选参数联动、条件参数约束

#### 4.2 约束定义文件规范

```yaml
# 元信息
metadata:
  operator: "{算子名}"
  version: "1.0"
  description: "{算子名}算子约束关系定义"

# 因子节点定义
factors:
  {param}.{attribute}: {type: {type}, param: {param}, io_type: {io_type}}

# 约束定义
constraints:
  - id: "C-XXX-001"
    type: {constraint_type}
    # ...
```

因子节点定义和各约束类型的完整 YAML 示例见 [constraint-examples.md](references/constraint-examples.md)。

**约束设计原则**：
- `calculate` 是通用计算约束，等值场景使用 `expression: "sources[0]"`
- `expression` 仅允许受限安全语法：下标/切片、列表构造、算术/比较/布尔运算、`get_broadcast_result` 调用（仅位置参数）；结构性违规（属性访问、lambda、推导式、`eval`/`open` 等任意函数调用）将导致 `generate_factor_values.py` 报错终止，语法错误/标识符或运算符笔误/超资源上限将告警并跳过该约束（运行继续），详见 [dependency-yaml-spec.md](references/dependency-yaml-spec.md) 的「expression 安全语法白名单」
- `match` 是**双向约束**，`calculate` 是**单向计算**，语义不同不应合并
- `broadcast_shape` **不支持** `source_shape_expr` 字段；如需表达"广播到派生形状"，使用两步约束模式（见 [constraint-examples.md §4](references/constraint-examples.md)）
- 固定取值范围已在 `04_测试因子.yaml` 中定义，无需添加约束
- `sources` **不可为空** `[]`；需要自引用时可 `sources` 包含 `target` 自身

#### 4.3 检查清单

- 05_约束定义.yaml必须包含metadata、factors、constraints节点
- constraints节点中的sources不为[]；即：固定取值范围无需定义约束
- **Array 类参数的元素级约束**：检查 aclIntArray/aclFloatArray/aclBoolArray/aclScalarList 的各元素是否有独立取值要求（如某些位置必须固定值、某些位置取值范围不同），如有则需在隐式约束之后新增 calculate 约束，通过 `sources: ["param.value"]` + `target: "param.value"` + 指定索引覆盖的方式实现
- **逐条核对原始文档约束**：将原始算子文档中的每条参数说明/使用说明/约束说明逐一对照，确认是否都有对应的约束定义或已在测试因子中覆盖

### 5. 生成通用约束

**推荐方式**：使用 `generate_implicit_constraints.py` 脚本自动生成

```bash
python scripts/generate_implicit_constraints.py \
    operators/{operator_name}/tests/st/design/04_测试因子.yaml \
    operators/{operator_name}/tests/st/design/05_约束定义.yaml \
    --verbose
```

脚本自动识别需要生成隐式依赖的因子，生成三类通用隐式约束，避免重复约束（幂等性保证），并自动备份原有约束文件。

**通用依赖规则**：

1. **Tensor / TensorList 输入**：`{param}.shape` 依赖于 `{param}.dimensions`
2. **所有输入**：`{param}.value_range` 依赖于 `{param}.dtype`
3. **TensorList / Array 类**：`{param}.length` 依赖于 `{param}.length_ranges`
4. **TensorList**：`{param}.shape_list` 依赖于 `{param}.length` 和 `{param}.dimensions`
5. **Array 类**：`{param}.value` 依赖于 `{param}.length` 和 `{param}.value_range`
6. **非 Tensor 非枚举类型**：`{param}.value` 依赖于 `{param}.value_range`

### 6. 构建测试因子依赖图

**推荐方式**：使用 `generate_solver_config.py` 脚本自动生成

```bash
python scripts/generate_solver_config.py \
    operators/{operator_name}/tests/st/design/05_约束定义.yaml \
    operators/{operator_name}/tests/st/design/06_求解配置.yaml
```

脚本解析约束定义，构建因子依赖图，拓扑排序确定求解层级，识别锚点因子（入度为0）。

**输出示例**：
```yaml
solver:
  strategy: topological
  anchors:
    - batch1.dtype
    - batch1.shape
  derivation_order:
    level_0: [batch1.dtype, batch1.shape, self.dtype, ...]
    level_1: [alpha.dtype, batch2.shape, beta.dtype, out.dtype]
    level_2: [out.shape]
```

### 7. 约束求解与测试因子值生成

**推荐方式**：使用 `generate_factor_values.py` 脚本自动生成满足约束的测试因子值

```bash
python scripts/generate_factor_values.py \
    operators/{operator_name}/tests/st/design/06_求解配置.yaml \
    operators/{operator_name}/tests/st/design/05_约束定义.yaml \
    operators/{operator_name}/tests/st/design/04_测试因子.yaml \
    operators/{operator_name}/tests/st/design/07_因子值.csv \
    --max-cases 10000
```

**约束求解流程**：
1. 加载求解配置、约束定义和测试因子
2. 识别锚点因子（Level 0），独立随机采样
3. 按拓扑顺序逐层推导
4. 验证每个测试用例是否满足所有约束
5. 输出满足约束的测试因子值到 CSV 文件

**可选参数**：`--max-cases N`（最大用例数，默认10000）、`--seed N`（随机数种子）、`--verbose`

### 8. 测试用例生成（L0/L1/L2）

**推荐方式**：使用统一的 `generate_test_cases.py` 脚本

> **注意**：由于 L0 和 L1 和 L2 算法复杂度较高，建议分三步执行，并设置 **5分钟超时**。

```bash
# 步骤1: 生成 L0 用例（单因子覆盖，≤200条）
python scripts/generate_test_cases.py \
    operators/{operator_name}/tests/st/design/03_参数定义.yaml \
    operators/{operator_name}/tests/st/design/04_测试因子.yaml \
    operators/{operator_name}/tests/st/design/07_因子值.csv \
    operators/{operator_name}/tests/st/testcases/ \
    --level L0 \
    --verbose

# 步骤2: 生成 L1 用例（两两组合覆盖，500~700条）
python scripts/generate_test_cases.py \
    operators/{operator_name}/tests/st/design/03_参数定义.yaml \
    operators/{operator_name}/tests/st/design/04_测试因子.yaml \
    operators/{operator_name}/tests/st/design/07_因子值.csv \
    operators/{operator_name}/tests/st/testcases/ \
    --level L1 \
    --target-count 500 \
    --seed 42 \
    --verbose

# 步骤3: 生成 L2 用例（异常用例，每个异常场景一条用例）
python scripts/generate_test_cases.py \
    operators/{operator_name}/tests/st/design/03_参数定义.yaml \
    operators/{operator_name}/tests/st/design/04_测试因子.yaml \
    operators/{operator_name}/tests/st/design/07_因子值.csv \
    operators/{operator_name}/tests/st/testcases/ \
    --level L2 \
    --constraints-file operators/aclnnAdds/tests/st/design/05_约束定义.yaml \
    --verbose
```

**超时设置**：在调用 Bash 工具时设置 `timeout=300000`（5分钟）

**用例级别说明**：

| 级别 | 定义 | 覆盖目标 | 用例数 |
| ---- | ---- | -------- | ------ |
| L0 | 门槛用例 | 核心功能直通 | <=200 |
| L1 | 功能/精度/性能用例 | 参数BC组合测试，正常+典型边界，DFX基准测试 | 500~700 |
| L2 | 异常用例 | dtype、dim等异常 | <=20 |

**L1 可选参数**：`--target-count N`（目标用例数量，默认500）、`--seed N`（随机数种子）

**输出文件**：`{operator_name}_L0_coverage_report.yaml`、`{operator_name}_L0_test_cases.csv`（含空tensor用例）、`{operator_name}_L1_coverage_report.yaml`、`{operator_name}_L1_test_cases.csv`（含空tensor用例）、`{operator_name}_L2_test_cases.csv`

> **空tensor用例**：L0和L1用例均自动生成空tensor用例（从正常用例派生），确保算子空tensor场景覆盖。详见 [empty-tensor-guide.md](references/empty-tensor-guide.md)。

对支持动态形状的接口，有公开或典型规模时优先据此选形。缺少参照时，按单个输入张量的字节数抽取随机形状。2 B–100 MiB、100–500 MiB、500 MiB–1 GiB、1–2 GiB 四档的抽样权重分别为 85%、10%、4%、1%（MiB、GiB 按 1024 换算）。先以固定种子抽档，再按目标张量 dtype 的字节数换算元素数，构造合法轴长并推导关联张量。多输入共用维度时，以一个合法输入作抽样锚点，记录其名称、实际字节数及目标档。单例、精度探针等定向行单列。区间权重用于随机抽样；实际频率允许波动。

同一容量可用不同轴比例实现，覆盖批量、归约、输出宽度、特征宽度主导及多轴均衡、对齐与非对齐等适用形状。分开估算主计算量与峰值内存（含临时张量）；受资源限制时优先在原容量档调整轴比例，仍不可行则记录原因。大张量按需构造、分批回放。按最终清单统计随机锚点与每例最大输入张量的实际容量分布（共享端点归入上档，2 GiB 归入末档），报告定向行、不可行和未执行项。主计算量单独报告分位数，执行覆盖以实测为准。

**L1 泛化用例验收**：从最终 CSV 逐行提取决定输入实际形状的维度组合，统计不同组合数和单组最大行数。仅改变 dtype、数值或种子的行仍属同组。保留两两覆盖行和必要的同形状数值对照。补齐名额时从完整合法候选表中优先取尚未覆盖的输入形状，再取尚未使用的候选行；候选本身形状单一时回到因子生成步骤。若用例集中在少数形状，检查重复是否来自接口约束或必要的对照设计；对其余重复项调整形状生成器，重新生成并复核形状和容量分布。

按最终 CSV 的编号和种子重建定向行及资源允许的随机行，运行接口参考函数，核对实际张量满足数值约束。涉及跨元素约束时，先按实际轴长检查取值区间能否满足约束，再构造张量验证。例如要求一组权重之和为定值时，各下界之和与各上界之和应夹住该值。归一化归约要检查有效分母，输出转为目标 dtype 后仍须满足接口约定的范围。若较长归约轴导致参考计算溢出、下溢或输出越界，按实际维度调整取值范围或相关输入的构造，再重跑。记录已执行、失败和超预算的编号；解析解与参考输出超差的行单列诊断，补足候选后重新验收。

需要他人复现同一批输入时，随用例交付冻结的清单、生成器源码及入口命令、依赖版本、随机数实现和逐例种子。记录各输入的名称、dtype、形状、布局和字节校验值。重放时读取原清单、保持原构造顺序，并核对每个输入；重新设计用例时单独验证规模和轴比例的覆盖。只在独立重放通过后标记为精确复现。

对于带索引、掩码或有效长度的浮点接口，若输入契约未排除非有限值且存在语义上不读取的位置，在 L1 保留有限基线及各类特殊值对照。仅将未读取位置分别替换为 NaN、正无穷、负无穷，同组固定种子、属性和索引。按最终 CSV 中的基线和对照编号分别重建张量，逐字节核对有效位置、索引及其他输入与交付的基线行一致。检查替换位置和特殊值种类，再按接口精度要求比较各行所有有定义的输出。按输入和位置分别核对正值、范围等约束；契约禁止时跳过。仅在文档规定传播或报错行为时，才将有效位置的非有限值纳入判定。

对涉及浮点均值、中心二阶矩或归一化统计量的接口，按[浮点归约的定向精度用例](references/numerical-reductions.md)构造可解析的 L1 数值探针及相邻对照，并在实际张量上核验命中情况。

### 9. 测试设计结果总结

在 `operators/{operator_name}/tests/st/` 目录总结算子测试设计过程与结果：

- 算子参数定义
- 提取测试因子
- 参数依赖关系分析
- 生成隐式约束
- 构建测试因子依赖图
- 约束求解与测试因子值生成
- 测试用例生成（L0/L1/L2）

## 参考文件

### 技能文档

- **[parameter-definition.md](references/parameter-definition.md)** - 参数定义规范、模板和 value_range 默认值表
- **[dependency-yaml-spec.md](references/dependency-yaml-spec.md)** - 依赖关系约束表达模型完整规范
- **[constraint-examples.md](references/constraint-examples.md)** - 约束类型详细示例和完整约束文件示例
- **[standards.md](references/standards.md)** - 算子验收标准和用例级别规范
- **[empty-tensor-guide.md](references/empty-tensor-guide.md)** - 空tensor用例生成指南（自动派生）

### 自动化工具

- **[scripts/generate_test_factors.py](scripts/generate_test_factors.py)** - 测试因子提取脚本
- **[scripts/generate_implicit_constraints.py](scripts/generate_implicit_constraints.py)** - 隐式约束生成脚本
- **[scripts/generate_solver_config.py](scripts/generate_solver_config.py)** - 求解配置生成脚本
- **[scripts/generate_factor_values.py](scripts/generate_factor_values.py)** - 自动生成满足约束的测试因子值脚本
- **[scripts/generate_test_cases.py](scripts/generate_test_cases.py)** - 测试用例生成脚本（支持L0/L1/L2，L0和L1自动生成空tensor用例）
- **[scripts/generate_empty_tensor_cases_derive.py](scripts/generate_empty_tensor_cases_derive.py)** - 空tensor用例派生脚本（独立调用）
