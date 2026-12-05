# HCCL与HCOMM代码依赖检视规则

```
<适用>
语言: C++
侧别: All
默认启用: true

领域: true
触发: coll_comm_ops, coll_communicator_mgr, base_comm, hcomm_dlsym
关联适用: 任务输入已确认待检C++源码属于HCCL/HCOMM模块或直接涉及其跨仓代码依赖，依据仓标识、架构职责或目标构建关系确认；不依赖通信API关键词
排除场景: 非C++文件；模块归属未核实的代码；非HCCL/HCOMM模块；普通算子调用公开通信接口；无代码依赖或职责变化
</适用>
```

## 快速索引

| 规范编号 | 规范名称 | 类别 | 严重级别 | 适用范围 |
|---------|---------|------|---------|---------|
| HCA-1 | HCCL/HCOMM依赖必须符合目标分层 | 架构决策 | 高 | [适用: All] |

---

## HCA-1: HCCL/HCOMM依赖必须符合目标分层

**严重级别**：高

### 问题描述

仅检查HCCL/HCOMM的C++源码及头文件中的新增或修改依赖、函数调用及职责划分。构建文件和文档本身不在本条检查范围。按被检提交的`AGENTS.md`和`docs/zh/architecture/architecture-brief.md`确认层级，再核对`coll_comm_ops` → `coll_communicator_mgr` → `base_comm`的依赖方向。HCOMM反向包含HCCL私有头、下层调用上层实现，以及数据面原语强耦合控制面资源管理，均需核查；普通算子调用公开通信接口不据此报错。

### 错误示例

```cpp
// ❌ 错误示例
// 依赖示意：本文件属于HCOMM base_comm，包含上层HCCL私有实现。
#include "src/ops/example/private_executor.h"
```

### 正确示例

```cpp
// ✅ 正确示例
// 依赖示意：下层只包含本层公开抽象；上层通过目标架构约定接入。
#include "base_comm_public_interface.h"
```

### 注意事项

以被检提交的架构约定及已核实的模块归属为准。构建定义与架构文档仅用于佐证源码的模块归属和依赖方向。

确定性基准路由仅验证关键词触发。待检代码无触发词时，由实际检视流程根据任务提供的已确认模块归属或跨仓代码依赖证据决定是否选用本条。

### 专属检视方法

1. 从任务提供的已确认关系或被检仓源码、架构和构建定义取得模块归属证据；新增/修改include、函数调用或类/函数职责时启用本条，不依赖通信API关键词。读取被检提交的架构文档、模块归属及构建依赖；本条来源是参考基线，不能替代目标版本架构。记录新增include或调用边两端的仓库与层级。
2. 沿实际调用链核查反向依赖、私有头引用，以及控制面/数据面职责耦合。目标HCCL架构要求跨仓符号表与`dlsym`时，核对`src/common/hcomm_dlsym/`的符号声明、加载和调用是否齐备。
3. 用明确违反的架构条文和新增依赖边证明问题；目标架构或模块归属无法确认时列为待核验，不机械要求所有公开API调用改用dlsym。

**核验结果输出**

给出目标架构的依赖方向和新增依赖边两端的仓库/层级及接口公私性，不能只用“上层/下层”代替具体层级。当前参考链为`coll_comm_ops` → `coll_communicator_mgr` → `base_comm`；须说明目标架构是否已核对，未提供目标资料时将此链标为参考基线、列待核验。HCOMM base_comm包含HCCL私有executor与普通算子调用公开Hccl接口分别说明适用边界，不将公开API调用机械要求改为dlsym。

**来源**：[HCCL架构检视规则](https://gitcode.com/cann/hccl/blob/master/.agents/skills/hccl-review/references/architecture.md)、[HCOMM架构检视规则](https://gitcode.com/cann/hcomm/blob/master/.agents/skills/hcomm-review/references/architecture.md)。
