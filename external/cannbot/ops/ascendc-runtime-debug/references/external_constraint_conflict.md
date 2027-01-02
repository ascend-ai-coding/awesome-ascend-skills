# 外部约束冲突（aclgraph capture / 同步操作被拒绝，EE1016 / 107030）

> **典型场景**：ACLGraph capture 模式禁止同步操作（既定约束），但通算融合算子（如 MC2 系列）的 `HcclAllocComResourceByTiling` 内部执行了同步 H2D `rtMemcpy`，违反该约束导致报错。**正确定界归执行违规操作的一方（融合算子）**，而非最先报错、执行检查并正确拦截的 Runtime。

**优先级**：当日志出现 capture mode 错误码（EE1016/107030）时，**优先于**常规模式排查（A–G）。本页对应模式I。勿因 Runtime 最先报错且置信度最高就定界给 Runtime。

## 典型信号（命中 ≥2 个即强烈指向模式I）

| 信号 | 日志/现象 | 说明 |
|------|----------|------|
| **capture mode 错误码** | `EE1016`、`107030`、`capture mode is not relaxed` | Runtime 检测到同步操作在 capture 状态下不允许 |
| **同步拷贝被拒绝** | `Synchronous memory copy failed`、`rtMemcpy:ErrCode=107030` | 融合算子接口内部 `rtMemcpy`/`HrtMemcpy` 被 capture 检查拒绝 |
| **融合算子资源分配失败** | `HcclAllocComResourceByTiling function ... ret = 15` | 融合算子通信资源分配路径中触发同步拷贝 |
| **GLOBAL capture 模式** | `aclmdlRICaptureBegin ... mode is 0`（GLOBAL）| 用户通过框架以 GLOBAL 模式启动 capture，不允许同步操作 |
| **算子为通算融合算子** | AlltoAllMatmul、MatmulAllReduce、AllGatherMatmul 等 | 这类算子在资源分配阶段需要 `HcclAllocComResourceByTiling` |

### 诊断流程

```text
capture mode / EE1016 / 107030 / 同步操作被拒绝？
│
├─ [1] 确认是否为约束冲突（而非 Runtime 自身 bug）
│   ├─ 日志出现 `capture mode` / `RELAXED` / `GLOBAL` 关键字？
│   ├─ 错误信息含 "operation not permitted when stream is capturing"？
│   └─ 报错来源为 Runtime 的 `MemCopySync` / `CHECK_CAPTURE_MODE_SUPPORT`？
│       └─ 是 → 确认为约束冲突，进入步骤 2
│
├─ [2] 定位哪个融合算子接口执行了不允许的同步操作
│   ├─ grep -rn "rtMemcpy\|HrtMemcpy\|MemCopySync" mc2/common/ --include="*.cpp"
│   ├─ 日志中 `HcclAllocComResourceByTiling` / `GenerateCommContext` 失败？
│   └─ 追溯同步拷贝调用链：融合算子接口 → 内部 rtMemcpy → Runtime 拒绝
│
├─ [3] 确认根因归属（关键！）
│   ├─ [a] 谁执行了"不符合约束"的操作？（缺陷方）
│   │   └─ 融合算子接口（HcclAllocComResourceByTiling）在 capture 模式下调用了
│   │       不允许的同步 rtMemcpy → 缺陷在融合算子 → ⭐ 定界 = 融合算子
│   ├─ [b] 谁只是"检测/上报"了违规？（检测层，无缺陷）
│   │   ├─ Runtime 通过 capture 模式检查正确拦截（EE1016/107030）→ 检测层
│   │   ├─ GE/OPS 逐层传递错误 → 传播层
│   │   └─ Framework 抛出 RuntimeError → 报错层
│   └─ 推论：不要因"Runtime 最先报错"就把定界给 Runtime
│
├─ [4] 检查是否为框架配置问题：框架默认 capture_error_mode="global"（GLOBAL 不允许同步操作）；
│       融合算子支持异步 → 可切换 RELAXED；不支持 → 需在融合算子侧修复
└─ [5] 修复方向：融合算子侧 HcclAllocComResourceByTiling 支持异步或检测 capture 状态；
        框架侧备选 capture_error_mode 设 "relaxed"（影响全局）
```

### ⭐ 仲裁覆盖规则（强制）

> 当命中模式I（约束冲突）时，**必须覆盖**以下仲裁逻辑：

| 常规仲裁规则 | 模式I覆盖规则 | 原因 |
|-------------|-------------|------|
| "最早的实质性错误组件为根因" | ⭐ 覆盖为"缺陷需修复方为根因" | Runtime 最先报错但只是检测层，融合算子才是违反约束的缺陷方 |
| "置信度最高的组件为根因" | ⭐ 覆盖为"执行了违规操作的组件为根因" | Runtime 置信度高但只是正确执行了检查，融合算子才是缺陷方 |
| "错误链源头为根因" | ⭐ 覆盖为"违规行为来源为根因" | 错误链源头是 Runtime 的检查点，但违规行为来自融合算子接口调用 |

**判别依据**：看"哪段融合算子代码的行为违反了被公认的限制"，而非"谁拦截时最先打日志"。
