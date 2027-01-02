# Host Stacktrace 分析知识参考

> PyPTO Host侧栈回溯分析知识。代码仓路径由用户提供（PyPTO 仓根目录 `<pypto_repo>`）。

## 分析目标

从Host侧crash/coredump的栈回溯信息中定位PyPTO相关代码位置，确定错误所属模块。

## 栈回溯关键函数

| 函数模式 | 所属模块 | 说明 |
|---------|---------|------|
| FE_LOG/FE_ASSERT | FE前端 | 前端编译模块 |
| PASS_LOG/PASS_ASSERT | PASS层 | Pass优化模块 |
| CODEGEN_LOG/CODEGEN_ASSERT | CODEGEN层 | 代码生成模块 |
| MACHINE_LOG/MACHINE_ASSERT | MACHINE层 | 执行机模块 |
| PTO_ERROR/PTO_ASSERT | 通用 | PyPTO通用错误/断言 |

## 分析流程

1. 从coredump/backtrace提取调用栈
2. 识别栈帧中的PyPTO模块日志宏 → 确定错误模块
3. 定位到具体源文件和行号
4. 结合ErrCode(F2XXXX/F4XXXX/F6XXXX/F7XXXX)交叉验证
5. 判断是否需要路由到pass-*子skill(Pass相关问题)

## 常见崩溃场景

- **编译阶段崩溃**: FE/PASS/CODEGEN层断言失败 → 栈中可见对应日志宏
- **执行阶段崩溃**: MACHINE层核函数编译失败 → 结合AICORE错误码
- **内存越界**: Host侧C++代码访问越界 → 需要valgrind/mssanitizer辅助
- **空指针**: PTO_CHECK_NULLPTR失败 → 检查输入参数有效性
