# CODEGEN 组件问题查找表

> 本表提供 **错误症状 → 官方文档具体章节** 的快速路由。
>
> **官方文档**：[`codegen.html`](https://pypto.gitcode.com/trouble_shooting/codegen.html)

---

## 〇、关键字索引

| 关键字 | 章节 |
|---|---|
| `COMPILE_CODE_FAILED` / `F63001` / `maybe need a type` / `does not support the given target feature` | F63001（场景 1-4） |
| `F62014` / `SYMBOL_NOT_FOUND` | F62014 |
| `F63001` / `COMPILE_CODE_FAILED` | F63001 |
| `kernel code` / `kernel 代码` / `TileOP` | 场景举例 |
| `sym_*` / `use of undeclared identifier` / `undeclared` | 场景4: 变量未定义 |

---

## 一、错误码路由

| 错误码范围 | 归属组件 | 官方文档 URL |
|---|---|---|
| `F6XXXX` | **CODEGEN** | [`codegen.html`](https://pypto.gitcode.com/trouble_shooting/codegen.html) |

---

## 二、运行时症状 → 文档章节

| 症状 | 文档章节 |
|---|---|
| Kernel 代码中 TileOP 参数不符合预期 | [#### 生成kernel代码中某个TileOP调用参数不符合预期](https://pypto.gitcode.com/trouble_shooting/codegen.html#) |
| **F62014** SYMBOL_NOT_FOUND | [#### 错误码 F62014：SYMBOL_NOT_FOUND](https://pypto.gitcode.com/trouble_shooting/codegen.html#f62014-gencodeerr-symbol-not-found) |
| **F63001** COMPILE_CODE_FAILED / 堆栈溢出 | [#### 错误码 F63001：COMPILE_CODE_FAILED](https://pypto.gitcode.com/trouble_shooting/codegen.html#f63001-gencodeerr-compile-code-failed) |
| **F63001** PTO 指令数据类型不匹配（`maybe need a type`） | [#### 场景2: PTO指令数据类型不匹配](https://pypto.gitcode.com/trouble_shooting/codegen.html#) |
| **F63001** 硬件平台不匹配（`does not support the given target feature`） | [#### 场景3: 生成PTO指令和二进制编译参数指定的硬件平台不匹配](https://pypto.gitcode.com/trouble_shooting/codegen.html#id6) |
| **F63001** 变量未定义（`sym_*` / `use of undeclared identifier`） | [#### 场景4: 变量未定义](https://pypto.gitcode.com/trouble_shooting/codegen.html#id7) |
| 二进制编译时长统计 | [#### 二进制编译时长统计](https://pypto.gitcode.com/trouble_shooting/codegen.html#) |

---

## 三、修复速查表

| 错误信息 | 根因 | 修复 |
|---|---|---|
| `F62014` SYMBOL_NOT_FOUND | Codegen 未定义变量 | → `codegen.md § F62014` |
| `F63001` COMPILE_CODE_FAILED | Kernel 代码编译失败 | → `codegen.md § F63001` |
| `F63001` + `maybe need a type` | PTO 指令数据类型不匹配 | → `codegen.md § 场景2`；检查前端 OP 参数或更换硬件支持的 dtype |
| `F63001` + `does not support the given target feature` | Vector/Cube 子图混合 | → `codegen.md § 场景3`；PASS 子图切分问题 |
| `F63001` + `use of undeclared identifier 'sym_*'` | 动态 Shape 变量未定义 | → `codegen.md § 场景4`；告知 PASS 子图 ID 分析变量缺失原因 |
