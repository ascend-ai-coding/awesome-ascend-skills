# 外部写法问题查找表

> 本表提供 **错误症状 → 官方文档/组件文档的具体章节** 的快速路由。
>
> **文档站 URL 前缀**：`https://pypto.gitcode.com/trouble_shooting/`

---

## 〇、关键字索引

| 关键字 | 章节 |
|---|---|
| `F0XXXX` | 外部写法问题（无组件文档） |

---

## 一、错误码路由

| 错误码范围 | 归属组件 | 官方文档 URL |
|---|---|---|
| `F0XXXX` | 外部写法问题 | — |
| `F1XXXX` | 框架内部公共问题 | — |

---

## 二、修复速查表

| 错误信息 | 根因 | 修复 |
|---|---|---|
| `Non-tensor parameter 'x' must not be a torch.Tensor` | `from __future__ import annotations` 导致类型标注变字符串 | **删除**该 import |
