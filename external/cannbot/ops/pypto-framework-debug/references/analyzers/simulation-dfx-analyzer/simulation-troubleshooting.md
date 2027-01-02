# SIMULATION 组件问题查找表

> 本表提供 **错误症状 → 官方文档具体章节** 的快速路由。
>
> **官方文档**：[`simulation.html`](https://pypto.gitcode.com/trouble_shooting/simulation.html)

---

## 〇、关键字索引

| 关键字 | 目标文档 | 章节 |
|---|---|---|
| `SIM` / `simulation` / `SIM mode` / `sim 模式` | `simulation.md` | 排查建议 |

---

## 一、错误码路由

| 错误码范围 | 归属组件 | 官方文档 URL |
|---|---|---|
| `F9XXXX` | **SIMULATION** | [`simulation.html`](https://pypto.gitcode.com/trouble_shooting/simulation.html) |

---

## 二、修复速查表

| 错误信息 | 根因 | 修复 |
|---|---|---|
| SIM 模式精度 FAIL 但 NPU 正常 | SIM 模式不支持精度验证 | SIM 仅用于结构验证，**精度始终在 NPU 上验证**；→ `simulation.md` |
