# MATMUL 组件问题查找表

> 本表提供 **错误症状 → 官方文档具体章节** 的快速路由。
>
> **官方文档**：[`matmul.html`](https://pypto.gitcode.com/trouble_shooting/matmul.html)

---

## 〇、关键字索引

| 关键字 | 章节 |
|---|---|
| `16 element` / `32 element` / `alignment` / `对齐` | Tile Shape 超限 / 对齐约束 |
| `cube tile` / `set_cube_tile_shapes` / `matmul` / `matmul tile` | ERR_CONFIG_TILE |
| `FC3000`-`FC3002` / `FC4000`-`FC4002` / `FC5000`-`FC5002` | 对应错误码章节 |
| `transposeA` / `transposeB` / `转置` | ERR_PARAM_MISMATCH |

---

## 一、错误码路由

| 错误码范围 | 归属组件 | 官方文档 URL |
|---|---|---|
| `FC3XXX` - `FC5XXX` | MATMUL（OPERATION 子类） | [`matmul.html`](https://pypto.gitcode.com/trouble_shooting/matmul.html) |

---

## 二、运行时症状 → 文档章节

| 症状 | 文档章节 |
|---|---|
| **FC3000** ERR_PARAM_INVALID（MATMUL） | [matmul.md](https://pypto.gitcode.com/trouble_shooting/matmul.html#fc3000-err-param-invalid) |
| **FC3001** ERR_PARAM_MISMATCH（MATMUL） | [matmul.md](https://pypto.gitcode.com/trouble_shooting/matmul.html#fc3001-err-param-mismatch) |
| **FC4000** ERR_CONFIG_TILE（MATMUL） | [matmul.md](https://pypto.gitcode.com/trouble_shooting/matmul.html#) |
| **FC4001** ERR_CONFIG_ALIGNMENT（MATMUL） | [matmul.md](https://pypto.gitcode.com/trouble_shooting/matmul.html#) |
