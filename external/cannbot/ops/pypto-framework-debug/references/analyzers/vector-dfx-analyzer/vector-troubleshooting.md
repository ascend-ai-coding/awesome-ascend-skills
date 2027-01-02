# VECTOR 组件问题查找表

> 本表提供 **错误症状 → 官方文档具体章节** 的快速路由。
>
> **官方文档**：[`vector.html`](https://pypto.gitcode.com/trouble_shooting/vector.html)

---

## 〇、关键字索引

| 关键字                                                                      | 章节                       |
| --------------------------------------------------------------------------- | -------------------------- |
| `16 element` / `32 element` / `alignment` / `对齐`                  | Tile Shape 超限 / 对齐约束 |
| `FC0000` / `FC0001` / `FC1000` / `FC1001` / `FC2000` / `FC2001` | 对应错误码章节             |
| `REGISTER_COPY` / `vec tile` / `vector tile`                          | ERR_CONFIG_TILE            |
| `set_vec_tile_shapes` / `tile shape not set` / `tile 未设置`          | ERR_CONFIG_TILE            |

---

## 一、错误码路由

| 错误码范围              | 归属组件                 | 官方文档 URL                                                             |
| ----------------------- | ------------------------ | ------------------------------------------------------------------------ |
| `FC0XXX` - `FC2XXX` | VECTOR（OPERATION 子类） | [`vector.html`](https://pypto.gitcode.com/trouble_shooting/vector.html) |

---

## 二、运行时症状 → 文档章节

| 症状                                         | 文档章节                                                                                              |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| **FC0000** ERR_PARAM_INVALID           | [vector.md](https://pypto.gitcode.com/trouble_shooting/vector.html#fc0000-err-param-invalid)           |
| **FC0001** ERR_PARAM_DTYPE_UNSUPPORTED | [vector.md](https://pypto.gitcode.com/trouble_shooting/vector.html#fc0001-err-param-dtype-unsupported) |
| **FC1000** ERR_CONFIG_TILE             | [vector.md](https://pypto.gitcode.com/trouble_shooting/vector.html#fc1000-err-config-tile)             |
| **FC1001** ERR_CONFIG_ALIGNMENT        | [vector.md](https://pypto.gitcode.com/trouble_shooting/vector.html#fc1001-err-config-alignment)        |
