# 已检视判定（动态分析，无本地状态）

阶段 0 **最先**执行（在打检视耗时起始戳**之前**），判断"本次检视是否需要重新执行"。主 Agent 直接执行，不派发子 Agent，不做任何检视计算。

**设计原则**：判定只依赖 PR 平台的实时状态（评论 + 提交），不读任何本地缓存/状态文件——适配多用户共享后台部署，无串台、无缓存过期。

**判定只认"品牌检视产物"评论**：body 含 `Powered by cannbot-review`，且**不含回执标记** `<!-- cannbot-review already-reviewed -->`——回执评论（品牌 + 该标记）是"已检视"的答复，不构成检视证据；其他用户/机器人的评论同样不构成检视证据。

## 0. 强制重检开关

强制开关打开（**触发命令带强制标记**如"强制重检"/"force"，或部署环境变量 `CANNBOT_REVIEW_FORCE=1`；触发层标记优先于环境变量）时：**跳过本步骤全部判定**，直接返回 `need_review=true`（原因：强制重检），继续阶段 0 后续步骤——实现"无条件二次检视"。默认关。

## 1. 取信号

```bash
TOKEN=<gitcode-toolkit resolve_token 解析>
# 当前 head SHA（完整 40 位）
GET /repos/{owner}/{repo}/pulls/{pr}  → head.sha
# 检视评论列表
GET /repos/{owner}/{repo}/pulls/{pr}/comments?per_page=100&page=1..n
# head 提交时间（仅时间兜底用）
GET /repos/{owner}/{repo}/pulls/{pr}/commits → 末条 created_at（无则 commit.committer.date）
```

API 调用失败（超时/5xx/非 4xx）一律按 **need_review=true**（fail-open）处理——宁可多检，不可漏检；记录失败原因。评论分页未读完时不判定跳过。

## 2. 判定

```text
A. 无品牌检视产物评论 ─────────────────→ need_review=true（首次/未检视）
B. 有品牌检视产物评论 → 取最新一条（created_at 最大）：
   B1. 是 diff_comment → GET /pulls/comments/{id} 详情取 position.head_sha
       与当前 head 比对（40 位精确，或 12 位前缀匹配）
       ├─ 相等 → need_review=false（代码未变）
       └─ 不等 → need_review=true（有新提交/force-push 内容变化，与时间戳无关）
   B2. 是 pr_comment（pass 结论）→ 正则解析 body：
       `<!-- cannbot-review head ([0-9a-f]{7,40}) -->`
       ├─ 命中 → 与当前 head 比对（12 位前缀）→ 同上
       └─ 未命中（旧格式）→ 时间兜底：
            评论 created_at ≥ head 提交时间 → need_review=false
            否则                              → need_review=true
```

注意：**最新一次检视**以最新品牌检视产物评论为准；回执评论（含 `already-reviewed` 标记）一律排除，不作为"检视过"的依据。更早轮次的检视产物（即便带 head 标记）不代表最近一次，不得用作比对依据。多轮检视时若最新是 pass 评论（带标记）而更早有行内评论，以 pass 评论的 head 标记为准。

## 3. 输出与回执

- **need_review=false**（仅强制开关关闭且判定"已检视"时出现）：
  - 评论触发模式：回执正文由脚本固化产出（**品牌区 + 固定正文 + 隐藏 `already-reviewed` 标记**，不带 head SHA/评论条数），作为 POST body 发布为 PR 评论后结束本次触发，不进入 code-fetch/检视。生成命令：

    ```bash
    python3 {skill_base}/scripts/workflow.format_inline_comment.py --already-reviewed
    ```

    输出示例（页面可见正文）：`该 PR 当前版本已检视过，检视结果见本 PR 已有检视意见。代码更新后再触发将重新检视。`
  - 会话触发模式：直接把脚本输出的正文告知用户，不发评论。
- **need_review=true**：返回原因（首次 / 有新提交 / force-push 变更 / 检视时间早于最新提交），继续执行阶段 0 后续步骤（code-fetch → …）。

## 约束

- 只读 GET 操作；判定为"不需要检视"时才允许发那一条回执评论
- fail-open：查不到状态时必须继续检视，不得静默跳过
- 不做任何本地状态读写；不删改任何已有评论
- 本步骤不读取工作区以外路径，仅调用 GitCode API
