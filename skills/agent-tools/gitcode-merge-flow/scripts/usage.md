# GitCode 合入脚本

从 Skill 根目录运行，依赖 Python 3.6+ 和 `requests`。每个命令都支持 `--help`。推荐通过环境变量注入令牌，首个位置参数传 `-`。旧版直接传令牌的方式仍可用，但会暴露在进程参数中。

```bash
python -m pip install requests
read -rsp 'GitCode token: ' GITCODE_ACCESS_TOKEN
export GITCODE_ACCESS_TOKEN
```

## 从个人分支提交 PR

下面的 Bash 示例会在上游写入数据。先替换仓库、分支、标题和正文，并确保分支已推送。已有 Issue 时直接设置 `issue=123`，跳过创建步骤。已有 PR 时直接进入查询流程。

```bash
set -euo pipefail
upstream=owner/repo
fork=contributor/repo
branch=fix/input-shape
base=main

number() {
    python -c 'import json,sys; n=int(json.load(sys.stdin)["number"]); assert n>0; print(n)'
}

issue=$(python scripts/create_issue.py - "$upstream" "空输入触发越界" "复现步骤和预期结果" | number)
echo "Issue #$issue"
pr=$(python scripts/create_pr.py - "$fork" "$upstream" "$branch" "$base" \
    "修复空输入越界" "关联 #$issue，已补充空输入测试" false | number)
echo "PR #$pr"
python scripts/link_pr_issue.py - "$upstream" "$pr" "$issue"
```

`create_pr.py` 最后一个参数为 `close_related_issue`，省略时沿用脚本默认值 `true`。示例传 `false`，合并时保留 Issue。关联失败时核对权限和已有关联，只重试未完成的步骤。

## 查询与轮询

```bash
python scripts/get_pr_details.py - "$upstream" "$pr"
python scripts/check_pipeline_status.py - "$upstream" "$pr" 20 30
python scripts/get_pr_comments.py - "$upstream" "$pr" diff_comment 1 100
python scripts/get_pr_comments.py - "$upstream" "$pr" pr_comment 1 100
```

- 轮询默认最多 20 次，间隔 30 秒。只查一次时传 `1`。CI 门禁通过返回 0，超时、状态不明、PR 已关闭或请求失败均返回非零。请求失败时停止，由调用方核对错误后重试。
- 评论参数依次是类型、页码和每页数量。类型用 `""` 表示不筛选。检查下一页时递增页码，直到返回空列表。
- 详情、评论和写操作成功时向标准输出写入 JSON。错误和提示写入标准错误。写操作超时后，先去仓库确认实际状态。

## 单独执行合入

完成 [评审和授权检查](../SKILL.md) 后，填入评审时记录的 SHA。不要自动以最新 SHA 覆盖评审记录。

```bash
python scripts/merge_pr.py - "$upstream" "$pr" squash --expected-sha "$reviewed_sha"
```

合入方式可传 `merge`、`rebase` 或 `squash`（默认）。保留旧版可选的提交数参数。指定非 squash 方式时仍检查远端提交数，多提交强制 squash。若脚本报告未确认合入成功，先用 `get_pr_details.py` 核对状态。
