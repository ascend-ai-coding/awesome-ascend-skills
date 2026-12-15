---
name: gitcode-merge-flow
description: "向 GitCode 开源仓贡献代码、创建或关联 Issue 和 PR、查询 CI 门禁、跟进评审或合入已批准的 PR 时使用。"
---

# GitCode 开源仓合入流程

先根据用户目标选择起点和终点。已有 Issue 就复用编号，已有 PR 就从查询开始。只要求提 PR 时，返回 PR 链接和当前状态即可。只有用户授权合入对应 PR 后才执行最后一步。

## 快速检查已有 PR

以下命令在本 Skill 目录运行。需要 Python 3 和 `requests`。用环境变量 `GITCODE_ACCESS_TOKEN` 提供令牌，脚本第一个参数用 `-`。不要打印令牌、把它写进仓库或嵌入 Git URL。

```bash
python scripts/get_pr_details.py - owner/repo 42
python scripts/check_pipeline_status.py - owner/repo 42 1
```

查看 [脚本用法和自动化示例](scripts/usage.md) 了解完整命令、返回值和重试方式。字段含义见 [GitCode API 参考](references/api.md)。

## 提交变更

1. 在目标项目检查 `git status`、当前分支、个人 fork 和上游仓的对应关系。根据上游默认分支和贡献规范确定目标分支。只暂存本次变更，检查暂存差异并运行相关测试。
2. 提交并推送到个人 fork 的工作分支，使用已配置的 SSH 或凭据管理器。用 `git rev-list --count upstream/<base>..HEAD` 检查提交数。多提交在合入时使用 squash，无需改写已推送的历史。
3. 按仓库模板准备标题和正文。仓库未提供模板时使用 [Issue 模板](references/issue-templates.md) 和 [PR 模板](references/pr-template.md)。没有对应 Issue 时用 `create_issue.py` 在上游创建，记录返回的 `number`。
4. 用 `create_pr.py` 从个人分支向上游创建 PR，在正文引用 Issue，记录 PR 的 `number` 和 `html_url`。需要建立关联时调用 `link_pr_issue.py`，核对返回列表。关闭关联 Issue 的开关只控制合并后的行为。若关联权限不足，保留两个链接并报告需要维护者处理的操作。

## 检查流水线和评审

1. 用 `check_pipeline_status.py` 查询 CI 门禁。只有打开的 PR 且 `mergeable_state.ci_state_passed` 明确为真时才返回成功。未通过和未知状态都不能视为通过。即使 CI 通过，仍可能需要评审或消除冲突。
2. 在 PR 页面核实实际流水线结果，尤其是仓库没有强制 CI 时。合入前按流程等用户确认流水线通过。失败时报告失败任务和日志链接，修复并推送后重新检查。
3. 通过 `get_pr_details.py` 记录当前 `head.sha`。用 `get_pr_comments.py` 分页检查行评论和普通评论，直至读完。列出未解决的行评论及作者，等待处理。普通评论不一定有 `resolved` 字段。
4. 确认至少一名维护者评审通过，且有维护者的有效 `/lgtm` 或 `/approve` 表态，同时满足仓库的额外要求。核对身份和最新提交，不能用评论数量、引用的命令或已撤回的表态代替批准。
5. 等待时给出 PR 链接、当前提交、检查结果和待办事项。恢复时重新读取 PR，源提交变化后重新检查流水线和评审。

## 合入已授权的 PR

用 `merge_pr.py` 并传入 `--expected-sha` 指定已评审的完整 SHA。脚本再次检查 PR、CI 和合并门禁，默认 squash。脚本无法代替人工核实评审身份。检查与合入是两次请求，仍需保留仓库的分支保护和审批规则。

确认响应中的 `merged` 后返回 PR 链接和合入提交。网络异常或结果不明时先查询 PR 最新状态，避免重复发送写请求。
