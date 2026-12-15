# GitCode API 参考

各脚本通过 [PRIVATE-TOKEN 请求头](https://docs.gitcode.com/docs/apis/) 传递令牌。连接超时为 5 秒，读取超时为 30 秒，不跟随重定向。

## API 速查表

| 操作 | 方法 | URL |
|------|------|-----|
| 创建 Issue | POST | `https://api.gitcode.com/api/v5/repos/:owner/issues` |
| 创建 PR | POST | `https://api.gitcode.com/api/v5/repos/:owner/:repo/pulls` |
| 关联 PR 和 Issue | POST | `https://api.gitcode.com/api/v5/repos/:owner/:repo/pulls/:number/issues` |
| 获取 PR 详情 | GET | `https://api.gitcode.com/api/v5/repos/:owner/:repo/pulls/:number` |
| 获取 PR 提交 | GET | `https://api.gitcode.com/api/v5/repos/:owner/:repo/pulls/:number/commits` |
| 获取 PR 评论 | GET | `https://api.gitcode.com/api/v5/repos/:owner/:repo/pulls/:number/comments` |
| 获取评论表态 | GET | `https://api.gitcode.com/api/v5/repos/:owner/:repo/pulls/comment/:comment_id/user_reactions` |
| 合并 PR | PUT | `https://api.gitcode.com/api/v5/repos/:owner/:repo/pulls/:number/merge` |

## 官方文档链接

- **创建 Issue**: https://docs.gitcode.com/docs/apis/post-api-v-5-repos-owner-issues
- **创建 Pull Request**: https://docs.gitcode.com/docs/apis/post-api-v-5-repos-owner-repo-pulls
- **关联 PR 和 Issue**: https://docs.gitcode.com/docs/apis/post-api-v-5-repos-owner-repo-pulls-number-linked-issues
- **获取 PR 详情**: https://docs.gitcode.com/docs/apis/get-api-v-5-repos-owner-repo-pulls-number/
- **获取 PR 评论**: https://docs.gitcode.com/en/docs/apis/get-api-v-5-repos-owner-repo-pulls-number-comments/
- **获取评论表态**: https://docs.gitcode.com/docs/apis/get-api-v-5-repos-owner-repo-pulls-comment-comment-id-user-reactions
- **合并 PR**: https://docs.gitcode.com/docs/apis/put-api-v-5-repos-owner-repo-pulls-number-merge

## 请求参数说明

### 创建 Issue
- `access_token`: 用户授权码（必需）
- `repo`: 仓库名称（必需）
- `title`: Issue 标题（必需）
- `body`: Issue 描述（必需）
- `assignee`: 指派人员（可选）
- `labels`: 标签（可选）

### 创建 PR
- `access_token`: 用户授权码（必需）
- `title`: PR 标题（必需）
- `head`: 源分支，格式为 `owner:branch`（必需）
- `base`: 目标分支（必需）
- `body`: PR 描述（必需）
- `fork_path`: 个人仓完整路径，格式为 `owner/repo`（必需）
- `close_related_issue`: 合并后是否关闭已关联的 Issue。脚本默认 true，API 省略时取仓库配置。该字段不指定关联对象。

### 关联 PR 和 Issue
- `access_token`: 用户授权码（必需，通过 `private-token` header 传递）
- `number`: PR 编号（路径参数）
- Request Body: Issue 编号数组，如 `[1, 2]`

**注意**：此 API 需要仓库维护者权限，普通贡献者可能无法执行。

### 合并 PR
- `access_token`: 用户授权码（必需）
- `merge_method`: 合并方式（可选，默认 merge）
  - `merge`: 合并所有提交
  - `rebase`: 变基合并
- `squash`: 独立布尔字段。脚本的 `squash` 选项发送 `{"merge_method": "merge", "squash": true}`。
- 成功时检查响应中的 `merged`（true 或 1），不能仅凭 HTTP 状态码判断。

## 响应字段说明

### Issue 响应
- `number`: Issue 编号
- `title`: 标题
- `body`: 描述
- `state`: 状态
- `html_url`: Issue 页面链接

### PR 响应
- `number`: PR 编号
- `title`: 标题
- `body`: 描述
- `state`: 状态
- `head`: 源分支信息
- `base`: 目标分支信息
- `html_url`: PR 页面链接
- `head.sha`: 源分支提交，供合入前比对
- `mergeable_state.ci_state_passed`: CI 门禁是否通过，不能据此区分所有流水线运行状态
- `mergeable` 和 `mergeable_state.state`: 可合并标志与门禁总状态，合入前均需为 true
- `approval_reviewers`: 评审人信息

### 评论响应
- `id`: 评论 ID
- `body`: 评论内容
- `user`: 用户信息
- `created_at`: 创建时间
- `resolved`: 是否已解决（仅代码行评论）
- `comment_type`: 评论类型（diff_comment/pr_comment）

## 常见错误码

- **401 Unauthorized**: access_token 无效
- **403 Forbidden**: 权限不足
- **404 Not Found**: 仓库或资源不存在
- **422 Unprocessable Entity**: 请求参数错误