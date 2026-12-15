#!/usr/bin/env python3
"""在评审和授权确认后合入 GitCode PR。"""

import sys

from gitcode_api import ci_passed, command, get_pr, positive_int, print_json, request


def main():
    parser = command(__doc__, pr=True)
    parser.add_argument("merge_method", nargs="?", default="squash",
                        choices=("merge", "squash", "rebase"))
    parser.add_argument("commit_count", nargs="?", type=positive_int,
                        help="兼容旧用法，传入多个提交时强制 squash")
    parser.add_argument("--expected-sha", help="已评审的源分支提交 SHA")
    args = parser.parse_args()
    path = f"{args.repo}/pulls/{args.number}"
    squash = args.merge_method == "squash" or (args.commit_count or 0) > 1
    if not squash:
        # Only need to distinguish one commit from multiple commits.
        commits = request("GET", f"{path}/commits", args.token, params={"per_page": 2})
        if not isinstance(commits, list) or not commits:
            raise SystemExit("无法确定提交数量，停止合入")
        if len(commits) > 1:
            print("多个提交，使用 squash 合入", file=sys.stderr)
            squash = True

    pr = get_pr(args.token, args.repo, args.number)
    if pr.get("state") != "open" or not ci_passed(pr):
        raise SystemExit("PR 未打开或 CI 门禁未确认通过，停止合入")
    if pr.get("mergeable") is not True or pr["mergeable_state"].get("state") is not True:
        raise SystemExit("合入门禁未通过，请检查权限、冲突及评审状态")
    head = pr.get("head")
    if args.expected_sha and (not isinstance(head, dict) or head.get("sha") != args.expected_sha):
        raise SystemExit("PR 源提交与评审记录不符，请重新检查")

    data = {"merge_method": "merge" if squash else args.merge_method, "squash": squash}
    result = request("PUT", f"{path}/merge", args.token, json=data)
    if not isinstance(result, dict) or result.get("merged") not in (True, 1):
        raise SystemExit("GitCode 未确认合入成功，请检查 PR 状态")
    print_json(result)


if __name__ == "__main__":
    main()
