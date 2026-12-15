#!/usr/bin/env python3
"""显式关联同一 GitCode 仓库的 PR 和 Issue。"""

from gitcode_api import command, positive_int, print_json, request


def main():
    parser = command(__doc__, pr=True)
    parser.add_argument("issue", type=positive_int)
    args = parser.parse_args()
    path = f"{args.repo}/pulls/{args.number}/issues"
    issues = request("POST", path, args.token, json=[args.issue])
    if not isinstance(issues, list) or not any(
        isinstance(item, dict) and str(item.get("number")) == str(args.issue)
        for item in issues
    ):
        raise SystemExit("响应中未找到目标 Issue，请在 PR 页面核对关联结果")
    print_json(issues)


if __name__ == "__main__":
    main()
