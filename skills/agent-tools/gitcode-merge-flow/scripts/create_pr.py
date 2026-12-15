#!/usr/bin/env python3
"""从个人 fork 向 GitCode 上游仓创建 PR。"""

from gitcode_api import command, print_json, request


def main():
    parser = command(__doc__, fork=True)
    parser.add_argument("branch")
    parser.add_argument("base")
    parser.add_argument("title")
    parser.add_argument("body")
    parser.add_argument("close_related_issue", nargs="?", type=str.lower,
                        choices=("true", "false"), default="true")
    args = parser.parse_args()
    owner = args.fork.split("/")[0]
    data = {
        "title": args.title,
        "head": f"{owner}:{args.branch}",
        "base": args.base,
        "body": args.body,
        "fork_path": args.fork,
        "close_related_issue": args.close_related_issue == "true",
    }
    print_json(request("POST", f"{args.repo}/pulls", args.token, json=data))


if __name__ == "__main__":
    main()
