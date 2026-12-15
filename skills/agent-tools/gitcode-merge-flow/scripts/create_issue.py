#!/usr/bin/env python3
"""在 GitCode 上游仓创建 Issue。"""

from gitcode_api import command, print_json, request


def main():
    parser = command(__doc__)
    parser.add_argument("title")
    parser.add_argument("body")
    args = parser.parse_args()
    owner, repo = args.repo.split("/")
    data = {"repo": repo, "title": args.title, "body": args.body}
    print_json(request("POST", f"{owner}/issues", args.token, json=data))


if __name__ == "__main__":
    main()
