#!/usr/bin/env python3
"""获取一页 GitCode PR 评论。"""

from gitcode_api import command, positive_int, print_json, request


def main():
    parser = command(__doc__, pr=True)
    parser.add_argument("comment_type", nargs="?", default="")
    parser.add_argument("page", nargs="?", type=positive_int, default=1)
    parser.add_argument("per_page", nargs="?", type=positive_int, default=100)
    args = parser.parse_args()
    params = {"page": args.page, "per_page": args.per_page}
    if args.comment_type:
        params["comment_type"] = args.comment_type
    path = f"{args.repo}/pulls/{args.number}/comments"
    print_json(request("GET", path, args.token, params=params))


if __name__ == "__main__":
    main()
