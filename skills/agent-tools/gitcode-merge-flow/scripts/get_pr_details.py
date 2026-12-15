#!/usr/bin/env python3
"""获取 GitCode PR 详情。"""

from gitcode_api import command, get_pr, print_json


def main():
    args = command(__doc__, pr=True).parse_args()
    print_json(get_pr(args.token, args.repo, args.number))


if __name__ == "__main__":
    main()
