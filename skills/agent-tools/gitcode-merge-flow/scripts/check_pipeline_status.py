#!/usr/bin/env python3
"""Poll the GitCode CI gate independently of review and merge permissions."""

import sys
import time

from gitcode_api import ci_passed, command, get_pr, positive_int


def main():
    parser = command(__doc__, pr=True)
    parser.add_argument("max_attempts", nargs="?", type=positive_int, default=20)
    parser.add_argument("interval_seconds", nargs="?", type=int, default=30)
    args = parser.parse_args()
    if args.interval_seconds < 0:
        parser.error("间隔不能为负")

    for attempt in range(1, args.max_attempts + 1):
        pr = get_pr(args.token, args.repo, args.number)
        if pr.get("state") != "open":
            raise SystemExit("PR 非 open 或状态未知，停止轮询")
        if ci_passed(pr):
            print("GitCode CI 门禁通过")
            return
        print(f"[{attempt}/{args.max_attempts}] CI 尚未通过或状态未知", file=sys.stderr)
        if attempt < args.max_attempts:
            time.sleep(args.interval_seconds)
    raise SystemExit("轮询结束，请在 PR 页面检查流水线")


if __name__ == "__main__":
    main()
