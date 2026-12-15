"""GitCode v5 helpers shared by the merge-flow commands."""

import argparse
import json
import os
import re

import requests


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须为正整数")
    return number


def repository(value):
    parts = value.split("/")
    if len(parts) != 2 or any(
        part in (".", "..") or not re.fullmatch(r"[\w.-]+", part) for part in parts
    ):
        raise argparse.ArgumentTypeError("仓库格式应为 owner/repo")
    return value


def command(description, *, pr=False, fork=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("token", help="传 - 从 GITCODE_ACCESS_TOKEN 读取")
    if fork:
        parser.add_argument("fork", type=repository, help="个人仓 owner/repo")
    parser.add_argument("repo", type=repository, help="上游仓 owner/repo")
    if pr:
        parser.add_argument("number", type=positive_int, help="PR 编号")
    return parser


def request(method, path, token, **kwargs):
    """Keep the original CLI token argument. '-' reads the environment instead."""
    if token == "-":
        token = os.environ.get("GITCODE_ACCESS_TOKEN", "").strip()
    if not token:
        raise SystemExit("请设置 GITCODE_ACCESS_TOKEN")
    headers = {"Accept": "application/json", "PRIVATE-TOKEN": token}
    try:
        response = requests.request(
            method, f"https://api.gitcode.com/api/v5/repos/{path}",
            headers=headers, timeout=(5, 30), allow_redirects=False, **kwargs
        )
        if not 200 <= response.status_code < 300:
            raise SystemExit(f"{method} {path}: HTTP {response.status_code}")
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        # Do not log headers or server responses, which may contain credentials.
        raise SystemExit(f"{method} {path}: {type(exc).__name__}") from None


def get_pr(token, repo, number):
    pr = request("GET", f"{repo}/pulls/{number}", token)
    if not isinstance(pr, dict):
        raise SystemExit("GitCode 返回的 PR 详情格式异常")
    return pr


def ci_passed(pr):
    gates = pr.get("mergeable_state")
    return isinstance(gates, dict) and gates.get("ci_state_passed") is True


def print_json(data):
    print(json.dumps(data, indent=2, ensure_ascii=False))
