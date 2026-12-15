"""Exercise the skill's CLI entry points without a token or network access."""

import io
import json
import os
from pathlib import Path
import runpy
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

import requests


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/agent-tools/gitcode-merge-flow/scripts"
BASE = "https://api.gitcode.com/api/v5/repos/"
OPEN = {
    "state": "open", "mergeable": True, "head": {"sha": "abc"},
    "mergeable_state": {"state": True, "ci_state_passed": True},
}


def response(data, status=200):
    result = Mock(status_code=status)
    result.json.return_value = data
    return result


class TestGitCodeMergeFlow(unittest.TestCase):
    def setUp(self):
        self.http = self.start_patch(patch("requests.request"))
        self.sleep = self.start_patch(patch("time.sleep"))
        self.start_patch(patch.dict(os.environ, GITCODE_ACCESS_TOKEN="test-only"))
        self.start_patch(patch.object(sys, "path", [str(SCRIPTS)] + sys.path))

    def start_patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def cli(self, script, *args, token="-"):
        path = str(SCRIPTS / (script + ".py"))
        output, self.errors = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", [path, token, *args]):
            with redirect_stdout(output), redirect_stderr(self.errors):
                runpy.run_path(path, run_name="__main__")
        return output.getvalue()

    def test_issue_pr_and_link(self):
        self.http.side_effect = [
            response({"number": 12}, 201), response({"number": 42}, 201),
            response([{"number": "12"}]),
        ]
        issue = json.loads(self.cli("create_issue", "org/repo", "标题", "内容"))
        pr = json.loads(self.cli("create_pr", "me/fork", "org/repo", "fix/a", "main",
                                 "修复", "参考 #12", "false"))
        self.cli("link_pr_issue", "org/repo", str(pr["number"]), str(issue["number"]))
        create, submit, link = self.http.call_args_list
        self.assertEqual(create.args, ("POST", BASE + "org/issues"))
        self.assertEqual(create.kwargs["json"]["repo"], "repo")
        self.assertEqual(submit.args, ("POST", BASE + "org/repo/pulls"))
        self.assertEqual(submit.kwargs["json"], {
            "title": "修复", "body": "参考 #12", "head": "me:fix/a", "base": "main",
            "fork_path": "me/fork", "close_related_issue": False,
        })
        self.assertEqual(link.args, ("POST", BASE + "org/repo/pulls/42/issues"))
        self.assertEqual(link.kwargs["json"], [12])
        self.assertEqual(link.kwargs["headers"]["PRIVATE-TOKEN"], "test-only")
        self.assertFalse(link.kwargs["allow_redirects"])
        self.assertIn("timeout", link.kwargs)

    def test_missing_link_is_not_success(self):
        self.http.return_value = response([{"number": "1"}])
        with self.assertRaises(SystemExit):
            self.cli("link_pr_issue", "org/repo", "42", "12")

    def test_comment_page_and_legacy_token(self):
        self.http.return_value = response([])
        self.cli("get_pr_comments", "org/repo", "42", "diff_comment", "2", "50", token="legacy")
        kwargs = self.http.call_args.kwargs
        self.assertEqual(kwargs["headers"]["PRIVATE-TOKEN"], "legacy")
        self.assertEqual(kwargs["params"], {"comment_type": "diff_comment", "page": 2, "per_page": 50})

    def test_ci_does_not_depend_on_mergeable(self):
        self.http.side_effect = [
            response(dict(OPEN, mergeable_state={"ci_state_passed": False})),
            response(dict(OPEN, mergeable=False)),
        ]
        self.cli("check_pipeline_status", "org/repo", "42", "2", "5")
        self.sleep.assert_called_once_with(5)
        self.assertEqual(self.http.call_count, 2)

    def test_missing_or_malformed_ci_times_out_without_final_sleep(self):
        for gates in (None, {}, "unknown", {"ci_state_passed": "false"}):
            self.http.return_value = response(dict(OPEN, mergeable_state=gates))
            with self.subTest(gates=gates), self.assertRaises(SystemExit):
                self.cli("check_pipeline_status", "org/repo", "42", "1")
        self.sleep.assert_not_called()

    def test_closed_pr_stops_polling(self):
        self.http.return_value = response(dict(OPEN, state="closed"))
        with self.assertRaises(SystemExit):
            self.cli("check_pipeline_status", "org/repo", "42")
        self.http.assert_called_once()
        self.sleep.assert_not_called()

    def test_no_put_when_preflight_fails(self):
        for change in (
            {"state": "merged"}, {"mergeable": False}, {"head": {"sha": "def"}},
            {"mergeable_state": {"ci_state_passed": False, "state": True}},
            {"mergeable_state": {"ci_state_passed": True, "state": False}},
        ):
            self.http.reset_mock()
            self.http.return_value = response(dict(OPEN, **change))
            with self.subTest(change=change), self.assertRaises(SystemExit):
                self.cli("merge_pr", "org/repo", "42", "--expected-sha", "abc")
            self.http.assert_called_once()
            self.assertEqual(self.http.call_args.args[0], "GET")

    def test_squash_and_rebase_payloads(self):
        for method, count, expected, squash in (
            ("squash", 0, "merge", True), ("merge", 2, "merge", True),
            ("rebase", 1, "rebase", False), ("merge", 1, "merge", False),
        ):
            with self.subTest(method=method, count=count):
                pages = [response([{}] * count)] if count else []
                self.http.side_effect = pages + [response(OPEN), response({"merged": True})]
                output = self.cli("merge_pr", "org/repo", "42", method, "--expected-sha", "abc")
                self.assertTrue(json.loads(output)["merged"])
                self.assertEqual(self.http.call_args.args, ("PUT", BASE + "org/repo/pulls/42/merge"))
                self.assertEqual(self.http.call_args.kwargs["json"],
                                 {"merge_method": expected, "squash": squash})

    def test_negative_merge_response(self):
        self.http.side_effect = [response(OPEN), response({"merged": False})]
        with self.assertRaises(SystemExit):
            self.cli("merge_pr", "org/repo", "42")

    def test_auth_and_transport_errors_do_not_reveal_token(self):
        self.http.side_effect = [response({}, 403), requests.Timeout("test-only")]
        for _ in range(2):
            with self.assertRaises(SystemExit) as result:
                self.cli("get_pr_details", "org/repo", "42")
            self.assertNotIn("test-only", str(result.exception))

    def test_missing_token_and_invalid_repo_never_send(self):
        os.environ.pop("GITCODE_ACCESS_TOKEN")
        with self.assertRaises(SystemExit):
            self.cli("get_pr_details", "org/repo", "42")
        with self.assertRaises(SystemExit):
            self.cli("create_issue", "../repo", "title", "body", token="legacy")
        self.http.assert_not_called()


if __name__ == "__main__":
    unittest.main()
