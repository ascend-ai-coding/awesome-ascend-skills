# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Offline regression tests for strict GitCode PR/Issue URL parsing."""

import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from parse_gitcode_url import parse_url


class ParseGitcodeUrlTest(unittest.TestCase):
    def test_accepts_supported_urls(self):
        cases = [
            ("https://gitcode.com/cann/ops-math/pulls/123", "pr", 123),
            ("http://gitcode.com/cann/ops-math/issues/456/", "issue", 456),
            ("https://gitcode.com/cann/ops-math/merge_requests/789?tab=diff#note_1", "pr", 789),
        ]
        for url, expected_type, expected_number in cases:
            with self.subTest(url=url):
                result = parse_url(url)
                self.assertEqual(result["owner"], "cann")
                self.assertEqual(result["repo"], "ops-math")
                self.assertEqual(result["type"], expected_type)
                self.assertEqual(result["number"], expected_number)

    def test_rejects_untrusted_or_malformed_urls(self):
        cases = [
            "https://evil.example/path/https://gitcode.com/cann/ops-nn/pulls/123",
            "https://gitcode.com.evil.example/cann/ops-nn/pulls/123",
            "https://user@gitcode.com/cann/ops-nn/pulls/123",
            "ftp://gitcode.com/cann/ops-nn/pulls/123",
            "https://gitcode.com/cann/ops-nn/pulls/123/extra",
            "https://gitcode.com/cann/ops-nn/pulls/123junk",
            "https://gitcode.com/cann/ops-nn/unknown/123",
            "https://gitcode.com/cann/ops-nn/pulls/",
            "prefix https://gitcode.com/cann/ops-nn/pulls/123",
        ]
        for url in cases:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    parse_url(url)


if __name__ == "__main__":
    unittest.main()
