#!/usr/bin/env python3
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
# ----------------------------------------------------------------------------------------------------------
"""test_apply_param_overrides.py — apply_param_overrides.py 单元测试。

覆盖：正常应用 / 多配置选择 / old 未命中 / 命中次数不符 / 路径越界 /
dst 已存在拒绝 / 失败时不留半成品。
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APPLY_PY = os.path.join(SCRIPTS_DIR, "scripts", "apply_param_overrides.py")


def run_apply(*args):
    return subprocess.run(
        [sys.executable, APPLY_PY, *args], capture_output=True, text=True, timeout=60
    )


class ApplyParamOverridesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="param_apply_test_")
        self.src = os.path.join(self.tmp, "src")
        os.makedirs(os.path.join(self.src, "kernel"))
        self.kernel = os.path.join(self.src, "kernel", "foo.cpp")
        with open(self.kernel, "w", encoding="utf-8") as f:
            f.write("constexpr int TILE = 64;\nconstexpr int CORES = 4;\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _config(self, payload, name="proposals.json"):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        return path

    def test_apply_single_config(self):
        cfg = self._config(
            {
                "config_index": 1,
                "hypothesis": "tile up",
                "patches": [
                    {"file": "kernel/foo.cpp", "old": "TILE = 64", "new": "TILE = 128"}
                ],
            }
        )
        dst = os.path.join(self.tmp, "dst")
        r = run_apply("--src", self.src, "--dst", dst, "--config", cfg)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertIn('"ok": true', r.stdout)
        with open(os.path.join(dst, "kernel", "foo.cpp"), encoding="utf-8") as f:
            self.assertIn("TILE = 128", f.read())

    def test_apply_config_from_list(self):
        cfg = self._config(
            {
                "configs": [
                    {
                        "config_index": 1,
                        "patches": [
                            {
                                "file": "kernel/foo.cpp",
                                "old": "CORES = 4",
                                "new": "CORES = 8",
                            }
                        ],
                    },
                    {
                        "config_index": 2,
                        "patches": [
                            {
                                "file": "kernel/foo.cpp",
                                "old": "TILE = 64",
                                "new": "TILE = 256",
                            }
                        ],
                    },
                ]
            }
        )
        dst = os.path.join(self.tmp, "dst")
        r = run_apply(
            "--src", self.src, "--dst", dst, "--config", cfg, "--config-index", "1"
        )
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        with open(os.path.join(dst, "kernel", "foo.cpp"), encoding="utf-8") as f:
            self.assertIn("TILE = 256", f.read())

    def test_missing_old_string_fails_without_dst(self):
        cfg = self._config(
            {
                "patches": [
                    {"file": "kernel/foo.cpp", "old": "TILE = 32", "new": "TILE = 64"}
                ]
            }
        )
        dst = os.path.join(self.tmp, "dst")
        r = run_apply("--src", self.src, "--dst", dst, "--config", cfg)
        self.assertEqual(r.returncode, 2)
        self.assertFalse(os.path.exists(dst))

    def test_count_mismatch_fails(self):
        cfg = self._config(
            {
                "patches": [
                    {
                        "file": "kernel/foo.cpp",
                        "old": "constexpr",
                        "new": "static constexpr",
                        "count": 1,
                    }
                ]
            }
        )
        dst = os.path.join(self.tmp, "dst")
        r = run_apply("--src", self.src, "--dst", dst, "--config", cfg)
        self.assertEqual(r.returncode, 2)
        self.assertIn("命中 2 次", r.stdout)

    def test_path_escape_rejected(self):
        cfg = self._config(
            {"patches": [{"file": "../evil.cpp", "old": "a", "new": "b"}]}
        )
        r = run_apply(
            "--src", self.src, "--dst", os.path.join(self.tmp, "dst"), "--config", cfg
        )
        self.assertEqual(r.returncode, 2)
        self.assertIn("非法文件路径", r.stdout)

    def test_existing_dst_rejected(self):
        cfg = self._config(
            {
                "patches": [
                    {"file": "kernel/foo.cpp", "old": "TILE = 64", "new": "TILE = 128"}
                ]
            }
        )
        dst = os.path.join(self.tmp, "dst")
        os.makedirs(dst)
        r = run_apply("--src", self.src, "--dst", dst, "--config", cfg)
        self.assertEqual(r.returncode, 2)
        self.assertIn("dst 已存在", r.stdout)


if __name__ == "__main__":
    unittest.main()
