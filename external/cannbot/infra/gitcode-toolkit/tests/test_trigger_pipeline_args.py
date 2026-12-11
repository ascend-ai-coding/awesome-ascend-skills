# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Offline CLI argument validation tests for trigger_pr_pipeline.sh."""

import os
import shutil
import subprocess
import unittest
import uuid
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "trigger_pr_pipeline.sh"
BASH_BIN = shutil.which("bash") or "/bin/bash"


class TriggerPipelineArgsTest(unittest.TestCase):
    def _run(self, *args):
        env = dict(os.environ, GITCODE_TOKEN=uuid.uuid4().hex)
        return subprocess.run(
            [BASH_BIN, str(SCRIPT), *args],
            env=env,
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=5,
            check=False,
        )

    def test_missing_or_swallowed_option_values_exit_2(self):
        cases = [
            ["--repo"],
            ["--repo", ""],
            ["--repo", "--pr", "123"],
            ["--repo", "cann/ops-math", "--pr"],
            ["--repo", "cann/ops-math", "--pr", "--comment", "compile"],
            ["--repo", "cann/ops-math", "--pr", "123", "--comment"],
            ["--repo", "cann/ops-math", "--pr", "123", "--comment", ""],
        ]
        for args in cases:
            with self.subTest(args=args):
                res = self._run(*args)
                self.assertEqual(res.returncode, 2, res.stdout + res.stderr)

    def test_invalid_repo_or_pr_number_exit_2(self):
        cases = [
            ["--repo", "invalidrepo", "--pr", "123"],
            ["--repo", "cann/ops-math", "--pr", "0"],
            ["--repo", "cann/ops-math", "--pr", "-5"],
            ["--repo", "cann/ops-math", "--pr", "abc"],
        ]
        for args in cases:
            with self.subTest(args=args):
                res = self._run(*args)
                self.assertEqual(res.returncode, 2, res.stdout + res.stderr)


if __name__ == "__main__":
    unittest.main()
