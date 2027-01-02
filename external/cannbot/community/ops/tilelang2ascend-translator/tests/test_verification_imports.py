# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Regression tests for profiling dependency discovery in both verifiers."""

import subprocess
import sys
import unittest
from pathlib import Path


OPS_ROOT = Path(__file__).resolve().parents[2]
VERIFIERS = (
    OPS_ROOT / "tilelang2ascend-translator/scripts/verification_ascendc.py",
    OPS_ROOT / "tilelang2ascend-tilelang-designer/scripts/verification_tilelang.py",
)
_IMPORT_CHECK = """
import importlib.util
import sys
path = sys.argv[1]
spec = importlib.util.spec_from_file_location("verifier_under_test", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
"""


class VerificationImportTest(unittest.TestCase):
    def test_verifiers_import_without_pythonpath(self):
        """Both verifiers must find msprof_perf_summary in isolated Python."""
        for script in VERIFIERS:
            with self.subTest(script=script.name):
                completed = subprocess.run(
                    [sys.executable, "-I", "-c", _IMPORT_CHECK, str(script)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    completed.returncode,
                    0,
                    msg=(completed.stdout or "") + (completed.stderr or ""),
                )
                self.assertNotIn("ModuleNotFoundError", completed.stderr)


if __name__ == "__main__":
    unittest.main()
