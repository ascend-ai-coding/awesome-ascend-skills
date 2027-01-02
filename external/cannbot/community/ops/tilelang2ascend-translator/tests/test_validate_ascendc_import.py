# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Regression test for validator dependency discovery in the installed layout."""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_ascendc_impl.py"
SPEC = importlib.util.spec_from_file_location("validate_ascendc_import_under_test", SCRIPT)
validator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validator)


class ValidatorImportTest(unittest.TestCase):
    def test_help_imports_triton_dependency_without_pythonpath(self):
        """python -I prevents PYTHONPATH from masking a bad hard-coded path."""
        completed = subprocess.run(
            [sys.executable, "-I", str(SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(
            completed.returncode,
            0,
            msg=(completed.stdout or "") + (completed.stderr or ""),
        )
        self.assertIn("usage:", completed.stdout.lower())
        self.assertNotIn("ModuleNotFoundError", completed.stderr)

    def test_resolver_supports_source_and_nested_install_layouts(self):
        """Directory depth changes must not affect dependency discovery."""
        layouts = (
            "community/ops/tilelang2ascend-translator/scripts",
            "ops/tilelang2ascend-translator/scripts",
            "vendor/custom/community/ops/tilelang2ascend-translator/scripts",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dependency = root / "ops" / "triton-op-verifier" / "scripts"
            dependency.mkdir(parents=True)
            (dependency / "validate_triton_impl.py").write_text("", encoding="utf-8")

            for layout in layouts:
                with self.subTest(layout=layout):
                    script = root / layout / "validate_ascendc_impl.py"
                    self.assertEqual(
                        validator._find_triton_scripts(script), dependency
                    )

    def test_resolver_reports_missing_dependency(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_script = Path(tmp) / "ops" / "translator" / "scripts" / "validate.py"
            with self.assertRaisesRegex(
                FileNotFoundError, "Cannot locate validate_triton_impl.py"
            ):
                validator._find_triton_scripts(missing_script)


if __name__ == "__main__":
    unittest.main()
