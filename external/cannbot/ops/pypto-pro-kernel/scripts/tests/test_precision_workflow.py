# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# You may obtain a copy of the License at:
#     https://www.hiascend.com/LICENSE/Cann_OPEN_SW_ARCH_V2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from precision_compare import NearZeroTolerance, check_precision
from precision_workflow import run_precision_case


class PrecisionWorkflowTest(unittest.TestCase):
    def test_near_zero_gate_preserves_large_and_nonfinite_failures(self):
        golden = torch.tensor([1e-20, 0, 1, 2], dtype=torch.bfloat16)
        actual = torch.tensor([1e-3, 0, 1, 2], dtype=torch.bfloat16)
        policy = NearZeroTolerance(1e-3, 2e-3)
        self.assertFalse(check_precision(actual, golden)[0])
        passed, summary = check_precision(actual, golden, near_zero=policy)
        self.assertTrue(passed, summary)
        self.assertIn("raw_mean_relative_error", summary)
        actual[1] = 4e-3
        self.assertFalse(check_precision(actual, golden, near_zero=policy)[0])
        actual[1], actual[3] = 0, 3
        self.assertFalse(check_precision(actual, golden, near_zero=policy)[0])
        actual[3] = float("inf")
        self.assertFalse(check_precision(actual, golden, near_zero=policy)[0])

    def test_stress_absolute_limit_catches_a_localized_outlier(self):
        golden = torch.ones(1024, dtype=torch.bfloat16)
        golden[0] = 0
        actual = golden.clone()
        actual[0] = 0.04
        self.assertTrue(check_precision(actual, golden)[0])
        self.assertFalse(check_precision(actual, golden, near_zero=NearZeroTolerance(1e-3, 0.03125))[0])

    def test_cache_reuses_same_fixture_and_invalidates_changed_input_or_reference(self):
        calls = []

        def reference(inputs):
            calls.append(inputs["tensor"].item())
            return inputs["tensor"] + 1

        with tempfile.TemporaryDirectory() as cache, io.StringIO() as output, redirect_stdout(output):
            def verify(value, version, cache_dir, add=1):
                return run_precision_case(
                    "case", lambda: {"tensor": torch.tensor(value, dtype=torch.bfloat16)},
                    lambda fixture: fixture["tensor"] + add, reference,
                    reference_identity={"backend": version}, cache_dir=cache_dir,
                )

            _, miss = verify(1, "FP32", cache)
            ok, hit = verify(1, "FP32", cache)
            self.assertTrue(ok)
            self.assertEqual((miss["cache"], hit["cache"]), ("miss", "hit"))
            self.assertEqual(miss["golden_key"], hit["golden_key"])
            self.assertEqual(hit["reference_s"], 0)
            wrong, reread = verify(1, "FP32", cache, add=2)
            self.assertFalse(wrong)
            self.assertEqual(hit["golden_key"], reread["golden_key"])
            _, changed = verify(2, "FP32", cache)
            _, updated = verify(1, "FP32-v2", cache)
            _, audit = verify(1, "FP64", None)
            self.assertEqual((changed["cache"], updated["cache"], audit["cache"]),
                             ("miss", "miss", "disabled"))
            self.assertEqual(calls, [1, 2, 1, 1])
            records = [json.loads(line.removeprefix("PYPTO_PRECISION ")) for line in output.getvalue().splitlines()]
            self.assertEqual(records[-2]["event"], "case_start")
            self.assertEqual(records[-1]["status"], "pass")
            for key in ("input_s", "candidate_s", "compare_s", "wall_s"):
                self.assertGreaterEqual(records[-1][key], 0)


if __name__ == "__main__":
    unittest.main()
