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
"""test_implementation_review.py — 实现审查门禁（门禁 1/2/3）单元测试。

覆盖：lingxi quick-batch before/after 配对、门禁2 显著性/不确定判定、
门禁3 单 case 拉动与严重回退、门禁1 实质改动/仅格式改动、ops per-shape
证据、证据缺失 exit 3、refine 复核辅助函数。
"""

import json
import os
import shutil
import sys
import tempfile
import unittest

SCRIPTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"
)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import implementation_review as ir  # noqa: E402
import wm_ops  # noqa: E402


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def perf_report(
    rows,
    timing_method="msprof.quick.Task_Duration.batch",
    device_id=3,
    warmup=3,
    repeats=1,
):
    """rows = [(case, before_us, after_us_or_None)] → 候选 performance.json。

    若 after_us 为 None 视为修改前 asc-only 测量（speedup 字段为空）。
    """
    per_case = []
    speedups = []
    for case, before_us, after_us in rows:
        asc = after_us if after_us is not None else before_us
        sp = (before_us / asc) if before_us and asc else None
        if sp is not None:
            speedups.append(sp)
        per_case.append(
            {
                "case": case,
                "shape": f"shape_{case}",
                "dtype": "float16",
                "ref_us": before_us,
                "asc_us": asc,
                "speedup": sp,
                "ref_error": None,
                "asc_error": None,
            }
        )
    geomean = None
    if speedups:
        geomean = math_geomean(speedups)
    return {
        "task": "parallel_0",
        "n_cases_total": len(per_case),
        "n_cases_valid": len(speedups),
        "geomean_speedup": geomean,
        "mean_speedup": (sum(speedups) / len(speedups)) if speedups else None,
        "median_speedup": sorted(speedups)[len(speedups) // 2] if speedups else None,
        "min_speedup": min(speedups) if speedups else None,
        "max_speedup": max(speedups) if speedups else None,
        "warmup": warmup,
        "repeats": repeats,
        "seed": 0,
        "device_id": device_id,
        "timing_method": timing_method,
        "profiling_mode": "quick",
        "asc_mode": "batch",
        "per_case": per_case,
    }


def math_geomean(values):
    import math

    return math.exp(sum(math.log(v) for v in values) / len(values))


class ImplementationReviewLingxiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="review_test_")
        self.variant = os.path.join(self.tmp, "EVO", "round_1", "parallel_0")
        os.makedirs(os.path.join(self.variant, "kernel"))
        os.makedirs(os.path.join(self.variant, "review", "before", "kernel"))
        self._write(
            os.path.join(self.variant, "review", "before", "kernel", "op.cpp"),
            "void Kernel() {\n  // before\n  CopyIn();\n}\n",
        )
        self._write(
            os.path.join(self.variant, "kernel", "op.cpp"),
            "void Kernel() {\n  // after\n  CopyIn();\n  DoubleBuffer();\n}\n",
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def _write(path, text):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def _evidence(self, before_rows, after_rows, **kwargs):
        write_json(
            os.path.join(self.variant, "review", "before", "performance.json"),
            perf_report(before_rows),
        )
        write_json(
            os.path.join(self.variant, "performance.json"), perf_report(after_rows)
        )
        return ir.build_review_report(
            self.variant, mode="lingxi", expected_cases=len(after_rows), **kwargs
        )

    def test_all_gates_pass_on_broad_improvement(self):
        before = [(0, 100.0, None), (1, 120.0, None), (2, 80.0, None), (3, 200.0, None)]
        after = [(0, 100.0, 80.0), (1, 120.0, 96.0), (2, 80.0, 64.0), (3, 200.0, 160.0)]
        report = self._evidence(before, after)
        self.assertEqual(report["gate1"]["verdict"], "pass")
        self.assertEqual(report["gate2"]["verdict"], "pass")
        self.assertEqual(report["gate3"]["verdict"], "pass")
        self.assertEqual(report["deterministic_overall"], "pass")
        self.assertAlmostEqual(report["gate2"]["improvement_pct"], 25.0, places=1)
        self.assertEqual(report["gate3"]["n_improved"], 4)

    def test_gate2_inconclusive_below_noise_threshold(self):
        before = [(0, 100.0, None), (1, 100.0, None), (2, 100.0, None)]
        after = [(0, 100.0, 99.0), (1, 100.0, 99.0), (2, 100.0, 99.0)]
        report = self._evidence(before, after)
        self.assertEqual(report["gate2"]["verdict"], "inconclusive")
        self.assertIn("repeats=3", " ".join(report["gate2"]["reasons"]))
        self.assertEqual(report["deterministic_overall"], "fail")

    def test_gate3_single_case_driven(self):
        before = [
            (0, 100.0, None),
            (1, 100.0, None),
            (2, 100.0, None),
            (3, 100.0, None),
        ]
        after = [
            (0, 100.0, 50.0),
            (1, 100.0, 100.0),
            (2, 100.0, 100.0),
            (3, 100.0, 100.0),
        ]
        report = self._evidence(before, after)
        self.assertEqual(report["gate2"]["verdict"], "pass")
        self.assertEqual(report["gate3"]["verdict"], "fail")
        self.assertTrue(
            any("single_case_driven" in r for r in report["gate3"]["reasons"])
        )
        self.assertAlmostEqual(report["gate3"]["dominant_case_share"], 1.0, places=2)

    def test_gate3_severe_case_regression(self):
        before = [(0, 100.0, None), (1, 100.0, None), (2, 100.0, None)]
        after = [(0, 100.0, 70.0), (1, 100.0, 70.0), (2, 100.0, 150.0)]
        report = self._evidence(before, after)
        self.assertEqual(report["gate3"]["verdict"], "fail")
        self.assertTrue(
            any("severe_case_regression" in r for r in report["gate3"]["reasons"])
        )

    def test_gate1_cosmetic_only_change_fails(self):
        self._write(
            os.path.join(self.variant, "kernel", "op.cpp"),
            "void Kernel() {\n  // after\n  // extra comment\n  CopyIn();\n}\n",
        )
        before = [(0, 100.0, None), (1, 100.0, None)]
        after = [(0, 100.0, 80.0), (1, 100.0, 80.0)]
        report = self._evidence(before, after)
        self.assertEqual(report["gate1"]["verdict"], "fail")
        self.assertTrue(report["gate1"]["cosmetic_only"])

    def test_missing_before_performance_is_evidence_error(self):
        write_json(
            os.path.join(self.variant, "performance.json"),
            perf_report([(0, 100.0, 80.0)]),
        )
        with self.assertRaises(ir.ReviewEvidenceError):
            ir.build_review_report(self.variant, mode="lingxi")

    def test_cross_device_comparison_fails_gate2(self):
        write_json(
            os.path.join(self.variant, "review", "before", "performance.json"),
            perf_report([(0, 100.0, None)], device_id=3),
        )
        write_json(
            os.path.join(self.variant, "performance.json"),
            perf_report([(0, 100.0, 80.0)], device_id=7),
        )
        report = ir.build_review_report(self.variant, mode="lingxi")
        self.assertEqual(report["gate2"]["verdict"], "fail")
        self.assertTrue(any("跨卡" in r for r in report["gate2"]["reasons"]))


class ImplementationReviewOpsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="review_ops_")
        self.evo = os.path.join(self.tmp, "EVO")
        self.variant = os.path.join(self.evo, "round_1", "parallel_0")
        os.makedirs(os.path.join(self.evo, "shared", "original", "op_kernel"))
        os.makedirs(os.path.join(self.variant, "modified_files", "op_kernel"))
        self._write(
            os.path.join(self.evo, "shared", "original", "op_kernel", "op.cpp"),
            "void Kernel() { CopyIn(); }\n",
        )
        self._write(
            os.path.join(self.variant, "modified_files", "op_kernel", "op.cpp"),
            "void Kernel() { CopyIn(); DoubleBuffer(); }\n",
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def _write(path, text):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def _eval(self, target_rows, generalization_rows=None):
        def entry(name, bt, et, speedup, cv):
            return {
                "name": name,
                "baseline_time_us": bt,
                "evolved_time_us": et,
                "speedup": speedup,
                "precision_passed": True,
                "baseline_precision_passed": True,
                "cv_pct": cv,
                "compilation_success": True,
            }

        write_json(
            os.path.join(self.variant, "evaluation_results.json"),
            {
                "op_name": "op",
                "eval_backend": "forge",
                "device_id": 3,
                "shapes_mode": "all",
                "shape_results": {
                    "target": [
                        entry(n, b, e, b / e, cv) for n, b, e, cv in target_rows
                    ],
                    "generalization": [
                        entry(n, b, e, b / e, cv)
                        for n, b, e, cv in (generalization_rows or [])
                    ],
                },
                "aggregate": {
                    "target_geo_mean_speedup": math_geomean(
                        [b / e for _, b, e, _ in target_rows]
                    )
                    if target_rows
                    else None,
                },
                "gating": "all_target_above_baseline",
            },
        )

    def test_ops_multi_shape_pass(self):
        self._eval(
            target_rows=[("t0", 100.0, 75.0, 3.0), ("t1", 200.0, 160.0, 4.0)],
            generalization_rows=[("g0", 100.0, 100.0, 3.0)],
        )
        report = ir.build_review_report(self.variant, mode="ops")
        self.assertEqual(report["gate1"]["verdict"], "pass")
        self.assertEqual(report["gate2"]["verdict"], "pass")
        self.assertEqual(report["gate3"]["verdict"], "pass")
        self.assertEqual(report["gate3"]["n_cases"], 3)

    def test_ops_single_shape_dominated_by_one_target(self):
        self._eval(
            target_rows=[("t0", 100.0, 50.0, 2.0), ("t1", 100.0, 100.0, 2.0)],
            generalization_rows=[("g0", 100.0, 100.0, 2.0)],
        )
        report = ir.build_review_report(self.variant, mode="ops")
        self.assertEqual(report["gate2"]["verdict"], "pass")
        self.assertEqual(report["gate3"]["verdict"], "fail")
        self.assertTrue(
            any("single_case_driven" in r for r in report["gate3"]["reasons"])
        )

    def test_ops_generalization_regression_fails_gate3(self):
        self._eval(
            target_rows=[("t0", 100.0, 70.0, 2.0), ("t1", 100.0, 80.0, 2.0)],
            generalization_rows=[("g0", 100.0, 110.0, 2.0)],
        )
        report = ir.build_review_report(self.variant, mode="ops")
        self.assertEqual(report["gate3"]["verdict"], "fail")
        self.assertTrue(
            any("generalization_regression" in r for r in report["gate3"]["reasons"])
        )

    def test_ops_gate2_uses_parent_as_before_anchor(self):
        # 本节点 vs baseline 看似提升（100→90），但父变体已是 80 → 相对修改前
        # 实际退化，门禁2 必须 fail。
        self._eval(target_rows=[("t0", 100.0, 90.0, 2.0)])
        parent_dir = os.path.join(self.evo, "round_1", "parallel_parent")
        write_json(
            os.path.join(parent_dir, "evaluation_results.json"),
            {
                "eval_backend": "forge",
                "shape_results": {
                    "target": [
                        {
                            "name": "t0",
                            "baseline_time_us": 100.0,
                            "evolved_time_us": 80.0,
                            "speedup": 1.25,
                            "precision_passed": True,
                            "cv_pct": 2.0,
                            "compilation_success": True,
                        }
                    ],
                    "generalization": [],
                },
                "aggregate": {"target_geo_mean_speedup": 1.25},
            },
        )
        report = ir.build_review_report(
            self.variant,
            mode="ops",
            before_eval_results=os.path.join(parent_dir, "evaluation_results.json"),
        )
        self.assertEqual(report["gate2"]["verdict"], "fail")
        self.assertAlmostEqual(
            report["gate2"]["geomean_ratio_vs_before"], 80.0 / 90.0, places=3
        )
        self.assertAlmostEqual(
            report["candidate_stats"]["geomean_speedup"], 100.0 / 90.0, places=3
        )

    def test_recompute_review_gates_matches_build(self):
        self._eval(target_rows=[("t0", 100.0, 70.0, 2.0)])
        recomputed = ir.recompute_review_gates(self.variant, mode="ops")
        self.assertEqual(recomputed["gate2"]["verdict"], "pass")
        self.assertEqual(recomputed["gate3"]["verdict"], "pass")
        self.assertTrue(recomputed["gate1"]["changed_file_count"] >= 1)

    def _ctx(self, required=True):
        return wm_ops._RefineContext(
            nodes={},
            round_num=1,
            results_dir=os.path.dirname(self.variant),
            summary_lines=[],
            pending_diagnosis=[],
            expected_cases=None,
            implementation_review_required=required,
            agent_path="ops",
            review_warnings=[],
        )

    def _with_review(self, overall="accept", gate2="pass", reviewer="claude"):
        path = os.path.join(self.variant, "evaluation_results.json")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["implementation_review"] = {
            "schema_version": 1,
            "reviewer": reviewer,
            "overall": overall,
            "gate1": {"verdict": "pass"},
            "gate2": {"verdict": gate2},
            "gate3": {"verdict": "pass"},
            "feedback": {
                "avg_speedup": 1.2,
                "geomean_speedup": 1.18,
                "per_case": [
                    {
                        "id": "shape:target:t0",
                        "before_us": 100.0,
                        "after_us": 70.0,
                        "speedup_vs_before": 1.43,
                        "status": "improved",
                    }
                ],
            },
            "evidence_path": "review/evidence_final.json",
        }
        write_json(path, data)
        return data

    def test_refine_check_accepts_verified_review(self):
        self._eval(target_rows=[("t0", 100.0, 70.0, 2.0)])
        data = self._with_review()
        check = wm_ops._check_implementation_review(self.variant, data, self._ctx())
        self.assertTrue(check["ok"], check)

    def test_refine_check_blocks_non_claude_reviewer(self):
        self._eval(target_rows=[("t0", 100.0, 70.0, 2.0)])
        data = self._with_review(reviewer="legacy-reviewer")
        check = wm_ops._check_implementation_review(self.variant, data, self._ctx())
        self.assertFalse(check["ok"])
        self.assertIn("reviewer 非 claude", check["blocking_reason"])

    def test_write_eval_review_block_uses_evidence_and_enforces_accept(self):
        self._eval(target_rows=[("t0", 100.0, 70.0, 2.0)])
        report = ir.build_review_report(self.variant, mode="ops", write_by_case=False)
        eval_path = os.path.join(self.variant, "evaluation_results.json")
        block = ir.write_eval_review_block(
            eval_path,
            report,
            reviewer="claude",
            overall="accept",
            reviewed_phase="final",
            gate1_verdict="pass",
        )
        self.assertEqual(block["reviewer"], "claude")
        self.assertEqual(block["overall"], "accept")
        self.assertEqual(block["gate2"]["verdict"], "pass")
        # 数值来自 evidence，而不是调用方手填
        self.assertAlmostEqual(
            block["gate2"]["geomean_ratio_vs_before"], 100.0 / 70.0, places=3
        )

    def test_write_eval_review_block_downgrades_invalid_accept(self):
        self._eval(target_rows=[("t0", 100.0, 99.0, 70.0)])
        report = ir.build_review_report(self.variant, mode="ops", write_by_case=False)
        eval_path = os.path.join(self.variant, "evaluation_results.json")
        block = ir.write_eval_review_block(
            eval_path, report, reviewer="claude", overall="accept", gate1_verdict="pass"
        )
        self.assertEqual(block["overall"], "reject")

    def test_refine_check_blocks_missing_review(self):
        self._eval(target_rows=[("t0", 100.0, 70.0, 2.0)])
        path = os.path.join(self.variant, "evaluation_results.json")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        check = wm_ops._check_implementation_review(self.variant, data, self._ctx())
        self.assertFalse(check["ok"])
        self.assertIn("implementation_review_missing", check["blocking_reason"])

    def test_refine_check_blocks_rejected_or_failed_gate(self):
        self._eval(target_rows=[("t0", 100.0, 70.0, 2.0)])
        data = self._with_review(overall="reject", gate2="fail")
        check = wm_ops._check_implementation_review(self.variant, data, self._ctx())
        self.assertFalse(check["ok"])
        self.assertIn("implementation_review_rejected", check["blocking_reason"])

    def test_refine_check_blocks_tampered_claim(self):
        # 实测只提升 1%（噪声带内），worker 却写 gate2=pass —— 复核必须拦截。
        self._eval(target_rows=[("t0", 100.0, 99.0, 70.0)])
        data = self._with_review()
        check = wm_ops._check_implementation_review(self.variant, data, self._ctx())
        self.assertFalse(check["ok"])
        self.assertIn("review_gate", check["blocking_reason"])


if __name__ == "__main__":
    unittest.main()
