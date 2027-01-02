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
"""test_param_sweep.py — Phase 2.0 参数扫描（param_sweep → node.param_tuning）单元测试。

覆盖：_parse_param_sweep 契约校验（合法块 / 缺块向后兼容 / argmax 不一致 /
索引越界 / 轮数溢出 / 失败配置计数 / ±5% 容差）/ _backfill_param_tuning
（回填 + declared>0 缺块告警 + declared=0 静默 + 不一致不回填）/
_process_passed_variant 集成路径（回填 + 子节点提示注入 + 无块向后兼容）/
refine 端到端（state.json run_config 声明轮数串联）/
_declared_param_rounds（state.json 读取与降级）。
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

import wm_ops  # noqa: E402
from wm_ops import (  # noqa: E402
    _RefineContext,
    _VariantEvalInput,
    _backfill_param_tuning,
    _declared_param_rounds,
    _parse_param_sweep,
    _process_passed_variant,
    refine,
)


def make_sweep(
    initial=1.20,
    speeds=(1.20, None, 1.31, 1.35, 1.10, 1.02),
    declared=5,
    best_index=3,
    best_speed=None,
):
    """构造一个 param_sweep 块。speeds 中 None = failed_build。

    默认参数下 max(passed ∪ initial) = 1.35（config_3），契约自洽。
    """
    configs = []
    for i, s in enumerate(speeds):
        configs.append(
            {
                "i": i,
                "status": "passed" if s is not None else "failed_build",
                "speedup": s,
                "params": {"cfg": i},
            }
        )
    if best_speed is None:
        best_speed = speeds[best_index] if 0 <= best_index < len(speeds) else 1.0
    return {
        "rounds_declared": declared,
        "rounds_executed": len(speeds) - 1,
        "initial_speedup": initial,
        "best_config_index": best_index,
        "best_speedup": best_speed,
        "configs": configs,
        "best_params": {"cfg": best_index},
    }


def make_ctx(nodes=None, param_tuning_rounds=5):
    return _RefineContext(
        nodes=nodes or {},
        round_num=1,
        results_dir="/nonexistent/round_1",
        summary_lines=[],
        pending_diagnosis=[],
        param_tuning_rounds=param_tuning_rounds,
    )


class ParseParamSweepTest(unittest.TestCase):
    def test_valid_block(self):
        parsed, issues = _parse_param_sweep({"param_sweep": make_sweep()})
        self.assertEqual(issues, [])
        self.assertEqual(parsed["rounds"], 5)
        self.assertEqual(parsed["initial_speedup"], 1.20)
        self.assertEqual(parsed["best_speedup"], 1.35)
        self.assertEqual(parsed["best_params"], {"cfg": 3})
        self.assertEqual(len(parsed["sweep"]), 6)
        self.assertEqual(parsed["sweep"][1]["status"], "failed_build")
        self.assertIsNone(parsed["sweep"][1]["speedup"])

    def test_missing_block_backward_compat(self):
        parsed, issues = _parse_param_sweep({"comparison": {}})
        self.assertIsNone(parsed)
        self.assertEqual(issues, [])

    def test_non_dict_block(self):
        parsed, issues = _parse_param_sweep({"param_sweep": "oops"})
        self.assertIsNone(parsed)
        self.assertEqual(issues, [])

    def test_best_mismatch(self):
        sweep = make_sweep(best_speed=1.20)  # 真实 argmax = 1.35，偏差 > 5%
        parsed, issues = _parse_param_sweep({"param_sweep": sweep})
        self.assertIsNone(parsed)
        self.assertTrue(
            any("param_sweep_best_mismatch" in i for i in issues), msg=str(issues)
        )

    def test_best_within_tolerance(self):
        sweep = make_sweep(best_speed=1.36)  # 与 1.35 偏差 < 5%，容差内
        parsed, issues = _parse_param_sweep({"param_sweep": sweep})
        self.assertEqual(issues, [])
        self.assertEqual(parsed["best_speedup"], 1.36)

    def test_best_index_invalid(self):
        sweep = make_sweep(best_index=99)
        parsed, issues = _parse_param_sweep({"param_sweep": sweep})
        self.assertIsNone(parsed)
        self.assertTrue(any("param_sweep_best_index_invalid" in i for i in issues))

    def test_rounds_overflow(self):
        sweep = make_sweep(declared=2)  # executed=5 > declared=2
        parsed, issues = _parse_param_sweep({"param_sweep": sweep})
        self.assertIsNone(parsed)
        self.assertTrue(any("param_sweep_rounds_overflow" in i for i in issues))

    def test_configs_missing(self):
        sweep = {"configs": [], "best_config_index": 0, "best_speedup": 1.0}
        parsed, issues = _parse_param_sweep({"param_sweep": sweep})
        self.assertIsNone(parsed)
        self.assertTrue(any("param_sweep_configs_missing" in i for i in issues))

    def test_no_passed_configs(self):
        # 全部 failed 且 initial 非法 → 无法校验 argmax
        sweep = make_sweep(
            speeds=(None, None), initial=None, best_index=0, best_speed=1.0, declared=1
        )
        parsed, issues = _parse_param_sweep({"param_sweep": sweep})
        self.assertIsNone(parsed)
        self.assertTrue(any("param_sweep_no_passed" in i for i in issues))

    def test_initial_wins_is_valid(self):
        # 所有调整都不如 config_0 → best=initial，契约自洽
        sweep = make_sweep(
            speeds=(1.20, 1.10, 1.15),
            initial=1.20,
            best_index=0,
            best_speed=1.20,
            declared=2,
        )
        parsed, issues = _parse_param_sweep({"param_sweep": sweep})
        self.assertEqual(issues, [])
        self.assertEqual(parsed["best_config_index" if False else "rounds"], 2)
        self.assertEqual(parsed["best_speedup"], 1.20)
        self.assertEqual(parsed["best_params"], {"cfg": 0})


class BackfillParamTuningTest(unittest.TestCase):
    def test_backfill_valid(self):
        node = {}
        ctx = make_ctx(param_tuning_rounds=5)
        _backfill_param_tuning(node, "n1", 0, {"param_sweep": make_sweep()}, ctx)
        self.assertIn("param_tuning", node)
        self.assertEqual(node["param_tuning"]["best_speedup"], 1.35)
        self.assertEqual(ctx.summary_lines, [])

    def test_missing_alert_when_declared(self):
        node = {}
        ctx = make_ctx(param_tuning_rounds=5)
        _backfill_param_tuning(node, "n1", 0, {}, ctx)
        self.assertNotIn("param_tuning", node)
        self.assertEqual(len(ctx.summary_lines), 1)
        self.assertIn("param_sweep_missing", ctx.summary_lines[0])
        self.assertIn("param_tuning_rounds=5", ctx.summary_lines[0])

    def test_missing_silent_when_disabled(self):
        node = {}
        ctx = make_ctx(param_tuning_rounds=0)
        _backfill_param_tuning(node, "n1", 0, {}, ctx)
        self.assertNotIn("param_tuning", node)
        self.assertEqual(ctx.summary_lines, [])

    def test_inconsistent_no_backfill(self):
        node = {}
        ctx = make_ctx(param_tuning_rounds=5)
        _backfill_param_tuning(
            node, "n1", 0, {"param_sweep": make_sweep(best_speed=1.0)}, ctx
        )
        self.assertNotIn("param_tuning", node)
        self.assertTrue(
            any("param_sweep_inconsistent" in line for line in ctx.summary_lines)
        )


class ProcessPassedVariantTest(unittest.TestCase):
    """合成节点 + eval_result 走完整 _process_passed_variant 路径。"""

    def _run(self, param_sweep=None, param_tuning_rounds=5):
        node = {
            "id": "n1",
            "parent_id": "root",
            "mode": "strategy_guided",
            "status": "in_progress",
            "description": "test node",
            "strategy_combination": ["P1"],
        }
        nodes = {"n1": node}
        ctx = make_ctx(nodes=nodes, param_tuning_rounds=param_tuning_rounds)
        eval_result = {
            "comparison": {
                "compilation_success": True,
                "precision_passed": True,
                "speedup": 1.35,
                "measurement_quality": "good",
                "ref_base": "pytorch",
            },
            "evolved": {"pipeline_mode": "quick-batch"},
        }
        if param_sweep is not None:
            eval_result["param_sweep"] = param_sweep
        vei = _VariantEvalInput(
            node=node, node_id="n1", p_idx=0, eval_result=eval_result, speedup=1.35
        )
        _process_passed_variant(vei, ctx)
        return node, nodes, ctx

    def test_backfill_and_child_note_injection(self):
        node, nodes, ctx = self._run(param_sweep=make_sweep())
        self.assertEqual(node["status"], "passed")
        self.assertEqual(node["score"], 1.35)
        self.assertEqual(node["param_tuning"]["best_speedup"], 1.35)
        self.assertFalse(any("param_sweep" in line for line in ctx.summary_lines))
        children = [nodes[c] for c in node.get("children", [])]
        self.assertTrue(children, "strategy_guided 节点应生成子节点")
        noted = []
        for c in children:
            if (
                c.get("status") == "open"
                and c.get("score") is None
                and "父节点已完成参数调优" in c.get("description", "")
            ):
                noted.append(c)
        self.assertTrue(noted, "至少一个新子节点应被注入参数调优提示")

    def test_backward_compat_no_sweep_no_alert(self):
        node, nodes, ctx = self._run(param_sweep=None, param_tuning_rounds=0)
        self.assertEqual(node["status"], "passed")
        self.assertNotIn("param_tuning", node)
        self.assertFalse(any("param_sweep" in line for line in ctx.summary_lines))
        children = [nodes[c] for c in node.get("children", [])]
        for ch in children:
            self.assertNotIn("父节点已完成参数调优", ch.get("description", ""))

    def test_missing_sweep_alert_when_declared(self):
        node, nodes, ctx = self._run(param_sweep=None, param_tuning_rounds=5)
        self.assertEqual(node["status"], "passed")
        self.assertNotIn("param_tuning", node)
        self.assertTrue(
            any("param_sweep_missing" in line for line in ctx.summary_lines)
        )


class DeclaredParamRoundsTest(unittest.TestCase):
    def setUp(self):
        self.evo_dir = tempfile.mkdtemp(prefix="param_rounds_test_")
        self.round_dir = os.path.join(self.evo_dir, "round_1")
        os.makedirs(self.round_dir)

    def tearDown(self):
        shutil.rmtree(self.evo_dir, ignore_errors=True)

    def _write_state(self, run_config):
        with open(os.path.join(self.evo_dir, "state.json"), "w", encoding="utf-8") as f:
            json.dump({"run_config": run_config}, f)

    def test_reads_run_config(self):
        self._write_state({"param_tuning_rounds": 5})
        self.assertEqual(_declared_param_rounds(self.round_dir), 5)

    def test_missing_state_file(self):
        self.assertEqual(_declared_param_rounds(self.round_dir), 0)

    def test_missing_field(self):
        self._write_state({"op_name": "Foo"})
        self.assertEqual(_declared_param_rounds(self.round_dir), 0)

    def test_invalid_values(self):
        for bad in ("abc", -3, None, 2.5):
            self._write_state({"param_tuning_rounds": bad})
            self.assertEqual(
                _declared_param_rounds(self.round_dir),
                0,
                msg=f"param_tuning_rounds={bad!r} 应降级为 0",
            )


class RefineEndToEndTest(unittest.TestCase):
    """临时 evo_dir fixture + refine：state.json 声明轮数串联验证。"""

    def setUp(self):
        self.evo_dir = tempfile.mkdtemp(prefix="param_refine_test_")
        self.results_dir = os.path.join(self.evo_dir, "round_1")
        os.makedirs(os.path.join(self.results_dir, "parallel_0"))

    def tearDown(self):
        shutil.rmtree(self.evo_dir, ignore_errors=True)

    def _write_eval(self, param_sweep=None):
        er = {
            "comparison": {
                "compilation_success": True,
                "precision_passed": True,
                "speedup": 1.35,
                "measurement_quality": "good",
                "ref_base": "pytorch",
            },
            "evolved": {"pipeline_mode": "quick-batch"},
        }
        if param_sweep is not None:
            er["param_sweep"] = param_sweep
        with open(
            os.path.join(self.results_dir, "parallel_0", "evaluation_results.json"),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(er, f, ensure_ascii=False)

    def _run_refine(self):
        wm = {
            "decision_tree": {
                "nodes": {
                    "n1": {
                        "id": "n1",
                        "parent_id": "root",
                        "mode": "strategy_guided",
                        "status": "in_progress",
                        "description": "test node",
                        "strategy_combination": ["P1"],
                    }
                }
            },
            "best_score": 1.0,
            "session": {},
        }
        result = refine(wm, 1, self.results_dir, {"0": "n1"}, "vector")
        node = wm["decision_tree"]["nodes"]["n1"]
        return wm, node, result

    def _write_state(self, rounds):
        with open(os.path.join(self.evo_dir, "state.json"), "w", encoding="utf-8") as f:
            json.dump({"run_config": {"param_tuning_rounds": rounds}}, f)

    def test_valid_sweep_backfilled(self):
        self._write_state(5)
        self._write_eval(param_sweep=make_sweep())
        wm, node, result = self._run_refine()
        self.assertEqual(node["status"], "passed")
        self.assertEqual(node["param_tuning"]["best_speedup"], 1.35)
        self.assertNotIn("param_sweep_missing", result["round_summary"])

    def test_declared_missing_alert(self):
        self._write_state(5)
        self._write_eval(param_sweep=None)
        wm, node, result = self._run_refine()
        self.assertEqual(node["status"], "passed")
        self.assertNotIn("param_tuning", node)
        self.assertIn("param_sweep_missing", result["round_summary"])

    def test_disabled_no_alert(self):
        self._write_state(0)
        self._write_eval(param_sweep=None)
        wm, node, result = self._run_refine()
        self.assertEqual(node["status"], "passed")
        self.assertNotIn("param_tuning", node)
        self.assertNotIn("param_sweep", result["round_summary"])


if __name__ == "__main__":
    unittest.main()
