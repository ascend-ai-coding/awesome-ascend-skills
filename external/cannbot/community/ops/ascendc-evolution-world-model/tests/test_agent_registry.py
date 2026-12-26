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
"""test_agent_registry.py — agent_registry.py 单元测试。

覆盖：register 幂等红线 / mark-terminal 双入口 / list / check-orphans /
损坏注册表降级 / mark-terminal-by-dir 路径反解。
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTRY_PY = os.path.join(SCRIPTS_DIR, "scripts", "agent_registry.py")


def run_registry(*args):
    return subprocess.run(
        [sys.executable, REGISTRY_PY, *args], capture_output=True, text=True, timeout=60
    )


class AgentRegistryTest(unittest.TestCase):
    def setUp(self):
        self.evo_dir = tempfile.mkdtemp(prefix="agent_reg_test_")
        round_dir = os.path.join(self.evo_dir, "round_1")
        os.makedirs(os.path.join(round_dir, "parallel_0"))
        os.makedirs(os.path.join(round_dir, "parallel_1"))

    def tearDown(self):
        import shutil

        shutil.rmtree(self.evo_dir, ignore_errors=True)

    def _register(self, idx, agent_id, role="worker"):
        args = [
            "register",
            "--evo-dir",
            self.evo_dir,
            "--round",
            "1",
            "--parallel-idx",
            str(idx),
            "--agent-id",
            agent_id,
            "--role",
            role,
        ]
        return run_registry(*args)

    def _mark(self, idx, role="worker", exit_status=None):
        args = [
            "mark-terminal",
            "--evo-dir",
            self.evo_dir,
            "--round",
            "1",
            "--parallel-idx",
            str(idx),
            "--role",
            role,
        ]
        if exit_status:
            args += ["--exit-status", exit_status]
        return run_registry(*args)

    def test_register_and_check_orphans(self):
        r = self._register(0, "agent-aaa")
        self.assertEqual(r.returncode, 0, r.stderr)
        r = self._register(1, "agent-bbb")
        self.assertEqual(r.returncode, 0, r.stderr)

        r = run_registry("check-orphans", "--evo-dir", self.evo_dir)
        self.assertEqual(r.returncode, 0)
        orphans = json.loads(r.stdout)
        self.assertIn("round_1", orphans)
        self.assertEqual(set(orphans["round_1"]), {"parallel_0", "parallel_1"})
        self.assertIsNone(orphans["round_1"]["parallel_0"]["worker"]["terminal"])

    def test_register_live_slot_redline(self):
        """同槽位旧句柄非终态 → 拒绝重 spawn（exit 3，同目录双写红线）。"""
        self._register(0, "agent-aaa")
        r = self._register(0, "agent-ccc")
        self.assertEqual(r.returncode, 3)
        self.assertIn("live agent", r.stderr)

        # 置终态后允许覆盖（正常重 spawn 路径）
        r = self._mark(0)
        self.assertEqual(r.returncode, 0, r.stderr)
        r = self._register(0, "agent-ccc")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_reviewer_register_requires_worker_terminal(self):
        self._register(0, "agent-aaa", role="worker")
        r = self._register(0, "agent-rev", role="reviewer")
        self.assertEqual(r.returncode, 3)
        self.assertIn("role=worker", r.stderr)

        self.assertEqual(self._mark(0, role="worker").returncode, 0)
        r = self._register(0, "agent-rev", role="reviewer")
        self.assertEqual(r.returncode, 0, r.stderr)
        registry = json.load(
            open(os.path.join(self.evo_dir, "round_1", "agent_registry.json"))
        )
        self.assertTrue(registry["parallel_0"]["worker"]["terminal"])
        self.assertIsNone(registry["parallel_0"]["reviewer"]["terminal"])

    def test_mark_terminal_clears_orphans(self):
        self._register(0, "agent-aaa")
        self._register(1, "agent-bbb")
        r = self._mark(0, exit_status="completed")
        self.assertEqual(r.returncode, 0, r.stderr)

        r = run_registry("check-orphans", "--evo-dir", self.evo_dir)
        orphans = json.loads(r.stdout)
        self.assertIn("parallel_1", orphans["round_1"])
        self.assertNotIn("parallel_0", orphans["round_1"])

        # exit_status 记录进台账
        registry = json.load(
            open(os.path.join(self.evo_dir, "round_1", "agent_registry.json"))
        )
        worker = registry["parallel_0"]["worker"]
        self.assertEqual(worker["exit_status"], "completed")
        self.assertTrue(worker["terminal"])
        self.assertIsNotNone(worker["stopped_at"])

    def test_mark_terminal_by_dir_resolves_path(self):
        """SubagentStop hook 入口：parallel 目录路径反解 evo_dir/round/idx。"""
        self._register(0, "agent-aaa", role="reviewer")
        pdir = os.path.join(self.evo_dir, "round_1", "parallel_0")
        r = run_registry(
            "mark-terminal-by-dir",
            "--parallel-dir",
            pdir,
            "--role",
            "reviewer",
            "--exit-status",
            "timeout",
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        registry = json.load(
            open(os.path.join(self.evo_dir, "round_1", "agent_registry.json"))
        )
        self.assertTrue(registry["parallel_0"]["reviewer"]["terminal"])
        self.assertEqual(registry["parallel_0"]["reviewer"]["exit_status"], "timeout")

    def test_mark_terminal_by_dir_skips_unregistered(self):
        """未注册槽位静默跳过（marker/state_ops 更新照常，不阻断 hook）。"""
        pdir = os.path.join(self.evo_dir, "round_1", "parallel_1")
        r = run_registry("mark-terminal-by-dir", "--parallel-dir", pdir)
        self.assertEqual(r.returncode, 0, r.stderr)
        # parallel_1 从未注册 → 注册表不存在该条目，也不报错
        self.assertFalse(os.path.exists(os.path.join(pdir, "agent_registry.json")))

    def test_corrupt_registry_degrades_to_empty(self):
        """损坏注册表降级为空（不阻断，R18 靠磁盘证据兜底）。"""
        reg_path = os.path.join(self.evo_dir, "round_1", "agent_registry.json")
        with open(reg_path, "w") as f:
            f.write("{not json!!")
        r = run_registry("check-orphans", "--evo-dir", self.evo_dir)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(json.loads(r.stdout), {})
        # register 在损坏表上正常工作（读降级为空 → 直接写新表）
        r = self._register(0, "agent-aaa")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_list_lines_and_json(self):
        self._register(0, "agent-aaa")
        run_registry(
            "mark-terminal",
            "--evo-dir",
            self.evo_dir,
            "--round",
            "1",
            "--parallel-idx",
            "0",
        )
        r = run_registry("list", "--evo-dir", self.evo_dir, "--format", "lines")
        self.assertIn(
            "round_1/parallel_0 role=worker agent_id=agent-aaa terminal", r.stdout
        )
        r = run_registry("list", "--evo-dir", self.evo_dir)
        data = json.loads(r.stdout)
        self.assertIn("round_1", data)

    def test_bad_paths_rejected(self):
        bad = os.path.join(self.evo_dir, "not_round", "parallel_0")
        os.makedirs(bad, exist_ok=True)
        r = run_registry("mark-terminal-by-dir", "--parallel-dir", bad)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("round_N/parallel_P", r.stderr)


if __name__ == "__main__":
    unittest.main()
