# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Regression tests for SHMEM rule loading and selection."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SKILL = Path(__file__).resolve().parents[1]
BENCH = SKILL / "evals/reviewer_bench/scripts"
REFERENCES = SKILL / "references"
RULES = {"SHMEM-1", "SHMEM-2", "SHMEM-3", "SHMEM-4"}
with patch.object(sys, "path", [str(BENCH), *sys.path]):
    import deterministic_routing as routing


def clauses(plan):
    return {c["id"] for wave in plan["waves"] for c in wave["clauses"]}


class RoutingTest(unittest.TestCase):
    def setUp(self):
        self.refs = routing.load_references(REFERENCES)

    def selected(self, name, code):
        plan = routing.route_single_pr([name], {name: code}, self.refs)
        return clauses(plan) & RULES

    def read_rule(self, *args):
        reader = SKILL / "scripts/workflow.read_rule_sections.py"
        rule = REFERENCES / "shmem_code-review.md"
        cmd = [sys.executable, "-X", "utf8", reader, rule, *args]
        return subprocess.check_output(cmd, encoding="utf8")

    def test_rule_reader_exposes_scope_and_exclusions(self):
        header = routing.parse_applicability(self.read_rule())
        self.assertTrue(header["关联适用"])
        self.assertTrue(header["排除场景"])

    def test_indexed_clauses_can_be_read_individually(self):
        rule = next(r for r in self.refs if r["file"] == "shmem_code-review.md")
        self.assertEqual({c["clause_id"] for c in rule["clauses"]}, RULES)
        for key in sorted(RULES):
            text = self.read_rule("--clause", key)
            self.assertIn(f"## {key}:", text)
            self.assertIn("### 专属检视方法", text)

    def test_module_keywords(self):
        for name, code in [
            ("transport.cpp", "aclshmemi_host_quiet_udma_queues();"),
            ("backend.h", "#ifdef ACLSHMEMI_HNS_1825_PI_ON_CHIP"),
            ("device.h", '#include "shmemi_device_common.h"'),
            ("host.h", '#include "host_device/shmemi_host_device_constant.h"'),
            (
                "rma.py",
                "_pyshmem.aclshmemx_putmem_signal(dst, src, n, sig, val, op, pe)",
            ),
            ("init.cpp", "TEST(TestInitAPI, TestShmemInit) {}"),
        ]:
            with self.subTest(name=name):
                self.assertEqual(self.selected(name, code), RULES)

    def test_public_api_call_alone_does_not_select_library_rules(self):
        code = '#include "shmem.h"\naclshmemx_udma_quiet(1);'
        self.assertFalse(self.selected("consumer.cpp", code))

    def test_batch_selection_is_independent_of_repository_name(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "rma.py").write_text("_pyshmem.pe_count()", encoding="utf8")
        (root / "check.py").write_text("assert actual == expected", encoding="utf8")
        entries = [
            dict(
                repo=repo,
                pr_number=i,
                repo_dir=".",
                code_files=[file],
                diff_file="pr.diff",
            )
            for repo in ("shmem", "library")
            for i, file in enumerate(("rma.py", "check.py"), 1)
        ]
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({"entries": entries}), encoding="utf8")
        plans = routing.run_manifest(manifest, REFERENCES, root)
        self.assertEqual(len(plans), len(entries))
        for plan in plans:
            expected = RULES if plan["code_files"] == ["rma.py"] else set()
            self.assertEqual(clauses(plan) & RULES, expected)
            prompt = routing.build_routing_prompt_snippet(plan)
            self.assertEqual({key for key in RULES if key in prompt}, expected)


if __name__ == "__main__":
    unittest.main()
