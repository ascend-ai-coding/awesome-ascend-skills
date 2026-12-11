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
"""Regression tests for the evolution knowledge retrieval surface.

These cover the four breaks fixed on feat/lingxi-sim-profiler:
  * playbooks must be retrievable (they used to be absent from _all_cards);
  * --status/--kind must not drop the 175 legacy P/D/A/R cards;
  * a plain (non-expand) query must not crash on an unbound `labels`;
  * transcript reads (card, playbook, failure pattern, discovered) must map
    to stable card IDs and be emitted by `knowledge_eval.py finalize`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
QUERY = SCRIPTS / "query.py"
EVAL = ROOT.parent / "ascendc-evolution-strategies" / "scripts" / "knowledge_eval.py"
INDEX = ROOT.parent / "ascendc-evolution-strategies" / "references" / "INDEX.json"

sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(EVAL.parent))
import knowledge_eval
import knowledge_local


def run_query(*args: str) -> dict:
    completed = subprocess.run(
        [sys.executable, str(QUERY), *args, "--no-event-log"],
        check=False,
        text=True,
        capture_output=True,
        timeout=60,
    )
    if completed.returncode != 0:
        raise AssertionError(completed.stderr or completed.stdout)
    return json.loads(completed.stdout)


class QuerySurfaceTest(unittest.TestCase):
    def test_playbooks_are_retrievable(self) -> None:
        result = run_query(
            "--query",
            "P143 playbook attention launch merge",
            "--recall-expand",
            "--limit",
            "10",
        )
        kinds = {item["kind"] for item in result["results"]}
        self.assertIn("playbook", kinds)

    def test_status_active_includes_proven_solutions(self) -> None:
        result = run_query("--status", "active", "--limit", "1000")
        proven = []
        for item in result["results"]:
            if item["kind"] == "proven_solution":
                proven.append(item)
        self.assertGreater(len(proven), 100)

    def test_preconditions_are_retrievable(self) -> None:
        result = run_query("--kind", "precondition", "--limit", "3")
        self.assertGreaterEqual(len(result["results"]), 3)
        self.assertTrue(
            all(item["kind"] == "precondition" for item in result["results"])
        )

    def test_plain_query_does_not_crash(self) -> None:
        result = run_query("--status", "active", "--limit", "1")
        self.assertIn("results", result)

    def test_platform_filter(self) -> None:
        result = run_query("--platform", "a2", "--limit", "20")
        self.assertTrue(result["results"])
        self.assertTrue(all("a2" in item["platforms"] for item in result["results"]))

    def test_index_paths_resolve(self) -> None:
        knowledge_root = os.environ.get("CANNBOT_KNOWLEDGE_ROOT")
        if not knowledge_root:
            self.skipTest("CANNBOT_KNOWLEDGE_ROOT not set")
        root = Path(knowledge_root)
        skills_refs = ROOT.parent / "ascendc-evolution-strategies" / "references"
        index = json.loads(INDEX.read_text(encoding="utf-8"))
        missing = []
        for bucket in (
            "cards",
            "discovered",
            "failure_patterns",
            "playbooks",
            "preconditions",
        ):
            # preconditions are YAML files in the skills repo, not the
            # knowledge bundle; everything else is knowledge-root relative.
            base = skills_refs if bucket == "preconditions" else root
            for entry in index.get(bucket) or []:
                doc_path = entry.get("doc_path") or ""
                if doc_path and not (base / doc_path).is_file():
                    missing.append((bucket, entry.get("id"), doc_path))
        self.assertEqual(missing, [])


class CardKeyTest(unittest.TestCase):
    def test_recognises_all_knowledge_paths(self) -> None:
        cases = {
            "knowledge/contrib/ascendc/optimizations/evolution_strategies/cards/p143_x.md": "P143",
            "knowledge/contrib/ascendc/runbooks/performance/p143_x.md": "P143",
            "knowledge/contrib/ascendc/optimizations/evolution_strategies/cards/a1_x.md": "A1",
            "knowledge/contrib/ascendc/optimizations/evolution_strategies/discovered/disc_x173.md": "X173",
            "knowledge/contrib/ascendc/optimizations/evolution_strategies/failure_patterns/f1_x.md": "F1",
        }
        for path, expected in cases.items():
            self.assertEqual(knowledge_eval.card_key(path), expected, path)


class FinalizeTest(unittest.TestCase):
    def test_finalize_emits_card_use_and_outcome_idempotently(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "events.jsonl"
            transcript = Path(tmp) / "run.jsonl"
            rows = [
                {
                    "timestamp": "2026-11-16T10:00:00Z",
                    "message": {
                        "content": [
                            {
                                "type": "tool_use",
                                "name": "Read",
                                "input": {
                                    "file_path": "x/cards/p143_attention_host_launch_merge.md"
                                },
                            }
                        ]
                    },
                },
                {
                    "timestamp": "2026-11-16T10:01:00Z",
                    "message": {
                        "content": [
                            {
                                "type": "tool_use",
                                "name": "Read",
                                "input": {
                                    "file_path": "x/runbooks/performance/p143_attention_host_launch_merge.md"
                                },
                            }
                        ]
                    },
                },
            ]
            transcript.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
            )
            command = [
                sys.executable,
                str(EVAL),
                "finalize",
                "--event-log",
                str(log),
                "--transcript",
                str(transcript),
                "--speedup",
                "2.0272",
                "--precision-passed",
                "--out",
                str(Path(tmp) / "report.md"),
            ]
            first = subprocess.run(command, check=False, text=True, capture_output=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            events = [json.loads(line) for line in log.read_text().splitlines() if line]
            self.assertEqual(sum(e["event"] == "card_use" for e in events), 2)
            self.assertEqual(sum(e["event"] == "outcome" for e in events), 1)
            second = subprocess.run(
                command, check=False, text=True, capture_output=True
            )
            self.assertEqual(second.returncode, 0, second.stderr)
            events = [json.loads(line) for line in log.read_text().splitlines() if line]
            self.assertEqual(sum(e["event"] == "card_use" for e in events), 2)


class StageFailuresTest(unittest.TestCase):
    def test_stage_failures_is_draft_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "proj"
            evo = Path(tmp) / "evo"
            node = evo / "round_1" / "parallel_0"
            node.mkdir(parents=True)
            (node / "evaluation_results.json").write_text(
                json.dumps(
                    {
                        "speedup": 0.91,
                        "precision_passed": False,
                        "compilation_success": True,
                        "implementation_note": "Strategy: P143 + P66; precision failed",
                        "strategy_combination": ["P143", "P66"],
                    }
                ),
                encoding="utf-8",
            )
            (node / "implementation_note.txt").write_text(
                "历史已记录 X9 3-plane 重读是硬墙、att2→final 融合两次实测均亏。\n",
                encoding="utf-8",
            )
            staged = knowledge_local.stage_failures(project, evo, op="test_op")
            self.assertEqual(len(staged), 2)
            files = sorted(
                (project / ".cannbot" / "knowledge-local" / "staging").glob("*.md")
            )
            self.assertEqual(len(files), 2)
            for path in files:
                text = path.read_text(encoding="utf-8")
                self.assertIn("type: FailurePattern", text)
                self.assertIn("status: draft", text)
            self.assertEqual(
                knowledge_local.stage_failures(project, evo, op="test_op"), []
            )


if __name__ == "__main__":
    unittest.main()
