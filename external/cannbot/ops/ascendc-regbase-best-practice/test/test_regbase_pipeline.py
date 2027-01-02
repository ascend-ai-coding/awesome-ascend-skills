# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Verify that the separately installed Skill can run its RegBase tools."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class RegbasePipelineTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        source = Path(__file__).resolve().parents[1] / "references/paradigms/common/scripts"
        self.scripts = self.work / "scripts"
        shutil.copytree(source, self.scripts, ignore=shutil.ignore_patterns("__pycache__"))

    def run_tool(self, name, *args):
        return subprocess.run(
            [sys.executable, "-E", "-s", "-B", str(self.scripts / name), *map(str, args)],
            cwd=self.work, text=True, capture_output=True, check=True,
        ).stdout

    def test_demos_without_original_skill(self):
        for name in ("liveness.py", "allocate.py", "physical_p.py"):
            with self.subTest(script=name):
                output = self.run_tool(name, "--demo")
                self.assertNotIn("FAIL:", output)
                self.assertIn("PASS:", output)

    def test_baseline_allocation_and_verification(self):
        baseline = json.loads(self.run_tool(
            "liveness.py", self.scripts / "example-dag.json", "--pinned", "mu", "--json"
        ))
        self.assertEqual(baseline["mode"], "P_baseline")
        self.assertEqual(baseline["value"], 3)
        flow = self.work / "flow.json"
        self.run_tool("allocate.py", self.scripts / "example-alloc.json", "--out", flow)
        physical = json.loads(self.run_tool("physical_p.py", flow, "--json"))
        self.assertEqual(physical["P"], 3)
        self.assertEqual(physical["peak_step"], "S4")
        self.assertEqual(physical["warnings"], [])
        self.assertFalse(physical["lower_bound_check"]["triggered"])

    def test_lower_bound_warning_is_not_hidden_by_success_exit(self):
        flow = self.work / "flow.json"
        self.run_tool("allocate.py", self.scripts / "example-alloc.json", "--out", flow)
        spec = json.loads(flow.read_text())
        spec["inputs"] = ["x", "gamma", "extra_input"]
        flow.write_text(json.dumps(spec))
        physical = json.loads(self.run_tool("physical_p.py", flow, "--json"))
        self.assertTrue(physical["lower_bound_check"]["triggered"])
        self.assertEqual(physical["P"], 3)

    def test_non_peak_and_tied_variant_warnings_are_preserved(self):
        # A clean first variant must not hide dangling overwrites in another
        # variant, whether its peak is lower or tied. Exercise the public CLI.
        for clean_slots in (1, 3):
            for reverse in (False, True):
                with self.subTest(clean_slots=clean_slots, reverse=reverse):
                    steps = [
                        {"id": "clean", "reads": [],
                         "writes": [f"B{i}" for i in range(clean_slots)]},
                        {"id": "consume", "reads": [f"B{i}" for i in range(clean_slots)],
                         "writes": []},
                        {"id": "bad1", "reads": [], "writes": ["B0"]},
                        {"id": "overwrite1", "reads": [], "writes": ["B0"]},
                        {"id": "bad2", "reads": [], "writes": ["B0"]},
                        {"id": "overwrite2", "reads": [], "writes": ["B0"]},
                    ]
                    branches = [["clean", "consume"], ["bad1", "overwrite1"],
                                ["bad2", "overwrite2"]]
                    if reverse:
                        branches.reverse()
                    flow = self.work / "warning-flow.json"
                    flow.write_text(json.dumps({"steps": steps, "pinned": [],
                        "exclusive_branches": branches, "inputs": [], "outputs": []}))
                    result = json.loads(self.run_tool("physical_p.py", flow, "--json"))
                    self.assertEqual(result["P"], clean_slots)
                    self.assertEqual(len(result["warnings"]), 2)
                    for sid in ("overwrite1", "overwrite2"):
                        self.assertTrue(any(sid in warning for warning in result["warnings"]))
                    if clean_slots == 3:
                        self.assertEqual(result["peak_step"], "clean")
                        self.assertEqual([step["id"] for step in result["trace"]],
                                         ["clean", "consume"])

    def request(self):
        dag = json.loads((self.scripts / "example-dag.json").read_text())
        dag["pinned"] = ["mu"]
        alloc = json.loads((self.scripts / "example-alloc.json").read_text())
        return {"case": "post/fp32/default", "dag": dag, "alloc": alloc}

    def evidence(self, request):
        # Omit -B to check the entry suppresses caches itself.
        return subprocess.run(
            [sys.executable, "-E", "-s", str(self.scripts / "design_evidence.py")],
            input=json.dumps(request), cwd=self.work, text=True, capture_output=True,
        )

    def verify(self, text):
        document = self.work / "HostTiling.md"
        document.write_text(text)
        before = {
            str(p): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in self.work.rglob("*")
            if p.is_file()
        }
        result = subprocess.run(
            [sys.executable, "-E", "-s", str(self.scripts / "design_evidence.py"),
             "--verify", str(document)],
            cwd=self.work, text=True, capture_output=True,
        )
        after = {
            str(p): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in self.work.rglob("*")
            if p.is_file()
        }
        self.assertEqual(before, after, "verification must not write any files")
        return result

    def test_embedded_evidence_roundtrip_without_extra_files(self):
        before = set(self.work.rglob("*"))
        result = self.evidence(self.request())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(before, set(self.work.rglob("*")))
        saved = json.loads(result.stdout.split("\n", 1)[1].rsplit(chr(96) * 3, 1)[0])
        self.assertEqual(saved["result"]["baseline"]["P_baseline"], 3)
        self.assertEqual(saved["result"]["physical"]["P"], 3)
        verified = self.verify("# HostTiling\n\n## UB\n\n" + result.stdout)
        self.assertEqual(verified.returncode, 0, verified.stderr)
        self.assertEqual(json.loads(verified.stdout)["recomputed"], 1)

    def test_tampered_missing_duplicate_and_malformed_evidence_rejected(self):
        result = self.evidence(self.request())
        fence = chr(96) * 3
        saved = json.loads(result.stdout.split("\n", 1)[1].rsplit(fence, 1)[0])
        saved["result"]["physical"]["P"] += 1
        tampered = fence + "regbase-evidence\n" + json.dumps(saved) + "\n" + fence
        for text in (tampered, "# no evidence", result.stdout * 2,
                     result.stdout + "\n" + fence + "regbase-evidence\n{}",
                     fence + "regbase-evidence\n[]\n" + fence):
            with self.subTest(text=text[:40]):
                self.assertEqual(self.verify(text).returncode, 2)

    def test_embedded_lower_bound_requires_review(self):
        request = self.request()
        request["alloc"]["inputs"].append("extra_input")
        result = self.evidence(request)
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertEqual(self.verify(result.stdout).returncode, 3)

    def test_multiple_cases_recomputed(self):
        first = self.evidence(self.request())
        request = self.request()
        request["case"] = "pre/fp32/default"
        second = self.evidence(request)
        result = self.verify(first.stdout + "\n" + second.stdout)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["recomputed"], 2)

    def test_fusion_preserves_unfused_baseline_and_counts_internal_ub(self):
        # x*x + x: the unfused intermediate overlaps x and y; register fusion
        # removes it only from the physical flow, never from the baseline DAG.
        dag = {"steps": [
            {"id": "S1", "inputs": [], "outputs": ["x"]},
            {"id": "S2", "inputs": ["x"], "outputs": ["tmp"]},
            {"id": "S3", "inputs": ["x", "tmp"], "outputs": ["y"]},
            {"id": "S4", "inputs": ["y"], "outputs": []},
        ], "pinned": [], "exclusive_branches": []}
        for materialized in (False, True):
            with self.subTest(internal_ub=materialized):
                if materialized:
                    steps = [{"id": step["id"], "op": "VF internal UB action",
                              "reads": step["inputs"], "writes": step["outputs"]}
                             for step in dag["steps"]]
                else:
                    steps = [
                        {"id": "S1", "op": "CopyIn", "reads": [], "writes": ["x"]},
                        {"id": "VF", "op": "fused", "reads": ["x"], "writes": ["y"]},
                        {"id": "S4", "op": "CopyOut", "reads": ["y"], "writes": []},
                    ]
                request = {"case": "fusion/fp32", "dag": dag, "alloc": {
                    "inputs": ["x"], "outputs": ["y"], "steps": steps,
                    "pinned": [], "exclusive_branches": [],
                }}
                result = self.evidence(request)
                self.assertEqual(result.returncode, 0, result.stderr)
                saved = json.loads(result.stdout.split("\n", 1)[1].rsplit(chr(96) * 3, 1)[0])
                self.assertEqual(saved["result"]["baseline"]["P_baseline"], 3)
                self.assertEqual(saved["result"]["physical"]["P"], 3 if materialized else 2)
                slots = saved["result"]["allocation"]["tensor_to_slot"]
                self.assertEqual("tmp" in slots, materialized)
                self.assertEqual(self.verify(result.stdout).returncode, 0)

    def test_branch_allocation_can_exceed_peak(self):
        # Two exclusive branches force different slot histories; their common
        # successor needs a fifth slot although no variant holds more than four.
        rows = [([], ["a"]), (["a"], ["b"]), ([], ["c"]),
                (["a", "b"], ["d"]), ([], ["e"]), (["d", "a"], ["f"]),
                (["c"], ["g"]), (["c", "e"], ["h"]), ([], ["i"]), ([], ["j"])]
        steps = [{"id": str(i), "op": "compute", "reads": reads, "writes": writes}
                 for i, (reads, writes) in enumerate(rows)]
        branches = [["0", "1", "3", "5", "8"], ["2", "4", "6", "7"]]
        for sid, reads, branch in [("out0", ["f", "i"], 0),
                                   ("out1", ["g", "h"], 1), ("out", ["j"], None)]:
            steps.append({"id": sid, "op": "CopyOut", "reads": reads, "writes": []})
            if branch is not None:
                branches[branch].append(sid)
        request = {"case": "exclusive/fp32", "dag": {
            "steps": [{"id": step["id"], "inputs": step["reads"], "outputs": step["writes"]}
                      for step in steps], "pinned": [], "exclusive_branches": branches},
            "alloc": {"steps": steps, "inputs": ["a", "c", "e", "i", "j"],
                      "outputs": ["f", "g", "h", "i", "j"],
                      "pinned": [], "exclusive_branches": branches}}
        result = self.evidence(request)
        # Union I/O counts require manual lower-bound review for branch-local I/O.
        self.assertEqual(result.returncode, 3, result.stderr)
        saved = json.loads(result.stdout.split("\n", 1)[1].rsplit(chr(96) * 3, 1)[0])
        self.assertEqual(saved["result"]["allocation"]["slots"], 5)
        self.assertEqual(saved["result"]["physical"]["P"], 4)
        allocation = saved["result"]["allocation"]
        allocated = {f"B{i}" for i in range(allocation["slots"])}
        mapped = set(allocation["tensor_to_slot"].values())
        referenced = {
            slot
            for step in saved["result"]["flow"]["steps"]
            for slot in step["reads"] + step["writes"]
        }
        self.assertEqual(mapped, allocated)
        self.assertTrue(referenced <= allocated)
        peak_sized = {f"B{i}" for i in range(saved["result"]["physical"]["P"])}
        self.assertEqual(referenced - peak_sized, {"B4"})

        self.assertTrue(all(not v["warnings"] for v in saved["result"]["physical"]["variants"]))
        self.assertEqual(self.verify(result.stdout).returncode, 3)

    def test_baseline_cli_labels_match_counting_scope(self):
        dag = self.scripts / "example-dag.json"
        report = self.run_tool("liveness.py", dag)
        self.assertIn("给定调度下的未融合逻辑存活峰值", report)
        self.assertIn("与融合后 P 无普遍大小关系", report)
        self.assertNotIn("P 的理论下界", report)
        plain = json.loads(self.run_tool("liveness.py", dag, "--json"))
        pinned = json.loads(self.run_tool("liveness.py", dag, "--pinned", "mu", "--json"))
        self.assertEqual(plain["mode"], "L")
        self.assertEqual(pinned["mode"], "P_baseline")
        self.assertGreaterEqual(pinned["value"], plain["value"])

    def test_shipped_examples_materialize_and_copy_out_outputs(self):
        request = self.request()
        result = self.evidence(request)
        self.assertEqual(result.returncode, 0, result.stderr)
        fence = chr(96) * 3
        saved = json.loads(result.stdout.split("\n", 1)[1].rsplit(fence, 1)[0])
        expected = json.loads((self.scripts / "example-flow.json").read_text())
        generated = saved["result"]["flow"]
        fields = ("id", "reads", "writes")

        def normalize(flow):
            return [{key: step[key] for key in fields} for step in flow["steps"]]

        self.assertEqual(normalize(generated), normalize(expected))
        self.assertEqual(expected["pinned"], generated["pinned"])
        self.assertEqual(generated["steps"][-1]["op"], "CopyOut y")
        self.assertEqual(saved["result"]["baseline"]["trace"][-1]["after"], [])
        physical = saved["result"]["physical"]["variants"][0]
        self.assertEqual(physical["warnings"], [])
        output_slot = saved["result"]["allocation"]["tensor_to_slot"]["y"]
        self.assertNotIn(output_slot, physical["trace"][-1]["after"])

    def invalid_dags(self):
        dag = self.request()["dag"]
        dag["pinned"] = ["typo"]
        yield "missing producer", dag, "pinned"
        dag = self.request()["dag"]
        dag["steps"].append({"id": "rewrite", "inputs": [], "outputs": ["x"]})
        yield "cross-step reassignment", dag, "SSA"
        dag = self.request()["dag"]
        dag["steps"][0]["outputs"].append(dag["steps"][0]["outputs"][0])
        yield "duplicate output in one step", dag, "SSA"
        dag = self.request()["dag"]
        dag["steps"] = [{"id": sid, "inputs": [], "outputs": ["x"]}
                        for sid in ("left", "right")]
        dag["pinned"] = []
        dag["exclusive_branches"] = [["left"], ["right"]]
        yield "reassignment across exclusive branches", dag, "SSA"

    def test_invalid_dags_rejected_by_cli_and_evidence(self):
        for label, dag, diagnostic in self.invalid_dags():
            with self.subTest(case=label):
                path = self.work / "invalid-dag.json"
                path.write_text(json.dumps(dag))
                result = subprocess.run(
                    [sys.executable, "-B", str(self.scripts / "liveness.py"),
                     str(path), "--json"], text=True, capture_output=True,
                )
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn(diagnostic, result.stderr)
                request = self.request()
                request["dag"] = dag
                result = self.evidence(request)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn(diagnostic, result.stderr)
                self.assertEqual(result.stdout, "")
                # Verification must validate inputs before comparing saved results.
                saved = {"schema": "regbase-design-evidence-v1", "input": request,
                         "result": {"status": "passed"}}
                result = self.verify("```regbase-evidence\n" + json.dumps(saved) + "\n```")
                self.assertEqual(result.returncode, 2)
                self.assertIn(diagnostic, result.stderr)

    def test_invalid_branch_membership_rejected_at_all_entrypoints(self):
        for branches, diagnostic in [([["S1"], ["S1"]], "overlap"),
                                     ([["S1", "S1"]], "overlap"),
                                     ([["typo"]], "不存在")]:
            for name, fields in [("liveness.py", ("inputs", "outputs")),
                                 ("allocate.py", ("reads", "writes")),
                                 ("physical_p.py", ("reads", "writes"))]:
                with self.subTest(script=name, branches=branches):
                    spec = {"steps": [{"id": "S1", fields[0]: [], fields[1]: ["x"]}],
                            "pinned": [], "exclusive_branches": branches}
                    path = self.work / "invalid-branches.json"
                    path.write_text(json.dumps(spec))
                    result = subprocess.run(
                        [sys.executable, "-B", str(self.scripts / name), str(path)],
                        text=True, capture_output=True,
                    )
                    self.assertEqual(result.returncode, 2, result.stdout)
                    self.assertIn(diagnostic, result.stderr)
            for key in ("dag", "alloc"):
                request = self.request()
                request[key]["exclusive_branches"] = branches
                self.assertEqual(self.evidence(request).returncode, 2)

    def test_physical_pinned_requires_a_real_write(self):
        steps = [{"id": "S1", "reads": [], "writes": ["B0"]}]
        for branches in ([], [["S1"], []]):
            path = self.work / "phantom-pinned.json"
            path.write_text(json.dumps({"steps": steps, "pinned": ["B9"],
                                        "exclusive_branches": branches}))
            result = subprocess.run(
                [sys.executable, "-B", str(self.scripts / "physical_p.py"), str(path), "--json"],
                text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 2, result.stdout)
            self.assertIn("pinned tensor 'B9'", result.stderr)
            self.assertEqual(result.stdout, "")
        # The public simulation API must reject the same invalid declaration.
        result = subprocess.run(
            [sys.executable, "-B", "-c",
             "import sys; sys.path.insert(0, sys.argv[1]); import physical_p; "
             "physical_p.simulate([{'id':'S1','reads':[],'writes':['B0']}], ['B9'])",
             str(self.scripts)], text=True, capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ValueError: pinned tensor 'B9'", result.stderr)

    def test_physical_buffers_can_be_rewritten_and_pinned_deduplicated(self):
        path = self.work / "reused-pinned.json"
        path.write_text(json.dumps({"steps": [
            {"id": "write", "reads": [], "writes": ["B0"]},
            {"id": "consume", "reads": ["B0"], "writes": []},
            {"id": "rewrite", "reads": [], "writes": ["B0"]},
            {"id": "out", "reads": ["B0"], "writes": []},
        ], "pinned": ["B0", "B0"]}))
        result = json.loads(self.run_tool("physical_p.py", path, "--json"))
        self.assertEqual(result["P"], 1)
        self.assertEqual(result["warnings"], [])

    def test_branch_local_pinned_producer_remains_valid(self):
        # A globally reserved slot need not be written in every exclusive path.
        steps = [{"id": "left", "reads": [], "writes": ["x"]},
                 {"id": "right", "reads": [], "writes": ["y"]}]
        branches = [["left"], ["right"]]
        request = {"case": "branch-local-pinned", "dag": {
            "steps": [{"id": s["id"], "inputs": s["reads"], "outputs": s["writes"]}
                      for s in steps], "pinned": ["x"], "exclusive_branches": branches},
            "alloc": {"steps": steps, "inputs": [], "outputs": [],
                      "pinned": ["x"], "exclusive_branches": branches}}
        result = self.evidence(request)
        self.assertEqual(result.returncode, 0, result.stderr)
        saved = json.loads(result.stdout.split("\n", 1)[1].rsplit("```", 1)[0])
        self.assertEqual([v["P"] for v in saved["result"]["physical"]["variants"]], [1, 2])
        path = self.work / "branch-pinned.json"
        path.write_text(json.dumps(saved["result"]["flow"]))
        physical = json.loads(self.run_tool("physical_p.py", path, "--json"))
        self.assertEqual(physical["P"], 2)
        self.assertEqual(physical["warnings"], [])
        self.assertEqual(self.verify(result.stdout).returncode, 0)

    def test_missing_explicit_constraints_rejected(self):
        request = self.request()
        del request["alloc"]["exclusive_branches"]
        self.assertEqual(self.evidence(request).returncode, 2)


if __name__ == "__main__":
    unittest.main()
