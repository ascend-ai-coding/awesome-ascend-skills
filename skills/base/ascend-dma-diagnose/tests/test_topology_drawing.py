"""Graphviz source/provenance contracts using independently invented devices."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dmalib import topology_drawing as drawing
from dmalib.layout import node_id


def fixture():
    def device(bdf, parent=None, kind="bridge", role="bridge", root="f000:20", socket=3):
        return dict(bdf=bdf, parent_bdf=parent, kind=kind, role=role, root_bus=root,
                    cpu_socket=socket, numa_node=socket + 20, name="Invented " + kind,
                    dsn="same-fictional-dsn-not-physical-proof",
                    link=dict(current_speed_gt_s=16, current_width=8, max_speed_gt_s=32, max_width=16),
                    evidence_refs=["fictional-parent-read"])
    rows = [device("f000:20:01.0", role="root_port"),
            device("f000:58:00.0", "f000:20:01.0", role="switch_upstream"),
            device("f000:59:02.0", "f000:58:00.0", role="switch_downstream"),
            device("f000:59:05.0", "f000:58:00.0", role="switch_downstream"),
            device("f000:ad:00.0", "f000:59:02.0", "npu", "endpoint"),
            device("f000:13:00.0", "f000:59:05.0", "npu", "endpoint"),
            device("f000:59:07.0", "f000:58:00.0", role="switch_downstream"),
            device("f000:71:00.0", "f000:59:07.0", "nic", "endpoint"),
            device("f000:20:03.0", role="root_port"),
            device("f000:66:00.0", "f000:20:03.0", "nvme", "endpoint"),
            device("f000:c0:02.0", role="root_port", root="f000:c0", socket=9),
            device("f000:dc:00.0", "f000:c0:02.0", "npu", "endpoint", "f000:c0", 9),
            device("f000:20:1e.0", kind="host", role="host"),
            device("f000:c0:1d.0", kind="other", role="other", root="f000:c0", socket=9)]
    npus = [r["bdf"] for r in rows if r["kind"] == "npu"]
    return dict(host="wholly-fictional-machine", cpu=dict(model_name="Invented CPU", sockets=2),
                provenance=dict(data_origin="synthetic"),
                numa_nodes=[dict(id=23, socket=3, cpus=[1]), dict(id=29, socket=9, cpus=[5])],
                roots=[dict(root_bus="f000:20", cpu_socket=3), dict(root_bus="f000:c0", cpu_socket=9)],
                devices={r["bdf"]: r for r in rows},
                npu_devices=[dict(logical_id=i, physical_id=i + 11, bdf=bdf, mapping_verified=True)
                             for i, bdf in zip((0, 4, 9), npus)], io_mapping=[], interconnects=[])


class GraphvizDrawingTests(unittest.TestCase):
    def test_cpu_first_and_recorded_parents_survive_projection(self):
        topology = fixture()
        source, graph = drawing.build_dot(topology)
        devices = topology["devices"]
        expected = {(d["parent_bdf"], b) for b, d in devices.items()
                    if b in graph["included_pci_bdfs"] and d["parent_bdf"] in graph["included_pci_bdfs"]}
        self.assertEqual(set(map(tuple, graph["exact_parent_edges"])), expected)
        self.assertIn("rankdir=\"TB\"", source)
        for row in graph["nodes"].values():
            if row["kind"] == "cpu":
                self.assertEqual(row["layer"], 0)
            elif row.get("bdf"):
                self.assertGreater(row["layer"], 0)
        self.assertEqual(len(graph["npu_bdfs"]), 3)
        self.assertEqual(len(graph["nic_bdfs"]), 1)
        self.assertEqual(len(graph["nvme_bdfs"]), 1)
        self.assertIn("NPU 逻辑编号 4", source)
        self.assertIn("NPU 逻辑编号 9", source)
        self.assertIn("当前 Gen4 ×8", source)
        self.assertIn("最大 Gen5 ×16", source)
        self.assertIn("合成示例（非实测）", source)

    def test_grouped_other_membership_is_explicit_and_exhaustive(self):
        topology = fixture()
        _, graph = drawing.build_dot(topology)
        represented = set(graph["included_pci_bdfs"])
        groups = {b for row in graph["inventory_groups"] for b in row["members"]}
        self.assertFalse(represented & groups)
        self.assertEqual(represented | groups, set(topology["devices"]))
        self.assertEqual(groups, set(graph["omitted_bdfs"]))
        self.assertIn("f000:71:00.0", groups)
        self.assertIn("f000:66:00.0", groups)
        self.assertEqual(graph["inventory_paths"]["f000:71:00.0"]["ancestry_bdfs"],
                         ["f000:20:01.0", "f000:58:00.0", "f000:59:07.0", "f000:71:00.0"])
        sidebar_ids = {row["id"] for row in graph["inventory_groups"]}
        self.assertFalse(any(e["target"] in sidebar_ids or e["source"] in sidebar_ids for e in graph["contexts"]))
        self.assertTrue(all("非设备节点" in graph["nodes"][key]["label"] for key in sidebar_ids))

    def test_detailed_mode_retains_individual_nic_nvme_functions(self):
        topology = fixture()
        _, graph = drawing.build_dot(topology, detailed=True)
        self.assertTrue(graph["detailed"])
        self.assertIn("f000:71:00.0", graph["included_pci_bdfs"])
        self.assertIn("f000:66:00.0", graph["included_pci_bdfs"])
        self.assertIn(("f000:59:07.0", "f000:71:00.0"), graph["exact_parent_edges"])
        default = drawing.model(topology)
        for bdf in default["npu_bdfs"]:
            self.assertEqual(default["nodes"][node_id(bdf)]["source_device"], topology["devices"][bdf])

    def test_long_labels_wrap_but_tooltips_keep_complete_names(self):
        topology = fixture()
        name = "Entirely fictional long device descriptor " * 7 + "虚构设备名称" * 15
        topology["devices"]["f000:ad:00.0"]["name"] = name
        _, graph = drawing.build_dot(topology)
        row = graph["nodes"][node_id("f000:ad:00.0")]
        self.assertEqual(row["source_device"]["name"], name)
        self.assertNotIn(name, row["label"])
        self.assertIn("…", row["label"])
        for line in drawing._label_lines(name).splitlines():
            self.assertLessEqual(len(line), 32)

    def test_npu_ancestors_not_compressed_when_other_functions_grow(self):
        topology = fixture(); original = drawing.model(topology)
        template = topology["devices"]["f000:71:00.0"]
        for bus in range(0x80, 0x86):
            down = f"f000:59:{bus - 0x70:02x}.0"
            topology["devices"][down] = dict(template, bdf=down, parent_bdf="f000:58:00.0", kind="bridge", role="switch_downstream")
            for function in range(8):
                bdf = f"f000:{bus:02x}:00.{function}"
                topology["devices"][bdf] = dict(template, bdf=bdf, parent_bdf=down)
        graph = drawing.model(topology)
        self.assertEqual(graph["included_pci_bdfs"], original["included_pci_bdfs"])
        self.assertEqual(graph["exact_parent_edges"], original["exact_parent_edges"])
        self.assertEqual(len(graph["nic_bdfs"]), 49)
        for bdf in graph["nic_bdfs"]:
            self.assertEqual(graph["inventory_paths"][bdf]["ancestry_bdfs"][-1], bdf)
        self.assertGreater(drawing.model(topology, detailed=True)["included_pci_nodes"], graph["included_pci_nodes"])

    def test_io_candidates_are_not_promoted_to_a_known_iom(self):
        topology = fixture()
        topology["io_mapping"] = [dict(bdf="f000:ad:00.0", socket=3, unit_kind="IOM", unit_id=7,
                                       confidence="unknown", unit_candidates=[7, 12], evidence_refs=["invented-read"])]
        source, graph = drawing.build_dot(topology)
        self.assertFalse([n for n in graph["nodes"].values() if n["kind"] == "io"])
        self.assertIn("IOM 未知", source)

    def test_one_endpoint_mapping_does_not_assign_the_entire_root_bus(self):
        topology = fixture()
        topology["io_mapping"] = [dict(bdf="f000:ad:00.0", socket=3, unit_kind="IOM", unit_id=7,
                                       confidence="calibrated", evidence_refs=["invented-counter-contrast"])]
        _, graph = drawing.build_dot(topology)
        units = [n for n in graph["nodes"].values() if n["kind"] == "io"]
        self.assertEqual(len(units), 1)
        outgoing = [e for e in graph["contexts"] if e["source"] == units[0]["id"]]
        self.assertEqual([e["target"] for e in outgoing], [node_id("f000:ad:00.0")])
        self.assertEqual(outgoing[0]["label"], "仅表 I/O 逻辑归属")

    def test_peer_links_need_endpoint_evidence_and_direction_is_not_assumed(self):
        topology = fixture()
        base = dict(source_bdf="f000:ad:00.0", target_bdf="f000:13:00.0", kind="FictionalFabric",
                    status="observed", bandwidth_label="rate not measured")
        topology["interconnects"] = [base]
        source, graph = drawing.build_dot(topology)
        self.assertEqual(graph["peers"], [])
        self.assertEqual(len(graph["peer_unknown"]), 1)
        topology["interconnects"][0]["evidence_refs"] = ["fictional-fabric-query"]
        source, graph = drawing.build_dot(topology)
        self.assertEqual(len(graph["peers"]), 1)
        self.assertEqual(graph["peers"][0]["directionality"], "unknown")
        peer_statement = next(s for s in source.splitlines() if "peer-" in s)
        self.assertIn('dir="none"', peer_statement)

    def test_missing_and_cyclic_parents_do_not_create_shortcut_pci_edges(self):
        topology = fixture()
        topology["devices"]["f000:13:00.0"]["parent_bdf"] = "f000:ff:00.0"
        topology["devices"]["f000:58:00.0"]["parent_bdf"] = "f000:59:02.0"
        _, graph = drawing.build_dot(topology)
        self.assertTrue(any("缺失" in s for s in graph["warnings"]))
        self.assertTrue(any("循环" in s for s in graph["warnings"]))
        self.assertFalse(any(b == "f000:13:00.0" for a, b in graph["exact_parent_edges"]))
        self.assertIn(("f000:59:02.0", "f000:58:00.0"), graph["exact_parent_edges"])

    def test_graphviz_absence_keeps_dot_and_does_not_claim_an_svg(self):
        with tempfile.TemporaryDirectory() as d, patch.object(drawing.shutil, "which", return_value=None):
            result = drawing.draw(fixture(), d)
            self.assertEqual(result["status"], "unavailable")
            self.assertIsNone(result["svg_path"])
            self.assertTrue((Path(d) / "topology-machine.dot").is_file())
            self.assertFalse((Path(d) / "topology-machine.svg").exists())

    def test_renderer_error_and_timeout_do_not_emit_a_successful_picture(self):
        failures = [subprocess.CompletedProcess([], 1, "", "invalid input"),
                    subprocess.TimeoutExpired(["dot"], 1)]
        for failure in failures:
            with self.subTest(failure=str(failure)), tempfile.TemporaryDirectory() as d:
                context = patch.object(drawing.subprocess, "run", side_effect=failure) if isinstance(failure, Exception) else patch.object(drawing.subprocess, "run", return_value=failure)
                with context:
                    result = drawing.draw(fixture(), d, dot_executable="approved-dot")
                self.assertEqual(result["status"], "failed")
                self.assertIsNone(result["svg_path"])

    def test_active_or_external_svg_is_rejected(self):
        _, graph = drawing.build_dot(fixture())
        for payload in ('<script>alert(1)</script>', '<image href="https://invalid.example/x"/>', '<a href="https://invalid.example/x"/>',
                        '<g onclick="alert(1)"/>', '<path fill="url(https://invalid.example/x)"/>'):
            svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20">' + payload + '</svg>'
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                drawing._safe_svg(svg, graph)

    def test_dot_input_strings_are_quoted_not_accepted_as_attributes(self):
        topology = fixture()
        topology["host"] = 'host"]; image="https://invalid.example/x"; /*'
        topology["devices"]["f000:ad:00.0"]["name"] = '</text><script>alert(1)</script>\\N'
        source, _ = drawing.build_dot(topology)
        self.assertNotIn('image="https:', source)
        self.assertIn('image=\\"https:', source)
        self.assertNotIn('URL=', source)

    def test_real_graphviz_geometry_has_cpu_above_every_endpoint(self):
        dot = os.environ.get("ASCEND_DMA_TEST_DOT") or shutil.which("dot")
        if not dot:
            self.skipTest("Graphviz dot is optional; set ASCEND_DMA_TEST_DOT for renderer QA")
        topology = fixture()
        with tempfile.TemporaryDirectory() as d:
            result = drawing.draw(topology, d, dot_executable=dot)
            self.assertEqual(result["status"], "complete", result.get("error"))
            svg = ET.fromstring((Path(d) / result["svg_path"]).read_text())
            self.assertGreater(float(svg.get("width")), 0)
            self.assertGreater(float(svg.get("height")), 0)
            self.assertEqual(svg.get("data-origin"), "synthetic")
            self.assertEqual(svg.get("data-fixture-kind"), "SYNTHETIC_FIXTURE")
            cpu_boxes = [b for k, b in result["boxes"].items() if k.startswith("cpu-")]
            self.assertEqual(len(cpu_boxes), 2)
            for bdf in result["npu_bdfs"]:
                self.assertGreater(result["boxes"][bdf]["y"], max(c["y"] + c["height"] for c in cpu_boxes))
            self.assertEqual({e.get("data-bdf") for e in svg.iter() if e.get("data-bdf")}, set(result["included_pci_bdfs"]))
            membership = json.loads(svg.find("{" + drawing.SVG_NS + "}metadata").text)
            for bdf in result["nic_bdfs"] + result["nvme_bdfs"]:
                self.assertIn(bdf, membership["inventory_paths"])
            self.assertLess(result["width"], 2500)
            detailed = drawing.draw(topology, d, stem="topology-detailed", dot_executable=dot, detailed=True)
            self.assertEqual(detailed["status"], "complete", detailed.get("error"))
            for bdf in detailed["npu_bdfs"] + detailed["nic_bdfs"] + detailed["nvme_bdfs"]:
                self.assertIn(bdf, detailed["boxes"])


if __name__ == "__main__":
    unittest.main()
