"""I/O pages use wholly invented attachment evidence, never private captures."""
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
from dmalib import io_drawing


def fixture():
    def device(bdf, parent=None, kind="bridge", role="root_port", root="f777:31", socket=4):
        return dict(bdf=bdf, parent_bdf=parent, kind=kind, role=role, root_bus=root,
                    cpu_socket=socket, numa_node=socket + 10, name="Wholly fictional " + kind,
                    link=dict(current_speed_gt_s=8, current_width=4, max_speed_gt_s=16, max_width=8),
                    evidence_refs=["fictional-sysfs-parent"])
    rows = [device("f777:31:06.0"), device("f777:42:00.0", "f777:31:06.0", role="switch_upstream"),
            device("f777:43:05.0", "f777:42:00.0", role="switch_downstream"),
            device("f777:51:00.0", "f777:43:05.0", "nic", "endpoint"),
            device("f777:51:00.1", "f777:43:05.0", "nic", "endpoint"),
            device("f777:31:07.0"), device("f777:55:00.0", "f777:31:07.0", "nvme", "endpoint"),
            device("f777:a1:02.0", root="f777:a1", socket=12),
            device("f777:ab:00.0", "f777:a1:02.0", "nic", "endpoint", root="f777:a1", socket=12),
            device("f777:31:08.0"), device("f777:57:00.0", "f777:31:08.0", "npu", "endpoint")]
    rows[3].update(driver="fictional_net", interfaces=[dict(name="fictional0", speed_mbps=25000, evidence_refs=["fictional-port-speed"]),
                                                   dict(name="fictional1", speed_mbps=-1, evidence_refs=["fictional-port-unreadable"])])
    rows[6].update(nvme=[dict(name="nvme_fictional", model="Invented storage model", evidence_refs=["fictional-model-read"])])
    return dict(host="invented-io-fixture", provenance=dict(data_origin="synthetic"), cpu=dict(model_name="Invented CPU"),
                devices={item["bdf"]: item for item in rows}, roots=[dict(root_bus="f777:31", cpu_socket=4), dict(root_bus="f777:a1", cpu_socket=12)],
                numa_nodes=[dict(id=14, socket=4), dict(id=22, socket=12)], npu_devices=[dict(bdf="f777:57:00.0", logical_id=13)],
                io_mapping=[], interconnects=[dict(source_bdf="f777:57:00.0", target_bdf="f777:ab:00.0", kind="fictional", status="unknown")])


class IoDrawingTests(unittest.TestCase):
    def test_historical_bare_names_and_invalid_extras_render_without_guessing(self):
        topology = fixture()
        topology["devices"]["f777:51:00.0"]["interfaces"] = ["eth_fictional", None, 17]
        topology["devices"]["f777:55:00.0"]["nvme"] = ["nvme_old", False]
        before = copy.deepcopy(topology)
        panels = io_drawing.plan_io(topology)
        nic = next(p for p in panels if "f777:51:00.0" in p["bdfs"])
        storage = next(p for p in panels if p["kind"] == "nvme")
        nic_dot, _ = io_drawing._dot(nic); storage_dot, _ = io_drawing._dot(storage)
        self.assertIn("eth_fictional · speed unknown", nic_dot)
        self.assertIn("controller nvme_old", storage_dot); self.assertIn("model unknown", storage_dot)
        self.assertEqual(nic["endpoint_information"]["f777:51:00.0"]["interfaces"], ["eth_fictional", None, 17])
        self.assertEqual(before, topology)

    def test_plan_covers_non_npu_roots_and_keeps_every_real_ancestor(self):
        topology = fixture(); before = copy.deepcopy(topology)
        panels = io_drawing.plan_io(topology)
        covered = [bdf for panel in panels for bdf in panel["bdfs"]]
        expected = {bdf for bdf, item in topology["devices"].items() if item["kind"] in ("nic", "nvme")}
        self.assertEqual(set(covered), expected); self.assertEqual(len(covered), len(expected))
        self.assertEqual(len(panels), 3)
        root_without_npu = next(p for p in panels if p["root_bus"] == "f777:a1")
        self.assertEqual(root_without_npu["bdfs"], ["f777:ab:00.0"])
        nic = next(p for p in panels if "f777:51:00.0" in p["bdfs"])
        self.assertEqual(nic["endpoint_paths"]["f777:51:00.0"], ["f777:31:06.0", "f777:42:00.0", "f777:43:05.0", "f777:51:00.0"])
        self.assertIn(("f777:42:00.0", "f777:43:05.0"), nic["actual_parent_edges"])
        self.assertNotIn(("f777:31:06.0", "f777:51:00.0"), nic["actual_parent_edges"])
        self.assertEqual(nic["topology"]["npu_devices"], []); self.assertEqual(nic["topology"]["interconnects"], [])
        self.assertEqual(before, topology)

    def test_page_limit_keeps_function_identity_no_asic_merge(self):
        panels = io_drawing.plan_io(fixture(), max_endpoints=1)
        self.assertEqual(len(panels), 4)
        functions = [p for p in panels if p["root_bus"] == "f777:31" and p["kind"] == "nic"]
        self.assertEqual([p["page"] for p in functions], [1, 2])
        self.assertEqual({p["page_count"] for p in functions}, {2})
        self.assertIn("f777:43:05.0", functions[0]["included_pci_bdfs"])
        self.assertIn("f777:43:05.0", functions[1]["included_pci_bdfs"])
        self.assertNotEqual(functions[0]["id"], functions[1]["id"])

    def test_port_and_storage_labels_keep_separate_rate_units(self):
        panels = io_drawing.plan_io(fixture())
        nic = next(p for p in panels if "f777:51:00.0" in p["bdfs"])
        dot, graph = io_drawing._dot(nic)
        self.assertIn("fictional0 · 25,000 Mb/s", dot)
        self.assertIn("fictional1 · speed unknown", dot); self.assertNotIn("-1 Mb/s", dot)
        self.assertIn("driver fictional_net", dot); self.assertIn("PCIe current Gen3 ×4", dot)
        self.assertIn("not physical card count", dot); self.assertIn("same-device view references", dot)
        self.assertIn("External network / UB cabling", dot); self.assertIn("SYNTHETIC FIXTURE", dot)
        self.assertIn("fictional-port-speed", nic["evidence_refs"])
        nvme = next(p for p in panels if p["kind"] == "nvme")
        storage_dot, _ = io_drawing._dot(nvme)
        self.assertIn("controller nvme_fictional", storage_dot); self.assertIn("Invented storage model", storage_dot)
        self.assertEqual(nic["endpoint_information"]["f777:51:00.0"]["interfaces"][1]["speed_mbps"], -1)

    def test_missing_parent_never_creates_shortcut(self):
        topology = fixture(); topology["devices"]["f777:51:00.1"]["parent_bdf"] = "f777:ff:00.0"
        panel = next(p for p in io_drawing.plan_io(topology) if "f777:51:00.1" in p["bdfs"])
        self.assertTrue(panel["warnings"])
        self.assertFalse(any(b == "f777:51:00.1" for a, b in panel["actual_parent_edges"]))

    def test_hashes_deterministic_and_sensitive_to_source_facts(self):
        topology = fixture(); panels = io_drawing.plan_io(topology)
        self.assertEqual(panels[0]["source_projection_sha256"], io_drawing.plan_io(copy.deepcopy(topology))[0]["source_projection_sha256"])
        topology["devices"]["f777:51:00.0"]["interfaces"][0]["speed_mbps"] = 10000
        self.assertNotEqual(panels[0]["source_projection_sha256"], io_drawing.plan_io(topology)[0]["source_projection_sha256"])

    def test_absent_renderer_retains_all_dot_and_reports_unavailable(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(io_drawing.shutil, "which", return_value=None):
            result = io_drawing.draw_io(fixture(), directory)
            self.assertEqual(result["status"], "unavailable")
            self.assertEqual(len(result["source_nic_bdfs"]), 3); self.assertEqual(len(result["source_nvme_bdfs"]), 1)
            for panel in result["panels"]:
                self.assertTrue((Path(directory) / panel["dot_path"]).is_file())
                self.assertIsNone(panel["svg_path"])

    def test_renderer_errors_timeouts_and_active_svg_do_not_claim_success(self):
        failures = [subprocess.CompletedProcess([], 1, "", "fictional error"), subprocess.TimeoutExpired(["dot"], 1),
                    subprocess.CompletedProcess([], 0, '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1"><script/></svg>', "")]
        for failure in failures:
            context = patch.object(io_drawing.subprocess, "run", side_effect=failure) if isinstance(failure, Exception) else patch.object(io_drawing.subprocess, "run", return_value=failure)
            with self.subTest(failure=str(failure)), tempfile.TemporaryDirectory() as directory, context:
                result = io_drawing.draw_io(fixture(), directory, dot_executable="approved-dot")
                self.assertEqual(result["status"], "failed")
                self.assertTrue(all(panel["svg_path"] is None for panel in result["panels"]))

    def test_empty_and_invalid_page_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(io_drawing.draw_io({}, directory)["status"], "empty")
        for limit in (0, 17, True, "4"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                io_drawing.plan_io(fixture(), max_endpoints=limit)

    def test_untrusted_port_strings_remain_quoted_text(self):
        topology = fixture(); topology["devices"]["f777:51:00.0"]["interfaces"][0]["name"] = 'x"]; URL="https://invalid.example"; /*'
        panel = next(p for p in io_drawing.plan_io(topology) if "f777:51:00.0" in p["bdfs"])
        source, _ = io_drawing._dot(panel)
        self.assertNotIn('URL="https:', source); self.assertIn('URL=\\"https:', source)

    def test_real_graphviz_each_panel_keeps_nodes_edges_and_readable_width(self):
        dot = os.environ.get("ASCEND_DMA_TEST_DOT") or shutil.which("dot")
        if not dot:
            self.skipTest("Graphviz optional; set ASCEND_DMA_TEST_DOT for renderer QA")
        with tempfile.TemporaryDirectory() as directory:
            result = io_drawing.draw_io(fixture(), directory, dot_executable=dot)
            self.assertEqual(result["status"], "complete", [p.get("error") for p in result["panels"]])
            for panel in result["panels"]:
                self.assertLess(panel["width"], 1800)
                svg = ET.fromstring((Path(directory) / panel["svg_path"]).read_text())
                self.assertEqual(svg.get("data-view"), "io-panel")
                self.assertEqual({e.get("data-bdf") for e in svg.iter() if e.get("data-bdf")}, set(panel["included_pci_bdfs"]))
                metadata = next(e for e in svg if e.get("id") == "io-panel-evidence")
                recorded = json.loads(metadata.text)
                self.assertEqual(recorded["actual_parent_edges"], [list(edge) for edge in panel["actual_parent_edges"]])
                self.assertEqual(recorded["source_topology_sha256"], result["source_topology_sha256"])


if __name__ == "__main__":
    unittest.main()
