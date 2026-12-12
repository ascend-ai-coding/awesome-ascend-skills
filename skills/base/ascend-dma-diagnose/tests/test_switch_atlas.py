"""Switch atlases use wholly invented PCI evidence, never private captures."""
import copy
from html.parser import HTMLParser
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dmalib import switch_atlas


def fixture():
    """Two unlike branches and two unrelated direct-NIC paths, all fictional."""
    def device(bdf, parent=None, kind="bridge", role="root_port", *,
               root="f4ce:37", socket=9, numa=21, **extra):
        row = dict(bdf=bdf, parent_bdf=parent, kind=kind, role=role,
                   root_bus=root, cpu_socket=socket, numa_node=numa,
                   name="Invented " + kind + " QX", evidence_refs=["fictional-parent-read"],
                   link=dict(current_speed_gt_s=8, current_width=2,
                             max_speed_gt_s=16, max_width=4))
        row.update(extra)
        return row

    rows = [
        device("f4ce:37:09.0"),
        device("f4ce:64:00.0", "f4ce:37:09.0", role="switch_upstream", dsn="fictional-shared-dsn"),
        device("f4ce:65:02.0", "f4ce:64:00.0", role="switch_downstream"),
        device("f4ce:76:00.0", "f4ce:65:02.0", "npu", "endpoint"),
        device("f4ce:65:05.0", "f4ce:64:00.0", role="switch_downstream"),
        device("f4ce:79:03.0", "f4ce:65:05.0", "nic", "endpoint",
               interfaces=[dict(name="fictional_net_a", speed_mbps=12000)]),
        device("f4ce:79:03.3", "f4ce:65:05.0", "nic", "endpoint",
               interfaces=[dict(name="fictional_net_b", speed_mbps=7000)]),
        device("f4ce:65:06.0", "f4ce:64:00.0", role="switch_downstream"),
        device("f4ce:7b:00.0", "f4ce:65:06.0", "nvme", "endpoint",
               nvme=[dict(name="nvme_invented", model="Invented storage Q")]),
        device("f4ce:37:0c.0"),
        device("f4ce:84:00.0", "f4ce:37:0c.0", role="switch_upstream", dsn="fictional-shared-dsn"),
        device("f4ce:85:07.0", "f4ce:84:00.0", role="switch_downstream"),
        device("f4ce:95:00.0", "f4ce:85:07.0", "npu", "endpoint"),
        device("f4ce:b8:0e.0", root="f4ce:b8", socket=14, numa=31),
        device("f4ce:c1:04.0", "f4ce:b8:0e.0", role="bridge", root="f4ce:b8", socket=14, numa=31),
        device("f4ce:cf:06.0", "f4ce:c1:04.0", "nic", "endpoint", root="f4ce:b8", socket=14, numa=31,
               interfaces=[dict(name="invented_direct_a", speed_mbps=1000)]),
        device("f4ce:cf:06.2", "f4ce:c1:04.0", "nic", "endpoint", root="f4ce:b8", socket=14, numa=31),
        device("f4ce:b8:0f.0", root="f4ce:b8", socket=14, numa=31),
        device("f4ce:d7:02.0", "f4ce:b8:0f.0", "nic", "endpoint", root="f4ce:b8", socket=14, numa=31),
        device("f4ce:e2:00.0", kind="other", role="other", root="f4ce:e2", socket=None, numa=None),
    ]
    return dict(host="wholly-fictional-switch-fixture", collected_at="2001-02-03T04:05:06+00:00",
                provenance=dict(data_origin="synthetic_fixture"), cpu=dict(model_name="Invented CPU Q"),
                devices={row["bdf"]: row for row in rows},
                roots=[dict(root_bus="f4ce:37", cpu_socket=9), dict(root_bus="f4ce:b8", cpu_socket=14),
                       dict(root_bus="f4ce:e2", cpu_socket=None)],
                numa_nodes=[dict(id=21, socket=9), dict(id=31, socket=14)],
                npu_devices=[dict(bdf="f4ce:76:00.0", logical_id=11, name="Invented NPU A", mapping_verified=True),
                             dict(bdf="f4ce:95:00.0", logical_id=27, name="Invented NPU B", mapping_verified=True)],
                commands=[], io_mapping=[])


def edges(topology):
    devices = topology.get("devices") or {}
    return {(row.get("parent_bdf"), bdf) for bdf, row in devices.items()
            if row.get("parent_bdf") in devices and row.get("parent_bdf") != bdf}


def function_groups(value):
    """Accept the public metadata's list or keyed-map grouping representation."""
    if isinstance(value, dict):
        if "function_bdfs" in value:
            return {frozenset(value["function_bdfs"])}
        if "bdfs" in value and isinstance(value["bdfs"], list):
            return {frozenset(value["bdfs"])}
        return set().union(*(function_groups(item) for item in value.values())) if value else set()
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(item, str) and re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", item) for item in value):
            return {frozenset(value)}
        return set().union(*(function_groups(item) for item in value)) if value else set()
    return set()


class ResourceParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.external = []
        self.injected = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("src", "href", "action", "srcdoc") and value and (
                    value.startswith(("https:", "http:", "//")) or "invalid.example" in value):
                self.external.append((tag, key, value))
            if key == "id" and value == "injected-fixture":
                self.injected.append(tag)


class SwitchAtlasTests(unittest.TestCase):
    def render_without_dot(self, topology, directory):
        with patch.object(switch_atlas.shutil, "which", return_value=None):
            return switch_atlas.render_switch_atlas(topology, Path(directory))

    def test_exact_source_members_and_parent_edges_without_input_mutation(self):
        topology = fixture()
        before = copy.deepcopy(topology)
        with tempfile.TemporaryDirectory() as directory:
            result = self.render_without_dot(topology, directory)
            self.assertEqual(result["renderer"], "graphviz-dot")
            self.assertEqual(result["source_pci_nodes"], len(topology["devices"]))
            self.assertEqual(set(result["all_function_bdfs"]), set(topology["devices"]))
            self.assertEqual({tuple(pair) for pair in result["actual_parent_edges"]}, edges(topology))
            self.assertEqual((result["upstream_count"], result["downstream_count"], result["logical_branch_count"]), (2, 4, 2))
            self.assertIsNone(result["physical_asic_count"])
            self.assertEqual(result["nic_function_count"], 5)
            self.assertEqual(result["nic_group_count"], 3)
            self.assertEqual(result["nvme_count"], 1)
            self.assertEqual(set(result["source_nic_bdfs"]), {b for b, d in topology["devices"].items() if d["kind"] == "nic"})
            self.assertEqual(result["source_nvme_bdfs"], ["f4ce:7b:00.0"])
            for branch in result["branches"]:
                self.assertTrue({tuple(pair) for pair in branch["actual_parent_edges"]} <= edges(topology))
                self.assertIn(branch["upstream_bdf"], branch["member_bdfs"])
                self.assertTrue(set(branch["downstream_bdfs"]) <= set(branch["member_bdfs"]))
                self.assertTrue(set(branch["endpoint_bdfs"]) <= set(branch["member_bdfs"]))
                self.assertTrue(set(branch["member_bdfs"]) | set(branch["ancestor_bdfs"]) <= set(topology["devices"]))
            self.assertTrue((Path(directory) / "switches" / "index.html").is_file())
            self.assertTrue(list((Path(directory) / "switches").rglob("*.dot")))
        self.assertEqual(topology, before)

    def test_noncontinuous_logical_ids_and_variable_branch_fanout(self):
        topology = fixture()
        upstream = "f4ce:64:00.0"
        extra_port = copy.deepcopy(topology["devices"]["f4ce:65:02.0"])
        extra_port.update(bdf="f4ce:65:09.0", parent_bdf=upstream)
        extra_npu = copy.deepcopy(topology["devices"]["f4ce:76:00.0"])
        extra_npu.update(bdf="f4ce:7d:02.0", parent_bdf=extra_port["bdf"])
        topology["devices"].update({extra_port["bdf"]: extra_port, extra_npu["bdf"]: extra_npu})
        topology["npu_devices"].append(dict(bdf=extra_npu["bdf"], logical_id=42, name="Invented NPU C", mapping_verified=True))
        with tempfile.TemporaryDirectory() as directory:
            result = self.render_without_dot(topology, directory)
            first = next(b for b in result["branches"] if b["upstream_bdf"] == upstream)
            second = next(b for b in result["branches"] if b["upstream_bdf"] == "f4ce:84:00.0")
            self.assertEqual(first["npu_count"], 2)
            self.assertEqual(set(first["npu_logical_ids"]), {11, 42})
            self.assertEqual(second["npu_logical_ids"], [27])
            self.assertEqual(len(first["downstream_bdfs"]), 4)
            self.assertEqual(len(second["downstream_bdfs"]), 1)
            self.assertEqual(result["downstream_count"], 5)

    def test_multifunction_grouping_uses_address_and_actual_parent(self):
        topology = fixture()
        with tempfile.TemporaryDirectory() as directory:
            result = self.render_without_dot(topology, directory)
            first = next(b for b in result["branches"] if b["upstream_bdf"] == "f4ce:64:00.0")
            self.assertEqual(first["nic_function_count"], 2)
            self.assertEqual(first["nic_group_count"], 1)
            self.assertEqual(function_groups(first["nic_function_groups"]), {frozenset(("f4ce:79:03.0", "f4ce:79:03.3"))})
        topology["devices"]["f4ce:79:03.3"]["parent_bdf"] = "f4ce:65:02.0"
        with tempfile.TemporaryDirectory() as directory:
            result = self.render_without_dot(topology, directory)
            first = next(b for b in result["branches"] if b["upstream_bdf"] == "f4ce:64:00.0")
            self.assertEqual(first["nic_group_count"], 2)
            self.assertEqual(function_groups(first["nic_function_groups"]), {frozenset(("f4ce:79:03.0",)), frozenset(("f4ce:79:03.3",))})

    def test_direct_nics_keep_both_real_ancestor_paths(self):
        topology = fixture()
        with tempfile.TemporaryDirectory() as directory:
            result = self.render_without_dot(topology, directory)
            self.assertEqual(set(result["direct_nic_bdfs"]), {"f4ce:cf:06.0", "f4ce:cf:06.2", "f4ce:d7:02.0"})
            self.assertEqual(function_groups(result["direct_nic_groups"]), {frozenset(("f4ce:cf:06.0", "f4ce:cf:06.2")), frozenset(("f4ce:d7:02.0",))})
            actual = {tuple(pair) for pair in result["actual_parent_edges"]}
            self.assertIn(("f4ce:b8:0e.0", "f4ce:c1:04.0"), actual)
            self.assertIn(("f4ce:c1:04.0", "f4ce:cf:06.0"), actual)
            self.assertIn(("f4ce:b8:0f.0", "f4ce:d7:02.0"), actual)
            self.assertNotIn(("f4ce:b8:0e.0", "f4ce:cf:06.0"), actual)
            source = "\n".join(p.read_text() for p in (Path(directory) / "switches").rglob("*.dot"))
            for bdf in result["direct_nic_bdfs"] + ["f4ce:c1:04.0", "f4ce:b8:0e.0", "f4ce:b8:0f.0"]:
                self.assertIn(bdf, source)

    def test_no_upstream_no_nic_and_no_npu_are_valid_inputs(self):
        topology = fixture()
        topology["devices"] = {b: d for b, d in topology["devices"].items() if d["kind"] not in ("nic", "npu")}
        topology["npu_devices"] = []
        with tempfile.TemporaryDirectory() as directory:
            result = self.render_without_dot(topology, directory)
            self.assertEqual(result["nic_function_count"], 0)
            self.assertEqual(result["nic_group_count"], 0)
            self.assertEqual(result["direct_nic_bdfs"], [])
            self.assertTrue(all(b["npu_count"] == 0 and b["npu_logical_ids"] == [] for b in result["branches"]))
        direct = fixture()
        direct["devices"] = {b: d for b, d in direct["devices"].items() if d["root_bus"] == "f4ce:b8"}
        direct["npu_devices"] = []
        with tempfile.TemporaryDirectory() as directory:
            result = self.render_without_dot(direct, directory)
            self.assertEqual(result["upstream_count"], 0)
            self.assertEqual(result["downstream_count"], 0)
            self.assertEqual(result["branches"], [])
            self.assertEqual(len(result["direct_nic_bdfs"]), 3)
            self.assertEqual(set(result["all_function_bdfs"]), set(direct["devices"]))
        with tempfile.TemporaryDirectory() as directory:
            result = self.render_without_dot({}, directory)
            self.assertEqual(result["status"], "empty")
            self.assertEqual(result["all_function_bdfs"], [])

    def test_unknown_optional_facts_and_mixed_none_dsn_do_not_create_guesses(self):
        topology = fixture()
        topology["devices"]["f4ce:64:00.0"].update(dsn=None, cpu_socket=None, numa_node=None)
        topology["devices"]["f4ce:79:03.0"].update(name=None, driver=None, interfaces=["old_invented_port", None, dict(name=None, speed_mbps=None)], link={})
        topology["devices"]["f4ce:7b:00.0"]["nvme"] = ["old_invented_controller", None, {}]
        topology["npu_devices"] = [topology["npu_devices"][1]]
        topology["cpu"] = {}
        with tempfile.TemporaryDirectory() as directory:
            result = self.render_without_dot(topology, directory)
            self.assertIsNone(result["physical_asic_count"])
            first = next(b for b in result["branches"] if b["upstream_bdf"] == "f4ce:64:00.0")
            self.assertEqual(first["npu_count"], 1)
            self.assertEqual(first["npu_logical_ids"], [])
            self.assertEqual(set(result["all_function_bdfs"]), set(topology["devices"]))
            self.assertNotIn(0, [rank for b in result["branches"] for rank in b["npu_logical_ids"]])

    def test_source_hash_is_deterministic_and_changes_with_evidence(self):
        topology = fixture()
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second, tempfile.TemporaryDirectory() as third:
            a = self.render_without_dot(topology, first)
            b = self.render_without_dot(copy.deepcopy(topology), second)
            topology["devices"]["f4ce:79:03.0"]["interfaces"][0]["speed_mbps"] = 3000
            c = self.render_without_dot(topology, third)
            self.assertRegex(a["source_topology_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(a["source_topology_sha256"], b["source_topology_sha256"])
            self.assertNotEqual(a["source_topology_sha256"], c["source_topology_sha256"])

    def test_missing_renderer_keeps_editable_dot_and_never_claims_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.render_without_dot(fixture(), directory)
            self.assertEqual(result["status"], "unavailable")
            self.assertTrue(list((Path(directory) / "switches").rglob("*.dot")))
            self.assertTrue(result["overview_is_fallback"])
            self.assertTrue(all(panel["svg_path"] is None for panel in result["rendering"].values()))
            for path in (Path(directory) / "switches").rglob("*.svg"):
                self.assertEqual(path.name, "switch-overview.svg")
                self.assertIn("后备", " ".join(ET.fromstring(path.read_text()).itertext()))

    def test_renderer_failure_timeout_and_active_svg_are_not_success(self):
        failures = [subprocess.CompletedProcess([], 1, "", "invented renderer failure"),
                    subprocess.TimeoutExpired(["dot"], 1),
                    subprocess.CompletedProcess([], 0, '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1"><script/></svg>', "")]
        for failure in failures:
            context = patch.object(switch_atlas.subprocess, "run", side_effect=failure) if isinstance(failure, Exception) else patch.object(switch_atlas.subprocess, "run", return_value=failure)
            with self.subTest(failure=str(failure)), tempfile.TemporaryDirectory() as directory, context:
                result = switch_atlas.render_switch_atlas(fixture(), Path(directory), dot_executable="approved-fixture-dot")
                self.assertEqual(result["status"], "failed")
                for path in (Path(directory) / "switches").rglob("*.svg"):
                    root = ET.fromstring(path.read_text())
                    self.assertFalse(any(element.tag.rsplit("}", 1)[-1] == "script" for element in root.iter()))

    def test_untrusted_labels_remain_text_in_dot_and_html(self):
        topology = fixture()
        payload = 'fictional "]; URL="https://invalid.example/"; image="https://invalid.example/x"; // </text><img id="injected-fixture" src="https://invalid.example/x"><script id="injected-fixture">alert(1)</script>'
        topology["host"] = payload
        topology["devices"]["f4ce:64:00.0"]["dsn"] = payload
        topology["devices"]["f4ce:79:03.0"]["name"] = payload
        topology["devices"]["f4ce:79:03.0"]["interfaces"][0]["name"] = payload
        with tempfile.TemporaryDirectory() as directory:
            self.render_without_dot(topology, directory)
            generated = Path(directory) / "switches"
            for path in generated.rglob("*.html"):
                parser = ResourceParser()
                parser.feed(path.read_text())
                self.assertEqual(parser.external, [], path.name)
                self.assertEqual(parser.injected, [], path.name)
            for path in generated.rglob("*.dot"):
                self.assertNotRegex(path.read_text(), r'(?:\[|,)\s*(?:URL|href|image|shapefile)\s*=\s*"https?:')

    def test_real_graphviz_preserves_each_synthetic_identity_and_safe_svg(self):
        dot = os.environ.get("ASCEND_DMA_TEST_DOT") or shutil.which("dot")
        if not dot:
            self.skipTest("Graphviz optional; set ASCEND_DMA_TEST_DOT for renderer QA")
        topology = fixture()
        with tempfile.TemporaryDirectory() as directory:
            result = switch_atlas.render_switch_atlas(topology, Path(directory), dot_executable=dot)
            self.assertEqual(result["status"], "complete", result.get("panels", result.get("rendering")))
            generated = Path(directory) / "switches"
            svgs = list(generated.rglob("*.svg"))
            self.assertTrue(svgs)
            visible = ""
            for path in svgs:
                root = ET.fromstring(path.read_text())
                visible += " ".join(root.itertext())
                for element in root.iter():
                    self.assertNotIn(element.tag.rsplit("}", 1)[-1], ("script", "foreignObject", "iframe"))
                    for key, value in element.attrib.items():
                        if key.rsplit("}", 1)[-1] in ("href", "src"):
                            self.assertFalse(value.startswith(("http:", "https:", "//")))
            for branch in result["branches"]:
                for bdf in branch["member_bdfs"]:
                    self.assertIn(bdf, visible)
            for bdf in result["direct_nic_bdfs"]:
                self.assertIn(bdf, visible)
            self.assertIn("合成", visible)


    def test_dot_layout_is_stable_across_python_hash_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "fictional.json"
            import json
            source.write_text(json.dumps(fixture()))
            code = (
                "import json,sys;from pathlib import Path;"
                "from dmalib import switch_atlas;"
                "switch_atlas.shutil.which=lambda name:None;"
                "switch_atlas.render_switch_atlas(json.loads(Path(sys.argv[1]).read_text()),Path(sys.argv[2]))"
            )
            outputs = []
            for seed in (17, 89):
                destination = base / str(seed)
                environment = dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONDONTWRITEBYTECODE="1",
                                   PYTHONPATH=str(Path(__file__).resolve().parents[1] / "scripts"))
                subprocess.run([sys.executable, "-c", code, str(source), str(destination)],
                               env=environment, capture_output=True, check=True, text=True)
                outputs.append({p.name: p.read_text() for p in (destination / "switches").glob("*.dot")})
            self.assertEqual(outputs[0], outputs[1])


if __name__ == "__main__":
    unittest.main()
