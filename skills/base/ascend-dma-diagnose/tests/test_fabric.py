"""Invented noncontiguous IDs and PCI identities; no captured machine data."""
import copy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from dmalib.fabric import COMMAND, fabric_svg, load_capture, parse_topology_matrix


INVENTORY=[dict(logical_id=19,bdf="e431:08:00.0",mapping_verified=True,physical_id=101),
           dict(logical_id=7,bdf="e431:d7:00.0",mapping_verified=True,physical_id=52),
           dict(logical_id=2,bdf="e431:31:00.0",mapping_verified=True,physical_id=68)]
MATRIX="""       NPU7 NPU2 NPU19 CPU Affinity
NPU7     X    UB   SYS   10-19,40-49
NPU2    UB     X   PHB   10-19,40-49
NPU19  SYS   PHB     X   20-29,50-59
"""


def parsed(text=MATRIX,inventory=None,evidence_ref="invented-command-reference"):
    return parse_topology_matrix(text,INVENTORY if inventory is None else inventory,evidence_ref)


def capture(**changes):
    value=dict(schema_version="1.0",host="invented-fabric-host",command=list(COMMAND),
               collected_at="2026-01-02T03:04:05+08:00",exit_code=0,stdout=MATRIX,
               capture_scope="Supplemental observation; historical benchmark time differs.")
    value.update(changes)
    return value


class FabricTests(unittest.TestCase):
    def test_header_logical_ids_match_verified_inventory_without_bdf_sorting(self):
        info=parsed()
        self.assertEqual(info["status"],"complete")
        self.assertEqual(info["logical_ids"],[7,2,19])
        self.assertEqual([row["bdf"] for row in info["devices"]],["e431:d7:00.0","e431:31:00.0","e431:08:00.0"])
        self.assertEqual(len(info["pairs"]),3)
        pair=info["logical_pairs"][0]
        self.assertEqual((pair["source_logical_id"],pair["target_logical_id"]),(7,2))
        self.assertEqual(pair["token"],"UB")
        self.assertFalse(pair["physical_connection_verified"])
        self.assertEqual(pair["evidence_refs"],["invented-command-reference"])

    def test_sys_and_pci_tokens_do_not_create_non_host_fabric_edges(self):
        info=parsed()
        host=[row for row in info["pairs"] if row["relation"]=="host_path"]
        self.assertEqual({row["token"] for row in host},{"SYS","PHB"})
        self.assertTrue(all(not row["drawable_logical"] for row in host))
        self.assertEqual(len(info["logical_pairs"]),1)
        for token in ("PXB","PIX","NODE","PCI","PCIE","SOC"):
            with self.subTest(token=token):
                pair=parsed(MATRIX.replace("UB",token))["pairs"][0]
                self.assertEqual(pair["token"],token)
                self.assertEqual(pair["relation"],"host_path")
                self.assertFalse(pair["drawable_logical"])

    def test_hccs_is_logical_only_and_original_token_case_is_preserved(self):
        info=parsed(MATRIX.replace("UB","hccs"))
        self.assertEqual(info["logical_pairs"][0]["token"],"hccs")
        self.assertFalse(info["physical_connection_verified"])
        self.assertIn("物理布线",info["limitations"][0])

    def test_asymmetric_pair_remains_visible_but_has_no_logical_edge(self):
        info=parsed(MATRIX.replace("NPU2    UB","NPU2   SYS"))
        pair=info["pairs"][0]
        self.assertEqual((pair["forward_token"],pair["reverse_token"]),("UB","SYS"))
        self.assertIsNone(pair["token"])
        self.assertEqual(pair["status"],"inconsistent")
        self.assertFalse(pair["drawable_logical"])
        self.assertEqual(info["status"],"partial")

    def test_missing_or_short_row_does_not_shift_tokens(self):
        for text in ("\n".join(MATRIX.splitlines()[:2]),MATRIX.replace("NPU2    UB     X   PHB","NPU2    UB     X")):
            with self.subTest(text=text):
                info=parsed(text)
                self.assertEqual(info["matrix_status"],"partial")
                pair=info["pairs"][0]
                self.assertIsNone(pair["reverse_token"])
                self.assertFalse(pair["drawable_logical"])

    def test_unknown_tokens_are_retained_without_route_guesses(self):
        info=parsed(MATRIX.replace("UB","FUTURE_LINK"))
        self.assertEqual(info["pairs"][0]["token"],"FUTURE_LINK")
        self.assertEqual(info["pairs"][0]["relation"],"unknown")
        self.assertFalse(info["pairs"][0]["drawable_logical"])
        self.assertTrue(any("未知矩阵标记" in warning for warning in info["warnings"]))

    def test_unverified_ambiguous_and_shared_bdf_mappings_are_not_associated(self):
        variants=[]
        inventory=copy.deepcopy(INVENTORY);inventory[1]["mapping_verified"]=False;variants.append(inventory)
        variants.append(INVENTORY+[dict(INVENTORY[1])])
        inventory=copy.deepcopy(INVENTORY);inventory[1]["bdf"]=inventory[2]["bdf"];variants.append(inventory)
        for inventory in variants:
            with self.subTest(inventory=inventory):
                info=parsed(inventory=inventory)
                self.assertIsNone(info["devices"][0]["bdf"])
                self.assertFalse(info["pairs"][0]["drawable_logical"])

    def test_inventory_only_device_is_unknown_in_matrix_not_fabric_connected(self):
        inventory=INVENTORY+[dict(logical_id=43,bdf="e431:62:00.0",mapping_verified=True)]
        info=parsed(inventory=inventory)
        self.assertEqual(info["logical_ids"],[7,2,19,43])
        self.assertEqual(info["devices"][-1]["bdf"],"e431:62:00.0")
        self.assertTrue(all(row["status"]=="unknown" for row in info["pairs"] if row["target_logical_id"]==43))

    def test_duplicate_headers_are_invalid_and_conflicting_rows_unknown(self):
        self.assertEqual(parsed(MATRIX.replace("NPU7 NPU2 NPU19","NPU7 NPU7 NPU19"))["status"],"invalid")
        info=parsed(MATRIX+"NPU2 SYS X PHB\n")
        self.assertEqual(info["status"],"partial")
        self.assertIsNone(info["pairs"][0]["reverse_token"])

    def test_ansi_pipe_table_and_single_device_are_supported(self):
        text="\x1b[32m| NPU7 | NPU2 | NPU19 | CPU Affinity |\x1b[0m\n"+"\n".join("| "+line+" |" for line in MATRIX.splitlines()[1:])
        self.assertEqual(parsed(text)["status"],"complete")
        single=parsed("NPU7 CPU Affinity\nNPU7 X 10-19\n",inventory=[INVENTORY[1]])
        self.assertEqual(single["status"],"complete")
        self.assertEqual(single["pairs"],[])

    def test_missing_source_cannot_authorize_logical_edges(self):
        info=parsed(evidence_ref=None)
        self.assertEqual(info["logical_pairs"],[])
        self.assertEqual(info["status"],"partial")
        self.assertEqual(parsed("")["status"],"unavailable")

    def test_matrix_svg_escapes_source_and_preserves_declared_interconnects(self):
        info=parsed(evidence_ref='<script>alert("fixture")</script>\x00')
        top=dict(provenance=dict(data_origin="synthetic_fixture"),
                 interconnects=[dict(source_port="invented-A",target_port="invented-B",status="unknown")])
        before=copy.deepcopy(top)
        svg,meta=fabric_svg(top,info)
        root=ET.fromstring(svg)
        self.assertNotIn("<script",svg)
        self.assertIn("&lt;script&gt;",svg)
        self.assertEqual(root.attrib["data-representation"],"logical-reachability")
        self.assertEqual(root.attrib["data-fixture-kind"],"SYNTHETIC_FIXTURE")
        visible=" ".join(root.itertext())
        self.assertIn("合成示例（非实测）",visible)
        self.assertIn("NPU 逻辑可达关系 · npu-smi 路径类别",visible)
        self.assertIn("物理布线",visible)
        self.assertIn("完整",visible)
        self.assertIn("NPU7 → NPU2：UB；已观测；仅表示逻辑类别",visible)
        self.assertIn("NPU7 → NPU7：X；自身；仅表示逻辑类别",visible)
        self.assertNotIn("logical class only",visible)
        self.assertNotIn("SYNTHETIC",visible)
        self.assertEqual(len(root.findall("{http://www.w3.org/2000/svg}g")),9)
        self.assertEqual(meta["physical_links_drawn"],0)
        self.assertEqual(meta["retained_interconnects"],top["interconnects"])
        meta["retained_interconnects"][0]["status"]="modified-copy"
        self.assertEqual(top,before)
        unknown,metadata=fabric_svg({},None)
        unknown_root=ET.fromstring(unknown)
        self.assertIn("不可用", " ".join(unknown_root.itertext()))
        self.assertIn("证据：未采集", " ".join(unknown_root.itertext()))
        self.assertIsNone(unknown_root.get("data-fixture-kind"))
        self.assertEqual(metadata["status"],"unavailable")

    def read_capture(self,value):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"capture.json"
            path.write_text(value if isinstance(value,str) else json.dumps(value),encoding="utf-8")
            return load_capture(path,dict(host="invented-fabric-host"))

    def test_capture_is_same_host_strict_and_roundtrippable(self):
        data=self.read_capture(capture())
        self.assertEqual(data["stdout_sha256"],sha256(MATRIX.encode()).hexdigest())
        self.assertEqual(self.read_capture(data),data)
        self.assertEqual(self.read_capture(capture(collected_at="2026-01-02T03:04:05Z"))["collected_at"],"2026-01-02T03:04:05Z")

    def test_capture_rejects_wrong_host_command_exit_hash_and_timestamp(self):
        for changed in (dict(host="another-invented-host"),dict(command=["bash","-c","fixture"]),
                        dict(exit_code=1),dict(exit_code=False),dict(stdout_sha256="0"*64),dict(schema_version=1.0),
                        dict(collected_at="2026-01-02"),dict(collected_at="2026-01-02T03:04:05"),
                        dict(capture_scope=[]),dict(extra="not-allowed"),dict(stdout="x"*(1024*1024+1))):
            with self.subTest(changed=list(changed)),self.assertRaises(ValueError):
                self.read_capture(capture(**changed))

    def test_capture_rejects_duplicate_keys_and_nonfinite_json(self):
        for text in ('{"schema_version":"1.0","schema_version":"1.0"}',
                     json.dumps(capture()).replace('"exit_code": 0','"exit_code": NaN')):
            with self.subTest(text=text[:80]),self.assertRaises(ValueError):
                self.read_capture(text)


if __name__=="__main__":
    unittest.main()
