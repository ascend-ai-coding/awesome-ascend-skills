"""Wholly invented table fixtures; no accelerator or real machine data."""
import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dmalib import bandwidth_tables as tables


def topology(host="invented-table-host"):
    return dict(host=host, machine_ip="192.0.2.17", npu_devices=[
        dict(logical_id=rank, physical_id=rank+30, bdf=f"f123:{bus}:00.0", mapping_verified=True,
             mapping_source="invented-unit-fixture") for rank, bus in ((0, "20"), (4, "41"), (11, "63"))],
        devices={"f123:20:00.0":dict(cpu_socket=3, numa_node=7, root_bus="f123:10",
                  parent_bdf="f123:10:01.0", kind="npu"),
                 "f123:10:01.0":dict(role="root_port", parent_bdf=None)},
        io_mapping=[dict(bdf="f123:20:00.0", unit_kind="IIO", unit_id=5, confidence="invented",
                         source="fixture", evidence_refs=["fixture-proof"]),
                    dict(bdf="f123:41:00.0", unit_kind="IOM", unit_id=None, unit_candidates=[1, 6],
                         confidence="unknown", source="fixture")])


def result(rank=0, *, cards=None, direction="H2D", mode="solo", status="complete", **options):
    cards = cards or [rank]
    case = dict(id="fixture-"+"-".join(map(str,cards))+"-"+direction, cards=cards, directions={str(r):direction for r in cards},
                mode=mode, purpose="baseline", memory="pinned", backend="torch", mib=1, iters=2,
                warmup=1, repeats=3, cpu_node=None, memory_node=None, event_timing=False)
    case.update(options)
    return dict(case=case, status=status,
                summary=dict(verified=True, card_GBs={str(r):2.5+r/10 for r in cards}, total_GBs=4.125),
                raw_path="results/"+case["id"]+".jsonl", receipt_path="receipts/"+case["id"]+".json")


def raw_files(root, row, *, protocol="fixture-copy", version="invented", policy=None, sample_bytes=None):
    records=[dict(type="meta", measurement_kind="hardware", case=row["case"])]
    for rank in row["case"]["cards"]:
        direction=row["case"]["directions"][str(rank)]
        records.append(dict(type="worker_meta", rank=rank, protocol={"name":protocol}, versions={"fixture":version}))
        size=row["case"]["mib"]*(1<<20)*row["case"]["iters"]*(2 if direction=="HD" else 1)
        records.extend(dict(type="sample", rank=rank, repeat=repeat, bytes=size if sample_bytes is None else sample_bytes)
                       for repeat in range(row["case"]["repeats"]))
    path=root/row["raw_path"]; path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(json.dumps(r)+"\n" for r in records))
    if policy is not None:
        receipt=root/row["receipt_path"]; receipt.parent.mkdir(parents=True,exist_ok=True)
        receipt.write_text(json.dumps(dict(cpu_policy=policy)))


class BandwidthTableTests(unittest.TestCase):
    def test_solo_is_one_condition_row_and_has_no_fabricated_concurrent_total(self):
        data=tables.build_tables(topology(), [result(0),result(4)])
        self.assertEqual(len(data["rows"]),1)
        row=data["rows"][0]
        self.assertEqual(row["card0_GBs"],2.5)
        self.assertEqual(row["card4_GBs"],2.9)
        self.assertNotIn("card11_GBs",row)
        self.assertIn("card11_GBs",data["fields"])
        self.assertEqual(row["selected_cards"],"0;4")
        self.assertIsNone(row["total_GBs"])
        self.assertEqual(row["bytes_per_rank_per_repeat"],2*(1<<20))
        self.assertEqual(row["total_requested_bytes"],12*(1<<20))
        self.assertEqual(row["total_measured_bytes"],12*(1<<20))
        self.assertTrue(all(d["bytes_source"]=="derived_from_validated_case" for d in data["detail_rows"]))

    def test_concurrent_uses_common_window_summary_instead_of_sum_of_card_medians(self):
        row=tables.build_tables(topology(),[result(cards=[0,4],mode="concurrent")])["rows"][0]
        self.assertEqual(row["total_GBs"],4.125)
        self.assertNotEqual(row["total_GBs"],row["card0_GBs"]+row["card4_GBs"])

    def test_different_control_dimensions_never_merge(self):
        for name,value in (("mib",2),("iters",4),("warmup",0),("repeats",5),("backend","acl"),
                           ("cpu_node",3),("memory_node",8),("event_timing",True),("purpose","control")):
            with self.subTest(name=name):
                first=result(0);second=result(4,**{name:value})
                self.assertEqual(len(tables.build_tables(topology(),[first,second])["rows"]),2)
        first=result(0);second=result(4)
        first["software_context"]={"status":"recorded","fingerprint":"invented-a"}
        second["software_context"]={"status":"recorded","fingerprint":"invented-b"}
        self.assertEqual(len(tables.build_tables(topology(),[first,second])["rows"]),2)

    def test_recorded_protocol_and_versions_are_control_dimensions(self):
        for changed in ({"protocol":"different-fixture"},{"version":"different-invented-version"}):
            with self.subTest(changed=changed),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);first=result(0);second=result(4)
                raw_files(root,first);raw_files(root,second,**changed)
                self.assertEqual(len(tables.build_tables(topology(),[first,second],out=root)["rows"]),2)

    def test_solo_different_recorded_governors_do_not_merge(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);first=result(0);second=result(4)
            raw_files(root,first,policy=dict(policies={"fixture-policy":"powersave"},performance_verified=False))
            raw_files(root,second,policy=dict(policies={"fixture-policy":"schedutil"},performance_verified=False))
            data=tables.build_tables(topology(),[first,second],out=root)
            self.assertEqual(len(data["rows"]),2)
            self.assertEqual({r["CPU_performance"] for r in data["rows"]},{"not_verified"})
            # Timestamps and requested policy modes do not change observation.
            raw_files(root,second,policy=dict(policies={"fixture-policy":"powersave"},performance_verified=False,
                                             mode="record",snapshot_time="different"))
            self.assertEqual(len(tables.build_tables(topology(),[first,second],out=root)["rows"]),1)

    def test_repeated_same_rank_case_is_not_overwritten_or_averaged(self):
        first=result(0);second=copy.deepcopy(first);second["case"]["id"]="fixture-retest"
        second["summary"]["card_GBs"]["0"]=7.5
        data=tables.build_tables(topology(),[first,second,result(4)])
        self.assertEqual(len(data["rows"]),2)
        self.assertEqual([r["card0_GBs"] for r in data["rows"]],[2.5,7.5])
        self.assertEqual(len(data["detail_rows"]),3)

    def test_failed_and_unvalidated_rates_stay_blank_and_detail_status_is_retained(self):
        failed=result(4,status="failed")
        data=tables.build_tables(topology(),[result(0),failed])
        self.assertEqual(data["rows"][0]["status"],"partial")
        self.assertIsNone(data["rows"][0]["card4_GBs"])
        self.assertIsNone(data["rows"][0]["total_measured_bytes"])
        self.assertEqual(data["detail_rows"][1]["status"],"failed")
        invalid=result(0);invalid["summary"]["verified"]=False
        detail=tables.build_tables(topology(),[invalid])["detail_rows"][0]
        self.assertEqual(detail["status"],"unvalidated")
        self.assertIsNone(detail["GBs"])

    def test_mixed_directions_and_duplex_amount_are_explicit(self):
        mixed=result(cards=[0,4],mode="concurrent",direction="HD")
        mixed["case"]["directions"]["4"]="D2H"
        data=tables.build_tables(topology(),[mixed]);row=data["rows"][0]
        self.assertEqual(row["direction"],"card0:H2D+D2H;card4:D2H")
        self.assertIsNone(row["bytes_per_rank_per_repeat"])
        self.assertEqual(row["total_bytes_per_repeat"],6*(1<<20))
        self.assertEqual(data["detail_rows"][0]["direction"],"H2D+D2H")
        self.assertEqual(data["detail_rows"][0]["requested_bytes"],12*(1<<20))

    def test_cpu_performance_requires_receipt_observation_not_request_flag(self):
        row=result(0);row["case"]["performance"]="require"
        self.assertIsNone(tables.build_tables(topology(),[row])["rows"][0]["CPU_performance"])
        policy=dict(mode="record",policies={"invented-policy":"performance"},performance_verified=True)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);raw_files(root,row,policy=policy)
            data=tables.build_tables(topology(),[row],out=root)
            self.assertEqual(data["rows"][0]["CPU_performance"],"verified")
            self.assertEqual(data["rows"][0]["CPU_performance_evidence"],row["receipt_path"])
            self.assertEqual(data["detail_rows"][0]["bytes_source"],"derived_from_validated_samples")
            policy["policies"]={};raw_files(root,row,policy=policy)
            self.assertIsNone(tables.build_tables(topology(),[row],out=root)["rows"][0]["CPU_performance"])

    def test_raw_case_byte_conflict_is_not_reported_as_measured_amount(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);row=result();raw_files(root,row,sample_bytes=7)
            data=tables.build_tables(topology(),[row],out=root)
            self.assertIsNone(data["rows"][0]["total_measured_bytes"])
            self.assertIn("mismatch",data["detail_rows"][0]["bytes_source"])

    def test_mapping_is_separate_and_unproven_io_candidates_do_not_become_unit_ids(self):
        data=tables.build_tables(topology(),[result()])
        first,second,third=data["device_rows"]
        self.assertEqual(first["physical_id"],30)
        self.assertEqual(first["cpu_socket"],3)
        self.assertEqual(first["root_port_bdf"],"f123:10:01.0")
        self.assertEqual(first["io_unit"],"IIO 5")
        self.assertIsNone(second["io_unit"])
        self.assertIn("unit_candidates",second["io_unit_candidates"])
        self.assertIsNone(third["numa_node"])
        self.assertFalse(any("BDF" in key or key.lower()=="bdf" for key in data["fields"]))

    def test_fleet_has_rank_union_but_keeps_each_host_total_separate(self):
        first=topology("invented-a");second=topology("invented-b");second.pop("machine_ip")
        data=tables.build_fleet_tables([
            dict(host_id="a",topology=first,results=[result(cards=[0,4],mode="concurrent")]),
            dict(host_id="b",topology=second,results=[result(11,cards=[11],mode="concurrent")])])
        self.assertEqual(len(data["rows"]),2)
        self.assertEqual([r["total_GBs"] for r in data["rows"]],[4.125,4.125])
        self.assertIsNone(data["rows"][1]["machine_ip"])
        self.assertIn("card11_GBs",data["fields"])
        self.assertNotIn("fleet_total_GBs",data["fields"])

    def test_main_csv_matches_reference_columns_and_details_retain_other_facts(self):
        top=topology("=host-formula");row=result();row["case"]["id"]="@source-formula"
        data=tables.build_tables(top,[row])
        expected=["machine_ip","hostname","mode","direction","total_GBs","card0_GBs","card4_GBs","card11_GBs",
                  "memory","buffer_MiB","iters","warmup","repeats","selected_cards","CPU_performance",
                  "CPU_performance_evidence","source_cases"]
        self.assertEqual(data["fields"],expected)
        with tempfile.TemporaryDirectory() as directory:
            paths=tables.write_tables(directory,data)
            self.assertTrue(all(p.is_file() for p in paths.values()))
            with paths["dma_bandwidth_csv"].open(newline="") as stream:
                reader=csv.DictReader(stream);exported=list(reader)
                self.assertEqual(reader.fieldnames,expected)
            self.assertEqual(exported[0]["hostname"],"'=host-formula")
            self.assertEqual(exported[0]["source_cases"],"'@source-formula")
            self.assertEqual(exported[0]["card4_GBs"],"")
            self.assertEqual(exported[0]["total_GBs"],"")
            metadata=json.loads(paths["bandwidth_table_metadata"].read_text())
            self.assertEqual(metadata["rows"][0]["total_measured_bytes"],6*(1<<20))
            self.assertIn("status",paths["bandwidth_details_csv"].read_text().splitlines()[0])

    def test_repeated_host_fleet_rows_have_distinct_detail_anchors_and_prefixed_evidence(self):
        row=result()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);raw_files(root,row,policy=dict(policies={"invented-policy":"performance"},performance_verified=True))
            run=dict(host_id="same-invented-host",topology=topology(),results=[row],out=root,path_prefix="hosts/fixture")
            data=tables.build_fleet_tables([run,run])
            self.assertNotEqual(data["rows"][0]["row_id"],data["rows"][1]["row_id"])
            for detail in data["detail_rows"]:
                self.assertTrue(detail["raw_path"].startswith("hosts/fixture/"))
                self.assertTrue(detail["CPU_performance_evidence"].startswith("hosts/fixture/"))
            self.assertEqual([r["row_id"] for r in data["rows"]],[d["row_id"] for d in data["detail_rows"]])

    def test_synthetic_math_stays_explicitly_non_measured(self):
        row=result();row.update(status="synthetic",measurement_kind="synthetic_fixture")
        row["summary"].update(verified=False,arithmetic_verified=True,measurement_kind="synthetic_fixture")
        data=tables.build_tables(topology(),[row])
        self.assertEqual(data["rows"][0]["status"],"synthetic")
        self.assertFalse(data["rows"][0]["validated"])
        self.assertEqual(data["rows"][0]["measurement_kind"],"synthetic_fixture")
        self.assertEqual(data["rows"][0]["card0_GBs"],2.5)
        self.assertIsNone(data["rows"][0]["total_measured_bytes"])
        self.assertEqual(data["detail_rows"][0]["bytes_source"],"requested_from_synthetic_case")


    def test_large_pmu_receipt_preserves_policy_and_comparable_solo_grouping(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);first=result(0);second=result(4)
            policy=dict(policies={"invented-policy":"performance"},performance_verified=True)
            raw_files(root,first,policy=policy);raw_files(root,second,policy=policy)
            path=root/second["receipt_path"]
            receipt=json.loads(path.read_text())
            receipt["pmu"]={"opaque_fixture_intervals":"x"*(2*1024*1024)}
            path.write_text(json.dumps(receipt))
            self.assertGreater(path.stat().st_size,2*1024*1024)
            before=path.read_bytes()
            data=tables.build_tables(topology(),[first,second],out=root)
            self.assertEqual(len(data["rows"]),1)
            self.assertEqual(data["rows"][0]["CPU_performance"],"verified")
            self.assertEqual(data["rows"][0]["selected_cards"],"0;4")
            self.assertEqual(path.read_bytes(),before)


if __name__ == "__main__":
    unittest.main()
