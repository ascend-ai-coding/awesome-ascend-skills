"""Supplied specifications cannot become observations or overwrite evidence."""
import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dmalib.hardware_profile import (  # noqa: E402
    FIELD_SPECS, MAX_PROFILE_BYTES, build_profile, load_profile, write_profile,
)


def topology():
    # Independent, invented fixture; not an anonymized production structure.
    bdf = "fabc:55:03.0"
    return dict(host="invented-host", collected_at="2031-02-03T04:05:06+00:00",
                cpu=dict(model_name="Imaginary Test CPU", vendor="InventedVendor", sockets=1,
                         architecture="fictional", logical_cpu_sockets={"2": 5, "8": 5}, evidence_refs=["cpu-log"]),
                numa_nodes=[dict(id=9, socket=5, cpus=[2, 8], memory_total_kib=4096)],
                npu_devices=[dict(logical_id=7, physical_id=11, bdf=bdf, mapping_verified=True)],
                devices={bdf: dict(name="Imaginary Accelerator", kind="npu", root_bus="fabc:50",
                                   cpu_socket=5, numa_node=9, root_port_bdf="fabc:50:07.0",
                                   link=dict(current_speed_gt_s=8, current_width=4, max_speed_gt_s=16, max_width=8)),
                         "fabc:55:05.0": dict(kind="nic", name="Imaginary NIC", interfaces=[dict(name="example-net")]),
                         "fabc:55:06.0": dict(kind="nvme", name="Imaginary storage", nvme=[dict(name="example-disk")])},
                io_mapping=[])


def rows(profile):
    return {row["id"]: row for section in profile["sections"] for row in section["fields"]}


def supplied_field(**extra):
    result = dict(value=17, unit="fictional-unit", source_type="official", source="Invented manual, revision B",
                  source_date="2031-01-15", scope="single invented chip")
    result.update(extra)
    return result


def test_missing_categories_stay_unknown_instead_of_disappearing():
    profile = build_profile({"host": "empty"})
    data = rows(profile)
    assert set(data) == set(FIELD_SPECS)
    assert {section["id"] for section in profile["sections"]} == {"identity", "host", "npu", "host_io", "fabric", "aggregate"}
    for key in ("compute_fp8", "npu_memory_capacity", "ddr_rate", "io_mapping", "peer_topology", "thermal_power", "node_compute"):
        assert data[key]["value"] is None
        assert data[key]["status"] == data[key]["provenance"] == "unknown"


def test_collected_context_has_scopes_and_endpoint_capacity_is_not_dma_limit():
    profile = build_profile(topology())
    data = rows(profile)
    assert data["cpu_model"]["value"] == "Imaginary Test CPU"
    assert data["cpu_model"]["evidence_refs"] == ["cpu-log"]
    assert data["logical_cpu_count"]["value"] == 2
    assert data["logical_npu_count"]["value"] == 1
    assert data["os_memory_kib"]["value"] == 4096
    assert data["pcie_encoded_ceiling"]["value"][0]["encoded_one_way_GBs"] == pytest.approx(8 * 4 * 128 / 130 / 8)
    assert data["pcie_encoded_ceiling"]["direction"] == "one_way"
    assert "DMA" in data["pcie_encoded_ceiling"]["scope"]
    assert data["pcie_encoded_ceiling"]["provenance"] == "derived"
    assert data["nic_inventory"]["value"][0]["interfaces"][0]["name"] == "example-net"
    assert data["nvme_inventory"]["value"][0]["nvme"][0]["name"] == "example-disk"
    assert data["io_mapping"]["value"] is None


def test_incomplete_numa_memory_or_endpoint_link_does_not_become_measured_value():
    topo = topology()
    topo["numa_nodes"].append(dict(id=13, memory_total_kib=None))
    topo["devices"]["fabc:55:03.0"]["link"] = {}
    data = rows(build_profile(topo))
    assert data["os_memory_kib"]["value"] is None
    assert data["pcie_links"]["value"] is None
    assert data["pcie_encoded_ceiling"]["value"] is None


def test_io_mapping_retains_uncertainty_instead_of_claiming_measured_assignment():
    topo = topology()
    topo["io_mapping"] = [dict(bdf="fabc:55:03.0", unit_id=None, candidates=[3, 12], confidence="unknown")]
    row = rows(build_profile(topo))["io_mapping"]
    assert row["provenance"] == "derived"
    assert row["value"][0]["confidence"] == "unknown"
    assert row["value"][0]["unit_id"] is None
    assert row["value"][0]["candidates"] == [3, 12]


def test_supplied_specs_remain_references_and_do_not_invent_node_peak():
    supplied = dict(host="invented-host", machine_ip="2001:db8::c", fields={
        "compute_fp8": supplied_field(), "npu_memory_capacity": supplied_field(value=23, unit="GiB"),
        "npu_memory_bandwidth": supplied_field(value=31, unit="GB/s", direction="aggregate; read+write not specified"),
        "custom.packet_engine": supplied_field(value="invented capability", unit=None),
    })
    data = rows(build_profile(topology(), supplied))
    assert data["compute_fp8"]["status"] == "provided"
    assert data["compute_fp8"]["provenance"] == "official"
    assert data["custom.packet_engine"]["value"] == "invented capability"
    assert data["node_compute"]["value"] is None
    assert data["node_memory_capacity"]["value"] is None
    assert data["node_memory_bandwidth"]["value"] is None
    assert not any(row["status"] == "confirmed" for row in data.values())


def test_conflict_preserves_collection_and_inputs_are_unchanged():
    topo = topology()
    supplied = dict(fields={"cpu_model": supplied_field(value="Conflicting specification", unit=None)})
    original_topo, original_supplied = copy.deepcopy(topo), copy.deepcopy(supplied)
    profile = build_profile(topo, supplied)
    row = rows(profile)["cpu_model"]
    assert row["value"] == "Imaginary Test CPU"
    assert row["provided_reference"]["value"] == "Conflicting specification"
    assert any("cpu_model" in warning for warning in profile["warnings"])
    assert topo == original_topo
    assert supplied == original_supplied


def test_synthetic_context_cannot_claim_measured_hardware():
    topo = topology()
    topo["provenance"] = dict(data_origin="synthetic")
    profile = build_profile(topo)
    assert profile["data_origin"] == "synthetic"
    for row in rows(profile).values():
        assert row["provenance"] in {"synthetic_fixture", "unknown"}
        assert row["status"] in {"synthetic_fixture", "unknown"}


@pytest.mark.parametrize("changes", [
    {"source_type": "confirmed"}, {"source_type": []}, {"source_type": "unknown"},
    {"source": None}, {"source_date": None}, {"source_date": "yesterday"},
    {"scope": None}, {"unit": None}, {"value": float("nan")},
    {"value": float("inf")}, {"source_type": "derived", "method": None},
    {"source": "  javascript:alert(1)"}, {"unexpected": "ignore validation"},
])
def test_invalid_specification_metadata_is_rejected(changes):
    with pytest.raises(ValueError):
        build_profile(topology(), dict(fields={"compute_fp8": supplied_field(**changes)}))


def test_bandwidth_requires_explicit_direction_but_units_are_not_silently_converted():
    with pytest.raises(ValueError, match="direction"):
        build_profile(topology(), dict(fields={"external_fabric_bandwidth": supplied_field()}))
    data = rows(build_profile(topology(), dict(fields={"external_fabric_bandwidth":
                supplied_field(unit="Gbit/s", direction="one_way; quoted line rate")})))
    assert data["external_fabric_bandwidth"]["unit"] == "Gbit/s"


@pytest.mark.parametrize("metadata", [
    {"host": "different-host"}, {"machine_ip": "example.invalid"}, {"machine_ip": 123},
    {"fields": {"invented_typo": supplied_field()}}, {"fetch_url": "https://example.invalid/private"},
])
def test_host_ip_and_explicit_field_boundaries(metadata):
    with pytest.raises(ValueError):
        build_profile(topology(), metadata)


def test_validated_source_can_be_archived_and_loaded_again(tmp_path):
    path = tmp_path / "source.json"
    path.write_text(json.dumps(dict(host="invented-host", machine_ip="192.0.2.19", fields={
        "compute_fp8": supplied_field(), "thermal_power": dict(value=None, source_type="unknown"),
    })), encoding="utf-8")
    normalized = load_profile(path, topology())
    path.write_text(json.dumps(normalized), encoding="utf-8")
    assert load_profile(path, topology()) == normalized
    assert rows(build_profile(topology(), normalized))["compute_fp8"]["value"] == 17


@pytest.mark.parametrize("raw", [
    '{"fields":{},"fields":{}}', '{"fields":{"compute_fp8":{"value":NaN}}}',
    '{"fields":', '[]',
])
def test_invalid_file_json_is_rejected(tmp_path, raw):
    path = tmp_path / "bad.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError):
        load_profile(path, topology())


def test_file_size_is_bounded(tmp_path):
    path = tmp_path / "oversized.json"
    path.write_bytes(b" " * (MAX_PROFILE_BYTES + 1))
    with pytest.raises(ValueError, match="1 MiB"):
        load_profile(path, topology())


def test_outputs_preserve_unknowns_and_escape_untrusted_text(tmp_path):
    profile = build_profile(topology(), dict(fields={"thermal_power": supplied_field(
        value="<script>bad()</script>|[run](x)\nnext", unit=None, source="<img src=x onerror=bad()>"),
    }))
    paths = write_profile(tmp_path, profile)
    assert json.loads(paths["hardware_profile"].read_text(encoding="utf-8")) == profile
    markdown = paths["hardware_profile_markdown"].read_text(encoding="utf-8")
    assert "<script>" not in markdown and "<img " not in markdown
    assert "&lt;script&gt;" in markdown and "\\|" in markdown and "\\[run\\]" in markdown
    assert "MXFP4" in markdown and "节点算力汇总" in markdown and "unknown" in markdown
