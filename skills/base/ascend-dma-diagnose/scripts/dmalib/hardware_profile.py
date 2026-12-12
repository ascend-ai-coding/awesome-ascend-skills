"""Keep measured context, supplied specifications and missing facts distinguishable.

Profiles supplement a collection. They never rewrite topology or its evidence.
Only an explicit local JSON document is read; source strings are display text.
"""
import copy
import datetime as dt
import html
import ipaddress
import json
import math
from pathlib import Path
import re

from .topology import link_ceiling_gbs
from .util import atomic_json, digest

MAX_PROFILE_BYTES = 1024 * 1024
SOURCE_TYPES = {"official", "measured", "derived", "inferred", "unknown"}

# Stable identifiers are the public input contract. Missing categories remain
# visible rather than silently disappearing from a report.
SECTIONS = (
    ("identity", "本轮对象与范围", (
        ("machine_name", "采集对象", None),
        ("cpu_model", "CPU 型号", None), ("cpu_vendor", "CPU 厂商", None),
        ("cpu_architecture", "CPU 架构", None), ("cpu_sockets", "CPU 插槽数", "个"),
        ("logical_cpu_count", "已采集逻辑 CPU 数", "个"),
        ("logical_npu_count", "已采集逻辑 NPU 条目数", "个"),
        ("npu_models", "NPU 型号", None), ("form_factor", "整机形态", None),
    )),
    ("host", "主机内存、NUMA 与策略", (
        ("numa_mapping", "NUMA 与 CPU 亲和性", None),
        ("os_memory_kib", "已采集 NUMA 节点的 OS 可见内存", "KiB"),
        ("ddr_rate", "DDR 数据率", "MT/s"), ("dimm_capacity", "DIMM 容量", "GiB"),
        ("dimm_population", "DIMM 数量与插槽分布", None),
        ("memory_channels", "内存通道配置", None), ("nps_configuration", "NPS 配置", None),
        ("cpu_performance_policy", "CPU 性能策略", None),
        ("bios_performance_policy", "BIOS 性能策略", None),
        ("cpu_interconnect", "CPU 间互联", None),
        ("cpu_interconnect_bandwidth", "CPU 间互联带宽", "GB/s"),
    )),
    ("npu", "NPU 规格与芯片结构", (
        ("compute_mxfp4", "MXFP4 算力", "TFLOPS"), ("compute_fp8", "FP8 算力", "TFLOPS"),
        ("compute_int8", "INT8 算力", "TOPS"), ("compute_bf16", "BF16 算力", "TFLOPS"),
        ("compute_fp16", "FP16 算力", "TFLOPS"), ("compute_tf32", "TF32 算力", "TFLOPS"),
        ("npu_memory_capacity", "单个 NPU 的设备内存容量", "GiB"),
        ("npu_memory_bandwidth", "单个 NPU 的设备内存带宽", "GB/s"),
        ("die_architecture", "芯片与 Die 结构", None),
        ("cache_configuration", "缓存层次与容量", None),
        ("scheduling", "计算与调度单元", None), ("auxiliary_cpu", "片上辅助 CPU", None),
    )),
    ("host_io", "主机与设备的可观测 I/O", (
        ("host_pcie_capability", "CPU PCIe 能力", None),
        ("pcie_links", "NPU 端点 PCIe 协商状态与能力", "GT/s / lanes"),
        ("pcie_encoded_ceiling", "NPU 端点链路编码后单向上限", "GB/s"),
        ("device_affinity", "逻辑卡、BDF 与主机亲和性", None),
        ("io_mapping", "CPU I/O 单元映射", None),
        ("nic_inventory", "PCIe 网卡与接口", None), ("nvme_inventory", "NVMe 设备", None),
    )),
    ("fabric", "互联、扩展与可靠性", (
        ("peer_protocol", "NPU 互联协议", None), ("peer_topology", "NPU 互联拓扑", None),
        ("peer_ports", "NPU 互联端口与通道", None), ("npu_io_peak", "NPU I/O 规格带宽", "GB/s"),
        ("external_fabric", "跨节点互联", None),
        ("external_fabric_bandwidth", "跨节点互联带宽", "GB/s"),
        ("network_interface", "对外网络接口规格", None),
        ("expansion_topology", "节点与集群扩展方式", None),
        ("expansion_scale", "扩展规模与限制", None), ("reliability", "RAS 与可靠性", None),
        ("communication_offload", "通信卸载能力", None),
        ("thermal_power", "散热与功耗规格", None),
    )),
    ("aggregate", "节点汇总规格", (
        ("node_compute", "节点算力汇总", "TFLOPS / TOPS"),
        ("node_memory_capacity", "节点设备内存容量汇总", "GiB"),
        ("node_memory_bandwidth", "节点设备内存带宽汇总", "GB/s"),
        ("node_interconnect_bandwidth", "节点互联带宽汇总", "GB/s"),
    )),
)
FIELD_SPECS = {key: (section, label, unit) for section, _, fields in SECTIONS
               for key, label, unit in fields}
BANDWIDTH_FIELDS = {key for key in FIELD_SPECS if "bandwidth" in key} | {
    "npu_io_peak", "pcie_encoded_ceiling"}


def _text(value, name, required=False, limit=4096):
    if value is None and not required:
        return None
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError(name + " must be a bounded string")
    if any(ord(ch) < 32 and ch not in "\n\t" for ch in value):
        raise ValueError(name + " contains control characters")
    if required and not value.strip():
        raise ValueError(name + " is required")
    return value


def _json_value(value, depth=0):
    if depth > 12:
        raise ValueError("profile value is too deeply nested")
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("profile value must be finite")
        return value
    if isinstance(value, str):
        return _text(value, "value", limit=16384)
    if isinstance(value, list) and len(value) <= 1024:
        return [_json_value(item, depth + 1) for item in value]
    if isinstance(value, dict) and len(value) <= 1024:
        return {_text(key, "value key", required=True, limit=128): _json_value(item, depth + 1)
                for key, item in value.items()}
    raise ValueError("profile value must be bounded JSON data")


def _date(value):
    value = _text(value, "source_date", required=True, limit=64)
    try:
        dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("source_date must be an ISO date or timestamp") from exc
    return value


def _validate_supplied(supplied, topology):
    if supplied is None:
        return {"schema_version": "1.0", "fields": {}}
    if not isinstance(supplied, dict):
        raise ValueError("hardware profile must be a JSON object")
    if set(supplied) - {"schema_version", "host", "machine_ip", "fields", "notice"}:
        raise ValueError("unsupported hardware profile top-level field")
    if supplied.get("schema_version", "1.0") != "1.0":
        raise ValueError("unsupported hardware profile schema_version")
    result = {"schema_version": "1.0", "fields": {}}
    if "host" in supplied:
        host = _text(supplied["host"], "host", required=True, limit=255)
        if host != topology.get("host"):
            raise ValueError("hardware profile host does not match collected topology host")
        result["host"] = host
    if "machine_ip" in supplied:
        try:
            if not isinstance(supplied["machine_ip"], str):
                raise ValueError("IP must be a literal string")
            result["machine_ip"] = str(ipaddress.ip_address(supplied["machine_ip"]))
        except (ValueError, TypeError) as exc:
            raise ValueError("machine_ip must be an explicit IPv4 or IPv6 address; DNS is not used") from exc
    if "notice" in supplied:
        result["notice"] = _text(supplied["notice"], "notice", limit=4096)
    fields = supplied.get("fields", {})
    if not isinstance(fields, dict) or len(fields) > 256:
        raise ValueError("fields must be a bounded JSON object")
    allowed = {"value", "unit", "source_type", "source", "source_date", "scope", "method",
               "direction", "label", "evidence_refs"}
    for key, item in fields.items():
        if (not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,79}", key)
                or (key not in FIELD_SPECS and not key.startswith("custom."))):
            raise ValueError("unknown hardware field id; custom fields must use custom. prefix")
        if not isinstance(item, dict) or set(item) - allowed:
            raise ValueError(key + ": unsupported field metadata")
        kind = item.get("source_type", "unknown")
        if not isinstance(kind, str) or kind not in SOURCE_TYPES:
            raise ValueError(key + ": unsupported source_type")
        value = _json_value(item.get("value"))
        if kind == "unknown" and value is not None:
            raise ValueError(key + ": unknown source_type requires null value")
        required = value is not None
        unit = _text(item.get("unit"), key + ".unit", required=isinstance(value, (int, float))
                     and not isinstance(value, bool), limit=256)
        source = _text(item.get("source"), key + ".source", required=required)
        if source and re.match(r"\s*(javascript|data|vbscript):", source, re.I):
            raise ValueError(key + ": source must be display text or a document reference")
        source_date = _date(item.get("source_date")) if required else item.get("source_date")
        if source_date is not None:
            source_date = _date(source_date)
        scope = _text(item.get("scope"), key + ".scope", required=required)
        method = _text(item.get("method"), key + ".method", required=required and kind == "derived")
        direction = _text(item.get("direction"), key + ".direction",
                          required=required and key in BANDWIDTH_FIELDS, limit=1024)
        label = _text(item.get("label"), key + ".label", limit=512)
        refs = item.get("evidence_refs", [])
        if not isinstance(refs, list) or len(refs) > 128:
            raise ValueError(key + ": evidence_refs must be a bounded list")
        refs = [_text(ref, key + ".evidence_refs", required=True, limit=1024) for ref in refs]
        result["fields"][key] = dict(value=value, unit=unit, source_type=kind, source=source,
                                    source_date=source_date, scope=scope, method=method,
                                    direction=direction, label=label, evidence_refs=refs)
    return result


def load_profile(path, topology):
    """Read one explicit JSON file without following source URLs or includes."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size > MAX_PROFILE_BYTES:
        raise ValueError("hardware profile must be a local file no larger than 1 MiB")
    with path.open("rb") as stream:
        raw = stream.read(MAX_PROFILE_BYTES + 1)
    if len(raw) > MAX_PROFILE_BYTES:
        raise ValueError("hardware profile exceeds 1 MiB")

    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate hardware profile JSON key: " + key)
            obj[key] = value
        return obj

    def constant(value):
        raise ValueError("non-finite hardware profile JSON number: " + value)

    try:
        supplied = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("hardware profile is not valid bounded UTF-8 JSON") from exc
    return _validate_supplied(supplied, topology)


def build_profile(topology, supplied=None):
    """Build a provenance-labelled view without changing the collected object."""
    supplied = _validate_supplied(supplied, topology)
    synthetic = topology.get("provenance", {}).get("data_origin") == "synthetic"
    profile = dict(schema_version="1.0", host=topology.get("host"),
                   machine_ip=supplied.get("machine_ip"), collected_at=topology.get("collected_at"),
                   topology_sha256=digest(topology),
                   data_origin="synthetic" if synthetic else "recorded_topology",
                   sections=[], sources=[], warnings=[])
    lookup = {}
    for section, title, specs in SECTIONS:
        rows = []
        for key, label, unit in specs:
            row = dict(id=key, label=label, value=None, unit=unit, provenance="unknown", status="unknown",
                       source=None, source_date=None, scope="未采集或未提供可核验资料", method=None,
                       direction=None, evidence_refs=[])
            rows.append(row)
            lookup[key] = row
        profile["sections"].append(dict(id=section, title=title, fields=rows))

    def observed(key, value, source, kind="measured", scope="本次已归档采集", method=None,
                 direction=None, refs=()):
        if value is None or value == [] or value == {} or value == "":
            return
        lookup[key].update(value=copy.deepcopy(value), provenance="synthetic_fixture" if synthetic else kind,
                           status="synthetic_fixture" if synthetic else "recorded", source=source,
                           source_date=topology.get("collected_at"), scope=scope, method=method,
                           direction=direction, evidence_refs=list(refs))

    cpu = topology.get("cpu") or {}
    observed("machine_name", topology.get("host"), "topology.json#/host")
    for field, cpu_key in (("cpu_model", "model_name"), ("cpu_vendor", "vendor"),
                           ("cpu_architecture", "architecture"), ("cpu_sockets", "sockets")):
        observed(field, cpu.get(cpu_key), "topology.json#/cpu/" + cpu_key, refs=cpu.get("evidence_refs", []))
    logical_cpus = cpu.get("logical_cpu_sockets") or {}
    if logical_cpus:
        observed("logical_cpu_count", len(logical_cpus), "topology.json#/cpu/logical_cpu_sockets", "derived",
                 scope="已采集逻辑 CPU 编号数；不是物理核心数", method="count(logical_cpu_sockets keys)")
    inventory = topology.get("npu_devices") or []
    devices = topology.get("devices") or {}
    if inventory:
        observed("logical_npu_count", len(inventory), "topology.json#/npu_devices", "derived",
                 scope="逻辑设备清单条目数；不是物理板卡数，也不是本轮选卡数", method="count(npu_devices)")
    models = sorted({str(npu.get("name") or devices.get(npu.get("bdf"), {}).get("name"))
                     for npu in inventory if npu.get("name") or devices.get(npu.get("bdf"), {}).get("name")})
    observed("npu_models", models, "topology.json#/npu_devices; topology.json#/devices", "derived",
             method="unique names from inventory and associated PCI functions")
    numa = topology.get("numa_nodes") or []
    observed("numa_mapping", [{key: node.get(key) for key in ("id", "socket", "cpus", "memory_total_kib")}
                              for node in numa], "topology.json#/numa_nodes")
    if numa and all(isinstance(node.get("memory_total_kib"), int) and node["memory_total_kib"] >= 0
                    for node in numa):
        observed("os_memory_kib", sum(node["memory_total_kib"] for node in numa),
                 "topology.json#/numa_nodes", "derived", scope="已采集节点的 OS 可见内存；不是安装 DIMM 总容量",
                 method="sum(memory_total_kib) only when every collected node has a value")
    links, ceilings, affinities = [], [], []
    for npu in inventory:
        bdf = npu.get("bdf")
        device = devices.get(bdf, {})
        link = device.get("link") or {}
        if any(link.get(key) is not None for key in ("current_speed_gt_s", "current_width", "max_speed_gt_s", "max_width")):
            links.append(dict(bdf=bdf, **{key: link.get(key) for key in
                                        ("current_speed_gt_s", "current_width", "max_speed_gt_s", "max_width")}))
        ceiling = link_ceiling_gbs(link.get("current_speed_gt_s"), link.get("current_width"))
        if ceiling is not None:
            ceilings.append(dict(bdf=bdf, encoded_one_way_GBs=ceiling))
        affinities.append(dict(logical_id=npu.get("logical_id"), physical_id=npu.get("physical_id"), bdf=bdf,
                               mapping_verified=npu.get("mapping_verified"), root_bus=device.get("root_bus"),
                               root_port_bdf=device.get("root_port_bdf"), cpu_socket=device.get("cpu_socket"),
                               numa_node=device.get("numa_node")))
    observed("pcie_links", links, "topology.json#/devices/*/link")
    observed("pcie_encoded_ceiling", ceilings, "topology.json#/devices/*/link", "derived",
             scope="端点链路的编码后单向容量；未扣 TLP 等开销，不能代表实测 DMA 或共享路径上限",
             method="link_ceiling_gbs(current_speed_gt_s, current_width)", direction="one_way")
    observed("device_affinity", affinities, "topology.json#/npu_devices; topology.json#/devices", "derived",
             scope="逻辑编号与已归档 PCI 路径的关联；不是未观测的芯片内部连线证明", method="join inventory BDF to PCI function")
    observed("io_mapping", topology.get("io_mapping"), "topology.json#/io_mapping", "derived",
             scope="保留映射条目的 source/confidence/candidates；候选或未知归属不是已确认 I/O 连接",
             method="Use archived model-gated mapping records without upgrading their confidence")
    for kind, key, extra in (("nic", "nic_inventory", "interfaces"), ("nvme", "nvme_inventory", "nvme")):
        observed(key, [dict(bdf=bdf, name=device.get("name"), **{extra: device.get(extra, [])})
                       for bdf, device in sorted(devices.items()) if device.get("kind") == kind],
                 "topology.json#/devices")

    additional = []
    for key, entry in supplied["fields"].items():
        normalized = {k: copy.deepcopy(v) for k, v in entry.items() if k != "source_type"}
        normalized.update(id=key, label=entry.get("label") or FIELD_SPECS.get(key, (None, key, None))[1],
                          provenance=entry["source_type"], status="unknown" if entry["value"] is None else "provided")
        if normalized["unit"] is None and key in FIELD_SPECS:
            normalized["unit"] = FIELD_SPECS[key][2]
        if key not in lookup:
            additional.append(normalized)
        elif lookup[key]["value"] is None:
            lookup[key].update(normalized)
        else:
            lookup[key]["provided_reference"] = normalized
            if lookup[key]["value"] != normalized["value"]:
                profile["warnings"].append(key + ": supplied reference differs from collected context; collected value retained")
    if additional:
        profile["sections"].append(dict(id="additional", title="补充资料", fields=additional))
    if supplied["fields"]:
        profile["warnings"].append("Supplied specifications are labelled references, not independently verified measurements.")
    if synthetic:
        profile["warnings"].append("Synthetic fixture context is for demonstration and is not hardware evidence.")
    if any(row["value"] is None for section in profile["sections"] for row in section["fields"]):
        profile["warnings"].append("Unknown fields have no sufficient collected evidence or supplied specification; unknown does not mean zero or unsupported.")
    seen = set()
    for section in profile["sections"]:
        for row in section["fields"]:
            for reference in (row, row.get("provided_reference", {})):
                if reference.get("source"):
                    marker = (reference["source"], reference.get("source_date"), reference.get("provenance"))
                    if marker not in seen:
                        seen.add(marker)
                        profile["sources"].append(dict(zip(("source", "source_date", "provenance"), marker)))
    return profile


def _md(value):
    if value is None:
        return "—"
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return (html.escape(value).replace("\\", "\\\\").replace("|", "\\|")
            .replace("`", "\\`").replace("[", "\\[").replace("]", "\\]").replace("\n", "<br>"))


def write_profile(out, profile):
    """Write derived JSON/Markdown alongside, never into raw collection files."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out / "hardware-profile.json", out / "hardware-profile.md"
    atomic_json(json_path, profile)
    lines = ["# 硬件资料与采集上下文", "", "提供的规格资料不等于本轮独立验证；未知不表示为零或不支持。", "",
             "采集对象：" + _md(profile.get("host")), "", "明确提供的机器 IP：" + _md(profile.get("machine_ip")), ""]
    if profile.get("data_origin") == "synthetic":
        lines += ["**合成演示数据，不是硬件实测证据。**", ""]
    for section in profile["sections"]:
        lines += ["## " + _md(section["title"]), "", "| 项目 | 值 | 单位 | 状态 / 来源类型 | 口径与来源 |",
                  "| --- | --- | --- | --- | --- |"]
        for row in section["fields"]:
            for index, reference in enumerate((row, row.get("provided_reference"))):
                if reference is None:
                    continue
                context = "；".join(str(reference[key]) for key in
                                   ("scope", "direction", "source", "source_date", "method") if reference.get(key))
                label = row["label"] + ("（补充资料，未覆盖采集值）" if index else "")
                lines.append("| " + " | ".join(_md(value) for value in
                             (label, reference["value"], reference.get("unit"),
                              reference["status"] + " / " + reference["provenance"], context)) + " |")
        lines.append("")
    lines += ["## 数据限制", ""] + ["- " + _md(warning) for warning in profile["warnings"]] + [""]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"hardware_profile": json_path, "hardware_profile_markdown": md_path}
