"""Readable PCIe NIC/storage panels with complete observed ancestor chains.

Panels repeat CPU/root references to keep each path readable. A repeated
reference is the same recorded device, never an additional CPU or PCI function.
External network/UB cabling is outside this PCIe-only view unless collected by
a separate evidence source. No attachment is inferred from a reference image.
"""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET

from . import topology_drawing


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _digest(value):
    return sha256(_json(value).encode("utf-8")).hexdigest()


def _named_records(value):
    """Historical collectors stored bare names; missing facts stay unknown."""
    if not isinstance(value, (list, tuple)):
        return []
    return [dict(item) if isinstance(item, dict) else {"name": item}
            for item in value if isinstance(item, (dict, str))]


def _ancestry(bdf, devices):
    chain, seen, warnings = [], set(), []
    while bdf in devices and bdf not in seen:
        seen.add(bdf); chain.append(bdf)
        parent = devices[bdf].get("parent_bdf")
        if parent and parent not in devices:
            warnings.append(f"{bdf}：父节点 {parent} 缺失；不补画物理边")
        bdf = parent
    if bdf in seen:
        warnings.append("父节点证据存在循环；请检查原始 sysfs 路径")
    return list(reversed(chain)), warnings


def _socket(root, devices, roots):
    known = roots.get(root, {}).get("cpu_socket")
    if known is not None:
        return known
    recorded = {item.get("cpu_socket") for item in devices.values()
                if str(item.get("root_bus") or "unknown") == root and item.get("cpu_socket") is not None}
    return next(iter(recorded)) if len(recorded) == 1 else None


def plan_io(topology, *, max_endpoints=4):
    """Partition every NIC/NVMe function without merging endpoint identities.

    ``max_endpoints`` bounds each drawing's horizontal fanout. A multifunction
    endpoint may appear on successive pages, but every function retains its BDF
    and original parent. Returned ``topology`` values are isolated projections.
    """
    if type(max_endpoints) is not int or not 1 <= max_endpoints <= 16:
        raise ValueError("max_endpoints must be an integer from 1 to 16")
    devices = topology.get("devices") or {}
    roots = {str(item.get("root_bus")): item for item in topology.get("roots", [])}
    buckets, panels = defaultdict(list), []
    for bdf, item in devices.items():
        kind = item.get("kind")
        if kind in ("nic", "nvme"):
            buckets[(str(item.get("root_bus") or "unknown"), kind)].append(bdf)
    for (root, kind), bdfs in sorted(buckets.items()):
        bdfs.sort()
        chunks = [bdfs[i:i + max_endpoints] for i in range(0, len(bdfs), max_endpoints)]
        for index, endpoints in enumerate(chunks):
            included, paths, warnings = set(), {}, []
            for bdf in endpoints:
                chain, notes = _ancestry(bdf, devices)
                included.update(chain); paths[bdf] = chain; warnings.extend(notes)
            selected = {bdf: dict(devices[bdf]) for bdf in sorted(included)}
            actual_edges = sorted((item.get("parent_bdf"), bdf) for bdf, item in selected.items()
                                  if item.get("parent_bdf") in selected and item.get("parent_bdf") != bdf)
            socket = _socket(root, devices, roots)
            visible_roots = {str(item.get("root_bus") or "unknown") for item in selected.values()}
            selected_roots = [dict(roots.get(value, {"root_bus": value, "cpu_socket": None})) for value in sorted(visible_roots)]
            sockets = {item.get("cpu_socket") for item in selected_roots if item.get("cpu_socket") is not None}
            sockets.update(item.get("cpu_socket") for item in selected.values() if item.get("cpu_socket") is not None)
            if not sockets and socket is not None:
                sockets.add(socket)
            references = set()
            for item in selected.values():
                for record in [item] + _named_records(item.get("interfaces")) + _named_records(item.get("nvme")):
                    references.update(map(str, record.get("evidence_refs") or []))
            references = sorted(references)
            endpoint_information = {bdf: {key: devices[bdf].get(key) for key in ("kind", "name", "driver", "link", "interfaces", "nvme", "evidence_refs")}
                                    for bdf in endpoints}
            function_groups = defaultdict(list)
            for bdf in endpoints:
                function_groups[(bdf.rpartition(".")[0], devices[bdf].get("parent_bdf"))].append(bdf)
            function_groups = [dict(pci_device_address=key[0], parent_bdf=key[1], function_bdfs=values)
                               for key, values in sorted(function_groups.items(), key=lambda item: (item[0][0], str(item[0][1])))]
            projection = dict(topology, devices=selected, roots=selected_roots, npu_devices=[], interconnects=[],
                              numa_nodes=[dict(item) for item in topology.get("numa_nodes", []) if item.get("socket") in sockets],
                              io_mapping=[dict(item) for item in topology.get("io_mapping", []) if item.get("bdf") in included])
            title = f'{"NIC" if kind == "nic" else "NVMe"} PCIe 连接 · 根总线 {"未知" if root == "unknown" else root}'
            if len(chunks) > 1:
                title += f" · 第 {index + 1}/{len(chunks)} 页"
            ident = "io-" + _digest(dict(root_bus=root, kind=kind, bdfs=endpoints))[:16]
            panels.append(dict(id=ident, title=title, root_bus=root, socket=socket, kind=kind, bdfs=list(endpoints),
                               page=index + 1, page_count=len(chunks), included_pci_bdfs=sorted(included),
                               actual_parent_edges=actual_edges, endpoint_paths=paths, evidence_refs=references,
                               endpoint_information=endpoint_information,
                               pci_device_function_groups=function_groups,
                               source_projection_sha256=_digest(projection), parent_edges_sha256=_digest(actual_edges),
                               view_reference="不同面板中的 CPU、根总线与共享祖先引用同一批已记录设备；不可重复计数。",
                               warnings=sorted(set(warnings)), topology=projection))
    return panels


def _dot(panel):
    source, graph = topology_drawing.build_dot(panel["topology"], detailed=True)
    for row in graph["nodes"].values():
        if row.get("bdf") not in panel["bdfs"]:
            continue
        device = row["source_device"]
        old_label = row["label"]
        lines = [("PCIe " + line if line.startswith(("当前 ", "最大 ")) else line) for line in old_label.splitlines()]
        if device.get("kind") == "nic":
            lines.append("NIC 功能 · 不等于物理卡数")
            lines.append("网络端口 · 速率单独标注：")
            interfaces = _named_records(device.get("interfaces"))
            if not interfaces:
                lines.append("端口 / 速率：未知")
            for interface in interfaces:
                speed = interface.get("speed_mbps")
                rate = f"{speed:,} Mb/s" if type(speed) is int and speed > 0 else "速率未知"
                lines.append(topology_drawing._label_lines(str(interface.get("name") or "端口未知") + " · " + rate))
            lines.append(topology_drawing._label_lines("驱动 " + str(device.get("driver") or "未知")))
        elif device.get("kind") == "nvme":
            controllers = _named_records(device.get("nvme"))
            if not controllers:
                lines.append("NVMe 控制器 / 型号未知")
            for controller in controllers:
                lines.append(topology_drawing._label_lines("控制器 " + str(controller.get("name") or "未知")))
                lines.append(topology_drawing._label_lines("型号 " + str(controller.get("model") or "未知")))
        row["label"] = "\n".join(lines)
        source = source.replace("label=" + topology_drawing._quoted(old_label), "label=" + topology_drawing._quoted(row["label"]), 1)
    # Only the graph's first label is replaced; node labels remain generated
    # from their original PCI identities and validated current/max link state.
    label = (panel["title"] + "\n" + f'CPU 插槽 {panel["socket"] if panel["socket"] is not None else "未知"} · {len(panel["bdfs"])} 个端点功能'
             + "\nCPU / 根总线 / 共享桥：同一设备的视图引用"
             + "\n实线：已记录的 PCI 父子关系 · 点线：交换机内部连接"
             + "\n虚线：逻辑归属"
             + "\n功能分支不意味着独立物理链路"
             + "\n网络端口 Mb/s 与 PCIe 链路速率 / 通道数分开标注"
             + "\n外部网络 / UB 线缆：本 PCIe 视图未确证")
    origin = panel["topology"].get("provenance", {}).get("data_origin")
    if origin in ("synthetic", "synthetic_fixture"):
        label += "\n合成示例（非实测）"
    source = re.sub(r'\blabel="(?:\\.|[^"\\])*"', lambda _: "label=" + json.dumps(label, ensure_ascii=False), source, count=1)
    graph["data_origin"] = origin or "hardware_or_archive"
    return source, graph


def draw_io(topology, out, *, dot_executable=None, timeout=45, max_endpoints=4):
    """Write per-root/type DOT and optional Graphviz SVG, without probing hardware.

    All source NIC/NVMe functions occur in exactly one panel's ``bdfs`` list;
    ancestor references may repeat. Missing Graphviz retains every DOT source
    and returns ``unavailable``. Failed panels never claim an SVG output.
    """
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    devices = topology.get("devices") or {}
    source_hash = _digest(topology)
    executable = dot_executable or shutil.which("dot")
    result = dict(status="empty", renderer="graphviz-dot", source_topology_sha256=source_hash,
                  source_nic_bdfs=sorted(b for b, item in devices.items() if item.get("kind") == "nic"),
                  source_nvme_bdfs=sorted(b for b, item in devices.items() if item.get("kind") == "nvme"),
                  panels=[], max_endpoints=max_endpoints,
                  note="仅展示 PCIe 连接细节。重复出现的 CPU / 根总线 / 桥引用不增加设备数；不推测外部网络 / UB 路径。")
    for planned in plan_io(topology, max_endpoints=max_endpoints):
        source, graph = _dot(planned)
        panel = {key: value for key, value in planned.items() if key != "topology"}
        panel.update(status="unavailable", renderer="graphviz-dot", tool_path=str(executable) if executable else None,
                     source_topology_sha256=source_hash, dot_path=panel["id"] + ".dot", svg_path=None,
                     dot_sha256=sha256(source.encode("utf-8")).hexdigest())
        (out / panel["dot_path"]).write_text(source, encoding="utf-8")
        if executable:
            try:
                process = subprocess.run([str(executable), "-Tsvg"], input=source, capture_output=True, text=True,
                                         timeout=timeout, check=False)
                panel.update(returncode=process.returncode, stderr=process.stderr[-4000:])
                if process.returncode:
                    raise ValueError("Graphviz dot failed; inspect panel stderr")
                svg, geometry = topology_drawing._safe_svg(process.stdout, graph)
                root = ET.fromstring(svg)
                root.set("data-view", "io-panel"); root.set("data-panel-id", panel["id"])
                root.set("aria-label", panel["title"] + "；重复祖先引用同一批设备")
                metadata = ET.SubElement(root, "{" + topology_drawing.SVG_NS + "}metadata", {"id": "io-panel-evidence"})
                metadata.text = _json({key: panel[key] for key in ("id", "root_bus", "socket", "bdfs", "included_pci_bdfs", "actual_parent_edges",
                                                                 "endpoint_paths", "endpoint_information", "pci_device_function_groups", "evidence_refs", "source_projection_sha256", "parent_edges_sha256", "source_topology_sha256", "view_reference")})
                svg = ET.tostring(root, encoding="unicode")
                panel.update(geometry, status="complete", svg_path=panel["id"] + ".svg", svg_sha256=sha256(svg.encode("utf-8")).hexdigest())
                (out / panel["svg_path"]).write_text(svg, encoding="utf-8")
            except (OSError, subprocess.TimeoutExpired, ValueError, ET.ParseError) as exc:
                panel.update(status="failed", error=str(exc), failure_kind=type(exc).__name__)
        else:
            panel["error"] = "Graphviz dot was not found; this panel's DOT source is retained."
        result["panels"].append(panel)
    if result["panels"]:
        states = {panel["status"] for panel in result["panels"]}
        result["status"] = next(iter(states)) if len(states) == 1 else "partial"
    return result
