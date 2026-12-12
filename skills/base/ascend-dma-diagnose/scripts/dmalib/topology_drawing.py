"""Evidence-preserving, CPU-first machine drawing using Graphviz dot.

DOT is always written. An absent/failed renderer is reported explicitly and
never replaced with a picture that pretends to have been drawn by Graphviz.
The existing full PCI tree remains the exhaustive inventory view.
"""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata
import xml.etree.ElementTree as ET

from .layout import COLORS, ROLE_NAMES, link_text, node_id


SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)
KEY_KINDS = {"npu", "nic", "nvme"}
KNOWN_MAPPING = {"observed", "calibrated", "confirmed", "verified", "measured"}


def _id(prefix, value):
    return prefix + "-" + sha256(str(value).encode("utf-8")).hexdigest()[:16]


def _text(value, limit=180):
    value = "未知" if value is None else str(value)
    # Ordinary quoted DOT labels, never HTML labels or arbitrary attributes.
    value = "".join(c for c in value if ord(c) >= 32 or c in "\n\t")
    return value if len(value) <= limit else value[:limit - 1] + "…"


def _quoted(value):
    return json.dumps(_text(value, 4000), ensure_ascii=False)


def _attrs(values):
    return ", ".join(str(k) + "=" + _quoted(v) for k, v in values.items())


def _label_lines(value, width=32, lines=2):
    """Bound visible card width; complete facts stay in node metadata/tooltips."""
    value = " ".join(_text(value, 2000).split())
    result, current, used = [], "", 0
    for char in value:
        step = 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
        if used + step > width and current:
            result.append(current.rstrip()); current, used = "", 0
            if len(result) == lines:
                result[-1] = result[-1].rstrip()[:-1] + "…"
                return "\n".join(result)
        current += char; used += step
    if current:
        result.append(current.rstrip())
    return "\n".join(result)


def _known_unit(item):
    return (item.get("unit_id") is not None and item.get("confidence") in KNOWN_MAPPING
            and bool(item.get("evidence_refs")))


def _unit_label(item):
    kind = _text(item.get("unit_kind") or "I/O")
    if _known_unit(item):
        confidence = {"observed": "已观测", "calibrated": "已校准", "confirmed": "已确认",
                      "verified": "已核验", "measured": "已测量"}[item["confidence"]]
        return kind + " " + _text(item["unit_id"]) + " · " + confidence
    candidates = item.get("unit_candidates") or []
    suffix = "；候选 " + "/".join(map(str, candidates)) if candidates else ""
    return kind + " 未知" + suffix


def model(topology, *, detailed=False):
    """Build a diagram projection from actual parents, retaining all membership."""
    devices = {str(k): dict(v, bdf=str(k)) for k, v in topology.get("devices", {}).items()}
    roots = {str(r.get("root_bus")): dict(r) for r in topology.get("roots", [])}
    mappings, io = defaultdict(list), defaultdict(list)
    for row in topology.get("npu_devices", []):
        mappings[str(row.get("bdf"))].append(dict(row))
    for row in topology.get("io_mapping", []):
        io[str(row.get("bdf"))].append(dict(row))
    npus = {bdf for bdf, d in devices.items() if d.get("kind") == "npu"}
    # The machine view answers CPU-to-NPU questions. NIC/NVMe function fanout
    # belongs in a named inventory sidebar; the full tree/root views and the
    # optional detailed drawing retain their individual functions and parents.
    key = ({bdf for bdf, d in devices.items() if d.get("kind") in KEY_KINDS}
           if detailed or not npus else npus)
    included, warnings = set(key), []
    for start in sorted(key):
        bdf, trail = start, set()
        while bdf in devices and bdf not in trail:
            included.add(bdf)
            trail.add(bdf)
            parent = devices[bdf].get("parent_bdf")
            if parent and parent not in devices:
                warnings.append(f"{bdf}：父节点 {parent} 缺失；不补画物理边")
            bdf = parent
        if bdf in trail:
            warnings.append(f"{start}：父节点证据存在循环；请检查完整 PCI 树")
    # A machine without classified key endpoints still provides a useful tree.
    if not included:
        included = set(devices)
    parent_edges = sorted((devices[b].get("parent_bdf"), b) for b in included
                          if devices[b].get("parent_bdf") in included and devices[b].get("parent_bdf") != b)
    all_parent_edges = [(d.get("parent_bdf"), b) for b, d in devices.items()
                        if d.get("parent_bdf") in devices and d.get("parent_bdf") != b]
    depths = {}

    def depth(bdf, trail=None):
        trail = set() if trail is None else trail
        if bdf in depths:
            return depths[bdf]
        if bdf in trail:
            return 0
        parent = devices[bdf].get("parent_bdf")
        depths[bdf] = 1 + depth(parent, trail | {bdf}) if parent in included and parent != bdf else 0
        return depths[bdf]

    for bdf in sorted(included):
        depth(bdf)
    root_of = {b: str(d.get("root_bus") or "unknown") for b, d in devices.items()}
    for root in set(root_of.values()) | set(roots):
        roots.setdefault(root, dict(root_bus=root, cpu_socket=None))

    def socket_of(bdf):
        value = devices[bdf].get("cpu_socket")
        return value if value is not None else roots[root_of[bdf]].get("cpu_socket")

    def socket_of_root(root):
        explicit = roots[root].get("cpu_socket")
        if explicit is not None:
            return explicit
        values = {devices[b].get("cpu_socket") for b in devices if root_of[b] == root
                  and devices[b].get("cpu_socket") is not None}
        return next(iter(values)) if len(values) == 1 else None

    sockets = {socket_of_root(root) for root in roots}
    sockets |= {r.get("socket") for r in topology.get("numa_nodes", []) if r.get("socket") is not None}
    if not sockets:
        sockets = {None}
    nodes, contexts, layers = {}, [], defaultdict(list)

    def add(ident, kind, label, layer, **extra):
        nodes[ident] = dict(id=ident, kind=kind, label=label, layer=layer, **extra)
        layers[layer].append(ident)

    cpu_model = (topology.get("cpu") or {}).get("model_name") or "CPU 型号未知"
    for socket in sorted(sockets, key=lambda x: (x is None, str(x))):
        numa = [str(r.get("id")) for r in topology.get("numa_nodes", []) if r.get("socket") == socket]
        add(_id("cpu", socket), "cpu", "CPU 插槽 " + _text(socket) + "\n" + _label_lines(cpu_model)
            + "\nNUMA " + (", ".join(numa) or "未知"), 0, socket=socket, model_name=cpu_model)
    unit_nodes = {}
    for bdf in sorted(io):
        if bdf not in included:
            continue
        for item in io[bdf]:
            if not _known_unit(item):
                continue
            socket = item.get("socket")
            if socket is None and bdf in devices:
                socket = socket_of(bdf)
            unit_key = (socket, str(item.get("unit_kind") or "I/O"), str(item["unit_id"]))
            ident = _id("io", unit_key)
            if ident not in nodes:
                add(ident, "io", _unit_label(item) + "\nI/O 逻辑归属", 1,
                    socket=socket, unit_kind=unit_key[1], unit_id=item["unit_id"], evidence_refs=list(item["evidence_refs"]))
                cpu = _id("cpu", socket)
                if cpu in nodes:
                    contexts.append(dict(source=cpu, target=ident, label="I/O 归属", kind="context"))
            unit_nodes[unit_key] = ident
    visible_roots = set(roots) if detailed or not npus else {root_of[b] for b in included}
    for root in sorted(visible_roots):
        socket = socket_of_root(root)
        ident = _id("root", root)
        row_io = [v for b in devices if root_of[b] == root for v in io[b]]
        known = {(v.get("socket") if v.get("socket") is not None else socket,
                  str(v.get("unit_kind") or "I/O"), str(v.get("unit_id")))
                 for v in row_io if _known_unit(v)}
        io_lines = sorted({_unit_label(v) for v in row_io})
        add(ident, "root", "根总线 " + ("未知" if root == "unknown" else root) + "\n逻辑归属 · 非物理连线\n"
            + _label_lines("；".join(io_lines) or "I/O 单元未知"), 1, root_bus=root, socket=socket)
        # One endpoint calibration never proves the entire RootBus mapping.
        members = [b for b in included if root_of[b] == root]
        complete_unit = len(known) == 1 and bool(members) and all(
            any(_known_unit(v) for v in io[b]) for b in members)
        # This is explicitly logical context, never a fabricated CPU/PCI wire.
        parent = unit_nodes[next(iter(known))] if complete_unit and next(iter(known)) in unit_nodes else _id("cpu", socket)
        if parent in nodes:
            contexts.append(dict(source=parent, target=ident, label="根总线归属", kind="context"))
        if not complete_unit:
            assignments = set()
            for bdf in members:
                for item in io[bdf]:
                    if not _known_unit(item):
                        continue
                    unit_key = (item.get("socket") if item.get("socket") is not None else socket_of(bdf),
                                str(item.get("unit_kind") or "I/O"), str(item["unit_id"]))
                    if unit_key in unit_nodes:
                        assignments.add((unit_nodes[unit_key], node_id(bdf)))
            contexts.extend(dict(source=a, target=b, label="仅表 I/O 逻辑归属", kind="context")
                            for a, b in sorted(assignments))
    endpoint_layer = max((depths[b] for b in included), default=0) + 2
    for bdf in sorted(included):
        d = devices[bdf]
        kind = d.get("kind") or "other"
        role = ROLE_NAMES.get(d.get("role"), d.get("role") or "PCI 功能")
        ids = mappings[bdf]
        runtime_names = list(dict.fromkeys(v["name"] for v in ids if isinstance(v.get("name"), str) and v["name"].strip()))
        display_name = " / ".join(runtime_names) if kind == "npu" and runtime_names else d.get("name")
        kind_label = {"bridge": "PCIe 桥", "host": "主机", "other": "其他设备", "nvme": "NVMe"}.get(kind, kind.upper())
        short_role = {"root_port": "CPU 根端口", "switch_upstream": "PCIe 交换机上行端口", "switch_downstream": "PCIe 交换机下行端口"}.get(d.get("role"), kind_label + " · " + role)
        heading = ("NPU 逻辑编号 " + "/".join(_text(v.get("logical_id")) for v in ids)) if ids else short_role
        lines = [heading, bdf, _label_lines(display_name or "名称未知"),
                 "当前 " + link_text(d.get("link") or {}),
                 "最大 " + link_text(d.get("link") or {}, True),
                 "CPU 插槽 " + _text(socket_of(bdf)) + " · NUMA " + _text(d.get("numa_node"))]
        if ids:
            lines.append("物理编号 " + "/".join(_text(v.get("physical_id")) for v in ids)
                         + (" · 已核验映射" if all(v.get("mapping_verified") is True for v in ids) else " · 映射未核验"))
        if io[bdf]:
            lines.extend(_unit_label(v) for v in io[bdf])
        elif kind == "npu":
            lines.append("I/O 单元未知")
        layer = endpoint_layer if kind in KEY_KINDS else depths[bdf] + 2
        add(node_id(bdf), kind, "\n".join(lines), layer, bdf=bdf, socket=socket_of(bdf),
            root_bus=root_of[bdf], role=d.get("role"), mappings=ids, io_mapping=io[bdf],
            evidence_refs=list(d.get("evidence_refs") or []), source_device=d)
        if d.get("parent_bdf") not in included:
            contexts.append(dict(source=_id("root", root_of[bdf]), target=node_id(bdf),
                                 label="仅表归属", kind="context"))
    groups, inventory_paths = [], {}
    others = defaultdict(list)
    for bdf in set(devices) - included:
        others[root_of[bdf]].append(bdf)
    sidebars = defaultdict(list)
    for root, members in sorted(others.items()):
        members = sorted(members)
        socket = socket_of_root(root)
        ident = _id("inventory", socket)
        sidebars[socket].append((root, members))
        groups.append(dict(id=ident, root_bus=root, socket=socket, members=members))
        for bdf in members:
            chain, current, seen = [], bdf, set()
            while current in devices and current not in seen:
                seen.add(current); chain.append(current); current = devices[current].get("parent_bdf")
            inventory_paths[bdf] = dict(source_device=devices[bdf], ancestry_bdfs=list(reversed(chain)), io_mapping=io[bdf])
    for socket, root_groups in sorted(sidebars.items(), key=lambda item: (item[0] is None, str(item[0]))):
        ident = _id("inventory", socket)
        lines = ["PCI 库存清单 · 非设备节点", "CPU 插槽 " + _text(socket) + " · 不表示物理边"]
        for root, members in root_groups:
            lines.append("根总线 " + ("未知" if root == "unknown" else root) + " · " + str(len(members)) + " 个功能")
            for kind in ("nic", "nvme"):
                bdfs = [b for b in members if devices[b].get("kind") == kind]
                if bdfs:
                    lines.append(("NVMe" if kind == "nvme" else "NIC") + " " + str(len(bdfs)) + "：")
                    lines.extend("  " + ", ".join(bdfs[i:i + 2]) for i in range(0, len(bdfs), 2))
            other_count = sum(devices[b].get("kind") not in ("nic", "nvme") for b in members)
            if other_count:
                lines.append("其他 PCI 功能：" + str(other_count))
        lines.append("完整路径：完整树 / 元数据")
        add(ident, "inventory", "\n".join(lines), 1, socket=socket,
            members=[b for _, members in root_groups for b in members], root_buses=[r for r, _ in root_groups])
    peers, peer_unknown = [], []
    for row in topology.get("interconnects", []):
        a, b = row.get("source_bdf"), row.get("target_bdf")
        if a not in included or b not in included or a == b:
            continue
        if not row.get("evidence_refs") or row.get("status") not in ("observed", "measured", "confirmed", "supported"):
            peer_unknown.append(dict(source_bdf=a, target_bdf=b, reason="缺少可用互联证据"))
            continue
        peers.append(dict(source=node_id(a), target=node_id(b), source_bdf=a, target_bdf=b,
                          kind="peer", label=_text(row.get("kind") or "peer interconnect", 45)
                          + (" · " + _text(row["bandwidth_label"], 55) if row.get("bandwidth_label") else " · rate unknown"),
                          directionality=row.get("directionality", "unknown"),
                          evidence_refs=list(row["evidence_refs"])))
    return dict(nodes=nodes, layers=dict(layers), contexts=contexts, parent_edges=parent_edges,
                peers=peers, peer_unknown=peer_unknown, inventory_groups=groups, inventory_paths=inventory_paths,
                detailed=detailed, visible_root_buses=sorted(visible_roots), all_root_buses=sorted(roots), warnings=sorted(set(warnings)),
                npu_bdfs=sorted(b for b, d in devices.items() if d.get("kind") == "npu"),
                context_bdfs=sorted(included - key), nic_bdfs=sorted(b for b, d in devices.items() if d.get("kind") == "nic"),
                nvme_bdfs=sorted(b for b, d in devices.items() if d.get("kind") == "nvme"),
                omitted_bdfs=sorted(set(devices) - included), exact_parent_edges=parent_edges,
                source_pci_nodes=len(devices), source_pci_edges=len(all_parent_edges),
                included_pci_nodes=len(included), included_pci_bdfs=sorted(included),
                data_origin=topology.get("provenance", {}).get("data_origin", "hardware_or_archive"))


def build_dot(topology, *, detailed=False):
    """Return DOT source and its complete, serializable diagram membership."""
    graph = model(topology, detailed=detailed)
    counts = {k: sum(d.get("kind") == k for d in topology.get("devices", {}).values()) for k in KEY_KINDS}
    label = _text(topology.get("host") or "主机未知", 120) + " · CPU / PCIe / NPU\n"
    label += f"NPU {counts['npu']} · NIC {counts['nic']} · NVMe {counts['nvme']} · {graph['source_pci_nodes']} 个 PCI 功能\n"
    label += "实线：PCI 链路 · 点线：交换机内部连接\n"
    label += "虚线：逻辑归属 · 绿色：有证据的设备互联\n"
    label += "同属根总线不证明共用物理连线\n"
    if graph["data_origin"] in ("synthetic", "synthetic_fixture"):
        label += "合成示例（非实测）\n"
    if not graph["peers"]:
        label += "NPU 互联：未采集 / 未绘制无证据链路"
    parts = ["digraph ascend_dma_machine {", "  graph [" + _attrs(dict(rankdir="TB", newrank="true", bgcolor="#f6f9fc",
             nodesep="0.32", ranksep="0.70", pad="0.30", splines="polyline", overlap="false", outputorder="edgesfirst",
             fontname="sans-serif", fontsize="14", label=label, labelloc="t", labeljust="c")) + "];",
             '  node [shape="box", style="filled", fontname="sans-serif", fontsize="12", margin="0.16,0.11", penwidth="1.3"];',
             '  edge [fontname="sans-serif", fontsize="10", arrowsize="0.55"];']
    for ident, row in graph["nodes"].items():
        fill, stroke = ("#dce9ff", "#507dbf") if row["kind"] == "cpu" else ("#e9f4e8", "#6f9770") if row["kind"] == "io" else COLORS.get(row["kind"], COLORS["other"])
        attrs = dict(id=ident, label=row["label"], fillcolor=fill, color=stroke,
                     fontcolor="#21364a", tooltip=json.dumps({k: v for k, v in row.items() if k != "label"}, ensure_ascii=False))
        parts.append("  " + _quoted(ident) + " [" + _attrs(attrs) + "];")
    for level, identifiers in sorted(graph["layers"].items()):
        parts.append("  { rank=same; " + "; ".join(_quoted(v) for v in identifiers) + "; }")
    for row in graph["contexts"]:
        parts.append("  " + _quoted(row["source"]) + " -> " + _quoted(row["target"]) + " ["
                     + _attrs(dict(id=_id("context", (row["source"], row["target"])), label=row["label"],
                                   color="#9aaec4", fontcolor="#6a7e91", style="dashed", arrowhead="none",
                                   constraint="false" if graph["nodes"][row["source"]]["layer"] == graph["nodes"][row["target"]]["layer"] else "true")) + "];")
    devices = topology.get("devices", {})
    for a, b in graph["parent_edges"]:
        internal = devices[a].get("role") == "switch_upstream" and devices[b].get("role") == "switch_downstream"
        # The legend explains dotted internal edges; repeating that long label
        # on a fanout makes adjacent switch branches difficult to read.
        edge_label = "" if internal else link_text(devices[b].get("link") or {})
        parts.append("  " + _quoted(node_id(a)) + " -> " + _quoted(node_id(b)) + " ["
                     + _attrs(dict(id=_id("pci-edge", (a, b)), label=edge_label, color="#718ca7", fontcolor="#48627b",
                                   style="dotted" if internal else "solid", arrowhead="normal",
                                   constraint="true" if graph["nodes"][node_id(a)]["layer"] < graph["nodes"][node_id(b)]["layer"] else "false")) + "];")
    for row in graph["peers"]:
        # Keep the raw peer label in the stable edge ID and evidence projection.
        # Translate only our own fallback wording in the displayed label.
        label = row["label"]
        if label.startswith("peer interconnect"):
            label = "设备互联" + label[len("peer interconnect"):]
        if label.endswith(" · rate unknown"):
            label = label[:-len(" · rate unknown")] + " · 速率未知"
        parts.append("  " + _quoted(row["source"]) + " -> " + _quoted(row["target"]) + " ["
                     + _attrs(dict(id=_id("peer", (row["source"], row["target"], row["label"])), label=label,
                                   color="#24936f", fontcolor="#187858", style="bold",
                                   dir="both" if row["directionality"] == "bidirectional" else "forward" if row["directionality"] == "source_to_target" else "none",
                                   constraint="false")) + "];")
    parts.append("}")
    return "\n".join(parts) + "\n", graph


def _safe_svg(content, graph):
    """Validate static Graphviz output and attach stable evidence metadata."""
    if len(content) > 32 * 1024 * 1024 or re.search(r"<!ENTITY\b", content, re.I):
        raise ValueError("Unexpected or oversized SVG content")
    content = re.sub(r"<!DOCTYPE[^>]*>", "", content, flags=re.I)
    root = ET.fromstring(content)
    if root.tag != "{" + SVG_NS + "}svg":
        raise ValueError("Renderer did not return SVG")
    # Graphviz emits a non-navigating <a xlink:title="..."> wrapper for node
    # tooltips. Keep it, but reject every href and event attribute below.
    # Reject SVG animation/set as well as scripts: a static diagram has no need
    # for elements capable of changing attributes after validation.
    static = {"svg", "g", "polygon", "polyline", "path", "ellipse", "rect", "text", "title", "desc", "metadata", "a"}
    for element in root.iter():
        name = element.tag.rsplit("}", 1)[-1].lower()
        if name not in static:
            raise ValueError("Unexpected active or externally linked SVG element: " + name)
        for key, value in element.attrib.items():
            if key.rsplit("}", 1)[-1].lower().startswith("on") or "href" in key.lower() or "url(" in value.lower():
                raise ValueError("Unexpected active or external SVG attribute")
    view = [float(v) for v in root.get("viewBox", "").split()]
    if len(view) != 4 or not all(math.isfinite(v) for v in view) or min(view[2:]) <= 0:
        raise ValueError("Renderer SVG lacks a finite positive viewBox")
    width, height = view[2], view[3]
    root.set("width", str(round(width, 3)))
    root.set("height", str(round(height, 3)))
    root.set("data-view", "machine")
    root.set("data-renderer", "graphviz-dot")
    root.set("data-source-pci-node-count", str(graph["source_pci_nodes"]))
    root.set("data-origin", graph["data_origin"])
    if graph["data_origin"] in ("synthetic", "synthetic_fixture"):
        root.set("data-fixture-kind", "SYNTHETIC_FIXTURE")
    root.set("role", "img")
    root.set("aria-label", "CPU 位于顶层的整机拓扑；已观测的 PCI 父子链与 I/O 逻辑归属")
    top_graph = next((e for e in root if e.get("class") == "graph"), None)
    translate = re.search(r"translate\(([-+.\d]+)[ ,]+([-+.\d]+)\)", top_graph.get("transform", "")) if top_graph is not None else None
    dx, dy = map(float, translate.groups()) if translate else (0.0, 0.0)
    boxes = {}
    found_pci = set()
    for element in root.iter("{" + SVG_NS + "}g"):
        ident = element.get("id")
        row = graph["nodes"].get(ident)
        if row is None:
            continue
        classes = element.get("class", "").split()
        classes.append("machine-pci-node" if row.get("bdf") else "machine-context-node")
        element.set("class", " ".join(classes))
        element.set("data-layer", str(row["layer"]))
        if row.get("bdf"):
            found_pci.add(row["bdf"])
            element.set("data-bdf", row["bdf"])
        polygon = element.find(".//{" + SVG_NS + "}polygon")
        if polygon is not None:
            points = [tuple(map(float, p.split(","))) for p in polygon.get("points", "").split()]
            if points:
                if any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in points):
                    raise ValueError("Renderer SVG has invalid node coordinates")
                xs, ys = zip(*points)
                box = dict(x=min(xs) + dx, y=min(ys) + dy, width=max(xs) - min(xs), height=max(ys) - min(ys), layer=row["layer"])
                for key, value in box.items():
                    element.set("data-" + key, str(round(value, 3)))
                boxes[row.get("bdf", ident)] = box
    if found_pci != set(graph["included_pci_bdfs"]):
        raise ValueError("Graphviz output lost a projected PCI node")
    membership = {k: graph[k] for k in ("npu_bdfs", "context_bdfs", "nic_bdfs", "nvme_bdfs", "omitted_bdfs", "exact_parent_edges", "inventory_groups", "inventory_paths", "detailed", "all_root_buses")}
    metadata = ET.SubElement(root, "{" + SVG_NS + "}metadata", {"id": "machine-membership"})
    metadata.text = json.dumps(membership, ensure_ascii=False)
    return ET.tostring(root, encoding="unicode"), dict(width=width, height=height, boxes=boxes)


def draw(topology, out, *, stem="topology-machine", dot_executable=None, timeout=45, detailed=False):
    """Write a DOT source and, when available, a validated Graphviz SVG."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", stem):
        raise ValueError("Use a plain drawing stem without a directory")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    source, graph = build_dot(topology, detailed=detailed)
    dot_path, svg_path = out / (stem + ".dot"), out / (stem + ".svg")
    dot_path.write_text(source, encoding="utf-8")
    executable = dot_executable or shutil.which("dot")
    result = dict(graph, status="unavailable", renderer="graphviz-dot", dot_path=dot_path.name,
                  svg_path=None, tool_path=executable, timeout_s=timeout,
                  dot_sha256=sha256(source.encode("utf-8")).hexdigest(),
                  note="CPU 位于顶层；所有已绘制的 PCI 边均保留直接父节点。虚线表示逻辑归属，非物理连线。")
    if not executable:
        result["error"] = "Graphviz dot was not found; DOT source is retained. Install or select an approved renderer before drawing."
        return result
    try:
        process = subprocess.run([str(executable), "-Tsvg"], input=source, capture_output=True, text=True,
                                 timeout=timeout, check=False)
        result.update(returncode=process.returncode, stderr=process.stderr[-4000:])
        if process.returncode:
            raise ValueError("Graphviz dot failed; inspect renderer stderr")
        svg, geometry = _safe_svg(process.stdout, graph)
        svg_path.write_text(svg, encoding="utf-8")
        result.update(geometry, status="complete", svg_path=svg_path.name,
                      svg_sha256=sha256(svg.encode("utf-8")).hexdigest())
    except (OSError, subprocess.TimeoutExpired, ValueError, ET.ParseError) as exc:
        result.update(status="failed", error=str(exc), failure_kind=type(exc).__name__)
    return result
