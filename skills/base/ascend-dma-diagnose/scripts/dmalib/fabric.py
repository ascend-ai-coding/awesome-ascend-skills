"""Reported NPU reachability, kept separate from physical PCI/fabric wiring.

The npu-smi matrix supplies logical path classes, not port-level connections.
Only an explicit, verified logical-ID inventory may associate a label with BDF.
The SVG is a matrix table: no switch, lane, bandwidth or physical edge is inferred.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import itertools
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET


SOURCE = "npu-smi info -t topo"
COMMAND = ["npu-smi", "info", "-t", "topo"]
SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)
NON_HOST_TOKENS = {"UB", "HCCS"}
HOST_TOKENS = {"SYS", "PHB", "PXB", "PIX", "NODE", "PCI", "PCIE", "SOC"}
UNKNOWN_TOKENS = {"?", "-", "--", "N/A", "NA", "UNKNOWN"}
TOKEN_NOTES = {
    "UB": "工具报告的 UB 逻辑可达关系；不能据此确认物理全连接、交换机或端口。",
    "HCCS": "工具报告的 HCCS 逻辑可达关系；跳数与物理布线尚未确认。",
    "SYS": "工具报告的系统／主机路径类别；不表示 UB 链路，也不表示实测路由或带宽。",
    "PHB": "工具报告的 PCI／主机路径类别；确切含义需核对相应工具与平台版本。",
    "PXB": "工具报告的 PCI／桥路径类别；不能据此识别具体物理交换机。",
    "PIX": "工具报告的 PCI／桥路径类别；不能据此识别具体物理交换机。",
    "NODE": "工具报告的主机局部性／路径类别；不表示已观测到 CPU 插槽之间的布线。",
    "PCI": "工具报告的 PCI 路径类别；物理端口和链路协商详情需由 PCI 证据确认。",
    "PCIE": "工具报告的 PCIe 路径类别；物理端口和链路协商详情需由 PCI 证据确认。",
    "SOC": "工具报告的主机／SoC 路径类别；物理路由详情仍未知。",
    "X": "对角线／自身条目；不表示设备间链路。",
}
LIMITATIONS = [
    "本矩阵报告逻辑可达关系／路径类别，不表示物理布线、通道宽度或带宽。",
    "UB／HCCS 仅可表示逻辑可达关系；SYS 和 PCI 类别表示主机路径。",
    "缺失条目、不对称设备对和未经核验的逻辑 ID 映射均不生成互联边。",
    "密集的 UB／HCCS 矩阵不能证明物理全连接，也不能识别共享的互联交换机。",
]
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_LABEL = re.compile(r"(?<![\w])NPU\s*(\d+)(?![\w])", re.I)
_ROW = re.compile(r"^\s*NPU\s*(\d+)\s+(.+)$", re.I)
_TOKEN = re.compile(r"^(?:[A-Za-z][A-Za-z0-9_+./-]*|[?*\-]+)$")
_BDF = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$", re.I)


def _logical(value):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"\d+", value):
        return int(value)
    return None


def _header(line):
    labels = list(_LABEL.finditer(line))
    if not labels:
        return None
    remainder = _LABEL.sub(" ", line)
    remainder = re.sub(r"CPU\s+Affinity|NPU\s+ID", " ", remainder, flags=re.I)
    if remainder.strip(" \t|:+-"):
        return None
    return [int(label.group(1)) for label in labels]


def _mapping_devices(logical_ids, inventory, warnings):
    by_id = defaultdict(list)
    for item in inventory or []:
        if isinstance(item, dict):
            ident = _logical(item.get("logical_id"))
            if ident is not None:
                by_id[ident].append(item)
    bdf_counts = Counter(str(item.get("bdf", "")).lower() for values in by_id.values() for item in values
                         if item.get("mapping_verified") is True)
    result = []
    for ident in logical_ids:
        entries = by_id.get(ident, [])
        item = entries[0] if len(entries) == 1 else {}
        bdf = str(item.get("bdf", "")).lower()
        verified = (len(entries) == 1 and item.get("mapping_verified") is True
                    and bool(_BDF.fullmatch(bdf)) and bdf_counts[bdf] == 1)
        reason = ("verified_logical_id" if verified else "missing_inventory" if not entries else
                  "ambiguous_inventory" if len(entries) != 1 or bdf_counts[bdf] > 1 else "unverified_mapping")
        if not verified:
            reason_label = {"missing_inventory": "缺少设备清单", "ambiguous_inventory": "设备清单存在歧义",
                            "unverified_mapping": "映射未核验"}[reason]
            warnings.append(f"NPU{ident}：{reason_label}；不关联 BDF，也不生成逻辑互联边")
        result.append(dict(logical_id=ident, label=f"NPU{ident}", bdf=bdf if verified else None,
                           mapping_verified=verified, mapping_status=reason,
                           physical_id=item.get("physical_id") if verified else None,
                           chip_id=item.get("chip_id") if verified else None,
                           mapping_source=item.get("mapping_source") if verified else None))
    return result


def _base(status, evidence_ref, warnings):
    return dict(schema_version="1.0", source=SOURCE, evidence_refs=[evidence_ref] if evidence_ref else [],
                status=status, matrix_status=status, mapping_status="unknown", devices=[], logical_ids=[],
                header_logical_ids=[], pairs=[], cells=[], logical_pairs=[], warnings=warnings,
                token_definitions=dict(TOKEN_NOTES), limitations=list(LIMITATIONS),
                evidence_level="reported_logical_reachability", physical_connection_verified=False)


def parse_topology_matrix(text, npu_devices, evidence_ref):
    """Parse a labelled matrix without deriving logical IDs from PCI ordering.

    ``pairs`` are unordered logical-ID pairs. Original forward/reverse tokens
    remain available even when they disagree; ``logical_pairs`` is a convenience
    subset containing only symmetric UB/HCCS reports with verified identities.
    A short row is rejected in full because whitespace cannot locate its gap.
    """
    warnings = []
    if not isinstance(evidence_ref, str) or not evidence_ref.strip():
        evidence_ref = None
        warnings.append("矩阵缺少证据引用；不允许生成逻辑互联边")
    if not isinstance(text, str) or not text.strip():
        return _base("unavailable", evidence_ref, ["未采集到 npu-smi 拓扑矩阵文本。"])
    if len(text.encode("utf-8")) > 1024 * 1024:
        return _base("invalid", evidence_ref, ["拓扑矩阵文本超过 1 MiB 上限。"])
    lines = [_ANSI.sub("", line).replace("|", " ").strip() for line in text.splitlines()]
    header, header_index = None, None
    for index, line in enumerate(lines):
        candidate = _header(line)
        if candidate:
            header, header_index = candidate, index
            break
    if not header:
        return _base("unavailable", evidence_ref, ["未找到带 NPU 标签的矩阵表头。"])
    if len(header) != len(set(header)) or len(header) > 512:
        return _base("invalid", evidence_ref, ["矩阵表头包含重复 ID，或带标签的设备数超过 512。"])
    raw_rows, conflicts, affinities = {}, set(), {}
    extra_ids = []
    for line in lines[header_index + 1:]:
        if _header(line):
            warnings.append("已忽略额外矩阵表头；不合并不同时刻的采集结果。")
            break
        match = _ROW.match(line)
        if not match:
            continue
        ident = int(match.group(1)); pieces = match.group(2).split(); tokens = []
        for piece in pieces:
            if not _TOKEN.fullmatch(piece):
                break
            tokens.append(piece)
        if ident not in header and ident not in extra_ids:
            extra_ids.append(ident)
            warnings.append(f"NPU{ident}: 该行没有对应的表头列；反向条目保持未知")
        if len(tokens) != len(header):
            warnings.append(f"NPU{ident}: 应有 {len(header)} 个矩阵标记，实际为 {len(tokens)} 个；该行保持未知")
            conflicts.add(ident)
            continue
        if ident in raw_rows:
            if raw_rows[ident] != tokens:
                conflicts.add(ident)
                warnings.append(f"NPU{ident}: 重复行相互冲突；条目保持未知")
            else:
                warnings.append(f"NPU{ident}: 已忽略内容相同的重复行")
            continue
        raw_rows[ident] = tokens
        affinities[ident] = " ".join(pieces[len(tokens):]) or None
    inventory_ids = sorted({_logical(item.get("logical_id")) for item in npu_devices or []
                            if isinstance(item, dict) and _logical(item.get("logical_id")) is not None})
    logical_ids = list(header)
    for ident in extra_ids + inventory_ids:
        if ident not in logical_ids:
            logical_ids.append(ident)
    for ident in logical_ids:
        if ident not in raw_rows and ident not in conflicts:
            warnings.append(f"NPU{ident}: 缺少矩阵行；该行条目保持未知")
    devices = _mapping_devices(logical_ids, npu_devices, warnings)
    by_id = {item["logical_id"]: item for item in devices}
    for item in devices:
        item["in_header"] = item["logical_id"] in header
        item["cpu_affinity_reported"] = affinities.get(item["logical_id"])
    values = {(row_id, col_id): token for row_id, tokens in raw_rows.items() if row_id not in conflicts
              for col_id, token in zip(header, tokens)}
    cells = []
    for row_id in logical_ids:
        for col_id in logical_ids:
            token = values.get((row_id, col_id))
            cells.append(dict(source_logical_id=row_id, target_logical_id=col_id, token=token,
                              status="observed" if token is not None else "unknown"))
    for ident in logical_ids:
        diagonal = values.get((ident, ident))
        if diagonal is not None and diagonal.upper() != "X":
            warnings.append(f"NPU{ident}: 对角线标记 {diagonal!r} 不是 X；不解释为设备间链路")
    pairs, unknown_tokens = [], set()
    for left, right in itertools.combinations(logical_ids, 2):
        forward, reverse = values.get((left, right)), values.get((right, left))
        same = forward.upper() == reverse.upper() if forward is not None and reverse is not None else None
        token = forward if same else None
        normalized = token.upper() if token else None
        relation = ("non_host_fabric" if normalized in NON_HOST_TOKENS else
                    "host_path" if normalized in HOST_TOKENS else "unknown")
        status = "inconsistent" if same is False else "unknown" if same is None or relation == "unknown" else "observed"
        if same is False:
            warnings.append(f"NPU{left}/NPU{right}: 标记 {forward!r}/{reverse!r} 不对称；不生成逻辑边")
        if normalized and relation == "unknown" and normalized not in UNKNOWN_TOKENS:
            unknown_tokens.add(token)
        mapped = by_id[left]["mapping_verified"] and by_id[right]["mapping_verified"]
        pairs.append(dict(source_logical_id=left, target_logical_id=right,
                          source_bdf=by_id[left]["bdf"], target_bdf=by_id[right]["bdf"],
                          forward_token=forward, reverse_token=reverse, token=token, symmetric=same,
                          status=status, relation=relation, mapping_verified=mapped,
                          drawable_logical=bool(evidence_ref and status == "observed" and mapped and relation == "non_host_fabric"),
                          physical_connection_verified=False, evidence_refs=[evidence_ref] if evidence_ref else []))
    for token in sorted(unknown_tokens):
        warnings.append(f"保留未知矩阵标记 {token!r}，不推断其传输含义")
    matrix_complete = (all((a, b) in values for a in logical_ids for b in logical_ids)
                       and all(values[(ident, ident)].upper() == "X" for ident in logical_ids)
                       and all(pair["status"] == "observed" for pair in pairs) and not conflicts)
    mapping_complete = all(item["mapping_verified"] for item in devices)
    result = _base("complete" if matrix_complete and mapping_complete and not warnings else "partial", evidence_ref, list(dict.fromkeys(warnings)))
    result.update(devices=devices, logical_ids=logical_ids, header_logical_ids=header, pairs=pairs, cells=cells,
                  logical_pairs=[pair for pair in pairs if pair["drawable_logical"]],
                  matrix_status="complete" if matrix_complete else "partial",
                  mapping_status="complete" if mapping_complete else "partial")
    return result


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("互联采集数据包含重复的 JSON 键")
        result[key] = value
    return result


def _nonfinite(value):
    raise ValueError("互联采集数据包含非有限 JSON 数值")


def load_capture(path, topology):
    """Validate same-host supplemental capture; never modify archived topology.

    The returned dictionary contains only the documented capture fields and is
    safe to save/reload as ``fabric-source.json``. Callers retain the input-file
    SHA256 separately in derived fabric metadata, not inside this capture.
    """
    path = Path(path)
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("互联采集 JSON 超过 8 MiB")
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_keys,
                      parse_constant=_nonfinite)
    required = {"schema_version", "host", "command", "collected_at", "exit_code", "stdout"}
    optional = {"stdout_sha256", "capture_scope"}
    if not isinstance(data, dict) or set(data) - required - optional or required - set(data):
        raise ValueError("互联采集数据存在缺失或未知字段")
    if data["schema_version"] != "1.0" or not isinstance(data["schema_version"], str):
        raise ValueError("互联采集数据的 schema_version 必须为 '1.0'")
    if not isinstance(data["host"], str) or not data["host"] or data["host"] != topology.get("host"):
        raise ValueError("互联采集数据的主机必须与归档拓扑主机完全一致")
    if data["command"] != COMMAND or not isinstance(data["command"], list):
        raise ValueError("互联采集命令必须为 npu-smi info -t topo")
    if type(data["exit_code"]) is not int or data["exit_code"] != 0:
        raise ValueError("互联采集数据的 exit_code 必须为整数 0")
    if not isinstance(data["stdout"], str) or len(data["stdout"].encode("utf-8")) > 1024 * 1024:
        raise ValueError("互联采集数据的 stdout 必须为不超过 1 MiB 的文本")
    stamp = data["collected_at"]
    try:
        parsed = datetime.fromisoformat(stamp[:-1]+"+00:00" if isinstance(stamp, str) and stamp.endswith("Z") else stamp)
    except (ValueError, TypeError):
        raise ValueError("互联采集数据的 collected_at 必须为带时区的 ISO 时间戳") from None
    if not isinstance(stamp, str) or "T" not in stamp or parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("互联采集数据的 collected_at 必须为带时区的 ISO 时间戳")
    checksum = sha256(data["stdout"].encode("utf-8")).hexdigest()
    if "stdout_sha256" in data and (not isinstance(data["stdout_sha256"], str) or data["stdout_sha256"].lower() != checksum):
        raise ValueError("互联采集数据的 stdout_sha256 与 stdout 不匹配")
    if "capture_scope" in data and (not isinstance(data["capture_scope"], str) or len(data["capture_scope"]) > 4096):
        raise ValueError("互联采集数据的 capture_scope 必须为不超过 4096 个字符的文本")
    return dict(data, stdout_sha256=checksum)


def _svg(parent, tag, text=None, **attrs):
    def clean(value):
        return "".join(char for char in str(value) if char in "\t\n\r" or
                       0x20 <= ord(char) <= 0xD7FF or 0xE000 <= ord(char) <= 0xFFFD or 0x10000 <= ord(char) <= 0x10FFFF)
    element = ET.SubElement(parent, "{"+SVG_NS+"}"+tag, {key.replace("_", "-"):clean(value) for key, value in attrs.items()})
    if text is not None:
        element.text = clean(text)
    return element


def _status_label(value):
    return {"complete": "完整", "partial": "部分可用", "unavailable": "不可用", "invalid": "无效",
            "observed": "已观测", "unknown": "未知", "inconsistent": "不一致", "self": "自身"}.get(value, "未知")


def fabric_svg(topology, fabric_info):
    """Return a labelled logical matrix SVG and its evidence/geometry metadata.

    All physical ``topology.interconnects`` declarations are copied to metadata
    without modification; this panel never replaces them with inferred wires.
    """
    info = fabric_info or _base("unavailable", None, ["未采集到互联矩阵。"])
    ids = list(info.get("logical_ids") or [])
    devices = {row["logical_id"]:row for row in info.get("devices", [])}
    values = {(row["source_logical_id"],row["target_logical_id"]):row.get("token") for row in info.get("cells", [])}
    pair_index = {frozenset((row["source_logical_id"],row["target_logical_id"])):row for row in info.get("pairs", [])}
    left, top, cell = 230, 134, 60
    width = max(790, left+cell*len(ids)+35); height = max(315, top+cell*len(ids)+178)
    root = ET.Element("{"+SVG_NS+"}svg", dict(width=str(width), height=str(height), viewBox=f"0 0 {width} {height}",
                      role="img", **{"aria-label":"NPU 逻辑可达矩阵；不表示物理布线",
                                      "data-renderer":"svg-matrix-table", "data-representation":"logical-reachability"}))
    synthetic = (topology.get("provenance") or {}).get("data_origin") in ("synthetic", "synthetic_fixture")
    root.set("data-origin", "synthetic" if synthetic else "recorded")
    if synthetic:
        root.set("data-fixture-kind", "SYNTHETIC_FIXTURE")
    _svg(root,"title","NPU 逻辑可达关系 · npu-smi 路径类别")
    _svg(root,"desc"," ".join(info.get("limitations") or LIMITATIONS))
    _svg(root,"rect",x=0,y=0,width=width,height=height,fill="#f8fafc",rx=14)
    _svg(root,"text","NPU 逻辑互联矩阵" + (" · 合成示例（非实测）" if synthetic else ""),x=24,y=35,fill="#0f172a",font_size=21,font_family="sans-serif",font_weight=700)
    _svg(root,"text",f"{SOURCE} · {_status_label(info.get('status'))} · 仅表示逻辑路径类别，不代表物理全连接",x=24,y=62,fill="#475569",font_size=13,font_family="sans-serif")
    _svg(root,"text","行 / 列 = 已报告的 NPU 逻辑 ID；BDF 只采用明确核验的映射",x=24,y=86,fill="#64748b",font_size=12,font_family="sans-serif")
    for index, ident in enumerate(ids):
        device=devices.get(ident,{})
        _svg(root,"text",f"NPU{ident}",x=left+index*cell+cell/2,y=top-15,text_anchor="middle",font_size=13,font_family="sans-serif",fill="#334155",font_weight=700)
        _svg(root,"text",f"NPU{ident}",x=24,y=top+index*cell+24,font_size=14,font_family="sans-serif",fill="#0f172a",font_weight=700)
        _svg(root,"text",device.get("bdf") or "BDF 映射未核验",x=24,y=top+index*cell+43,font_size=12,font_family="monospace",fill="#64748b")
        for column, other in enumerate(ids):
            token=values.get((ident,other)); pair=pair_index.get(frozenset((ident,other)),{})
            inconsistent=pair.get("status")=="inconsistent"
            relation=pair.get("relation")
            fill=("#e2e8f0" if ident==other else "#fee2e2" if inconsistent else
                  "#d1fae5" if relation=="non_host_fabric" and pair.get("drawable_logical") else
                  "#dbeafe" if relation=="host_path" else "#fef3c7" if token is not None else "#f1f5f9")
            group=_svg(root,"g",data_source_logical_id=ident,data_target_logical_id=other,data_token=token or "unknown")
            _svg(group,"title",f"NPU{ident} → NPU{other}：{token or '未知'}；{_status_label(pair.get('status', 'self' if ident==other else 'unknown'))}；仅表示逻辑类别")
            _svg(group,"rect",x=left+column*cell,y=top+index*cell,width=cell-3,height=cell-3,rx=6,fill=fill,stroke="#ffffff")
            label=token or "?"
            _svg(group,"text",label if len(label)<=7 else label[:6]+"…",x=left+column*cell+(cell-3)/2,y=top+index*cell+34,text_anchor="middle",font_size=13,font_family="monospace",font_weight=700,fill="#0f172a")
    if not ids:
        _svg(root,"text","未采集到可解析的 NPU 拓扑矩阵。保留未知，不补画 UB / HCCS 连线。",x=24,y=145,font_size=14,font_family="sans-serif",fill="#92400e")
    baseline=top+cell*len(ids)+30 if ids else 194
    legends=[("#d1fae5","UB / HCCS：逻辑非主机互联"),("#dbeafe","SYS / PCI 类：主机路径"),("#fee2e2","不对称：不生成逻辑边"),("#fef3c7","未知标记 / 身份未核验")]
    for index,(color,label) in enumerate(legends):
        x=24+(index%2)*360; y=baseline+(index//2)*25
        _svg(root,"rect",x=x,y=y-12,width=14,height=14,fill=color,rx=3)
        _svg(root,"text",label,x=x+22,y=y,font_size=12,font_family="sans-serif",fill="#475569")
    _svg(root,"text","矩阵不证明：物理端口 / 交换机数量 / 跳数 / 通道数 / 带宽上限。PCIe 父子链见机器拓扑主图。",x=24,y=baseline+65,font_size=12,font_family="sans-serif",fill="#64748b")
    _svg(root,"text","证据："+(", ".join(map(str,info.get("evidence_refs") or [])) or "未采集"),x=24,y=baseline+88,font_size=11,font_family="monospace",fill="#64748b")
    counts=Counter(row.get("relation","unknown") for row in info.get("pairs",[]))
    meta=dict(renderer="svg-matrix-table",representation="logical_reachability_not_physical_wiring",status=info.get("status","unknown"),
              width=width,height=height,logical_ids=ids,mapped_devices=sum(row.get("mapping_verified") is True for row in devices.values()),
              pair_count=len(info.get("pairs",[])),logical_non_host_pairs=len(info.get("logical_pairs",[])),
              host_path_pairs=counts["host_path"],unknown_pairs=counts["unknown"],
              inconsistent_pairs=sum(row.get("status")=="inconsistent" for row in info.get("pairs",[])),
              physical_links_drawn=0,evidence_refs=list(info.get("evidence_refs") or []),warnings=list(info.get("warnings") or []),
              retained_interconnects=deepcopy(topology.get("interconnects") or []))
    return ET.tostring(root,encoding="unicode"),meta
