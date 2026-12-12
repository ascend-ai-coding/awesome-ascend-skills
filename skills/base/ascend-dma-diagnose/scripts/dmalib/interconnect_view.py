"""Compose evidence views into one export without inventing cross-plane wires.

The NPU tree, reported peer relations and NIC/storage path pages retain their
own semantics. A repeated CPU/BDF is a view reference, not extra hardware.
"""
import copy
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)


def _element(parent, tag, text=None, **attrs):
    node = ET.SubElement(parent, "{" + NS + "}" + tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})
    if text is not None:
        node.text = str(text)
    return node


def _load(out, name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+\.svg", name):
        raise ValueError("drawing path must be a generated SVG basename")
    root = out.resolve(); path = (root / name).resolve(); path.relative_to(root)
    source = path.read_text(encoding="utf-8")
    svg = ET.fromstring(source)
    if svg.tag != "{" + NS + "}svg":
        raise ValueError("drawing must be SVG")
    view = [float(v) for v in svg.attrib["viewBox"].replace(",", " ").split()]
    if len(view) != 4 or not all(math.isfinite(v) for v in view) or view[2] <= 0 or view[3] <= 0:
        raise ValueError("invalid drawing geometry")
    return svg, view[2], view[3], sha256(source.encode()).hexdigest()


def _embed(parent, source, prefix, x, y, width, height):
    svg = copy.deepcopy(source)
    identifiers = {item.attrib["id"]: prefix + item.attrib["id"] for item in svg.iter() if "id" in item.attrib}
    for item in list(svg):
        if item.tag == "{" + NS + "}metadata":
            svg.remove(item)
    for item in svg.iter():
        for key, value in list(item.attrib.items()):
            if key == "id":
                item.set(key, identifiers[value])
            elif value.startswith("#") and value[1:] in identifiers:
                item.set(key, "#" + identifiers[value[1:]])
            elif "url(#" in value:
                item.set(key, re.sub(r"url\(#([^)]*)\)", lambda m: "url(#" + identifiers.get(m[1], m[1]) + ")", value))
    svg.attrib.update(x=str(x), y=str(y), width=str(width), height=str(height))
    svg.attrib.pop("style", None)
    parent.append(svg)


def compose(out, topology, io_info, *, fabric_path="topology-fabric.svg"):
    """Write a layered overview SVG/HTML, preserving each panel's source file."""
    out = Path(out); width = 2400; pad = 40; gap = 28; y = 140; panels = []; warnings = []
    root = ET.Element("{" + NS + "}svg", dict(viewBox="0 0 2400 100", width="2400", height="100", role="img"))
    synthetic = (topology.get("provenance") or {}).get("data_origin") in ("synthetic", "synthetic_fixture")
    root.set("data-origin", "synthetic" if synthetic else "recorded")
    _element(root, "title", "CPU / NPU / peer fabric / network / storage interconnect views")
    background = _element(root, "rect", x=0, y=0, width=width, height=100, fill="#f2f6fb")
    _element(root, "text", (topology.get("host") or "Host") + " · 整机互联总览" + (" · SYNTHETIC FIXTURE · 非实测" if synthetic else ""), x=pad, y=52,
             font_family="sans-serif", font_size=30, fill="#17354b", font_weight=700)
    for n, text in enumerate(("① CPU / PCIe / NPU 实际路径    ② NPU 逻辑互联    ③ 网卡 / NVMe 的完整 PCIe 路径",
                              "不同分区中相同 CPU / BDF 指同一设备；分区是阅读视图，设备数量不能相加。外部对端、机箱/刀片位置未采集则保持未知。")):
        _element(root, "text", text, x=pad, y=86+n*25, font_family="sans-serif", font_size=17, fill="#526b80")

    def panel(name, title, x, top, available):
        try:
            svg, w, h, digest = _load(out, name)
        except (OSError, ValueError, KeyError, ET.ParseError) as exc:
            warnings.append(name + ": " + str(exc)); return top
        scale = min(available/w, 1.25); shown_w, shown_h = w*scale, h*scale
        height = shown_h + 76
        _element(root, "rect", x=x, y=top, width=available, height=height, rx=12, fill="#ffffff", stroke="#cfdae6")
        _element(root, "text", title, x=x+18, y=top+30, font_family="sans-serif", font_size=21, fill="#21445a", font_weight=700)
        _embed(root, svg, "panel"+str(len(panels))+"-", x+(available-shown_w)/2, top+52, shown_w, shown_h)
        panels.append(dict(svg_path=name, title=title, sha256=digest, x=x, y=top, width=available, height=height))
        return top + height

    y = panel("topology-machine.svg", "01  CPU → I/O / RootBus → PCIe 端口 → NPU", pad, y, width-2*pad)+gap
    y = panel(fabric_path, "02  NPU 互联关系与访问路径（工具报告的逻辑关系，端口布线另需证据）", pad, y, width-2*pad)+gap
    io_panels = [p for p in io_info.get("panels", []) if p.get("status") == "complete" and p.get("svg_path")]
    if io_panels:
        _element(root, "text", "03  网卡与存储的 PCIe 连接分区 · CPU / 根总线均为同一设备的视图引用", x=pad, y=y+26,
                 font_family="sans-serif", font_size=23, fill="#21445a", font_weight=700)
        y += 50
        cell = (width-2*pad-gap)/2
        for index in range(0, len(io_panels), 2):
            row = [panel(p["svg_path"], str(p.get("title") or p.get("id")), pad+column*(cell+gap), y, cell)
                   for column, p in enumerate(io_panels[index:index+2])]
            y = max(row)+gap
    else:
        _element(root, "text", "网卡 / 存储连接图尚不可用；完整 PCI 树、DOT 和渲染状态供复查。", x=pad, y=y+30,
                 font_family="sans-serif", font_size=20, fill="#68562e"); y += 70
    height = y+pad
    root.set("height", str(round(height, 2))); root.set("viewBox", f"0 0 {width} {height}"); background.set("height", str(height))
    metadata = dict(schema_version="1.0", scope="multiple views of the same machine; no invented physical links",
                    width=width, height=height, panels=panels, warnings=warnings,
                    io_status=io_info.get("status"), source_nic_bdfs=io_info.get("source_nic_bdfs", []),
                    source_nvme_bdfs=io_info.get("source_nvme_bdfs", []))
    _element(root, "metadata", json.dumps(metadata, ensure_ascii=False, sort_keys=True))
    svg_path = out/"topology-interconnect.svg"; svg_path.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    (out/"topology-interconnect.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    links = ''.join('<section><h2>'+escape(p['title'])+'</h2><a href="'+p['svg_path']+'">原尺寸 SVG</a><img src="'+p['svg_path']+'" alt="'+escape(p['title'],quote=True)+'"></section>' for p in panels)
    html = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>整机互联总览</title><style>body{font:15px/1.6 system-ui;background:#f2f6fb;color:#19364a;margin:32px auto;max-width:1600px;padding:24px}section{background:white;border:1px solid #d4dfeb;padding:24px;margin:24px 0;border-radius:12px}img{width:100%;height:auto}h2{font-size:20px}a{color:#087b89}</style>'
            '<h1>整机互联总览</h1><p>按 CPU/NPU、逻辑互联、网卡/存储分区阅读。相同 CPU/BDF 在多处出现是视图引用。每条 PCIe 父链来自归档；UB 可达关系不等于已知具体端口布线。</p>'
            '<p><a href="topology-interconnect.svg">下载整张 SVG 总图</a> · <a href="report.html#topology">诊断报告</a> · <a href="topology-evidence.md">命令与证据</a></p>'+links+'</html>')
    (out/"topology-interconnect.html").write_text(html, encoding="utf-8")
    return metadata


def panels_html(out, io_info):
    """Readable path pages alongside the NPU overview; every endpoint retained."""
    panels = []
    for item in io_info.get("panels", []):
        if item.get("status") != "complete" or not item.get("svg_path"):
            continue
        name = item["svg_path"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.svg", name):
            continue
        try:
            svg, w, h, _ = _load(Path(out), name)
        except (OSError, ValueError, KeyError, ET.ParseError):
            continue
        frame = ET.Element("{"+NS+"}svg", dict(viewBox=f"0 0 {w} {h}", width=str(w), height=str(h), style="max-width:100%;height:auto"))
        _embed(frame, svg, "io-inline-"+str(len(panels))+"-", 0, 0, w, h)
        panels.append('<details class="details-box"><summary>'+escape(str(item.get("title") or item.get("id")))+
                      '</summary><p>CPU / 根总线为同一设备的视图引用。<a href="'+name+'">原尺寸 SVG ↗</a></p>'+ET.tostring(frame,encoding="unicode")+'</details>')
    return ''.join(panels) or '<p class="quiet">网卡 / 存储绘图尚不可用，查看完整树与渲染状态；未知外部网线和存储网络不补造连线。</p>'
