#!/usr/bin/env python3
"""Source-based capability illustration; no live hardware is probed."""
import argparse
import html
import json
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--skill-root", type=Path, required=True)
parser.add_argument("--dot", required=True)
args = parser.parse_args()
sys.path.insert(0, str(args.skill_root / "scripts"))
from dmalib.hardware_profile import build_profile, write_profile
from dmalib.report_views import profile_html, _CSS

out = Path(__file__).resolve().parent
url = "https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf"
date = "2026-12-12"
fields = {}


def fact(key, value, unit, pdf_page, scope, direction=None):
    fields[key] = dict(value=value, unit=unit, source_type="official",
                       source=f"华为《昇腾950 NPU架构白皮书》PDF第{pdf_page}页；{url}#page={pdf_page}",
                       source_date=date, scope=scope,
                       method="官方公开文件事实摘要；日期为本次查阅日，不代表发布日期")
    if direction:
        fields[key]["direction"] = direction


variant = "单芯片Cube+Vector公开规格的三个配置档位；不认定用户机器属于任一档，不代表稀疏算力或实测"
for key, value, unit in (
    ("compute_mxfp4", [2007, 1784, 1561], "TFLOPS"),
    ("compute_fp8", [1034, 919, 804], "TFLOPS"),
    ("compute_int8", [1034, 919, 804], "TOPS"),
    ("compute_bf16", [547, 486, 425], "TFLOPS"),
    ("compute_fp16", [547, 486, 425], "TFLOPS"),
    ("compute_tf32", [273, 243, 212], "TFLOPS"),
):
    fact(key, value, unit, 13, variant)
fact("npu_memory_capacity", [144, 96], "GB", 14,
     "官方单芯片内存容量选项；按原单位GB列示，不转换GiB，不与算力档位擅自配对")
fact("npu_memory_bandwidth", 4, "TB/s", 14,
     "单芯片Memory规格；不是PCIe DMA带宽", "该表未说明单向或读写合计；不自行拆分")
fact("die_architecture", "2 AI Die + 2 IO Die + 4 memory modules; UMA", None, 12, "950DT芯片组织；不是板级走线图")
fact("cache_configuration", "128 MB L2", None, 15, "单芯片L2公开容量；不代表Host CPU缓存")
fact("scheduling", "STARS 2.0", None, 13, "NPU片上任务调度")
fact("auxiliary_cpu", "Linx816; 8C16T / 6C12T", None, 14, "NPU内置AI CPU；不是Host CPU型号")
fact("peer_protocol", "Unified Bus 2.0; URMA / UB Memory", None, 13, "芯片支持协议；不是实测peer连线")
fact("peer_ports", "18 × x4; shared port resources", None, 15, "芯片I/O能力；已启用端口与布线未知")
fact("npu_io_peak", 2016, "GB/s", 15, "UB总规格；不能与PCIe吞吐相加；端口复用与光模块限制另核验", "bidirectional aggregate")
fact("network_interface", "2 × 400 Gbit/s UBoE; shares 2 UB ports", None, 15, "芯片协议接口能力；不代表另装PCIe网卡或实装网络连线")
fact("custom.npu_pcie_capability", "PCIe 5.0 ×16; EP / RC; shares 4 UB ports", None, 15, "芯片PCIe能力，不是Host CPU能力或当前协商状态")
fact("custom.npu_pcie_spec_rate", 128, "GB/s", 15, "白皮书标称双向PCIe规格；不是编码后payload或H2D实测", "bidirectional aggregate")
fields["peer_ports"]["source"] = f"华为《昇腾950 NPU架构白皮书》PDF第10页（每端口x4）、第15页（18 Port）；{url}#page=10"
source = dict(schema_version="1.0", notice="公开白皮书能力示意；无实际机器、BDF、设备数或测量数据", fields=fields)
(out / "public-specification-source.json").write_text(json.dumps(source, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
# Empty observational input deliberately prevents 'measured' context claims.
profile = build_profile({}, source)
profile["data_origin"] = "public_specification"
profile["warnings"].insert(0, "本页仅是公开规格，不是服务器拓扑、物理连线或性能测量。")
write_profile(out, profile)

dot = r'''digraph PublicCapability {
  graph [rankdir=TB, bgcolor="#f3f6fc", pad="0.42", nodesep="0.48", ranksep="0.62", fontname="sans-serif", labelloc=t, label="PUBLIC SPECIFICATION • NOT A MEASURED SERVER TOPOLOGY", fontsize=15, fontcolor="#5b6c85"];
  node [shape=box, style="rounded,filled", fontname="sans-serif", fontsize=13, penwidth=1.4, color="#bac9dc", fillcolor="#ffffff", fontcolor="#182942", margin="0.22,0.18"];
  edge [fontname="sans-serif", fontsize=10, color="#91a2b7", fontcolor="#5b6c85", style=dashed, arrowhead=none];
  host [label="Host CPU / DDR / NUMA\n型号、数量与内存配置：未公开确认", width=6.5, fillcolor="#e6edf8", color="#718cb5"];
  io [label="Host I/O / Root Port / Switch\nIOM / IIO、根总线、桥链与共享路径：未知", width=6.5, fillcolor="#f0f2f6"];
  npu [label="昇腾 950DT — 单芯片结构示意\n没有rank编号 · 没有BDF · 不表示实装设备数量", width=6.5, fillcolor="#e1f3ef", color="#3d9b89"];
  ai [label="AI Die / 算力与调度\n配置档位\n见带来源规格表", width=2.6, fillcolor="#e9f6f2", color="#6eaf9f"];
  memory [label="Memory / L2\n芯片容量与带宽\n见带来源规格表", width=2.6, fillcolor="#e9f6f2", color="#6eaf9f"];
  fabric [label="UB 2.0 / UBoE\n支持能力\n不等于启用连线", width=2.6, fillcolor="#fff3dc", color="#c7a360"];
  peers [label="Peer / 网络扩展\n实际对端、端口占用\n与布线：未知", width=3.2, fillcolor="#f5f1fa", color="#ac9ac1"];
  storage [label="NIC / NVMe\n实际型号与数量：未知\nPCIe挂载：未知", width=3.2, fillcolor="#f0f2f6"];
  host -> io [label="上下文层次；不绘制物理连线"];
  io -> npu [label="仅NPU支持PCIe 5.0 ×16；Host链路与当前协商未知"];
  npu -> ai [label="功能组成"];
  npu -> memory [label="功能组成"];
  npu -> fabric [label="协议能力"];
  fabric -> peers [label="未实例化的扩展能力"];
  io -> storage [label="未知设备；不推定归属", constraint=false];
  {rank=same; ai; memory; fabric; storage;}
}'''
(out / "public-capability.dot").write_text(dot + "\n", encoding="utf-8")
proc = subprocess.run([args.dot, "-Tsvg"], input=dot, text=True, capture_output=True, timeout=45, check=True)
svg = proc.stdout
(out / "public-capability.svg").write_text(svg, encoding="utf-8")
manifest = dict(title="950DT公开规格能力示意", source_url=url, checked_at=date,
                source_date_meaning="access date; no publication date inferred", source_pages=[10, 12, 13, 14, 15],
                inputs="Official public whitepaper only; no private HTML specifications or collected topology imported",
                topology_status="not_measured", unknown=["host CPU", "DDR/NUMA", "root buses", "IOM/IIO", "PCIe switch wiring", "NIC/NVMe", "device count", "rank/BDF", "negotiated PCIe link", "DMA bandwidth"],
                renderer="Graphviz", renderer_command=["dot", "-Tsvg"], renderer_stderr=proc.stderr,
                limitations=["Port capabilities share resources and are not simultaneously additive", "Variant options are not assigned to a real installed SKU", "This is a conceptual capability graph, not a server PCIe tree"])
(out / "sources-and-scope.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
styles = (args.skill_root / "assets" / "report.css").read_text(encoding="utf-8") + _CSS
styles += '\nbody{max-width:1600px;margin:auto;padding:38px}h1{font-size:40px;line-height:1.25}a{color:#2563eb}.spec-hero{background:#e6eefb;border-radius:22px;padding:28px;margin:18px 0}.spec-chip{display:inline-block;margin:6px 6px 0 0;padding:7px 12px;border-radius:24px;background:white;color:#334e76;font-weight:700}.spec-diagram{background:#f3f6fc;border-radius:20px;padding:12px;margin:20px 0;overflow:auto}.spec-diagram svg{width:100%;height:auto;min-width:850px}.spec-warning{border-left:4px solid #c29736;background:#fff8e7;padding:15px 20px}.spec-nav{display:flex;gap:20px;flex-wrap:wrap}.spec-footer{margin:25px 0;color:#64748b}.rv-profile-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}@media(max-width:900px){.rv-profile-grid{grid-template-columns:1fr}body{padding:16px}}'
body = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>950DT公开规格能力示意（非实测）</title><style>{styles}</style></head><body>
<header><p>ASCEND DMA DIAGNOSE / PUBLIC REFERENCE</p><h1>950DT公开规格能力示意</h1><p>用公开规格验证信息层次与阅读体验。这里没有任何一台机器的实际拓扑，也没有实测带宽。</p></header>
<div class="spec-hero"><strong>先明确边界，再读数据</strong><p>CPU在上、I/O居中、NPU功能在下；虚线均为概念归属或能力关联，不是物理走线。</p><span class="spec-chip">官方来源</span><span class="spec-chip">单芯片口径</span><span class="spec-chip">多规格档位</span><span class="spec-chip">实际布线未知</span></div>
<nav class="spec-nav"><a href="#diagram">能力示意</a><a href="#specs">规格与未知项</a><a href="public-capability.svg" download>下载SVG</a><a href="public-capability.dot" download>下载DOT</a><a href="hardware-profile.md">Markdown</a><a href="public-specification-source.json">来源JSON</a></nav>
<section id="diagram"><h2>分层能力图，不是服务器PCIe树</h2><div class="spec-diagram">{svg}</div><p class="spec-warning">没有公开CPU、根端口、IOM/IIO、交换机、网卡或NVMe布线证据，因此不画具体物理连接、不填BDF，也不推定整机设备数量。NPU内置AI CPU不能用来识别主机CPU。</p></section>
<section id="specs"><h2>公开规格与明确未知项</h2><p>来源日期为本次查阅日。规格选项不自动匹配实装SKU；节点汇总不以芯片规格乘数量补造。GB、TB/s按原文单位保留。</p>{profile_html(profile)}</section>
<footer class="spec-footer">来源：<a href="{html.escape(url, quote=True)}">华为《昇腾950 NPU架构白皮书》</a>，PDF第10、12–15页。查阅：{date}。公开规格和真实测量分开保存；本页无任何实测数据。</footer></body></html>'''
(out / "public-reference.html").write_text(body, encoding="utf-8")
readme = f'''# 950DT公开规格能力示意

打开 [public-reference.html](public-reference.html)。图由 Graphviz 渲染，CPU在上、I/O居中、单NPU功能居下；虚线仅是概念关联。它不展示实际服务器的设备数量、rank/BDF、根总线、IOM/IIO或NIC/NVMe物理连接。

事实来源为[华为《昇腾950 NPU架构白皮书》]({url})，查阅日期{date}。PDF第10页说明端口通道，第12页给出芯片组织，第13–15页的规格表用于简要事实摘要。未复制原图或全文。

`public-specification-source.json` 是带来源的输入，可由skill的`--hardware-profile`读取；`hardware-profile.json/.md`是生成后的视图，保留所有未知类别。`public-capability.dot/.svg` 是独立概念图，不能替换成真实PCIe采集证据。`sources-and-scope.json`保存范围和限制。没有DMA测量，也没有虚构带宽表。

本示例不确认实装SKU；内存容量选项不擅自和算力档位配对。NPU的AI CPU不是Host CPU。规格中的双向合计与PCIe payload实测不同；复用端口能力不可同时相加。CPU/DDR/NUMA、实际PCIe协商、共享路径、NIC/NVMe、整机汇总均未知。

复现只渲染公开资料，不访问服务器：

```bash
python3 generate_public_reference.py --skill-root /path/to/ascend-dma-diagnose --dot /path/to/dot
```

要交付实际诊断，应另附授权机器生成的宽带宽表和完整证据；公开资料示意不参与硬件因果确认。真实结果继续保存在用户私有目录，不纳入公开PR。
'''
(out / "README.md").write_text(readme, encoding="utf-8")
print(out / "public-reference.html")
