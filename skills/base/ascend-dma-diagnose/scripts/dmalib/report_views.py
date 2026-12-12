"""Readable, offline views over already collected bandwidth and hardware facts.

This module renders presentation only. It neither measures bandwidth nor turns
an unknown mapping or a supplied specification into an observed hardware fact.
"""
from html import escape
import json
import math
from pathlib import Path, PurePosixPath
import re
from urllib.parse import quote


STATUS = {"complete": "完成且验证", "synthetic": "合成示例", "synthetic_fixture": "合成示例",
          "unsupported": "不支持", "failed": "失败", "busy": "资源占用", "interrupted": "中断",
          "partial": "部分覆盖", "unvalidated": "未验证", "unknown": "未知", "pending": "未完成",
          "unavailable": "不可用", "recorded": "已有记录", "provided": "外部提供"}
PROVENANCE = {"official": "官方资料", "measured": "采集 / 实测", "derived": "计算所得",
              "inferred": "推断", "unknown": "未知", "synthetic_fixture": "合成示例"}
DEVICE_LABELS = {"host_id": "主机记录", "machine_ip": "机器 IP", "hostname": "主机名", "rank": "Rank",
                 "physical_id": "物理 ID", "chip_id": "Chip ID", "bdf": "PCI BDF", "mapping_verified": "Rank 映射已验证",
                 "mapping_source": "映射来源", "cpu_socket": "CPU Socket", "numa_node": "NUMA", "root_bus": "PCI 根总线",
                 "root_port_bdf": "CPU 根端口", "parent_bdf": "直接上游", "ancestry_bdfs": "完整 PCI 父链",
                 "io_unit": "IOM / IIO", "io_unit_candidates": "I/O 候选（未确认）", "io_mapping_confidence": "I/O 归属可信度",
                 "io_mapping_source": "I/O 归属来源", "evidence_refs": "证据"}


def _text(value):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return str(value)


def _h(value):
    return escape(_text(value), quote=True)


def _number(value, digits=2):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return f"{value:,.{digits}f}"
    return "—"


def _bytes(value):
    if type(value) is not int or value < 0:
        return "—"
    return f"{value:,} B ({value / (1 << 30):,.2f} GiB)"


def _safe_file(value):
    if not isinstance(value, str) or not value or re.search(r"[\\\x00-\x1f]", value):
        return None
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or ":" in path.parts[0]:
        return None
    return str(path)


def _link(value, label):
    safe = _safe_file(value)
    return f'<a href="{quote(safe, safe="/-._")}">{_h(label)}</a>' if safe else _h(label)


def _badge(value):
    key = str(value or "unknown")
    css = "success" if key == "complete" else "warning" if key in ("failed", "synthetic", "synthetic_fixture", "unvalidated") else "neutral"
    return f'<span class="rv-badge rv-{css}">{_h(STATUS.get(key, key))}</span>'


def _cpu(value):
    return {"verified": "performance（已核验）", "performance": "performance（已核验）", "not_verified": "performance 未核验"}.get(value, "未采集")


def _cell_tooltip(detail):
    if not isinstance(detail, dict):
        return "未测；没有该 rank 的结果记录"
    parts = [f"case: {_text(detail.get('case_id'))}", f"状态: {STATUS.get(detail.get('status'), _text(detail.get('status')))}",
             f"来源: {_text(detail.get('measurement_kind'))}", f"方向: {_text(detail.get('direction'))}",
             f"一次 repeat 字节数: {_bytes(detail.get('bytes_per_repeat'))}",
             f"累计实测字节数: {_bytes(detail.get('measured_bytes'))}", f"字节来源: {_text(detail.get('bytes_source'))}"]
    if detail.get("error"):
        parts.append(f"错误: {_text(detail['error'])}")
    return "\n".join(parts)


def _rank_cell(row, rank):
    detail = (row.get("_rank_details") or {}).get(str(rank))
    value = row.get(f"card{rank}_GBs")
    synthetic = isinstance(detail, dict) and detail.get("measurement_kind") == "synthetic_fixture"
    css = " rv-synthetic" if synthetic else ""
    return f'<td class="rv-rate{css}" title="{_h(_cell_tooltip(detail))}">{_number(value)}</td>'


def wide_table_html(tables):
    """One row per host/condition, preserving the independent CSV's columns."""
    rows, ranks = tables.get("rows") or [], tables.get("ranks") or []
    if not rows:
        return '<div class="rv-empty">尚无带宽结果。失败、未测和不支持的项目不会补成 0。</div>'
    labels = {"machine_ip": "机器 IP", "hostname": "主机名", "mode": "执行方式", "direction": "搬运方向",
              "total_GBs": "共同窗口总 GB/s", "memory": "内存类型", "buffer_MiB": "Buffer MiB", "iters": "迭代",
              "warmup": "预热", "repeats": "Repeats", "selected_cards": "所选 Rank", "CPU_performance": "CPU 策略",
              "CPU_performance_evidence": "CPU 策略证据", "source_cases": "来源 Case"}
    fields = tables.get("fields") or (["machine_ip", "hostname", "mode", "direction", "total_GBs"] +
                                      [f"card{rank}_GBs" for rank in ranks] + ["memory"])
    rank_fields = {f"card{rank}_GBs": rank for rank in ranks}
    headers = ''
    for key in fields:
        label = f'card{rank_fields[key]}' if key in rank_fields else labels.get(key, key)
        headers += (f'<th scope="col" title="{_h(key)}"' + (' class="rv-rate"' if key in rank_fields else '') + '>' +
                    _h(label) + ('<small>GB/s</small>' if key in rank_fields else '') + '</th>')
    body = []
    for row in rows:
        attributes = f' data-row-id="{_h(row.get("row_id"))}" data-host="{_h(row.get("host_id"))}"'
        cells = []
        for key in fields:
            if key in rank_fields:
                cells.append(_rank_cell(row, rank_fields[key])); continue
            value = row.get(key)
            if key == "mode":
                value = {"solo": "单卡独立", "concurrent": "多卡并发"}.get(value, value)
            rendered = _number(value) if key == "total_GBs" else _h(_cpu(value)) if key == "CPU_performance" else _h(value)
            tip = ' title="solo 为顺序进行的单卡测试，组总带宽不适用"' if key == "total_GBs" and row.get("mode") == "solo" else ''
            cells.append(f'<td{tip}>{rendered}</td>')
        body.append(f'<tr{attributes}>' + ''.join(cells) + '</tr>')
    notes = ''.join(f'<li>{_h(note)}</li>' for note in tables.get("notes", []))
    return ('<div class="rv-toolbar"><span>单位：十进制 GB/s</span><span>悬停 card 单元格可查看 case、状态与字节来源</span>'
            '<span>— 表示未知、未测或不适用</span></div><div class="rv-scroll" tabindex="0" aria-label="带宽表，可横向滚动">'
            '<table class="rv-table rv-bandwidth"><caption>每机每条件带宽总表</caption><thead><tr>' + headers + '</tr></thead><tbody>' +
            ''.join(body) + '</tbody></table></div><details class="rv-notes"><summary>统计口径与读表说明</summary><ul>' + notes + '</ul></details>')


def device_table_html(tables):
    """Device identity is separate from bandwidth so rank columns remain compact."""
    rows = tables.get("device_rows") or []
    if not rows:
        return '<div class="rv-empty">尚无设备映射。IOM / IIO 归属需要独立证据，不按 BDF 编号猜测。</div>'
    fields = tables.get("device_fields") or list(DEVICE_LABELS)
    head = ''.join(f'<th scope="col">{_h(DEVICE_LABELS.get(field, field))}</th>' for field in fields)
    body = ''.join('<tr>' + ''.join(f'<td>{_h(row.get(field))}</td>' for field in fields) + '</tr>' for row in rows)
    return ('<p class="rv-note">本表把逻辑 Rank、物理设备、PCI 父链和 CPU I/O 归属分开记录；候选归属不代表已经确认。</p>'
            '<div class="rv-scroll" tabindex="0" aria-label="设备映射表，可横向滚动"><table class="rv-table rv-devices">'
            '<caption>设备与 CPU I/O 映射</caption><thead><tr>' + head + '</tr></thead><tbody>' + body + '</tbody></table></div>')


def _profile_fact(field):
    value = field.get("value")
    if isinstance(value, (list, dict)):
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            brief = "、".join(value)
        elif field.get("id") == "numa_mapping" and isinstance(value, list):
            brief = "；".join("NUMA " + str(item.get("id", "?")) + " / Socket " + str(item.get("socket", "?"))
                              + " / " + str(len(item.get("cpus") or [])) + " 逻辑 CPU"
                              for item in value if isinstance(item, dict))
        elif field.get("id") == "pcie_encoded_ceiling" and isinstance(value, list):
            rates = sorted({str(round(item["encoded_one_way_GBs"], 2)) for item in value
                            if isinstance(item, dict) and isinstance(item.get("encoded_one_way_GBs"), (int, float))})
            brief = str(len(value)) + " 个端点；单向编码容量 " + ", ".join(rates) + " GB/s"
        else:
            brief = str(len(value)) + " 条记录；展开查看完整值"
        text = _h(brief) + '<details class="rv-value-detail"><summary>完整记录</summary><pre>' + _h(value) + '</pre></details>'
    else:
        text = _h(value) + (f' <span class="rv-unit">{_h(field["unit"])}</span>' if value is not None and field.get("unit") else '')
    provenance = field.get("provenance", "unknown")
    state = STATUS.get(field.get("status"), field.get("status", "未知"))
    return text, f'{_h(PROVENANCE.get(provenance, provenance))} · {_h(state)}'


def profile_html(profile):
    """Keep supplied references, measured fields and unknowns visibly separate."""
    if not isinstance(profile, dict) or not profile.get("sections"):
        return '<div class="rv-empty">未采集硬件档案。</div>'
    sections = []
    for section in profile["sections"]:
        rows, unknown = [], []
        for field in section.get("fields", []):
            value, source_kind = _profile_fact(field)
            refs = field.get("evidence_refs") or []
            source = '<br>'.join(_h(item) for item in [field.get("source"), field.get("source_date"), field.get("method"), field.get("scope"), field.get("direction")] if item is not None)
            if refs:
                source += ('<br>' if source else '') + _h('；'.join(map(str, refs)))
            supplied = field.get("provided_reference")
            reference = ''
            if isinstance(supplied, dict):
                ref_value, ref_kind = _profile_fact(supplied)
                reference = (f'<details class="rv-reference"><summary>另有提供的参考值</summary><p>{ref_value}</p><p>{ref_kind}</p>'
                             f'<p>{_h(supplied.get("source"))} · {_h(supplied.get("source_date"))}</p>'
                             f'<p>{_h(supplied.get("scope"))} · {_h(supplied.get("method"))}</p>'
                             f'<p>{_h(supplied.get("evidence_refs"))}</p></details>')
            sources = f'<details class="rv-source"><summary>来源、范围与证据</summary><div>{source or "—"}</div></details>'
            row = (f'<tr><th scope="row">{_h(field.get("label", field.get("id")))}</th><td>{value}'
                   f'<div class="rv-fact-kind">{source_kind}</div>{reference}{sources}</td></tr>')
            target = rows if field.get("value") is not None or (isinstance(supplied, dict) and supplied.get("value") is not None) else unknown
            target.append(row)
        known_table = '<table class="rv-table rv-profile"><tbody>' + ''.join(rows) + '</tbody></table>' if rows else ''
        unknown_table = (f'<details class="rv-unknown"><summary>未采集 / 未知字段（{len(unknown)}）</summary>'
                         '<table class="rv-table rv-profile"><tbody>' + ''.join(unknown) + '</tbody></table></details>') if unknown else ''
        sections.append(f'<section class="rv-profile-card"><h3>{_h(section.get("title", section.get("id")))}</h3>' + known_table + unknown_table + '</section>')
    warnings = profile.get("warnings") or []
    warning_html = '<ul class="rv-notes">' + ''.join(f'<li>{_h(value)}</li>' for value in warnings) + '</ul>' if warnings else ''
    source_rows = ''.join(f'<tr><td>{_h(source.get("source"))}</td><td>{_h(source.get("source_date"))}</td><td>{_h(PROVENANCE.get(source.get("provenance"), source.get("provenance")))}</td></tr>' for source in profile.get("sources", []))
    sources = ('<details class="rv-notes"><summary>硬件档案来源清单</summary><table class="rv-table"><thead><tr><th>来源</th><th>日期</th><th>类型</th></tr></thead><tbody>' + source_rows + '</tbody></table></details>') if source_rows else ''
    origin = '<strong class="rv-synthetic">合成示例，非硬件实测。</strong> ' if profile.get("data_origin") in ("synthetic", "synthetic_fixture") else ''
    return ('<div class="rv-profile-intro">' + origin + '硬件规格、采集记录和推断各自标明来源；未知值保留为 —。官方理论值不作为本机已测带宽。</div>'
            '<div class="rv-profile-grid">' + ''.join(sections) + '</div>' + warning_html + sources)


_CSS = """
.rv-standalone{margin:0;background:#f3f6fa}.rv-page{font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#243247;max-width:1800px;margin:auto;padding:32px 24px 64px}.rv-page *{box-sizing:border-box}.rv-page h1{font-size:28px;line-height:1.3;margin:0 0 10px}.rv-page h2{font-size:20px;margin:32px 0 12px}.rv-page h3{font-size:17px}.rv-page p{margin:10px 0}.rv-lead,.rv-note{color:#566579}.rv-page a{color:#1160ad;text-underline-offset:3px}.rv-downloads{display:flex;gap:8px;flex-wrap:wrap;margin:18px 0}.rv-downloads a{background:white;border:1px solid #d2dce8;border-radius:6px;padding:7px 12px;text-decoration:none}.rv-toolbar{display:flex;flex-wrap:wrap;gap:8px 24px;color:#52647a;font-size:13px;margin:12px 0}.rv-scroll{overflow:auto;max-height:74vh;background:#fff;border:1px solid #d2dce8;border-radius:8px}.rv-table{border-collapse:separate;border-spacing:0;width:100%;font-size:13px;font-variant-numeric:tabular-nums}.rv-table caption{text-align:left;padding:12px 14px;font-weight:650;background:#edf3f9;color:#263d57}.rv-table th,.rv-table td{padding:10px 12px;white-space:nowrap;text-align:left;border-right:1px solid #e3e9f1;border-bottom:1px solid #e3e9f1;vertical-align:top}.rv-table thead th{position:sticky;top:0;z-index:2;background:#e8eff7;color:#263d57;font-weight:650}.rv-table tbody tr:nth-child(even){background:#f7f9fc}.rv-table tbody tr:hover{background:#edf5ff}.rv-table small{display:block;color:#677991;font-weight:400}.rv-table .rv-rate{text-align:right;min-width:104px;font-weight:650}.rv-bandwidth th:first-child,.rv-bandwidth td:first-child{position:sticky;left:0;background:#eef3f8;border-right:2px solid #c6d3e3;z-index:1}.rv-bandwidth thead th:first-child{z-index:3}.rv-notes{color:#53657b;font-size:13px;margin:14px 0}.rv-notes li{margin:6px 0}.rv-badge{display:inline-block;border-radius:4px;padding:1px 7px;font-size:12px}.rv-success{background:#e5f3ec;color:#1b6848}.rv-warning,.rv-synthetic{background:#fff0d5;color:#795509}.rv-neutral{background:#eaf0f7;color:#506278}.rv-empty{border:1px dashed #bac9da;border-radius:8px;padding:24px;background:white;color:#53657b}.rv-profile td{white-space:normal;min-width:160px;max-width:540px;overflow-wrap:anywhere}.rv-profile th{white-space:normal;min-width:160px}.rv-profile-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:16px 0}.rv-profile-card{margin:0;padding:16px;background:var(--paper,#fff);border:1px solid var(--line,#d2dce8);border-radius:9px;min-width:0}.rv-profile-card h3{margin:0 0 12px}.rv-profile-card .rv-table th,.rv-profile-card .rv-table td{min-width:0;padding:8px;border-right:0;max-width:none}.rv-profile-card .rv-table th{width:34%;background:transparent;font-weight:500}.rv-profile-card .rv-table td{font-weight:600}.rv-fact-kind{font-size:11px;font-weight:400;color:var(--muted,#627489);margin-top:3px}.rv-source,.rv-unknown{font-size:11px;font-weight:400;margin-top:7px;color:var(--muted,#627489)}.rv-source div{margin:5px 0;overflow-wrap:anywhere}.rv-unknown>summary{padding:7px 0}.rv-reference summary,.rv-source summary,.rv-unknown summary{cursor:pointer}@media(max-width:1100px){.rv-profile-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:700px){.rv-profile-grid{grid-template-columns:1fr}}.rv-profile-intro{color:#53657b}.rv-unit{color:#627489}.rv-reference{margin-top:10px;border-top:1px solid #d5e0eb;padding-top:8px;color:#596d83}.rv-reference p{margin:3px 0}.rv-detail-list{display:grid;gap:8px}.rv-detail-list details{padding:12px;background:white;border:1px solid #d2dce8;border-radius:6px}.rv-detail-list pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}.rv-detail-links{display:flex;flex-wrap:wrap;gap:12px}.rv-foot{font-size:13px;color:#627489;margin-top:32px}@media print{.rv-page{padding:0}.rv-scroll{max-height:none;overflow:visible}.rv-table thead th{position:static}.rv-downloads{display:none}.rv-table{font-size:9px}.rv-table td,.rv-table th{padding:4px}}
"""

_CSS += """
[data-theme=dark] .rv-scroll,[data-theme=dark] .rv-detail-list details,[data-theme=dark] .rv-empty{background:#1d2c40;border-color:#3c5067;color:#dce6f2}
[data-theme=dark] .rv-table caption,[data-theme=dark] .rv-table thead th,[data-theme=dark] .rv-bandwidth th:first-child,[data-theme=dark] .rv-bandwidth td:first-child{background:#253a52;color:#e0eaf5}
[data-theme=dark] .rv-table th,[data-theme=dark] .rv-table td{border-color:#344b63;color:#d9e5f2}
[data-theme=dark] .rv-table tbody tr:nth-child(even){background:#22344a}[data-theme=dark] .rv-table tbody tr:hover{background:#2c435d}
[data-theme=dark] .rv-profile th{background:transparent}[data-theme=dark] .rv-profile-intro,[data-theme=dark] .rv-note,[data-theme=dark] .rv-notes,[data-theme=dark] .rv-toolbar,[data-theme=dark] .rv-reference,[data-theme=dark] .rv-unit{color:#adbed2}
[data-theme=dark] .rv-success{background:#214d40;color:#a0e1bf}[data-theme=dark] .rv-warning,[data-theme=dark] .rv-synthetic{background:#5b4527;color:#ffda91}[data-theme=dark] .rv-neutral{background:#31475e;color:#c8d9eb}
[data-theme=dark] .rv-table small{color:#adc0d8}[data-theme=dark] .rv-reference{border-color:#405875}
"""


def standalone_bandwidth(out, tables):
    """Write the standalone, offline rank-column table and return its Path."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    downloads = [("dma_bandwidth.csv", "带宽 CSV"), ("dma_bandwidth.md", "带宽 Markdown"),
                 ("device-map.csv", "设备映射 CSV"), ("bandwidth-details.csv", "逐卡明细 CSV"),
                 ("bandwidth-table-metadata.json", "完整表格元数据"), ("report.html", "诊断报告")]
    nav = ''.join(_link(path, label) for path, label in downloads)
    details = []
    for detail in tables.get("detail_rows", []):
        title = f'{_text(detail.get("host_id"))} / card{_text(detail.get("rank"))} / {_text(detail.get("case_id"))}'
        links = ''.join(_link(detail[key], label) for key, label in (("raw_path", "原始记录"), ("receipt_path", "执行回执"), ("CPU_performance_evidence", "CPU 策略证据")) if detail.get(key))
        facts = json.dumps(detail, ensure_ascii=False, sort_keys=True, indent=2, default=str)
        details.append(f'<details><summary>{_h(title)} · {_badge(detail.get("status"))}</summary><p class="rv-detail-links">{links}</p><pre>{_h(facts)}</pre></details>')
    html = ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; base-uri \'none\'; form-action \'none\'">'
            '<title>DMA 带宽总表</title><style>' + _CSS + '</style></head><body class="rv-standalone"><main class="rv-page"><h1>DMA 带宽总表</h1>'
            '<p class="rv-lead">每行对应一台机器的一组测试条件，每列 cardN 对应一个逻辑 Rank。设备地址与 CPU I/O 映射在下方单独列出。</p>'
            '<nav class="rv-downloads" aria-label="数据下载与报告">' + nav + '</nav>' + wide_table_html(tables) + '<h2>设备与 CPU I/O 映射</h2>' + device_table_html(tables) +
            '<h2>逐卡状态与证据</h2><div class="rv-detail-list">' + (''.join(details) or '<p>暂无逐卡记录。</p>') + '</div>'
            '<p class="rv-foot">本页仅展示本次采集记录，不发起新测试，也不通过主机名、BDF 编号或吞吐相近推定 IOM 归属。</p></main></body></html>')
    path = out / "dma_bandwidth.html"; path.write_text(html, encoding="utf-8")
    return path
