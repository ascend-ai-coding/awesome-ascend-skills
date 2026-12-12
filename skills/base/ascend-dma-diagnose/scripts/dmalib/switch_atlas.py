"""Evidence-preserving, CPU-first PCIe switch atlas with input-driven fanout."""
import collections, csv, hashlib, html, json, re, shutil, subprocess, textwrap, unicodedata
from pathlib import Path
import xml.etree.ElementTree as ET
from . import topology_drawing

def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), default=str)

def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()
NS = 'http://www.w3.org/2000/svg'
ET.register_namespace('', NS)
COLORS = ['#2066a8', '#2c8d81', '#9560a3', '#b77b20', '#245d9a', '#298b79', '#8e5aa6', '#b47a23']
q = lambda x: json.dumps(str(x), ensure_ascii=False)
h = lambda x: html.escape(str(x), quote=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def kind(d):
    if d.get('kind') in ('npu', 'nic', 'nvme'):
        return d['kind']
    name = str(d.get('name') or '').lower()
    return 'placeholder' if 'placeholder' in name else 'management' if 'management endpoint' in name else 'other'

def link(d):
    l = d.get('link') or {}
    gens = {2.5: 'Gen1', 5.0: 'Gen2', 8.0: 'Gen3', 16.0: 'Gen4', 32.0: 'Gen5', 64.0: 'Gen6'}

    def one(p):
        s = l.get(p + '_speed_gt_s')
        w = l.get(p + '_width')
        return (gens.get(s, str(s) + ' GT/s') if s is not None else '未知') + ' ×' + (str(w) if w is not None else '未知')
    return '当前 ' + one('current') + '\n最大 ' + one('max')

def model(d):
    name = re.sub('^[^:]+:\\s*', '', str(d.get('name') or '型号未知'))
    return '\n'.join(textwrap.wrap(name, 44, break_long_words=True)[:3])

def interfaces(d):
    xs = []
    for item in d.get('interfaces') or []:
        x = item if isinstance(item, dict) else {'name': item} if isinstance(item, str) else {}
        v = x.get('speed_mbps')
        rate = format(v / 1000, 'g') + ' Gbit/s' if isinstance(v, (int, float)) and v >= 0 else '速率未知'
        xs.append(str(x.get('name') or '接口未知') + ' · ' + rate)
    return ' / '.join(xs) or '接口 / 速率未知'

def start(title):
    return ['digraph G {', f'graph [rankdir=TB,bgcolor="#ffffff",pad="0.4",nodesep="0.3",ranksep="0.5",splines=polyline,newrank=true,fontname="PingFang SC",fontsize=20,label={q(title)},labelloc=t,labeljust=c];', 'node [shape=box,style="rounded,filled",fontname="PingFang SC",fontsize=14,margin="0.15,0.12",penwidth=1.2];', 'edge [fontname="PingFang SC",fontsize=11,color="#708399",arrowsize=0.65];']

def node(dot, b, label, fill='#f1f5fa', color='#a2b1c3'):
    width = max([sum((1 if unicodedata.east_asian_width(c) in 'WF' else 0.62 for c in line)) for line in label.splitlines()] or [1]) * 16 * 1.08 + 24
    dot.append(f'{q(b)} [label={q(label)},fillcolor={q(fill)},color={q(color)},width={width / 72}];')

def same(dot, ids):
    if ids:
        dot.append('{rank=same;' + ';'.join((q(x) for x in dict.fromkeys(ids))) + ';}')

def render_switch_atlas(topology, out: Path, *, dot_executable=None, timeout=45) -> dict:
    """Write a CPU-first offline switch atlas under ``out/switches``.

 Every device and parent edge remains in the source projection and summary.
 Repeated view references and DSN values never establish physical ASIC count.
 Missing Graphviz retains all DOT, CSV/JSON and an explicit fallback overview.
 """
    out = Path(out) / 'switches'
    out.mkdir(parents=True, exist_ok=True)
    t = topology
    dev = t.get('devices') or {}
    source_hash = _digest(t)
    warnings = []
    children = collections.defaultdict(list)
    for (b, d) in dev.items():
        children[d.get('parent_bdf')].append(b)
    for v in children.values():
        v.sort()
    npu = {x['bdf']: x for x in t.get('npu_devices', [])}

    def descendants(b):
        seen = set()
        stack = list(children[b])
        while stack:
            x = stack.pop()
            if x == b or x in seen:
                warnings.append('PCI 父关系循环或重复：' + str(x))
                continue
            seen.add(x)
            stack.extend(children[x])
        return seen

    def ancestors(b):
        result = []
        seen = {b}
        parent = dev[b].get('parent_bdf')
        while parent in dev:
            if parent in seen:
                warnings.append('PCI 祖先关系循环：' + str(parent))
                break
            seen.add(parent)
            result.append(parent)
            parent = dev[parent].get('parent_bdf')
        if parent and parent not in dev:
            warnings.append('父节点证据缺失：' + str(parent) + '；不补造物理边')
        return result[::-1]

    def rank(b):
        x = npu.get(b, {})
        return 'NPU ' + str(x['logical_id']) if x.get('logical_id') is not None and x.get('mapping_verified', False) else 'NPU · 逻辑编号未验证'

    def port(b):
        d = dev[b]
        role = d.get('role')
        labels = {'root_port': 'CPU 根端口', 'switch_upstream': 'Switch 上行端口', 'switch_downstream': 'Switch 下行端口', 'bridge': 'PCI 桥'}
        return labels.get(role, 'PCI 功能 · ' + str(role or '角色未知')) + '\n' + b + '\n' + link(d)

    def end(dot, b):
        d = dev[b]
        k = kind(d)
        label = {'npu': rank(b), 'nic': 'NIC', 'nvme': 'NVMe', 'placeholder': '虚拟占位端点', 'management': 'PCIe 管理端点', 'other': '其他端点 · ' + str(d.get('role', '未知'))}[k]
        detail = npu.get(b, {}).get('name') if k == 'npu' else None
        if k == 'nvme':
            detail = ' / '.join((str(x.get('model') or '型号未知') for x in (v if isinstance(v, dict) else {'name': v} for v in d.get('nvme') or [])))
        (fill, border) = {'npu': ('#dbf4ee', '#38a091'), 'nvme': ('#fff2d6', '#c3983e')}.get(k, ('#f1f3f6', '#9ca9b9'))
        node(dot, b, label + '\n' + b + '\n' + (detail or model(d)) + '\n' + link(d), fill, border)

    def groups(bdfs):
        result = collections.defaultdict(list)
        for b in sorted(bdfs):
            if kind(dev[b]) == 'nic':
                result[dev[b].get('parent_bdf'), b.rsplit('.', 1)[0]].append(b)
        return result
    nic_members = {}

    def addnic(dot, parent, address, bs, compact=False):
        ident = 'nic-group-' + str(parent) + '-' + address
        nic_members[ident] = list(bs)
        if compact:
            label = 'NIC function 组 · ' + str(len(bs)) + ' functions\n' + ' / '.join(bs) + '\n' + '\n'.join((interfaces(dev[b]) for b in bs)) + '\n' + link(dev[bs[0]])
            node(dot, ident, label, '#f6f2ff', '#987cc0')
            return ident
        rows = ['<TR><TD COLSPAN="2" BGCOLOR="#ece8fc"><B>NIC function 组 · ' + str(len(bs)) + ' functions</B></TD></TR>', '<TR><TD COLSPAN="2">' + h(address) + '</TD></TR>']
        for text in dict.fromkeys((model(dev[b]) for b in bs)):
            rows.append('<TR><TD COLSPAN="2">' + h(text).replace('\n', '<BR/>') + '</TD></TR>')
        for (i, b) in enumerate(bs):
            rows.extend(['<TR><TD PORT="f' + str(i) + '" WIDTH="170">' + h(b) + '</TD><TD WIDTH="200">' + h(interfaces(dev[b])) + '</TD></TR>', '<TR><TD COLSPAN="2">' + h(link(dev[b])).replace('\n', '<BR/>') + '</TD></TR>'])
        rows.extend(['<TR><TD COLSPAN="2" BGCOLOR="#f7f4ff">function 数不等于物理网卡数</TD></TR>', '<TR><TD COLSPAN="2" BGCOLOR="#f7f4ff">也不等于独立物理链路数</TD></TR>'])
        dot.append(q(ident) + ' [shape=plain,label=<<TABLE BORDER="1" CELLBORDER="0" CELLSPACING="0" CELLPADDING="7" COLOR="#987cc0" BGCOLOR="#f6f2ff" WIDTH="370">' + ''.join(rows) + '</TABLE>>];')
        return ident
    executable = dot_executable or shutil.which('dot')
    renders = {}
    origin = (t.get('provenance') or {}).get('data_origin') or 'hardware_or_archive'

    def render(stem, dot):
        if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]*', stem):
            raise ValueError('Generated drawing stem must be plain')
        path = out / (stem + '.dot')
        content = '\n'.join(dot + ['}']) + '\n'
        if origin in ('synthetic', 'synthetic_fixture'):
            content = re.sub('label=("(?:\\\\.|[^"\\\\])*")', lambda m: 'label=' + q(json.loads(m[1]) + '\n合成示例（非实测）'), content, count=1)
        path.write_text(content, encoding='utf-8')
        svgpath = out / (stem + '.svg')
        result = dict(status='unavailable', renderer='graphviz-dot', dot_path=path.name, svg_path=None, dot_sha256=sha(path), source_topology_sha256=source_hash, tool_path=str(executable) if executable else None)
        renders[stem] = result
        if svgpath.exists():
            svgpath.unlink()
        if not executable:
            result['error'] = 'Graphviz dot 不可用；保留 DOT，当前总览为明确后备图。'
            return None
        try:
            process = subprocess.run([str(executable), '-Tsvg'], input=content, capture_output=True, text=True, timeout=timeout, check=False)
            result.update(returncode=process.returncode, stderr=process.stderr[-4000:])
            if process.returncode:
                raise ValueError('Graphviz dot failed; inspect stderr')
            graph = topology_drawing.model({})
            graph.update(source_pci_nodes=len(dev), data_origin=origin)
            (safe, geometry) = topology_drawing._safe_svg(process.stdout, graph)
            root = ET.fromstring(safe)
            expected = {json.loads(m) for m in re.findall('^((?:"(?:\\\\.|[^"\\\\])*"))\\s+\\[', content, re.M)}
            found = {n.find('{' + NS + '}title').text for n in root.iter('{' + NS + '}g') if n.get('class') == 'node' and n.find('{' + NS + '}title') is not None}
            if not expected.issubset(found):
                raise ValueError('Graphviz output lost an atlas node')
            root.set('data-view', 'switch-atlas')
            root.set('aria-label', 'CPU → 根端口 → 交换端口 → 终端；重复引用不增加设备数')
            for n in root.iter('{' + NS + '}g'):
                title = n.find('{' + NS + '}title')
                if title is not None and title.text in dev:
                    n.set('data-bdf', title.text)
                if title is not None and title.text in nic_members:
                    n.set('data-function-bdfs', _json(nic_members[title.text]))
            meta = ET.SubElement(root, '{' + NS + '}metadata', {'id': 'switch-atlas-evidence'})
            references = {b for b in expected if b in dev} | {b for ident in expected for b in nic_members.get(ident, [])}
            edges = sorted(((dev[b].get('parent_bdf'), b) for b in references if dev[b].get('parent_bdf') in references and dev[b].get('parent_bdf') != b))
            evidence = sorted({str(ref) for b in references for ref in dev[b].get('evidence_refs') or []})
            meta.text = _json(dict(source_topology_sha256=source_hash, source_pci_nodes=len(dev), included_pci_bdfs=sorted(references), actual_parent_edges=edges, evidence_refs=evidence, node_references=sorted(expected), pci_device_function_groups=[dict(node_id=ident, function_bdfs=nic_members[ident]) for ident in expected if ident in nic_members]))
            svg = ET.tostring(root, encoding='unicode')
            svgpath.write_text(svg, encoding='utf-8')
            result.update(status='complete', svg_path=svgpath.name, svg_sha256=sha(svgpath), **geometry)
            return svgpath
        except (OSError, subprocess.TimeoutExpired, ValueError, ET.ParseError) as exc:
            result.update(status='failed', error=str(exc), failure_kind=type(exc).__name__)
            return None
    ups = sorted((b for (b, d) in dev.items() if d.get('role') == 'switch_upstream'))
    branches = []
    branch_union = set()
    for (i, u) in enumerate(ups):
        members = {u} | descendants(u)
        ds = [b for b in children[u] if dev[b].get('role') == 'switch_downstream']
        ends = sorted((b for b in members if b != u and (not children[b] or kind(dev[b]) in ('npu', 'nic', 'nvme'))))
        c = collections.Counter((kind(dev[b]) for b in ends))
        ags = ancestors(u)
        gs = groups(ends)
        x = {'branch': f'U{i + 1}', 'color': COLORS[i % len(COLORS)], 'cpu_socket': dev[u].get('cpu_socket'), 'root_bus': dev[u].get('root_bus') or '未知', 'root_port_bdf': next((b for b in ags if dev[b].get('role') == 'root_port'), None), 'ancestor_bdfs': ags, 'upstream_parent_bdf': dev[u].get('parent_bdf'), 'upstream_bdf': u, 'downstream_bdfs': ds, 'endpoint_bdfs': ends, 'member_bdfs': sorted(members), 'npu_logical_ids': [npu[b]['logical_id'] for b in ends if b in npu and npu[b].get('mapping_verified') and (npu[b].get('logical_id') is not None)], 'npu_count': c['npu'], 'nic_function_count': c['nic'], 'nic_function_groups': [{'parent_bdf': p, 'pci_device_address': a, 'function_bdfs': bs} for ((p, a), bs) in gs.items()], 'nic_group_count': len(gs), 'nvme_count': c['nvme'], 'placeholder_count': c['placeholder'], 'management_endpoint_count': c['management'], 'other_endpoint_count': c['other'], 'upstream_dsn': dev[u].get('dsn'), 'actual_parent_edges': [[dev[b]['parent_bdf'], b] for b in sorted(members | set(ags)) if dev[b].get('parent_bdf') in members | set(ags) and dev[b].get('parent_bdf') != b], 'devices': {b: dev[b] for b in sorted(members | set(ags))}}
        x['included_pci_bdfs'] = sorted(members | set(ags))
        x['endpoint_paths'] = {b: ancestors(b) + [b] for b in ends}
        refs = set()
        for b in x['included_pci_bdfs']:
            records = [dev[b]] + [v if isinstance(v, dict) else {} for key in ('interfaces', 'nvme') for v in dev[b].get(key) or []]
            for record in records:
                refs.update(map(str, record.get('evidence_refs') or []))
        x.update(evidence_refs=sorted(refs), parent_edges_sha256=_digest(x['actual_parent_edges']), source_projection_sha256=_digest(x['devices']))
        branches.append(x)
        branch_union |= members
    direct_nics = sorted((b for (b, d) in dev.items() if kind(d) == 'nic' and b not in branch_union))
    direct_groups = groups(direct_nics)
    nic_total = sum((kind(d) == 'nic' for d in dev.values()))
    nvme_total = sum((kind(d) == 'nvme' for d in dev.values()))
    down_total = sum((d.get('role') == 'switch_downstream' for d in dev.values()))
    dsngroups = []
    for dsn in sorted({str(x['upstream_dsn']) for x in branches if x['upstream_dsn']}):
        xs = [x for x in branches if str(x['upstream_dsn']) == dsn]
        if len(xs) > 1:
            dsngroups.append({'dsn': dsn, 'branches': [x['branch'] for x in xs], 'npu_logical_ids': sorted({n for x in xs for n in x['npu_logical_ids']}), 'interpretation': 'Repeated reported DSN; physical ASIC grouping unverified'})
    dsntext = '；'.join(('/'.join(g['branches']) + '（NPU ' + ','.join(map(str, g['npu_logical_ids'])) + '）' for g in dsngroups)) or '未发现重复且非空的上行 DSN'
    shapes = collections.Counter(((len(x['downstream_bdfs']), x['npu_count']) for x in branches))
    shape = '；'.join((f'{n} 支为 1 上行 → {d} 个直接下行端口 / {a} 个 NPU' for ((d, a), n) in sorted(shapes.items()))) or '未发现已记录的 Switch 上行端口'
    cpumodel = (t.get('cpu') or {}).get('model_name') or 'CPU 型号未知'

    def context(dot, slot, rb, anchor, prefix):
        numas = sorted({d.get('numa_node') for d in dev.values() if d.get('cpu_socket') == slot and d.get('numa_node') is not None})
        cpu = prefix + '-cpu'
        root = prefix + '-root'
        node(dot, cpu, 'CPU 插槽 ' + str(slot if slot is not None else '未知') + ' · NUMA ' + ('/'.join(map(str, numas)) or '未知') + '\n' + cpumodel, '#e3edfc', '#6b92c5')
        node(dot, root, '根总线 ' + rb + '\n逻辑归属', '#f1f5fa', '#9aaabd')
        dot.extend([q(cpu) + ' -> ' + q(root) + ' [style=dashed,label="逻辑归属"];', q(root) + ' -> ' + q(anchor) + ' [style=dashed,label="根内归属"];'])
    for x in branches:
        bid = x['branch']
        u = x['upstream_bdf']
        members = set(x['member_bdfs'])
        ags = x['ancestor_bdfs']
        dot = start(f"{bid} · 1 上行 → {len(x['downstream_bdfs'])} 个直接下行端口 · 子树含 {x['npu_count']} 个 NPU")
        context(dot, x['cpu_socket'], x['root_bus'], ags[0] if ags else u, bid)
        for b in ags:
            node(dot, b, port(b), '#e6eefb', '#779bc8')
        for (a, b) in zip(ags, ags[1:] + [u]):
            dot.append(q(a) + ' -> ' + q(b) + ';')
        switches = sorted(b for b in members if dev[b].get('role') in ('switch_upstream', 'switch_downstream'))
        dot.extend(['subgraph cluster_' + bid + ' {', f"""label={q(bid + ' · 逻辑交换分支 / 物理 ASIC 未验证')};color={q(x['color'])};penwidth=2;style="rounded";"""])
        for b in switches:
            node(dot, b, port(b), '#e4edf9', x['color'])
        same(dot, x['downstream_bdfs'])
        dot.append('}')
        targets = {}
        for ((p, a), bs) in groups(x['endpoint_bdfs']).items():
            ident = addnic(dot, p, a, bs)
            for (i, b) in enumerate(bs):
                targets[b] = (ident, i)
        for b in sorted(members - set(switches) - set(targets)):
            end(dot, b)
        for (a, b) in x['actual_parent_edges']:
            if a not in members:
                continue
            target = q(targets[b][0]) + ':f' + str(targets[b][1]) if b in targets else q(b)
            style = ',style=dotted,label="内部父层级"' if dev[a].get('role') in ('switch_upstream', 'switch_downstream') and dev[b].get('role') in ('switch_upstream', 'switch_downstream') else ''
            dot.append(q(a) + ' -> ' + target + ' [color=' + q(x['color']) + style + '];')
        same(dot, [targets[b][0] if b in targets else b for b in x['endpoint_bdfs'] if not children[b]])
        render('branch-' + bid, dot)
    views = []
    for (socket_index, slot) in enumerate(sorted({x['cpu_socket'] for x in branches}, key=str)):
        xs = [x for x in branches if x['cpu_socket'] == slot]
        dot = start('CPU 插槽 ' + str(slot if slot is not None else '未知') + ' · ' + str(len(xs)) + ' 个逻辑交换分支')
        for x in xs:
            bid = x['branch']
            u = x['upstream_bdf']
            ags = x['ancestor_bdfs']
            context(dot, slot, x['root_bus'], ags[0] if ags else u, 'overview-' + str(slot) + '-' + x['root_bus'])
            for b in ags:
                node(dot, b, port(b), '#e7effb', '#7c9dc6')
            for (a, b) in zip(ags, ags[1:] + [u]):
                dot.append(q(a) + ' -> ' + q(b) + ';')
            label = 'Switch 上行 ' + u + f"\n1 上行 / {len(x['downstream_bdfs'])} 个直接下行\nNPU {x['npu_count']} · NIC {x['nic_function_count']} functions / {x['nic_group_count']} 组\nNVMe {x['nvme_count']} · 管理 {x['management_endpoint_count']} · 占位 {x['placeholder_count']} · 其他 {x['other_endpoint_count']}\n" + link(dev[u])
            dot.extend(['subgraph cluster_' + bid + ' {', f"""label={q(bid + ' · 逻辑交换分支')};color={q(x['color'])};penwidth=2;style="rounded";"""])
            node(dot, u, label, '#ffffff', x['color'])
            dot.append('}')
            for ((p, a), bs) in groups(x['endpoint_bdfs']).items():
                ident = addnic(dot, p, a, bs, True)
                dot.append(q(u) + ' -> ' + q(ident) + ' [style=dotted,label=' + q('经下行端口 · 见 ' + bid) + '];')
            for b in x['endpoint_bdfs']:
                if kind(dev[b]) in ('npu', 'nvme'):
                    end(dot, b)
                    dot.append(q(u) + ' -> ' + q(b) + ' [style=dotted,label=' + q('经下行端口 · 见 ' + bid) + '];')
        rendered = render('overview-socket-' + str(socket_index), dot)
        if rendered is not None:
            views.append(rendered)
    direct_nodes = set(direct_nics)
    for b in direct_nics:
        direct_nodes.update(ancestors(b))
    dot = start('交换分支外 NIC 路径 · ' + str(len(direct_nics)) + ' functions / ' + str(len(direct_groups)) + ' 组')
    if not direct_nics:
        node(dot, 'no-direct-nic', '未发现交换分支外的 NIC function')
    for b in sorted(direct_nodes - set(direct_nics)):
        node(dot, b, port(b), '#e3edfc', '#7193bf')
    roots = sorted({(dev[b].get('cpu_socket'), dev[b].get('root_bus') or '未知', (ancestors(b) or [b])[0]) for b in direct_nics}, key=str)
    for (i, (slot, rb, first)) in enumerate(roots):
        context(dot, slot, rb, first, 'direct-' + str(i))
    for ((p, a), bs) in direct_groups.items():
        ident = addnic(dot, p, a, bs)
        for (i, b) in enumerate(bs):
            if p in dev:
                dot.append(q(p) + ' -> ' + q(ident) + ':f' + str(i) + ';')
    for b in sorted(direct_nodes - set(direct_nics)):
        p = dev[b].get('parent_bdf')
        if p in direct_nodes:
            dot.append(q(p) + ' -> ' + q(b) + ';')
    directsvg = render('direct-nic', dot)
    if direct_nics and directsvg is not None:
        views.append(directsvg)
    lines = [f'PCIe Switch 主总览：{len(ups)} 上行 / {down_total} 下行 · {len(branches)} 个逻辑交换分支', shape, f'{nic_total} NIC functions / {len(groups(dev))} 个地址组；分支外 NIC {len(direct_nics)} functions / {len(direct_groups)} 组；NVMe {nvme_total}', f'重复 DSN 候选 {len(dsngroups)} 组：' + dsntext + '；物理 ASIC 数未验证']
    lines.append('Graphviz 图未完成：后备总览；请查看 DOT 与渲染状态。') if not views else None
    lines.append('合成示例（非实测）') if origin in ('synthetic', 'synthetic_fixture') else None
    elems = [ET.fromstring(p.read_text()) for p in views]
    boxes = [list(map(float, e.attrib['viewBox'].split())) for e in elems]
    tw = max((sum((1 if unicodedata.east_asian_width(c) in 'WF' else 0.62 for c in s)) for s in lines)) * 17 + 48
    width = max([b[2] for b in boxes] + [tw, 640])
    y = 40 + 28 * len(lines)
    height = y + sum((b[3] + 15 for b in boxes)) + 20
    outer = ET.Element('{' + NS + '}svg', {'width': str(width), 'height': str(height), 'viewBox': f'0 0 {width} {height}', 'role': 'img', 'aria-label': lines[0] + '；物理 ASIC 数未验证', 'data-origin': origin})
    ET.SubElement(outer, '{' + NS + '}rect', {'width': '100%', 'height': '100%', 'fill': 'white'})
    if origin in ('synthetic', 'synthetic_fixture'):
        outer.set('data-fixture-kind', 'SYNTHETIC_FIXTURE')
    for (i, line) in enumerate(lines):
        e = ET.SubElement(outer, '{' + NS + '}text', {'x': '24', 'y': str(30 + 28 * i), 'font-family': 'PingFang SC, Noto Sans CJK SC, sans-serif', 'font-size': '22' if i == 0 else '16', 'fill': '#20374f'})
        e.text = line
    for (i, (e, b)) in enumerate(zip(elems, boxes)):
        e.attrib.update({'x': str((width - b[2]) / 2), 'y': str(y), 'width': str(b[2]), 'height': str(b[3])})
        for n in e.iter():
            if 'id' in n.attrib:
                n.set('id', f'view{i}_' + n.attrib['id'])
        outer.append(e)
        y += b[3] + 15
    (out / 'switch-overview.svg').write_text(ET.tostring(outer, encoding='unicode'))
    editable = start(lines[0])
    for stem in renders:
        if stem.startswith('overview-socket-') or stem == 'direct-nic':
            editable.extend((out / (stem + '.dot')).read_text().splitlines()[4:-1])
    (out / 'switch-overview.dot').write_text('\n'.join(editable + ['}']) + '\n')
    covered = branch_union | direct_nodes | {b for x in branches for b in x['ancestor_bdfs']}
    residual = [dev[b] for b in sorted(set(dev) - covered)]
    inventory = [{'bdf': b, 'view_membership': [x['branch'] for x in branches if b in x['member_bdfs']], **d} for (b, d) in sorted(dev.items())]
    assert len({d['bdf'] for d in inventory}) == len(dev)
    summary = {'source_topology_sha256': source_hash, 'source_collected_at': t.get('collected_at'), 'host': t.get('host'), 'upstream_count': len(ups), 'downstream_count': down_total, 'logical_branch_count': len(branches), 'physical_asic_count': None, 'nic_function_count': nic_total, 'nic_group_count': len(groups(dev)), 'nvme_count': nvme_total, 'dsn_candidates': dsngroups, 'branch_shape_counts': [{'direct_downstream_count': d, 'npu_count': a, 'branch_count': n} for ((d, a), n) in sorted(shapes.items())], 'branches': branches, 'direct_nic_bdfs': direct_nics, 'direct_nic_groups': [{'parent_bdf': p, 'pci_device_address': a, 'function_bdfs': bs} for ((p, a), bs) in direct_groups.items()], 'other_inventory_count': len(residual), 'rendering': renders}
    for f in ('branch-summary.json', 'summary.json'):
        (out / f).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    (out / 'all-functions.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + '\n')
    fields = ['branch', 'cpu_socket', 'root_bus', 'root_port_bdf', 'upstream_bdf', 'downstream_bdfs', 'npu_logical_ids', 'npu_count', 'nic_function_count', 'nic_group_count', 'nvme_count', 'management_endpoint_count', 'placeholder_count', 'other_endpoint_count', 'upstream_dsn']
    with (out / 'branch-summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(({k: ';'.join(map(str, x[k])) if isinstance(x[k], list) else x[k] for k in fields} for x in branches))
    shutil.copyfile(out / 'branch-summary.csv', out / 'summary.csv')
    (out / 'sources').mkdir(exist_ok=True)
    (out / 'sources/topology.json').write_text(_json(topology) + '\n', encoding='utf-8')
    states = {r['status'] for r in renders.values()}
    status = 'empty' if not dev else next(iter(states)) if len(states) == 1 else 'partial'
    summary.update(schema_version='1.0', status=status, renderer='graphviz-dot', source_pci_nodes=len(dev), all_function_bdfs=sorted(dev), actual_parent_edges=sorted(((d.get('parent_bdf'), b) for (b, d) in dev.items() if d.get('parent_bdf') in dev and d.get('parent_bdf') != b)), source_nic_bdfs=sorted((b for (b, d) in dev.items() if kind(d) == 'nic')), source_nvme_bdfs=sorted((b for (b, d) in dev.items() if kind(d) == 'nvme')), overview_path='switch-overview.svg', overview_is_fallback=not bool(views), index_path='index.html', source_path='sources/topology.json', warnings=sorted(set(warnings)), scope='同设备多视图引用不重复计数；物理 ASIC 与物理网卡数未验证')
    for filename in ('branch-summary.json', 'summary.json'):
        (out / filename).write_text(_json(summary) + '\n', encoding='utf-8')
    (out / 'source-hashes.json').write_text(_json(dict(source_topology_sha256=source_hash, source_path='sources/topology.json', source_file_sha256=sha(out / 'sources/topology.json'))) + '\n', encoding='utf-8')

    def inline(f):
        if not (out / f).exists():
            return '<p>Graphviz 图不可用；请保留 DOT 并在报告机重新渲染。</p>'
        s = (out / f).read_text()
        return s[s.index('<svg'):]

    def card(id, title, f):
        return f'''<article class="card" id="{id}"><header><h2>{h(title)}</h2><div><button data-zoom="out">−</button><button data-zoom="fit">适应</button><button data-zoom="in">＋</button> <a href="{f}" download>SVG</a> · <a href="{f.replace('.svg', '.dot')}" download>DOT</a></div></header><div class="scroll"><div class="stage">{inline(f)}</div></div></article>'''
    cards = card('overview', '整机总览 · ' + str(len(branches)) + ' 个逻辑交换分支', 'switch-overview.svg') + '<div class="grid">' + ''.join((card(x['branch'], x['branch'] + ' · CPU ' + str(x['cpu_socket']) + f" · {x['npu_count']} NPU · 1 上行 / {len(x['downstream_bdfs'])} 下行", 'branch-' + x['branch'] + '.svg') for x in branches)) + '</div>'
    if direct_nics:
        cards += card('direct', '交换分支外 NIC · ' + str(len(direct_groups)) + ' 个地址分组', 'direct-nic.svg')
    buttons = '<button data-view="all" class="active">全部展开</button><button data-view="overview">总览</button>' + ''.join(('<button data-view="' + x['branch'] + '">' + x['branch'] + '</button>' for x in branches)) + ('<button data-view="direct">分支外 NIC</button>' if direct_nics else '') + '<button data-view="inventory">其余设备</button>'
    table = ''
    for rb in sorted({d.get('root_bus') or '未知' for d in dev.values()}):
        rows = [d for d in residual if (d.get('root_bus') or '未知') == rb]
        allroot = [d for d in dev.values() if (d.get('root_bus') or '未知') == rb]
        noio = not any((kind(d) in ('npu', 'nic', 'nvme') for d in allroot))
        table += '<section><h3>根总线 ' + h(rb) + ' · 其余 ' + str(len(rows)) + ' 个功能' + ('（无 NPU / NIC / NVMe）' if noio else '') + '</h3><div class="tablewrap"><table><tr><th>BDF</th><th>直接父 BDF</th><th>采集类型 / 角色</th><th>原始设备名</th></tr>' + ''.join(('<tr><td>' + h(d['bdf']) + '</td><td>' + h(d.get('parent_bdf') or '根下功能') + '</td><td>' + h(str(d.get('kind')) + ' / ' + str(d.get('role'))) + '</td><td>' + h(d.get('name') or '未知') + '</td></tr>' for d in rows)) + '</table></div></section>'
    stats = ''.join(('<div class="stat"><b>' + h(v) + '</b>' + h(k) + '</div>' for (k, v) in [('上行端口', len(ups)), ('下行端口', down_total), ('逻辑交换分支', len(branches)), ('NIC functions / NVMe', f'{nic_total} / {nvme_total}'), ('物理 ASIC / 网卡数', '未验证')]))
    synthetic = (t.get('provenance') or {}).get('data_origin') in ('synthetic', 'synthetic_fixture')
    notice = '合成虚构验证样例，非实测。' if synthetic else '私有采集连接，仅展示层重绘，无新测量。'
    intro = f"""<div class="intro"><h1>PCIe Switch 展开图册</h1><p>{h(notice)} · 主机 {h(t.get('host') or '未知')} · 采集时间 {h(t.get('collected_at') or '未知')}</p><div class="stats">{stats}</div><p class="notice">{h(shape)}。端口数不等于 NPU 数；重复 DSN 只作候选旁注，不合并物理 ASIC。</p><p>实线：已记录的 PCI function 父边；点线：Switch 内部直接父层级或明确标注的摘要引用；虚线：CPU / 根总线逻辑归属。各端分别列当前 / 最大。function 分支不表示独立物理线缆。</p><p><a href="branch-summary.csv">分支 CSV</a> · <a href="branch-summary.json">完整分支/边 JSON</a> · <a href="all-functions.json">{len(dev)} 个功能清单</a> · <a href="source-hashes.json">来源哈希</a> · <a href="sources/topology.json">拓扑只读副本</a></p></div>"""
    body = intro + '<nav>' + buttons + '</nav>' + cards + f'<div id="inventory"><h2>其余 PCI 功能 · 精确清单</h2><p>分支、祖先、分支外 NIC 和下列 {len(residual)} 项覆盖全部 {len(dev)} 个功能；多视图引用不重复计数。</p>' + table + '</div><footer><p>重复 DSN 候选 ' + h(str(len(dsngroups)) + ' 组：' + dsntext) + '。物理 ASIC 数、内部容量和降速因果未验证。</p></footer>'
    (out / 'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PCIe Switch 私有图册</title><style>' + _CSS + '</style><main>' + body + '</main><script>' + _JS + '</script></html>')
    (out / 'README.md').write_text('CPU 在上方的 PCIe 交换分支图册。所有计数、端点、型号与速率来自输入；物理 ASIC 与物理卡数保持未验证。来源见 sources/topology.json 和 source-hashes.json。\n', encoding='utf-8')
    return summary
_CSS = '\n*{box-sizing:border-box}body{margin:0;background:#f1f5f9;color:#20364d;font:15px/1.65 -apple-system,"PingFang SC",system-ui,sans-serif}main{max-width:1800px;margin:auto;padding:28px}h1{font-size:30px;margin:0 0 10px}h2{font-size:18px;margin:0}h3{font-size:16px}.intro{background:#fff;border:1px solid #d7e2ee;border-radius:12px;padding:24px;margin-bottom:20px}.stats{display:flex;gap:12px;flex-wrap:wrap}.stat{background:#eaf1f8;padding:12px 18px;border-radius:8px}.stat b{font-size:24px;display:block}.notice{background:#fff5db;padding:12px 16px;border-left:4px solid #bb8930;border-radius:5px}.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:13px}.chip{padding:2px 8px;border-radius:4px;border:1px solid #a5b5c5}nav{position:sticky;top:0;z-index:4;background:#f1f5f9f5;padding:12px 0;display:flex;gap:7px;flex-wrap:wrap}button{background:#fff;border:1px solid #b9cce0;border-radius:6px;padding:7px 12px;font:inherit;cursor:pointer;color:#29445d}button.active{background:#1e617f;color:white}a{color:#116d89}header{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:14px 18px;border-bottom:1px solid #dce6ef;flex-wrap:wrap}.card{background:#fff;border:1px solid #d1deea;border-radius:10px;overflow:hidden;margin:18px 0}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.grid .card{min-width:0;margin:0}.scroll{overflow:auto;padding:12px;max-height:1700px}.stage{margin:auto}.stage svg{display:block;max-width:none;transform-origin:top left}.tablewrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:12px;background:white}th,td{padding:8px 10px;border:1px solid #d9e3ed;text-align:left;vertical-align:top}td:first-child,td:nth-child(2){white-space:nowrap}th{background:#e4edf6}#inventory{margin-top:24px}small{color:#5e7286}.card[hidden],#inventory[hidden]{display:none}.single .grid{grid-template-columns:1fr}.single .scroll{max-height:none}@media(max-width:1000px){main{padding:14px}.grid{grid-template-columns:1fr}h1{font-size:24px}}@media print{nav,button{display:none}.scroll{max-height:none;overflow:visible}.grid{grid-template-columns:1fr}.card{break-inside:avoid}}\n'
_JS = "\nfunction fit(card){const svg=card.querySelector('svg'),stage=card.querySelector('.stage');if(!svg)return;const native=svg.viewBox.baseVal;const scale=Math.min(1,(card.querySelector('.scroll').clientWidth-26)/native.width);zoom(card,scale)}function zoom(card,value){const svg=card.querySelector('svg'),stage=card.querySelector('.stage'),v=svg&&svg.viewBox.baseVal;if(!svg)return;const s=Math.max(.15,Math.min(2.5,value));card.dataset.scale=s;svg.style.width=v.width*s+'px';svg.style.height=v.height*s+'px';stage.style.width=v.width*s+'px';stage.style.height=v.height*s+'px'}document.querySelectorAll('.card').forEach(card=>{card.querySelectorAll('button[data-zoom]').forEach(b=>b.onclick=()=>b.dataset.zoom==='fit'?fit(card):zoom(card,Number(card.dataset.scale||1)*(b.dataset.zoom==='in'?1.25:.8)));fit(card)});document.querySelectorAll('button[data-view]').forEach(b=>b.onclick=()=>{const v=b.dataset.view;document.body.classList.toggle('single',v!=='all'&&v!=='overview');document.querySelectorAll('button[data-view]').forEach(x=>x.classList.toggle('active',x===b));document.querySelectorAll('.card').forEach(c=>{c.hidden=!(v==='all'||c.id===v);if(!c.hidden)fit(c)});document.getElementById('inventory').hidden=!(v==='all'||v==='inventory')});window.addEventListener('resize',()=>document.querySelectorAll('.card:not([hidden])').forEach(fit));\n"
